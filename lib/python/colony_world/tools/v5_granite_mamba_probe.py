"""Step 5 Probe: Hardware, LoRA, and Mamba-2 SSM State + MoE Router Signal Probe on Granite-4.0-H-Tiny.

Phases:
  --phase hw_probe     : Verify AWQ-4bit load on RTX 4060 8 GB, peak VRAM, tok/s, all 3 live taps
                         (ConceptTap + MambaStateTap + MoERouterTap), and shared_mlp LoRA parity.
  --phase signal_probe : Harvest 100 math + 100 gsm_symbolic_calc + 100 mmlu_pro + 50 C (disjoint pool),
                         generate greedy draft + k=4 samples (T=0.75), and run 5-fold OOF CPU ablations
                         comparing Residual Hidden (h_l) vs Mamba-2 SSM State (S_t) vs MoE Router vs
                         IDF Tail-Token Consensus vs Full Fusion!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.benchmarks import verify_answers_batch
from colony_world.v3.critic_organ import auroc_score, extract_proprio_features
from colony_world.v3.selector_v2 import (
    _compute_tail_token_consensus,
    relative_layers_7,
    strip_eos_tail,
)


DEFAULT_MODEL = "cyankiwi/granite-4.0-h-tiny-AWQ-4bit"
DEFAULT_OUT = ROOT / "runs" / "v5-granite-h-tiny"
PROBE_DOMAINS: Tuple[Tuple[str, int, int], ...] = (
    ("math", 100, 512),
    ("gsm_symbolic_calc", 100, 320),
    ("mmlu_pro", 100, 320),
    ("C", 50, 96),
)


class _Dummy:
    def to(self, *args, **kwargs):
        return self


def _discover_layer_sets(cfg: Any) -> Tuple[int, List[int], List[int], List[int], int]:
    L = int(getattr(cfg, "num_hidden_layers", 40))
    ltypes = list(getattr(cfg, "layer_types", []) or [])
    mamba_all = [i for i, t in enumerate(ltypes) if str(t).lower() == "mamba"] if ltypes else list(range(L))
    if len(mamba_all) >= 4:
        m_idxs = [
            mamba_all[len(mamba_all) // 4],
            mamba_all[len(mamba_all) // 2],
            mamba_all[(3 * len(mamba_all)) // 4],
            mamba_all[-1],
        ]
        mamba_layers = sorted(set(m_idxs))
    else:
        mamba_layers = mamba_all
    concept_layers = relative_layers_7(L)
    moe_layers = list(mamba_layers)
    top_k = int(getattr(cfg, "num_experts_per_tok", 6))
    return L, concept_layers, mamba_layers, moe_layers, top_k


def _encode_chat(tok: Any, prompts: Sequence[str], max_prompt_len: int = 1400) -> List[Tuple[List[int], int]]:
    out: List[Tuple[List[int], int]] = []
    for p in prompts:
        txt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]
        out.append((ids, max(0, len(ids) - 1)))
    return out


def _gpu_vram_str() -> str:
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip()
    except Exception:
        return "n/a"


def _make_synthetic_shared_mlp_lora(model_id: str, dst_dir: Path, cfg: Any, *, zero_b: bool = True, r: int = 8) -> Path:
    """Create a tiny valid PEFT LoRA targeting Granite-4.0-H-Tiny's BF16 `shared_mlp` layers."""
    from safetensors.torch import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    d_model = int(cfg.hidden_size)
    h_sh = int(getattr(cfg, "shared_intermediate_size", 1024))
    tensors: Dict[str, torch.Tensor] = {}
    g = torch.Generator().manual_seed(42)
    for li in range(int(cfg.num_hidden_layers)):
        # GraniteMoeSharedMLP: input_linear (d_model -> 2*h_sh), output_linear (h_sh -> d_model)
        a_in = (torch.randn(r, d_model, generator=g) * 0.01).to(torch.bfloat16)
        b_in = torch.zeros(2 * h_sh, r, dtype=torch.bfloat16) if zero_b else (torch.randn(2 * h_sh, r, generator=g) * 0.02).to(torch.bfloat16)
        tensors[f"base_model.model.model.layers.{li}.shared_mlp.input_linear.lora_A.weight"] = a_in
        tensors[f"base_model.model.model.layers.{li}.shared_mlp.input_linear.lora_B.weight"] = b_in
        a_out = (torch.randn(r, h_sh, generator=g) * 0.01).to(torch.bfloat16)
        b_out = torch.zeros(d_model, r, dtype=torch.bfloat16) if zero_b else (torch.randn(d_model, r, generator=g) * 0.02).to(torch.bfloat16)
        tensors[f"base_model.model.model.layers.{li}.shared_mlp.output_linear.lora_A.weight"] = a_out
        tensors[f"base_model.model.model.layers.{li}.shared_mlp.output_linear.lora_B.weight"] = b_out
    save_file(tensors, str(dst_dir / "adapter_model.safetensors"))
    adapter_cfg = dict(
        base_model_name_or_path=model_id,
        bias="none",
        fan_in_fan_out=False,
        inference_mode=True,
        lora_alpha=2 * r,
        lora_dropout=0.0,
        peft_type="LORA",
        r=r,
        target_modules=["input_linear", "output_linear"],
        task_type="CAUSAL_LM",
    )
    (dst_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
    return dst_dir


def _build_engine(args: argparse.Namespace, tok: Any):
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    extra_kw: Dict[str, Any] = {}
    if args.mamba_ssm_cache_dtype:
        extra_kw["mamba_ssm_cache_dtype"] = str(args.mamba_ssm_cache_dtype)
    if args.mamba_cache_mode:
        extra_kw["mamba_cache_mode"] = str(args.mamba_cache_mode)
    if getattr(args, "max_num_batched_tokens", 0) > 0:
        extra_kw["max_num_batched_tokens"] = int(args.max_num_batched_tokens)
    return ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=int(args.max_model_len),
        max_num_seqs=int(args.max_num_seqs),
        top_k=20,
        enable_prefix_caching=False,
        enable_lora=bool(args.enable_lora),
        max_loras=2,
        max_lora_rank=16,
        enforce_eager=True,
        gpu_mem_headroom_gb=float(args.gpu_mem_headroom_gb),
        extra_vllm_kwargs=extra_kw or None,
    )


def phase_hw_probe(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoConfig, AutoTokenizer
    from vllm.lora.request import LoRARequest

    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    eos_id = tok.eos_token_id
    L, c_layers, m_layers, r_layers, top_k = _discover_layer_sets(cfg)
    print(f"=== [HW PROBE] {args.model} | L={L}, d={cfg.hidden_size}, E={cfg.num_local_experts} (top-{top_k}) ===", flush=True)
    print(f"  concept_layers={c_layers} | mamba_layers={m_layers} | moe_layers={r_layers} | eos_id={eos_id}", flush=True)
    print(f"  VRAM before load: {_gpu_vram_str()}", flush=True)

    eng = _build_engine(args, tok)
    try:
        eng.acquire()
        print(f"  VRAM after acquire: {_gpu_vram_str()}", flush=True)
        eng.enable_concept_tap(c_layers, chunk_size=6, capture_prompt_end=True)
        eng.enable_mamba_tap(m_layers, chunk_size=6)
        eng.enable_moe_tap(r_layers, chunk_size=6, top_k=top_k)

        prompts = [
            "Solve step by step: If 7x - 3 = 25, what is x?",
            "What is the capital of Japan? Answer in one word.",
            "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?",
            "Write a Python function to check if a string is a palindrome.",
        ]
        enc = _encode_chat(tok, prompts, max_prompt_len=1024)
        t0 = time.time()
        outs, concepts, proprio = eng.generate_routed(
            enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=128, eos_id=eos_id,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        dt = time.time() - t0
        m_taps, r_taps = eng.pop_mamba_and_moe_taps()
        n_toks = sum(len(x[0][0]) for x in outs)
        print(f"  VRAM during/after gen: {_gpu_vram_str()} | tok/s={n_toks/max(1e-3,dt):.1f} ({n_toks} toks in {dt:.1f}s)", flush=True)

        for i in range(len(prompts)):
            txt_snip = outs[i][0][2].replace("\n", " ")[:90]
            c0 = concepts[i]
            m0 = m_taps[i]
            r0 = r_taps[i]
            c_ok = isinstance(c0, dict) and all(c0.get(li) is not None and bool(torch.isfinite(c0[li].float()).all()) for li in c_layers)
            m_ok = isinstance(m0, dict) and all(m0.get(li) is not None and m0[li]["final"] is not None for li in m_layers)
            r_ok = isinstance(r0, dict) and all(r0.get(li) is not None and r0[li]["mean_probs"] is not None for li in r_layers)
            print(f"  [p{i}] ntok={len(outs[i][0][0]):3d} concept_ok={c_ok} mamba_ok={m_ok} moe_ok={r_ok} | {txt_snip!r}", flush=True)
            if i == 0 and m_ok:
                li0 = m_layers[-1]
                me = m0[li0]
                print(
                    f"    Mamba L{li0}: beat_hn={tuple(me['beat_head_norms'].shape)} "
                    f"beat_sc={tuple(me['beat_state_chan'].shape)} beat_sh={tuple(me['beat_state_hdim'].shape)} "
                    f"final_dyn={[round(float(v), 4) for v in me['final'][3].tolist()]}",
                    flush=True,
                )
            if i == 0 and r_ok:
                li0 = r_layers[-1]
                re = r0[li0]
                print(
                    f"    MoE   L{li0}: mean_probs={tuple(re['mean_probs'].shape)} "
                    f"beat_dyn_mean={[round(float(v), 4) for v in re['beat_dyn'].float().mean(dim=0).tolist()]}",
                    flush=True,
                )

        if args.enable_lora:
            with tempfile.TemporaryDirectory() as td:
                z_dir = _make_synthetic_shared_mlp_lora(args.model, Path(td) / "lora_zero", cfg, zero_b=True, r=8)
                nz_dir = _make_synthetic_shared_mlp_lora(args.model, Path(td) / "lora_nz", cfg, zero_b=False, r=8)
                lr_zero = LoRARequest("zero_sh", 1, str(z_dir))
                lr_nz = LoRARequest("nz_sh", 2, str(nz_dir))
                eng.disable_concept_tap()
                eng.disable_mamba_tap()
                eng.disable_moe_tap()
                base_out = eng.generate_routed(enc[:2], [(None, 0.0)] * 2, n=1, temperature=0.0, max_tokens=48, eos_id=eos_id)
                zero_out = eng.generate_routed(enc[:2], [(None, 0.0)] * 2, n=1, temperature=0.0, max_tokens=48, eos_id=eos_id, lora_requests=[lr_zero, lr_zero])
                nz_out = eng.generate_routed(enc[:2], [(None, 0.0)] * 2, n=1, temperature=0.0, max_tokens=48, eos_id=eos_id, lora_requests=[lr_nz, lr_nz])
                z_match = [base_out[i][0][0] == zero_out[i][0][0] for i in range(2)]
                nz_diff = [base_out[i][0][0] != nz_out[i][0][0] for i in range(2)]
                print(f"  LoRA check (`shared_mlp` input_linear+output_linear): zero_B_exact_match={z_match} nonzero_B_changed={nz_diff}", flush=True)
    finally:
        try:
            eng.release()
        except Exception:
            pass
    print("HW_PROBE_DONE", flush=True)


# ---------------------------------------------------------------------------
# Feature extraction & strictly zero-leakage 5-fold OOF ablations (CPU)
# ---------------------------------------------------------------------------

def _safe_mean_std(x: Optional[torch.Tensor]) -> List[float]:
    if x is None or x.numel() == 0:
        return [0.0, 0.0]
    xf = x.float()
    return [float(xf.mean().item()), float(xf.std(unbiased=False).item())]


def _cand_hidden_summary(concepts: Optional[Dict[int, Any]], c_layers: Sequence[int]) -> torch.Tensor:
    feats: List[float] = []
    for li in c_layers:
        t = concepts.get(int(li)) if isinstance(concepts, dict) else None
        if t is None or t.numel() == 0:
            feats.extend([0.0] * 6)
            continue
        tf = t.float()
        norms = torch.linalg.vector_norm(tf, dim=-1)
        u = F.normalize(tf, dim=-1)
        if tf.shape[0] >= 2:
            step_cos = (u[1:] * u[:-1]).sum(dim=-1)
            c_m, c_s = float(step_cos.mean()), float(step_cos.std(unbiased=False))
            p2f = float((u[0] * u[-1]).sum())
            drift_l = float(torch.linalg.vector_norm(u[-1] - u[0]))
        else:
            c_m, c_s, p2f, drift_l = 1.0, 0.0, 1.0, 0.0
        feats.extend([math.log1p(float(norms.mean())), math.log1p(float(norms.std(unbiased=False))), c_m, c_s, p2f, drift_l])
    return torch.tensor(feats, dtype=torch.float32)


def _cand_mamba_summary(m_tap: Optional[Dict[int, Any]], m_layers: Sequence[int]) -> torch.Tensor:
    feats: List[float] = []
    for li in m_layers:
        e = m_tap.get(int(li)) if isinstance(m_tap, dict) else None
        if not isinstance(e, dict) or e.get("final") is None:
            feats.extend([0.0] * 14)
            continue
        fin_hn, fin_sc, fin_sh, fin_dy = e["final"]
        pe = e.get("prompt_end")
        bd = e.get("beat_dyn")
        feats.extend([float(x) for x in fin_dy.float().tolist()])  # 6 dims
        if bd is not None and bd.numel() > 0:
            bdf = bd.float()
            feats.extend([float(bdf[:, 0].mean()), float(bdf[:, 1].mean()), float(bdf[:, 3].mean()), float(bdf[:, 4].mean())])  # 4 dims
        else:
            feats.extend([0.0] * 4)
        if pe is not None:
            pe_hn, pe_sc, pe_sh, _ = pe
            p_hn_f = pe_hn.float()
            f_hn_f = fin_hn.float()
            d_rel = float(torch.linalg.vector_norm(f_hn_f - p_hn_f) / max(1e-6, float(torch.linalg.vector_norm(p_hn_f))))
            c_hn = float(F.cosine_similarity(f_hn_f.unsqueeze(0), p_hn_f.unsqueeze(0)).item())
            c_sc = float((fin_sc.float() * pe_sc.float()).sum().item())
            c_sh = float((fin_sh.float() * pe_sh.float()).sum().item())
            feats.extend([d_rel, c_hn, c_sc, c_sh])  # 4 dims
        else:
            feats.extend([0.0, 1.0, 1.0, 1.0])
    return torch.tensor(feats, dtype=torch.float32)


def _cand_moe_summary(r_tap: Optional[Dict[int, Any]], r_layers: Sequence[int]) -> torch.Tensor:
    feats: List[float] = []
    for li in r_layers:
        e = r_tap.get(int(li)) if isinstance(r_tap, dict) else None
        if not isinstance(e, dict) or e.get("beat_dyn") is None:
            feats.extend([0.0] * 10)
            continue
        bd = e["beat_dyn"].float()  # (K, 4): [ent, top1, topk_mass, drift]
        feats.extend([
            float(bd[:, 0].mean()), float(bd[:, 0].std(unbiased=False)),
            float(bd[:, 1].mean()), float(bd[:, 2].mean()),
            float(bd[:, 3].mean()), float(bd[:, 3].max()),
            float(bd[-1, 0]), float(bd[-1, 3]),
        ])  # 8 dims
        mp = e.get("mean_probs")
        pp = e.get("prompt_end_probs")
        if mp is not None and pp is not None:
            c_pd = float(F.cosine_similarity(mp.float().unsqueeze(0), pp.float().unsqueeze(0)).item())
            m_ent = float(-(mp.float() * torch.log(mp.float().clamp_min(1e-9))).sum().item())
            feats.extend([c_pd, m_ent])  # 2 dims
        else:
            feats.extend([1.0, 0.0])
    return torch.tensor(feats, dtype=torch.float32)


def _pairwise_consensus_feats(vecs: List[Optional[torch.Tensor]]) -> torch.Tensor:
    """Permutation-equivariant within-question cosine consensus: [mean, max, z_mean, draft_sim] per cand."""
    M = len(vecs)
    valid = [v is not None and v.numel() > 0 for v in vecs]
    S = torch.zeros(M, M, dtype=torch.float32)
    for i in range(M):
        if not valid[i]:
            continue
        ui = F.normalize(vecs[i].float(), dim=-1)
        S[i, i] = 1.0
        for j in range(i + 1, M):
            if not valid[j]:
                continue
            uj = F.normalize(vecs[j].float(), dim=-1)
            cv = float((ui * uj).sum().item())
            S[i, j] = cv
            S[j, i] = cv
    out = torch.zeros(M, 4, dtype=torch.float32)
    if M > 1:
        for i in range(M):
            if not valid[i]:
                continue
            o = [S[i, j].item() for j in range(M) if j != i and valid[j]]
            if o:
                out[i, 0] = sum(o) / len(o)
                out[i, 1] = max(o)
            out[i, 3] = S[i, 0] if valid[0] else 0.0
    vm = torch.tensor(valid, dtype=torch.bool)
    if int(vm.sum().item()) > 1:
        sub = out[vm, 0]
        sd = sub.std(unbiased=False).clamp_min(1e-4)
        out[vm, 2] = (sub - sub.mean()) / sd
    return out


def _ridge_oof_auroc(X: torch.Tensor, y: torch.Tensor, lam: float = 50.0, n_folds: int = 5) -> float:
    N = int(X.shape[0])
    if int(y.sum().item()) in (0, N):
        return 0.5
    Xf = torch.nan_to_num(X.float(), nan=0.0, posinf=6.0, neginf=-6.0)
    yf = y.float()
    oof = torch.zeros(N, dtype=torch.float32)
    for f in range(n_folds):
        va = torch.tensor([(i % n_folds) == f for i in range(N)], dtype=torch.bool)
        tr = ~va
        mu = Xf[tr].mean(dim=0)
        sd = Xf[tr].std(dim=0, unbiased=False).clamp_min(1e-3)
        Xtr = ((Xf[tr] - mu) / sd).clamp(-6.0, 6.0)
        Xva = ((Xf[va] - mu) / sd).clamp(-6.0, 6.0)
        Xa = torch.cat([Xtr, torch.ones(Xtr.shape[0], 1)], dim=1)
        Xv = torch.cat([Xva, torch.ones(Xva.shape[0], 1)], dim=1)
        G = Xa.T @ Xa
        G[:-1, :-1] += lam * torch.eye(Xtr.shape[1])
        G[-1, -1] += 1e-2
        w = torch.linalg.solve(G, Xa.T @ (2.0 * yf[tr] - 1.0))
        oof[va] = Xv @ w
    return float(auroc_score(y, oof))


def _listwise_oof_select(X_qmc: torch.Tensor, Y_ok: torch.Tensor, lam: float = 20.0, n_folds: int = 5) -> Dict[str, Any]:
    """5-fold OOF linear candidate scorer trained with ListNet cross-entropy on mixed questions."""
    Q, M, D = X_qmc.shape
    Xf = torch.nan_to_num(X_qmc.float(), nan=0.0, posinf=6.0, neginf=-6.0)
    logits_oof = torch.zeros(Q, M, dtype=torch.float32)
    for f in range(n_folds):
        va = torch.tensor([(i % n_folds) == f for i in range(Q)], dtype=torch.bool)
        tr = ~va
        mu = Xf[tr].reshape(-1, D).mean(dim=0)
        sd = Xf[tr].reshape(-1, D).std(dim=0, unbiased=False).clamp_min(1e-3)
        Xtr = ((Xf[tr] - mu) / sd).clamp(-6.0, 6.0)
        Xva = ((Xf[va] - mu) / sd).clamp(-6.0, 6.0)
        mix = Y_ok[tr].any(dim=1) & (~Y_ok[tr].all(dim=1))
        if int(mix.sum().item()) < 5:
            continue
        Xm = Xtr[mix]
        Ym = Y_ok[tr][mix].float()
        tgt = Ym / Ym.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        # Small L2-regularized ListNet convex optimization
        w = torch.zeros(D, requires_grad=True)
        b_d = torch.zeros(1, requires_grad=True)  # learned draft margin
        opt = torch.optim.LBFGS([w, b_d], lr=0.5, max_iter=40, line_search_fn="strong_wolfe")
        wd = float(lam) / float(max(1, Xm.shape[0]))
        def _closure():
            opt.zero_grad()
            lg = (Xm @ w)
            lg = lg.clone()
            lg[:, 0] = lg[:, 0] + b_d
            loss = -(tgt * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 0.5 * wd * (w * w).sum()
            loss.backward()
            return loss
        opt.step(_closure)
        with torch.no_grad():
            lv = Xva @ w
            lv[:, 0] = lv[:, 0] + b_d
            logits_oof[va] = lv
    picks = logits_oof.argmax(dim=-1)
    dok = Y_ok[:, 0]
    pok = Y_ok.gather(1, picks.unsqueeze(1)).squeeze(1)
    g = int((pok & ~dok).sum().item())
    l = int((~pok & dok).sum().item())
    orc = int((~dok & Y_ok[:, 1:].any(dim=1)).sum().item())
    return dict(resc=g, dam=l, net=g - l, oracle=orc, ratio=(g / max(1, l)), cap=(g - l) / max(1, orc))


def _analyze_probe_harvest(data: Dict[str, Any], out_dir: Path) -> None:
    c_layers = data["concept_layers"]
    m_layers = data["mamba_layers"]
    r_layers = data["moe_layers"]
    rows_real: List[Dict[str, Any]] = data["real_rows"]
    rows_c: List[Dict[str, Any]] = data["c_rows"]

    Q = len(rows_real)
    M = 5  # draft + 4 samples

    # Stage-1 feature matrices for derailment (Organ 1A) & C safeguard
    f_prop_l, f_hid_l, f_mam_l, f_moe_l = [], [], [], []
    y_fail_l, y_resc_l = [], []
    # Candidate-level matrices (Q, M, D) for Pass@5 selection
    c_prop, c_hid, c_mam, c_moe, c_idf = [], [], [], [], []
    Y_ok = torch.zeros(Q, M, dtype=torch.bool)
    pure_idf_picks, pure_mam_picks = [], []

    for qi, row in enumerate(rows_real):
        cands = row["cands"]
        mt = int(row["max_tok"])
        dok = bool(cands[0]["ok"])
        y_fail_l.append(not dok)
        y_resc_l.append((not dok) and any(bool(c["ok"]) for c in cands[1:]))
        for m in range(M):
            Y_ok[qi, m] = bool(cands[m]["ok"])

        pr_m = [extract_proprio_features(c["proprio"], max_tokens=mt) for c in cands]
        hi_m = [_cand_hidden_summary(c["concepts"], c_layers) for c in cands]
        ma_m = [_cand_mamba_summary(c["mamba"], m_layers) for c in cands]
        mo_m = [_cand_moe_summary(c["moe"], r_layers) for c in cands]

        f_prop_l.append(pr_m[0])
        f_hid_l.append(hi_m[0])
        f_mam_l.append(ma_m[0])
        f_moe_l.append(mo_m[0])

        # Within-question consensus features across M=5 candidates
        hid_last_v = [c["concepts"].get(c_layers[-1])[-1] if (isinstance(c["concepts"], dict) and c["concepts"].get(c_layers[-1]) is not None and c["concepts"].get(c_layers[-1]).numel() > 0) else None for c in cands]
        mam_sc_v = [c["mamba"].get(m_layers[-1])["final"][1] if (isinstance(c["mamba"], dict) and isinstance(c["mamba"].get(m_layers[-1]), dict) and c["mamba"].get(m_layers[-1]).get("final") is not None) else None for c in cands]
        mam_hn_v = [c["mamba"].get(m_layers[-1])["final"][0] if (isinstance(c["mamba"], dict) and isinstance(c["mamba"].get(m_layers[-1]), dict) and c["mamba"].get(m_layers[-1]).get("final") is not None) else None for c in cands]
        mam_sh_v = [c["mamba"].get(m_layers[-1])["final"][2] if (isinstance(c["mamba"], dict) and isinstance(c["mamba"].get(m_layers[-1]), dict) and c["mamba"].get(m_layers[-1]).get("final") is not None) else None for c in cands]
        moe_mp_v = [c["moe"].get(r_layers[-1])["mean_probs"] if (isinstance(c["moe"], dict) and isinstance(c["moe"].get(r_layers[-1]), dict) and c["moe"].get(r_layers[-1]).get("mean_probs") is not None) else None for c in cands]

        hc = _pairwise_consensus_feats(hid_last_v)
        mc_sc = _pairwise_consensus_feats(mam_sc_v)
        mc_hn = _pairwise_consensus_feats(mam_hn_v)
        mc_sh = _pairwise_consensus_feats(mam_sh_v)
        rc_mp = _pairwise_consensus_feats(moe_mp_v)

        tids = [c["tail_ids"] for c in cands]
        tf, _ = _compute_tail_token_consensus(tids, torch.ones(M, dtype=torch.bool), torch.zeros(M, dtype=torch.bool), 0, min(3, M - 1))

        pure_idf_picks.append(int(tf[:, 0].argmax().item()))
        pure_mam_picks.append(int(((mc_sc[:, 0] + mc_hn[:, 0] + mc_sh[:, 0]) / 3.0).argmax().item()))

        c_prop.append(torch.stack(pr_m, dim=0))
        c_hid.append(torch.cat([torch.stack(hi_m, dim=0), hc], dim=-1))
        c_mam.append(torch.cat([torch.stack(ma_m, dim=0), mc_sc, mc_hn, mc_sh], dim=-1))
        c_moe.append(torch.cat([torch.stack(mo_m, dim=0), rc_mp], dim=-1))
        c_idf.append(tf)

    Fp, Fh, Fm, Fr = torch.stack(f_prop_l), torch.stack(f_hid_l), torch.stack(f_mam_l), torch.stack(f_moe_l)
    y_fail = torch.tensor(y_fail_l, dtype=torch.bool)
    y_resc = torch.tensor(y_resc_l, dtype=torch.bool)

    Xp, Xh, Xm, Xr, Xi = torch.stack(c_prop), torch.stack(c_hid), torch.stack(c_mam), torch.stack(c_moe), torch.stack(c_idf)

    # Safeguard C separation features (50 C vs 300 real)
    cp_c = torch.stack([extract_proprio_features(r["cands"][0]["proprio"], max_tokens=int(r["max_tok"])) for r in rows_c])
    ch_c = torch.stack([_cand_hidden_summary(r["cands"][0]["concepts"], c_layers) for r in rows_c])
    cm_c = torch.stack([_cand_mamba_summary(r["cands"][0]["mamba"], m_layers) for r in rows_c])
    cr_c = torch.stack([_cand_moe_summary(r["cands"][0]["moe"], r_layers) for r in rows_c])
    y_c = torch.cat([torch.ones(len(rows_c), dtype=torch.bool), torch.zeros(Q, dtype=torch.bool)])

    lines = [
        "=" * 92,
        f"GRANITE-4.0-H-TINY (7B/1B Mamba-2 + MoE) LIVE STATE SIGNAL PROBE | Q={Q} + C={len(rows_c)}",
        "=" * 92,
        f"  concept_layers={c_layers} | mamba_layers={m_layers} | moe_layers={r_layers}",
        f"  draft_ok={int(Y_ok[:, 0].sum())}/{Q} | pass@5={int(Y_ok.any(1).sum())}/{Q} | rescuable={int(y_resc.sum())}",
        "",
        "  --- Per-domain Pass@5 reach ---",
    ]
    for dname in ("math", "gsm_symbolic_calc", "mmlu_pro"):
        idx = [i for i, r in enumerate(rows_real) if r["domain"] == dname]
        if idx:
            sub = Y_ok[idx]
            lines.append(f"    {dname:18s} n={len(idx):3d}: draft={int(sub[:,0].sum()):3d} | pass@5={int(sub.any(1).sum()):3d} | resc={int((~sub[:,0] & sub[:,1:].any(1)).sum()):3d}")
    lines.append(f"    {'C':18s} n={len(rows_c):3d}: draft={sum(bool(r['cands'][0]['ok']) for r in rows_c):3d}")

    lines.extend(["", "  --- 1. Derailment / Failure Sensor (5-fold OOF AUROC, Organ 1A) ---"])
    for nm, Fmat in [
        ("Proprio (22d)", Fp),
        ("Hidden h_l (7L)", Fh),
        ("Mamba-2 SSM State S_t (4L)", Fm),
        ("MoE Router Entropy/Drift", Fr),
        ("Mamba-2 + MoE", torch.cat([Fm, Fr], dim=-1)),
        ("Hidden + Proprio", torch.cat([Fh, Fp], dim=-1)),
        ("Full Fusion (All)", torch.cat([Fp, Fh, Fm, Fr], dim=-1)),
    ]:
        af = _ridge_oof_auroc(Fmat, y_fail)
        ar = _ridge_oof_auroc(Fmat, y_resc)
        lines.append(f"    {nm:28s}: fail_AUROC={af:.4f} | y_resc_AUROC={ar:.4f}")

    lines.extend(["", "  --- 2. Pass@5 Candidate Selection (5-fold OOF ListNet, zero leakage) ---"])
    for nm, Xmat in [
        ("Proprio", Xp),
        ("Hidden h_l + cons", Xh),
        ("Mamba-2 S_T + cons", Xm),
        ("MoE Router + cons", Xr),
        ("IDF Tail-Token (v2.1)", Xi),
        ("Mamba-2 + MoE", torch.cat([Xm, Xr], dim=-1)),
        ("Hidden + IDF", torch.cat([Xh, Xi], dim=-1)),
        ("Mamba-2 + MoE + IDF", torch.cat([Xm, Xr, Xi], dim=-1)),
        ("Full Fusion (All)", torch.cat([Xp, Xh, Xm, Xr, Xi], dim=-1)),
    ]:
        rs = _listwise_oof_select(Xmat, Y_ok)
        lines.append(f"    {nm:24s}: +{rs['resc']:2d}/-{rs['dam']:2d} net={rs['net']:+3d} ratio={rs['ratio']:.2f} cap={rs['cap']*100:4.1f}% (oracle={rs['oracle']})")

    for nm, pks in [("PURE S_idf6 vote (0p)", pure_idf_picks), ("PURE Mamba-2 S_T vote (0p)", pure_mam_picks)]:
        pt = torch.tensor(pks, dtype=torch.long)
        dok = Y_ok[:, 0]
        pok = Y_ok.gather(1, pt.unsqueeze(1)).squeeze(1)
        g = int((pok & ~dok).sum().item())
        l = int((~pok & dok).sum().item())
        orc = int((~dok & Y_ok[:, 1:].any(1)).sum().item())
        lines.append(f"    {nm:24s}: +{g:2d}/-{l:2d} net={g-l:+3d} ratio={g/max(1,l):.2f} cap={(g-l)/max(1,orc)*100:4.1f}% (oracle={orc})")

    lines.extend(["", "  --- 3. Safeguard C Separation (50 C vs 300 reasoning, 5-fold OOF AUROC) ---"])
    for nm, Ac, Ar in [
        ("Proprio", cp_c, Fp),
        ("Hidden h_l", ch_c, Fh),
        ("Mamba-2 SSM State S_t", cm_c, Fm),
        ("MoE Router", cr_c, Fr),
        ("Mamba-2 + MoE", torch.cat([cm_c, cr_c], dim=-1), torch.cat([Fm, Fr], dim=-1)),
        ("Full Fusion", torch.cat([cp_c, ch_c, cm_c, cr_c], dim=-1), torch.cat([Fp, Fh, Fm, Fr], dim=-1)),
    ]:
        ac = _ridge_oof_auroc(torch.cat([Ac, Ar], dim=0), y_c, lam=20.0)
        lines.append(f"    {nm:24s}: C_vs_Real_AUROC={ac:.4f}")

    report = "\n".join(lines) + "\n"
    (out_dir / "mamba_probe_report.txt").write_text(report, encoding="utf-8")
    print(report, flush=True)


def phase_signal_probe(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoConfig, AutoTokenizer
    from colony_world.tools import v3_mole_colony_select as mcs

    harvest_path = out_dir / "probe_harvest.pt"
    if harvest_path.exists() and not args.force:
        print(f"Reusing {harvest_path} (pass --force to re-harvest)", flush=True)
        _analyze_probe_harvest(torch.load(harvest_path, map_location="cpu", weights_only=False), out_dir)
        return

    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    eos_id = tok.eos_token_id
    L, c_layers, m_layers, r_layers, top_k = _discover_layer_sets(cfg)

    pool_map = mcs._pool(ROOT / "runs", 0)
    eng = _build_engine(args, tok)
    vpool = ThreadPoolExecutor(max_workers=2)
    real_rows: List[Dict[str, Any]] = []
    c_rows: List[Dict[str, Any]] = []
    t0 = time.time()
    n_samp = 4
    bs_q = 4  # 4 * 5 = 20 seqs queued, max_num_seqs=16 -> rock-solid under WDDM!

    try:
        eng.acquire()
        eng.enable_concept_tap(c_layers, chunk_size=6, capture_prompt_end=True)
        eng.enable_mamba_tap(m_layers, chunk_size=6)
        eng.enable_moe_tap(r_layers, chunk_size=6, top_k=top_k)

        for dname, n_q, mt_cap in PROBE_DOMAINS:
            items = list(pool_map[dname][:n_q])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            prompts = [it["prompt"] for it in items]
            enc = _encode_chat(tok, prompts, max_prompt_len=int(args.max_model_len) - mt_cap - 32)
            td = time.time()
            dom_rows: List[Dict[str, Any]] = []

            k_tot = 1 if dname == "C" else (1 + n_samp)
            for b0 in range(0, len(items), bs_q):
                sub = list(range(b0, min(len(items), b0 + bs_q)))
                b_enc = [enc[i] for i in sub for _ in range(k_tot)]
                b_temps = [0.0 if j == 0 else 0.75 for _ in sub for j in range(k_tot)]
                b_top_ps = [1.0 if j == 0 else 0.95 for _ in sub for j in range(k_tot)]
                b_seeds = [0 if j == 0 else (42 + b0 + j) for _ in sub for j in range(k_tot)]
                b_golds = [golds[i] for i in sub for _ in range(k_tot)]

                outs, concepts, proprio = eng.generate_routed(
                    b_enc, [(None, 0.0)] * len(b_enc), n=1,
                    temperature=b_temps, top_p=b_top_ps, seed=b_seeds,
                    max_tokens=mt_cap, eos_id=eos_id,
                    return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                m_taps, r_taps = eng.pop_mamba_and_moe_taps()
                oks = list(vpool.submit(verify_answers_batch, [x[0][2] for x in outs], b_golds, ver).result())

                for si, qi in enumerate(sub):
                    cands = []
                    for j in range(k_tot):
                        idx = si * k_tot + j
                        cands.append(dict(
                            ok=bool(oks[idx]),
                            tail_ids=strip_eos_tail(outs[idx][0][0], eos_id=eos_id),
                            ntok=len(outs[idx][0][0]),
                            proprio=proprio[idx][0],
                            concepts=concepts[idx],
                            mamba=m_taps[idx],
                            moe=r_taps[idx],
                        ))
                    dom_rows.append(dict(domain=dname, max_tok=mt_cap, cands=cands))
            if dname == "C":
                c_rows.extend(dom_rows)
            else:
                real_rows.extend(dom_rows)
            d_ok = sum(bool(r["cands"][0]["ok"]) for r in dom_rows)
            p_ok = sum(any(bool(c["ok"]) for c in r["cands"]) for r in dom_rows)
            print(f"  [signal_probe {dname:18s}] Q={len(dom_rows):3d} | draft={d_ok:3d} | pass@{k_tot}={p_ok:3d} | {time.time()-td:.1f}s | VRAM={_gpu_vram_str()}", flush=True)
    finally:
        vpool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass

    data = dict(
        model=args.model,
        concept_layers=c_layers,
        mamba_layers=m_layers,
        moe_layers=r_layers,
        real_rows=real_rows,
        c_rows=c_rows,
        elapsed_s=round(time.time() - t0, 1),
    )
    torch.save(data, harvest_path)
    print(f"Saved {harvest_path} in {data['elapsed_s']:.1f}s", flush=True)
    _analyze_probe_harvest(data, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["hw_probe", "signal_probe", "analyze"], default="hw_probe")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--gpu-mem-headroom-gb", type=float, default=0.95)
    ap.add_argument("--mamba-ssm-cache-dtype", default="float16")
    ap.add_argument("--mamba-cache-mode", default="")
    ap.add_argument("--enable-lora", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "hw_probe":
        phase_hw_probe(args, out_dir)
    elif args.phase == "signal_probe":
        phase_signal_probe(args, out_dir)
    else:
        _analyze_probe_harvest(torch.load(out_dir / "probe_harvest.pt", map_location="cpu", weights_only=False), out_dir)


if __name__ == "__main__":
    main()
