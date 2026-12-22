"""v6 Phase 4B (Concept-MoLE + Null Expert) & Phase 4C (Ley 18 + Green/Yellow/Red Cascade + Mobile Colony).

Reuses the repo's proven building blocks with ZERO duplication:
  - `ConceptGatedRouter`, `MoLELinearWrapper`, `attach_concept_mole`, `export_lossless_mole_adapters` (`concept_mole.py`)
  - `NullExpertMoEBundle`, `extract_early_router_features` (`colony_serving/null_expert_moe.py`)
  - `Ley18SilenceGuard`, `CASCADE_GREEN/YELLOW_COMMIT/YELLOW_TO_RED/RED` (`cascade_retina_v2.py`)
  - `SeedCodeSymbiontColony` (`seed_code_colony.py`, 128 mobile agents migrating across `LAYERS_7`)
"""
from __future__ import annotations

import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from colony_serving import NullExpertMoEBundle
from colony_serving.null_expert_moe import extract_early_router_features
from colony_world.benchmarks import verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy, _unwrap_backbone_and_head
from colony_world.tools.v3_e3_scaled_consolidation import _lcp_len, _pair_suffix_logprob_and_nll

from .cascade_retina_v2 import (
    CASCADE_GREEN,
    CASCADE_RED,
    CASCADE_YELLOW_COMMIT,
    CASCADE_YELLOW_TO_RED,
    DEFAULT_LEY18_MARGIN,
    Ley18SilenceGuard,
)
from .concept_mole import (
    ConceptGatedRouter,
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
    mole_load_balance_loss,
    relative_tap_layers,
)
from .entropy_pivots import extract_entropy_validation_features
from .mobile_colony import (
    D_GLOB_COMMIT,
    D_GLOB_SINGLE,
    compress_concept_seq,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
    fit_multilayer_compressor,
    fit_multilayer_passing_manifold,
)
from .seed_code_colony import SeedCodeColonyConfig, SeedCodeSymbiontColony
from .selector_v2 import LAYERS_7, _compute_tail_token_consensus, strip_eos_tail

MOLE_CHUNK_SIZE = 6
CONCEPT_CHUNK = 8
REM_SCHEDULE_6 = ("joint", "joint", "joint", "single", "joint", "joint")
D_GLOB_SINGLE_ENT = D_GLOB_SINGLE + 12     # 34
D_GLOB_COMMIT_ENT = D_GLOB_COMMIT + 13     # 43


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _get_eos_id(tok) -> int:
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    return int(tok.eos_token_id) if (im_end is None or im_end < 0) else int(im_end)


def _make_vllm(model_dir: str, *, enable_lora: bool = False, max_loras: int = 4, max_lora_rank: int = 16, top_k: int = 20):
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    tok = AutoTokenizer.from_pretrained(model_dir)
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_dir,
        beta=0.0, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=top_k,
        enable_lora=enable_lora, max_loras=max_loras, max_lora_rank=max_lora_rank,
        log=lambda m: print(m, flush=True),
    )
    eng.acquire()
    return eng, tok


def _extract_ent_only(prop: Optional[torch.Tensor]) -> torch.Tensor:
    if prop is None or not isinstance(prop, torch.Tensor) or prop.numel() == 0:
        return torch.zeros(0, dtype=torch.float32)
    return torch.nan_to_num(prop.float().cpu()[:, 0], nan=0.0, posinf=10.0, neginf=0.0).clamp_min(0.0)


def _extract_layer_dict(c_entry: Any, layers: Sequence[int]) -> Dict[int, Optional[torch.Tensor]]:
    if isinstance(c_entry, dict):
        return {
            int(li): (c_entry[int(li)].to(torch.float16).cpu() if isinstance(c_entry.get(int(li)), torch.Tensor) else None)
            for li in layers
        }
    return {int(li): None for li in layers}


def decide_cascade_state(
    ley18_silenced: bool,
    trig_score: float,
    tau_yellow: float,
    tau_red: float,
    *,
    yellow_consensus: Optional[float] = None,
    tau_y_commit: float = 0.45,
) -> int:
    """Pure 3-state Green / Yellow / Red cascade decision (100% CPU, unit-testable)."""
    if ley18_silenced or float(trig_score) <= float(tau_yellow):
        return CASCADE_GREEN
    if float(trig_score) > float(tau_red):
        return CASCADE_RED
    if yellow_consensus is not None and float(yellow_consensus) >= float(tau_y_commit):
        return CASCADE_YELLOW_COMMIT
    return CASCADE_YELLOW_TO_RED


def tail_agreement_score(ids_a: Sequence[int], ids_b: Sequence[int], eos_id: Optional[int] = None) -> float:
    """Fast parser-free IDF tail token similarity in [0, 1] between two YELLOW expert rollouts."""
    ta = strip_eos_tail(ids_a, eos_id=eos_id, max_len=32)
    tb = strip_eos_tail(ids_b, eos_id=eos_id, max_len=32)
    if not ta or not tb:
        return 0.0
    is_g = torch.tensor([True, True], dtype=torch.bool)
    _, pair = _compute_tail_token_consensus([ta, tb], is_g, ~is_g, draft_pos=0, k_top=1)
    return float(pair[0, 1, 0].clamp(0.0, 1.0).item())


def _capture_mtp2_feats(
    eng,
    prompt_ids_list: Sequence[Sequence[int]],
    *,
    tap_layers: Sequence[int],
    d_model: int,
    eos_id: Optional[int],
) -> torch.Tensor:
    N = len(prompt_ids_list)
    if N == 0:
        return torch.zeros(0, len(tap_layers) * 5 * d_model + 2, dtype=torch.float16)
    feats: List[torch.Tensor] = []
    for b0 in range(0, N, 256):
        b1 = min(N, b0 + 256)
        enc = [(list(p), max(0, len(p) - 1)) for p in prompt_ids_list[b0:b1]]
        outs, concepts = eng.generate_routed(
            enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0,
            max_tokens=2 * MOLE_CHUNK_SIZE, eos_id=eos_id, return_concepts=True,
        )
        for j in range(len(enc)):
            g_ids, hit, _ = outs[j][0]
            dl = len(g_ids)
            feats.append(extract_early_router_features(
                concepts[j], tap_layers=list(tap_layers), mode="mtp2",
                eos_in_6=(bool(hit) and dl <= 6),
                eos_in_12=(bool(hit) and dl <= 12),
                d_model=d_model,
            ))
    return torch.stack(feats, dim=0).to(torch.float16).contiguous()


def _pair_weighted_suffix_logprob_and_nll(
    model: nn.Module,
    prompt_ids: Sequence[int],
    chosen_ids: Sequence[int],
    rejected_ids: Sequence[int],
    tok_weights: Optional[torch.Tensor],
    device: torch.device,
    *,
    skip_resp_prefix: int = 0,
    max_seq_len: int = 1024,
    chunk_size: int = 128,
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single batched `B=2` forward returning `(sum_logp_chosen, weighted_nll_chosen, sum_logp_rejected)`."""
    p_len = len(prompt_ids)
    fc = (list(prompt_ids) + list(chosen_ids))[:max_seq_len]
    fr = (list(prompt_ids) + list(rejected_ids))[:max_seq_len]
    rc = len(fc) - p_len
    rr = len(fr) - p_len
    if rc <= 0 or rr <= 0:
        z = torch.zeros((), device=device, dtype=torch.float32)
        return z, z, z
    sc = max(0, min(int(skip_resp_prefix), max(0, rc - 1)))
    sr = max(0, min(int(skip_resp_prefix), max(0, rr - 1)))
    Lmax = max(len(fc), len(fr))
    inp = torch.full((2, Lmax), int(pad_id), device=device, dtype=torch.long)
    attn = torch.zeros((2, Lmax), device=device, dtype=torch.long)
    inp[0, :len(fc)] = torch.tensor(fc, device=device, dtype=torch.long); attn[0, :len(fc)] = 1
    inp[1, :len(fr)] = torch.tensor(fr, device=device, dtype=torch.long); attn[1, :len(fr)] = 1

    backbone, lm_head = _unwrap_backbone_and_head(model)
    h = backbone(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
    hc_all = h[0, p_len - 1 + sc:len(fc) - 1, :]
    tc_all = inp[0, p_len + sc:len(fc)]
    hr_all = h[1, p_len - 1 + sr:len(fr) - 1, :]
    tr_all = inp[1, p_len + sr:len(fr)]

    nc = int(tc_all.numel())
    if tok_weights is not None and tok_weights.numel() > 0:
        wc_all = tok_weights[sc:sc + nc].to(device=device, dtype=torch.float32)
        if wc_all.numel() < nc:
            wc_all = torch.cat([wc_all, torch.ones(nc - wc_all.numel(), device=device, dtype=torch.float32)])
    else:
        wc_all = torch.ones(nc, device=device, dtype=torch.float32)
    w_sum = wc_all.sum().clamp_min(1e-6)
    use_ck = torch.is_grad_enabled() and h.requires_grad

    def _chunk_c(h_c, t_c, w_c):
        ce = F.cross_entropy(lm_head(h_c).float(), t_c, reduction="none")
        return ce.sum(), (ce * w_c).sum()

    def _chunk_r(h_r, t_r):
        return F.cross_entropy(lm_head(h_r).float(), t_r, reduction="sum")

    sum_ce_c = torch.zeros((), device=device, dtype=torch.float32)
    sum_wce_c = torch.zeros((), device=device, dtype=torch.float32)
    for s in range(0, nc, chunk_size):
        e = min(nc, s + chunk_size)
        a, b = _ckpt(_chunk_c, hc_all[s:e], tc_all[s:e], wc_all[s:e], use_reentrant=False) if use_ck else _chunk_c(hc_all[s:e], tc_all[s:e], wc_all[s:e])
        sum_ce_c = sum_ce_c + a
        sum_wce_c = sum_wce_c + b

    nr = int(tr_all.numel())
    sum_ce_r = torch.zeros((), device=device, dtype=torch.float32)
    for s in range(0, nr, chunk_size):
        e = min(nr, s + chunk_size)
        sum_ce_r = sum_ce_r + (_ckpt(_chunk_r, hr_all[s:e], tr_all[s:e], use_reentrant=False) if use_ck else _chunk_r(hr_all[s:e], tr_all[s:e]))

    return -sum_ce_c, sum_wce_c / w_sum, -sum_ce_r


# ---------------------------------------------------------------------------
# Phase 4B: End-to-End Concept-Gated Null-Expert MoLE (E=4 + Null Expert g_0)
# ---------------------------------------------------------------------------

def run_phase4b_concept_mole(
    gen_dir: Path,
    host_next_dir: str,
    *,
    num_experts: int = 4,
    lora_r: int = 16,
    epochs: int = 2,
    grad_accum: int = 8,
    lr_router: float = 4e-4,
    lr_lora: float = 1.5e-4,
    beta: float = 0.1,
    lam_dpop: float = 5.0,
    lam_nll: float = 0.30,
    lam_open: float = 0.25,
    lam_bal: float = 0.05,
    lam_null: float = 1.2,
    lam_imp: float = 1.0,
    bal_bias_gamma: float = 0.08,
    tau_null: float = 0.50,
    seed: int = 42,
    force: bool = False,
) -> Dict[str, Any]:
    bundle_dir = gen_dir / "concept_mole.moe_colony"
    rep_path = gen_dir / "phase4b_mole_report.json"
    if bundle_dir.exists() and rep_path.exists() and not force:
        print(f"  [4B Concept-MoLE] Reusing {bundle_dir}", flush=True)
        return json.loads(rep_path.read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"\n  === [4B] Concept-MoLE (E={num_experts} LoRAs + Null Expert g_0) on {host_next_dir} ===", flush=True)
    cfg = AutoConfig.from_pretrained(host_next_dir)
    num_layers = int(cfg.num_hidden_layers)
    d_model = int(cfg.hidden_size)
    tap_layers = relative_tap_layers(num_layers)

    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    p2 = torch.load(gen_dir / "phase2_dual_harvest.pt", map_location="cpu", weights_only=False)
    ds = torch.load(gen_dir / "phase3_training_dataset.pt", map_location="cpu", weights_only=False)

    # Build strictly disjoint EVO_TRAIN 3-buckets keyed by `qid`!
    rej_by_qid = {r["qid"]: list(r["greedy_resp_ids"]) for r in p2["rows"] if r["split"] == "evo"}
    p2_evo_wins = [r for r in p2["rows"] if r["split"] == "evo" and r["any_ok"]]
    cmp_items = ds["compact_train"]
    resc_pairs: List[Dict[str, Any]] = []
    for i, ex in enumerate(cmp_items):
        qid = ex.get("qid") or (p2_evo_wins[i]["qid"] if i < len(p2_evo_wins) else None)
        rej = rej_by_qid.get(qid, []) if qid is not None else []
        chs = list(ex["resp_ids"])
        if chs and rej and chs != rej:
            resc_pairs.append(dict(
                qid=qid, domain=ex["domain"], prompt_ids=list(ex["prompt_ids"]),
                chosen_ids=chs, rejected_ids=rej,
                lcp=_lcp_len(chs, rej),
                token_weights=ex["token_weights"],
            ))

    passing_items: List[Dict[str, Any]] = []
    p_cnt: Dict[str, int] = {}
    for r in p0["records"]:
        if r["split"] != "evo" or not r["ok"]:
            continue
        d = r["domain"]
        cap = 100 if d == "C" else 80
        if p_cnt.get(d, 0) < cap:
            passing_items.append(dict(domain=d, prompt_ids=list(r["prompt_ids"]), is_c=(d == "C")))
            p_cnt[d] = p_cnt.get(d, 0) + 1

    unrescued_items = [
        dict(domain=r["domain"], prompt_ids=list(r["prompt_ids"]))
        for r in p2["rows"] if r["split"] == "evo" and (not r["any_ok"])
    ]
    print(
        f"    [4B buckets EVO] RESCUED={len(resc_pairs)} | PASSING={sum(not x['is_c'] for x in passing_items)} "
        f"+ C={sum(x['is_c'] for x in passing_items)} | UNRESCUED={len(unrescued_items)} | tap={tap_layers}",
        flush=True,
    )

    # 1. Capture 12-tok MTP-2 concept features on `host_gen_next`
    eng, tok = _make_vllm(host_next_dir, enable_lora=False, top_k=5)
    eos_id = _get_eos_id(tok)
    try:
        eng.enable_concept_tap(tap_layers, chunk_size=MOLE_CHUNK_SIZE, capture_prompt_end=True)
        x_resc = _capture_mtp2_feats(eng, [x["prompt_ids"] for x in resc_pairs], tap_layers=tap_layers, d_model=d_model, eos_id=eos_id)
        x_pass = _capture_mtp2_feats(eng, [x["prompt_ids"] for x in passing_items], tap_layers=tap_layers, d_model=d_model, eos_id=eos_id)
        x_unr = _capture_mtp2_feats(eng, [x["prompt_ids"] for x in unrescued_items], tap_layers=tap_layers, d_model=d_model, eos_id=eos_id)
        eng.disable_concept_tap()
    finally:
        eng.release(); del eng; _cleanup_gpu()

    pass_is_c = torch.tensor([bool(x["is_c"]) for x in passing_items], dtype=torch.bool)

    # 2. Precompute frozen-base ref logprobs ONCE (zero duplicate model in VRAM!)
    dev = torch.device("cuda")
    m_ref = AutoModelForCausalLM.from_pretrained(host_next_dir, dtype=torch.bfloat16).to(dev)
    m_ref.eval()
    ref_c, ref_r, len_c, len_r = [], [], [], []
    with torch.no_grad():
        for ex in resc_pairs:
            lc, _, l_c, lr_t, _, l_r = _pair_suffix_logprob_and_nll(
                m_ref, ex["prompt_ids"], ex["chosen_ids"], ex["rejected_ids"], dev,
                skip_resp_prefix=int(ex["lcp"]), max_seq_len=1024, chunk_size=256,
            )
            ref_c.append(float(lc.item())); ref_r.append(float(lr_t.item()))
            len_c.append(max(1.0, float(l_c))); len_r.append(max(1.0, float(l_r)))
    del m_ref
    _cleanup_gpu()

    # 3. Joint End-to-End Training of `ConceptGatedRouter` + `E=4` `MoLELinearWrapper` LoRAs
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = AutoModelForCausalLM.from_pretrained(host_next_dir, dtype=torch.bfloat16).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    E = int(num_experts)
    wrappers, target_modules = attach_concept_mole(
        model, num_experts=E, lora_r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.05, init_b_std=1e-4,
    )

    X_all = torch.cat([x for x in (x_resc, x_pass, x_unr) if x.shape[0] > 0], dim=0).float()
    feat_mu = X_all.mean(dim=0)
    feat_sd = X_all.std(dim=0).clamp(min=1e-4)
    router = ConceptGatedRouter(
        d_model=d_model, num_experts=E, n_layers=len(tap_layers), n_flags=2,
        d_hidden=64, dropout=0.25, tau_null=tau_null,
    ).to(dev)
    router.set_norm_stats(feat_mu, feat_sd)

    c_idxs = pass_is_c.nonzero(as_tuple=False).squeeze(-1).tolist()
    p_nonc = (~pass_is_c).nonzero(as_tuple=False).squeeze(-1).tolist()
    unr_all = list(range(int(x_unr.shape[0])))

    exp_params = [[p for w in wrappers.values() for p in w.expert_parameters(k)] for k in range(E)]
    opt_rt = torch.optim.AdamW(list(router.parameters()), lr=lr_router, weight_decay=0.05)
    opt_exps = [torch.optim.AdamW(exp_params[k], lr=lr_lora, weight_decay=0.01) for k in range(E)]

    order = list(range(len(resc_pairs)))
    total_rt_steps = max(1, (len(order) * epochs + grad_accum - 1) // grad_accum)
    est_exp_steps = max(4, int(round((len(order) * epochs) / max(1, E * grad_accum))))
    c_scale = float(beta) * 20.0
    rt_step = 0
    exp_steps = [0] * E
    exp_acc = [0] * E
    ema_u = torch.full((E,), 1.0 / float(E), device=dev, dtype=torch.float32)

    def _step_exp(k: int) -> None:
        if exp_acc[k] <= 0:
            return
        inv = 1.0 / float(exp_acc[k])
        for p in exp_params[k]:
            if p.grad is not None:
                p.grad.mul_(inv)
        exp_steps[k] += 1
        we = max(1, int(0.10 * est_exp_steps))
        sc = (exp_steps[k] / we) if exp_steps[k] <= we else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (exp_steps[k] - we) / max(1, est_exp_steps - we))))
        opt_exps[k].param_groups[0]["lr"] = lr_lora * max(0.05, sc)
        torch.nn.utils.clip_grad_norm_(exp_params[k], 1.0)
        opt_exps[k].step(); opt_exps[k].zero_grad(set_to_none=True)
        exp_acc[k] = 0

    model.train(); router.train()
    opt_rt.zero_grad(set_to_none=True)
    for oe in opt_exps:
        oe.zero_grad(set_to_none=True)

    ep_logs = []
    try:
        for ep in range(epochs):
            rng.shuffle(order)
            s_dpo = s_nll = 0.0; n_mp = 0; step_idxs: List[int] = []
            for k_it, i in enumerate(order):
                prog = (ep * len(order) + k_it) / max(1, epochs * len(order))
                t_cur = 1.4 - 0.9 * prog
                g_noise = max(0.0, 0.30 * (1.0 - 2.2 * prog))
                ex = resc_pairs[i]
                lcp = int(ex["lcp"])
                xi = x_resc[i].float().to(dev)
                logits_i, probs_i = router(xi, temperature=t_cur, gumbel_noise=g_noise)
                p_cond = probs_i[1:] / probs_i[1:].sum().clamp(min=1e-6)
                k_star = int(p_cond.argmax().item())
                g_hard = torch.zeros_like(p_cond); g_hard[k_star] = 1.0
                g_exp = g_hard + (p_cond - p_cond.detach())
                with active_mole_gates(g_exp):
                    lc, nll_w, lr_t = _pair_weighted_suffix_logprob_and_nll(
                        model, ex["prompt_ids"], ex["chosen_ids"], ex["rejected_ids"], ex["token_weights"], dev,
                        skip_resp_prefix=lcp, max_seq_len=1024, chunk_size=128,
                    )
                    adv_c = (lc - ref_c[i]) / len_c[i]
                    adv_r = (lr_t - ref_r[i]) / len_r[i]
                    dpop = F.relu(-adv_c)
                    l_dpo = F.softplus(-c_scale * (adv_c - adv_r - lam_dpop * dpop))
                    l_open = lam_open * F.softplus(-(torch.logsumexp(logits_i[1:], dim=-1) - logits_i[0]))
                    loss = l_dpo + lam_nll * nll_w + l_open
                    if loss.requires_grad:
                        loss.backward()
                s_dpo += float(l_dpo.item()); s_nll += float(nll_w.item())
                if float((adv_c - adv_r).item()) > 0.0:
                    n_mp += 1
                step_idxs.append(i)
                exp_acc[k_star] += 1
                if exp_acc[k_star] >= grad_accum:
                    _step_exp(k_star)

                if (k_it + 1) % grad_accum == 0 or (k_it + 1) == len(order):
                    inv_r = 1.0 / float(max(1, len(step_idxs)))
                    for p in router.parameters():
                        if p.grad is not None:
                            p.grad.mul_(inv_r)
                    X_sr = x_resc[step_idxs].float().to(dev)
                    _, p_sr = router(X_sr, temperature=t_cur, gumbel_noise=0.0)
                    l_bal = lam_bal * mole_load_balance_loss(p_sr)
                    if prog > 0.35:
                        pc_s = p_sr[:, 1:] / p_sr[:, 1:].sum(dim=-1, keepdim=True).clamp(min=1e-6)
                        l_bal = l_bal + 0.12 * (-(pc_s * torch.log(pc_s.clamp(min=1e-6))).sum(dim=-1).mean())
                    l_null = torch.zeros((), device=dev, dtype=torch.float32)
                    if p_nonc:
                        lp, _ = router(x_pass[rng.sample(p_nonc, min(24, len(p_nonc)))].float().to(dev), temperature=1.0)
                        l_null = l_null + lam_null * 0.35 * F.softplus(torch.logsumexp(lp[:, 1:], dim=-1) - lp[:, 0]).mean()
                    if c_idxs:
                        lc_m, _ = router(x_pass[rng.sample(c_idxs, min(12, len(c_idxs)))].float().to(dev), temperature=1.0)
                        l_null = l_null + lam_null * 0.65 * F.softplus(torch.logsumexp(lc_m[:, 1:], dim=-1) - lc_m[:, 0]).mean()
                    if unr_all:
                        lu_m, _ = router(x_unr[rng.sample(unr_all, min(32, len(unr_all)))].float().to(dev), temperature=1.0)
                        l_null = l_null + lam_imp * 0.35 * F.softplus(torch.logsumexp(lu_m[:, 1:], dim=-1) - lu_m[:, 0]).mean()
                    (l_bal + l_null).backward()
                    with torch.no_grad():
                        kb = p_sr[:, 1:].argmax(dim=-1)
                        fb = torch.stack([(kb == ke).float().mean() for ke in range(E)])
                        ema_u.mul_(0.85).add_(fb, alpha=0.15)
                    step_idxs.clear()
                    rt_step += 1
                    wr = max(1, int(0.08 * total_rt_steps))
                    sr = (rt_step / wr) if rt_step <= wr else (0.5 * (1.0 + math.cos(math.pi * min(1.0, (rt_step - wr) / max(1, total_rt_steps - wr))))) ** 1.5
                    opt_rt.param_groups[0]["lr"] = lr_router * max(0.02, sr)
                    torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
                    opt_rt.step(); opt_rt.zero_grad(set_to_none=True)
                    if bal_bias_gamma > 0.0 and prog < 0.65:
                        gc_val = bal_bias_gamma * max(0.0, 1.0 - prog / 0.65)
                        with torch.no_grad():
                            err = (1.0 / float(E)) - ema_u
                            nudge = torch.where(err.abs() > 0.03, torch.sign(err) * gc_val, torch.zeros_like(err))
                            router.head.bias.data[1:].add_(nudge)
                            router.head.bias.data[1:].sub_(router.head.bias.data[1:].mean())
            for ke in range(E):
                _step_exp(ke)

            router.eval()
            with torch.no_grad():
                _, pr_r = router(x_resc.float().to(dev), temperature=1.0)
                _, pr_p = router(x_pass[p_nonc].float().to(dev), temperature=1.0) if p_nonc else (None, torch.zeros(1, E + 1))
                _, pr_c = router(x_pass[c_idxs].float().to(dev), temperature=1.0) if c_idxs else (None, torch.zeros(1, E + 1))
                _, pr_u = router(x_unr.float().to(dev), temperature=1.0) if unr_all else (None, torch.zeros(1, E + 1))
                kd = pr_r[:, 1:].argmax(dim=-1)
                usage = [round(100.0 * float((kd == k).float().mean().item()), 1) for k in range(E)]
                ep_logs.append(dict(
                    ep=ep + 1, dpo=round(s_dpo / max(1, len(order)), 4), nll=round(s_nll / max(1, len(order)), 4),
                    m_acc=round(100.0 * n_mp / max(1, len(order)), 1),
                    g0_resc=round(float(pr_r[:, 0].mean().item()), 3),
                    g0_pass=round(float(pr_p[:, 0].mean().item()), 3),
                    g0_c=round(float(pr_c[:, 0].mean().item()), 3),
                    g0_unr=round(float(pr_u[:, 0].mean().item()), 3),
                    usage=usage, exp_steps=list(exp_steps),
                ))
                print(f"    [4B ep{ep+1}] dpo={ep_logs[-1]['dpo']:.4f} nll={ep_logs[-1]['nll']:.4f} "
                      f"g0(r={ep_logs[-1]['g0_resc']}, p={ep_logs[-1]['g0_pass']}, C={ep_logs[-1]['g0_c']}, u={ep_logs[-1]['g0_unr']}) "
                      f"usage={usage}", flush=True)
            router.train()

        router.eval()
        exp_dirs = export_lossless_mole_adapters(
            wrappers, host_next_dir, gen_dir / "_native_mole_adapters",
            target_modules=target_modules, num_experts=E, lora_r=lora_r, lora_alpha=lora_r * 2,
        )
        rt_state = router.export_state()
        rt_state["eval_temperature"] = 1.0
        NullExpertMoEBundle.export(
            bundle_dir,
            bundle_id="concept_mole_v6",
            base_model=host_next_dir,
            centroids=None,
            router_dict=rt_state,
            expert_adapter_dirs=exp_dirs,
            tap_layers=tap_layers,
            cluster_layer=tap_layers[len(tap_layers) // 2],
            chunk_size=MOLE_CHUNK_SIZE,
            router_mode="mtp2",
            use_per_cluster_tau=False,
            lora_r=lora_r,
            d_model=d_model,
            metrics=dict(target_modules=target_modules, lossless=True),
        )
    finally:
        del model, router, opt_rt, opt_exps
        _cleanup_gpu()

    rep = dict(
        bundle_dir=str(bundle_dir), tap_layers=tap_layers, num_experts=E, lora_r=lora_r,
        n_resc=len(resc_pairs), n_pass=len(passing_items), n_unr=len(unrescued_items),
        epochs=ep_logs, seconds=round(time.time() - t0, 1),
    )
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"  [4B Concept-MoLE] Exported {bundle_dir} in {rep['seconds']}s", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Phase 4C: Ley 18 + Green/Yellow/Red Cascade + Real Mobile Day Colonies (M=8)
# ---------------------------------------------------------------------------

def _build_mobile_day_tensors(
    rows: Sequence[Dict[str, Any]],
    c_rows: Sequence[Dict[str, Any]],
    comp: Dict[int, Dict[str, Any]],
    man: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    *,
    with_entropy: bool,
    pivot_centroid: Optional[torch.Tensor] = None,
    c_layer: int = 26,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
    by_dom: Dict[str, Dict[str, List[Any]]] = {}
    for r in rows:
        b = by_dom.setdefault(r["domain"], dict(Xs=[], Xg=[], y_fail=[], Xsc=[], Xgc=[], y_ok=[], cm_valid=[]))
        d_comp = {int(li): compress_concept_seq(r["cands"][0]["concepts"].get(int(li)), comp[int(li)]) for li in layers}
        xs, xg = extract_multilayer_single_features(r["cands"][0]["proprio"], d_comp, layers, man, max_tokens=768)
        if with_entropy:
            xg = torch.cat([xg, extract_entropy_validation_features(r["cands"][0]["ent"], r["cands"][0]["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)], dim=0)
        b["Xs"].append(xs); b["Xg"].append(xg); b["y_fail"].append(not bool(r["ok"]))

        c_comp_l = {int(li): [compress_concept_seq(c["concepts"].get(int(li)), comp[int(li)]) for c in r["cands"]] for li in layers}
        xsc, xgc = extract_multilayer_commit_features([c["proprio"] for c in r["cands"]], c_comp_l, layers, man, max_tokens=768)
        if with_entropy:
            extra_c = []
            for c in r["cands"]:
                ef = extract_entropy_validation_features(c["ent"], c["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)
                cb = c["concepts"].get(c_layer)
                sim = 0.0
                if pivot_centroid is not None and isinstance(cb, torch.Tensor) and cb.dim() == 2 and cb.shape[0] > 0:
                    cbf = F.normalize(torch.nan_to_num(cb.float().cpu(), nan=0.0), dim=-1)
                    pc = F.normalize(pivot_centroid.float().cpu(), dim=-1)
                    if cbf.shape[1] == pc.shape[0]:
                        sim = float((cbf @ pc).max().item())
                extra_c.append(torch.cat([ef, torch.tensor([sim], dtype=torch.float32)], dim=0))
            xgc = torch.cat([xgc, torch.stack(extra_c, dim=0)], dim=-1)
        ys = torch.tensor([bool(c["ok"]) for c in r["cands"]], dtype=torch.bool)
        b["Xsc"].append(xsc); b["Xgc"].append(xgc); b["y_ok"].append(ys)
        b["cm_valid"].append(bool(ys.any() and (~ys).any()))

    dom_t = {
        d: dict(
            Xs=torch.stack(b["Xs"]), Xg=torch.stack(b["Xg"]),
            y_fail=torch.tensor(b["y_fail"], dtype=torch.bool),
            Xsc=torch.stack(b["Xsc"]), Xgc=torch.stack(b["Xgc"]),
            y_ok=torch.stack(b["y_ok"]), cm_valid=torch.tensor(b["cm_valid"], dtype=torch.bool),
        )
        for d, b in by_dom.items()
    }
    cxs, cxg = [], []
    for r in c_rows:
        d_comp = {int(li): compress_concept_seq(r["concepts"].get(int(li)), comp[int(li)]) for li in layers}
        xs, xg = extract_multilayer_single_features(r["proprio"], d_comp, layers, man, max_tokens=768)
        if with_entropy:
            xg = torch.cat([xg, extract_entropy_validation_features(r["ent"], r["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)], dim=0)
        cxs.append(xs); cxg.append(xg)
    ctrl = (torch.stack(cxs), torch.stack(cxg)) if cxs else (torch.zeros(0, len(layers) * 4, 16), torch.zeros(0, D_GLOB_SINGLE_ENT if with_entropy else D_GLOB_SINGLE))
    return dom_t, ctrl


def _recal_mobile_trigger(col: SeedCodeSymbiontColony, evo_t, c_evo: Tuple[torch.Tensor, torch.Tensor]) -> None:
    sc, _ = col.score_trigger(
        torch.cat([t["Xs"] for t in evo_t.values()]),
        torch.cat([t["Xg"] for t in evo_t.values()]),
        use_birth_seed=True, device="cuda",
    )
    tau_q = float(torch.quantile(sc.float(), 1.0 - 0.28).item())
    if c_evo[0].shape[0] > 0:
        csc, _ = col.score_trigger(c_evo[0], c_evo[1], use_birth_seed=True, device="cuda")
        col.tau_trigger = max(tau_q, float(csc.max().item()) + 1e-4)
    else:
        col.tau_trigger = tau_q


def _measure_mobile(col: SeedCodeSymbiontColony, data, ctrl: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, Any]:
    doms, r_t, d_t, tr_t, l_t = {}, 0, 0, 0, 0
    for d, t in data.items():
        _, trig = col.score_trigger(t["Xs"], t["Xg"], use_birth_seed=True, device="cuda")
        ok0 = ~t["y_fail"]
        fin = ok0.clone()
        idx = trig.nonzero(as_tuple=False).flatten()
        if idx.numel() > 0:
            _, pick = col.select_candidate(t["Xsc"][idx], t["Xgc"][idx], use_birth_seed=True, device="cuda")
            fin[idx] = t["y_ok"][idx, pick]
        resc = int((~ok0 & fin).sum().item())
        dam = int((ok0 & ~fin).sum().item())
        lost = int((~ok0 & t["y_ok"].any(dim=1) & ~fin).sum().item())
        doms[d] = dict(n=int(ok0.numel()), resc=resc, dam=dam, net=resc - dam, trig=int(idx.numel()), lost=lost)
        r_t += resc; d_t += dam; tr_t += int(idx.numel()); l_t += lost
    ct = int(col.score_trigger(ctrl[0], ctrl[1], use_birth_seed=True, device="cuda")[1].sum().item()) if ctrl[0].shape[0] > 0 else 0
    return dict(resc=r_t, dam=d_t, net=r_t - d_t, trig=tr_t, lost=l_t, c_trig=ct, domains=doms)


def _evolve_day_mobile_rem(evo_t, gate_t, c_evo, c_gate, *, comp, man, layers, with_entropy: bool, seed: int = 42, gens: int = 8):
    col = SeedCodeSymbiontColony(
        layers,
        cfg=SeedCodeColonyConfig(
            inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
            n_generations=gens, life_steps=30, life_lr=0.03, life_wd=0.06,
            noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=seed,
            d_glob_single=D_GLOB_SINGLE_ENT if with_entropy else D_GLOB_SINGLE,
            d_glob_commit=D_GLOB_COMMIT_ENT if with_entropy else D_GLOB_COMMIT,
        ),
    )
    col.compressor, col.manifold = comp, man
    all_doms = sorted(evo_t.keys())
    best_col, best_sc, hist = None, -1e18, []
    for ep, kind in enumerate(REM_SCHEDULE_6):
        if kind == "single" and ep > 0:
            em = _measure_mobile(col, evo_t, c_evo)
            doms = [max(em["domains"].keys(), key=lambda d: em["domains"][d]["lost"])] if em["domains"] else all_doms
        else:
            doms = all_doms
        col.cfg.seed = seed + 100 * ep
        col.evolve_generations(
            torch.cat([evo_t[d]["Xs"] for d in doms]),
            torch.cat([evo_t[d]["Xg"] for d in doms]),
            torch.cat([evo_t[d]["y_fail"] for d in doms]),
            torch.cat([evo_t[d]["Xsc"] for d in doms]),
            torch.cat([evo_t[d]["Xgc"] for d in doms]),
            torch.cat([evo_t[d]["y_ok"] for d in doms]),
            Xs_c_tr=c_evo[0], Xg_c_tr=c_evo[1],
            domain_ids_tr=torch.cat([torch.full((evo_t[d]["y_fail"].shape[0],), i, dtype=torch.long) for i, d in enumerate(doms)]),
            commit_valid_mask=torch.cat([evo_t[d]["cm_valid"] for d in doms]),
            warm_start=(ep > 0), keep_norm_stats=(ep > 0), device="cuda",
        )
        _recal_mobile_trigger(col, evo_t, c_evo)
        gm = _measure_mobile(col, gate_t, c_gate)
        gs = float("-inf") if gm["c_trig"] > 0 else (gm["resc"] - col.cfg.damage_mult * gm["dam"])
        kept = best_col is None or gs >= best_sc
        if kept:
            best_col, best_sc = copy.deepcopy(col), gs
        else:
            col = copy.deepcopy(best_col)
        hist.append(dict(epoch=ep + 1, mode=kind, target=doms[0] if kind == "single" else "joint",
                         kept=kept, gate_resc=gm["resc"], gate_dam=gm["dam"], gate_net=gm["net"], gate_c_trig=gm["c_trig"]))

    pruned = copy.deepcopy(best_col)
    pruned.prune_top_k_layers(3, 3)
    _recal_mobile_trigger(pruned, evo_t, c_evo)
    return pruned, dict(
        history=hist, gate_pruned=_measure_mobile(pruned, gate_t, c_gate),
        active_layers=pruned.active_layers(),
        trigger_census=pruned.trigger_net.layer_census(layers),
        commit_census=pruned.commit_net.layer_census(layers),
    )


def run_phase4c_cascade_and_mobile(gen_dir: Path, host_next_dir: str, *, force: bool = False) -> Dict[str, Any]:
    from vllm.lora.request import LoRARequest

    rep_path = gen_dir / "phase4c_cascade_report.json"
    col_b_p = gen_dir / "day_colony_base.pt"
    col_e_p = gen_dir / "day_colony_entropy.pt"
    meta_p = gen_dir / "cascade_v6_meta.pt"
    if rep_path.exists() and col_b_p.exists() and col_e_p.exists() and meta_p.exists() and not force:
        print(f"  [4C Cascade] Reusing {rep_path}", flush=True)
        return json.loads(rep_path.read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"\n  === [4C] Ley 18 + Green/Yellow/Red Cascade + REAL Mobile Colonies (M=8 panel) ===", flush=True)
    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    val_art = torch.load(gen_dir / "phase3_entropy_validator.pt", map_location="cpu", weights_only=False)
    mole_bundle = NullExpertMoEBundle.load(gen_dir / "concept_mole.moe_colony")
    cfg = AutoConfig.from_pretrained(host_next_dir)
    c_layer = int(cfg.num_hidden_layers) - 2
    d_model = int(cfg.hidden_size)
    exp_lrs = [
        LoRARequest(f"e{k}", k + 1, str(Path(mole_bundle.expert_paths[k])))
        for k in sorted(mole_bundle.expert_paths.keys())
    ]

    # Select stratified EVO (<=100/dom) + ALL GATE + ALL C
    sel: List[Dict[str, Any]] = []
    ec: Dict[str, int] = {}
    for r in p0["records"]:
        if r["domain"] == "C" or r["split"] == "gate":
            sel.append(r)
        elif ec.get(r["domain"], 0) < 100:
            sel.append(r); ec[r["domain"]] = ec.get(r["domain"], 0) + 1

    eng, tok = _make_vllm(host_next_dir, enable_lora=True, max_loras=4, max_lora_rank=int(mole_bundle.lora_r), top_k=20)
    eos_id = _get_eos_id(tok)
    eng.enable_concept_tap(LAYERS_7, chunk_size=MOLE_CHUNK_SIZE, capture_prompt_end=True)

    evo_rows, gate_rows, c_evo_r, c_gate_r = [], [], [], []
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in sel:
        by_dom.setdefault(r["domain"], []).append(r)

    try:
        for dname, dlist in by_dom.items():
            mt = max(int(r["max_new_tokens"]) for r in dlist)
            prompts = [(r["prompt_ids"], len(r["prompt_ids"]) - 1) for r in dlist]
            o0, c0, p0_pr = eng.generate_routed(
                prompts, [(None, 0.0)] * len(dlist), n=1, temperature=0.0, max_tokens=mt,
                eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=20,
            )
            ok0 = verify_answers_batch([o[0][2] for o in o0], [r["answer"] for r in dlist], dlist[0]["verifier"])
            if dname == "C":
                for i, r in enumerate(dlist):
                    rec = dict(proprio=p0_pr[i][0], ent=_extract_ent_only(p0_pr[i][0]), concepts=_extract_layer_dict(c0[i], LAYERS_7))
                    (c_evo_r if r["split"] == "evo" else c_gate_r).append(rec)
                continue

            # Build full M=8 panel: [0=draft, 1..4=LoRA experts e0..e3 greedy, 5..7=samples T=0.75]
            cands_by_i: List[List[Dict[str, Any]]] = [
                [dict(ok=bool(ok0[i]), proprio=p0_pr[i][0], ent=_extract_ent_only(p0_pr[i][0]), concepts=_extract_layer_dict(c0[i], LAYERS_7))]
                for i in range(len(dlist))
            ]
            for ek, lr_obj in enumerate(exp_lrs[:4]):
                oe, ce, pe = eng.generate_routed(
                    prompts, [(None, 0.0)] * len(dlist), n=1, temperature=0.0, max_tokens=mt,
                    eos_id=eos_id, lora_requests=[lr_obj] * len(dlist),
                    return_concepts=True, return_proprio=True, logprobs_k=20,
                )
                oke = verify_answers_batch([o[0][2] for o in oe], [r["answer"] for r in dlist], dlist[0]["verifier"])
                for i in range(len(dlist)):
                    cands_by_i[i].append(dict(ok=bool(oke[i]), proprio=pe[i][0], ent=_extract_ent_only(pe[i][0]), concepts=_extract_layer_dict(ce[i], LAYERS_7)))
            for sk in range(3):
                os_, cs_, ps_ = eng.generate_routed(
                    prompts, [(None, 0.0)] * len(dlist), n=1, temperature=0.75, top_p=0.95,
                    max_tokens=mt, seed=301 + sk, eos_id=eos_id,
                    return_concepts=True, return_proprio=True, logprobs_k=20,
                )
                oks = verify_answers_batch([o[0][2] for o in os_], [r["answer"] for r in dlist], dlist[0]["verifier"])
                for i in range(len(dlist)):
                    cands_by_i[i].append(dict(ok=bool(oks[i]), proprio=ps_[i][0], ent=_extract_ent_only(ps_[i][0]), concepts=_extract_layer_dict(cs_[i], LAYERS_7)))

            for i, r in enumerate(dlist):
                rec = dict(qid=r["qid"], domain=dname, ok=bool(ok0[i]), cands=cands_by_i[i])
                (evo_rows if r["split"] == "evo" else gate_rows).append(rec)
    finally:
        eng.release(); del eng; _cleanup_gpu()

    # Fit 7-layer PCA compressor (96d) + passing manifold (64d) strictly on EVO_TRAIN passing drafts
    raw_pass = {int(li): [r["cands"][0]["concepts"].get(int(li)) for r in evo_rows if r["ok"]] for li in LAYERS_7}
    comp = fit_multilayer_compressor(raw_pass, proj_dim=96)
    comp_pass = {int(li): [compress_concept_seq(x, comp[int(li)]) for x in raw_pass[int(li)]] for li in LAYERS_7}
    man = fit_multilayer_passing_manifold(comp_pass, concept_dim=64, ridge_lam=5.0)

    # Fit Ley 18 C-hypersphere strictly on C_evo Beat-0 (L14 & L18 compressed 96d!)
    def _beat0_96(li: int, c_list: Sequence[Dict[str, Any]]) -> torch.Tensor:
        vs = []
        for r in c_list:
            z = compress_concept_seq(r["concepts"].get(int(li)), comp[int(li)])
            if z is not None and z[0].shape[0] > 0:
                vs.append(F.normalize(z[0][0].float(), dim=-1))
        return torch.stack(vs, dim=0) if vs else torch.zeros(0, 96)

    ley18 = Ley18SilenceGuard.fit_from_vectors(
        vecs_96_l14=_beat0_96(14, c_evo_r),
        vecs_96_l18=_beat0_96(18, c_evo_r),
        margin=DEFAULT_LEY18_MARGIN,
        source_bundle="concept_mole.moe_colony",
    )

    # Evolve BOTH real mobile SeedCodeSymbiontColony colonies (M=8 panel!)
    evo_b, cevo_b = _build_mobile_day_tensors(evo_rows, c_evo_r, comp, man, LAYERS_7, with_entropy=False, c_layer=c_layer)
    gate_b, cgate_b = _build_mobile_day_tensors(gate_rows, c_gate_r, comp, man, LAYERS_7, with_entropy=False, c_layer=c_layer)
    col_b, rep_b = _evolve_day_mobile_rem(evo_b, gate_b, cevo_b, cgate_b, comp=comp, man=man, layers=LAYERS_7, with_entropy=False, seed=42)
    col_b.save(col_b_p, compressor=comp, manifold=man, metrics=rep_b["gate_pruned"])

    pc = val_art.get("pivot_centroid")
    evo_e, cevo_e = _build_mobile_day_tensors(evo_rows, c_evo_r, comp, man, LAYERS_7, with_entropy=True, pivot_centroid=pc, c_layer=c_layer)
    gate_e, cgate_e = _build_mobile_day_tensors(gate_rows, c_gate_r, comp, man, LAYERS_7, with_entropy=True, pivot_centroid=pc, c_layer=c_layer)
    col_e, rep_e = _evolve_day_mobile_rem(evo_e, gate_e, cevo_e, cgate_e, comp=comp, man=man, layers=LAYERS_7, with_entropy=True, seed=42)
    col_e.save(col_e_p, compressor=comp, manifold=man, metrics=rep_e["gate_pruned"])

    # Calibrate Green / Yellow / Red thresholds strictly on EVO_TRAIN (with C_evo floor!)
    def _calib_tiers(col: SeedCodeSymbiontColony, ev_t, c_t) -> Dict[str, float]:
        sc, _ = col.score_trigger(torch.cat([t["Xs"] for t in ev_t.values()]), torch.cat([t["Xg"] for t in ev_t.values()]), use_birth_seed=True, device="cuda")
        t_y = float(torch.quantile(sc.float(), 0.72).item())
        t_r = float(torch.quantile(sc.float(), 0.88).item())
        if c_t[0].shape[0] > 0:
            csc, _ = col.score_trigger(c_t[0], c_t[1], use_birth_seed=True, device="cuda")
            c_max = float(csc.max().item()) + 1e-4
            t_y = max(t_y, c_max)
            t_r = max(t_r, t_y + 0.05)
        return dict(tau_yellow=t_y, tau_red=t_r, tau_y_commit=0.45)

    tiers_b = _calib_tiers(col_b, evo_b, cevo_b)
    tiers_e = _calib_tiers(col_e, evo_e, cevo_e)
    ley18_comp = {int(li): comp[int(li)] for li in (14, 18) if int(li) in comp}
    torch.save(dict(ley18=ley18, ley18_comp=ley18_comp, tiers_base=tiers_b, tiers_ent=tiers_e, pivot_centroid=pc, c_layer=c_layer), meta_p)

    print(
        f"  [4C] Ley18 fitted | Mobile BASE layers={rep_b['active_layers']} GATE net={rep_b['gate_pruned']['net']:+d} "
        f"(C={rep_b['gate_pruned']['c_trig']}) | Mobile ENT layers={rep_e['active_layers']} "
        f"GATE net={rep_e['gate_pruned']['net']:+d} (C={rep_e['gate_pruned']['c_trig']})",
        flush=True,
    )
    rep = dict(
        panel_M=8, day_colony_base=rep_b, day_colony_entropy=rep_e,
        tiers_base=tiers_b, tiers_ent=tiers_e, seconds=round(time.time() - t0, 1),
    )
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
