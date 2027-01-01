#!/usr/bin/env python3
"""Step 3A: Extract real ColBERT trajectory vectors from Dory2's 75 train-only solved traces,
fit train-only linear projection `maps: SmolLM2 (L13, L27) -> Dory2 128D ColBERT space`,
and build strictly disjoint SmolLM2-135M math anchor/fail panels for Phase-1 evolution.

Zero contact with `cal_val`, `blind_test`, or `blind_anchors`!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

os.environ["VLLM_COLONY_ENABLED"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

DORY2_MODEL = "/home/camilo/.cache/models/dory2-4b-nvfp4"
SMOL_MODEL_DEFAULT = str(ROOT / "runs/spiral-graph/state_traffic_01/predictor/smol/tok3_e3_model")
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
OUT_DIR_DEFAULT = ROOT / "runs/dory2-real-colony/phase1_smol"
DORY_CAPTURE_LAYERS = (24, 49)  # 47% mid-recurrent (last loop pass) & 95% late output_block
CHUNK_SIZE = 8


# ---------------------------------------------------------------------------
# Stage 1: Capture Dory2 hidden trajectories on its 75 train-only solved traces
# ---------------------------------------------------------------------------

def _rpc_install_capture_hooks(worker, layers_to_tap):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _extract_layer_hidden, _locate_decoder_layers
    m = GLOBAL_VLLM_BRIDGE._model_ref
    dec_layers = _locate_decoder_layers(m)
    buf: Dict[int, torch.Tensor] = {}
    handles = []
    for li in layers_to_tap:
        def _hook(_mod, inputs, kwargs, layer_i=int(li)):
            h = _extract_layer_hidden(inputs, kwargs)
            if h is not None:
                # Overwrite on repeated recurrent loops so we always keep the final loop state!
                buf[layer_i] = h.detach().reshape(-1, h.shape[-1]).float().cpu()
            return None
        handles.append(dec_layers[int(li)].register_forward_pre_hook(_hook, with_kwargs=True))
    GLOBAL_VLLM_BRIDGE._colbert_cap_buf = buf
    GLOBAL_VLLM_BRIDGE._colbert_cap_handles = handles
    return len(handles)


def _rpc_pop_captured_chunks(worker, layers_to_tap, prompt_len: int, chunk_size: int, max_chunks: int):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    buf = getattr(GLOBAL_VLLM_BRIDGE, "_colbert_cap_buf", {})
    out = {}
    for li in layers_to_tap:
        h = buf.pop(int(li), None)
        if h is None:
            continue
        gen = h[int(prompt_len):]
        if gen.shape[0] == 0:
            gen = h[-1:]
        T = int(gen.shape[0])
        chunks = []
        for s in range(0, T, int(chunk_size)):
            chunks.append(gen[s:s + int(chunk_size)].mean(dim=0))
            if len(chunks) >= int(max_chunks):
                break
        out[int(li)] = torch.stack(chunks, dim=0).half().numpy().tolist()
    return out


def _rpc_remove_capture_hooks(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    for h in getattr(GLOBAL_VLLM_BRIDGE, "_colbert_cap_handles", []):
        h.remove()
    GLOBAL_VLLM_BRIDGE._colbert_cap_handles = []
    GLOBAL_VLLM_BRIDGE._colbert_cap_buf = {}
    return True


def stage1_capture_dory2_states(out_path: Path, max_seq_len: int = 2400) -> None:
    """Capture chunk-pooled `(K_i, 2, 3072)` states from Dory2 on the 75 train-only solved traces."""
    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    items = panel["items"]
    oks = panel["oks"]
    tids = panel["tids"]
    txts = panel["txts"]
    blind_anc = set(panel["splits"]["blind_anchors"])
    solved_train_idx = [i for i, ok in enumerate(oks) if ok and i not in blind_anc]
    assert len(solved_train_idx) == 75, f"Expected 75 solved_train, got {len(solved_train_idx)}"
    print(f"[Stage 1] Capturing Dory2 {DORY_CAPTURE_LAYERS} states on {len(solved_train_idx)} train-only solved traces...", flush=True)

    llm = LLM(
        model=DORY2_MODEL,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=1,
        max_num_batched_tokens=3072,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    try:
        llm.collective_rpc(_rpc_install_capture_hooks, args=(list(DORY_CAPTURE_LAYERS),))
        eng = llm.llm_engine
        for k_i, idx in enumerate(solved_train_idx):
            it = items[idx]
            p_ids = list(it["dory_prompt_ids"])
            g_ids = list(tids[idx])
            full_ids = (p_ids + g_ids)[:max_seq_len]
            if len(full_ids) <= len(p_ids):
                full_ids = p_ids + g_ids[:16]
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"cap_{idx}"
            eng.add_request(rid, {"prompt_token_ids": full_ids}, sp)
            while eng.has_unfinished_requests():
                eng.step()
            cap = llm.collective_rpc(_rpc_pop_captured_chunks, args=(list(DORY_CAPTURE_LAYERS), len(p_ids), CHUNK_SIZE, 128))[0]
            h0 = torch.tensor(cap[DORY_CAPTURE_LAYERS[0]], dtype=torch.float16)
            h1 = torch.tensor(cap[DORY_CAPTURE_LAYERS[1]], dtype=torch.float16)
            K = min(h0.shape[0], h1.shape[0])
            st_pair = torch.stack([h0[:K], h1[:K]], dim=1)  # (K, 2, 3072)
            records.append(dict(
                panel_idx=int(idx),
                uid=str(it["uid"]),
                source=str(it["source"]),
                problem=str(it["problem"]),
                answer=str(it["answer"]),
                verifier=str(it["verifier"]),
                dory_text=str(txts[idx]),
                dory_chunks_3072=st_pair,
            ))
            if (k_i + 1) % 15 == 0 or (k_i + 1) == len(solved_train_idx):
                print(f"  Captured {k_i+1}/{len(solved_train_idx)} ({time.time()-t0:.1f}s) | last K={K}", flush=True)
        llm.collective_rpc(_rpc_remove_capture_hooks)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(layers=DORY_CAPTURE_LAYERS, chunk_size=CHUNK_SIZE, records=records), out_path)
    print(f"[Stage 1 DONE] Saved {len(records)} Dory2 raw trajectories to {out_path} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Fit PCA 3072->128 + SmolLM2 linear aligner + build SmolLM2 math anchors/fails
# ---------------------------------------------------------------------------

def _sym_colbert(a: torch.Tensor, b: torch.Tensor) -> float:
    sim = a @ b.T
    return 0.5 * (float(sim.max(dim=1).values.mean().item()) + float(sim.max(dim=0).values.mean().item()))


def _format_smol_prompt(tok: Any, problem: str) -> List[int]:
    """Use the exact chat template + instruction format expected by `SmolLM2-135M` (`tok3_e3_model`)."""
    p = problem.strip()
    if "\\boxed{" not in p:
        p = f"{p}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    msgs = [{"role": "user", "content": p}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "get") and "input_ids" in ids:
        ids = ids["input_ids"]
    return list(ids)


@torch.no_grad()
def _smol_extract_l13_l27(model: nn.Module, seq_ids: Sequence[int], prompt_len: int, map_layers: Tuple[int, int] = (13, 27)) -> torch.Tensor:
    dev = next(model.parameters()).device
    captured: Dict[int, torch.Tensor] = {}
    handles = []
    for li in map_layers:
        def _h(_m, _inp, out, layer_i=li):
            t = out[0] if isinstance(out, tuple) else out
            captured[layer_i] = t[0, prompt_len:].detach().float()
        handles.append(model.model.layers[li].register_forward_hook(_h))
    try:
        inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=dev)
        model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    h0, h1 = captured[map_layers[0]], captured[map_layers[1]]
    if h0.shape[0] == 0:
        return torch.zeros((1, 2, h0.shape[-1]), device=dev, dtype=torch.float32)
    return torch.stack([h0, h1], dim=1)  # (T_gen, 2, 576)


def stage2_build_phase1_dataset(raw_path: Path, smol_model_path: str, out_path: Path, seed: int = 42) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from colony_world.benchmarks import load_benchmark
    from colony_world.v3.procedural_colony import ColonyHost
    from colony_world.v3.strict_verify import accept

    t0 = time.time()
    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    recs = raw["records"]
    rng = random.Random(seed)
    order = list(range(len(recs)))
    rng.shuffle(order)

    # 1) Split Dory2's 75 train-only solved traces:
    #    - 55 for ColBERT train (PCA + SmolLM2 map + Phase-1 evo)
    #    - 20 for ColBERT val (Phase-1 val)
    #    - Also assign 24 train_anchors + 16 val_anchors for Phase-2 Dory2 calibration (0% blind_anchors!)
    tr_idxs = order[:55]
    va_idxs = order[55:]
    dory_cal_train_anchors = [recs[i]["panel_idx"] for i in order[:24]]
    dory_cal_val_anchors = [recs[i]["panel_idx"] for i in order[24:40]]

    # 2) Fit train-only PCA 3072 -> 128 on Dory2's 55 train traces
    pca_mu, pca_U = [], []
    for li_pos in range(2):
        X = torch.cat([recs[i]["dory_chunks_3072"][:, li_pos, :].float() for i in tr_idxs], dim=0)
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        _, _, V = torch.pca_lowrank(Xc, q=128, center=False, niter=4)
        pca_mu.append(mu.squeeze(0))
        pca_U.append(V[:, :128].contiguous())

    dory_colbert_128: List[torch.Tensor] = []
    for r in recs:
        ch = r["dory_chunks_3072"].float()  # (K, 2, 3072)
        p0 = (ch[:, 0, :] - pca_mu[0]) @ pca_U[0]
        p1 = (ch[:, 1, :] - pca_mu[1]) @ pca_U[1]
        p0 = F.normalize(p0, dim=-1)
        p1 = F.normalize(p1, dim=-1)
        dory_colbert_128.append(torch.stack([p0, p1], dim=1).half())  # (K, 2, 128)

    # 3) Load SmolLM2-135M and fit linear aligner `maps: (576 -> 128) x 2` on `tr_idxs`!
    print(f"[Stage 2] Loading SmolLM2-135M from {smol_model_path}...", flush=True)
    tok = AutoTokenizer.from_pretrained(smol_model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(smol_model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 2)

    X_tr = [[], []]
    Y_tr = [[], []]
    dory_smol_items: List[Dict[str, Any]] = []
    for idx_r, r in enumerate(recs):
        p_ids = _format_smol_prompt(tok, r["problem"])
        # Keep up to 240 tokens of Dory2's solved trace (clean reasoning + answer) for teacher-forced alignment
        d_txt = r["dory_text"].replace("<think>", "").replace("</think>", "\n").strip()
        g_ids = tok.encode(d_txt, add_special_tokens=False)[:240]
        if not g_ids:
            g_ids = [eos_id]
        seq = p_ids + g_ids + [eos_id]
        smol_h = _smol_extract_l13_l27(model, seq, len(p_ids))  # (Tg, 2, 576) on GPU
        ref_cb = dory_colbert_128[idx_r].float().to("cuda")     # (Kd, 2, 128)
        Tg, Kd = smol_h.shape[0], ref_cb.shape[0]
        # Align relative progress [0..1] between SmolLM2 token positions and Dory2's K chunks
        map_k = torch.linspace(0, max(0, Kd - 1), steps=Tg, device="cuda").round().long()
        if idx_r in tr_idxs:
            for li_pos in range(2):
                X_tr[li_pos].append(smol_h[:, li_pos, :].cpu())
                Y_tr[li_pos].append(ref_cb[map_k, li_pos, :].cpu())
        dory_smol_items.append(dict(
            panel_idx=r["panel_idx"],
            uid=r["uid"],
            split=("train" if idx_r in tr_idxs else "val"),
            prompt_ids=p_ids,
            seq_ids=seq,
            plen=len(p_ids),
            answer=r["answer"],
            verifier=r["verifier"],
            ref_states=dory_colbert_128[idx_r],  # (Kd, 2, 128) fp16
        ))

    # Closed-form Ridge regression in float64 on GPU -> exact `nn.ModuleList([Linear(576, 128), Linear(576, 128)])`
    d_in = int(model.config.hidden_size)
    maps = nn.ModuleList([nn.Linear(d_in, 128), nn.Linear(d_in, 128)]).to("cuda").eval()
    for li_pos in range(2):
        Xm = torch.cat(X_tr[li_pos], dim=0).to(device="cuda", dtype=torch.float64)
        Ym = torch.cat(Y_tr[li_pos], dim=0).to(device="cuda", dtype=torch.float64)
        ones = torch.ones((Xm.shape[0], 1), device="cuda", dtype=torch.float64)
        Xa = torch.cat([Xm, ones], dim=1)
        lam = 1e-2 * float(Xa.shape[0])
        reg = lam * torch.eye(Xa.shape[1], device="cuda", dtype=torch.float64)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Ym)  # (577, 128)
        with torch.no_grad():
            maps[li_pos].weight.copy_(W[:-1].T.float())
            maps[li_pos].bias.copy_(W[-1].float())

    # Quick sanity check of contrastive ColBERT on Dory2 val traces (teacher-forced)
    val_s_sum = val_cb_sum = 0.0
    val_items = [x for x in dory_smol_items if x["split"] == "val"]
    for vi, it in enumerate(val_items):
        sh = _smol_extract_l13_l27(model, it["seq_ids"], it["plen"])
        p0 = F.normalize(maps[0](sh[:, 0]), dim=-1)
        p1 = F.normalize(maps[1](sh[:, 1]), dim=-1)
        rs = it["ref_states"].float().to("cuda")
        ro = val_items[(vi + 1) % len(val_items)]["ref_states"].float().to("cuda")
        s0 = _sym_colbert(p0, rs[:, 0]); s1 = _sym_colbert(p1, rs[:, 1])
        c0 = s0 - _sym_colbert(p0, ro[:, 0]); c1 = s1 - _sym_colbert(p1, ro[:, 1])
        val_s_sum += 0.5 * (s0 + s1)
        val_cb_sum += 0.5 * (c0 + c1)
    print(
        f"  [Maps Ridge Fit OK] Dory2 ColBERT val (N={len(val_items)}): sim={val_s_sum/len(val_items):.4f}, "
        f"contrast={val_cb_sum/len(val_items):+.4f}",
        flush=True,
    )

    # 4) Diagnose real math anchors & fails of base SmolLM2-135M on GSM8K train (`life` split)
    print("[Stage 2] Diagnosing SmolLM2-135M base anchors & fails on 800 GSM8K train items...", flush=True)
    host = ColonyHost(model, concept_layer=27)
    bench = load_benchmark("gsm8k_std", n_life=1000, n_holdout=0, n_reserved=500)
    gsm_pool = bench["life"][:800]
    gsm_prompts = [_format_smol_prompt(tok, it["prompt"]) for it in gsm_pool]
    base_oks: List[bool] = []
    base_txts: List[str] = []
    base_gen_ids: List[List[int]] = []
    bs = 64
    for s in range(0, len(gsm_prompts), bs):
        sub_p = gsm_prompts[s:s + bs]
        out_cpu = host.generate(sub_p, max_new=192, eos=eos_id, tau=0.0)
        for j in range(len(sub_p)):
            row = out_cpu[j].tolist()
            ended = eos_id in row
            toks = row[:row.index(eos_id)] if ended else row
            txt = tok.decode(toks, skip_special_tokens=True)
            ok = bool(accept(txt, str(gsm_pool[s + j]["answer"]), "boxed", ended=ended))
            base_oks.append(ok)
            base_txts.append(txt)
            base_gen_ids.append(toks)

    smol_anchors: List[Dict[str, Any]] = []
    smol_fails: List[Dict[str, Any]] = []
    for i, it in enumerate(gsm_pool):
        row = dict(
            uid=f"gsm_{i}",
            problem=str(it["prompt"]),
            answer=str(it["answer"]),
            verifier="boxed",
            prompt_ids=gsm_prompts[i],
            base_ok=bool(base_oks[i]),
            base_gen_ids=base_gen_ids[i],
        )
        if base_oks[i]:
            smol_anchors.append(row)
        else:
            smol_fails.append(row)
    print(
        f"  [SmolLM2 Base GSM8K] solved_anchors={len(smol_anchors)}/{len(gsm_pool)} ({100*len(smol_anchors)/len(gsm_pool):.1f}%) | "
        f"fails={len(smol_fails)}/{len(gsm_pool)}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        dory_capture_layers=DORY_CAPTURE_LAYERS,
        smol_model_path=smol_model_path,
        eos_id=eos_id,
        pca_mu=[m.cpu() for m in pca_mu],
        pca_U=[u.cpu() for u in pca_U],
        maps_state_dict={k: v.cpu() for k, v in maps.state_dict().items()},
        dory_smol_items=dory_smol_items,
        dory_cal_train_anchors=dory_cal_train_anchors,
        dory_cal_val_anchors=dory_cal_val_anchors,
        smol_anchors=smol_anchors,
        smol_fails=smol_fails,
        val_align_sim=round(val_s_sum / len(val_items), 4),
        val_align_contrast=round(val_cb_sum / len(val_items), 4),
    )
    torch.save(payload, out_path)
    meta = dict(
        n_dory_train=len(tr_idxs),
        n_dory_val=len(va_idxs),
        n_dory_cal_train_anchors=len(dory_cal_train_anchors),
        n_dory_cal_val_anchors=len(dory_cal_val_anchors),
        n_smol_anchors=len(smol_anchors),
        n_smol_fails=len(smol_fails),
        val_align_sim=payload["val_align_sim"],
        val_align_contrast=payload["val_align_contrast"],
        seconds=round(time.time() - t0, 1),
    )
    (out_path.parent / "colbert_extract_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Stage 2 DONE] Saved {out_path} | {meta}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "dory", "smol"), default="all")
    ap.add_argument("--smol-model", default=SMOL_MODEL_DEFAULT)
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    raw_path = out_dir / "dory2_raw_75_states.pt"
    out_path = out_dir / "dory2_smol_phase1_data.pt"

    if args.stage in ("all", "dory") and not raw_path.exists():
        stage1_capture_dory2_states(raw_path)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.stage in ("all", "smol"):
        stage2_build_phase1_dataset(raw_path, args.smol_model, out_path, seed=args.seed)


if __name__ == "__main__":
    main()
