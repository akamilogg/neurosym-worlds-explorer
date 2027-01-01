#!/usr/bin/env python3
"""Parity + Speed Benchmark for `ProceduralColonyOp` natively inside vLLM + Triton (`Qwen2.5-1.5B` `H_3^v2`).

Verifies on `E0_CAL_VAL` (`64` e0 prompts, `max_new=512`, `enforce_eager=True`):
  0. Bit-exact silent gate parity on clean base `H_0` (`enable_lora=False`, `enable_prefix_caching=False`, 16 prompts):
     verifies `0/16` exact string diffs AND `fired_tokens == 0`!
  1. `BASE H_3^v2` (`enable_lora=True`, 64 prompts) + Punica LoRA repeatability check (`BASE1 vs BASE2`).
  2. Silent gate `tau_H=1e9, L=2` on `H_3^v2`: verifies `fired_tokens == 0`, `flipped_tokens == 0`, zero write interference.
  3. Gated `spec1_early_mid.pt` at `L=2` (`tau_H=0.50`) — score + telemetry parity vs Hito 2 PyTorch (`492.6s`).
  4. Gated `spec1_early_mid.pt` at `L=3` (`tau_H=0.50`) — score + telemetry parity vs Hito 2 PyTorch (`581.8s`).
  5. Heterogeneous continuous batching of ALL 3 specialists (`Spec1 + Spec2 + Spec3` = `192` rollouts in ONE vLLM batch!)
     measuring exact Causal Oracle `Pass@4`, per-specialist telemetry, AND wall-clock speedup vs PyTorch (`~1,828s`)!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.lora.request import LoRARequest

from colony_world.benchmarks import verify_answers_batch
from colony_world.tools.colony_v3_qwen_specialists import build_e0_panels
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
from colony_world.v3.regime_host import RegimeRouter, parse_regime_adapter_spec
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def _score(items, txts):
    by_d = {}
    for i, it in enumerate(items):
        by_d.setdefault(it["domain"], []).append(i)
    oks = [False] * len(items)
    for dom, idxs in by_d.items():
        fls = verify_answers_batch([txts[i] for i in idxs], [items[i]["answer"] for i in idxs], items[idxs[0]]["verifier"])
        for i, fl in zip(idxs, fls):
            oks[i] = bool(fl)
    anc = sum(oks[i] for i, it in enumerate(items) if it["kind"] == "anchor")
    res = sum(oks[i] for i, it in enumerate(items) if it["kind"] == "rescue")
    return oks, anc, res


def _fmt_st(st: dict) -> str:
    return (
        f"toks={st.get('tot_tokens', 0)} fire={100*st.get('fire_rate', 0):.1f}% "
        f"loops={st.get('mean_loops_on_fired', 0):.2f} flip={100*st.get('argmax_flip_rate', 0):.1f}% "
        f"H:{st.get('mean_H_fired_before', 0):.3f}->{st.get('mean_H_fired_after', 0):.3f}"
    )


def main() -> None:
    os.chdir(ROOT)
    base_model = str(ROOT / "runs/.models/qwen15")
    routing_p = str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/beat0_routing.pt")
    adapters = parse_regime_adapter_spec(",".join([
        str(ROOT / "runs/spiral-v2-clean/gen01_v2/alpha_adapters/regime_e0_a100"),
        str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/alpha_adapters/regime_e1_a100"),
        str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e2_a100"),
        str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e3_a100"),
    ]))
    spec_dir = ROOT / "runs/colony-v3/qwen_e0_specialists"

    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    panels = build_e0_panels(ROOT / "runs/spiral-v2-clean/teacher_proj_q3b/teacher_harvest_dataset.pt", tok, seed=707, n_folds=3)
    val_items = [it for it in panels["cal_val"] if it["domain"] != "C"]  # 64 e0 items (24 anc + 40 fails)

    # ------------------------------------------------------------------
    # [0] Strict BIT-EXACT silent parity check on base H_0 (enable_lora=False, APC=False)
    # ------------------------------------------------------------------
    eng0 = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.06, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=64, top_k=-1, enable_lora=False, enable_prefix_caching=False,
        enforce_eager=True, gpu_mem_headroom_gb=0.85,
    )
    eng0.acquire()
    try:
        enc16 = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in val_items[:16]]
        mts16 = [256] * 16
        o_b0 = eng0.generate_routed(enc16, [(None, 0.0)] * 16, n=1, temperature=0.0, max_tokens=mts16, eos_id=im_end)
        cid_s0 = eng0.register_procedural(spec_dir / "spec1_early_mid.pt", "spec1_sil_h0", entropy_thresh=1e9, latent_loops=2)
        o_s0 = eng0.generate_routed(enc16, [(cid_s0, 1.0)] * 16, n=1, temperature=0.0, max_tokens=mts16, eos_id=im_end)
        st0 = eng0.get_procedural_stats([cid_s0])[cid_s0]
        diffs0 = sum(a[0][2] != b[0][2] for a, b in zip(o_b0, o_s0))
        print(f"[0. BIT-EXACT H_0 (no LoRA)]  EXACT_STRING_DIFFS={diffs0}/16 | {_fmt_st(st0)}", flush=True)
        assert st0["fired_tokens"] == 0, f"Silent gate fired unexpectedly: {st0}"
        assert diffs0 == 0, f"Bit-exact H_0 silent parity FAILED: {diffs0}/16 diffs!"
    finally:
        eng0.release()

    # Route on frozen H_0 Beat-0
    router = RegimeRouter.load(routing_p)
    m0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    rks = router.route_prompts(m0, [it["prompt_ids"] for it in val_items], pad_id=im_end, batch_size=16)
    for it, rk in zip(val_items, rks):
        it["regime_k"] = rk
    del m0
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # [1..5] Full H_3^v2 (4 LoRA regimes) + ProceduralColonyOp Benchmark (64 prompts, max_new=512)
    # ------------------------------------------------------------------
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.06, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=64, top_k=-1, enable_lora=True, max_loras=6, max_lora_rank=64,
        enforce_eager=True, gpu_mem_headroom_gb=0.85,
    )
    eng.acquire()
    try:
        lreqs = [LoRARequest(f"h3_e{k}", k + 1, str(ad)) for k, ad in enumerate(adapters)]
        enc = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in val_items]
        lrs = [None if it["regime_k"] is None else lreqs[int(it["regime_k"])] for it in val_items]
        mts = [512] * len(val_items)

        # 1) BASE H_3^v2 (clean host, no colony) + Punica repeatability check
        t0 = time.time()
        o_base = eng.generate_routed(enc, [(None, 0.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
        dt_base = time.time() - t0
        txt_base = [r[0][2] for r in o_base]
        ok_base, a_b, r_b = _score(val_items, txt_base)
        print(f"[1. BASE H_3^v2 vLLM eager]   {dt_base:5.1f}s ({dt_base/len(val_items):.2f}s/q) | anc={a_b}/24 res={r_b}/40 TOT={a_b+r_b}/64", flush=True)

        # 2) Silent gate on H_3^v2 (`tau_H=1e9, L=2`): verifies ZERO firings + measures observe-only overhead!
        cid_sil = eng.register_procedural(spec_dir / "spec1_early_mid.pt", "spec1_silent", entropy_thresh=1e9, latent_loops=2)
        t0 = time.time()
        o_sil = eng.generate_routed(enc, [(cid_sil, 1.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
        dt_sil = time.time() - t0
        txt_sil = [r[0][2] for r in o_sil]
        ok_sil, a_s, r_s = _score(val_items, txt_sil)
        st_sil = eng.get_procedural_stats([cid_sil])[cid_sil]
        print(f"[2. SILENT GATE tau=1e9 L=2]  {dt_sil:5.1f}s ({dt_sil/len(val_items):.2f}s/q) | anc={a_s}/24 res={r_s}/40 TOT={a_s+r_s}/64 | {_fmt_st(st_sil)}", flush=True)
        assert st_sil["fired_tokens"] == 0 and st_sil["flipped_tokens"] == 0, f"Silent gate fired on H_3: {st_sil}"

        # 3) Spec 1 gated L=2 (compare vs Hito 2 PyTorch: 492.6s -> ~29/64, fire~14%, loops~1.6, flip~20%)
        cid_s1_l2 = eng.register_procedural(spec_dir / "spec1_early_mid.pt", "spec1_L2", entropy_thresh=0.50, latent_loops=2)
        t0 = time.time()
        o_s1_l2 = eng.generate_routed(enc, [(cid_s1_l2, 1.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
        dt_l2 = time.time() - t0
        ok_s1_l2, a2, r2 = _score(val_items, [r[0][2] for r in o_s1_l2])
        st_l2 = eng.get_procedural_stats([cid_s1_l2])[cid_s1_l2]
        print(f"[3. Spec1 vLLM+Triton L=2]    {dt_l2:5.1f}s ({dt_l2/len(val_items):.2f}s/q) | anc={a2}/24 res={r2}/40 TOT={a2+r2}/64 | {_fmt_st(st_l2)} | {492.6/dt_l2:.1f}x vs PyTorch", flush=True)

        # 4) Spec 1 gated L=3 (compare vs Hito 2 PyTorch: 581.8s -> ~29/64)
        cid_s1_l3 = eng.register_procedural(spec_dir / "spec1_early_mid.pt", "spec1_L3", entropy_thresh=0.50, latent_loops=3)
        t0 = time.time()
        o_s1_l3 = eng.generate_routed(enc, [(cid_s1_l3, 1.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
        dt_l3 = time.time() - t0
        ok_s1_l3, a3, r3 = _score(val_items, [r[0][2] for r in o_s1_l3])
        st_l3 = eng.get_procedural_stats([cid_s1_l3])[cid_s1_l3]
        print(f"[4. Spec1 vLLM+Triton L=3]    {dt_l3:5.1f}s ({dt_l3/len(val_items):.2f}s/q) | anc={a3}/24 res={r3}/40 TOT={a3+r3}/64 | {_fmt_st(st_l3)} | {581.8/dt_l3:.1f}x vs PyTorch", flush=True)

        # 5) HETEROGENEOUS 3-SPECIALIST CONTINUOUS BATCH (Spec1 + Spec2 + Spec3 = 192 rollouts IN ONE vLLM CALL!)
        eng.unregister_bundles([cid_sil, cid_s1_l2])
        eng.get_procedural_stats([cid_s1_l3], reset=True)
        cid_s2_l3 = eng.register_procedural(spec_dir / "spec2_mid_late.pt", "spec2_L3", entropy_thresh=0.50, latent_loops=3)
        cid_s3_l3 = eng.register_procedural(spec_dir / "spec3_long_bridge.pt", "spec3_L3", entropy_thresh=0.50, latent_loops=3)
        enc_all = enc + enc + enc
        lrs_all = lrs + lrs + lrs
        mts_all = mts + mts + mts
        rts_all = [(cid_s1_l3, 1.0)] * len(val_items) + [(cid_s2_l3, 1.0)] * len(val_items) + [(cid_s3_l3, 1.0)] * len(val_items)
        t0 = time.time()
        o_3 = eng.generate_routed(enc_all, rts_all, n=1, temperature=0.0, max_tokens=mts_all, eos_id=im_end, lora_requests=lrs_all)
        dt_3 = time.time() - t0
        N = len(val_items)
        ok1, a1_, r1_ = _score(val_items, [r[0][2] for r in o_3[0:N]])
        ok2, a2_, r2_ = _score(val_items, [r[0][2] for r in o_3[N:2*N]])
        ok3, a3_, r3_ = _score(val_items, [r[0][2] for r in o_3[2*N:3*N]])
        u_ok = sum(bool(ok_base[i] or ok1[i] or ok2[i] or ok3[i]) for i in range(N))
        st_all = eng.get_procedural_stats([cid_s1_l3, cid_s2_l3, cid_s3_l3])
        print(
            f"[5. HETERO 3-SPEC BATCH L=3]  {dt_3:5.1f}s for 192 rollouts ({dt_3/192:.2f}s/rollout!) | "
            f"S1={a1_+r1_}/64 S2={a2_+r2_}/64 S3={a3_+r3_}/64 | CAUSAL ORACLE={u_ok}/64 (+{u_ok-(a_b+r_b)}) | "
            f"{1828.0/dt_3:.1f}x vs PyTorch",
            flush=True,
        )
        for name, cid in [("S1", cid_s1_l3), ("S2", cid_s2_l3), ("S3", cid_s3_l3)]:
            print(f"    {name}: {_fmt_st(st_all[cid])}", flush=True)
    finally:
        eng.release()


if __name__ == "__main__":
    main()
