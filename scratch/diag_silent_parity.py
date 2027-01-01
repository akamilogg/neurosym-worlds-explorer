#!/usr/bin/env python3
"""20s diagnostic for silent-gate parity (`BASE` vs `spec1_silent` tau_H=1e9) in vLLM+Triton."""
from __future__ import annotations
import os, sys, time
from pathlib import Path

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.lora.request import LoRARequest
from colony_world.tools.colony_v3_qwen_specialists import build_e0_panels
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
from colony_world.v3.regime_host import RegimeRouter, parse_regime_adapter_spec
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def _rpc_install_probe(worker):
    import colony_serving.vllm_plugin as vp
    from colony_serving.procedural_op import ProceduralColonyOp
    stats = dict(gated_calls=0, observe_calls=0, loop_calls=0, fired_reqs=0,
                 begin_none_gate=0, begin_obs_gate=0, begin_loop_gate=0,
                 max_on_sum=0.0, pf_on_last_true=0, max_H0=0.0)
    vp._DIAG_STATS = stats
    orig_gmf = vp._run_gated_model_forward
    def _wrap_gmf(runner, orig_mf, *args, **kwargs):
        stats["gated_calls"] += 1
        return orig_gmf(runner, orig_mf, *args, **kwargs)
    vp._run_gated_model_forward = _wrap_gmf

    orig_bs = ProceduralColonyOp.begin_step
    def _wrap_bs(self, *args, **kwargs):
        ctx = vp.get_active_colony_context()
        gm = getattr(ctx, "gate_mode", None) if ctx is not None else None
        if gm is None:
            stats["begin_none_gate"] += 1
        elif gm == "observe":
            stats["begin_obs_gate"] += 1
        elif gm == "loop":
            stats["begin_loop_gate"] += 1
        st = orig_bs(self, *args, **kwargs)
        if st.get("M_dec", 0) > 0:
            s = float(st["dec_on"].sum().item())
            if s > stats["max_on_sum"]:
                stats["max_on_sum"] = s
        for sp in st.get("pf_spans", ()):
            if sp.get("on_last", False):
                stats["pf_on_last_true"] += 1
        return st
    ProceduralColonyOp.begin_step = _wrap_bs
    return "probe_installed"


def _rpc_read_probe(worker):
    import colony_serving.vllm_plugin as vp
    return dict(getattr(vp, "_DIAG_STATS", {}))


def main():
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
    val_items = [it for it in panels["cal_val"] if it["domain"] != "C"][:16]

    router = RegimeRouter.load(routing_p)
    m0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    rks = router.route_prompts(m0, [it["prompt_ids"] for it in val_items], pad_id=im_end, batch_size=16)
    for it, rk in zip(val_items, rks):
        it["regime_k"] = rk
    del m0
    torch.cuda.empty_cache()

    for apc in (True, False):
        print(f"\n================ enable_prefix_caching={apc} ================", flush=True)
        eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, base_model, beta=0.06, max_model_len=MAX_MODEL_LEN,
            max_num_seqs=64, top_k=-1, enable_lora=True, max_loras=6, max_lora_rank=64,
            enforce_eager=True, enable_prefix_caching=apc, gpu_mem_headroom_gb=0.85,
        )
        eng.acquire()
        try:
            print("Probe:", eng.llm.collective_rpc(_rpc_install_probe), flush=True)
            lreqs = [LoRARequest(f"h3_e{k}", k + 1, str(ad)) for k, ad in enumerate(adapters)]
            enc = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in val_items]
            lrs = [None if it["regime_k"] is None else lreqs[int(it["regime_k"])] for it in val_items]
            mts = [256] * len(val_items)

            o_base = eng.generate_routed(enc, [(None, 0.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
            txt_base = [r[0][2] for r in o_base]

            cid_sil = eng.register_procedural(spec_dir / "spec1_early_mid.pt", "spec1_silent", entropy_thresh=1e9, latent_loops=2)
            o_sil = eng.generate_routed(enc, [(cid_sil, 1.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
            txt_sil = [r[0][2] for r in o_sil]

            o_zero = eng.generate_routed(enc, [(cid_sil, 0.0)] * len(val_items), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, lora_requests=lrs)
            txt_zero = [r[0][2] for r in o_zero]

            st = eng.llm.collective_rpc(_rpc_read_probe)[0]
            print("PROBE STATS:", st, flush=True)
            d_bs = sum(a != b for a, b in zip(txt_base, txt_sil))
            d_bz = sum(a != b for a, b in zip(txt_base, txt_zero))
            d_sz = sum(a != b for a, b in zip(txt_sil, txt_zero))
            print(f"DIFFS: base_vs_sil={d_bs}/16 | base_vs_zero={d_bz}/16 | sil_vs_zero={d_sz}/16", flush=True)
            for i in range(len(val_items)):
                if txt_base[i] != txt_sil[i]:
                    t1, t2 = o_base[i][0][0], o_sil[i][0][0]
                    first_diff = next((j for j, (a, b) in enumerate(zip(t1, t2)) if a != b), min(len(t1), len(t2)))
                    print(f"  Diff idx={i} first_tok_diff={first_diff} len=({len(t1)},{len(t2)})", flush=True)
                    print(f"    BASE: {txt_base[i][:140]!r}", flush=True)
                    print(f"    SIL : {txt_sil[i][:140]!r}", flush=True)
                    break
        finally:
            eng.release()


if __name__ == "__main__":
    main()
