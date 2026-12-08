"""Hito M0 / Experiment 3 Evaluator: Router + Specialist `.colony` Bundles vs Shared Stack (SPEC §5).

Exports specialist `.colony` bundles (`safetensors` + `manifest.json` + embedded System 1 routing signatures),
verifies bundle size & numerical parity vs `MultiColonySinglePassHook`, benchmarks two System 1 routers
(fast `<1 ms` `HostEmbeddingEncoder` and zero-friction embedded `HostMidLayerEncoder`), and compares
real autoregressive greedy performance across all 4 disjoint reserved test sets (`linear_cot`,
`arc_challenge`, `gsm8k`, `C`) via heterogeneous batching in `ColonyHFEngine`.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

from colony_serving import (  # noqa: E402
    ColonyRegistry,
    ColonyRouter,
    HostEmbeddingEncoder,
    HostMidLayerEncoder,
    export_colony_bundle,
    load_colony_manifest,
    strip_format_instructions,
)
from colony_serving.bundle import load_colony_tensors  # noqa: E402
from colony_serving.vllm_plugin import ColonyHFEngine  # noqa: E402
from colony_world.benchmarks import load_benchmark, verify_answer  # noqa: E402
from colony_world.colony_net import ColonyNet  # noqa: E402
from colony_world.dual_surrogate import MultiColonySinglePassHook  # noqa: E402
from colony_world.tools.colony_sleep import _start_of, load_full_host  # noqa: E402


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def _load_member_for_parity(ck_path: Path, dev: torch.device) -> dict:
    ck = torch.load(ck_path, map_location="cpu")
    col = ColonyNet.from_state_dict(ck["colony_state"], device=dev)
    return dict(
        colony=col,
        world_j=int(ck["world_j"]),
        f_scale=float(ck.get("f_scale", 1.0)),
        mu_x=ck["mu_x"],
        sd_x=ck["sd_x"],
        pca_bases=ck.get("pca_bases"),
    )


@torch.no_grad()
def verify_bundle_parity(
    model,
    tok,
    plain,
    registry: ColonyRegistry,
    layers: List[int],
    ck_paths: Sequence[Path],
    colony_id: str,
    sample_prompt: str,
    beta: float,
    dev: torch.device,
) -> float:
    """Measure max abs logit diff between `ColonyHFEngine` (`.colony` bundle) and `MultiColonySinglePassHook`."""
    ids = plain.encode(sample_prompt)
    st = _start_of(plain, sample_prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    attn = torch.ones_like(inp)

    # Reference: MultiColonySinglePassHook on original .pt checkpoint(s)
    members = [_load_member_for_parity(p, dev) for p in ck_paths]
    hook = MultiColonySinglePassHook(model, members, beta=beta, layers=layers)
    hook.arm(start=st)
    try:
        out_ref = model(input_ids=inp, attention_mask=attn, use_cache=True)
        lg_ref0 = out_ref.logits[0, -1, :].float()
        next_tok = int(lg_ref0.argmax().item())
        out_ref1 = model(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=dev),
            past_key_values=out_ref.past_key_values,
            use_cache=True,
        )
        lg_ref1 = out_ref1.logits[0, -1, :].float()
    finally:
        hook.disarm()
        hook.close()

    # Production runtime: ColonyRegistry + DenseBatchPlan via ColonyHFEngine hook
    from colony_serving.vllm_plugin import DenseBatchPlan, colony_forward_context

    rid = "parity-check-0"
    fs_srv = float(registry.get_manifest(colony_id).get("default_f_scale", 1.0))
    registry.alloc_request(rid, colony_id)
    try:
        plan = DenseBatchPlan(
            colony_ids=[colony_id],
            req_ids=[rid],
            f_scales=[fs_srv],
            start_per_row=[st],
        )
        with colony_forward_context(registry, dense_plan=plan):
            out_srv = model(input_ids=inp, attention_mask=attn, use_cache=True)
            lg_srv0 = out_srv.logits[0, -1, :].float()
            out_srv1 = model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=dev),
                past_key_values=out_srv.past_key_values,
                use_cache=True,
            )
            lg_srv1 = out_srv1.logits[0, -1, :].float()
    finally:
        registry.free_request(rid)

    d0 = float((lg_ref0 - lg_srv0).abs().max().item())
    d1 = float((lg_ref1 - lg_srv1).abs().max().item())
    t0_eq = int(lg_ref0.argmax().item()) == int(lg_srv0.argmax().item())
    t1_eq = int(lg_ref1.argmax().item()) == int(lg_srv1.argmax().item())
    return dict(prefill_max_diff=round(d0, 5), decode_max_diff=round(d1, 5), top1_match=bool(t0_eq and t1_eq))


def eval_engine_on_benchmarks(
    engine: ColonyHFEngine,
    plain,
    bench_map: Dict[str, dict],
    *,
    colony_override_map: Optional[Dict[str, Optional[str]]] = None,
    batch_size: int = 128,
    strip_route_prompt: bool = False,
) -> Tuple[Dict[str, dict], Dict[str, Dict[str, int]], List[float]]:
    """Evaluate all reserved benchmarks via `ColonyHFEngine` (heterogeneous batching across all domains!)."""
    # Group by max_new_tokens so short C (32) and MCQ (128) don't wait for gsm8k (192), while still
    # mixing heterogeneous colonies inside each length bucket!
    items: List[Tuple[str, int, dict, List[int], int, int]] = []
    for b_name, bm in bench_map.items():
        for qi, t in enumerate(bm["reserved"]):
            ids = plain.encode(t["prompt"])
            st = _start_of(plain, t["prompt"])
            mnt = int(t.get("max_new_tokens", 128))
            items.append((b_name, qi, t, ids, st, mnt))

    # Bucket by max_new_tokens, then sort by prompt length within bucket
    buckets: Dict[int, List[int]] = {}
    for idx, it in enumerate(items):
        buckets.setdefault(it[5], []).append(idx)

    right_by_b: Dict[str, List[bool]] = {b: [False] * len(bm["reserved"]) for b, bm in bench_map.items()}
    lens_by_b: Dict[str, List[int]] = {b: [0] * len(bm["reserved"]) for b, bm in bench_map.items()}
    confusion: Dict[str, Dict[str, int]] = {b: {} for b in bench_map}
    latencies_ms: List[float] = []

    for mnt, idxs in sorted(buckets.items()):
        idxs.sort(key=lambda i: len(items[i][3]))
        for i0 in range(0, len(idxs), batch_size):
            chunk = idxs[i0:i0 + batch_size]
            reqs = []
            for idx in chunk:
                b_name, qi, t, ids, st, _ = items[idx]
                r_prompt = strip_format_instructions(t["prompt"]) if strip_route_prompt else t["prompt"]
                req = dict(
                    req_id=f"{b_name}-{qi}",
                    input_ids=ids,
                    start_pos=st,
                    prompt=r_prompt,
                )
                if colony_override_map is not None:
                    ov = colony_override_map.get(b_name)
                    req["colony_id"] = "none" if ov is None else ov
                else:
                    req["colony_id"] = "auto"
                reqs.append(req)
            outs = engine.generate_batch(reqs, max_new_tokens=mnt, temperature=0.0)
            for idx, res in zip(chunk, outs):
                b_name, qi, t, _, _, _ = items[idx]
                ok = verify_answer(res.text, t["answer"], t["verifier"])
                right_by_b[b_name][qi] = bool(ok)
                lens_by_b[b_name][qi] = int(res.completion_tokens)
                chosen = res.route.colony_id or "__clean_host__"
                confusion[b_name][chosen] = confusion[b_name].get(chosen, 0) + 1
                latencies_ms.append(float(res.route.latency_ms))

    summary: Dict[str, dict] = {}
    for b_name in bench_map:
        n = len(right_by_b[b_name])
        r = sum(int(x) for x in right_by_b[b_name])
        al = sum(lens_by_b[b_name]) / max(n, 1)
        summary[b_name] = dict(right=r, n=n, pct=round(100.0 * r / max(n, 1), 2), avg_len=round(al, 1))
    return summary, confusion, latencies_ms


def main():
    ap = argparse.ArgumentParser(description="Hito M0 / Exp 3: Export .colony bundles and benchmark Router vs Shared Stack.")
    ap.add_argument("--out", required=True, help="Output directory for exported bundles and m0_report.json")
    ap.add_argument("--host-model", required=True, help="Frozen host model directory (e.g. runs/.models/qwen15)")
    ap.add_argument("--lin-ckpt", required=True, help="Specialist round1_champion.pt for linear_cot")
    ap.add_argument("--arc-ckpt", default="", help="Optional specialist round1_champion.pt for arc_challenge (empty = abstain to clean host)")
    ap.add_argument("--gsm-ckpts", required=True, help="Comma-separated champion ckpt(s) for gsm8k specialist")
    ap.add_argument("--shared-ckpts", default="", help="Optional comma-separated Exp 2 shared stack ckpts for parity/eval")
    ap.add_argument("--n-life-fit", type=int, default=160, help="Disjoint train prompts per domain for router/signatures")
    ap.add_argument("--n-reserved", type=int, default=150)
    ap.add_argument("--n-reserved-c", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--beta", type=float, default=0.04)
    a = ap.parse_args()

    out = Path(a.out)
    bundles_dir = out / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    print("=== HITO M0 / EXP 3: ROUTER + 3 SPECIALIST .COLONY BUNDLES VS SHARED STACK ===", flush=True)

    # 1. Load disjoint benchmarks (life for router/signatures, reserved for evaluation)
    bench_map = {
        "linear_cot": load_benchmark("linear_cot", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved),
        "arc_challenge": load_benchmark("arc_challenge", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved),
        "gsm8k": load_benchmark("gsm8k", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved),
        "C": load_benchmark("C", n_life=a.n_life_fit, n_holdout=10, n_reserved=a.n_reserved_c),
    }

    # 2. Load frozen host once
    model_path = Path(a.host_model).resolve()
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype="auto", attn_implementation="auto", model_path=model_path)
    hs["writer"].close()
    model, tok, plain = hs["model"], hs["tok"], hs["plain"]
    dev = hs["dev"]
    L, H = hs["L"], hs["H"]
    d_model = int(getattr(model.config, "hidden_size", 0))
    layers = list(range(L))
    base_tag = model_path.name
    print(f"Host loaded: {base_tag} ({L}L x {H}, d={d_model}, dtype={hs['dtype']})", flush=True)

    # 3. Compute System 1 Mid-Layer signatures (for embedded .colony bundles)
    mid_layer = L // 2
    mid_enc = HostMidLayerEncoder(model, tok, target_layer=mid_layer)
    sigs = {}
    for bn in ("linear_cot", "arc_challenge", "gsm8k"):
        ps = [t["prompt"] for t in bench_map[bn]["life"][:64]]
        sigs[bn] = mid_enc.compute_colony_signature(ps)
        print(
            f"  [Sig {bn}] layer={mid_layer} sim_mean={sigs[bn]['sim_mean']:.3f} "
            f"sim_p10={sigs[bn]['sim_p10']:.3f} neu_p95={sigs[bn]['neu_p95']:.3f} ood_floor={sigs[bn]['ood_floor']:.3f}",
            flush=True,
        )

    # 4. Export compact .colony bundles
    lin_ck = Path(a.lin_ckpt)
    arc_ck = Path(a.arc_ckpt) if a.arc_ckpt.strip() else None
    has_arc = (arc_ck is not None and arc_ck.exists())
    gsm_cks = [Path(p.strip()) for p in a.gsm_ckpts.split(",") if p.strip()]
    shared_cks = [Path(p.strip()) for p in a.shared_ckpts.split(",") if p.strip()]

    exported: Dict[str, dict] = {}
    b_lin = export_colony_bundle(
        bundles_dir / "linear_cot_q15.colony", "linear_cot_q15",
        checkpoint_path=lin_ck, beta=a.beta, base_model_id=base_tag,
        domain_tags=["linear_cot"], routing_signature=sigs["linear_cot"],
    )
    b_arc = None
    if has_arc:
        b_arc = export_colony_bundle(
            bundles_dir / "arc_q15.colony", "arc_q15",
            checkpoint_path=arc_ck, beta=a.beta, base_model_id=base_tag,
            domain_tags=["arc_challenge"], routing_signature=sigs["arc_challenge"],
        )
    gsm_member_ids = []
    for i, ck in enumerate(gsm_cks, start=1):
        cid = f"gsm8k_r{i}_q15" if len(gsm_cks) > 1 else "gsm8k_q15"
        sig_use = sigs["gsm8k"] if len(gsm_cks) == 1 else None
        bd = export_colony_bundle(
            bundles_dir / f"{cid}.colony", cid,
            checkpoint_path=ck, beta=a.beta, base_model_id=base_tag,
            domain_tags=["gsm8k"], routing_signature=sig_use,
        )
        gsm_member_ids.append((cid, bd))

    shared_member_ids = []
    for i, ck in enumerate(shared_cks, start=1):
        cid = f"exp2_r{i}_q15"
        bd = export_colony_bundle(
            bundles_dir / f"{cid}.colony", cid,
            checkpoint_path=ck, beta=a.beta, base_model_id=base_tag,
            domain_tags=["shared"], routing_signature=None,
        )
        shared_member_ids.append((cid, bd))

    # 5. Build ColonyRegistry & register all bundles + named stacks
    registry = ColonyRegistry(device=dev, host_L=L, host_H=H, host_d_model=d_model, max_gpu_colonies=16)
    base_bundles = [("linear_cot_q15", b_lin)] + ([("arc_q15", b_arc)] if b_arc is not None else [])
    for cid, bd in base_bundles + gsm_member_ids + shared_member_ids:
        m = registry.register(bd, warm_gpu=True)
        kb = m["weights_bytes"] / 1024.0
        exported[cid] = dict(bundle=str(bd), weights_kb=round(kb, 1), n_alive=m["n_alive"], f_scale=m["default_f_scale"])
        print(f"  [Bundle] {cid:16s}: {kb:6.1f} KB ({m['n_alive']} alive, f_scale={m['default_f_scale']})", flush=True)

    gsm_target_id = "gsm8k_q15"
    if len(gsm_member_ids) > 1:
        registry.register_stack(gsm_target_id, [c for c, _ in gsm_member_ids], domain_tags=["gsm8k"], warm_gpu=True)
    shared_target_id = None
    if shared_member_ids:
        shared_target_id = "exp2_shared_q15"
        registry.register_stack(shared_target_id, [c for c, _ in shared_member_ids], domain_tags=["shared"], warm_gpu=True)

    # 6. Install ColonyHFEngine hooks ONCE and run numerical parity check vs MultiColonySinglePassHook!
    emb_enc = HostEmbeddingEncoder(model, tok)
    router_a = ColonyRouter(encoder=emb_enc, min_certainty=0.35, min_ood_sim=0.10)
    router_a.fit_domain("linear_cot_q15", [strip_format_instructions(t["prompt"]) for t in bench_map["linear_cot"]["life"]])
    if has_arc:
        router_a.fit_domain("arc_q15", [strip_format_instructions(t["prompt"]) for t in bench_map["arc_challenge"]["life"]])
    router_a.fit_domain(gsm_target_id, [strip_format_instructions(t["prompt"]) for t in bench_map["gsm8k"]["life"]])
    bg_prompts = [strip_format_instructions(t["prompt"]) for t in bench_map["C"]["life"]]
    if not has_arc:
        bg_prompts += [strip_format_instructions(t["prompt"]) for t in bench_map["arc_challenge"]["life"]]
    router_a.fit_background(bg_prompts)

    router_b = ColonyRouter(encoder=mid_enc, min_certainty=0.35)
    # Register embedded bundle signatures for active top-level specialists ONLY (unspecialized domains -> OOD clean host!)
    for cid, bd in base_bundles:
        router_b.register_bundle_signature(cid, load_colony_manifest(bd), load_colony_tensors(bd, device="cpu"))
    if len(gsm_member_ids) == 1:
        _, bd_g = gsm_member_ids[0]
        router_b.register_bundle_signature(gsm_target_id, load_colony_manifest(bd_g), load_colony_tensors(bd_g, device="cpu"))
    else:
        # Register stack-level signature from the gsm8k prototype
        gsm_sig_manifest = dict(
            default_f_scale=1.0,
            routing=dict(
                encoder="host_mid_layer",
                layer=mid_layer,
                sim_mean=float(sigs["gsm8k"]["sim_mean"]),
                sim_p10=float(sigs["gsm8k"]["sim_p10"]),
                neu_p95=float(sigs["gsm8k"]["neu_p95"]),
                ood_floor=float(sigs["gsm8k"]["ood_floor"]),
            ),
        )
        router_b.register_bundle_signature(gsm_target_id, gsm_sig_manifest, {"routing_proto": sigs["gsm8k"]["proto"]})

    engine = ColonyHFEngine(model, tok, registry, router_a, device=dev)

    # Numerical parity check (before running full evals)
    parity = {}
    parity["linear_cot_q15"] = verify_bundle_parity(
        model, tok, plain, registry, layers, [lin_ck], "linear_cot_q15",
        bench_map["linear_cot"]["reserved"][0]["prompt"], a.beta, dev,
    )
    parity[gsm_target_id] = verify_bundle_parity(
        model, tok, plain, registry, layers, gsm_cks, gsm_target_id,
        bench_map["gsm8k"]["reserved"][0]["prompt"], a.beta, dev,
    )
    print(f"  [Parity] linear_cot={parity['linear_cot_q15']} | gsm8k={parity[gsm_target_id]}", flush=True)

    # 7. Evaluate ALL configurations on the 700 reserved prompts!
    def _avg(s: Dict[str, dict]) -> float:
        return round(sum(v["pct"] for v in s.values()) / len(s), 2)

    def _fmt(tag: str, s: Dict[str, dict], dt: float) -> str:
        parts = [f"{k}:{v['right']}/{v['n']} ({v['pct']:.1f}%)" for k, v in s.items()]
        return f"  [{tag:28s} ({dt:5.1f}s)] " + " | ".join(parts) + f" || AVG={_avg(s):.2f}%"

    results = {}

    t0 = time.time()
    s_base, _, _ = eval_engine_on_benchmarks(
        engine, plain, bench_map,
        colony_override_map={"linear_cot": None, "arc_challenge": None, "gsm8k": None, "C": None},
        batch_size=a.batch_size,
    )
    print(_fmt("Base Clean Qwen-1.5B", s_base, time.time() - t0), flush=True)
    results["base"] = dict(reserved=s_base, avg_pct=_avg(s_base))

    if shared_target_id is not None:
        t0 = time.time()
        s_sh, _, _ = eval_engine_on_benchmarks(
            engine, plain, bench_map,
            colony_override_map={k: shared_target_id for k in bench_map},
            batch_size=a.batch_size,
        )
        print(_fmt("Shared Stack (Exp 2, s=3)", s_sh, time.time() - t0), flush=True)
        results["shared_stack_exp2"] = dict(reserved=s_sh, avg_pct=_avg(s_sh))

    arc_expected = "arc_q15" if has_arc else None
    t0 = time.time()
    s_ora, _, _ = eval_engine_on_benchmarks(
        engine, plain, bench_map,
        colony_override_map={"linear_cot": "linear_cot_q15", "arc_challenge": arc_expected, "gsm8k": gsm_target_id, "C": None},
        batch_size=a.batch_size,
    )
    print(_fmt("Oracle Specialists + Clean", s_ora, time.time() - t0), flush=True)
    results["oracle_specialists"] = dict(reserved=s_ora, avg_pct=_avg(s_ora))

    # Router A: HostEmbeddingEncoder (<1 ms) + System 1 calibrated head (evaluated on STRIPPED task text!)
    engine.router = router_a
    t0 = time.time()
    s_ra, conf_ra, lat_ra = eval_engine_on_benchmarks(
        engine, plain, bench_map, colony_override_map=None, batch_size=a.batch_size, strip_route_prompt=True,
    )
    expected_map = {
        "linear_cot": "linear_cot_q15",
        "arc_challenge": "arc_q15" if has_arc else "__clean_host__",
        "gsm8k": gsm_target_id,
        "C": "__clean_host__",
    }
    ra_hits = sum(conf_ra[b].get(expected_map[b], 0) for b in bench_map)
    ra_tot = sum(sum(conf_ra[b].values()) for b in bench_map)
    ra_acc = round(100.0 * ra_hits / max(ra_tot, 1), 2)
    ra_lat = dict(mean_ms=round(statistics.mean(lat_ra), 3), p50_ms=round(_percentile(lat_ra, 0.50), 3), p95_ms=round(_percentile(lat_ra, 0.95), 3))
    print(_fmt("Router A (HostEmb <1ms)", s_ra, time.time() - t0) + f" | route_acc={ra_acc:.1f}% p50={ra_lat['p50_ms']:.2f}ms p95={ra_lat['p95_ms']:.2f}ms", flush=True)
    print(f"    [Router A confusion] {conf_ra}", flush=True)
    results["router_a_host_emb"] = dict(reserved=s_ra, avg_pct=_avg(s_ra), route_acc_pct=ra_acc, confusion=conf_ra, latency=ra_lat)

    # Router B: HostMidLayerEncoder (zero-friction embedded bundle signatures)
    engine.router = router_b
    t0 = time.time()
    s_rb, conf_rb, lat_rb = eval_engine_on_benchmarks(
        engine, plain, bench_map, colony_override_map=None, batch_size=a.batch_size, strip_route_prompt=False,
    )
    rb_hits = sum(conf_rb[b].get(expected_map[b], 0) for b in bench_map)
    rb_tot = sum(sum(conf_rb[b].values()) for b in bench_map)
    rb_acc = round(100.0 * rb_hits / max(rb_tot, 1), 2)
    rb_lat = dict(mean_ms=round(statistics.mean(lat_rb), 3), p50_ms=round(_percentile(lat_rb, 0.50), 3), p95_ms=round(_percentile(lat_rb, 0.95), 3))
    print(_fmt("Router B (MidLayer EmbSig)", s_rb, time.time() - t0) + f" | route_acc={rb_acc:.1f}% p50={rb_lat['p50_ms']:.2f}ms p95={rb_lat['p95_ms']:.2f}ms", flush=True)
    print(f"    [Router B confusion] {conf_rb}", flush=True)
    results["router_b_mid_layer"] = dict(reserved=s_rb, avg_pct=_avg(s_rb), route_acc_pct=rb_acc, confusion=conf_rb, latency=rb_lat)

    report = dict(
        host=base_tag, L=L, H=H, d_model=d_model,
        bundles=exported,
        parity_max_abs_diff=parity,
        results=results,
        total_elapsed=round(time.time() - t_all, 1),
    )
    out_json = out / "m0_report.json"
    json.dump(report, open(out_json, "w", encoding="utf-8"), indent=2)
    print(f"\n=== DONE {out_json} in {report['total_elapsed']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
