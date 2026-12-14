"""Step 3: Multi-Seed Vector Soup, Per-Layer Dose (4-Band), Random-Partner Control, and Routed vLLM Evaluation.

Strict zero-test-leakage protocol:
  1. Calibrate unit-scale fixed sparse direction vectors for accepted seeds on train[480..544) (64 qs).
  2. Match per-layer residual-stream write norm ||W_down_l @ v_l||_2 to reference `s201` across all single seeds,
     renormalized multi-seed soups (`soup_top2`, `soup_all4`, `soup_w4`), and matched-norm random-partner control
     (`ctrl_s201_rand`). Export each as a <40 KB `v2_sparse_vector` `.colony` bundle.
  3. Select best soup, scalar dose, and 4-band per-layer dose profile strictly on untouched validation
     `gsm8k_calc` train[1850..2100) (250 qs, never seen in Day/Trace/Sleep/Consolidate).
  4. Confirm blind on full `gsm8k_calc` (1,319 qs, max_new=512), `gsm8k_std` (1,319 qs), `svamp_calc` (300),
     `gsm_symbolic_calc` (300), and run a live heterogeneous System 1 auto-routed vLLM evaluation mixing math
     and non-math (`arc_challenge`, `openbookqa`, `C`) in a single engine session.
"""
import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open

from colony_serving import (
    ColonyRegistry,
    ColonyRouter,
    HostMidLayerEncoder,
    export_vector_bundle,
    load_colony_manifest,
)
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.colony_net import ColonyNet
from colony_world.tools.benchmark_loop import _mcnemar_exact_p, resolve_resume_checkpoints
from colony_world.tools.colony_sleep import _start_of, load_full_host
from colony_world.tools.stack_vector import calibrate_stack_vector, vector_to_cpu
from colony_world.vllm_colony_engine import ColonyVLLMEngine


DEADLINES = (128, 192, 256, 384, 512)


def _save(path: Path, obj: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _paired(base_r, cand_r):
    u = sum(1 for a, b in zip(base_r, cand_r) if (not a) and b)
    d = sum(1 for a, b in zip(base_r, cand_r) if a and (not b))
    return u, d, _mcnemar_exact_p(u, d)


def _summ(rec: dict) -> dict:
    n = len(rec["right"])
    ok = sum(rec["right"])
    ok_eos = sum(1 for r, s in zip(rec["right"], rec["stopped"]) if r and s)
    trunc = n - sum(rec["stopped"])
    dl = {
        str(lim): round(
            100.0 * sum(1 for r, s, ln in zip(rec["right"], rec["stopped"], rec["lens"]) if r and s and ln <= lim)
            / max(n, 1),
            2,
        )
        for lim in DEADLINES
    }
    return dict(
        n=n, right=ok, pct=round(100.0 * ok / max(n, 1), 2),
        pct_eos=round(100.0 * ok_eos / max(n, 1), 2),
        avg_len=round(sum(rec["lens"]) / max(n, 1), 1),
        trunc=trunc, deadlines=dl,
    )


def _load_down_proj_weights(model_dir: Path, L: int) -> dict:
    W = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith("mlp.down_proj.weight"):
                    li = int(k.split(".")[2])
                    W[li] = f.get_tensor(k).float()
    assert len(W) == L, f"Expected {L} down_proj weights, found {len(W)}"
    return W


def _residual_cosines(vecs: dict, W: dict, L: int) -> dict:
    R = {}
    for name, cv in vecs.items():
        R[name] = {}
        for li in range(L):
            u, v = cv["union"][li], cv["constant"][li]
            if u is not None and v is not None:
                R[name][li] = W[li][:, u.long()] @ v.float()
    cos = torch.nn.functional.cosine_similarity
    out = {}
    names = sorted(R.keys())
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cs = [float(cos(R[a][li], R[b][li], dim=0)) for li in range(L) if li in R[a] and li in R[b]]
            g_a = sum(R[a].values())
            g_b = sum(R[b].values())
            out[f"{a}|{b}"] = dict(
                mean_layer_cos=round(sum(cs) / max(len(cs), 1), 4),
                global_cos=round(float(cos(g_a, g_b, dim=0)), 4),
            )
    return out


def _build_norm_matched_soup(vecs: dict, weights_map: dict, W: dict, ref_targets: list, L: int, H: int) -> dict:
    """Weighted sum of residual-norm-matched sparse vectors, renormalized per layer to exact `ref_targets[li]`."""
    union_out, const_out = [], []
    for li in range(L):
        w_l = W[li]
        dense = torch.zeros(H, dtype=torch.float32)
        for name, alpha in weights_map.items():
            if alpha == 0.0:
                continue
            u = vecs[name]["union"][li]
            v = vecs[name]["constant"][li]
            if u is None or v is None or u.numel() == 0:
                continue
            u_l = u.long()
            v_l = v.float()
            r_norm = float((w_l[:, u_l] @ v_l).norm().item())
            if r_norm <= 1e-12:
                continue
            # Match every component to target residual norm BEFORE weighted combination
            v_matched = v_l * (ref_targets[li] / r_norm)
            dense.index_add_(0, u_l, float(alpha) * v_matched)
        u_nz = dense.nonzero().view(-1)
        if u_nz.numel() == 0:
            union_out.append(None)
            const_out.append(None)
            continue
        v_nz = dense[u_nz]
        post_n = float((w_l[:, u_nz] @ v_nz).norm().item())
        gain = ref_targets[li] / max(post_n, 1e-12)
        union_out.append(u_nz.clone())
        const_out.append((v_nz * gain).clone())
    return dict(layers=list(range(L)), union=union_out, constant=const_out)


def _expand_bands(band_weights: list, L: int) -> list:
    """Expand 4 band weights to length L, normalized to unit RMS so average energy matches scalar dose."""
    rms = math.sqrt(sum(w * w for w in band_weights) / len(band_weights))
    normed = [w / max(rms, 1e-6) for w in band_weights]
    out = []
    for li in range(L):
        bi = min(len(normed) - 1, int(li * len(normed) / L))
        out.append(round(normed[bi], 4))
    return out


def main():
    ap = argparse.ArgumentParser(prog="colony_world.tools.vector_soup_experiment")
    ap.add_argument("out", help="output directory on E: drive")
    ap.add_argument("--runs", required=True, help="comma-separated label=run_dir entries")
    ap.add_argument("--host-model", default="/root/.models/qwen15")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--cal-n", type=int, default=64)
    ap.add_argument("--val-n", type=int, default=250)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundles_dir = out / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    res_path = out / "soup_results.json"
    res = _load(res_path)

    run_specs = [tuple(x.split("=", 1)) for x in a.runs.split(",") if "=" in x]
    model_dir = Path(a.host_model).resolve()

    # Load HF host once for Phase 1 vector calibration + HostMidLayerEncoder routing signature
    hs = load_full_host(
        [dict(prompt="What is 10 + 10?", answer="20")],
        layers=None, beta=a.beta, dtype=torch.bfloat16, attn_implementation="sdpa", model_path=model_dir,
    )
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers, L, H = hs["layers"], hs["L"], hs["H"]
    d_model = int(model.config.hidden_size)

    # Disjoint train slices:
    #   [0..480)      = Day
    #   [480..544)    = Vector calibration & Router signature (64 qs)
    #   [1600..1850)  = Consolidate holdout
    #   [1850..2100)  = UNTOUCHED Validation for soup & 4-band layer-dose selection (250 qs)
    gsm_all = load_benchmark("gsm8k_calc", n_life=2100, n_holdout=0, n_reserved=1319)
    cal_tasks = gsm_all["life"][480:480 + a.cal_n]
    val_tasks = [dict(t, max_new_tokens=512) for t in gsm_all["life"][1850:1850 + a.val_n]]
    assert len(cal_tasks) == a.cal_n and len(val_tasks) == a.val_n

    # 1. Calibrate unit-scale vectors for all accepted seeds
    vecs = {}
    hold_gains = {}
    for lab, rdir in run_specs:
        cps = resolve_resume_checkpoints(rdir)
        if not cps:
            continue
        rdir_p = Path(rdir)
        if (rdir_p / "benchmark_report.json").exists():
            rpt = json.loads((rdir_p / "benchmark_report.json").read_text(encoding="utf-8"))
            r1 = rpt["rounds"][0]
            hold_gains[lab] = max(0.5, float(r1["holdout_after"]) - float(r1["holdout_before"]))
        elif (rdir_p / "done.json").exists():
            dj = json.loads((rdir_p / "done.json").read_text(encoding="utf-8"))
            hold_gains[lab] = max(0.5, float(dj["hold_after"]) - float(dj["hold_before"]))
        else:
            hold_gains[lab] = 1.0
        vf = out / f"vec_{lab}.pt"
        if vf.exists():
            vecs[lab] = torch.load(vf, weights_only=False)
            print(f"[Cal cache hit] {lab} (hold_gain={hold_gains[lab]:+.2f})", flush=True)
            continue
        ck = torch.load(cps[-1], map_location="cpu")
        col = ColonyNet.from_state_dict(ck["colony_state"], device=dev)
        st_unit = [dict(colony=col, world_j=int(ck["world_j"]), f_scale=1.0,
                        mu_x=ck["mu_x"], sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases"))]
        cv_raw = calibrate_stack_vector(
            model, tok, plain, im_end, dev, st_unit, cal_tasks, a.beta, layers,
            stack_budget="independent", stack_cap_max=3.0, batch_size=32, mode="generate",
        )
        cv = vector_to_cpu(cv_raw)
        torch.save(cv, vf)
        vecs[lab] = cv
        del col, st_unit, ck, cv_raw
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Calibrated] {lab} in {cv.get('seconds', '?')}s (hold_gain={hold_gains[lab]:+.2f})", flush=True)

    # 2. Compute residual-stream geometry & build matched-norm soups + random-partner control
    W = _load_down_proj_weights(model_dir, L)
    cos_table = _residual_cosines(vecs, W, L)
    print("\n=== PAIRWISE RESIDUAL-STREAM COSINES ===", flush=True)
    for k, v in cos_table.items():
        print(f"  {k:12s}: mean_layer_cos={v['mean_layer_cos']:+.4f}, global_cos={v['global_cos']:+.4f}", flush=True)
    res["residual_cosines"] = cos_table

    top_by_hold = sorted(vecs.keys(), key=lambda k: (hold_gains.get(k, 0.0), k), reverse=True)
    ref_name = top_by_hold[0]
    partner_name = top_by_hold[1] if len(top_by_hold) >= 2 else ref_name
    ref_targets = [
        float((W[li][:, vecs[ref_name]["union"][li].long()] @ vecs[ref_name]["constant"][li].float()).norm().item())
        for li in range(L)
    ]
    res["ref_post_norm_pct"] = [round(100.0 * a.beta * x, 3) for x in ref_targets]
    print(f"Reference ({ref_name}, partner={partner_name}) mean residual write at dose 1 = {sum(res['ref_post_norm_pct'])/L:.3f}% of |h|", flush=True)

    # Random partner on partner_name's exact neuron support
    gen = torch.Generator().manual_seed(42)
    rand_u, rand_c = [], []
    for li in range(L):
        u = vecs[partner_name]["union"][li]
        if u is None:
            rand_u.append(None)
            rand_c.append(None)
            continue
        r = torch.randn(u.shape, generator=gen, dtype=torch.float32)
        rn = float((W[li][:, u.long()] @ r).norm().item())
        rand_u.append(u.clone())
        rand_c.append(r * (ref_targets[li] / max(rn, 1e-12)))
    vecs_with_rand = dict(vecs, _rand=dict(layers=list(range(L)), union=rand_u, constant=rand_c))

    ref_key = f"v_{ref_name}"
    part_key = f"v_{partner_name}"
    ctrl_key = f"ctrl_{ref_name}_rand"
    candidates = {
        ref_key: _build_norm_matched_soup(vecs_with_rand, {ref_name: 1.0}, W, ref_targets, L, H),
        part_key: _build_norm_matched_soup(vecs_with_rand, {partner_name: 1.0}, W, ref_targets, L, H),
        "soup_top2": _build_norm_matched_soup(vecs_with_rand, {ref_name: 1.0, partner_name: 1.0}, W, ref_targets, L, H),
        "soup_all": _build_norm_matched_soup(vecs_with_rand, {k: 1.0 for k in vecs}, W, ref_targets, L, H),
        "soup_weighted": _build_norm_matched_soup(vecs_with_rand, hold_gains, W, ref_targets, L, H),
        ctrl_key: _build_norm_matched_soup(vecs_with_rand, {ref_name: 1.0, "_rand": 1.0}, W, ref_targets, L, H),
    }

    # Compute System 1 HostMidLayerEncoder routing signature on the 64 calibration math prompts
    print("\n=== CALIBRATING SYSTEM 1 ROUTER SIGNATURE (HostMidLayerEncoder) ===", flush=True)
    mid_enc = HostMidLayerEncoder(model, tok)
    math_sig = mid_enc.compute_colony_signature([t["prompt"] for t in cal_tasks], ood_margin=0.05)
    print(
        f"  Math routing sig (L={math_sig['layer']}): sim_mean={math_sig['sim_mean']:.3f}, "
        f"sim_p10={math_sig['sim_p10']:.3f}, neu_p95={math_sig['neu_p95']:.3f}, ood_floor={math_sig['ood_floor']:.3f}",
        flush=True,
    )
    res["routing_sig_meta"] = {k: v for k, v in math_sig.items() if k != "proto"}

    # Export all candidate bundles (<40 KB each!)
    bundle_paths = {}
    for cname, cv in candidates.items():
        bdir = export_vector_bundle(
            bundles_dir / f"{cname}.colony",
            cname,
            union=cv["union"],
            constant=cv["constant"],
            L=L,
            H=H,
            d_model=d_model,
            beta=a.beta,
            f_scale=1.0,
            base_model_id=model_dir.name,
            domain_tags=["math", "gsm8k_calc"],
            routing_signature=math_sig,
            dtype=torch.float16,
        )
        m = load_colony_manifest(bdir)
        bundle_paths[cname] = bdir
        print(f"  Exported {cname:16s}: entries={m['n_alive']:5d}, size={m['weights_bytes']/1024:.1f} KB", flush=True)

    # Precompute System 1 routing decisions on ALL mixed-domain prompts while HF model is still on GPU!
    # (Zero extra cost; uses ONLY the embedded bundle signature — zero test tuning!)
    test_gsm_calc = [dict(t, max_new_tokens=512) for t in gsm_all["reserved"]]
    test_gsm_std = load_benchmark("gsm8k_std", n_life=0, n_holdout=0, n_reserved=1319)["reserved"]
    test_svamp = load_benchmark("svamp_calc", n_life=0, n_holdout=0, n_reserved=300)["reserved"]
    test_sym = load_benchmark("gsm_symbolic_calc", n_life=0, n_holdout=0, n_reserved=300)["reserved"]
    test_arc = load_benchmark("arc_challenge", n_life=0, n_holdout=0, n_reserved=300)["reserved"]
    test_obqa = load_benchmark("openbookqa", n_life=0, n_holdout=0, n_reserved=300)["reserved"]
    test_C = load_benchmark("C", n_life=0, n_holdout=0, n_reserved=250)["reserved"]

    routed_suites = {
        "gsm8k_calc_300": test_gsm_calc[:300],
        "svamp_calc": test_svamp,
        "gsm_symbolic_calc": test_sym,
        "arc_challenge": test_arc,
        "openbookqa": test_obqa,
        "C": test_C,
    }
    # Check routing decisions using ColonyRegistry + ColonyRouter (with HostMidLayerEncoder)
    tmp_reg = ColonyRegistry(device="cpu", host_L=L, host_H=H, host_d_model=d_model)
    router = ColonyRouter(encoder=mid_enc)
    tmp_reg.bind_router(router)
    tmp_reg.register(bundle_paths["soup_top2"], colony_id="math_active")
    routed_flags = {}
    print("\n=== SYSTEM 1 ZERO-SHOT ROUTING AUDIT (HostMidLayerEncoder, embedded bundle proto) ===", flush=True)
    for sname, stasks in routed_suites.items():
        decs = [router.route(t["prompt"], registry=tmp_reg) for t in stasks]
        n_act = sum(1 for d in decs if d.colony_id == "math_active")
        routed_flags[sname] = [d.colony_id == "math_active" for d in decs]
        avg_sim = sum(d.ood_sim for d in decs) / max(len(decs), 1)
        print(
            f"  [Route] {sname:18s}: activated={n_act:3d}/{len(decs)} ({100*n_act/len(decs):5.1f}%), "
            f"mean_cos={avg_sim:+.3f}",
            flush=True,
        )
    res["routing_audit"] = {
        k: dict(activated=sum(v), n=len(v), pct=round(100.0 * sum(v) / max(len(v), 1), 2))
        for k, v in routed_flags.items()
    }
    _save(res_path, res)

    # Release mid_enc reference and clear parent CUDA cache before parking HF host for vLLM!
    del mid_enc, router, tmp_reg, W, vecs_with_rand
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Phase 2: Fast vLLM Validation Search (untouched 250 qs) -> Pick Best Soup + Scalar Dose + 4-Band Layer Doses!
    eng = ColonyVLLMEngine(
        model, dev, tok, str(model_dir), a.beta,
        stack_budget="independent", stack_cap_max=3.0, log=print, enable_prefix_caching=False,
    )
    try:
        for cname, bdir in bundle_paths.items():
            eng.register_bundle(bdir, colony_id=cname)

        val_res = res.setdefault("val_250", {})

        def _run_val(key, cid, dose_val):
            if key in val_res:
                return val_res[key]
            t0 = time.time()
            right, _, lens, seqs = eng.greedy_bench_bundle(val_tasks, plain, cid, im_end, dose=dose_val)
            rec = dict(
                right=[bool(x) for x in right.tolist()],
                lens=[int(x) for x in lens],
                stopped=[bool(h) for _, h in seqs],
                secs=round(time.time() - t0, 1),
            )
            val_res[key] = rec
            _save(res_path, res)
            sr = _summ(rec)
            print(
                f"  [VAL250] {key:28s}: {sr['right']:3d}/{sr['n']} ({sr['pct']:5.2f}%, "
                f"tok={sr['avg_len']:5.1f}, trunc={sr['trunc']:2d}) [{rec['secs']}s]",
                flush=True,
            )
            return rec

        print("\n=== PHASE 2A: UNTOUCHED VALIDATION (250 qs) — SOUPS & RANDOM-PARTNER CONTROL ===", flush=True)
        _run_val("host", None, 0.0)
        val_doses = (1.0, 1.5, 2.0, 2.5, 3.0)
        for cname in (ref_key, part_key, "soup_top2", "soup_all", "soup_weighted", ctrl_key):
            for d in val_doses:
                _run_val(f"{cname}@{d:g}", cname, d)

        # Pick best soup (strictly among the 3 soups) and best single seed on validation
        soup_scores = []
        for cname in ("soup_top2", "soup_all", "soup_weighted"):
            for d in val_doses:
                sr = _summ(val_res[f"{cname}@{d:g}"])
                soup_scores.append((sr["pct"], -sr["avg_len"], cname, d))
        soup_scores.sort(reverse=True)
        _, _, best_soup_name, best_soup_dose = soup_scores[0]

        ref_scores = [(_summ(val_res[f"{ref_key}@{d:g}"])["pct"], -_summ(val_res[f"{ref_key}@{d:g}"])["avg_len"], d) for d in val_doses]
        ref_scores.sort(reverse=True)
        best_ref_dose = ref_scores[0][2]

        print(
            f"\n  >> Validation winner: {best_soup_name}@{best_soup_dose:g} "
            f"({_summ(val_res[f'{best_soup_name}@{best_soup_dose:g}'])['pct']:.2f}%) | "
            f"Best single seed: {ref_key}@{best_ref_dose:g} ({_summ(val_res[f'{ref_key}@{best_ref_dose:g}'])['pct']:.2f}%)",
            flush=True,
        )

        # Phase 2B: Structured 4-Band Per-Layer Dose Search around `best_soup_name` on untouched validation!
        print(f"\n=== PHASE 2B: 4-BAND PER-LAYER DOSE SEARCH ({best_soup_name}@{best_soup_dose:g}) ===", flush=True)
        band_profiles = {
            "uniform":    [1.0, 1.0, 1.0, 1.0],
            "no_early":   [0.0, 1.0, 1.0, 1.0],
            "no_late":    [1.0, 1.0, 1.0, 0.0],
            "mid_only":   [0.0, 1.0, 1.0, 0.0],
            "mid_heavy":  [0.5, 1.3, 1.3, 0.5],
            "early_mid":  [1.2, 1.2, 0.8, 0.4],
            "mid_late":   [0.4, 0.8, 1.2, 1.2],
            "late_heavy": [0.4, 0.7, 1.1, 1.5],
        }
        best_cv = candidates[best_soup_name]
        best_band_name = "uniform"
        best_band_vec = [1.0, 1.0, 1.0, 1.0]
        best_band_pct = _summ(val_res[f"{best_soup_name}@{best_soup_dose:g}"])["pct"]
        val_res[f"band_uniform"] = val_res[f"{best_soup_name}@{best_soup_dose:g}"]

        for bname, bvec in band_profiles.items():
            if bname == "uniform":
                continue
            ld = _expand_bands(bvec, L)
            cid = f"band_{bname}"
            bdir = export_vector_bundle(
                bundles_dir / f"{cid}.colony",
                cid,
                union=best_cv["union"],
                constant=best_cv["constant"],
                L=L,
                H=H,
                d_model=d_model,
                beta=a.beta,
                f_scale=best_soup_dose,
                layer_doses=ld,
                base_model_id=model_dir.name,
                domain_tags=["math", "gsm8k_calc"],
                routing_signature=math_sig,
                dtype=torch.float16,
            )
            eng.register_bundle(bdir, colony_id=cid)
            rec = _run_val(cid, cid, best_soup_dose)
            pct = _summ(rec)["pct"]
            if pct > best_band_pct:
                best_band_pct = pct
                best_band_name = bname
                best_band_vec = list(bvec)

        # 1-pass coordinate refinement over the 4 bands
        cur_vec = list(best_band_vec)
        for bi in range(4):
            for mult in (0.6, 1.4):
                trial = list(cur_vec)
                trial[bi] = round(max(0.0, trial[bi] * mult), 3)
                if sum(x * x for x in trial) < 1e-6:
                    continue
                ld = _expand_bands(trial, L)
                cid = f"band_ref_b{bi}_{int(mult*10)}"
                bdir = export_vector_bundle(
                    bundles_dir / f"{cid}.colony",
                    cid,
                    union=best_cv["union"],
                    constant=best_cv["constant"],
                    L=L,
                    H=H,
                    d_model=d_model,
                    beta=a.beta,
                    f_scale=best_soup_dose,
                    layer_doses=ld,
                    base_model_id=model_dir.name,
                    domain_tags=["math", "gsm8k_calc"],
                    routing_signature=math_sig,
                    dtype=torch.float16,
                )
                eng.register_bundle(bdir, colony_id=cid)
                rec = _run_val(cid, cid, best_soup_dose)
                pct = _summ(rec)["pct"]
                if pct > best_band_pct:
                    best_band_pct = pct
                    best_band_name = cid
                    best_band_vec = list(trial)
                    cur_vec = list(trial)

        best_layer_doses = _expand_bands(best_band_vec, L)
        layered_bdir = export_vector_bundle(
            bundles_dir / "winner_layered.colony",
            "winner_layered",
            union=best_cv["union"],
            constant=best_cv["constant"],
            L=L,
            H=H,
            d_model=d_model,
            beta=a.beta,
            f_scale=best_soup_dose,
            layer_doses=best_layer_doses,
            base_model_id=model_dir.name,
            domain_tags=["math", "gsm8k_calc"],
            routing_signature=math_sig,
            dtype=torch.float16,
        )
        uniform_bdir = export_vector_bundle(
            bundles_dir / "winner_uniform.colony",
            "winner_uniform",
            union=best_cv["union"],
            constant=best_cv["constant"],
            L=L,
            H=H,
            d_model=d_model,
            beta=a.beta,
            f_scale=best_soup_dose,
            base_model_id=model_dir.name,
            domain_tags=["math", "gsm8k_calc"],
            routing_signature=math_sig,
            dtype=torch.float16,
        )
        eng.register_bundle(layered_bdir, colony_id="winner_layered")
        eng.register_bundle(uniform_bdir, colony_id="winner_uniform")

        res["val_selection"] = dict(
            ref_key=ref_key,
            partner_key=part_key,
            best_soup_name=best_soup_name,
            best_soup_dose=best_soup_dose,
            best_ref_dose=best_ref_dose,
            best_band_name=best_band_name,
            best_band_vec=best_band_vec,
            best_layer_doses=best_layer_doses,
            uniform_val_pct=_summ(val_res["band_uniform"])["pct"],
            layered_val_pct=best_band_pct,
        )
        _save(res_path, res)
        print(
            f"  >> Layer-dose winner: {best_band_name} ({best_band_vec}) -> {best_band_pct:.2f}% "
            f"vs uniform {_summ(val_res['band_uniform'])['pct']:.2f}%",
            flush=True,
        )

        # 4. Phase 3: Blind Test Confirmation on Full Test Suites!
        print("\n=== PHASE 3A: BLIND CONFIRMATION ON FULL TEST SUITES ===", flush=True)
        test_jobs = [
            ("host", None, 0.0),
            (f"{ref_key}@{best_ref_dose:g}", ref_key, best_ref_dose),
            (f"{ctrl_key}@{best_soup_dose:g}", ctrl_key, best_soup_dose),
            (f"{best_soup_name}@{best_soup_dose:g}", best_soup_name, best_soup_dose),
        ]
        # Always include dose=1.0 soup_all (zero holdout dose-overfitting) + soup_top2 for clean comparison
        if all(j[0] != "soup_all@1" for j in test_jobs):
            test_jobs.append(("soup_all@1", "soup_all", 1.0))
        if best_soup_name != "soup_top2":
            t2_d = max(val_doses, key=lambda d: _summ(val_res[f"soup_top2@{d:g}"])["pct"])
            if all(j[0] != f"soup_top2@{t2_d:g}" for j in test_jobs):
                test_jobs.append((f"soup_top2@{t2_d:g}", "soup_top2", t2_d))
        if best_band_name != "uniform":
            test_jobs.append((f"{best_soup_name}_layered@{best_soup_dose:g}", "winner_layered", best_soup_dose))

        test_suites = {
            "gsm8k_calc_512": test_gsm_calc,
            "gsm8k_std": test_gsm_std,
            "svamp_calc": test_svamp,
            "gsm_symbolic_calc": test_sym,
        }
        test_out = res.setdefault("test_blind", {})
        for tname, tasks in test_suites.items():
            td = test_out.setdefault(tname, {})
            for jkey, cid, dose_v in test_jobs:
                if jkey in td:
                    continue
                t0 = time.time()
                right, _, lens, seqs = eng.greedy_bench_bundle(tasks, plain, cid, im_end, dose=dose_v)
                rec = dict(
                    right=[bool(x) for x in right.tolist()],
                    lens=[int(x) for x in lens],
                    stopped=[bool(h) for _, h in seqs],
                    secs=round(time.time() - t0, 1),
                )
                td[jkey] = rec
                _save(res_path, res)
                sr = _summ(rec)
                print(
                    f"  [TEST {tname:17s}] {jkey:30s}: {sr['right']:4d}/{sr['n']} ({sr['pct']:5.2f}%, "
                    f"tok={sr['avg_len']:5.1f}, trunc={sr['trunc']:2d}) [{rec['secs']}s]",
                    flush=True,
                )

        # 5. Phase 3B: Live Heterogeneous System 1 Auto-Routed Multi-Domain vLLM Benchmark!
        print("\n=== PHASE 3B: LIVE SYSTEM 1 ROUTED MULTI-DOMAIN vLLM (ZERO-HARM VERIFICATION) ===", flush=True)
        deploy_cid = "winner_layered" if best_band_name != "uniform" else "winner_uniform"
        deploy_dose = float(best_soup_dose)
        routed_out = res.setdefault("routed_vllm", {})

        # Evaluate both clean host AND System 1 auto-routed across ALL 6 domains in ONE mixed batch!
        for mode_name in ("host_clean", "always_on", "system1_routed"):
            if mode_name in routed_out:
                continue
            all_tasks, all_tags, all_prompts, all_routes = [], [], [], []
            for sname, stasks in routed_suites.items():
                flags = routed_flags[sname]
                for t, is_math in zip(stasks, flags):
                    all_tasks.append(t)
                    all_tags.append(sname)
                    all_prompts.append((plain.encode(t["prompt"]), _start_of(plain, t["prompt"])))
                    if mode_name == "host_clean":
                        all_routes.append((None, 0.0))
                    elif mode_name == "always_on":
                        all_routes.append((deploy_cid, deploy_dose))
                    else:
                        all_routes.append((deploy_cid, deploy_dose) if is_math else (None, 0.0))

            t0 = time.time()
            outs = eng.generate_routed(
                all_prompts, all_routes, n=1, temperature=0.0,
                max_tokens=[int(t.get("max_new_tokens", 128)) for t in all_tasks],
                eos_id=im_end,
            )
            dt = round(time.time() - t0, 1)
            by_dom = {sname: dict(right=[], lens=[], stopped=[]) for sname in routed_suites}
            for sname, t, row in zip(all_tags, all_tasks, outs):
                seq, hit, txt = row[0]
                by_dom[sname]["right"].append(bool(verify_answer(txt, t["answer"], t["verifier"])))
                by_dom[sname]["lens"].append(len(seq))
                by_dom[sname]["stopped"].append(bool(hit))
            routed_out[mode_name] = dict(secs=dt, deploy_cid=deploy_cid, deploy_dose=deploy_dose, domains=by_dom)
            _save(res_path, res)
            print(f"  [MIXED vLLM · {mode_name:14s}] total={len(all_tasks)} prompts in {dt}s:", flush=True)
            for sname, drec in by_dom.items():
                sr = _summ(drec)
                print(f"    {sname:18s}: {sr['right']:3d}/{sr['n']} ({sr['pct']:5.2f}%, tok={sr['avg_len']:5.1f})", flush=True)
    finally:
        eng.close()

    # Build clean markdown report
    _write_summary(res, out)


def _write_summary(res: dict, out: Path):
    lines = ["# Step 3 · Multi-Seed Vector Soup, Per-Layer Dose & System 1 Routed vLLM Report", ""]
    lines.append("## 1. Residual-Stream Geometry Across Accepted Seeds")
    lines.append("")
    lines.append("| Pair | Mean Per-Layer Cosine | Global Residual Cosine |")
    lines.append("|---|---:|---:|")
    for k, v in res.get("residual_cosines", {}).items():
        lines.append(f"| {k} | {v['mean_layer_cos']:+.4f} | {v['global_cos']:+.4f} |")
    lines.append("")

    vsel = res.get("val_selection", {})
    if vsel:
        lines.append("## 2. Untouched Validation Selection (`250` qs `gsm8k_calc[1850..2100)`)")
        lines.append("")
        lines.append(f"- Winning soup: **`{vsel['best_soup_name']}@{vsel['best_soup_dose']:g}`** (`{vsel['uniform_val_pct']:.2f}%` uniform)")
        lines.append(f"- Winning 4-band layer dose: **`{vsel['best_band_name']}`** `{vsel['best_band_vec']}` -> **`{vsel['layered_val_pct']:.2f}%`**")
        lines.append("")

    tb = res.get("test_blind", {})
    if tb:
        lines.append("## 3. Blind Confirmation on Full Test Suites (Zero Test Leakage)")
        lines.append("")
        for tname, td in tb.items():
            h = td.get("host")
            lines.append(f"### `{tname}` (`{len(h['right']) if h else 0}` qs)")
            lines.append("")
            s_ref_key = next((k for k in td if k.startswith("v_")), None)
            ref_hdr = s_ref_key.split("@")[0] if s_ref_key else "single"
            lines.append(f"| Config | Acc % | EOS-Acc % | Avg Tok | <=192 | <=256 | <=384 | vs Host | vs `{ref_hdr}` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
            for k, rec in td.items():
                sr = _summ(rec)
                vh = "-" if (k == "host" or h is None) else f"+{_paired(h['right'], rec['right'])[0]}/-{_paired(h['right'], rec['right'])[1]} (p={_paired(h['right'], rec['right'])[2]:.3g})"
                vs = "-" if (s_ref_key is None or k == s_ref_key or k == "host") else f"+{_paired(td[s_ref_key]['right'], rec['right'])[0]}/-{_paired(td[s_ref_key]['right'], rec['right'])[1]} (p={_paired(td[s_ref_key]['right'], rec['right'])[2]:.3g})"
                dl = sr["deadlines"]
                lines.append(
                    f"| {k} | {sr['pct']:.2f} | {sr['pct_eos']:.2f} | {sr['avg_len']:.1f} | "
                    f"{dl['192']:.2f} | {dl['256']:.2f} | {dl['384']:.2f} | {vh} | {vs} |"
                )
            lines.append("")

    rv = res.get("routed_vllm", {})
    if rv and "host_clean" in rv and "system1_routed" in rv:
        lines.append("## 4. Live System 1 Routed Multi-Domain vLLM (`1,750` Mixed Prompts)")
        lines.append("")
        ra = res.get("routing_audit", {})
        lines.append("| Domain (N) | Routed % | Clean Host % | Always-On Soup % | **System 1 Routed %** | Routed vs Host |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for sname in rv["host_clean"]["domains"]:
            hc = rv["host_clean"]["domains"][sname]
            ao = rv.get("always_on", {}).get("domains", {}).get(sname)
            sr = rv["system1_routed"]["domains"][sname]
            sh, ss = _summ(hc), _summ(sr)
            sa_s = f"{_summ(ao)['pct']:.2f}" if ao else "-"
            u, d, p = _paired(hc["right"], sr["right"])
            act_p = ra.get(sname, {}).get("pct", 0.0)
            lines.append(
                f"| {sname} ({sh['n']}) | {act_p:.1f}% | {sh['pct']:.2f} | {sa_s} | **{ss['pct']:.2f}** | "
                f"+{u}/-{d} (p={p:.3g}) |"
            )
        lines.append("")

    txt = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(txt, encoding="utf-8")
    print(txt, flush=True)


if __name__ == "__main__":
    main()
