"""Comprehensive multi-seed, multi-budget, and blind-benchmark evaluator via ColonyVLLMEngine.

Evaluates a set of trained 1-night champions (e.g. 5 independent seeds on `gsm8k_calc`) alongside the clean host:
  1. Full `gsm8k_calc` test (1,319 qs, max_new=512): holdout-selected champion (live) + raw dose curve (1, 2, 3),
     with EOS-stopped deadline accuracies at <=128, <=192, <=256, <=384, <=512 tokens.
  2. Full `gsm8k_std` test (1,319 qs, max_new=768, \\boxed{}): host control + all holdout-selected champions.
  3. Blind math benchmarks: `svamp_calc` (300), `asdiv_calc` (500), `gsm_symbolic_calc` (300).
  4. Side tasks (do-no-harm): `arc_challenge` (300), `openbookqa` (300), `C` (250).

Outputs:
  - `<out>/results.json` (incremental per-task, per-config exact per-question verdicts, lengths, EOS flags)
  - `<out>/summary.md`   (per-seed tables, 5-seed mean +/- 95% t-CI, exact paired McNemar vs host & std)
"""
import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch

from colony_world.benchmarks import load_benchmark
from colony_world.colony_net import ColonyNet
from colony_world.tools.benchmark_loop import _mcnemar_exact_p, resolve_resume_checkpoints
from colony_world.tools.colony_sleep import load_full_host
from colony_world.vllm_colony_engine import ColonyVLLMEngine


DEADLINES = (128, 192, 256, 384, 512)
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def _save(path: Path, obj: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _mean_ci(vals):
    if not vals:
        return 0.0, 0.0
    m = statistics.mean(vals)
    if len(vals) == 1:
        return m, 0.0
    sd = statistics.stdev(vals)
    df = len(vals) - 1
    t = T_CRIT_95.get(df, 1.96)
    return m, t * sd / math.sqrt(len(vals))


def _deadline_pcts(rec: dict) -> dict:
    n = len(rec["right"])
    out = {}
    for lim in DEADLINES:
        ok = sum(
            1 for r, s, ln in zip(rec["right"], rec["stopped"], rec["lens"])
            if r and s and ln <= lim
        )
        out[str(lim)] = round(100.0 * ok / max(n, 1), 2)
    return out


def _summarize_rec(rec: dict) -> dict:
    n = len(rec["right"])
    n_ok = sum(rec["right"])
    n_stop = sum(rec["stopped"])
    n_ok_eos = sum(1 for r, s in zip(rec["right"], rec["stopped"]) if r and s)
    return dict(
        n=n,
        right=n_ok,
        pct=round(100.0 * n_ok / max(n, 1), 2),
        right_eos=n_ok_eos,
        pct_eos=round(100.0 * n_ok_eos / max(n, 1), 2),
        trunc=n - n_stop,
        trunc_pct=round(100.0 * (n - n_stop) / max(n, 1), 2),
        avg_len=round(sum(rec["lens"]) / max(n, 1), 1),
    )


def _paired_str(base_right, cand_right):
    resc = sum(1 for a, b in zip(base_right, cand_right) if (not a) and b)
    dam = sum(1 for a, b in zip(base_right, cand_right) if a and (not b))
    p = _mcnemar_exact_p(resc, dam)
    return f"+{resc}/-{dam} (p={p:.3g})", resc, dam, p


def build_report(res: dict, seed_labels: list, champ_meta: dict, out: Path):
    lines = ["# 5-Seed `gsm8k_calc` Evaluation Report", ""]

    # 1. Champion metadata (holdout selection)
    lines.append("## 1. Holdout-Selected Champions (Zero Test Leakage)")
    lines.append("")
    lines.append("| Seed | Accepted | Champion `w*` | Holdout `s*` | Stack Budget |")
    lines.append("|---|---|---|---|---|")
    for lab in seed_labels:
        m = champ_meta.get(lab, {})
        lines.append(
            f"| {lab} | {m.get('accepted', False)} | {m.get('world_j', '-')} | "
            f"{m.get('f_scale', '-')} | {m.get('stack_budget', '-')} (cap={m.get('stack_cap_max', '-')}) |"
        )
    lines.append("")

    # 2. Main table: gsm8k_calc (1319 qs, max_new=512)
    t_calc = res.get("gsm8k_calc_512", {})
    t_std = res.get("gsm8k_std", {})
    if t_calc:
        lines.append("## 2. Full `gsm8k` Test (`1,319` qs, `Show your calculations.`, `max_new=512`)")
        lines.append("")
        lines.append("| Config | Acc % | EOS-Acc % | Avg Tok | Trunc % | <=128 | <=192 | <=256 | <=384 | <=512 | vs Host (calc) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        host_c = t_calc.get("host")
        order_keys = ["host"] + [f"{lab}@champ" for lab in seed_labels if f"{lab}@champ" in t_calc]
        for k in order_keys:
            if k not in t_calc:
                continue
            r = t_calc[k]
            s = _summarize_rec(r)
            dl = _deadline_pcts(r)
            vs = "-" if (k == "host" or host_c is None) else _paired_str(host_c["right"], r["right"])[0]
            lines.append(
                f"| {k} | {s['pct']:.2f} | {s['pct_eos']:.2f} | {s['avg_len']:.1f} | {s['trunc_pct']:.1f} | "
                f"{dl['128']:.2f} | {dl['192']:.2f} | {dl['256']:.2f} | {dl['384']:.2f} | {dl['512']:.2f} | {vs} |"
            )
        champ_recs = [t_calc[f"{lab}@champ"] for lab in seed_labels if f"{lab}@champ" in t_calc]
        if champ_recs:
            accs = [_summarize_rec(r)["pct"] for r in champ_recs]
            eos_accs = [_summarize_rec(r)["pct_eos"] for r in champ_recs]
            toks = [_summarize_rec(r)["avg_len"] for r in champ_recs]
            m_a, ci_a = _mean_ci(accs)
            m_e, ci_e = _mean_ci(eos_accs)
            m_t, ci_t = _mean_ci(toks)
            dls = {}
            for lim in DEADLINES:
                m_d, _ = _mean_ci([_deadline_pcts(r)[str(lim)] for r in champ_recs])
                dls[str(lim)] = m_d
            h_pct = _summarize_rec(host_c)["pct"] if host_c else 0.0
            lines.append(
                f"| **Mean ({len(champ_recs)} seeds)** | **{m_a:.2f} +/- {ci_a:.2f}** | "
                f"**{m_e:.2f} +/- {ci_e:.2f}** | **{m_t:.1f} +/- {ci_t:.1f}** | - | "
                f"**{dls['128']:.2f}** | **{dls['192']:.2f}** | **{dls['256']:.2f}** | **{dls['384']:.2f}** | **{dls['512']:.2f}** | "
                f"**{m_a - h_pct:+.2f} pp** |"
            )
        lines.append("")

        # Dose curve summary across seeds (raw f_scale=1.0 * dose)
        dose_vals = sorted({
            float(k.split("@d")[1])
            for k in t_calc if "@d" in k
        })
        if dose_vals:
            lines.append("### Dose Curve Across Seeds (`f_scale=1.0 x dose`, `gsm8k_calc`, `1,319` qs)")
            lines.append("")
            lines.append("| Dose | " + " | ".join(seed_labels) + " | Mean Acc % (+/-95% CI) | Mean Tok |")
            lines.append("|---:|" + "---:|" * len(seed_labels) + "---:|---:|")
            for d in dose_vals:
                d_tag = f"{d:g}"
                row_accs, row_toks, cells = [], [], []
                for lab in seed_labels:
                    rec = t_calc.get(f"{lab}@d{d_tag}")
                    if rec is None:
                        cells.append("-")
                    else:
                        sr = _summarize_rec(rec)
                        row_accs.append(sr["pct"])
                        row_toks.append(sr["avg_len"])
                        cells.append(f"{sr['pct']:.2f} ({sr['avg_len']:.0f}t)")
                m_a, ci_a = _mean_ci(row_accs)
                m_t, _ = _mean_ci(row_toks)
                lines.append(f"| {d_tag} | " + " | ".join(cells) + f" | **{m_a:.2f} +/- {ci_a:.2f}** | {m_t:.1f} |")
            lines.append("")

    # 3. Standard math prompt control (gsm8k_std, 768 tokens)
    if t_std:
        lines.append("## 3. Standard Qwen Math Prompt (`gsm8k_std`, `1,319` qs, `max_new=768`, `\\boxed{}`)")
        lines.append("")
        lines.append("| Config | Acc % | EOS-Acc % | Avg Tok | Trunc % | vs Host (std) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        host_s = t_std.get("host")
        for k in ["host"] + [f"{lab}@champ" for lab in seed_labels if f"{lab}@champ" in t_std]:
            if k not in t_std:
                continue
            r = t_std[k]
            s = _summarize_rec(r)
            vs = "-" if (k == "host" or host_s is None) else _paired_str(host_s["right"], r["right"])[0]
            lines.append(f"| {k} | {s['pct']:.2f} | {s['pct_eos']:.2f} | {s['avg_len']:.1f} | {s['trunc_pct']:.1f} | {vs} |")
        std_recs = [t_std[f"{lab}@champ"] for lab in seed_labels if f"{lab}@champ" in t_std]
        if std_recs and host_s:
            m_a, ci_a = _mean_ci([_summarize_rec(r)["pct"] for r in std_recs])
            m_t, _ = _mean_ci([_summarize_rec(r)["avg_len"] for r in std_recs])
            lines.append(f"| **Mean ({len(std_recs)} seeds)** | **{m_a:.2f} +/- {ci_a:.2f}** | - | **{m_t:.1f}** | - | **{m_a - _summarize_rec(host_s)['pct']:+.2f} pp** |")
        lines.append("")

    # 4. Blind math & side tasks matrix
    other_tasks = [t for t in ("svamp_calc", "asdiv_calc", "gsm_symbolic_calc", "arc_challenge", "openbookqa", "C") if t in res]
    if other_tasks:
        lines.append("## 4. Blind Math Transfer & Side-Task Do-No-Harm (Holdout-Selected Champions)")
        lines.append("")
        lines.append("| Benchmark (N) | Host % (tok) | " + " | ".join(seed_labels) + " | Mean % (+/-95% CI) | Delta vs Host |")
        lines.append("|---|---:|" + "---:|" * len(seed_labels) + "---:|---:|")
        for tn in other_tasks:
            td = res[tn]
            hr = td.get("host")
            hs = _summarize_rec(hr) if hr else dict(n=0, pct=0.0, avg_len=0.0)
            cells, vals = [], []
            for lab in seed_labels:
                rec = td.get(f"{lab}@champ")
                if rec is None:
                    cells.append("-")
                else:
                    sr = _summarize_rec(rec)
                    vals.append(sr["pct"])
                    cells.append(f"{sr['pct']:.1f}")
            m_v, ci_v = _mean_ci(vals)
            lines.append(
                f"| {tn} ({hs['n']}) | {hs['pct']:.2f} ({hs['avg_len']:.0f}t) | " + " | ".join(cells) +
                f" | **{m_v:.2f} +/- {ci_v:.2f}** | **{m_v - hs['pct']:+.2f} pp** |"
            )
        lines.append("")

    txt = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(txt, encoding="utf-8")
    print(txt, flush=True)


def main():
    ap = argparse.ArgumentParser(prog="colony_world.tools.eval_5seed_calc")
    ap.add_argument("out", help="output directory for results.json and summary.md")
    ap.add_argument("--runs", required=True, help="comma-separated label=run_dir entries (e.g. s200=/path/s200,...)")
    ap.add_argument("--host-model", default="/root/.models/qwen15")
    ap.add_argument("--doses", default="1,2,3", help="comma-separated raw doses (applied to f_scale=1.0) on gsm8k_calc_512")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    res = _load(res_path)

    run_specs = [tuple(x.split("=", 1)) for x in a.runs.split(",") if "=" in x]
    seed_labels = [lab for lab, _ in run_specs]
    champ_meta = {}
    for lab, rdir in run_specs:
        cps = resolve_resume_checkpoints(rdir)
        if cps:
            ck = torch.load(cps[-1], map_location="cpu")
            champ_meta[lab] = dict(
                accepted=True,
                world_j=int(ck["world_j"]),
                f_scale=float(ck["f_scale"]),
                stack_budget=str(ck.get("stack_budget", "independent")),
                stack_cap_max=float(ck.get("stack_cap_max", 3.0)),
                ckpt=str(cps[-1]),
            )
        else:
            champ_meta[lab] = dict(accepted=False)

    if a.report_only:
        build_report(res, seed_labels, champ_meta, out)
        return

    hs = load_full_host(
        [dict(prompt="What is 10 + 10?", answer="20")],
        layers=None, beta=a.beta, dtype=torch.bfloat16, attn_implementation="sdpa",
        model_path=Path(a.host_model).resolve(),
    )
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]

    # Load all accepted champions (both holdout-selected f_scale and unit f_scale=1.0 for clean dose curve)
    champ_stacks = {}
    unit_stacks = {}
    for lab in seed_labels:
        meta = champ_meta[lab]
        if not meta.get("accepted"):
            continue
        ck = torch.load(meta["ckpt"], map_location="cpu")
        col = ColonyNet.from_state_dict(ck["colony_state"], device=dev)
        base_m = dict(
            colony=col, world_j=int(ck["world_j"]),
            mu_x=ck["mu_x"], sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases"),
        )
        champ_stacks[lab] = [dict(base_m, f_scale=float(ck["f_scale"]))]
        unit_stacks[lab] = [dict(base_m, f_scale=1.0)]

    # Build task suites
    suites = {
        "gsm8k_calc_512": [
            dict(t, max_new_tokens=512)
            for t in load_benchmark("gsm8k_calc", n_life=0, n_holdout=0, n_reserved=1319)["reserved"]
        ],
        "gsm8k_std": load_benchmark("gsm8k_std", n_life=0, n_holdout=0, n_reserved=1319)["reserved"],
        "svamp_calc": load_benchmark("svamp_calc", n_life=0, n_holdout=0, n_reserved=300)["reserved"],
        "asdiv_calc": load_benchmark("asdiv_calc", n_life=0, n_holdout=0, n_reserved=500)["reserved"],
        "gsm_symbolic_calc": load_benchmark("gsm_symbolic_calc", n_life=0, n_holdout=0, n_reserved=300)["reserved"],
        "arc_challenge": load_benchmark("arc_challenge", n_life=0, n_holdout=0, n_reserved=300)["reserved"],
        "openbookqa": load_benchmark("openbookqa", n_life=0, n_holdout=0, n_reserved=300)["reserved"],
        "C": load_benchmark("C", n_life=0, n_holdout=0, n_reserved=250)["reserved"],
    }

    dose_list = [float(x) for x in a.doses.split(",") if x.strip()]
    eng = ColonyVLLMEngine(
        model, dev, tok, a.host_model, a.beta,
        stack_budget="independent", stack_cap_max=3.0, log=print, enable_prefix_caching=False,
    )
    try:
        for tname, tasks in suites.items():
            td = res.setdefault(tname, {})
            eval_jobs = [("host", [], 1.0)]
            for lab in seed_labels:
                if lab in champ_stacks:
                    eval_jobs.append((f"{lab}@champ", champ_stacks[lab], 1.0))
            if tname == "gsm8k_calc_512":
                for d in dose_list:
                    d_tag = f"{d:g}"
                    for lab in seed_labels:
                        if lab in unit_stacks:
                            eval_jobs.append((f"{lab}@d{d_tag}", unit_stacks[lab], d))

            for cfg_key, st_mem, dose_val in eval_jobs:
                if cfg_key in td:
                    continue
                t0 = time.time()
                right, _, lens, seqs = eng.greedy_bench(tasks, plain, st_mem, im_end, dose=dose_val)
                rec = dict(
                    right=[bool(x) for x in right.tolist()],
                    lens=[int(x) for x in lens],
                    stopped=[bool(h) for _, h in seqs],
                    secs=round(time.time() - t0, 1),
                )
                td[cfg_key] = rec
                _save(res_path, res)
                sr = _summarize_rec(rec)
                print(
                    f"[{tname:17s}] {cfg_key:12s}: {sr['right']:4d}/{sr['n']} ({sr['pct']:5.2f}%, "
                    f"eos={sr['pct_eos']:5.2f}%, tok={sr['avg_len']:5.1f}, trunc={sr['trunc']:3d}) [{rec['secs']}s]",
                    flush=True,
                )
    finally:
        eng.close()

    build_report(res, seed_labels, champ_meta, out)


if __name__ == "__main__":
    main()
