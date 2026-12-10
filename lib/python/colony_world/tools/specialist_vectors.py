"""Does each specialist colony fit in one mean write vector, and what does calibrating that vector cost?

For every specialist (a colony or a stack of champions, served with the M0 budget `shared` by default):
  1. Calibration (`collect`): the specialist writes while the host answers its own domain's training-side
     (`life`) questions greedily; per layer the write d_tot is recorded at the prompt positions it writes
     (subsampled, --prompt-keep) and at every generated token. A second, smaller pass on the other specialists'
     domains measures whether the write follows the domain. The wall time of the own-domain pass, per question
     and per token, is the price of one calibration.
  2. Fit: per layer, consistency |mean d| / mean |d| (1 = one fixed direction), the share of the write's energy
     in its mean, |mean d|^2 / mean |d|^2, and each token's cosine to the mean. Vector v_l = mean(d) rescaled to
     mean |d| (as constant_direction_ablation.py). Cosines between specialists' vectors (and with --ref-vectors,
     e.g. the 12-night joint stack's) in neuron space.
  3. Cost curve: vectors from random subsets of n calibration questions (--curve-n, --curve-reps draws), their
     cosine to the full-calibration vector and relative error; the time is n x the measured cost per question.
  4. Test (paired, exact McNemar): host, the live specialist, its full vector and its vector from
     --cheap-n questions, on the specialist's own domain test set (--test-n).

  specialist_vectors.py <out> --spec "lin=RUN/round1_champion.pt:linear_cot" \\
      --spec "gsm=RUN/round1_champion.pt,RUN/round2_champion.pt,RUN/round3_champion.pt:gsm8k"
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.tools.constant_direction_ablation import ConstantWriteHook, mcnemar  # noqa: E402


def parse_specs(specs):
    out = {}
    for s in specs:
        name, rest = s.split("=", 1)
        ckpts, domain = rest.rsplit(":", 1)
        out[name] = dict(ckpts=ckpts, domain=domain)
    return out


def collect(a, ckpts, task, n):
    """write_direction_probe.collect on one task's life split; returns raw recordings + wall time."""
    from colony_world.tools import write_direction_probe as wdp
    ns = SimpleNamespace(host_model=a.host_model, stack=ckpts, stack_budget=a.stack_budget,
                         stack_cap_max=a.stack_cap_max, beta=a.beta, tasks=task, n=n, n_std=0, max_std=0,
                         batch_size=a.batch_size, batch_size_std=1, prompt_keep=a.prompt_keep,
                         vec_layers=",".join(str(i) for i in range(64)), split="life")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    raw = wdp.collect(ns)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    raw["wall_s_with_load"] = time.time() - t0
    # Price of one calibration with the host already resident (as inside benchmark_loop): generation +
    # recording only, without loading the host and the colonies.
    raw["wall_s"] = float(raw["acc"][task]["seconds"])
    raw["n_tokens"] = int(raw["meta"]["row"].numel())
    raw["n_gen_tokens"] = int((raw["meta"]["phase"] == 1).sum())
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return raw


def mean_vectors(raw, rows=None):
    """Per layer v_l = mean(d) * mean|d| / |mean d| over the tokens of `rows` (all if None)."""
    vecs = []
    sel = None
    if rows is not None:
        sel = torch.isin(raw["meta"]["row"], torch.as_tensor(sorted(rows)))
    for li in range(len(raw["union"])):
        d = raw["d"].get(li)
        if d is None or raw["union"][li] is None:
            vecs.append(None)
            continue
        d = d.float() if sel is None else d[sel].float()
        m, mn = d.mean(0), d.norm(dim=1).mean()
        vecs.append(m * (mn / m.norm().clamp_min(1e-12)))
    return vecs


def fit_stats(raw):
    per, w_sum, acc = [], 0.0, dict(consistency=0.0, energy=0.0, cos_mean=0.0, cos_p10=0.0)
    for li in range(len(raw["union"])):
        d = raw["d"].get(li)
        if d is None or raw["union"][li] is None:
            continue
        d = d.float()
        nrm = d.norm(dim=1)
        m = d.mean(0)
        cons = float(m.norm() / nrm.mean().clamp_min(1e-12))
        energy = float(m.norm() ** 2 / (nrm ** 2).mean().clamp_min(1e-12))
        cos = (d @ m) / (nrm * m.norm()).clamp_min(1e-12)
        gen = raw["meta"]["phase"] == 1
        cos_gen = float(cos[gen].mean()) if gen.any() else float("nan")
        cos_pre = float(cos[~gen].mean()) if (~gen).any() else float("nan")
        row = dict(layer=li, support=int(d.shape[1]), mean_norm=round(float(nrm.mean()), 4),
                   consistency=round(cons, 4), energy_in_mean=round(energy, 4),
                   cos_mean=round(float(cos.mean()), 4), cos_p10=round(float(cos.quantile(0.10)), 4),
                   cos_prompt=round(cos_pre, 4), cos_gen=round(cos_gen, 4))
        per.append(row)
        w = float(nrm.mean())
        w_sum += w
        for k in acc:
            acc[k] += w * row[{"consistency": "consistency", "energy": "energy_in_mean",
                               "cos_mean": "cos_mean", "cos_p10": "cos_p10"}[k]]
    agg = {k: round(v / max(w_sum, 1e-12), 4) for k, v in acc.items()}
    return per, agg


def dense(union, vecs, H):
    """Scatter per-layer support vectors into [L, H] for comparisons across supports."""
    out = torch.zeros(len(union), H)
    for li, (u, v) in enumerate(zip(union, vecs)):
        if u is not None and v is not None:
            out[li, u.long()] = v.float()
    return out


def layer_cos(A, B):
    """Per-layer cosine between two [L, H] dense writes, and the norm-weighted mean."""
    na, nb = A.norm(dim=1), B.norm(dim=1)
    c = (A * B).sum(1) / (na * nb).clamp_min(1e-12)
    ok = (na > 0) & (nb > 0)
    w = (na * nb)[ok]
    return [round(float(x), 4) if o else None for x, o in zip(c, ok)], \
        round(float((c[ok] * w).sum() / w.sum().clamp_min(1e-12)), 4) if ok.any() else None


def support_overlap(A, B):
    """Shared written neurons / smaller support (over all layers), and the cosine restricted to shared neurons."""
    ma, mb = A != 0, B != 0
    both = ma & mb
    ov = float(both.sum()) / max(1, int(min(ma.sum(), mb.sum())))
    a, b = A[both], B[both]
    cos_shared = float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12)) if both.any() else None
    return round(ov, 4), (round(cos_shared, 4) if cos_shared is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--spec", action="append", required=True, help="name=ckpt[,ckpt...]:domain")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--stack-budget", default="shared", choices=("shared", "sqrt", "independent"))
    ap.add_argument("--stack-cap-max", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--cal-n", type=int, default=128)
    ap.add_argument("--cross-n", type=int, default=32)
    ap.add_argument("--prompt-keep", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--curve-n", default="4,8,16,32,64")
    ap.add_argument("--curve-reps", type=int, default=5)
    ap.add_argument("--cheap-n", type=int, default=16)
    ap.add_argument("--test-n", default="linear_cot:1000,gsm8k:1319", help="domain:n test sizes")
    ap.add_argument("--ref-vectors", default="", help="name=path.pt (constant_direction_ablation output), comma-sep")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = parse_specs(a.spec)
    domains = sorted({s["domain"] for s in specs.values()})
    t_all = time.time()
    res = dict(args=vars(a), specialists={})
    dense_v = {}

    # ---- 1-3: calibration, fit, cost curve -------------------------------------------------------------
    for name, s in specs.items():
        print(f"=== {name}: {s['ckpts']} on {s['domain']}", flush=True)
        raw = collect(a, s["ckpts"], s["domain"], a.cal_n)
        H = int(max(int(u.max()) for u in raw["union"] if u is not None)) + 1
        H = max(H, 8960)
        n_q = len(raw["rows"])
        vecs = mean_vectors(raw)
        per, agg = fit_stats(raw)
        cost = dict(wall_s=round(raw["wall_s"], 1), questions=n_q, tokens_recorded=raw["n_tokens"],
                    gen_tokens=raw["n_gen_tokens"], s_per_question=round(raw["wall_s"] / max(n_q, 1), 3),
                    acc_during_calibration=raw["acc"])
        print(f"  calibration: {n_q} questions, {raw['n_gen_tokens']} generated tokens, {raw['wall_s']:.1f}s "
              f"({cost['s_per_question']:.3f} s/question); fit {agg}", flush=True)

        # cost curve: random subsets of questions
        g = torch.Generator().manual_seed(a.seed)
        D_full = dense(raw["union"], vecs, H)
        curve = []
        for n in [int(x) for x in a.curve_n.split(",") if int(x) < n_q] + [n_q]:
            cs, errs = [], []
            for _ in range(a.curve_reps if n < n_q else 1):
                rows = torch.randperm(n_q, generator=g)[:n].tolist()
                D_n = dense(raw["union"], mean_vectors(raw, rows), H)
                cs.append(layer_cos(D_n, D_full)[1])
                errs.append(float((D_n - D_full).norm() / D_full.norm().clamp_min(1e-12)))
            curve.append(dict(n=n, cos_to_full=round(sum(cs) / len(cs), 4), cos_min=round(min(cs), 4),
                              rel_err=round(sum(errs) / len(errs), 4),
                              est_seconds=round(n * cost["s_per_question"], 1)))
            print(f"  curve n={n:4d}: cos {curve[-1]['cos_to_full']} (min {curve[-1]['cos_min']}), "
                  f"rel_err {curve[-1]['rel_err']}, ~{curve[-1]['est_seconds']}s", flush=True)
        cheap_rows = torch.randperm(n_q, generator=g)[:a.cheap_n].tolist()
        cheap = mean_vectors(raw, cheap_rows)

        # does the write follow the domain? same specialist on the other domains' life questions
        cross = {}
        for dom in domains:
            if dom == s["domain"]:
                continue
            rx = collect(a, s["ckpts"], dom, a.cross_n)
            vx = mean_vectors(rx)
            _, aggx = fit_stats(rx)
            per_l, wmean = layer_cos(dense(rx["union"], vx, H), D_full)
            cross[dom] = dict(cos_to_own_domain_vector=wmean, per_layer=per_l, fit=aggx,
                              norm_ratio=round(float(dense(rx["union"], vx, H).norm() / D_full.norm()), 4))
            print(f"  on {dom}: cos to own-domain vector {wmean}, norm ratio {cross[dom]['norm_ratio']}, "
                  f"fit {aggx}", flush=True)
            del rx
        torch.save(dict(union=raw["union"], constant=vecs, cheap=cheap, cheap_rows=cheap_rows,
                        stats=per, ckpts=s["ckpts"], domain=s["domain"], beta=a.beta,
                        stack_budget=a.stack_budget), out / f"vectors_{name}.pt")
        dense_v[name] = D_full
        res["specialists"][name] = dict(ckpts=s["ckpts"], domain=s["domain"], cost=cost, fit=agg, per_layer=per,
                                        curve=curve, cross_domain=cross,
                                        support_total=int(sum(0 if u is None else len(u) for u in raw["union"])))
        del raw
        json.dump(res, open(out / "specialist_vectors.json", "w"), indent=1)

    names = list(dense_v)
    res["between"] = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            per_l, w = layer_cos(dense_v[x], dense_v[y])
            ov, cs = support_overlap(dense_v[x], dense_v[y])
            res["between"][f"{x}~{y}"] = dict(weighted=w, per_layer=per_l, support_overlap=ov, cos_on_shared=cs)
            print(f"cos({x}, {y}) = {w}; support overlap {ov}, cos on shared neurons {cs}", flush=True)
    for spec in filter(None, a.ref_vectors.split(",")):
        rn, rp = spec.split("=", 1)
        rv = torch.load(rp, weights_only=False)
        D_r = dense(rv["union"], rv["constant"], dense_v[names[0]].shape[1])
        for x in names:
            per_l, w = layer_cos(dense_v[x], D_r)
            ov, cs = support_overlap(dense_v[x], D_r)
            res["between"][f"{x}~{rn}"] = dict(weighted=w, per_layer=per_l, support_overlap=ov, cos_on_shared=cs)
            print(f"cos({x}, {rn}) = {w}; support overlap {ov}, cos on shared neurons {cs}", flush=True)
    json.dump(res, open(out / "specialist_vectors.json", "w"), indent=1)

    # ---- 4: paired test ---------------------------------------------------------------------------------
    if not a.skip_test:
        from colony_world.benchmarks import verify_answer
        from colony_world.colony_net import ColonyNet
        from colony_world.dual_surrogate import MultiColonySinglePassHook
        from colony_world.tools.benchmark_loop import resolve_resume_checkpoints
        from colony_world.tools.colony_sleep import load_full_host
        from colony_world.tools.constant_direction_transfer import evaluate
        from colony_world.tools.write_direction_probe import load_tasks

        test_n = dict(x.split(":") for x in a.test_n.split(","))
        hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                            dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
        hs["writer"].close()
        dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
        layers = hs["layers"] if hs["layers"] is not None else list(range(model.config.num_hidden_layers))
        verify = lambda txt, t: verify_answer(txt, t["answer"], t["verifier"])  # noqa: E731
        res["test"] = {}
        host_cache = {}
        for name, s in specs.items():
            dom = s["domain"]
            tasks = load_tasks([dom], int(test_n[dom]), 0)[dom]
            sv = torch.load(out / f"vectors_{name}.pt", weights_only=False)
            stack = []
            for cp in resolve_resume_checkpoints(s["ckpts"]):
                ck = torch.load(cp, map_location="cpu")
                stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                                  world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                                  sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
            hooks = dict(
                colony=MultiColonySinglePassHook(model, stack, beta=a.beta, layers=hs["layers"],
                                                 stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max),
                vector=ConstantWriteHook(model, layers, sv["union"], sv["constant"], a.beta),
                vector_cheap=ConstantWriteHook(model, layers, sv["union"], sv["cheap"], a.beta),
            )
            r = dict(n=len(tasks), variants={})
            if dom not in host_cache:
                host_cache[dom] = evaluate(model, tok, plain, im_end, dev, tasks, None, a.batch_size,
                                           f"{dom}/host", verify)
            vec, mlen, secs = host_cache[dom]
            r["variants"]["host"] = dict(right=sum(vec), pct=round(100 * sum(vec) / len(vec), 2), mean_len=mlen,
                                         seconds=secs, vec=vec)
            for var, hk in hooks.items():
                vec, mlen, secs = evaluate(model, tok, plain, im_end, dev, tasks, hk, a.batch_size,
                                           f"{name}/{var}", verify)
                r["variants"][var] = dict(right=sum(vec), pct=round(100 * sum(vec) / len(vec), 2),
                                          mean_len=mlen, seconds=secs, vec=vec)
            for hk in hooks.values():
                hk.close()
            v = {k: x["vec"] for k, x in r["variants"].items()}
            order = ["vector", "vector_cheap", "colony", "host"]
            r["pairs"] = {f"{x}_vs_{y}": mcnemar(v[x], v[y]) for i, x in enumerate(order) for y in order[i + 1:]}
            res["test"][name] = r
            line = " | ".join(f"{k} {x['right']}/{r['n']} = {x['pct']}% ({x['seconds']}s)"
                              for k, x in r["variants"].items())
            pairs = "; ".join(f"{k} +{m['only_first']}/-{m['only_second']} p={m['p']}" for k, m in r["pairs"].items())
            print(f"  TEST {name} ({dom}): {line}\n    {pairs}", flush=True)
            json.dump(res, open(out / "specialist_vectors.json", "w"), indent=1)
            del stack, hooks
            torch.cuda.empty_cache()

    res["elapsed_s"] = round(time.time() - t_all, 1)
    json.dump(res, open(out / "specialist_vectors.json", "w"), indent=1)
    print(f"written {out / 'specialist_vectors.json'}; {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
