"""B1 with the surrogate (SPEC-COLONIA-HUESPED §30.4): how much is lost screening offline?

The same genome, basis, questions and exact judge as B1 (tools/host_b1.py). At first order, a fixed direction's shift
of question q's margin is f * sum_l A[q, l] . c_l / |c_l|, with A[q, l] = B_l^T sum_t cap * g over the window (B_l
orthonormal): a small matrix product per generation, no host. Compared, per window:
- the ES of B1 on that surrogate, at --sur-scales of the bound (3 % where first order held, 30 % as B1 writes);
- the closed form: c_l proportional to sum_q A[q, l] (the projection of the answers' gradient: the mean's optimum);
- B1's exact ES (its theta.pt).
For every direction judged: exact rescues and damages against the host alone (forced choice and free generation), the
surrogate's prediction on the reserved questions against the exact shift (correlation, the decision's sign), and the
cosines between the directions.
Usage: host_b1_surrogate.py <out_dir> [--b1 runs/colony-host-b1] [--sur-scales 0.03,0.3] (and B1's arguments)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.es import midranks  # noqa: E402
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer, directions, row_space_bases  # noqa: E402
from colony_world.tools.host_c1 import windows  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--sur-scales", default="0.03,0.3")
    ap.add_argument("--judge-scales", default="0.03,0.1,0.3")
    ap.add_argument("--seed", type=int, default=None, help="another basis (B1's own if not given)")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--fitnesses", default="phi", help="phi (the smooth one, §29.4.3) and/or mean (the mean margin)")
    ap.add_argument("--no-closed-form", action="store_true")
    ap.add_argument("--sweep", action="store_true",
                    help="no exact judge: every combination of --pairs-list, --sigma-list and --batch-list, per fitness, "
                         "read on the surrogate (search and reserved)")
    ap.add_argument("--pairs", type=int, default=None, help="B1's own if not given")
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--batch-scenes", type=int, default=None)
    ap.add_argument("--pairs-list", default="16,64,128")
    ap.add_argument("--sigma-list", default="0.1,0.3,0.6")
    ap.add_argument("--batch-list", default="25,100")
    a0, unknown = ap.parse_known_args()
    if unknown:
        raise SystemExit(f"unknown arguments: {unknown}")
    b1 = json.load(open(os.path.join(a0.b1, "b1.json")))["args"]  # B1's own arguments: the same setting
    a = argparse.Namespace(**(b1 | {k: v for k, v in vars(a0).items() if v is not None}))
    same_basis = a.seed == b1["seed"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    beta = json.load(open(os.path.join(a.p0, "p0.json")))["args"]["beta"]
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    lo, hi = (int(x) for x in a.layers.split(":"))
    layers = list(range(lo, hi))
    L = len(layers)
    families = a.families.split(",")
    search = stream("life", families, 2 * a.search_scenes)
    reserved = stream("confirmation", families, 2 * a.reserved_scenes, start=a.reserved_start)
    max_len = cache_length(tok, search + reserved, a.max_new + 2)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    P = len(plain.prefix())
    B = row_space_bases(model, layers, a.k, a.seed, dev)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    wins = a.windows.split(",")
    b1_theta = torch.load(os.path.join(a.b1, "theta.pt"), weights_only=True) if same_basis else {}

    # the surrogate: per question and window, A (L, k) and the host alone's margin; and the exact judge's preparation
    A, M0, prep = {w: {} for w in wins}, {}, {w: {} for w in wins}
    for t in search + reserved:
        m0, h, g = trace(model, plain, layers, t)
        wm, (_, ta) = windows(plain, t, h.shape[1])
        M0[t["id"]] = m0
        cap = beta * h.norm(dim=2, keepdim=True)
        cur, arch, kc = plain.contrast(t)
        ids = plain.encode(t["prompt"]) + cur[:kc]
        start = P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0
        for w in wins:
            sel = wm[0 if w == "all" else 2].to(dev)
            G = (cap * g)[:, sel].sum(1)  # (L, H)
            A[w][t["id"]] = torch.einsum("lhk,lh->lk", B, G)
            prep[w][t["id"]] = (ids, cur[kc], arch[kc], start + (0 if w == "all" else ta))
        del h, g
    log(f"traces: {len(search)} search and {len(reserved)} reserved questions; {time.time() - t_start:.0f}s")

    def phi(m, m0):
        return torch.sigmoid(m / a.tau) - torch.sigmoid(m0 / a.tau)

    scene_ids = sorted({t["scene"] for t in search})
    by_scene = {s: [t for t in search if t["scene"] == s] for s in scene_ids}
    gen = torch.Generator(device=dev).manual_seed(a.seed + 1)
    unsearched = torch.nn.functional.normalize(torch.randn(L, a.k, device=dev, generator=gen), dim=1)
    sur_scales = [float(x) for x in a.sur_scales.split(",")]
    found = {w: {} for w in wins}
    for w in wins:
        As = torch.stack([A[w][t["id"]] for t in search])  # (Q, L, k)
        m0s = torch.tensor([M0[t["id"]] for t in search], device=dev)
        if not a.no_closed_form:
            found[w]["closed form"] = torch.nn.functional.normalize(As.sum(0), dim=1)
        Ar = torch.stack([A[w][t["id"]] for t in reserved])
        m0r = torch.tensor([M0[t["id"]] for t in reserved], device=dev)

        def es(f, fitness, pairs, sigma, batch_scenes):
            g2 = torch.Generator(device=dev).manual_seed(a.seed + 2)
            theta = unsearched.clone()
            m1 = torch.zeros_like(theta)
            m2 = torch.zeros_like(theta)
            for gstep in range(a.generations):
                eps = torch.randn((pairs, L, a.k), device=dev, generator=g2)
                cand = torch.nn.functional.normalize(torch.cat([theta + sigma * eps, theta - sigma * eps]), dim=2)
                pick = torch.randperm(len(scene_ids), generator=torch.Generator().manual_seed(gstep))[:batch_scenes]
                qi = [i for i, t in enumerate(search) if t["scene"] in {scene_ids[x] for x in pick.tolist()}]
                s = f * torch.einsum("qlk,rlk->rq", As[qi], cand)
                if fitness == "mean":
                    fit = s.mean(1)
                elif fitness == "binary":  # the verdict alone: does the decision cross, against the host alone
                    fit = ((m0s[qi][None] + s > 0).float() - (m0s[qi][None] > 0).float()).mean(1)
                else:
                    fit = phi(m0s[qi][None] + s, m0s[qi][None]).mean(1)
                ranks = midranks(fit)
                grad = ((ranks[:pairs] - ranks[pairs:])[:, None, None] * eps).sum(0) / (2 * pairs * sigma)
                m1 = .9 * m1 + .1 * grad
                m2 = .999 * m2 + .001 * grad * grad
                theta = theta + a.lr * (m1 / (1 - .9 ** (gstep + 1))) / ((m2 / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
                theta = torch.nn.functional.normalize(theta, dim=1)
            return theta

        def read(theta, f):
            out = {}
            for part, AA, mm in (("search", As, m0s), ("reserved", Ar, m0r)):
                sh = f * torch.einsum("qlk,lk->q", AA, theta)
                out[part] = dict(phi=float(phi(mm + sh, mm).mean()), rescued=int(((mm + sh > 0) & (mm <= 0)).sum()),
                                 damaged=int(((mm + sh <= 0) & (mm > 0)).sum()))
            return out

        if a.sweep:
            sweep = []
            for fitness in a.fitnesses.split(","):
                for f in sur_scales:
                    for pairs in [int(x) for x in a.pairs_list.split(",")]:
                        for sigma in [float(x) for x in a.sigma_list.split(",")]:
                            for bs in [int(x) for x in a.batch_list.split(",")]:
                                t_s = time.time()
                                theta = es(f, fitness, pairs, sigma, bs)
                                r = read(theta, f)
                                sweep.append(dict(window=w, fitness=fitness, scale=f, pairs=pairs, sigma=sigma,
                                                  batch_scenes=bs, **r, seconds=time.time() - t_s))
                                log(f"  {w} {fitness} f {f:g} pairs {pairs} sigma {sigma:g} scenes {bs}: search "
                                    f"{r['search']['rescued']} / {r['search']['damaged']}, reserved (surrogate) "
                                    f"{r['reserved']['rescued']} / {r['reserved']['damaged']}; {time.time() - t_s:.1f}s")
            json.dump(dict(args=vars(a), sweep=sweep), open(out / "sweep.json", "w"), indent=1)
            log(f"written {out / 'sweep.json'}; {time.time() - t_start:.0f}s")
            return
        for f, fitness in [(f, x) for f in sur_scales for x in a.fitnesses.split(",")]:
            t_s = time.time()
            theta = es(f, fitness, a.pairs, a.sigma, a.batch_scenes)
            s_all = f * torch.einsum("qlk,lk->q", As, theta)
            label = f"surrogate ES at {f:g}" + ("" if fitness == "phi" else f" ({fitness})")
            log(f"  {w}, {label}: on every search question (surrogate) phi "
                f"{float(phi(m0s + s_all, m0s).mean()):+.4f}, rescued {int(((m0s + s_all > 0) & (m0s <= 0)).sum())}, "
                f"damaged {int(((m0s + s_all <= 0) & (m0s > 0)).sum())}; {time.time() - t_s:.1f}s")
            found[w][label] = theta
        if w in b1_theta:
            found[w]["B1 exact ES"] = torch.nn.functional.normalize(b1_theta[w].to(dev), dim=1)
        found[w]["unsearched"] = unsearched

    writer = Writer(model, layers, beta)

    @torch.no_grad()
    def margins(task, w, D, F):
        ids, c, x, start = prep[w][task["id"]]
        writer.arm(D, F, start)
        try:
            hid = model.model(input_ids=torch.tensor([ids] * D.shape[0], device=dev)).last_hidden_state[:, -1]
        finally:
            writer.disarm()
        lg = model.lm_head(hid).float()
        return (lg[:, c] - lg[:, x]).tolist()

    @torch.no_grad()
    def generate(task, w, D, F):
        ids, _, _, start = prep[w][task["id"]]
        _, _, kc = plain.contrast(task)
        ids = ids[:len(ids) - kc]
        R = D.shape[0]
        seqs = torch.tensor([ids] * R, device=dev)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        new = []
        for _ in range(a.max_new):
            writer.arm(D, F, start)
            try:
                hid = model.model(input_ids=seqs).last_hidden_state[:, -1]
            finally:
                writer.disarm()
            nxt = model.lm_head(hid).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, tok.eos_token_id), nxt)
            new.append(nxt)
            done |= torch.tensor([int(v) in eos for v in nxt.tolist()], device=dev)
            seqs = torch.cat([seqs, nxt[:, None]], 1)
            if bool(done.all()):
                break
        texts = []
        for r in range(R):
            toks = []
            for v in torch.stack(new, 1)[r].tolist():
                if v in eos:
                    break
                toks.append(v)
            texts.append(tok.decode(toks))
        return [verdict(t_, task["answer"]) for t_ in texts]

    judge_scales = [float(x) for x in a.judge_scales.split(",")]
    reading = {}
    for w in wins:
        names, rows_c, rows_f = ["host alone"], [unsearched], [0.]
        for name, c in found[w].items():
            for f in judge_scales:
                names.append(f"{name}, {f:g}")
                rows_c.append(c)
                rows_f.append(f)
        C = torch.stack(rows_c)
        D = directions(B, C)
        F = torch.tensor(rows_f, device=dev)
        forced = [margins(t, w, D, F) for t in reserved]
        free = [generate(t, w, D, F) for t in reserved]
        Ar = torch.stack([A[w][t["id"]] for t in reserved])  # (Q, L, k)
        pred = (F[:, None] * torch.einsum("qlk,rlk->rq", Ar, torch.nn.functional.normalize(C, dim=2))).T.tolist()
        reading[w] = {}
        log(f"== {w}: the exact judge on {len(reserved)} reserved questions (host alone right on "
            f"{sum(m[0] > 0 for m in forced)} forced, {sum(v[0] for v in free)} free)")
        for i, name in enumerate(names[1:], 1):
            ex = [m[i] - m[0] for m in forced]
            pr = [p[i] for p in pred]
            corr = float(torch.corrcoef(torch.tensor([ex, pr]))[0, 1]) if any(pr) else float("nan")
            sign = sum((m[0] + p[i] > 0) == (m[i] > 0) for m, p in zip(forced, pred))
            item = dict(rescued=sum(m[i] > 0 >= m[0] for m in forced), damaged=sum(m[0] > 0 >= m[i] for m in forced),
                        free_rescued=sum(v[i] and not v[0] for v in free),
                        free_damaged=sum(v[0] and not v[i] for v in free),
                        shift_mean=sum(ex) / len(ex), predicted_mean=sum(pr) / len(pr), r_surrogate=corr,
                        sign_agree=sign,
                        predicted_rescued=sum(m[0] + p[i] > 0 >= m[0] for m, p in zip(forced, pred)),
                        predicted_damaged=sum(m[0] > 0 >= m[0] + p[i] for m, p in zip(forced, pred)))
            reading[w][name] = item
            log(f"   {name}: forced {item['rescued']} / {item['damaged']} (surrogate {item['predicted_rescued']} / "
                f"{item['predicted_damaged']}), free {item['free_rescued']} / {item['free_damaged']}; mean shift "
                f"{item['shift_mean']:+.3f} (surrogate {item['predicted_mean']:+.3f}, r {corr:.2f}, signs "
                f"{sign}/{len(forced)})")
        cos = {}
        keys = [k for k in found[w] if k != "unsearched"]
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1:]:
                cos[f"{k1} | {k2}"] = float((found[w][k1] * found[w][k2]).sum(1).median())
        reading[w]["cosines (median over layers)"] = cos
        log("   cosines (median over layers): " + "; ".join(f"{k} {v:+.2f}" for k, v in cos.items()))
    writer.close()
    torch.save({w: {k: v.cpu() for k, v in d.items()} for w, d in found.items()}, out / "found.pt")
    json.dump(dict(args=vars(a), reading=reading), open(out / "b1_surrogate.json", "w"), indent=1)
    log(f"written {out / 'b1_surrogate.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
