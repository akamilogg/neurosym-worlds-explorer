"""P2a with scenes asked both ways (SPEC-COLONIA-HUESPED §23, after the external review of §22).

A scene is two tables, their order and a key; it is asked twice, for the current table and for the archived one
(tasks.PAIRED), so the margin's direction - towards the value asked for - depends on the instruction, and a push
towards one table's values gains on one question what it loses on the other. Both questions of a scene belong to one
partition and enter a search batch together.

The colony and the heads are §21's; the searches A (one shift common to the codes, 64 values) and B (one per
individual, 90 x 64) run on the Triton surrogate with the same scenes; their fitness is the mean improvement over the
cable across the questions of the batch (each margin oriented towards the answer asked for). Their winners are judged
together, exactly, on 100 reserved scenes (200 questions), with:
- the improvement over the cable per scene (the pair's mean), its standard error over scenes, a sign test, and each
  direction apart;
- following the instruction: at one intensity, the same conduits replaying the host alone on this question against on
  the same scene asked the other way (slot 1): if what travels helps to pick the table, swapping it lowers the margin;
- the scene's information: at one intensity, this question against another scene asked the same way, with the same
  family and order of tables (slot 0);
- free generation, rescues against damages;
- the surrogate, again: per question against the exact replay of each winner, and whether it orders 8 candidates (4
  per variant) as the exact replay does.
With --fitness crossing (§25, the seventh external review) the fitness pays for crossing the threshold: per question
1[m_candidate > 0] - 1[m_cable > 0], m the margin of the answer asked for (the host alone's, from the trace, plus the
surrogate's shift): a rescue +1, a damage -1, a push that keeps the decision 0. The balanced mean (the improvement
over the cable averaged over the questions the host alone gets right and those it gets wrong) is kept as a diagnostic.
--enrich N draws N search scenes and keeps the --search-scenes nearest the threshold (search only: the reserved keep
their distribution). --no-judge stops after the searches (to count how many candidates cross at all).
Usage: host_p2a_pairs.py <out_dir> [--search-scenes 100] [--reserved-scenes 100] [--generations 60] [--pairs 16]
       [--batch-scenes 8] [--fitness mean|crossing] [--variants A,B] [--enrich 0] [--reserved-start 400]
       [--no-judge]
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
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.host_link import Conduits, conduit_edges  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.es import midranks, project  # noqa: E402
from colony_world.surrogate_kernel import CompactSurrogate  # noqa: E402
from colony_world.tools.host_p0b import colony, keep_only  # noqa: E402
from colony_world.tools.host_probe import order  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from colony_world.tools.network_reference import world46  # noqa: E402
from parasite_world.genome import Generator  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

FAMILIES = ["archivedp4", "archivedp8"]


def sign_p(up, down):
    n = up + down
    if n == 0:
        return 1.
    k = min(up, down)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def stats(d):
    d = [v for v in d if v == v]
    n = len(d)
    if n == 0:
        return dict(n=0)
    m = sum(d) / n
    se = (sum((v - m) ** 2 for v in d) / (n - 1)) ** .5 / n ** .5 if n > 1 else float("nan")
    up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
    return dict(n=n, mean=m, se=se, up=up, down=down, p=sign_p(up, down))


def spearman(x, y):
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.] * len(v)
        for k, i in enumerate(o):
            r[i] = float(k)
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--search-scenes", type=int, default=100)
    ap.add_argument("--reserved-scenes", type=int, default=100)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=16, help="antithetic pairs per generation")
    ap.add_argument("--batch-scenes", type=int, default=8, help="scenes (two questions each) per generation")
    ap.add_argument("--sigma-a", type=float, default=.1)
    ap.add_argument("--sigma-b", type=float, default=.05)
    ap.add_argument("--lr", type=float, default=.05)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--fitness", default="mean", choices=("mean", "crossing"))
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--enrich", type=int, default=0, help="search scenes drawn, of which the nearest the threshold kept")
    ap.add_argument("--reserved-start", type=int, default=400)
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()
    variants = [v for v in ("A", "B") if v in a.variants.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    p0 = json.load(open(os.path.join(a.p0, "p0.json")))
    st = torch.load(os.path.join(a.p0, "host_stats.pt"), weights_only=True)
    pa = p0["args"]
    kappa, delta, t0, tau = p0["kappa"], p0["principal_delta"], pa["t0"], pa["tau"]
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    lo, hi = (int(x) for x in pa["layers"].split(":"))
    layers = list(range(lo, hi))
    L, H = len(layers), sub.H
    search = stream("life", FAMILIES, 2 * max(a.search_scenes, a.enrich))
    reserved = stream("confirmation", FAMILIES, 2 * a.reserved_scenes, start=a.reserved_start)
    max_len = cache_length(tok, search + reserved, a.max_new + 2)
    with torch.inference_mode():
        w, stretches = colony(sub, dev, 1, tau)
        ticker = Ticker(w, block=100)
        ticker.run(t0)
        keep_only(w, stretches, [(1, 1, 1)] * 8)
        ticker.run(delta)
        e = conduit_edges(w, 0, sub)
        al = w.alive.view(w.B, w.N)[0]
        full = w.full_index[w.node.view(w.B, w.N)[0][al]]
        S = float(w.cq("storage")[0])
        ind = dict(layer=torch.as_tensor(sub.layers, device=dev)[full // H].cpu(), neuron=(full % H).cpu(),
                   code=w.code.view(w.B, w.N, -1)[0][al].cpu().clone(), species=w.species.view(w.B, w.N)[0][al].cpu(),
                   feats=torch.stack([w.energy.view(w.B, w.N)[0][al] / S,
                                      torch.tanh(w.received.view(w.B, w.N)[0][al] / S),
                                      sub.depth[full]], 1).cpu())
    n_ind = len(ind["layer"])
    head = Generator(world46()[1] + 0x407, dev, p=Conduits.HEAD_IN, out=2)
    kw = dict(beta=pa["beta"], kappa=kappa, mu=st["mu"], sd=st["sd"], saturation=pa["saturation"])
    ks = CompactSurrogate(e, ind, head, layers, H, st["mu"].to(dev), st["sd"].to(dev), pa["beta"], kappa,
                          pa["saturation"], dev)
    plain = Host(model, tok, Conduits(layers, H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    caches, base_m = [], []
    for task in search:
        m0, h, g = trace(model, plain, layers, task)
        caches.append(ks.cache(h, g))
        base_m.append(m0)
        del h, g
    base_m = torch.tensor(base_m, device=dev)
    scenes = {}
    for j, task in enumerate(search):
        scenes.setdefault(task["scene"], []).append(j)
    scene_list = list(scenes.values())
    if a.enrich:  # the scenes nearest the threshold (by the nearer of their two questions), both questions kept
        scene_list = sorted(scene_list, key=lambda js: float(base_m[js].abs().min()))[:a.search_scenes]
        log(f"enriched: {len(scene_list)} of {len(scenes)} scenes, the host alone's |margin| at most "
            f"{max(float(base_m[js].abs().min()) for js in scene_list):.3f} on their nearer question")
    log(f"colony: {n_ind} individuals, {len(e[4])} conduits; search: {len(scene_list)} scenes, {len(caches)} "
        f"questions; {time.time() - t_start:.0f}s")
    base = ind["code"].to(dev)
    R = 2 * a.pairs + 2

    def evaluate(theta_rows, tasks, fitness=a.fitness):
        """Each head row's fitness across the questions - the mean improvement over the cable (the last row), or the
        crossings: rescues minus damages against the cable, per question - and the cable's mean shift."""
        codes = torch.stack([(base + th).clamp(-1, 1) for th in theta_rows])
        v = ks.evaluate([caches[k] for k in tasks], codes, cable_rows=1)
        if fitness == "crossing":
            m0 = base_m[tasks][None, :]
            pay = ((m0 + v[:-1]) > 0).float() - ((m0 + v[-1:]) > 0).float()
            return pay.mean(1), v[-1].mean()
        if fitness == "balanced":
            m0 = base_m[tasks]
            d = v[:-1] - v[-1:]
            right, wrong = m0 > 0, m0 <= 0
            return .5 * (d[:, right].mean(1) + d[:, wrong].mean(1)), v[-1].mean()
        return (v[:-1] - v[-1:]).mean(1), v[-1].mean()

    results = {}
    gen = torch.Generator(device=dev).manual_seed(1)
    for name, shape, sigma in [x for x in (("A", (1, 64), a.sigma_a), ("B", (n_ind, 64), a.sigma_b))
                               if x[0] in variants]:
        theta = torch.zeros(shape, device=dev)
        m1, m2 = torch.zeros_like(theta), torch.zeros_like(theta)
        history = []
        t_s = time.time()
        everything = sorted(j for js in scene_list for j in js)
        crossing_rows = []
        for gstep in range(a.generations):
            eps = torch.randn((a.pairs,) + shape, device=dev, generator=gen)
            cand = [theta + sigma * x for x in eps] + [theta - sigma * x for x in eps] + [theta]
            pick = torch.randperm(len(scene_list), generator=torch.Generator().manual_seed(gstep))[:a.batch_scenes]
            batch = [j for s in pick.tolist() for j in scene_list[s]]  # both questions of every scene drawn
            f, _ = evaluate(cand, batch)
            crossing_rows.append(int((f[:2 * a.pairs] != 0).sum()) if a.fitness == "crossing" else None)
            ranks = midranks(torch.cat([f[:a.pairs], f[a.pairs:2 * a.pairs]]))  # ties share their rank (§29.3)
            grad = ((ranks[:a.pairs] - ranks[a.pairs:])[:, None, None] * eps).sum(0) / (2 * a.pairs * sigma)
            m1 = .9 * m1 + .1 * grad
            m2 = .999 * m2 + .001 * grad * grad
            theta = theta + a.lr * (m1 / (1 - .9 ** (gstep + 1))) / ((m2 / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            theta = project(theta, base)  # within the codes' box (§29.3)
            if gstep % 10 == 9 or gstep == a.generations - 1:
                fa, cable = evaluate([theta], everything)  # one row: the centre, against the cable
                fm, _ = evaluate([theta], everything, "mean")
                fb, _ = evaluate([theta], everything, "balanced")
                fc, _ = evaluate([theta], everything, "crossing")
                history.append(dict(generation=gstep + 1, fitness=float(fa[0]), mean=float(fm[0]), balanced=float(fb[0]),
                                    crossings=float(fc[0]) * len(everything), cable=float(cable),
                                    rows_crossing=crossing_rows[-10:]))
                log(f"  {name} generation {gstep + 1}: on every search question, over the cable: mean {float(fm[0]):+.4f}, "
                    f"balanced {float(fb[0]):+.4f}, crossings {float(fc[0]) * len(everything):+.0f}; candidates "
                    f"crossing at all in the last generations {crossing_rows[-10:]}; {time.time() - t_s:.1f}s")
        own, _ = evaluate([torch.zeros(shape, device=dev)] * (R - 1), everything)
        # four candidates for the ranking check: the centre, two neighbours and half of the way
        g2 = torch.Generator(device=dev).manual_seed(7)
        cands = [theta, theta + 2 * sigma * torch.randn(shape, device=dev, generator=g2),
                 theta + 2 * sigma * torch.randn(shape, device=dev, generator=g2), theta * .5]
        results[name] = dict(theta=theta, history=history, own_over_cable=float(own[0]), candidates=cands,
                             seconds=time.time() - t_s)
        log(f"{name}: heads with their own codes, fitness {float(own[0]):+.4f}; searched {history[-1]['fitness']:+.4f}; "
            f"{results[name]['seconds']:.1f}s")
    torch.save({k: v["theta"].cpu() for k, v in results.items()}, out / "theta.pt")
    if a.no_judge:
        json.dump(dict(args=vars(a), search={k: dict(history=v["history"], own=v["own_over_cable"]) for k, v in
                                             results.items()}), open(out / "p2a_pairs.json", "w"), indent=1)
        log(f"no judge; {time.time() - t_start:.0f}s")
        return
    best = {k: dict(ind, code=(ind["code"] + v["theta"].cpu()).clamp(-1, 1)) for k, v in results.items()}
    ranked = [(k, j, dict(ind, code=(ind["code"] + c.cpu()).clamp(-1, 1)))
              for k, v in results.items() for j, c in enumerate(v["candidates"])]

    # the host alone's z on every reserved question, kept where the conduits touch (the donors of the contrasts)
    rec_host_c = Conduits(layers, H, [dict(mode="none")], dev, tokens=max_len, **kw)
    rec_host = Host(model, tok, rec_host_c, max_len=max_len, capture=True)
    lay_t = torch.as_tensor([lay for lay, _ in ks.nodes], device=dev) - layers[0]
    neu_t = torch.as_tensor([n for _, n in ks.nodes], device=dev)
    donors = {}
    for task in reserved:
        rec_host_c.reset()
        rec_host.launch(task, max_new=1, pay=False, force=True).result()
        r = rec_host_c.recording()
        donors[task["id"]] = (r[:, lay_t, neu_t].cpu(), len(rec_host.encode(task["prompt"])))
    rec_host.close()

    def expand(compact):
        full_ = torch.zeros(compact.shape[0], L, H, device=dev)
        full_[:, lay_t, neu_t] = compact.to(dev)
        return full_

    by_id = {t["id"]: t for t in reserved}
    other = {}
    for task in reserved:  # slot 0: another scene asked the same way, alike in family and order of tables
        same = [t for t in reserved if t["scene"] != task["scene"] and t["family"] == task["family"]
                and t["asks"] == task["asks"] and order(t) == order(task)]
        other[task["id"]] = min(same, key=lambda t: abs(int(t["id"].split("/")[-1]) - int(task["id"].split("/")[-1])))[
            "id"] if same else None
    swapped = {}
    for task in reserved:  # slot 1: the same scene asked the other way
        twin = [t for t in reserved if t["scene"] == task["scene"] and t["id"] != task["id"]]
        swapped[task["id"]] = twin[0]["id"] if twin else None
    log(f"donors recorded: {len(donors)} questions; {time.time() - t_start:.0f}s")

    # the judge, exact
    jrows = [dict(mode="none"), dict(edges=e, mode="own"), dict(edges=e, mode="own", heads=ind)]
    names = ["recorder", "cable", "heads, own codes"]
    for k in variants:
        jrows += [dict(edges=e, mode="own", heads=best[k]), dict(edges=e, mode="replay", heads=best[k]),
                  dict(edges=e, mode="replay", heads=best[k], match=f"scene {k}"),
                  dict(edges=e, mode="permuted", heads=best[k], match=f"scene {k}", slot=0),
                  dict(edges=e, mode="replay", heads=best[k], match=f"instruction {k}"),
                  dict(edges=e, mode="permuted", heads=best[k], match=f"instruction {k}", slot=1)]
        names += [f"best {k}", f"best {k}, replay", f"best {k}, scene: this", f"best {k}, scene: another",
                  f"best {k}, instruction: this", f"best {k}, instruction: swapped"]
    for k, j, hd in ranked:
        jrows.append(dict(edges=e, mode="replay", heads=hd))
        names.append(f"candidate {k}{j}, replay")
    jc = Conduits(layers, H, jrows, dev, tokens=max_len, head=head, **kw)
    host = Host(model, tok, jc, max_len=max_len, capture=True)
    judged = dict(forced=[], free=[])
    for force in (True, False):
        for task in reserved:
            Tt = len(host.encode(task["prompt"]))
            parts = None
            if force:
                parts = []
                for slot in (other[task["id"]], swapped[task["id"]]):
                    if slot is None:
                        parts.append(None)
                    else:
                        z, Tp = donors[slot]
                        parts.append((expand(z), Tp - Tt))
            jc.reset(partners=parts)
            res = host.launch(task, max_new=1 if force else a.max_new, pay=False, force=force).result()
            if bool(jc.bad):
                raise FloatingPointError(f"task {task['id']}: a value that is not finite")
            rec = dict(task=task["id"], scene=task["scene"], asks=task["asks"], margin=res["margin_all"],
                       texts=res["texts_all"], donors=[other[task["id"]] is not None, swapped[task["id"]] is not None])
            if not force:
                rec["ok"] = [bool(res["base_ok"])] + [bool(x) for x in res["ok"]]
            judged["forced" if force else "free"].append(rec)
        log(f"judge {'forced' if force else 'free'} done; {time.time() - t_start:.0f}s")
    host.close()
    # the surrogate on the reserved questions: the winners and the ranking candidates
    codes = torch.stack([best[k]["code"] for k in results] + [hd["code"] for _, _, hd in ranked]).to(dev)
    predicted = []
    for task in reserved:
        _, h, g = trace(model, plain, layers, task)
        v = ks.evaluate([ks.cache(h, g)], codes, cable_rows=1)[:, 0]
        predicted.append(v.tolist())
        del h, g

    # the reading
    idx = {n: i + 1 for i, n in enumerate(names)}  # margin_all: 0 is the host alone
    F = judged["forced"]
    reading = {}
    for k in results:
        per_task = {r["task"]: r["margin"][idx[f"best {k}"]] - r["margin"][idx["cable"]] for r in F}
        per_scene = {}
        for r in F:
            per_scene.setdefault(r["scene"], []).append(per_task[r["task"]])
        scene_means = [sum(v) / len(v) for v in per_scene.values() if all(x == x for x in v)]
        direction = {q: stats([per_task[r["task"]] for r in F if r["asks"] == q]) for q in ("current", "archived")}
        instr = stats([r["margin"][idx[f"best {k}, instruction: this"]] - r["margin"][idx[f"best {k}, instruction: swapped"]]
                       for r in F if r["donors"][1]])
        instr_dir = {q: stats([r["margin"][idx[f"best {k}, instruction: this"]]
                               - r["margin"][idx[f"best {k}, instruction: swapped"]] for r in F
                               if r["donors"][1] and r["asks"] == q]) for q in ("current", "archived")}
        scene = stats([r["margin"][idx[f"best {k}, scene: this"]] - r["margin"][idx[f"best {k}, scene: another"]]
                       for r in F if r["donors"][0]])
        fr = judged["free"]
        ib, ic = idx[f"best {k}"], idx["cable"]
        free = dict(right_host=sum(r["ok"][0] for r in fr), right_cable=sum(r["ok"][ic] for r in fr),
                    right_best=sum(r["ok"][ib] for r in fr),
                    over_cable=dict(changed=sum(r["texts"][ib] != r["texts"][ic] for r in fr),
                                    rescued=sum(r["ok"][ib] and not r["ok"][ic] for r in fr),
                                    damaged=sum(r["ok"][ic] and not r["ok"][ib] for r in fr)),
                    over_host=dict(changed=sum(r["texts"][ib] != r["texts"][0] for r in fr),
                                   rescued=sum(r["ok"][ib] and not r["ok"][0] for r in fr),
                                   damaged=sum(r["ok"][0] and not r["ok"][ib] for r in fr)))
        vi = list(results).index(k)
        ex = [r["margin"][idx[f"best {k}, replay"]] - r["margin"][0] for r in F]
        pr = [p[vi] for p in predicted]
        mx, my = sum(ex) / len(ex), sum(pr) / len(pr)
        cov = sum((u - mx) * (v - my) for u, v in zip(ex, pr))
        corr = cov / (sum((u - mx) ** 2 for u in ex) * sum((v - my) ** 2 for v in pr)) ** .5
        over = stats(scene_means)
        ic_ = idx["cable"]
        ib_ = idx[f"best {k}"]
        crossings = dict(rescued=sum(r["margin"][ib_] > 0 >= r["margin"][ic_] for r in F),
                         damaged=sum(r["margin"][ic_] > 0 >= r["margin"][ib_] for r in F),
                         rescued_host=sum(r["margin"][ib_] > 0 >= r["margin"][0] for r in F),
                         damaged_host=sum(r["margin"][0] > 0 >= r["margin"][ib_] for r in F))
        right_q = [r for r in F if r["margin"][0] > 0]
        wrong_q = [r for r in F if r["margin"][0] <= 0]
        balanced = .5 * (sum(r["margin"][ib_] - r["margin"][ic_] for r in right_q) / max(len(right_q), 1)
                         + sum(r["margin"][ib_] - r["margin"][ic_] for r in wrong_q) / max(len(wrong_q), 1))
        ins_scene = {}
        for r in F:
            if r["donors"][1]:
                ins_scene.setdefault(r["scene"], []).append(
                    r["margin"][idx[f"best {k}, instruction: this"]] - r["margin"][idx[f"best {k}, instruction: swapped"]])
        instr_scene = stats([sum(v) / len(v) for v in ins_scene.values()])
        # the surrogate's crossings: does it predict the sign of the winner's margin (its exact replay)?
        m_pred = [r["margin"][0] + p[list(results).index(k)] for r, p in zip(F, predicted)]
        m_ex = [r["margin"][idx[f"best {k}, replay"]] for r in F]
        near = [i for i, r in enumerate(F) if abs(r["margin"][0]) < .5]
        sign_ok = sum((x > 0) == (y > 0) for x, y in zip(m_pred, m_ex))
        sign_near = sum((m_pred[i] > 0) == (m_ex[i] > 0) for i in near)
        reading[k] = dict(crossings_forced=crossings, balanced=balanced, instruction_per_scene=instr_scene,
                          surrogate_signs=dict(agree=sign_ok, of=len(F), near_threshold_agree=sign_near,
                                               near_threshold=len(near)),
                          over_cable_per_scene=over, over_cable_by_question=direction, instruction=instr,
                          instruction_by_question=instr_dir, scene_information=scene, free=free,
                          surrogate_vs_exact_replay=dict(correlation=corr, mean_exact=mx, mean_surrogate=my),
                          passes=dict(over_cable=over["mean"] > 0 and over["p"] < .05,
                                      instruction=instr["mean"] > 0 and instr["p"] < .05,
                                      scene_information=scene["mean"] > 0 and scene["p"] < .05))
        log(f"== {k}: forced choice against the cable: {crossings['rescued']} rescued, {crossings['damaged']} damaged "
            f"(against the host alone {crossings['rescued_host']} / {crossings['damaged_host']}); balanced "
            f"{balanced:+.4f}; instruction per scene {instr_scene.get('up')}/{instr_scene.get('down')} "
            f"(p {instr_scene.get('p', float('nan')):.3f}); the surrogate's signs right {sign_ok}/{len(F)}, near the "
            f"threshold {sign_near}/{len(near)}")
        log(f"   {k}: over the cable per scene {over['mean']:+.4f} ± {over['se']:.4f} ({over['up']}/{over['down']}, "
            f"p {over['p']:.3g}); asked current {direction['current']['mean']:+.4f}, archived "
            f"{direction['archived']['mean']:+.4f}")
        log(f"   following the instruction {instr['mean']:+.4f} ± {instr['se']:.4f} ({instr['up']}/{instr['down']}, "
            f"p {instr['p']:.3g}); the scene's information {scene['mean']:+.4f} ± {scene['se']:.4f} "
            f"({scene['up']}/{scene['down']}, p {scene['p']:.3g})")
        log(f"   free: right host {free['right_host']}, cable {free['right_cable']}, best {free['right_best']}; over the "
            f"cable {free['over_cable']}; surrogate vs exact replay r {corr:.3f} (means {my:+.4f} / {mx:+.4f})")
    # A against B, scene by scene; and the ranking of the 8 candidates
    if "A" in results and "B" in results:
        d = {}
        for r in F:
            d.setdefault(r["scene"], []).append(r["margin"][idx["best B"]] - r["margin"][idx["best A"]])
        reading["B_minus_A_per_scene"] = stats([sum(v) / len(v) for v in d.values()])
        log(f"== B - A per scene: {reading['B_minus_A_per_scene']['mean']:+.4f} ± "
            f"{reading['B_minus_A_per_scene']['se']:.4f}")
    nv = len(results)
    ex_c = [sum(r["margin"][idx[f"candidate {k}{j}, replay"]] - r["margin"][0] for r in F) / len(F) for k, j, _ in ranked]
    pr_c = [sum(p[nv + c] for p in predicted) / len(predicted) for c in range(len(ranked))]
    reading["ranking"] = dict(candidates=[f"{k}{j}" for k, j, _ in ranked], exact=ex_c, surrogate=pr_c,
                              spearman=spearman(ex_c, pr_c),
                              within={k: spearman([x for (kk, _, _), x in zip(ranked, ex_c) if kk == k],
                                                  [x for (kk, _, _), x in zip(ranked, pr_c) if kk == k])
                                      for k in results})
    log(f"== the surrogate orders the 8 candidates as the exact replay: spearman {reading['ranking']['spearman']:.3f} "
        f"(within A {reading['ranking']['within'].get('A', float('nan')):.3f}, within B "
        f"{reading['ranking']['within'].get('B', float('nan')):.3f})")
    json.dump(dict(args=vars(a), kappa=kappa, delta=delta, individuals=n_ind, rows=names, reading=reading,
                   search={k: dict(history=v["history"], own_over_cable=v["own_over_cable"], seconds=v["seconds"])
                           for k, v in results.items()},
                   judged=judged, predicted=predicted), open(out / "p2a_pairs.json", "w"), indent=1)
    log(f"written {out / 'p2a_pairs.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
