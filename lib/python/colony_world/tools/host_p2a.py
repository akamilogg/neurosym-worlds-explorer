"""P2a of SPEC-COLONIA-HUESPED (§19): is there a genome with which this colony interprets?

The colony: P0's ring, whole (kept 111) at t0 + delta, its individuals with heads (Conduits, §19: each perceives its
neuron's z and what reached it, decides what it sends and with what gain it writes; a node averages its individuals).
Two searches, both on the linear surrogate (§20), each an antithetic evolution strategy on the forced margin's shift
over search tasks ("life" partition, never used before):
- A, one shift common to every individual's code (64 values);
- B, one shift per individual (individuals x 64).
The surrogate is one Triton kernel (colony_world.surrogate_kernel): a program per candidate and task walks the task
by itself, and a generation is one launch (§21).
Then the judge, exact, on reserved tasks new to P0 and P0b ("confirmation" from 400): the host alone, the cable (the
same ring without heads), the heads with their own codes, the best of A and of B; for each best, the content pair at
one intensity (replaying this task vs another of the same family and order of tables); the forced margin and free
generation. The criterion (§19, fixed beforehand): (1) the best moves the margin more than the cable, task by task
(sign test p < 0.05); (2) the content matters: this task above another at one intensity (paired mean > 0, sign test
p < 0.05); (3) the verdicts, rescues against damages, apart. The surrogate is checked again on the reserved tasks
against the exact replay of the heads.
Usage: host_p2a.py <out_dir> [--search 100] [--reserved 200] [--generations 60] [--pairs 16] [--batch 16]
       [--variants A,B]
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
from colony_world.tools.host_p0b import FAMILIES, colony, keep_only  # noqa: E402
from colony_world.tools.host_probe import order  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from parasite_world.genome import Generator  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402


class Surrogate:
    """The surrogate of one task for R rows at once: one token of it is one captured graph (every layer's conduits
    and heads, and each row's g . written), replayed once per token; the cached h and gradient are copied in, and the
    token's index lives on the device."""

    @torch.inference_mode()
    def __init__(self, c, L, T, H, dev):
        self.c, self.T, self.L = c, T, L
        self.h = torch.zeros(L, T, H, device=dev)
        self.g = torch.zeros(L, T, H, device=dev)
        self.acc = torch.zeros(c.B, device=dev)
        self.t = torch.zeros(1, dtype=torch.long, device=dev)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    def _step(self):
        c = self.c
        R, H = c.B, c.H
        c.begin()
        for li in range(self.L):
            d = c.perturb(li, self.h[li].index_select(0, self.t).expand(R, H))
            self.acc += (d * self.g[li].index_select(0, self.t)).sum(1)
        self.t.add_(1)

    @torch.inference_mode()
    def __call__(self, h, g):
        T = h.shape[1]
        self.h[:, :T].copy_(h)
        self.g[:, :T].copy_(g)
        self.c.reset()
        self.acc.zero_()
        self.t.zero_()
        for _ in range(T):  # beyond the task nothing is replayed: what comes after its last token counts for nothing
            self.graph.replay()
        return self.acc.clone()


def sign_p(up, down):
    n = up + down
    if n == 0:
        return 1.
    k = min(up, down)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--search", type=int, default=100)
    ap.add_argument("--reserved", type=int, default=200)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=16, help="antithetic pairs per generation")
    ap.add_argument("--batch", type=int, default=16, help="search tasks per generation")
    ap.add_argument("--sigma-a", type=float, default=.1)
    ap.add_argument("--sigma-b", type=float, default=.05)
    ap.add_argument("--lr", type=float, default=.05)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help="archivedq4,archivedq8: the question asks for either table (§22)")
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
    families = a.families.split(",")
    search = stream("life", families, a.search)
    reserved = stream("confirmation", families, a.reserved, start=400)
    max_len = cache_length(tok, search + reserved, a.max_new + 2)
    # the colony: the whole ring at t0 + delta, and its individuals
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
    from colony_world.tools.network_reference import world46
    head = Generator(world46()[1] + 0x407, dev, p=Conduits.HEAD_IN, out=2)
    kw = dict(beta=pa["beta"], kappa=kappa, mu=st["mu"], sd=st["sd"], saturation=pa["saturation"])
    log(f"colony: {n_ind} individuals, {len(e[4])} conduits; {time.time() - t_start:.0f}s")
    # the surrogate's caches: every search task's host-alone trace
    plain = Host(model, tok, Conduits(layers, H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    ks = CompactSurrogate(e, ind, head, layers, H, st["mu"].to(dev), st["sd"].to(dev), pa["beta"], kappa,
                          pa["saturation"], dev)
    caches = []
    for task in search:
        m, h, g = trace(model, plain, layers, task)
        caches.append(ks.cache(h, g))  # compact: z and g where the conduits touch, and the bound per layer
        del h, g
    torch.cuda.empty_cache()
    log(f"search caches: {len(caches)} tasks, {len(ks.nodes)} neurons touched, {ks.I} individuals on them; "
        f"{time.time() - t_start:.0f}s")
    base = ind["code"].to(dev)
    R = 2 * a.pairs + 2  # the antithetic pairs, the centre, and the cable

    def evaluate(theta_rows, tasks):
        """Per row (R - 1 head rows, then the cable) the mean estimated shift over the tasks: one launch."""
        codes = torch.stack([(base + th).clamp(-1, 1) for th in theta_rows])
        return ks.evaluate([caches[k] for k in tasks], codes, cable_rows=1).mean(1)

    results = {}
    gen = torch.Generator(device=dev).manual_seed(1)
    for name, shape, sigma in [x for x in (("A", (1, 64), a.sigma_a), ("B", (n_ind, 64), a.sigma_b))
                               if x[0] in variants]:
        theta = torch.zeros(shape, device=dev)
        m1, m2 = torch.zeros_like(theta), torch.zeros_like(theta)
        history = []
        t_s = time.time()
        for gstep in range(a.generations):
            eps = torch.randn((a.pairs,) + shape, device=dev, generator=gen)
            cand = [theta + sigma * x for x in eps] + [theta - sigma * x for x in eps] + [theta]
            batch = torch.randperm(len(caches), generator=torch.Generator().manual_seed(gstep))[:a.batch].tolist()
            f = evaluate(cand, batch)
            fp, fm, fc, fcable = f[:a.pairs], f[a.pairs:2 * a.pairs], f[2 * a.pairs], f[-1]
            ranks = midranks(torch.cat([fp, fm]))  # ties share their rank (§29.3)
            grad = ((ranks[:a.pairs] - ranks[a.pairs:])[:, None, None] * eps).sum(0) / (2 * a.pairs * sigma)
            m1 = .9 * m1 + .1 * grad
            m2 = .999 * m2 + .001 * grad * grad
            theta = theta + a.lr * (m1 / (1 - .9 ** (gstep + 1))) / ((m2 / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            theta = project(theta, base)  # within the codes' box (§29.3)
            history.append(dict(generation=gstep, centre=float(fc), cable=float(fcable), best=float(f[:-1].max())))
            if gstep % 10 == 9 or gstep == a.generations - 1:
                full_eval = evaluate([theta] * (R - 1), list(range(len(caches))))
                history[-1]["centre_all_tasks"] = float(full_eval[0])
                history[-1]["cable_all_tasks"] = float(full_eval[-1])
                log(f"  {name} generation {gstep + 1}: centre on every search task {float(full_eval[0]):+.4f}, "
                    f"cable {float(full_eval[-1]):+.4f}; {time.time() - t_s:.0f}s")
        own = evaluate([torch.zeros(shape, device=dev)] * (R - 1), list(range(len(caches))))
        results[name] = dict(theta=theta.cpu(), history=history, own_codes=float(own[0]),
                             seconds=time.time() - t_s)
        log(f"{name}: heads with their own codes {float(own[0]):+.4f}; searched {history[-1]['centre_all_tasks']:+.4f}")
    torch.save({k: v["theta"] for k, v in results.items()}, out / "theta.pt")
    # the judge, exact, on new reserved tasks
    best = {k: dict(ind, code=(ind["code"] + v["theta"].cpu()).clamp(-1, 1)) for k, v in results.items()}
    jrows = [dict(mode="none"), dict(edges=e, mode="own"), dict(edges=e, mode="own", heads=ind)]
    names = ["recorder", "cable", "heads, own codes"]
    for k in variants:
        jrows += [dict(edges=e, mode="own", heads=best[k]), dict(edges=e, mode="replay", heads=best[k]),
                  dict(edges=e, mode="replay", heads=best[k], match=f"content {k}"),
                  dict(edges=e, mode="permuted", heads=best[k], match=f"content {k}")]
        names += [f"best {k}", f"best {k}, replay", f"best {k}, content: this task", f"best {k}, content: another task"]
    jc = Conduits(layers, H, jrows, dev, tokens=max_len, head=head, **kw)
    host = Host(model, tok, jc, max_len=max_len, capture=True)
    judged = dict(forced=[], free=[])
    for force in (True, False):
        recordings = {}
        for task in reserved:
            key = (task["family"], order(task), task.get("asks", "current"))  # the donor: alike in all three
            partner = recordings.get(key)
            Tt = len(host.encode(task["prompt"]))
            jc.reset(partner=partner[0] if partner else None, shift=(partner[1] - Tt) if partner else 0)
            res = host.launch(task, max_new=1 if force else a.max_new, pay=False, force=force).result()
            if bool(jc.bad):
                raise FloatingPointError(f"task {task['id']}: a value that is not finite")
            recordings[key] = (jc.recording(), Tt)
            rec = dict(task=task["id"], asks=task.get("asks", "current"), donor=partner is not None,
                       margin=res["margin_all"], texts=res["texts_all"])
            if not force:
                rec["ok"] = [bool(res["base_ok"])] + [bool(x) for x in res["ok"]]
            judged["forced" if force else "free"].append(rec)
        log(f"judge {'forced' if force else 'free'} done; {time.time() - t_start:.0f}s")
    host.close()
    # the surrogate again, on the reserved tasks, for the heads' replays (the best of each variant)
    vcodes = torch.stack([best[k]["code"] for k in variants]).to(dev)
    predicted = []
    for task in reserved:
        _, h, g = trace(model, plain, layers, task)
        predicted.append(ks.evaluate([ks.cache(h, g)], vcodes)[:, 0].tolist())
        del h, g
    # the criterion
    idx = {n: i + 1 for i, n in enumerate(names)}  # margin_all: 0 is the host alone

    def paired(part, x, y, donor=False):
        d = [r["margin"][idx[x]] - r["margin"][idx[y]] for r in judged[part] if not donor or r["donor"]]
        d = [v for v in d if v == v]
        n = len(d)
        mean = sum(d) / n
        se = (sum((v - mean) ** 2 for v in d) / (n - 1)) ** .5 / n ** .5
        up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
        return dict(n=n, mean=mean, se=se, up=up, down=down, p=sign_p(up, down))

    crit = {}
    for k in variants:
        more = paired("forced", f"best {k}", "cable")
        content = paired("forced", f"best {k}, content: this task", f"best {k}, content: another task", donor=True)
        ok = [sum(r["ok"][i] for r in judged["free"]) for i in range(len(names) + 1)]
        by_asks = {}
        for which in ("current", "archived"):
            d = [r["margin"][idx[f"best {k}"]] - r["margin"][idx["cable"]] for r in judged["forced"]
                 if r["asks"] == which]
            d = [v for v in d if v == v]
            if d:
                by_asks[which] = dict(n=len(d), mean=sum(d) / len(d), up=sum(v > 0 for v in d),
                                      down=sum(v < 0 for v in d))
        crit[k] = dict(more_than_cable=more, content=content, more_than_cable_by_question=by_asks,
                       passes=more["mean"] > 0 and more["p"] < .05 and content["mean"] > 0 and content["p"] < .05,
                       right_host_alone=ok[0], right_best=ok[idx[f"best {k}"]], right_cable=ok[idx["cable"]])
        ex = [r["margin"][idx[f"best {k}, replay"]] - r["margin"][0] for r in judged["forced"]]
        pr = [p[variants.index(k)] for p in predicted]
        mx, my = sum(ex) / len(ex), sum(pr) / len(pr)
        cov = sum((u - mx) * (v - my) for u, v in zip(ex, pr))
        crit[k]["surrogate_vs_exact_replay"] = dict(
            correlation=cov / (sum((u - mx) ** 2 for u in ex) * sum((v - my) ** 2 for v in pr)) ** .5,
            mean_exact=mx, mean_surrogate=my)
        log(f"== {k}: more than the cable {more['mean']:+.4f} ± {more['se']:.4f} ({more['up']}/{more['down']}, p "
            f"{more['p']:.3g}); content {content['mean']:+.4f} ± {content['se']:.4f} ({content['up']}/{content['down']}, "
            f"p {content['p']:.3g}) -> {'PASSES' if crit[k]['passes'] else 'does not pass'}; right: host alone "
            f"{ok[0]}, cable {ok[idx['cable']]}, best {ok[idx[f'best {k}']]}; surrogate vs exact replay r "
            f"{crit[k]['surrogate_vs_exact_replay']['correlation']:.3f} (means {mx:+.4f} / {my:+.4f}); by question "
            + ", ".join(f"{q}: {v['mean']:+.4f} ({v['up']}/{v['down']})" for q, v in by_asks.items()))
    json.dump(dict(args=vars(a), kappa=kappa, delta=delta, individuals=n_ind, rows=names, criterion=crit,
                   search={k: dict(history=v["history"], own_codes=v["own_codes"], seconds=v["seconds"])
                           for k, v in results.items()},
                   judged=judged, predicted=predicted), open(out / "p2a.json", "w"), indent=1)
    log(f"written {out / 'p2a.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
