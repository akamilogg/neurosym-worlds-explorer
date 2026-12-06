"""B1 (SPEC-COLONIA-HUESPED §30.3): can an evolution strategy, with only the verdict, find a fixed direction that helps
the frozen host on new questions?

The genome: k coefficients per layer (layers --layers), over a fixed random basis of W_down's row space per layer (the
896 directions a write there can change at all, §30.3), seeded by the world: part of the world, not knowledge. Its
write, per layer and token of its window: f * beta * ||h|| * normalize(B_l c_l), h the host's own activation as it runs
(the colony's bound scaled by f). Windows: every token after the chat's common prefix ("all", what a genome would do by
itself) or from the table asked on ("asked", §30.2's causal window, which knows the task's layout).
The search: antithetic ES on the exact host (no surrogate, so no gate, §27), midranks (§29.3), the smooth fitness
phi = mean over questions of sigmoid(m / tau) - sigmoid(m0 / tau) against the host alone (§29.4.3), Adam, the
coefficients kept on the unit sphere per layer (only a direction counts).
The judge, exact, on new reserved scenes: rescues and damages against the host alone, forced choice and free generation,
for the searched genome (at several scales), the unsearched genome, random genomes, and the direction of the answers'
gradient learned on the search questions (§30.2: a reference ceiling, never given to the genome).
Usage: host_b1.py <out_dir> [--windows all,asked] [--k 64] [--layers 0:11] [--scale 0.3] [--generations 100]
       [--pairs 16] [--batch-scenes 25] [--search-scenes 100] [--reserved-scenes 100] [--reserved-start 1200]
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
from colony_world.tools.host_c1 import windows  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402


def row_space_bases(model, layers, k, seed, dev):
    """Per layer, k orthonormal random directions of W_down's row space: (L, H, k)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for li in layers:
        Wd = model.model.layers[li].mlp.down_proj.weight.detach().float()  # (d_model, H)
        row = torch.linalg.qr(Wd.T)[0]  # (H, d_model)
        out.append(torch.linalg.qr(row @ torch.randn(row.shape[1], k, device=dev, generator=g))[0])
    return torch.stack(out)


def directions(B, c):
    """Unit directions per row and layer: B (L, H, k), c (R, L, k) -> (R, L, H)."""
    return torch.nn.functional.normalize(torch.einsum("lhk,rlk->rlh", B, c), dim=2)


class Writer:
    """Forward pre-hooks on the down_proj of the genome's layers: while armed, row r gets F[r] * beta * ||h|| * D[r, l]
    added at every position from `start` (row 0 of a batch is the host alone: F[0] = 0). A forward of one position is a
    decoding step with the key-value cache (its position is past `start`): it gets the write whole (§31.14). The norm
    and the write are computed in float32 whatever the host's dtype."""

    def __init__(self, model, layers, beta):
        self.beta, self.layers, self.D, self.F, self.start = beta, list(layers), None, None, 0
        self.handles = []
        for i, li in enumerate(layers):
            def hook(module, inputs, i=i):
                if self.D is None or inputs[0].shape[0] != self.D.shape[0]:
                    return None
                y = inputs[0].clone()
                if y.shape[1] == 1:
                    h = y.float()
                    y += ((self.F[:, None, None] * self.beta * h.norm(dim=2, keepdim=True)) *
                          self.D[:, i][:, None, :]).to(y.dtype)
                elif isinstance(self.start, torch.Tensor):
                    h = y.float()
                    pos = torch.arange(y.shape[1], device=y.device)[None, :]
                    mask = (pos >= self.start.to(y.device)[:, None]).unsqueeze(2).float()
                    y += (mask * (self.F[:, None, None] * self.beta * h.norm(dim=2, keepdim=True)) *
                          self.D[:, i][:, None, :]).to(y.dtype)
                else:
                    seg = y[:, self.start:]
                    h = seg.float()
                    seg += ((self.F[:, None, None] * self.beta * h.norm(dim=2, keepdim=True)) *
                            self.D[:, i][:, None, :]).to(y.dtype)
                return (y,)
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def arm(self, D, F, start):
        self.D, self.F, self.start = D, F, start

    def disarm(self):
        self.D = None

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def generate(model, writer, ids, D, F, start, max_new, eos):
    """Greedy free generation of every row (D: (R, L, H), F: (R,)) from the prompt ids, with the key-value cache: one
    prefill, then one position per step, the write armed throughout. Returns each row's new tokens, up to its end."""
    R = D.shape[0]
    dev = D.device
    writer.arm(D, F, start)
    try:
        o = model.model(input_ids=torch.tensor([ids] * R, device=dev), use_cache=True)
        past = o.past_key_values
        nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        new = []
        for step in range(max_new):
            new.append(nxt)
            done |= torch.isin(nxt, torch.tensor(sorted(eos), device=dev))
            if bool(done.all()) or step == max_new - 1:
                break
            o = model.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
    finally:
        writer.disarm()
    toks = torch.stack(new, 1).tolist()
    out = []
    for row in toks:
        cut = []
        for v in row:
            if v in eos:
                break
            cut.append(v)
        out.append(cut)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--windows", default="all,asked")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--layers", default="0:11")
    ap.add_argument("--scale", type=float, default=.3, help="f: the share of the colony's bound written")
    ap.add_argument("--judge-scales", default="0.1,0.3,1.0")
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=.1)
    ap.add_argument("--tau", type=float, default=.4)
    ap.add_argument("--batch-scenes", type=int, default=25)
    ap.add_argument("--search-scenes", type=int, default=100)
    ap.add_argument("--reserved-scenes", type=int, default=100)
    ap.add_argument("--reserved-start", type=int, default=1200)
    ap.add_argument("--families", default="archivedp4,archivedp8")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--random", type=int, default=3, help="random genomes in the judge")
    ap.add_argument("--seed", type=int, default=46)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    a = ap.parse_args()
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
    writer = Writer(model, layers, beta)

    def prepared(task, window):
        cur, arch, kc = plain.contrast(task)
        ids = plain.encode(task["prompt"]) + cur[:kc]
        start = P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0
        if window == "asked":
            _, (_, ta) = windows(plain, task, len(ids) - start)
            start += ta
        return ids, cur[kc], arch[kc], start

    prep = {w: {t["id"]: prepared(t, w) for t in search + reserved} for w in a.windows.split(",")}

    @torch.no_grad()
    def margins(task, window, D, F):
        """The exact forced margin of every row (D: (R, L, H), F: (R,)), row 0 being whatever D[0], F[0] say."""
        ids, c, w_, start = prep[window][task["id"]]
        writer.arm(D, F, start)
        try:
            hid = model.model(input_ids=torch.tensor([ids] * D.shape[0], device=dev)).last_hidden_state[:, -1]
        finally:
            writer.disarm()
        lg = model.lm_head(hid).float()
        return (lg[:, c] - lg[:, w_]).tolist()

    @torch.no_grad()
    def generate(task, window, D, F):
        """Greedy free generation of every row, the write applied at every position from the window's start."""
        ids, _, _, start = prep[window][task["id"]]
        cur, arch, kc = plain.contrast(task)
        ids = ids[:len(ids) - kc]  # free generation starts from the prompt, without the forced common prefix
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
            done |= torch.tensor([int(x) in eos for x in nxt.tolist()], device=dev)
            seqs = torch.cat([seqs, nxt[:, None]], 1)
            if bool(done.all()):
                break
        texts = []
        for r in range(R):
            toks = []
            for x in torch.stack(new, 1)[r].tolist():
                if x in eos:
                    break
                toks.append(x)
            texts.append(tok.decode(toks))
        return [verdict(t, task["answer"]) for t in texts]

    log(f"B1: k {a.k} per layer x {L} layers ({a.k * L} numbers), scale {a.scale}; search {len(search)} questions, "
        f"reserved {len(reserved)} (confirmation from {a.reserved_start}); {time.time() - t_start:.0f}s")

    def phi(m, m0):
        return 1 / (1 + math.exp(-m / a.tau)) - 1 / (1 + math.exp(-m0 / a.tau))

    gen = torch.Generator(device=dev).manual_seed(a.seed + 1)
    unsearched = torch.nn.functional.normalize(torch.randn(L, a.k, device=dev, generator=gen), dim=1)
    rand_genomes = [torch.nn.functional.normalize(torch.randn(L, a.k, device=dev, generator=gen), dim=1)
                    for _ in range(a.random)]
    scene_ids = sorted({t["scene"] for t in search})
    by_scene = {s: [t for t in search if t["scene"] == s] for s in scene_ids}
    results = {}
    for window in prep:
        t_w = time.time()
        theta = unsearched.clone()
        m1 = torch.zeros_like(theta)
        m2 = torch.zeros_like(theta)
        history = []
        R = 2 * a.pairs + 1
        F = torch.full((R + 1,), a.scale, device=dev)
        F[0] = 0.
        for gstep in range(a.generations):
            eps = torch.randn((a.pairs, L, a.k), device=dev, generator=gen)
            cand = torch.cat([theta + a.sigma * eps, theta - a.sigma * eps, theta[None]])
            D = torch.cat([torch.zeros(1, L, H, device=dev), directions(B, cand)])
            pick = torch.randperm(len(scene_ids), generator=torch.Generator().manual_seed(gstep))[:a.batch_scenes]
            batch = [t for s in pick.tolist() for t in by_scene[scene_ids[s]]]
            fit = torch.zeros(R, device=dev)
            for t in batch:
                m = margins(t, window, D, F)
                fit += torch.tensor([phi(x, m[0]) for x in m[1:]], device=dev)
            fit /= len(batch)
            ranks = midranks(fit[:2 * a.pairs])
            grad = ((ranks[:a.pairs] - ranks[a.pairs:])[:, None, None] * eps).sum(0) / (2 * a.pairs * a.sigma)
            m1 = .9 * m1 + .1 * grad
            m2 = .999 * m2 + .001 * grad * grad
            theta = theta + a.lr * (m1 / (1 - .9 ** (gstep + 1))) / ((m2 / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            theta = torch.nn.functional.normalize(theta, dim=1)  # only a direction counts
            if gstep % 10 == 9 or gstep == a.generations - 1:
                Dc = torch.cat([torch.zeros(1, L, H, device=dev), directions(B, theta[None])])
                Fc = torch.tensor([0., a.scale], device=dev)
                ms = [margins(t, window, Dc, Fc) for t in search]
                res = sum(m[1] > 0 >= m[0] for m in ms)
                dam = sum(m[0] > 0 >= m[1] for m in ms)
                f_all = sum(phi(m[1], m[0]) for m in ms) / len(ms)
                history.append(dict(generation=gstep + 1, fitness=f_all, rescued=res, damaged=dam,
                                    batch_fitness_centre=float(fit[-1])))
                log(f"  {window} generation {gstep + 1}: on every search question phi {f_all:+.4f}, rescued {res}, "
                    f"damaged {dam}; {time.time() - t_w:.0f}s")
        results[window] = dict(theta=theta, history=history, seconds=time.time() - t_w)

    # the reference ceiling: the answers' gradient direction per layer, learned on the search questions (§30.2)
    u = {}
    for window in prep:
        mean = torch.zeros(L, H, device=dev, dtype=torch.float64)
        for t in search:
            _, h, g = trace(model, plain, layers, t)
            wm, _ = windows(plain, t, h.shape[1])
            sel = wm[0 if window == "all" else 2].to(dev)
            mean += (beta * h.norm(dim=2, keepdim=True) * g)[:, sel].sum(1).double()
            del h, g
        u[window] = torch.nn.functional.normalize(mean.float(), dim=1)
    log(f"reference directions learned; {time.time() - t_start:.0f}s")

    # the judge, exact, on the reserved scenes
    scales = [float(x) for x in a.judge_scales.split(",")]
    reading = {}
    for window in prep:
        rows_d, rows_f, names = [torch.zeros(L, H, device=dev)], [0.], ["host alone"]
        for f in scales:
            for name, d in (("searched", directions(B, results[window]["theta"][None])[0]),
                            ("unsearched", directions(B, unsearched[None])[0]),
                            ("answers' gradient (reference)", u[window])):
                rows_d.append(d)
                rows_f.append(f)
                names.append(f"{name}, {f:g}")
        for j, rg in enumerate(rand_genomes):
            rows_d.append(directions(B, rg[None])[0])
            rows_f.append(a.scale)
            names.append(f"random {j}, {a.scale:g}")
        D = torch.stack(rows_d)
        Fj = torch.tensor(rows_f, device=dev)
        forced = [margins(t, window, D, Fj) for t in reserved]
        free = [generate(t, window, D, Fj) for t in reserved]
        reading[window] = {}
        log(f"== {window}: the judge on {len(reserved)} reserved questions (host alone right on "
            f"{sum(m[0] > 0 for m in forced)} forced, {sum(v[0] for v in free)} free)")
        for i, name in enumerate(names[1:], 1):
            res = sum(m[i] > 0 >= m[0] for m in forced)
            dam = sum(m[0] > 0 >= m[i] for m in forced)
            fres = sum(v[i] and not v[0] for v in free)
            fdam = sum(v[0] and not v[i] for v in free)
            by = {}
            for q in ("current", "archived"):
                idx = [j for j, t in enumerate(reserved) if t.get("asks") == q]
                by[q] = dict(rescued=sum(forced[j][i] > 0 >= forced[j][0] for j in idx),
                             damaged=sum(forced[j][0] > 0 >= forced[j][i] for j in idx))
            reading[window][name] = dict(rescued=res, damaged=dam, free_rescued=fres, free_damaged=fdam, by_asks=by,
                                         shift_mean=sum(m[i] - m[0] for m in forced) / len(forced))
            log(f"   {name}: forced {res} / {dam}, free {fres} / {fdam}; current {by['current']['rescued']} / "
                f"{by['current']['damaged']}, archived {by['archived']['rescued']} / {by['archived']['damaged']}; "
                f"mean shift {reading[window][name]['shift_mean']:+.3f}")
        reading[window]["cosine searched-reference per layer"] = [
            float(x) for x in (directions(B, results[window]["theta"][None])[0] * u[window]).sum(1)]
        log(f"   cosine of the searched direction with the reference, per layer: "
            + " ".join(f"{x:+.2f}" for x in reading[window]["cosine searched-reference per layer"]))
    writer.close()
    torch.save({w: r["theta"].cpu() for w, r in results.items()}, out / "theta.pt")
    json.dump(dict(args=vars(a), beta=beta, search={w: dict(history=r["history"], seconds=r["seconds"])
                                                    for w, r in results.items()}, reading=reading),
              open(out / "b1.json", "w"), indent=1)
    log(f"written {out / 'b1.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
