"""Iteration 1 of SPEC-ESPIRAL-SUENO-EN-GRAFO: do colonies that really act reach GSM8K problems the host alone does not?

  data    pick the material: own rescues for the dream, own right answers to preserve, unseen failures for the test
  cost    memory, speed and the strength at which a random colony is noticed
  evolve  worlds of procedural individuals; reward = distance to the right trace in concept space, read on the host's graph
  test    free generation: host alone, evolved colony, random colony of the same strength
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from colony_world.tools import v7_generative_dream as T
from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony
from colony_world.v3.strict_verify import accept

OUT = T.ROOT / "runs/spiral-graph/iter1"
I = lambda z: [int(x) for x in z]


def log(*a):
    print(*a, flush=True)


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save(name, d):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(d), encoding="utf-8")


def phase_data(_a):
    d = torch.load(T.ROOT / "runs/v3-e3-scaled/e3_v2_dataset.pt", map_location="cpu", weights_only=False)
    tok, rng = T.tokenizer(), random.Random(11)
    pairs = [dict(p=I(x["prompt_ids"]), good=I(x["chosen_ids"]), bad=I(x["rejected_ids"]), lcp=int(x["lcp"]))
             for x in d["dpo_pairs"] if x["domain"] == "gsm8k_std"]
    pairs = [x for x in pairs if max(len(x["good"]), len(x["bad"])) <= 420 and x["lcp"] + 24 < min(len(x["good"]), len(x["bad"]))]
    seen = {tuple(I(x["prompt_ids"])) for k in ("dpo_pairs", "sft_anchors") for x in d[k]}
    keep = [dict(p=I(x["prompt_ids"]), good=I(x.get("chosen_ids") or x.get("resp_ids"))) for x in d["sft_anchors"] if x["domain"] == "gsm8k_std"]
    keep = [x for x in keep if len(x["good"]) <= 420]
    R = [r for r in T.v6_records() if r["domain"] == "gsm8k_std"]
    test, dup = [], set(seen)
    ref = tuple(I(R[0]["prompt_ids"]))
    enc = lambda s: I(tok.apply_chat_template([{"role": "user", "content": s}], add_generation_prompt=True, tokenize=True, return_dict=False))
    assert tuple(enc(R[0]["prompt"])) == ref, "the prompt template differs from the one in the records"
    for r in R:
        k = tuple(I(r["prompt_ids"]))
        if not r["ok"] and k not in dup:
            dup.add(k)
            test.append(dict(id=r["qid"], src="v6", p=list(k), answer=r["answer"], verifier=r["verifier"]))
    for r in json.loads((T.ROOT / "runs/v4-gen2-qwen3/unrescued_prompts.json").read_text(encoding="utf-8")):
        if r["domain"] == "gsm8k_std" and tuple(k := enc(r["prompt"])) not in dup:
            dup.add(tuple(k))
            test.append(dict(id=r["id"], src="gen1", p=k, answer=r["answer"], verifier=r["verifier"]))
    right = [r for r in R if r["ok"] and tuple(I(r["prompt_ids"])) not in seen]
    rng.shuffle(pairs), rng.shuffle(keep), rng.shuffle(right)
    right = [dict(id=r["qid"], p=I(r["prompt_ids"]), answer=r["answer"], verifier=r["verifier"]) for r in right]
    save("data.json", dict(train=pairs[:-64], val=pairs[-64:], keep=keep, test=test, right=right[:96], cal=right[96:144]))
    log("pairs", len(pairs), "| to preserve", len(keep), "| unseen failures", len(test), "| unseen right", len(right))


def host():
    from transformers import AutoModelForCausalLM
    torch.cuda.set_per_process_memory_fraction(.92)
    m = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    return ColonyHost(m)


def answer(h, qs, *, tau=0., gen=None, batch=72, mx=512, lg=None):
    """Greedy or sampled answers; returns verdicts, texts and generated tokens."""
    tok, o = T.tokenizer(), sorted(range(len(qs)), key=lambda i: len(qs[i]["p"]))
    ok, tx, n = [0] * len(qs), [None] * len(qs), 0
    for a in range(0, len(o), batch):
        b = o[a:a + batch]
        y = h.generate([qs[i]["p"] for i in b], mx, T.EOS, tau=tau, top_p=.95 if tau else 1., gen=gen, log=lg)
        for i, z in zip(b, y):
            z = z.tolist()
            e = z.index(T.EOS) + 1 if T.EOS in z else len(z)
            tx[i], n = z[:e], n + e
            ok[i] = int(accept(tok.decode(z[:e], skip_special_tokens=True), qs[i]["answer"], qs[i]["verifier"], ended=e < len(z) or z[-1] == T.EOS))
    return ok, tx, n


def strength(lg):
    s = torch.stack(lg).sum(0)
    return (s[0] / s[2]).item(), (s[1] / s[2]).item()


def phase_cost(a):
    d, h = load("data.json"), host()
    base = torch.cuda.memory_allocated() / 2 ** 30
    log(f"host {base:.2f} GB")
    x = d["train"][:4]
    for n in (1024, 4096, 8192):
        try:
            h.colony = c = ProceduralColony(n, seed=1, beta=.12)
            torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
            c.code = c.code.clone().requires_grad_(True)
            ts = []
            for q in x:
                torch.cuda.synchronize()
                t = time.time()
                y = h.concepts([q["p"] + q["good"], q["p"] + q["bad"]], [len(q["p"])] * 2)
                y.float().pow(2).mean().backward()
                torch.cuda.synchronize()
                ts.append(time.time() - t)
            log(f"{n} individuals, {c.zones()} zones ({c.zones() / 7280:.0%}): {min(ts):.2f} s per pair with gradient, peak above the host {torch.cuda.max_memory_allocated() / 2 ** 30 - base:.1f} GB")
        except RuntimeError as e:
            assert "out of memory" in str(e), e
            log(n, "does not fit with gradient")
        y = c = h.colony = None
        torch.cuda.empty_cache()
    qs, res = d["cal"], {}
    t = time.time()
    b, tb, n = answer(h, qs)
    log(f"host alone: {sum(b)}/{len(qs)} | {n / (time.time() - t):.0f} tok/s")
    for beta in (.03, .06):
        h.colony = ProceduralColony(4096, seed=1, beta=beta)
        lg, t = [], time.time()
        v, tx, n = answer(h, qs, lg=lg)
        s = strength(lg)
        same = sum(p == q for p, q in zip(tb, tx))
        log(f"random colony, strength {beta}: right {sum(v)}/{len(qs)}, identical texts {same}, change of the layer input {s[0]:.3f}, switched off {s[1]:.2%} | {n / (time.time() - t):.0f} tok/s")
        res[str(beta)] = dict(right=sum(v), same=same, change=s[0], off=s[1])
    save("cost.json", res)


nm = lambda x: F.normalize(x.float(), dim=-1)


class Dream:
    """Reward on fixed traces: does the next block the host is heading to get closer to the right trace of this question?
    The colony only sees earlier states; references are read by the evaluator afterwards."""

    def __init__(self, h, d, n_fit=160):
        self.h, dev = h, "cuda"
        X, Y = [], []
        with torch.no_grad():
            for q in d["train"][:n_fit]:
                x = h.concepts([q["p"] + q["good"]], [len(q["p"])])[0, len(q["p"]) - 1:].float()
                k = torch.arange(0, len(q["good"]) - 8, 4, device=dev)
                X.append(x[k]), Y.append(torch.stack([x[a + 1:a + 9].mean(0) for a in k.tolist()]))
        X, Y = torch.cat(X), torch.cat(Y)
        self.my, self.mx = Y.mean(0), X.mean(0)
        self.E = torch.linalg.eigh((Y - self.my).T @ (Y - self.my))[1][:, -128:]
        Xc = X - self.mx
        self.W = torch.linalg.solve(Xc.T @ Xc + .03 * Xc.pow(2).sum(0).mean() * torch.eye(1536, device=dev), Xc.T @ ((Y - self.my) @ self.E))
        self.ref = {}

    def pred(self, x):
        return nm((x.float() - self.mx) @ self.W)

    def grid(self, n, a):
        return torch.arange(a, n - 8, 4, device="cuda")

    @torch.no_grad()
    def prepare(self, qs):
        """Host alone, once per question: where each block of its traces really is, and where it was heading."""
        c, self.h.colony = self.h.colony, None
        for q in qs:
            tr = [q["good"]] + ([q["bad"]] if "bad" in q else [])
            x = self.h.concepts([q["p"] + t for t in tr], [len(q["p"])] * len(tr))
            r = []
            for i, t in enumerate(tr):
                y, k = x[i, len(q["p"]) - 1:].float(), self.grid(len(t), q.get("lcp", 0))
                r.append(dict(k=k, Y=nm((torch.stack([y[a + 1:a + 9].mean(0) for a in k.tolist()]) - self.my) @ self.E), P=self.pred(y[k])))
            self.ref[id(q)] = r
        self.h.colony = c

    @staticmethod
    def near(P, Y):
        """Best block of a reference at a similar point of the way (within 20 %)."""
        a, b = torch.linspace(0, 1, len(P), device="cuda")[:, None], torch.linspace(0, 1, len(Y), device="cuda")[None]
        return (P @ Y.T).masked_fill((a - b).abs() > .2 + 1 / len(Y), -9).max(-1).values

    def part(self, r, i, P, other):
        if i == 0:
            return ((P * r[0]["Y"]).sum(-1) - self.near(P, other)).mean()
        return (self.near(P, r[0]["Y"]) - .5 * self.near(P, other) - .5 * (P * r[1]["Y"]).sum(-1)).mean()

    def half(self, q, other, i):
        """Gain of the colony on the right trace (i = 0) or on the wrong one (i = 1)."""
        r, n, o = self.ref[id(q)], len(q["p"]), self.ref[id(other)][0]["Y"]
        x = self.h.concepts([q["p"] + (q["good"], q["bad"])[i]], [n])[0]
        return self.part(r, i, self.pred(x[n - 1 + r[i]["k"]]), o) - self.part(r, i, r[i]["P"], o)

    def pair(self, q, other):
        return self.half(q, other, 0), self.half(q, other, 1)

    def keep(self, q):
        r, n = self.ref[id(q)][0], len(q["p"])
        return (1 - (self.pred(self.h.concepts([q["p"] + q["good"]], [n])[0, n - 1 + r["k"]]) * r["P"]).sum(-1)).mean()

    @torch.no_grad()
    def score(self, c, qs, keep):
        self.h.colony = c
        g, b = zip(*[self.pair(q, qs[(i + 7) % len(qs)]) for i, q in enumerate(qs)])
        g, b, k = torch.stack(g), torch.stack(b), torch.stack([self.keep(q) for q in keep])
        return dict(J=(g.mean() + b.mean() - KEEP * k.mean()).item(), right=g.mean().item(), wrong=b.mean().item(), drift=k.mean().item(),
                    better=((g + b) > 0).float().mean().item())


KEEP = 1.0


def live(dr, c, pairs, keep, rng, steps=4, lr=.05):
    """One life: the codes learn with the reward; each individual's credit is what the reward would lose without it."""
    dr.h.colony = c
    c.code = c.birth.clone().requires_grad_(True)
    opt, credit = torch.optim.Adam([c.code], lr=lr), torch.zeros(c.n, device="cuda")
    for _ in range(steps):
        c.amp = torch.ones(c.n, device="cuda", requires_grad=True)
        b, kb = rng.sample(pairs, 3), rng.sample(keep, 2)
        for i, q in enumerate(b):
            for j in (0, 1):
                (-dr.half(q, b[(i + 1) % 3], j) / 3).backward()
        for q in kb:
            (KEEP * dr.keep(q) / 2).backward()
        credit -= c.amp.grad
        opt.step(), opt.zero_grad()
        with torch.no_grad():
            c.code.clamp_(-1, 1)
    c.amp, c.code = None, c.code.detach()
    c._cache.clear()
    return credit


def phase_evolve(a):
    t0, d, h, rng = time.time(), load("data.json"), host(), random.Random(5)
    dr = Dream(h, d)
    tr, va, ke, kv = d["train"], d["val"][:28], d["keep"][:-16], d["keep"][-16:]
    dr.prepare(tr + va + ke + kv)
    log(f"dream ready {time.time() - t0:.0f}s | training pairs {len(tr)}, validation {len(va)}")
    fmt = lambda r: f"J {r['J']:+.4f} (on right {r['right']:+.4f}, on wrong {r['wrong']:+.4f}, drift {r['drift']:.4f}, questions improved {r['better']:.0%})"
    W, hist = [], []
    for w in range(a.worlds):
        c = ProceduralColony(a.individuals, seed=100 + w, beta=a.beta)
        r = dr.score(c, va, kv)
        W.append(dict(c=c, r=r, r0=r, st=c.state_dict(), cr=torch.zeros(c.n)))
        log(f"world {w} founder {fmt(r)} {time.time() - t0:.0f}s")

    def epoch(x, w, e):
        c, g = x["c"], torch.Generator().manual_seed(1000 * e + w)
        cr = live(dr, c, tr, ke, rng)
        old = {k: getattr(c, k).clone() for k in ("species", "birth", "code", "layer_r", "res_patch", "mlp_patch", "layer_w", "mlp_w")}
        info = c.reproduce(cr, g)
        r = dr.score(c, va, kv)
        ok = r["J"] > x["r"]["J"]
        if ok:
            x.update(r=r, st=c.state_dict())
        else:
            x["c"] = ProceduralColony.from_state(x["st"])
        x["cr"] = live(dr, x["c"], tr, ke, rng, steps=1) if e == a.epochs - 1 else cr
        hist.append(dict(world=w, epoch=e, ok=ok, **r))
        log(f"  world {w} epoch {e} {'kept   ' if ok else 'dropped'} {fmt(r)} bridges {info['bridges']} {time.time() - t0:.0f}s")

    for e in range(a.epochs):
        for w, x in enumerate(W):
            epoch(x, w, e)
    W.sort(key=lambda x: -x["r"]["J"])
    top = [(ProceduralColony.from_state(x["st"]), x["cr"]) for x in W[:2]]
    c = ProceduralColony.recombine(top, seed=77)
    x = dict(c=c, r=dr.score(c, va, kv), st=c.state_dict(), cr=None)
    x["r0"] = x["r"]
    log(f"child of the two best {fmt(x['r'])}")
    for e in range(2):
        epoch(x, 9, 10 + e)
    W.append(x)
    best = max(W, key=lambda x: x["r"]["J"])
    # fresh questions: the 36 validation pairs nobody selected with
    fr = d["val"][28:]
    dr.prepare(fr)
    rnd = ProceduralColony(a.individuals, seed=999, beta=a.beta)
    res = dict(evolved=dr.score(ProceduralColony.from_state(best["st"]), fr, kv), random=dr.score(rnd, fr, kv), hist=hist)
    torch.save(dict(best=best["st"], random=rnd.state_dict(), worlds=[x["st"] for x in W]), OUT / "colonies.pt")
    save("evolve.json", res)
    log("unseen questions | evolved", fmt(res["evolved"])), log("unseen questions | random ", fmt(res["random"]), f"{time.time() - t0:.0f}s")


def phase_test(a):
    """Eight sampled answers per unseen failure and arm; the host gets a second set of eight, to know what luck alone gives."""
    t0, d, h = time.time(), load("data.json"), host()
    Z = torch.load(OUT / "colonies.pt", weights_only=False)
    res = json.loads((OUT / "test.json").read_text()) if (OUT / "test.json").exists() else {}
    qs = d["test"]
    cals = qs[:24]
    arms = dict(host=None, evolved=Z["best"], random=Z["random"], host_again=None)
    want = None
    for name, st in arms.items():
        if name in res:
            continue
        h.colony = None if st is None else ProceduralColony.from_state(st)
        r = {}
        if st is not None:                         # same real change of the layers for both colonies
            for _ in range(3):
                lg = []
                h.colony.fast = False
                answer(h, cals, mx=64, lg=lg)
                v = strength(lg)
                want = want or res.get("evolved", {}).get("change") or v[0]
                if abs(v[0] / want - 1) < .03:
                    break
                h.colony.beta *= want / v[0]
            h.colony.fast = True
            r.update(change=v[0], off=v[1], beta=h.colony.beta)
        g, v, tx = torch.Generator("cuda").manual_seed({"host": 1, "evolved": 2, "random": 3, "host_again": 4}[name]), [], []
        for _ in range(a.draws // 4):
            ok, t, _n = answer(h, [q for q in qs for _ in range(4)], tau=.75, gen=g, batch=64)
            v.append(torch.tensor(ok).view(len(qs), 4))
        r["wins"] = torch.cat(v, 1).tolist()
        ok, t, n = answer(h, d["right"])
        r.update(right=ok, tokens=n / len(ok))
        res[name] = r
        save("test.json", res)
        w = torch.tensor(r["wins"])
        log(f"{name:11s} wins {int(w.sum())}/{w.numel()} | questions reached {int((w.sum(1) > 0).sum())}/{len(qs)} | right ones kept {sum(ok)}/{len(ok)} | " + str({k: round(r[k], 4) for k in ("change", "off", "beta") if k in r}) + f" {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("data", "cost", "evolve", "test"))
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--individuals", type=int, default=4096)
    ap.add_argument("--beta", type=float, default=.06)
    ap.add_argument("--draws", type=int, default=8)
    a = ap.parse_args()
    globals()["phase_" + a.phase](a)
