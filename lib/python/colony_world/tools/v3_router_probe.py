#!/usr/bin/env python3
"""Diagnostic: how good could the MoLE router be? Hand-adjusted routers on a full outcome table.

Nothing here is a training method. Correctness labels are used only to measure ceilings and to tune
diagnostic routers on one question set (the selector pool, never used by the MoLE) and test them on another
(the fresh set). If a diagnostic router works, the next step is to find how training can reach it.

phase fit (CPU): the proposal of SPEC-MOLE-COLONIA-SELECTORA.md 8.3. The router head (and only the head) is refit as a
  ridge regression of each expert's gain (ok_k - ok_host, from the verifier) on the router's frozen hidden layer, over
  the MoLE's training questions (`--set train` table); ridge strength and null margin are chosen on the pool table
  (questions the experts never saw); the fresh table is only reported. The fitted head is written into the same
  `ConceptGatedRouter` (expert rows = scaled predicted gain, null row = scaled margin) so that the unchanged serving
  rule `p_null < tau_null` reproduces "route to argmax gain if it beats the margin"; agreement is checked and printed.
  Output: a bundle whose experts are the source bundle's (referenced, not copied) and whose router.pt has the new head.

phase table (GPU), per question set:
  host_a, host_b  host greedy twice (null answer, noise floor)
  e0..e3          each expert of the bundle greedy from token 0 on every question (what routing would give)
  moe             the bundle live, with the router input X and logits captured by a forward hook
phase analyze (CPU): oracles, threshold sweep, per-expert logit biases, steering of the router input along
  a direction, and linear probes on the router's own hidden layer; tuned on pool, tested on fresh.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def phase_table(args, out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import NullExpertMoEBundle, NullExpertMoEEngine
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.tools import v3_mole_colony_select as sel
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.tools.v3_train_concept_mole import _resolve_eos_id
    from colony_world.v3.concept_mole import ConceptGatedRouter
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    fe.RUNS = runs
    if args.set == "fresh":
        qs = fe.build_fresh(args.limit)
    elif args.set == "pool":
        qs = sel._pool(runs, args.limit)
    else:                              # the MoLE's own training questions (as the delivered harvest)
        from colony_world.tools import v3_mole_from_colony as vfc
        qs = vfc._pool(args.limit)
    rec = out / (f"table_{args.set}" + ("_smoke" if args.limit else ""))
    rec.mkdir(parents=True, exist_ok=True)
    b = NullExpertMoEBundle.load(args.bundle)
    cap: List[Any] = []
    b._cached_mole_router = ConceptGatedRouter.from_export_state(b.router)
    b._cached_mole_router.register_forward_hook(lambda m, i, o: cap.append((i[0].detach().half().cpu(), o[0].detach().float().cpu())))
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = _resolve_eos_id(tok)
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
                           enable_prefix_caching=True, enable_lora=True, max_loras=4, max_lora_rank=16)
    moe = NullExpertMoEEngine(eng, b, device="cuda")
    lr = {k: LoRARequest(f"probe_c{k}", 11 + k, str(p)) for k, p in b.expert_paths.items()}
    moe._lora_reqs = dict(lr)
    E = b.num_experts
    t0 = time.time()
    try:
        eng.acquire()
        for d, items in qs.items():
            f = rec / f"{d}.pt"
            if f.exists():
                continue
            prompts, golds, ver = [x["prompt"] for x in items], [x["answer"] for x in items], str(items[0]["verifier"])
            mts = [int(x["max_new_tokens"]) for x in items]
            enc = [moe._encode_text_prompt(p, max_prompt_len=MAX_MODEL_LEN - m - 32) for p, m in zip(prompts, mts)]
            n = len(items)

            def plain(loras):
                eng.disable_concept_tap()
                o = eng.generate_routed(enc, [(None, 0.0)] * n, n=1, temperature=0.0, max_tokens=mts, eos_id=eos, lora_requests=loras)
                return [bool(x) for x in verify_answers_batch([x[0][2] for x in o], golds, ver)]

            ok: Dict[str, List[bool]] = {"host_a": plain(None)}
            eng.enable_concept_tap(b.tap_layers, chunk_size=b.chunk_size, capture_prompt_end=True)
            cap.clear()
            o, tel = moe.generate_chat_moe(prompts, max_tokens=mts, eos_id=eos)
            ok["moe"] = [bool(x) for x in verify_answers_batch([x[2] for x in o], golds, ver)]
            X, logits = torch.cat([c[0] for c in cap]), torch.cat([c[1] for c in cap])
            assert len(X) == n, (len(X), n)
            for k in range(E):
                ok[f"e{k}"] = plain([lr[k]] * n)
            ok["host_b"] = plain(None)
            torch.save(dict(ids=[str(x.get("id", "")) for x in items], ok=ok, X=X, logits=logits,
                            routed=[bool(x) for x in tel["routed_mask"]], k=[int(x) for x in tel["k_star"]]), f)
            print(f"[{d}] n={n} " + " ".join(f"{a}={sum(v)}" for a, v in ok.items()) + f" routed={sum(tel['routed_mask'])} | {time.time() - t0:.0f}s", flush=True)
    finally:
        eng.release()


# ---------------------------------------------------------------- analyze (CPU)

def _load(out: Path, s: str) -> Dict[str, Any]:
    ds = [torch.load(f, weights_only=False) for f in sorted((out / f"table_{s}").glob("*.pt"))]
    doms = [f.stem for f in sorted((out / f"table_{s}").glob("*.pt"))]
    cat = lambda key: torch.tensor([x for d in ds for x in d["ok"][key]])
    E = sum(1 for key in ds[0]["ok"] if key.startswith("e"))
    return dict(doms=[dm for dm, d in zip(doms, ds) for _ in d["ids"]], host=cat("host_a"), host_b=cat("host_b"), moe=cat("moe"),
                ex=torch.stack([cat(f"e{k}") for k in range(E)], 1), X=torch.cat([d["X"] for d in ds]).float(),
                logits=torch.cat([d["logits"] for d in ds]), routed=torch.tensor([x for d in ds for x in d["routed"]]),
                k=torch.tensor([x for d in ds for x in d["k"]]))


def phase_analyze(args, out: Path) -> None:
    from colony_serving import NullExpertMoEBundle
    from colony_world.v3.concept_mole import ConceptGatedRouter

    b = NullExpertMoEBundle.load(args.bundle)
    R = ConceptGatedRouter.from_export_state(b.router).eval()
    tau0 = float(b.router.get("tau_null", 0.5))
    tev = max(0.05, float(b.router.get("eval_temperature", 1.0)))   # as served
    torch.set_grad_enabled(False)
    T = {s: _load(out, s + ("_smoke" if args.limit else "")) for s in ("pool", "fresh")}
    for t in T.values():
        t["real"] = torch.tensor([d != "C" for d in t["doms"]])

    def _net2(t, route, k):
        got = torch.where(route, t["ex"].gather(1, k.view(-1, 1)).squeeze(1), t["host"])
        r, c = t["real"], ~t["real"]
        g, l = int((got & ~t["host"] & r).sum()), int((~got & t["host"] & r).sum())
        return dict(gain=g, loss=l, net=g - l, routed=int((route & r).sum()), C_loss=int((~got & t["host"] & c).sum()))

    with torch.no_grad():
        for t in T.values():
            logits, _ = R(t["X"])
            t["L"] = logits
            # the router's own hidden layer (input of the head), for probes and steering
            xn = ((t["X"] - R.feat_mu) / R.feat_sd).clamp(-6, 6)
            parts, off = [], 0
            for li in range(R.n_layers):
                parts.append(R.layer_encoders[li](xn[:, off:off + R.in_per_layer]))
                off += R.in_per_layer
            if R.n_flags:
                parts.append(xn[:, off:off + R.n_flags])
            t["H"] = R.head_norm(torch.cat(parts, -1))
    lines: List[str] = []
    P = lambda s: (print(s, flush=True), lines.append(s))
    fmt = lambda r: f"+{r['gain']}/-{r['loss']} net {r['net']:+d} routed {r['routed']} C_loss {r['C_loss']}"
    for s, t in T.items():
        P(f"== {s}: n={len(t['host'])} (real {int(t['real'].sum())})  host_b vs host_a: "
          f"+{int((t['host_b'] & ~t['host'] & t['real']).sum())}/-{int((~t['host_b'] & t['host'] & t['real']).sum())}")
        p = torch.softmax(t["L"] / tev, -1)
        ks = p[:, 1:].argmax(1)
        P(f"  check: replayed router == live routing on {int(((p[:, 0] < tau0) == t['routed']).float().mean() * 100)}% ; "
          f"live MoLE vs host: +{int((t['moe'] & ~t['host'] & t['real']).sum())}/-{int((~t['moe'] & t['host'] & t['real']).sum())}")
        P(f"  delivered router (tau {tau0}): {fmt(_net2(t, p[:, 0] < tau0, ks))}")
        best_k = (t["ex"].float() - t["host"].float().unsqueeze(1)).argmax(1)
        help_k = t["ex"].gather(1, ks.view(-1, 1)).squeeze(1) & ~t["host"]
        P(f"  oracle gate, router's expert: {fmt(_net2(t, help_k, ks))}")
        anyx = t["ex"].any(1) & ~t["host"]
        P(f"  oracle gate + oracle expert: {fmt(_net2(t, anyx, t['ex'].float().argmax(1)))}")
        P("  per expert always on: " + " | ".join(f"e{k} {fmt(_net2(t, torch.ones_like(t['host']), torch.full_like(ks, k)))}" for k in range(t['ex'].shape[1])))

    # ---- diagnostic routers tuned on pool, tested on fresh
    pool, fresh = T["pool"], T["fresh"]
    E = pool["ex"].shape[1]

    def decide(t, bias, tau, steer=None, alpha=0.0):
        H = t["H"] if steer is None else t["H"] + alpha * steer
        L = R.head(H) + bias
        p = torch.softmax(L / tev, -1)
        return p[:, 0] < tau, p[:, 1:].argmax(1)

    zero = torch.zeros(E + 1)
    P("\n== threshold sweep (tune on pool -> fresh)")
    best = None
    for tau in [x / 100 for x in range(5, 100, 5)]:
        rp = _net2(pool, *decide(pool, zero, tau))
        rf = _net2(fresh, *decide(fresh, zero, tau))
        P(f"  tau {tau:.2f}: pool {fmt(rp)} || fresh {fmt(rf)}")
        if rp["C_loss"] == 0 and (best is None or rp["net"] > best[0]):
            best = (rp["net"], tau)
    P(f"  -> best tau on pool {best[1]:.2f}: fresh {fmt(_net2(fresh, *decide(fresh, zero, best[1])))}")

    P("\n== per-expert logit bias, coordinate search on pool")
    bias, tau = zero.clone(), tau0
    cur = _net2(pool, *decide(pool, bias, tau))["net"]
    for _ in range(4):
        for j in range(E + 1):
            for v in [x / 2 for x in range(-8, 9)]:
                bb = bias.clone()
                bb[j] = v
                r = _net2(pool, *decide(pool, bb, tau))
                if r["C_loss"] == 0 and r["net"] > cur:
                    cur, bias = r["net"], bb
    P(f"  bias {[round(float(x), 1) for x in bias]}: pool {fmt(_net2(pool, *decide(pool, bias, tau)))} || fresh {fmt(_net2(fresh, *decide(fresh, bias, tau)))}")

    P("\n== steering the router's hidden layer along mean(H | expert k* helps) - mean(H | it hurts), pool")
    p = torch.softmax(pool["L"] / tev, -1)
    ks = p[:, 1:].argmax(1)
    ek = pool["ex"].gather(1, ks.view(-1, 1)).squeeze(1)
    helps, hurts = ek & ~pool["host"] & pool["real"], ~ek & pool["host"] & pool["real"]
    v = pool["H"][helps].mean(0) - pool["H"][hurts].mean(0)
    v = v / v.norm()
    for a in [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]:
        P(f"  alpha {a:+.1f}: pool {fmt(_net2(pool, *decide(pool, zero, tau0, v, a)))} || fresh {fmt(_net2(fresh, *decide(fresh, zero, tau0, v, a)))}")

    P("\n== linear probe on the router's hidden layer: predicted gain per expert (ok_k - ok_host), route to the best if > m")
    Y = (pool["ex"].float() - pool["host"].float().unsqueeze(1))[pool["real"]]
    Hp = pool["H"][pool["real"]]
    A = torch.cat([Hp, torch.ones(len(Hp), 1)], 1)
    for lam in [1.0, 10.0, 100.0]:
        W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]), A.T @ Y)

        def probe(t, m):
            g = torch.cat([t["H"], torch.ones(len(t["H"]), 1)], 1) @ W
            return g.max(1).values > m, g.argmax(1)
        bm = max(((m, _net2(pool, *probe(pool, m))) for m in [x / 100 for x in range(-30, 60, 2)]),
                 key=lambda z: z[1]["net"] - 1000 * z[1]["C_loss"])
        P(f"  lam {lam:g}, margin {bm[0]:.2f}: pool {fmt(bm[1])} || fresh {fmt(_net2(fresh, *probe(fresh, bm[0])))}")
    (out / ("analyze_smoke.txt" if args.limit else "analyze.txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _hidden(R, X: torch.Tensor) -> torch.Tensor:
    xn = ((X - R.feat_mu) / R.feat_sd).clamp(-6, 6)
    parts, off = [], 0
    for li in range(R.n_layers):
        parts.append(R.layer_encoders[li](xn[:, off:off + R.in_per_layer]))
        off += R.in_per_layer
    if R.n_flags:
        parts.append(xn[:, off:off + R.n_flags])
    return R.head_norm(torch.cat(parts, -1))


def phase_fit(args, out: Path) -> None:
    import copy
    import os
    from colony_serving import NullExpertMoEBundle
    from colony_world.v3.concept_mole import ConceptGatedRouter
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p

    torch.set_grad_enabled(False)
    b = NullExpertMoEBundle.load(args.bundle)
    R = ConceptGatedRouter.from_export_state(b.router).eval()
    tau0 = float(b.router.get("tau_null", 0.5))
    tev = max(0.05, float(b.router.get("eval_temperature", 1.0)))
    sfx = "_smoke" if args.limit else ""
    T = {s: _load(out, s + sfx) for s in ("train", "pool", "fresh")}
    for t in T.values():
        t["real"] = torch.tensor([d != "C" for d in t["doms"]])
        t["H"] = _hidden(R, t["X"])
        t["H1"] = torch.cat([t["H"], torch.ones(len(t["H"]), 1)], 1)
    E = T["train"]["ex"].shape[1]

    def answers(t, route, k):
        return torch.where(route, t["ex"].gather(1, k.view(-1, 1)).squeeze(1), t["host"])

    def score(t, route, k):
        got = answers(t, route, k)
        r, c = t["real"], ~t["real"]
        g, l = int((got & ~t["host"] & r).sum()), int((~got & t["host"] & r).sum())
        return dict(gain=g, loss=l, net=g - l, routed=int((route & r).sum()), C_loss=int((~got & t["host"] & c).sum()))

    fmt = lambda r: f"+{r['gain']}/-{r['loss']} net {r['net']:+d} routed {r['routed']} C_loss {r['C_loss']}"
    lines: List[str] = []
    P = lambda s: (print(s, flush=True), lines.append(s))
    tr = T["train"]
    P(f"train table: n={len(tr['host'])} (real {int(tr['real'].sum())}); pool n={len(T['pool']['host'])}; fresh n={len(T['fresh']['host'])}")
    Y = tr["ex"].float() - tr["host"].float().unsqueeze(1)
    P("train mean gain per expert: " + " ".join(f"e{k} {float(Y[tr['real'], k].mean()):+.4f}" for k in range(E)))
    A = tr["H1"]
    best = None
    for lam in [1.0, 10.0, 100.0, 1000.0, 10000.0]:
        W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]), A.T @ Y)
        gp = T["pool"]["H1"] @ W
        cands = []
        for m in [x / 200 for x in range(-60, 121)]:
            r = score(T["pool"], gp.max(1).values > m, gp.argmax(1))
            if r["C_loss"] == 0:
                cands.append((r["net"], m, r))
        net_p, m, rp = max(cands, key=lambda z: (z[0], z[1]))
        gf = T["fresh"]["H1"] @ W
        rf = score(T["fresh"], gf.max(1).values > m, gf.argmax(1))
        P(f"  lam {lam:g}: margin {m:+.3f} | pool {fmt(rp)} || fresh (report only) {fmt(rf)}")
        if best is None or net_p > best[0]:
            best = (net_p, lam, m, W)
    _, lam, m, W = best
    P(f"chosen on pool: lam {lam:g}, margin {m:+.3f}")

    # write the fit into the unchanged head: expert rows = s * gain, null row = s * margin
    s_ = float(args.head_scale)
    R2 = copy.deepcopy(R)
    R2.head.weight.zero_()
    R2.head.bias.zero_()
    R2.head.weight[1:] = s_ * W[:-1].T
    R2.head.bias[1:] = s_ * W[-1]
    R2.head.bias[0] = s_ * m
    for name, t in T.items():
        g = t["H1"] @ W
        want_r, want_k = g.max(1).values > m, g.argmax(1)
        p = torch.softmax(R2.head(t["H"]) / tev, -1)
        got_r, got_k = p[:, 0] < tau0, p[:, 1:].argmax(1)
        agree = float(((got_r == want_r) & (~want_r | (got_k == want_k))).float().mean())
        P(f"  serving-rule check [{name}]: agrees with the regression on {agree * 100:.2f}% | serving rule {fmt(score(t, got_r, got_k))}")
        if name == "fresh":
            assert agree > 0.99, "serving rule does not reproduce the fitted decisions"
            dl = torch.softmax(R.head(t["H"]) / tev, -1)
            old = answers(t, dl[:, 0] < tau0, dl[:, 1:].argmax(1))
            new = answers(t, got_r, got_k)
            r_ = t["real"]
            gg, ll = int((new & ~old & r_).sum()), int((~new & old & r_).sum())
            P(f"  fresh offline: new head vs delivered head +{gg}/-{ll} net {gg - ll:+d} p={mcnemar_p(gg, ll):.4f}")
            doms = sorted(set(t["doms"]) - {"C"})
            dm = lambda d: torch.tensor([q == d for q in t["doms"]])
            P("  fresh per domain vs host: " + " ".join(f"{d}:{int((new & ~t['host'] & dm(d)).sum()) - int((~new & t['host'] & dm(d)).sum()):+d}" for d in doms))
            P("  fresh expert use (routed): " + str(torch.bincount(got_k[got_r & r_], minlength=E).tolist()))

    # export: same manifest, experts referenced from the source bundle, router.pt with the new head
    dst = out / ("head_s44_smoke" if args.limit else "head_s44") / "concept_mole.moe_colony"
    dst.mkdir(parents=True, exist_ok=True)
    man = copy.deepcopy(b.manifest)
    for e in man["experts"]:
        e["rel_path"] = os.path.relpath(b.root / e["rel_path"], dst).replace("\\", "/")
    man["bundle_id"] = man["bundle_id"] + "_gainhead"
    man.setdefault("metrics", {})["gain_head"] = dict(source=str(b.root), lam=lam, margin=m, head_scale=s_, train_n=len(tr["host"]))
    (dst / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    state = copy.deepcopy(b.router)
    state["state_dict"] = {k: v.detach().cpu() for k, v in R2.state_dict().items()}
    torch.save(state, dst / "router.pt")
    chk = NullExpertMoEBundle.load(dst)
    assert all(p.exists() for p in chk.expert_paths.values()), chk.expert_paths
    P(f"exported {dst}")
    (dst.parent / "fit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["table", "analyze", "fit"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--set", choices=["pool", "fresh", "train"], default="fresh")
    ap.add_argument("--bundle", default=None, help="default runs/v3-mole-keep/base_s44 (the selector's experts)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--head-scale", type=float, default=200.0, help="fit: logit scale so that softmax + tau reproduce the hard rule")
    args = ap.parse_args()
    args.bundle = args.bundle or str(Path(args.runs_dir) / "v3-mole-keep" / "base_s44" / "concept_mole.moe_colony")
    out = Path(args.runs_dir) / "v3-router-probe"
    out.mkdir(parents=True, exist_ok=True)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
