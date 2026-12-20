#!/usr/bin/env python3
"""The delivered Concept-Gated Null-Expert MoLE, plus a cost for breaking what the host already gets right.

Why: on 4,391 fresh questions the delivered MoLE rescues ~170 and breaks ~125 answers, almost all of them on questions
where the router opened an expert and the host answers correctly on both passes. In the delivered design the experts
learn only from the 1,528 RESCUED pairs; the 1,358 PASSING+C questions (the host's own correct trace) only push the
router towards the null expert. When the router opens on one of them, its expert was never told not to break it.

The one change: once per RESCUED step, one PASSING+C question is drawn. The router routes it as usual (top-1
straight-through); the chosen expert reads the host's own correct trace; the cost is

    lam_nll * (1 - g_0) * relu( sum_t w_t * (nll_expert_t - nll_host_t) / n )

so the expert pays when the correct trace becomes less likely than for the frozen host, and the router pays for
opening exactly where its expert does harm (opening where it does no harm costs nothing). `w_t` is the concept
distance (1 - cosine, beats of 6 tokens, the router's tap layers) between the expert and the frozen host on that same
trace, mean 1 per trace: the cost concentrates where the concepts drift away from the host's correct trace. The weight
`lam_nll` is the delivered one (0.60, the weight the delivered loss gives the correct trace of a rescue): nothing new
to tune. Prompts, domains and labels are never used.

How it plugs in (the delivered `phase_train_mole` runs unmodified): the trainer's `_seq_suffix_logprob_and_nll` is
replaced by a function that, on the call for the correct trace of each RESCUED pair, first runs one such step (its own
gate, its own backward) and then delegates to the delivered function. The gradients add to the same accumulators and
are averaged by the delivered optimiser steps. The router instance is captured by wrapping its class.

Phases: `prep` (frozen-host references of the PASSING+C traces), `check`, `train --arm base|keep --seed`, `eval`
(fresh questions, via `v3_mole_distance.phase_eval`), `report`. Run on the committed trainer (6d0aa97).
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import shutil
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.tools import v3_train_concept_mole as mole
from colony_world.tools.v3_e3_scaled_consolidation import _seq_suffix_logprob_and_nll, _unwrap_backbone_and_head

MODEL, MAX_LEN, CHUNK = "Qwen/Qwen2.5-1.5B-Instruct", 1152, mole.CHUNK_SIZE
LAM_NLL = 0.60   # the delivered default of --lam-nll; checked against the trainer's source in `train`


def token_nll(model, prompt_ids, resp_ids, device, chunk_size=256):
    """Per-token NLL of the whole response (the delivered computation, one value per token)."""
    from torch.utils.checkpoint import checkpoint
    p_len = len(prompt_ids)
    full = (prompt_ids + resp_ids)[:MAX_LEN]
    inp = torch.tensor([full], device=device)
    backbone, head = _unwrap_backbone_and_head(model)
    h = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1]
    tgt = inp[0, p_len:]

    def part(hc, tc):
        return F.cross_entropy(head(hc).float(), tc, reduction="none")

    out = []
    for s in range(0, len(tgt), chunk_size):
        a = h[s:s + chunk_size], tgt[s:s + chunk_size]
        out.append(checkpoint(part, *a, use_reentrant=False) if torch.is_grad_enabled() and h.requires_grad else part(*a))
    return torch.cat(out)


class Taps:
    """Captures the tap layers' outputs on the response tokens, pooled into beats of 6 tokens."""

    def __init__(self, model, tap_layers):
        self.on, self.p_len, self.got = False, 0, {}
        layers = model.model.layers if hasattr(model, "model") else model.base_model.model.model.layers
        for li in tap_layers:
            layers[li].register_forward_hook(self._hook(li))

    def _hook(self, li):
        def f(m, i, o):
            if self.on:
                x = (o[0] if isinstance(o, tuple) else o)[0, self.p_len:].detach().float()
                self.got[li] = torch.stack([c.mean(0) for c in x.split(CHUNK)])
        return f

    def run(self, fn, p_len):
        self.on, self.p_len, self.got = True, p_len, {}
        try:
            return fn()
        finally:
            self.on = False


def distance_weights(beats: Dict[int, torch.Tensor], ref: Dict[int, torch.Tensor], n: int) -> torch.Tensor:
    d = torch.stack([1 - F.cosine_similarity(beats[li], ref[li].to(beats[li]), dim=-1) for li in ref]).mean(0)
    w = d.clamp_min(0).repeat_interleave(CHUNK)[:n]
    return w / w.mean() if float(w.mean()) > 1e-12 else torch.ones_like(w)


def load_passing(args):
    e3 = torch.load(args.e3, map_location="cpu", weights_only=False)["sft_anchors"]
    ds = torch.load(args.data, map_location="cpu", weights_only=False)
    if [str(x.get("domain", "?")) for x in e3] != ds["passing_doms"] or len(e3) != len(ds["x_pass"]):
        raise SystemExit("PASSING+C traces do not line up with the training data")
    return e3, ds


# ---------------------------------------------------------------- phases
def phase_prep(args, out: Path) -> None:
    from transformers import AutoModelForCausalLM
    items, ds = load_passing(args)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    taps, t0 = Taps(model, ds["tap_layers"]), time.time()
    nll, beats = [], []
    with torch.no_grad():
        for ex in items:
            v = taps.run(lambda: token_nll(model, ex["prompt_ids"], ex["chosen_ids"], torch.device("cuda")), len(ex["prompt_ids"]))
            nll.append(v.cpu())
            beats.append({li: b.half().cpu() for li, b in taps.got.items()})
    n = [len(x) for x in nll]
    print(f"{len(items)} PASSING+C traces in {time.time() - t0:.0f}s | tokens median {st.median(n):.0f} max {max(n)} | "
          f"host NLL per token {st.mean(float(x.mean()) for x in nll):.3f}")
    torch.save(dict(nll=nll, beats=beats), out / "keep_ref.pt")


class Keep:
    """The added step: one PASSING+C question per RESCUED step."""

    def __init__(self, items, x_pass, ref, seed, tap_layers):
        self.items, self.x_pass, self.ref, self.tap_layers = items, x_pass, ref, tap_layers
        self.rng = random.Random(10_000 + seed)      # own stream: the delivered shuffles are untouched
        self.router, self.taps = None, None
        self.log: List[Dict[str, float]] = []

    def step(self, model, device):
        if self.taps is None:
            self.taps = Taps(model, self.tap_layers)
        j = self.rng.randrange(len(self.items))
        ex = self.items[j]
        logits, probs = self.router(self.x_pass[j].float().to(device), temperature=1.0)
        p_cond = probs[1:] / probs[1:].sum().clamp(min=1e-6)
        k = int(p_cond.argmax().item())
        g = torch.zeros_like(p_cond)
        g[k] = 1.0
        g = g + (p_cond - p_cond.detach())
        with mole.active_mole_gates(g):
            nll = self.taps.run(lambda: token_nll(model, ex["prompt_ids"], ex["chosen_ids"], device), len(ex["prompt_ids"]))
            ref_nll = self.ref["nll"][j].to(device)
            w = distance_weights(self.taps.got, self.ref["beats"][j], len(nll))
            drop = ((nll - ref_nll) * w).mean()
            open_ = 1 - probs[0]
            loss = LAM_NLL * open_ * F.relu(drop)
            if float(drop) > 0:
                loss.backward()
        self.log.append(dict(c=float(ex.get("domain") == "C"), open=float(open_), drop=float(drop), k=k, n=len(nll)))
        if len(self.log) % 300 == 0:
            s = self.log[-300:]
            nc = [x for x in s if not x["c"]]
            print(f"      [keep] last 300: open(1-g0) non-C {st.mean(x['open'] for x in nc):.2f} C "
                  f"{st.mean([x['open'] for x in s if x['c']] or [0]):.2f} | drop per token mean {st.mean(x['drop'] for x in nc):+.4f} "
                  f"harmful {sum(x['drop'] > 0 for x in nc)}/{len(nc)} | experts {[sum(x['k'] == e for x in s) for e in range(4)]}", flush=True)


def hook_in(keep: Keep, chosen_keys) -> Dict[str, int]:
    calls = dict(keep=0, plain=0)
    base_router = mole.ConceptGatedRouter

    class Captured(base_router):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            keep.router = self

    def fn(model, prompt_ids, resp_ids, device, **kw):
        if torch.is_grad_enabled() and model.training and (tuple(prompt_ids), tuple(resp_ids)) in chosen_keys:
            keep.step(model, device)
            calls["keep"] += 1
        else:
            calls["plain"] += 1
        return _seq_suffix_logprob_and_nll(model, prompt_ids, resp_ids, device, **kw)

    mole.ConceptGatedRouter = Captured
    mole._seq_suffix_logprob_and_nll = fn
    return calls


def phase_check(args, out: Path) -> None:
    """Expert switched off (B=0) = frozen host on the stored references; with a random expert, gradients reach the
    expert and the router's null gate, and the drop is positive."""
    from transformers import AutoModelForCausalLM
    items, ds = load_passing(args)
    ref = torch.load(out / "keep_ref.pt", weights_only=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    for init in (0.0, 1e-2):
        wr, _ = mole.attach_concept_mole(model, num_experts=4, lora_r=16, lora_alpha=32, lora_dropout=0.0, init_b_std=init) if init == 0.0 else (wr, None)
        if init:
            for w in wr.values():
                for b in w.lora_B:
                    torch.nn.init.normal_(b, std=init)
        router = mole.ConceptGatedRouter(d_model=int(ds["d_model"]), num_experts=4, n_layers=len(ds["tap_layers"]), n_flags=2,
                                         d_hidden=64, dropout=0.0, tau_null=0.5).to("cuda")
        X = ds["x_pass"].float()
        router.set_norm_stats(X.mean(0), X.std(0).clamp(min=1e-4))
        keep = Keep(items, ds["x_pass"], ref, 0, ds["tap_layers"])
        keep.router = router
        probe = list(wr.values())[40]
        for j in (0, 300, 700, 1200):
            keep.rng = random.Random()
            keep.rng.randrange = lambda n, j=j: j
            model.zero_grad(set_to_none=True)
            router.zero_grad(set_to_none=True)
            keep.step(model, torch.device("cuda"))
            x = keep.log[-1]
            gB = sum(float(b.grad.norm()) for b in probe.lora_B if b.grad is not None)
            gR = sum(float(p.grad.norm()) for p in router.parameters() if p.grad is not None)
            print(f"init {init:g} | item {j} ({items[j]['domain']}, {x['n']} tokens) drop/token {x['drop']:+.5f} open {x['open']:.2f} "
                  f"expert {x['k']} | grad expert {gB:.2e} router {gR:.2e}")


def phase_train(args, out: Path) -> None:
    src = inspect.getsource(mole)
    if "bal_bias_gamma" in src:
        raise SystemExit("this is not the delivered trainer (6d0aa97); run from a clean copy")
    if '"--lam-nll", type=float, default=0.60' not in src:
        raise SystemExit("delivered --lam-nll is not 0.60")
    run = out / f"{args.arm}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.data, run / "mole_train_data.pt")
    calls, keep = None, None
    if args.arm == "keep":
        items, ds = load_passing(args)
        keep = Keep(items, ds["x_pass"], torch.load(out / "keep_ref.pt", weights_only=False), args.seed, ds["tap_layers"])
        calls = hook_in(keep, {(tuple(p["prompt_ids"]), tuple(p["chosen_ids"])) for p in ds["dpo_pairs"]})
    torch.manual_seed(args.seed)      # same starting point for both arms of a seed
    sys.argv = ["v3_train_concept_mole", "--phase", "train_mole", "--out-dir", str(run), "--seed", str(args.seed)]
    mole.main()
    print(f"[{run.name}] trained; calls {calls}", flush=True)
    if keep is not None:
        (run / "keep_log.json").write_text(json.dumps(keep.log), encoding="utf-8")
    (run / "mole_train_data.pt").unlink()


def phase_eval(args, out: Path) -> None:
    from colony_world.tools import v3_mole_distance as vd
    vd.phase_eval(args, out)


def phase_report(args, out: Path) -> None:
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    recs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "records").glob("*.json"))}
    arms = list(next(iter(recs.values()))["arms"])
    real = [d for d in recs if d != "C"]
    print(f"{'':18s}{'n':>6s}" + "".join(f"{a:>10s}" for a in arms))
    for d, r in recs.items():
        print(f"{d:18s}{len(r['ids']):6d}" + "".join(f"{sum(r['arms'][a]['ok']):10d}" for a in arms))

    def pair(a, b, doms, mask=None):
        g = l = 0
        for d in doms:
            A = recs[d]["arms"]
            for i, (x, y) in enumerate(zip(A[a]["ok"], A[b]["ok"])):
                if mask and not mask(A, i):
                    continue
                g += y and not x
                l += x and not y
        return f"+{g}/-{l} net {g - l:+d} p={mcnemar_p(g, l):.3f}"

    for a in arms[1:]:
        print(f"{a:10s} vs host: {pair('base_a', a, real)} | C {pair('base_a', a, ['C'])}")
        if "routed" in recs[real[0]]["arms"][a]:
            print(f"           routed only: {pair('base_a', a, real, lambda A, i, a=a: A[a]['routed'][i])} | routed per domain "
                  + " ".join(f"{d}:{sum(recs[d]['arms'][a]['routed'])}" for d in recs))
    for s in sorted({a.split("_s")[1] for a in arms if "_s" in a}):
        if {f"base_s{s}", f"keep_s{s}"} <= set(arms):
            print(f"seed {s}: keep vs delivered {pair(f'base_s{s}', f'keep_s{s}', real)} | "
                  + " ".join(f"{d}:{sum(recs[d]['arms'][f'keep_s{s}']['ok']) - sum(recs[d]['arms'][f'base_s{s}']['ok']):+d}" for d in real))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["prep", "check", "train", "eval", "report"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--arm", choices=["base", "keep"], default="keep")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--limit", type=int, default=0, help="eval: first N questions per domain")
    ap.add_argument("--bundles", nargs="+", default=[], help="eval: name=path, names base_s43, keep_s43...")
    args = ap.parse_args()
    args.data = Path(args.runs_dir) / "v3-concept-mole-qwen15" / "mole_train_data.pt"
    args.e3 = Path(args.runs_dir) / "v3-e3-scaled" / "e3_v2_dataset.pt"
    out = Path(args.runs_dir) / "v3-mole-keep"
    out.mkdir(parents=True, exist_ok=True)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
