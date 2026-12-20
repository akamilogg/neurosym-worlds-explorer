#!/usr/bin/env python3
"""The delivered Concept-Gated Null-Expert MoLE, trained with the distance to the host's own correct trace.

Nothing of the delivered architecture or training loop changes: `phase_train_mole` runs unmodified (router, four
experts, null expert, pairs, losses, schedule). One thing differs. The delivered loss penalises every token of the
failed trace equally from the first token that differs. Here each token weighs in proportion to how far the concepts
around it are from the correct trace of the same question (1 - ColBERT, beats of 6 tokens, the router's own tap
layers, frozen host). Weights average 1 inside each trace, so the total penalty keeps its size and there is nothing
to tune by hand. Prompts, domains and labels are never used.

How it plugs in: the trainer calls `_seq_suffix_logprob_and_nll` for both traces of a pair. That name is replaced by a
version that weighs the tokens of known failed traces and delegates everything else to the delivered function; the
frozen-host reference of those traces (`ref_r`) is weighted the same way in the data file.

Phases: `signal` (distances, references), `check` (weights of 1 = delivered loss and gradients), `train`, `eval`
(fresh questions of `v3_fresh_eval`, all bundles in one vLLM engine), `report`.
Run it on the committed trainer (6d0aa97), not on a modified one: `train` refuses otherwise.
"""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.tools import v3_train_concept_mole as mole
from colony_world.tools.v3_e3_scaled_consolidation import _seq_suffix_logprob_and_nll, _unwrap_backbone_and_head

MODEL, MAX_LEN, CHUNK = "Qwen/Qwen2.5-1.5B-Instruct", 1152, mole.CHUNK_SIZE
Key = Tuple[Tuple[int, ...], Tuple[int, ...]]


def key(prompt: List[int], resp: List[int]) -> Key:
    return tuple(prompt), tuple(resp)


def weighted_logprob(model, prompt_ids, resp_ids, device, weights: torch.Tensor, *, skip_resp_prefix=0,
                     max_seq_len=MAX_LEN, chunk_size=128):
    """The delivered function with one weight per token of `resp_ids[skip:]`; weights of 1 give the same result."""
    from torch.utils.checkpoint import checkpoint
    p_len = len(prompt_ids)
    full = (prompt_ids + resp_ids)[:max_seq_len]
    sk = min(int(skip_resp_prefix), max(0, len(full) - p_len - 1))
    n = len(full) - p_len - sk
    if n != len(weights):
        raise ValueError(f"{len(weights)} weights for {n} tokens")
    inp = torch.tensor([full], device=device)
    backbone, head = _unwrap_backbone_and_head(model)
    h = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len + sk - 1:len(full) - 1]
    tgt, w = inp[0, p_len + sk:], weights.to(device)

    def part(hc, tc, wc):
        return (F.cross_entropy(head(hc).float(), tc, reduction="none") * wc).sum()

    total = torch.zeros((), device=device)
    for s in range(0, n, chunk_size):
        a = h[s:s + chunk_size], tgt[s:s + chunk_size], w[s:s + chunk_size]
        total = total + (checkpoint(part, *a, use_reentrant=False) if torch.is_grad_enabled() and h.requires_grad else part(*a))
    return -total, total / n, n


def hook_in(weights: Dict[Key, torch.Tensor]) -> Dict[str, int]:
    """Make the delivered trainer weigh the failed traces; returns call counters."""
    calls = dict(weighted=0, plain=0)

    def fn(model, prompt_ids, resp_ids, device, **kw):
        w = weights.get(key(prompt_ids, resp_ids))
        calls["plain" if w is None else "weighted"] += 1
        if w is None:
            return _seq_suffix_logprob_and_nll(model, prompt_ids, resp_ids, device, **kw)
        return weighted_logprob(model, prompt_ids, resp_ids, device, w, **kw)

    mole._seq_suffix_logprob_and_nll = fn
    return calls


# ---------------------------------------------------------------- distance
def pool(h: torch.Tensor) -> torch.Tensor:
    """(T, D) -> one mean vector per 6 tokens."""
    return torch.stack([c.mean(0) for c in h.split(CHUNK)])


def beat_distance(wrong: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """1 - similarity of every beat of the failed trace with its closest beat of the correct one, centred per pair."""
    mu = torch.cat([wrong, right]).mean(0)
    return 1 - (F.normalize(wrong - mu, dim=-1) @ F.normalize(right - mu, dim=-1).T).amax(1)


def token_weights(dist: torch.Tensor, n_resp: int, skip: int) -> torch.Tensor:
    w = dist.clamp_min(0).repeat_interleave(CHUNK)[skip:n_resp]
    return w / w.mean() if float(w.mean()) > 1e-6 else torch.ones_like(w)


def load_host():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()


def phase_signal(args, out: Path) -> None:
    ds = torch.load(args.data, map_location="cpu", weights_only=False)
    model, t0 = load_host(), time.time()
    layers = model.model.layers
    grabbed: Dict[int, torch.Tensor] = {}
    for li in ds["tap_layers"]:
        layers[li].register_forward_hook(lambda m, i, o, li=li: grabbed.__setitem__(li, (o[0] if isinstance(o, tuple) else o)[0]))

    @torch.no_grad()
    def run(prompt, resp):
        full = (prompt + resp)[:MAX_LEN]
        h = model.model(input_ids=torch.tensor([full], device="cuda"), use_cache=False).last_hidden_state[0]
        return full, h, {li: pool(x[len(prompt):].float()) for li, x in grabbed.items()}

    W, ref, err, rows = {}, [], [], []
    for i, ex in enumerate(ds["dpo_pairs"]):
        p, lcp = ex["prompt_ids"], int(ex["lcp"])
        _, _, right = run(p, ex["chosen_ids"])
        full, h, wrong = run(p, ex["rejected_ids"])
        n = len(full) - len(p)
        sk = min(lcp, max(0, n - 1))
        d = torch.stack([beat_distance(wrong[li], right[li]) for li in wrong]).mean(0)
        w = token_weights(d, n, sk)
        lp = -F.cross_entropy(model.lm_head(h[len(p) + sk - 1:-1]).float(), torch.tensor(full[len(p) + sk:], device="cuda"), reduction="none")
        W[key(p, ex["rejected_ids"])] = w.cpu()
        ref.append(float((lp * w).sum()))
        err.append(abs(float(lp.sum()) - ds["ref_r"][i]) / max(1, len(lp)))
        q = [float(x.mean()) for x in w.tensor_split(5)] if len(w) >= 10 else None
        rows.append(dict(domain=ex["domain"], n=len(w), cv=float(w.std()) if len(w) > 1 else 0.0, fifths=q,
                         top=float(w.topk(max(1, len(w) // 5)).values.sum() / w.sum())))
    print(f"{len(ref)} pairs, {time.time() - t0:.0f}s | my references vs the stored ones: mean |diff| per token {st.mean(err):.5f}, max {max(err):.4f}")
    for dom in sorted({r["domain"] for r in rows}) + ["all"]:
        s = [r for r in rows if dom in ("all", r["domain"])]
        q = [r["fifths"] for r in s if r["fifths"]]
        print(f"{dom:14s} n={len(s):4d} tokens={st.median(r['n'] for r in s):5.0f} spread={st.mean(r['cv'] for r in s):.2f} "
              f"penalty on top fifth of tokens={st.mean(r['top'] for r in s):.2f} | weight by fifth of the trace "
              + " ".join(f"{st.mean(x):.2f}" for x in zip(*q)))
    torch.save(dict(weights=W, ref_r=ref, rows=rows), out / "distance.pt")


def phase_check(args, out: Path) -> None:
    """Weights of 1 must reproduce the delivered loss and its gradients through the experts and the gate."""
    ds, sig = torch.load(args.data, map_location="cpu", weights_only=False), torch.load(out / "distance.pt", weights_only=False)
    model = load_host()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    wr, _ = mole.attach_concept_mole(model, num_experts=4, lora_r=16, lora_alpha=32, lora_dropout=0.0, init_b_std=1e-2)
    probe = list(wr.values())[40]

    def run(fn):
        g = torch.tensor([0.0, 1.0, 0.0, 0.0], device="cuda", requires_grad=True)
        model.zero_grad(set_to_none=True)
        with mole.active_mole_gates(g):
            lp, nll, n = fn()
            lp.backward()
        return float(lp), n, g.grad.clone(), probe.lora_B[1].grad.clone()

    for i in (0, 500, 1000, 1500):
        ex = ds["dpo_pairs"][i]
        a, kw = (model, ex["prompt_ids"], ex["rejected_ids"], torch.device("cuda")), dict(skip_resp_prefix=ex["lcp"], max_seq_len=MAX_LEN, chunk_size=256)
        w = sig["weights"][key(ex["prompt_ids"], ex["rejected_ids"])]
        x, z = run(lambda: _seq_suffix_logprob_and_nll(*a, **kw)), run(lambda: _seq_suffix_logprob_and_nll(*a, **kw))
        y, v = run(lambda: weighted_logprob(*a, torch.ones_like(w), **kw)), run(lambda: weighted_logprob(*a, w, **kw))
        rel = lambda p, q: float((p - q).norm() / p.norm())
        print(f"pair {i} ({ex['domain']}, {x[1]} tokens): delivered {x[0]:.4f} ones {y[0]:.4f} distance {v[0]:.4f} | grad diff vs delivered: "
              f"repeat {rel(x[3], z[3]):.1e} ones {rel(x[3], y[3]):.1e} distance {rel(x[3], v[3]):.2f} | gate grad ones {rel(x[2], y[2]):.1e} distance {rel(x[2], v[2]):.2f}")


def phase_train(args, out: Path) -> None:
    if "bal_bias_gamma" in inspect.getsource(mole):
        raise SystemExit("this is not the delivered trainer (6d0aa97); run from a clean copy")
    run = out / f"{args.arm}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    calls = None
    if args.arm == "dist":
        sig, ds = torch.load(out / "distance.pt", weights_only=False), torch.load(args.data, map_location="cpu", weights_only=False)
        ds["ref_r"] = sig["ref_r"]
        torch.save(ds, run / "mole_train_data.pt")
        calls = hook_in(sig["weights"])
    else:
        shutil.copy(args.data, run / "mole_train_data.pt")
    if args.seed != 42:      # the delivered run (seed 42) only seeds the order of the pairs; its init is torch's default
        torch.manual_seed(args.seed)
    sys.argv = ["v3_train_concept_mole", "--phase", "train_mole", "--out-dir", str(run), "--seed", str(args.seed)]
    mole.main()
    print(f"[{run.name}] trained; calls {calls}", flush=True)
    (run / "mole_train_data.pt").unlink()


# ---------------------------------------------------------------- evaluation
def phase_eval(args, out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import NullExpertMoEBundle, NullExpertMoEEngine
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    fe.RUNS = Path(args.runs_dir)
    fresh, rec = fe.build_fresh(args.limit), out / ("records_smoke" if args.limit else "records")
    rec.mkdir(exist_ok=True)
    bundles = {b.split("=")[0]: NullExpertMoEBundle.load(b.split("=")[1]) for b in args.bundles}
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = mole._resolve_eos_id(tok)
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
                           enable_prefix_caching=True, enable_lora=True, max_loras=4, max_lora_rank=16)
    engines = {}
    for j, (name, b) in enumerate(bundles.items()):
        engines[name] = NullExpertMoEEngine(eng, b, device="cuda")
        engines[name]._lora_reqs = {k: LoRARequest(f"{name}_c{k}", 10 * (j + 1) + 1 + k, str(p)) for k, p in b.expert_paths.items()}
    one, t0 = next(iter(engines.values())), time.time()
    try:
        eng.acquire()
        for d, items in fresh.items():
            f = rec / f"{d}.json"
            if f.exists():
                continue
            prompts, golds, ver = [x["prompt"] for x in items], [x["answer"] for x in items], str(items[0]["verifier"])
            mts = [int(x["max_new_tokens"]) for x in items]
            enc = [one._encode_text_prompt(p, max_prompt_len=MAX_MODEL_LEN - m - 32) for p, m in zip(prompts, mts)]
            res: Dict[str, Any] = dict(ids=[x["id"] for x in items], arms={})
            for a in ["base_a", *engines, "base_b"]:
                if a in engines:
                    b = bundles[a]
                    eng.enable_concept_tap(b.tap_layers, chunk_size=b.chunk_size, capture_prompt_end=True)
                    o, tel = engines[a].generate_chat_moe(prompts, max_tokens=mts, eos_id=eos)
                    extra = dict(routed=[bool(x) for x in tel["routed_mask"]], k=[int(x) for x in tel["k_star"]])
                else:
                    eng.disable_concept_tap()
                    o = [x[0] for x in eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=eos)]
                    extra = {}
                res["arms"][a] = dict(ok=[bool(x) for x in verify_answers_batch([x[2] for x in o], golds, ver)], n=[len(x[0]) for x in o], **extra)
            f.write_text(json.dumps(res), encoding="utf-8")
            print(f"[{d}] n={len(items)} " + " ".join(f"{a}={sum(r['ok'])}" for a, r in res["arms"].items()) + f" | {time.time() - t0:.0f}s", flush=True)
    finally:
        eng.release()


def phase_report(args, out: Path) -> None:
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    recs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "records").glob("*.json"))}
    arms = list(next(iter(recs.values()))["arms"])
    print(f"{'':18s}{'n':>6s}" + "".join(f"{a:>10s}" for a in arms))
    for d, r in recs.items():
        print(f"{d:18s}{len(r['ids']):6d}" + "".join(f"{sum(r['arms'][a]['ok']):10d}" for a in arms))

    def pair(a, b, doms):
        g = sum(y and not x for d in doms for x, y in zip(recs[d]["arms"][a]["ok"], recs[d]["arms"][b]["ok"]))
        l = sum(x and not y for d in doms for x, y in zip(recs[d]["arms"][a]["ok"], recs[d]["arms"][b]["ok"]))
        return f"+{g}/-{l} net {g - l:+d} p={mcnemar_p(g, l):.3f}"

    real = [d for d in recs if d != "C"]
    for a in arms[1:]:
        print(f"{a:10s} vs host: {pair('base_a', a, real)} | C {pair('base_a', a, ['C']) if 'C' in recs else ''}")
        if "routed" in recs[real[0]]["arms"][a]:
            print("           routed " + " ".join(f"{d}:{sum(recs[d]['arms'][a]['routed'])}" for d in recs)
                  + " | experts " + str([sum(k == e and r for d in real for k, r in zip(recs[d]["arms"][a]["k"], recs[d]["arms"][a]["routed"])) for e in range(4)]))
    for s in sorted({a.split("_s")[1] for a in arms if "_s" in a}):
        if {f"base_s{s}", f"dist_s{s}"} <= set(arms):
            print(f"seed {s}: distance vs delivered {pair(f'base_s{s}', f'dist_s{s}', real)} | "
                  + " ".join(f"{d}:{sum(recs[d]['arms'][f'dist_s{s}']['ok']) - sum(recs[d]['arms'][f'base_s{s}']['ok']):+d}" for d in real))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["signal", "check", "train", "eval", "report"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--arm", choices=["base", "dist"], default="dist")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="eval: first N questions per domain")
    ap.add_argument("--bundles", nargs="+", default=[], help="eval: name=path, names base_s42, dist_s42...")
    args = ap.parse_args()
    args.data = Path(args.runs_dir) / "v3-concept-mole-qwen15" / "mole_train_data.pt"
    out = Path(args.runs_dir) / "v3-mole-distance"
    out.mkdir(parents=True, exist_ok=True)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
