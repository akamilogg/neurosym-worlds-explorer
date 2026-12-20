#!/usr/bin/env python3
"""Day -> REM sleep -> deep sleep: evolve colonies on the surrogate and hand their traces to the MoLE.

Closes the gap between SPEC-NULL-EXPERT-MOLE-CONCEPTUAL section 2.5 and the code: the pairs that trained the MoLE came
from clean-host samples only, the V3 generative evolution (`v3_evodevo_rl.py`) ran vLLM inside every generation (372 s
against 4.8 s of dream) and threw its right traces away, and the teacher's vectors never reached evolution or selection.

  DAY         base       clean greedy on the TRAIN pools -> PASSING / RESCUED (already in e3_v2) / UNRESCUED
              teacher    7B-AWQ greedy on the same prompts + its concept beats in the bridge space (no gold used)
              calibrate  which ColBERT space separates right from wrong traces (measured, not assumed)
  REM         rem        stacked epochs of the V2 engine on the linear surrogate (all domains, one single-domain epoch),
                         each kept only if it improves on gate questions (benchmark_loop.py --day-traces)
  DEEP SLEEP  materialize  step 1: the host writes, once, the traces of the chosen worlds; a clean arm is the control
              analyze    coverage, dream against reality, selection without gold, decision rule
              dataset    step 2 is the gradient: v3_train_concept_mole.py --reuse-e3-dataset <this>

The two signals: (1) success / failure of the trace; (2) ColBERT distance, at vector level, between the trace as read by
the clean host and a reference, the host's own right trace where one exists and the 7B teacher's where none does. The
teacher's enters either re-read by the host (`host*` spaces) or as its own vectors, with the host's projected next to
them by the Block A bridge (`bridge`). Traces are always re-read by the CLEAN host before scoring, so a colony cannot
earn signal 2 by pushing the tapped residual without changing the text. Prompts are the benchmark's own, untouched.

Run from the repo root (WSL), one process per phase:
  PYTHONPATH=lib/python ~/.venv-colony-vllm/bin/python -m colony_world.tools.v3_colony_cycle --phase base
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

RUNS = ROOT / "runs"
BRIDGE_LAYERS = [14, 18, 22]
HOST_LAYERS = [14, 18, 22, 26]  # 26 = L-2, the concept layer of v3_evodevo_rl.py
CHUNK = 6                       # the bridge was fitted on 6-token beats
MAX_LEN = 2048
MCQ = {"mmlu_pro", "arc_challenge", "openbookqa"}

DECISION_RULE = """Fixed before the run.
PRIMARY (do colonies reach traces that clean sampling does not?): UNRESCUED questions that were not dreamt; a question
counts for an arm when at least one of its K traces is right. Colony vs clean, same K: exact McNemar.
  p < 0.05 and colony > clean -> colonies add coverage. p < 0.05 and colony < clean -> they lose it.
  Otherwise -> not shown; the traces are still on-policy material for the deep sleep.
SECONDARY (rescue without supervision): per question take the trace closest to the teacher in the space chosen by
`calibrate`, gold unused; its precision against the mean precision of the question's traces (what picking at random
gives). Cluster = question, sign-flip permutation.
DREAM: rank correlation over the chosen worlds between dream score and real rescues.
Multiple-choice questions can be hit by chance, so the split is always shown; the clean arm has the same luck."""


def log(*a) -> None:
    print(*a, flush=True)


def qkey(ids: Sequence[int]) -> str:
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()[:16]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def save(obj: Any, p: Path) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def load(p: Path) -> Any:
    return torch.load(p, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------- engine helpers

def host_engine(args, beta: float = 0.06):
    from transformers import AutoTokenizer
    from colony_world.tools.v3_e3_onpolicy_consolidation import _Dummy
    from colony_world.vllm_colony_engine import ColonyVLLMEngine
    tok = AutoTokenizer.from_pretrained(args.model)
    # Prefix caching off: the tap only sees tokens that are actually computed, and the re-read needs all of them.
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.model, beta=beta, max_model_len=MAX_LEN,
                           max_num_seqs=args.max_num_seqs, top_k=20, enable_prefix_caching=False, log=log)
    eng.acquire()
    return eng, tok, tok.convert_tokens_to_ids("<|im_end|>")


def read_by_host(eng, traces: List[Tuple[List[int], List[int]]], batch: int = 192) -> List[Optional[Dict[int, torch.Tensor]]]:
    """Beats `{layer: (K, 1536) fp16}` of each (prompt_ids, gen_ids) trace as the CLEAN host reads it (one prefill)."""
    eng.enable_concept_tap(HOST_LAYERS, chunk_size=CHUNK, capture_prompt_end=True, capture_prefill_chunks=True)
    out: List[Optional[Dict[int, torch.Tensor]]] = []
    for a in range(0, len(traces), batch):
        ps = [((list(p) + list(g))[:MAX_LEN - 2], len(p) - 1) for p, g in traces[a:a + batch]]
        _, cs = eng.generate_routed(ps, [(None, 0.0)] * len(ps), n=1, temperature=0.0, max_tokens=1, return_concepts=True)
        for c in cs:
            ok = isinstance(c, dict) and all(c.get(li) is not None and c[li].shape[0] >= 1 for li in HOST_LAYERS)
            out.append({li: c[li].clone() for li in HOST_LAYERS} if ok else None)
    eng.disable_concept_tap()
    return out


# ---------------------------------------------------------------- signal 2: ColBERT against a reference

class Spaces:
    """ColBERT pull towards the reference and away from the host's failed greedy trace, centred per question (the
    definition of v3_evodevo_rl.py), in the host's own space or in the teacher's through the Block A bridge."""

    NAMES = [f"host{li}" for li in HOST_LAYERS] + ["host_mean", "bridge"]

    def __init__(self, bridge_path: Path):
        from colony_world.v3 import ConceptBridgeRetina
        self.bridge = ConceptBridgeRetina.from_state_dict(load(bridge_path))

    def to_bridge(self, beats: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        return {li: self.bridge.project_15b_to_7b(beats[li], li) for li in BRIDGE_LAYERS}

    def ref(self, neg: Dict[int, torch.Tensor], pos_host: Dict[int, torch.Tensor],
            pos_teacher: Optional[Dict[int, torch.Tensor]] = None) -> Dict[str, Any]:
        """`pos_teacher`: the teacher's own vectors, already in the bridge space; None = project the host's reading."""
        r: Dict[str, Any] = {}
        for li in HOST_LAYERS:
            r[f"host{li}"] = self._pair(neg[li].float(), pos_host[li].float())
        bn, bp = self.to_bridge(neg), (pos_teacher or self.to_bridge(pos_host))
        for li in BRIDGE_LAYERS:
            r[f"b{li}"] = self._pair(bn[li].float(), bp[li].float())
        return r

    @staticmethod
    def _pair(neg: torch.Tensor, pos: torch.Tensor):
        mu = torch.cat([pos, neg], 0).mean(0, keepdim=True)
        return mu, F.normalize(pos - mu, dim=-1), F.normalize(neg - mu, dim=-1)

    @staticmethod
    def _cb(x: torch.Tensor, r) -> float:
        from colony_world.v3 import colbert_maxsim_single
        e = F.normalize(x.float() - r[0], dim=-1)
        return colbert_maxsim_single(e, r[1]) - colbert_maxsim_single(e, r[2])

    def score(self, beats: Dict[int, torch.Tensor], ref: Dict[str, Any]) -> Dict[str, float]:
        s = {f"host{li}": self._cb(beats[li], ref[f"host{li}"]) for li in HOST_LAYERS}
        s["host_mean"] = sum(s.values()) / len(HOST_LAYERS)
        b = self.to_bridge(beats)
        s["bridge"] = sum(self._cb(b[li], ref[f"b{li}"]) for li in BRIDGE_LAYERS) / len(BRIDGE_LAYERS)
        return s


# ---------------------------------------------------------------- base

def phase_base(args, out: Path) -> None:
    from colony_world.benchmarks import load_benchmark, verify_answers_batch
    from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, _encode_chat
    from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
    p_out = out / "base.pt"
    if p_out.exists() and not args.force:
        return log(f"[base] cached {p_out}")
    test = {it["prompt"].strip() for d, n in EVAL_SPECS for it in load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n)["reserved"]}
    pairs = {qkey(ex["prompt_ids"]): ex for ex in load(Path(args.e3_dataset))["dpo_pairs"]}
    eng, tok, eos = host_engine(args)
    rows: List[Dict[str, Any]] = []
    try:
        for d, n, _, _ in SCALED_TRAIN_SPECS:
            t0 = time.time()
            if args.limit:
                n = min(n, args.limit)
            items = [it for it in load_benchmark(d, n_life=n, n_holdout=0, n_reserved=250 if d == "C" else 500)["life"][:n]
                     if d == "C" or it["prompt"].strip() not in test]
            mt, ver = int(items[0]["max_new_tokens"]), str(items[0]["verifier"])
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=MAX_LEN - mt - 32)
            o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mt, eos_id=eos)
            ok = verify_answers_batch([r[0][2] for r in o], [it["answer"] for it in items], ver)
            seen, cnt = set(), Counter()
            for it, (ids, _), r, k in zip(items, enc, o, ok):
                key = qkey(ids)
                if key in seen:
                    continue
                seen.add(key)
                # A pair found earlier proves that the host can rescue it, also if today's greedy passes by batch noise.
                st = "pass" if k else ("resc" if key in pairs else "unr")
                cnt[st] += 1
                rows.append(dict(key=key, domain=d, prompt_ids=list(ids), gold=it["answer"], verifier=ver, status=st,
                                 max_tok=max(mt, 256) if len(r[0][0]) <= 24 else mt, gen=list(r[0][0])))
            log(f"  [base {d:14s}] {dict(cnt)} | {time.time() - t0:.0f}s")
    finally:
        eng.close()

    # Calibration and dream never share a question; the primary reading leaves the dreamt ones out.
    rng = random.Random(args.seed)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by["C" if r["domain"] == "C" else r["status"]].append(i)

    def strat(pool: List[int], n: int) -> List[int]:
        g = defaultdict(list)
        for i in pool:
            g[rows[i]["domain"]].append(i)
        picked = []
        for d in sorted(g):
            rng.shuffle(g[d])
            picked += g[d][:max(1, round(n * len(g[d]) / len(pool)))]
        return picked

    resc = [i for i in by["resc"]]
    calib = strat(resc, args.n_calib)
    left = sorted(set(resc) - set(calib))
    split = dict(calib=calib, evo_resc=strat(left, args.n_evo_resc),
                 evo_ok=strat([i for i in by["pass"]], args.n_evo_ok), evo_c=[i for i in by["C"] if rows[i]["status"] == "pass"][:args.n_evo_c],
                 unr=sorted(by["unr"]))
    save(dict(rows=rows, split=split, args=vars(args)), p_out)
    log(f"[base] {len(rows)} questions | " + " ".join(f"{k}={len(v)}" for k, v in split.items()))


# ---------------------------------------------------------------- teacher

def phase_teacher(args, out: Path) -> None:
    """7B greedy on the same prompts. Its beats go to the bridge space at once (96 dims) and the raw ones are dropped."""
    p_out = out / "teacher.pt"
    done: Dict[int, Dict[str, Any]] = load(p_out) if p_out.exists() and not args.force else {}
    B = load(out / "base.pt")
    rows, sp = B["rows"], B["split"]
    need = [i for i in dict.fromkeys(sp["calib"] + sp["unr"]) if i not in done]
    if not need:
        return log(f"[teacher] cached {p_out}")
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from colony_serving.vllm_plugin import encode_colony_request_id
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.vllm_colony_engine import _rpc_pop_concepts, _rpc_set_concept_tap
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    spaces = Spaces(Path(args.bridge))
    llm = LLM(model=args.teacher, quantization="awq_marlin", dtype="half", max_model_len=MAX_LEN, gpu_memory_utilization=0.78,
              max_num_batched_tokens=2048, max_num_seqs=16, enable_prefix_caching=False, enforce_eager=True, disable_log_stats=True)
    llm.collective_rpc(_rpc_set_concept_tap, args=(BRIDGE_LAYERS, CHUNK, True, False))
    eng, t0 = llm.llm_engine, time.time()
    for a in range(0, len(need), 128):
        idx = need[a:a + 128]
        rid2i, got = {}, {}
        for i in idx:
            ids = rows[i]["prompt_ids"]
            rid = encode_colony_request_id(None, 0.0, len(ids) - 1, f"t7_{i}")
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(ids)}, SamplingParams(
                max_tokens=min(int(rows[i]["max_tok"]), MAX_LEN - len(ids) - 1), temperature=0.0, stop_token_ids=[eos],
                output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    got[rid2i[o.request_id]] = o.outputs[0]
        raw = llm.collective_rpc(_rpc_pop_concepts, args=(list(rid2i),))
        cm = raw[0] if isinstance(raw, list) else raw
        for rid, i in rid2i.items():
            g = [t for t in got[i].token_ids if t != eos]
            hit = got[i].finish_reason == "stop"
            z = {li: spaces.bridge.project_7b_native(cm[rid][li], li) for li in BRIDGE_LAYERS} if cm.get(rid) else None
            z = None if z is None or any(v is None for v in z.values()) else {k: v.to(torch.float16) for k, v in z.items()}
            done[i] = dict(gen=g + ([eos] if hit else []), hit=hit, z=z, text=tok.decode(g, skip_special_tokens=True))
        save(done, p_out)
        log(f"  [teacher] {a + len(idx)}/{len(need)} | {time.time() - t0:.0f}s")
    # Gold is read here only to report how good the unsupervised reference is.
    for i, t in done.items():
        t["ok"] = bool(verify_answers_batch([t["text"]], [rows[i]["gold"]], rows[i]["verifier"])[0])
    save(done, p_out)
    for name in ("calib", "unr"):
        c = defaultdict(lambda: [0, 0, 0])
        for i in sp[name]:
            x = c[rows[i]["domain"]]
            x[0] += done[i]["ok"]; x[1] += 1; x[2] += len(done[i]["gen"])
        log(f"[teacher] {name}: right {sum(x[0] for x in c.values())}/{sum(x[1] for x in c.values())} | " +
            " ".join(f"{d}={x[0]}/{x[1]}(len {x[2] / x[1]:.0f})" for d, x in sorted(c.items())))


# ---------------------------------------------------------------- generation + scoring shared by the phases

def usable(T: Dict[int, Dict[str, Any]], i: int) -> bool:
    return i in T and T[i]["z"] is not None and len(T[i]["gen"]) >= 1


def build_refs(eng, spaces: Spaces, rows, T, idx: List[int]) -> Dict[int, Dict[str, Any]]:
    idx = [i for i in idx if usable(T, i) and rows[i]["gen"]]
    b = read_by_host(eng, [(rows[i]["prompt_ids"], rows[i]["gen"]) for i in idx] + [(rows[i]["prompt_ids"], T[i]["gen"]) for i in idx])
    n = len(idx)
    return {i: spaces.ref(b[j], b[n + j], T[i]["z"]) for j, i in enumerate(idx) if b[j] is not None and b[n + j] is not None}


def judge(rows, res: Dict[int, List[Dict[str, Any]]], texts: Dict[Tuple[int, int], str]) -> None:
    from colony_world.benchmarks import verify_answers_batch
    by = defaultdict(list)
    for i, ss in res.items():
        by[rows[i]["verifier"]] += [(i, x) for x in ss]
    for v, l in by.items():
        for (_, x), ok in zip(l, verify_answers_batch([texts[(i, x["k"])] for i, x in l], [rows[i]["gold"] for i, _ in l], v)):
            x["ok"] = bool(ok)


def generate(eng, eos, rows, idx: List[int], worlds: List[List[Optional[int]]], seed: int, temp: float) -> Tuple[Dict[int, List[Dict[str, Any]]], float]:
    """Sample k of question idx[q] comes from worlds[q][k] (None = clean host). Judged, not scored."""
    from colony_serving.v3_worlds import generate_worlds
    t0 = time.time()
    flat = [(i, k, w) for i, ws in zip(idx, worlds) for k, w in enumerate(ws)]
    o = generate_worlds(eng, [rows[i]["prompt_ids"] for i, _, _ in flat], [w for _, _, w in flat], temperature=temp, top_p=0.95,
                        max_tokens=[rows[i]["max_tok"] for i, _, _ in flat], seed=seed, eos_id=eos)
    res: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    txt = {}
    for (i, k, w), (t, hit, s) in zip(flat, o):
        res[i].append(dict(k=k, world=w, hit=hit, gen=t, s=None))
        txt[(i, k)] = s
    judge(rows, res, txt)
    return dict(res), time.time() - t0


def score(eng, spaces: Spaces, rows, T, res: Dict[int, List[Dict[str, Any]]], batch: int = 120) -> None:
    """Signal 2 of every sample, as read by the clean host, in batches of questions (the beats do not fit all at once)."""
    idx = sorted(res)
    for a in range(0, len(idx), batch):
        q = idx[a:a + batch]
        refs = build_refs(eng, spaces, rows, T, q)
        fl = [(i, x) for i in q if i in refs for x in res[i] if x["gen"]]
        for (i, x), b in zip(fl, read_by_host(eng, [(rows[i]["prompt_ids"], x["gen"]) for i, x in fl])):
            x["s"] = spaces.score(b, refs[i]) if b is not None else None


def within_auc(res: Dict[int, List[Dict[str, Any]]], f, keep=lambda i: True) -> Tuple[float, int]:
    """Mean over questions of P(score right > score wrong), only questions holding both."""
    v = []
    for i, ss in res.items():
        if keep(i):
            a, b = [f(x) for x in ss if x["ok"] and x["s"]], [f(x) for x in ss if not x["ok"] and x["s"]]
            if a and b:
                v.append(sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b)))
    return (sum(v) / len(v) if v else float("nan")), len(v)


# ---------------------------------------------------------------- calibrate

def phase_calibrate(args, out: Path) -> None:
    p_out = out / "calibration.json"
    if p_out.exists() and not args.force:
        return log(f"[calibrate] cached {p_out}")
    B, T = load(out / "base.pt"), load(out / "teacher.pt")
    rows, sp = B["rows"], B["split"]
    spaces = Spaces(Path(args.bridge))
    eng, _, eos = host_engine(args)
    try:
        idx = [i for i in sp["calib"] if usable(T, i)]
        res, dt = generate(eng, eos, rows, idx, [[None] * args.k] * len(idx), args.seed + 11, args.temp)
        score(eng, spaces, rows, T, res)
    finally:
        eng.close()
    save(res, out / "calibration_samples.pt")
    # The space is chosen on one half and read on the other.
    half = {i: n % 2 for n, i in enumerate(sorted(res, key=lambda i: rows[i]["key"]))}
    tab: Dict[str, Any] = {}
    for nm in Spaces.NAMES:
        f = lambda x, nm=nm: x["s"][nm]
        r = dict(choose=within_auc(res, f, lambda i: half[i] == 0), read=within_auc(res, f, lambda i: half[i] == 1),
                 teacher_right=within_auc(res, f, lambda i: T[i]["ok"]), teacher_wrong=within_auc(res, f, lambda i: not T[i]["ok"]))
        for d in sorted({rows[i]["domain"] for i in res}):
            r[d] = within_auc(res, f, lambda i: rows[i]["domain"] == d)
        tab[nm] = r
        log(f"  [calibrate] {nm:9s} " + " ".join(f"{k}={v[0]:.3f}({v[1]})" for k, v in r.items()))
    best = max(Spaces.NAMES, key=lambda nm: -1.0 if math.isnan(tab[nm]["choose"][0]) else tab[nm]["choose"][0])
    p_out.write_text(json.dumps(dict(space=best, auroc=tab, n=len(res), gen_s=dt), indent=2), encoding="utf-8")
    log(f"[calibrate] space = {best} | AUROC on the unread half {tab[best]['read'][0]:.3f} (0.5 = no signal)")


# ---------------------------------------------------------------- own rescues of the day

def phase_rescue(args, out: Path) -> None:
    """Ask the clean host again what it failed, 8 times at T = 0.6, as the Day of V2 does, and keep every right attempt.

    Only for the short-answer domains. A multiple-choice question counts as rescued with two right attempts or more: one
    in eight is what guessing the letter gives. Long math keeps its stored verified traces (an hour of sampling)."""
    p_out = out / "rescues.pt"
    if p_out.exists() and not args.force:
        return log(f"[rescue] cached {p_out}")
    B = load(out / "base.pt")
    rows, calib = B["rows"], set(B["split"]["calib"])
    idx = [i for i, r in enumerate(rows) if r["domain"] in SHORT and r["status"] in ("unr", "resc") and i not in calib]
    eng, _, eos = host_engine(args)
    try:
        res, dt = generate(eng, eos, rows, idx, [[None] * 8] * len(idx), args.seed + 21, 0.6)
    finally:
        eng.close()
    keep: Dict[int, List[List[int]]] = {}
    c = defaultdict(lambda: [0, 0, 0, 0])
    for i, ss in res.items():
        d = rows[i]["domain"]
        good = [list(x["gen"]) for x in ss if x["ok"] and x["hit"]]
        c[d][0] += 1
        c[d][1] += bool(good)
        if len(good) >= (2 if d in MCQ else 1):
            keep[i] = [list(g) for g in sorted(set(map(tuple, good)), key=len)]
            c[d][2] += 1
            c[d][3] += max(map(len, keep[i])) <= 8
    save(keep, p_out)
    log(f"[rescue] {dt:.0f}s | " + " ".join(f"{d}: {v[0]} asked, {v[1]} hit, {v[2]} kept ({v[3]} bare letter)" for d, v in sorted(c.items())))


# ---------------------------------------------------------------- REM sleep

MCQ = ("mmlu_pro", "arc_challenge", "openbookqa")
SHORT = MCQ + ("asdiv_calc", "mbpp")
JOINT = "+".join(("math500", "gsm8k_std", "asdiv_calc", "mbpp", "mmlu_pro", "arc_challenge", "openbookqa"))


def phase_rem(args, out: Path) -> None:
    """One REM sleep = several stacked epochs of the V2 engine (`benchmark_loop`), the recipe that did improve the host.

    Each epoch: the surrogate (margins and their gradient around `host + stack`) is traced on the right traces of the
    day, 12 worlds evolve on it, and the best one joins the stack only if it improves on the gate questions, else it is
    dropped. All domains dream together; one epoch dreams a single domain, the one with most failures left. The dream
    itself writes no text; the host only answers the gate questions at the end of each epoch."""
    import subprocess
    from transformers import AutoTokenizer
    from colony_world.benchmarks import load_benchmark
    from colony_world.tools.v3_e3_onpolicy_consolidation import _encode_chat
    from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
    rd = out / "rem"
    if (rd / "benchmark_report.json").exists() and not args.force:
        if len(json.loads((rd / "benchmark_report.json").read_text(encoding="utf-8"))["rounds"]) >= args.epochs:
            return log(f"[rem] cached {rd}")
    B, T = load(out / "base.pt"), load(out / "teacher.pt")
    rows, sp = B["rows"], B["split"]
    pairs = {qkey(ex["prompt_ids"]): ex["chosen_ids"] for ex in load(Path(args.e3_dataset))["dpo_pairs"]}
    tok = AutoTokenizer.from_pretrained(args.model)
    by_key = {r["key"]: r for r in rows}
    items: Dict[str, Dict[str, Any]] = {}
    for d, n, _, _ in SCALED_TRAIN_SPECS:
        if d != "C":
            life = load_benchmark(d, n_life=n, n_holdout=0, n_reserved=500)["life"][:n]
            for it, (ids, _) in zip(life, _encode_chat(tok, [it["prompt"] for it in life], max_prompt_len=MAX_LEN - int(life[0]["max_new_tokens"]) - 32)):
                k = qkey(ids)
                if k in by_key:
                    items[k] = dict(it, key=k)
    resc = load(out / "rescues.pt")
    eos_id, anchors = tok.convert_tokens_to_ids("<|im_end|>"), defaultdict(list)
    # Gate questions: a random share of the day, in its natural mix of right and wrong; they are never dreamt.
    rng, gate, mat = random.Random(args.seed + 9), {}, defaultdict(list)
    skip = set(sp["calib"])
    for d in JOINT.split("+"):
        q = [i for i, r in enumerate(rows) if r["domain"] == d and i not in skip and r["key"] in items]
        rng.shuffle(q)
        gate[d] = q[:min(args.gate * args.epochs, len(q) // 4)]
    gated = {i for q in gate.values() for i in q}
    for i, r in enumerate(rows):
        if r["domain"] == "C" or i in gated or i in skip or r["key"] not in items:
            continue
        if i in resc or (r["status"] == "resc" and r["domain"] not in SHORT):
            refs = resc.get(i) or [list(pairs[r["key"]])]
            mat[r["domain"]].append(dict(items[r["key"]], ref=refs[0], refs=refs, src="own"))
        elif r["status"] == "pass" and r["gen"] and r["gen"][-1] == eos_id:
            anchors[r["domain"]].append(dict(items[r["key"]], ref=list(r["gen"]), src="anchor"))
        elif args.teacher_traces and r["status"] == "unr" and i in T and T[i].get("ok") and T[i]["hit"]:
            mat[r["domain"]].append(dict(items[r["key"]], ref=list(T[i]["gen"]), src="teacher"))
    for d in mat:
        rng.shuffle(mat[d])
        rng.shuffle(anchors[d])
        log(f"  [rem] {d:14s} rescues {len(mat[d])} (own {sum(c['src'] == 'own' for c in mat[d])}, teacher {sum(c['src'] == 'teacher' for c in mat[d])}) "
            f"| already right {len(anchors[d])} | gate {len(gate[d])}")
    # Second signal: failures without any own rescue, with the teacher's trace as it came, right or wrong (no gold read).
    dist = defaultdict(list)
    for i in sp["unr"]:
        r = rows[i]
        if i not in gated and r["domain"] != "C" and r["key"] in items and usable(T, i) and T[i]["hit"] and r["gen"]:
            dist[r["domain"]].append(dict(items[r["key"]], neg=list(r["gen"]), pos=list(T[i]["gen"])))
    for d in dist:
        rng.shuffle(dist[d])
    log(f"  [rem] distance signal: {args.distance} questions per domain and epoch, from " + " ".join(f"{d}={len(v)}" for d, v in sorted(dist.items())))
    rd.mkdir(parents=True, exist_ok=True)
    save(dict(material=dict(mat), anchors=dict(anchors), distance=dict(dist), holdout={d: [items[rows[i]["key"]] for i in q] for d, q in gate.items()}), out / "day_traces.pt")
    save(dict(gate=sorted(gated)), out / "gate.pt")
    left = Counter(rows[i]["domain"] for i in sp["unr"] if i not in gated)
    single = left.most_common(1)[0][0]
    sched = [single if e == args.single_epoch else JOINT for e in range(1, args.epochs + 1)]
    log(f"[rem] {args.epochs} epochs; epoch {args.single_epoch} dreams only {single} (most failures left: {left[single]})")
    cmd = [sys.executable, "-u", "-m", "colony_world.tools.benchmark_loop", str(rd), "--host-model", args.model, "--gen-backend", "vllm",
           "--gen-model-path", args.gen_model or args.model, "--rounds", ",".join(sched), "--always", "C", "--safeguard-only",
           "--zero-shot-probes", "svamp", "--stack-budget", "sqrt", "--stack-cap-max", "3.0", "--day-traces", str(out / "day_traces.pt"),
           "--day-traces-per-round", str(args.traces), "--day-anchors-per-round", str(args.anchors), "--save-all-rounds", "--n-life", "32", "--n-life-c", "160", "--fresh-holdout-slices",
           "--n-holdout", str(args.gate), "--n-reserved", str(args.n_judge), "--n-reserved-c", "250", "--rehearsal-cap", "16",
           "--max-bifs", "10", "--max-bifs-per-100", str(args.bifs100), "--min-margin", "-6.0", "--max-steps", "12",
           "--worlds", "12", "--ticks", str(args.ticks), "--batch", "28", "--verify-scales", "0.5,0.8,1.0", "--top-k-verify", "4",
           "--step-credit", "0.5", "--margin-tau", "1.0", "--anneal-credit", "--anneal-floor", "0.15", "--prefix-credit", "--mode", "live",
           "--learn", "lamarck", "--step-decay", "0.5", "--seed", str(args.seed)]
    if not args.new_credit:
        cmd.append("--prefix-credit-legacy")  # the rule every run that improved was made with
    if args.distance:
        cmd += ["--distance-per-round", str(args.distance), "--distance-metric", str(out / "distance_metric.pt")]
    if (rd / "log.txt").exists():
        (rd / "log.txt").unlink()
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def rem_routes(out: Path, n: int) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """The `n` best worlds of the whole REM, taken evenly from its epochs, each on top of the stack it dreamt with."""
    from colony_world.colony_net import ColonyNet
    stack, per_epoch, keep = [], [], []
    for p in sorted((out / "rem").glob("round*_worlds.pt"), key=lambda p: int(p.name[5:].split("_")[0])):
        c = load(p)
        col = ColonyNet.from_state_dict(c["colony_state"], device="cpu")
        keep.append(col)
        mk = lambda w, s: dict(colony=col, world_j=int(w), f_scale=float(s), mu_x=c["mu_x"], sd_x=c["sd_x"], pca_bases=c["pca_bases"])
        order = sorted(range(len(c["sur_scores"])), key=lambda w: (not (c["accepted"] and w == c["champion_w"]), -c["sur_scores"][w]))
        scale = float(c["champion_s"]) if c["accepted"] else 0.8
        per_epoch.append([dict(epoch=c["round"], world=w, champion=bool(c["accepted"] and w == c["champion_w"]), dream=c["sur_scores"][w],
                               start=c["start"], members=list(stack) + [mk(w, scale)]) for w in order])
        if c["accepted"]:
            stack.append(mk(c["champion_w"], c["champion_s"]))
    picked = [e[r] for r in range(max(len(e) for e in per_epoch)) for e in per_epoch if r < len(e)][:n]
    return sorted(picked, key=lambda x: (x["epoch"], not x["champion"], -x["dream"])), keep


# ---------------------------------------------------------------- deep sleep, step 1: materialize

def phase_materialize(args, out: Path) -> None:
    """The host writes, once, the traces of the chosen worlds. Nothing of this pass is generated again: what is right goes
    to the weights. The clean arm is the control, not part of the method."""
    from transformers import AutoTokenizer
    from colony_world.tools.v3_e3_onpolicy_consolidation import _Dummy
    from colony_world.vllm_colony_engine import ColonyVLLMEngine
    B, T = load(out / "base.pt"), load(out / "teacher.pt")
    rows, sp = B["rows"], B["split"]
    idx = list(sp["unr"])
    random.Random(args.seed + 5).shuffle(idx)
    R, _keep = rem_routes(out, args.worlds)
    W = len(R)
    log(f"[materialize] {W} worlds: " + " ".join(f"e{r['epoch']}w{r['world']}{'*' if r['champion'] else ''}" for r in R) + " (* = joined the stack)")
    # Worlds rotate over questions: every world gets a random share and a question never meets the same world twice.
    step = next(s for s in (5, 3, 7, 1) if math.gcd(s, W) == 1)
    plan = dict(colony=[[(q + k * step) % W for k in range(args.k)] for q in range(len(idx))], clean=[[None] * args.k for _ in idx])
    if all((out / f"traces_{a}.pt").exists() for a in plan) and (out / "damage.json").exists() and not args.force:
        return log("[materialize] cached")
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.gen_model or args.model, beta=0.04, stack_budget="sqrt", stack_cap_max=3.0,
                           max_model_len=MAX_LEN, max_num_seqs=args.max_num_seqs, top_k=20, enable_prefix_caching=False, log=log)

    def write(flat, seed, temp, top_p=0.95):
        """flat = [(question, k, world or None)]; one engine pass per world."""
        o: List[Any] = [None] * len(flat)
        for w in sorted({w for _, _, w in flat}, key=lambda w: -1 if w is None else w):
            js = [j for j, x in enumerate(flat) if x[2] == w]
            st = 0 if w is None else R[w]["start"]
            r = eng.generate([(rows[flat[j][0]]["prompt_ids"], st) for j in js], None if w is None else R[w]["members"], temperature=temp,
                             top_p=top_p, max_tokens=[rows[flat[j][0]]["max_tok"] for j in js], seed=seed + 17 * (0 if w is None else w + 1), eos_id=eos)
            for j, x in zip(js, r):
                o[j] = x[0]
        res, txt = defaultdict(list), {}
        for (i, k, w), (t, hit, s) in zip(flat, o):
            res[i].append(dict(k=k, world=w, hit=hit, gen=list(t), s=None)); txt[(i, k)] = s
        judge(rows, res, txt)
        return dict(res)

    spaces = Spaces(Path(args.bridge))
    try:
        for a in plan:
            p, raw = out / f"traces_{a}.pt", out / f"traces_{a}.raw.pt"
            if p.exists() and not args.force:
                continue
            if raw.exists() and not args.force:
                res, dt = load(raw)
            else:
                t0 = time.time()
                res = write([(i, k, w) for i, ws in zip(idx, plan[a]) for k, w in enumerate(ws)], args.seed + (1000 if a == "colony" else 5000), args.temp)
                dt = time.time() - t0
                save((res, dt), raw)
            n = sum(len(x["gen"]) for ss in res.values() for x in ss)
            log(f"  [materialize] {a}: {len(idx)} questions x {args.k}, {n} tokens in {dt:.0f}s ({n / max(dt, 1):.0f} tok/s) | "
                f"questions with a right trace {sum(any(x['ok'] for x in ss) for ss in res.values())}")
            t0 = time.time()
            score(eng, spaces, rows, T, res)
            save(res, p)
            log(f"  [materialize] {a}: scored in {time.time() - t0:.0f}s")
        # What each world would break by day: greedy on questions the host already passes.
        keep = sp["evo_ok"] + sp["evo_c"]
        res = write([(i, w, w) for w in range(W) for i in keep], 0, 0.0, 1.0)
        dmg = {g: [sum(not x["ok"] for i in q for x in res[i] if x["k"] == w) for w in range(W)] for g, q in (("ok", sp["evo_ok"]), ("C", sp["evo_c"]))}
        (out / "damage.json").write_text(json.dumps(dict(dmg, n_ok=len(sp["evo_ok"]), n_C=len(sp["evo_c"]))), encoding="utf-8")
        log(f"  [materialize] broken per world: passing {dmg['ok']} of {len(sp['evo_ok'])}, C {dmg['C']} of {len(sp['evo_c'])}")
    finally:
        eng.close()


# ---------------------------------------------------------------- analyze

def phase_analyze(args, out: Path) -> None:
    B, T = load(out / "base.pt"), load(out / "teacher.pt")
    rows = B["rows"]
    R = rem_routes(out, args.worlds)[0]
    rep = json.loads((out / "rem" / "benchmark_report.json").read_text(encoding="utf-8"))
    space = json.loads((out / "calibration.json").read_text())["space"]
    H, dmg = {a: load(out / f"traces_{a}.pt") for a in ("colony", "clean")}, json.loads((out / "damage.json").read_text())
    used = {k for p in (out / "rem").glob("round*_worlds.pt") for ks in load(p)["used"].values() for k in ks}
    dreamt = set(load(out / "gate.pt")["gate"]) | {i for i, r in enumerate(rows) if r["key"] in used}  # dreamt, or used by the gate
    allq = sorted(H["colony"])
    held = [i for i in allq if i not in dreamt]
    doms = sorted({rows[i]["domain"] for i in allq})
    L: List[str] = ["# Trazas de los mundos del sueño REM frente a muestreo limpio", "", "```", DECISION_RULE, "```", ""]
    J: Dict[str, Any] = dict(space=space, coverage={}, selection={})

    def cov(q: List[int]) -> Dict[str, Any]:
        c = [any(x["ok"] for x in H["colony"][i]) for i in q]; h = [any(x["ok"] for x in H["clean"][i]) for i in q]
        b, w = sum(x and not y for x, y in zip(c, h)), sum(y and not x for x, y in zip(c, h))
        r = lambda a: sum(x["ok"] for i in q for x in H[a][i]) / max(1, sum(len(H[a][i]) for i in q))
        return dict(n=len(q), colony=sum(c), clean=sum(h), only_colony=b, only_clean=w, union=sum(x or y for x, y in zip(c, h)), p=mcnemar(b, w),
                    hit_colony=r("colony"), hit_clean=r("clean"))

    L += [f"Preguntas no rescatadas: {len(allq)} ({len(held)} no soñadas). {args.k} trazas por brazo y pregunta. "
          f"REM: {len(rep['rounds'])} épocas, {sum(r['accepted'] for r in rep['rounds'])} aceptadas, {rep.get('total_elapsed', 0) / 60:.0f} min.", "",
          "## Épocas", "", "| época | soñó | puerta antes → después | aceptada | media en test (Δ) |", "|---|---|---|---|---|"]
    L += [f"| {r['round']} | {'todos' if '+' in r['benchmark'] else r['benchmark']} | {r['holdout_before']} → {r['holdout_after']} | "
          f"{'sí' if r['accepted'] else 'no'} | {r['avg_pct']} ({r['delta_avg_pct']:+}) |" for r in rep["rounds"]]
    L += ["", "## Cobertura", "",
          "| conjunto | n | colonias | limpio | solo colonias | solo limpio | unión | p | acierto/traza col. | acierto/traza limpio |", "|---|---|---|---|---|---|---|---|---|---|"]
    sets = [("**no soñadas (principal)**", held), ("· calculadas (no test)", [i for i in held if rows[i]["domain"] not in MCQ]),
            ("· tipo test", [i for i in held if rows[i]["domain"] in MCQ])] + [(f"· {d}", [i for i in held if rows[i]["domain"] == d]) for d in doms] + \
           [("soñadas o de la puerta", [i for i in allq if i in dreamt]), ("todas", allq)]
    for nm, q in sets:
        if q:
            c = cov(q); J["coverage"][nm] = c
            L.append(f"| {nm} | {c['n']} | {c['colony']} | {c['clean']} | {c['only_colony']} | {c['only_clean']} | {c['union']} | {c['p']:.3g} | {c['hit_colony']:.3f} | {c['hit_clean']:.3f} |")
    m = J["coverage"][sets[0][0]]
    J["primary"] = v = "las colonias añaden cobertura" if m["p"] < .05 and m["colony"] > m["clean"] else "las colonias pierden cobertura" if m["p"] < .05 else "no demostrado"
    L += ["", f"**Lectura principal: {v}** (p = {m['p']:.3g}).", ""]

    # Does the dream rank the worlds as reality does? Difficulty removed: hits minus what the same questions gave the clean host.
    W = len(R)
    real, cnt = [0.0] * W, [0] * W
    for i in held:
        base = sum(x["ok"] for x in H["clean"][i]) / len(H["clean"][i])
        for x in H["colony"][i]:
            real[x["world"]] += x["ok"] - base; cnt[x["world"]] += 1
    real = [a / max(1, b) for a, b in zip(real, cnt)]
    rk = lambda v: [sum(y < x for y in v) + 0.5 * (sum(y == x for y in v) - 1) for x in v]

    def rho(a, b):
        a, b = rk(a), rk(b); ma, mb = sum(a) / len(a), sum(b) / len(b)
        d = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / d if d else 0.0

    rng = random.Random(0)
    # Dream scores are only comparable within an epoch (each has its own surrogate), so both sides are centred per epoch.
    ep = [r["epoch"] for r in R]
    cen = lambda v: [x - sum(y for y, e in zip(v, ep) if e == ep[i]) / ep.count(ep[i]) for i, x in enumerate(v)]
    ds, dreal = cen([r["dream"] for r in R]), cen(real)
    r0 = rho(ds, dreal)
    perm = list(dreal); ge = 0
    for _ in range(4000):
        rng.shuffle(perm); ge += abs(rho(ds, perm)) >= abs(r0) - 1e-12
    J["dream_vs_real"] = dict(rho=r0, p=(1 + ge) / 4001, dream=ds, real=real, broken_ok=dmg["ok"], broken_C=dmg["C"])
    best = max(range(W), key=lambda w: real[w])
    J["winner"] = best
    L += ["## ¿El sueño ordena los mundos como la realidad?", "",
          f"Correlación de rangos, dentro de cada época, entre la nota del sueño y los rescates reales de los {W} mundos: {r0:+.2f} (p = {(1 + ge) / 4001:.3g}).", "",
          "| mundo | época | entró en la pila | nota en el sueño | aciertos frente a limpio | aciertos rotos | C rotos |", "|---|---|---|---|---|---|---|"]
    L += [f"| {w}{' (ganador)' if w == best else ''} | {ep[w]} | {'sí' if R[w]['champion'] else 'no'} | {R[w]['dream']:+.3f} | {real[w]:+.3f} | {dmg['ok'][w]}/{dmg['n_ok']} | {dmg['C'][w]}/{dmg['n_C']} |"
          for w in range(W)]

    L += ["", f"## Elección sin gold (espacio `{space}`)", "", "De cada pregunta, la traza más cercana al maestro. «Azar» es la precisión media de sus trazas.", "",
          "| brazo | conjunto | n | precisión elegida | azar | diferencia | p |", "|---|---|---|---|---|---|---|"]

    def sel(arm: str, q: List[int]) -> Optional[Dict[str, Any]]:
        D, P = [], []
        for i in q:
            ss = [x for x in (H[arm][i] if arm != "ambos" else H["colony"][i] + H["clean"][i]) if x["s"]]
            if len(ss) >= 2:
                b = max(ss, key=lambda x: x["s"][space]); P.append((b["s"][space], b["ok"], i)); D.append(b["ok"] - sum(x["ok"] for x in ss) / len(ss))
        if not D:
            return None
        t, nz = abs(sum(D)), [x for x in D if x]
        p = (1 + sum(abs(sum(x if rng.random() < .5 else -x for x in nz)) >= t - 1e-9 for _ in range(4000))) / 4001
        acc = sum(x[1] for x in P) / len(P)
        return dict(n=len(D), acc=acc, chance=acc - sum(D) / len(D), diff=sum(D) / len(D), p=p, picks=P)

    for arm in ("colony", "clean", "ambos"):
        for nm, q in [("principal", held)] + ([(d, [i for i in held if rows[i]["domain"] == d]) for d in doms] if arm == "ambos" else []):
            s = sel(arm, q)
            if s:
                J["selection"][f"{arm}/{nm}"] = {k: x for k, x in s.items() if k != "picks"}
                L.append(f"| {arm} | {nm} | {s['n']} | {s['acc']:.3f} | {s['chance']:.3f} | {s['diff']:+.3f} | {s['p']:.3g} |")
    s = sel("ambos", held)
    if s:
        pk = sorted(s["picks"], key=lambda x: x[0]); k = len(pk) // 3
        ter = [pk[:k], pk[k:2 * k], pk[2 * k:]]
        J["terciles"] = [sum(x[1] for x in t) / max(1, len(t)) for t in ter]
        L += ["", "Precisión por tercil de cercanía: " + ", ".join(f"{n} {x:.3f}" for n, x in zip(("bajo", "medio", "alto"), J["terciles"])) + "."]
        for nm, f in (("maestro correcto", True), ("maestro equivocado", False)):
            t = [x for x in s["picks"] if T[x[2]]["ok"] == f]
            L.append(f"- Con {nm}: {sum(x[1] for x in t)}/{len(t)}.")
    L += ["", f"El maestro acierta {sum(T[i]['ok'] for i in allq if i in T)}/{len(allq)} de las no rescatadas."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(J, indent=2, ensure_ascii=False), encoding="utf-8")
    log("\n".join(L))


# ---------------------------------------------------------------- dataset for the deep sleep

def phase_dataset(args, out: Path) -> None:
    """e3_v2 pairs + the new right traces of one arm, same format. Both arms are judged by the verifier and differ only in
    who wrote the traces, so comparing the two MoLEs isolates what the colonies contributed."""
    from colony_world.tools.v3_e3_scaled_consolidation import _lcp_len
    rows = load(out / "base.pt")["rows"]
    space = json.loads((out / "calibration.json").read_text())["space"]
    base = load(Path(args.e3_dataset))
    for arm in ("colony", "clean"):
        new = []
        for i, ss in sorted(load(out / f"traces_{arm}.pt").items()):
            good = [x for x in ss if x["ok"] and x["gen"] and x["gen"] != rows[i]["gen"]]
            if good and rows[i]["gen"]:
                b = max(good, key=lambda x: x["s"][space] if x["s"] else -9.0)
                new.append(dict(domain=rows[i]["domain"], prompt_ids=rows[i]["prompt_ids"], chosen_ids=b["gen"], rejected_ids=rows[i]["gen"],
                                lcp=_lcp_len(b["gen"], rows[i]["gen"]), source="clean" if b["world"] is None else f"world{b['world']}"))
        dd = out / f"dataset_{arm}"; dd.mkdir(exist_ok=True)
        save(dict(base, dpo_pairs=list(base["dpo_pairs"]) + new), dd / "e3_v2_dataset.pt")
        log(f"[dataset] {arm}: {len(base['dpo_pairs'])} + {len(new)} {dict(Counter(x['domain'] for x in new))} -> {dd}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["base", "teacher", "calibrate", "rescue", "rem", "materialize", "analyze", "dataset"])
    ap.add_argument("--model", default=str(RUNS / ".models" / "qwen15"))
    ap.add_argument("--teacher", default=str(Path.home() / "models" / "qwen7b-awq"))
    ap.add_argument("--bridge", default=str(RUNS / "v3-block-a-bridge" / "concept_bridge_retina.pt"))
    ap.add_argument("--e3-dataset", default=str(RUNS / "v3-e3-scaled" / "e3_v2_dataset.pt"))
    ap.add_argument("--out-dir", default=str(RUNS / "v3-colony-cycle"))
    ap.add_argument("--limit", type=int, default=0, help="questions per domain (smoke test)")
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--n-evo-resc", type=int, default=120)
    ap.add_argument("--n-evo-ok", type=int, default=120)
    ap.add_argument("--n-evo-c", type=int, default=24)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--temp", type=float, default=0.80)
    ap.add_argument("--epochs", type=int, default=6, help="evolution epochs in one REM sleep")
    ap.add_argument("--single-epoch", type=int, default=3, help="the epoch that dreams one domain only")
    ap.add_argument("--ticks", type=int, default=3000)
    ap.add_argument("--traces", type=int, default=24, help="reachable traces per domain and epoch")
    ap.add_argument("--anchors", type=int, default=48, help="answers already right dreamt per domain and epoch")
    ap.add_argument("--teacher-traces", action="store_true", help="also dream verified teacher traces")
    ap.add_argument("--new-credit", action="store_true", help="prefix credit as changed in ed874f2")
    ap.add_argument("--distance", type=int, default=0, help="questions per domain and epoch carrying the ColBERT distance (signal 2)")
    ap.add_argument("--gate", type=int, default=60, help="gate questions per domain and epoch")
    ap.add_argument("--n-judge", type=int, default=150, help="test questions per domain, reporting only")
    ap.add_argument("--bifs100", type=float, default=8.0, help="bifurcations allowed per 100 tokens on long traces")
    ap.add_argument("--gen-model", default="", help="copy of the host on a fast disk, for vLLM")
    ap.add_argument("--worlds", type=int, default=16, help="worlds whose traces the host writes")
    ap.add_argument("--max-num-seqs", type=int, default=192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"args_{args.phase}.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    t0 = time.time()
    globals()[f"phase_{args.phase}"](args, out)
    log(f"[{args.phase}] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
