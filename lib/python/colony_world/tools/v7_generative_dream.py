#!/usr/bin/env python3
"""V7 pilot: can a linear surrogate write verifiable solutions from the question alone? One command per gate.

Contract, thresholds and logged deviations: SPEC-SUENO-GENERATIVO-CONCEPTOS.md (sections 6 and 12).

    splits -> p0 -> extract -> surrogate -> train -> p01 -> p1 -> tau -> p2

Every phase writes a json report in `runs/v7-generative-dream/`; gates store `passed`. V6 artifacts are only read.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch  # noqa: E402

from colony_world.v3.concept_decoder_128 import K, ConceptDecoder128, train_decoder  # noqa: E402
from colony_world.v3.generative_dream import (  # noqa: E402
    MAX_BLOCKS, ConceptSpace, DreamGenerator, HostReader, LinearDreamSurrogate, block_spans, prompt_features,
)
from colony_world.v3.strict_verify import (  # noqa: E402
    MATH_VERIFIERS, accept, adjusted_pass_at_k, math_prediction, written_equalities,
)

V6 = ROOT / "runs/v6-unified-spiral/gen0"
OUT = ROOT / "runs/v7-generative-dream"
MODEL = str(ROOT / "runs/.models/qwen15")
CONCEPT_LAYER = 26
EOS = 151645
MATH = ("math500", "gsm8k_std")
MAX_TOK = MAX_BLOCKS * K
KS = (1, 4, 16, 64)
SEED = 7
TAUS = (0.25, 0.5, 0.75, 1.0)
ARMS = ("full", "swapped", "constant", "no_memory", "no_memory_refit")


def log(*a):
    print(*a, flush=True)


def save_json(name: str, d: Dict) -> Dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    return d


def load_json(name: str) -> Dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def v6_records() -> List[Dict]:
    return torch.load(V6 / "phase0_train_baseline.pt", map_location="cpu", weights_only=False, mmap=True)["records"]


def v6_harvest() -> List[Dict]:
    return torch.load(V6 / "phase2_dual_harvest.pt", map_location="cpu", weights_only=False, mmap=True)["rows"]


def ended(ids: Sequence[int]) -> bool:
    return bool(ids) and int(ids[-1]) == EOS


def strict_ok(rec: Dict, ids: Sequence[int], text: str, v6_ok: bool) -> bool:
    if rec["verifier"] in MATH_VERIFIERS:
        return accept(text, rec["answer"], rec["verifier"], ended=ended(ids))
    return bool(v6_ok) and ended(ids)          # code: the V6 flag already means "its tests passed"


def sign_flip_p(d: Sequence[float], n: int = 20000, seed: int = 0) -> float:
    """Two-sided paired permutation test on the mean of per-question differences."""
    x = torch.tensor([v for v in d if v != 0], dtype=torch.float64)
    if not len(x):
        return 1.0
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (n, len(x)), generator=g, dtype=torch.float64) * 2 - 1) @ x
    return float((1 + (s.abs() >= abs(float(x.sum())) - 1e-12).sum()) / (n + 1))


def boot_ci(d: Sequence[float], n: int = 10000, seed: int = 0) -> List[float]:
    x = torch.tensor(list(d), dtype=torch.float64)
    g = torch.Generator().manual_seed(seed)
    m = x[torch.randint(0, len(x), (n, len(x)), generator=g)].mean(1)
    return [float(m.quantile(q)) for q in (0.025, 0.975)]


# ================================================================ splits
def phase_splits(_a) -> None:
    """GATE halves, the EVO quarter nobody trains on, and the EVO tenth used to tune."""
    recs, tok = v6_records(), tokenizer()
    harvest = {r["qid"]: r for r in v6_harvest()}
    rng = random.Random(SEED)
    role: Dict[str, str] = {}
    known: Dict[str, bool] = {}
    for r in recs:
        g_ok = strict_ok(r, r["resp_ids"], tok.decode(r["resp_ids"], skip_special_tokens=True), r["ok"])
        cands = harvest[r["qid"]]["cands"] if r["qid"] in harvest else []
        known[r["qid"]] = g_ok or any(strict_ok(r, c["resp_ids"], c["text"], c["ok"]) for c in cands)
    counts: Dict[str, Dict[str, int]] = {}
    for d in sorted({r["domain"] for r in recs}):
        gate = [r["qid"] for r in recs if r["domain"] == d and r["split"] == "gate"]
        rng.shuffle(gate)
        for i, q in enumerate(gate):
            role[q] = "gate_sel" if i < len(gate) // 2 else "gate_report"
        kn = [r["qid"] for r in recs if r["domain"] == d and r["split"] == "evo" and known[r["qid"]]]
        rng.shuffle(kn)
        res = set(kn[:round(len(kn) / 4)])
        rest = [r["qid"] for r in recs if r["domain"] == d and r["split"] == "evo" and r["qid"] not in res]
        rng.shuffle(rest)
        val = set(rest[:round(len(rest) / 10)])
        role.update({q: "evo_reserved" for q in res}, **{q: "evo_val" if q in val else "evo_train" for q in rest})
        counts[d] = {k: sum(role[r["qid"]] == k for r in recs if r["domain"] == d)
                     for k in ("evo_train", "evo_val", "evo_reserved", "gate_sel", "gate_report")}
    save_json("splits.json", dict(seed=SEED, counts=counts, role=role, known_solution=known))
    log(json.dumps(counts, indent=1))


# ================================================================ P0
_HAND = [  # text, gold, verifier, ended, should be accepted
    ("The answer is 12.", "12", "boxed", True, False),
    ("So we get 7 and then 12", "12", "math_boxed", True, False),
    ("\\boxed{}", "12", "boxed", True, False),
    ("\\boxed{ }", "", "math_boxed", True, False),
    ("so \\boxed{12", "12", "boxed", True, False),
    ("\\boxed{12} wait, \\boxed{12", "12", "boxed", True, False),
    ("\\boxed{13} or maybe \\boxed{12}", "12", "boxed", True, False),
    ("\\boxed{12} or maybe \\boxed{13}", "12", "math_boxed", True, False),
    ("\\boxed{12}", "12", "boxed", False, False),
    ("\\boxed{3 or 12}", "12", "boxed", True, False),
    ("\\boxed{1, 5, 12}", "12", "boxed", True, False),
    ("\\boxed{12 + 0}", "0", "boxed", True, False),
    ("\\boxed{\\frac{1}{2} + 12}", "12", "boxed", True, False),
    ("\\boxed{13}", "12", "boxed", True, False),
    ("\\boxed{120}", "12", "math_boxed", True, False),
    ("\\boxed{x}", "12", "math_boxed", True, False),
    ("boxed 12", "12", "boxed", True, False),
    ("####12", "12", "boxed", True, False),
    ("\\boxed{B}", "B", "mcq", True, False),
    ("\\boxed{\\text{}}", "12", "math_boxed", True, False),
    ("\\boxed{12}", "12", "boxed", True, True),
    ("\\boxed{12.0}", "12", "boxed", True, True),
    ("\\boxed{\\$1,200}", "1200", "boxed", True, True),
    ("\\boxed{12 \\text{ apples}}", "12", "boxed", True, True),
    ("\\boxed{x = 12}", "12", "boxed", True, True),
    ("\\boxed {12}", "12", "boxed", True, True),
    ("first \\boxed{12}, so \\boxed{12}", "12", "boxed", True, True),
    ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}", "math_boxed", True, True),
    ("\\boxed{\\frac{1}{2}}", "0.5", "boxed", True, True),
    ("\\boxed{0.5}", "\\frac{1}{2}", "math_boxed", True, True),
    ("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left(3,\\frac{\\pi}{2}\\right)", "math_boxed", True, True),
    ("\\boxed{x^2 + 2x}", "x^2+2x", "math_boxed", True, True),
    ("\\boxed{50\\%}", "50", "boxed", True, True),
    ("\\boxed{-3}", "-3", "boxed", True, True),
    # malformed boxes written by the dreams themselves, or reported by the review of the pilot
    ("\\boxed{65=9}", "9", "boxed", True, False),
    ("\\boxed{65\n   \\text{ selling} = \\$9}", "9", "boxed", True, False),
    ("\\boxed{2+2=9}", "9", "boxed", True, False),
    ("\\boxed{x=5=9}", "9", "boxed", True, False),
    ("\\boxed{9+}", "9", "boxed", True, False),
    ("\\boxed{2.8.9}", "9", "boxed", True, False),
    ("\\boxed{65=9}", "9", "math_boxed", True, False),
    ("\\boxed{x=5=9}", "9", "math_boxed", True, False),
    ("\\boxed{x_1 = 9}", "9", "math_boxed", True, True),
    ("\\boxed{\\$9.50}", "9.5", "boxed", True, True),
    ("\\boxed{3/4}", "0.75", "boxed", True, True),
]


def phase_p0(_a) -> None:
    tok = tokenizer()
    hand = [dict(text=t, gold=g, verifier=v, ended=e, expected=x, got=accept(t, g, v, ended=e)) for t, g, v, e, x in _HAND]
    wrong = [h for h in hand if h["got"] != h["expected"]]

    dreams = torch.load(V6 / "phase1_dream_mtp_rescues.pt", map_location="cpu", weights_only=False)
    gold = {r["qid"]: r for r in v6_records()}
    v6 = []
    for split in ("evo", "gate"):
        for r in dreams[split]:
            t = tok.decode(r["resp_ids"], skip_special_tokens=True)
            g = gold[r["qid"]]
            v6.append(dict(qid=r["qid"], verifier=g["verifier"], has_box="\\boxed{" in t, ended=ended(r["resp_ids"]),
                           accepted=accept(t, g["answer"], g["verifier"], ended=ended(r["resp_ids"])), text=t))
    no_box = [x for x in v6 if not x["has_box"]]

    # host answers that V6 accepted, state a box and end by themselves (accidental extractions do not count as losses)
    keep = {d: [0, 0] for d in MATH}
    lost, cross = [], [0, 0]
    recs = [r for r in v6_records() if r["domain"] in MATH]
    texts = {r["qid"]: tok.decode(r["resp_ids"], skip_special_tokens=True) for r in recs}
    for d in MATH:
        rows = [r for r in recs if r["domain"] == d]
        for i, r in enumerate(rows):
            if r["ok"] and ended(r["resp_ids"]) and "\\boxed{" in texts[r["qid"]]:
                a = accept(texts[r["qid"]], r["answer"], r["verifier"], ended=True)
                keep[d][0] += a
                keep[d][1] += 1
                if not a:
                    lost.append(dict(qid=r["qid"], gold=r["answer"], tail=texts[r["qid"]][-120:]))
                # independent negatives: the same correct text against another question with a different answer
                o = rows[(i + 37) % len(rows)]
                if o["answer"].strip() != r["answer"].strip():
                    cross[0] += accept(texts[r["qid"]], o["answer"], r["verifier"], ended=True)
                    cross[1] += 1
    k, n = sum(v[0] for v in keep.values()), sum(v[1] for v in keep.values())
    passed = not wrong and len(no_box) == 4 and not any(x["accepted"] for x in no_box) and k / n >= 0.95
    rep = save_json("p0_report.json", dict(passed=passed, hand_cases=len(hand), hand_wrong=wrong, v6_dreams=v6,
                                           host_kept=k, host_n=n, host_by_domain=keep, host_lost=lost,
                                           cross_question_accepted=cross))
    log(f"[P0] hand cases {len(hand) - len(wrong)}/{len(hand)} | V6 dreams without box accepted "
        f"{sum(x['accepted'] for x in no_box)}/{len(no_box)} (all five: {[(x['qid'], x['accepted']) for x in v6]}) | host kept {k}/{n} | "
        f"wrong-question answers accepted {cross[0]}/{cross[1]} | passed={rep['passed']}")
    for w in wrong + lost:
        log("   ", w)


# ================================================================ confirmation set
def phase_reserve(a) -> None:
    """Freeze up to 300 never-used math questions the host fails (strict verifier, greedy, same limits as phase 0)."""
    import hashlib

    from colony_world.benchmarks import STANDARD_MATH_SUFFIX, _format_math500_row
    from colony_world.tools.v6_unified_spiral import MAX_MODEL_LEN, _cleanup_gpu, _encode_chat, _make_vllm
    if (OUT / "confirmation_set.json").exists():
        log("[reserve] already frozen")
        return
    pool = json.loads(Path(a.inp).read_text(encoding="utf-8"))
    items = []
    for x in pool:
        if x["domain"] == "math500":
            it = _format_math500_row(dict(problem=x["q"], solution=x["solution"], level=x["level"], type=x["type"]), 0)
            if not it["answer"]:
                continue
            row = dict(domain="math500", prompt=it["prompt"], answer=it["answer"], verifier="math_boxed")
        elif x["idx"] >= 6960:
            row = dict(domain="gsm8k_std", prompt=f"{x['q'].strip()}\n{STANDARD_MATH_SUFFIX}",
                       answer=x["answer"].split("####")[-1].strip().replace(",", ""), verifier="boxed")
        else:
            continue
        items.append(dict(row, sha256=hashlib.sha256(x["q"].strip().encode()).hexdigest()))
    eng, tok = _make_vllm(MODEL, beta=0.0, max_num_seqs=128, top_k=20)
    try:
        enc = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - 768 - 32)
        outs = eng.generate_routed(enc, [(None, 0.0)] * len(items), n=1, temperature=0.0, max_tokens=768, eos_id=EOS)
        outs = outs[0] if isinstance(outs, tuple) else outs
    finally:
        eng.release()
        _cleanup_gpu()
    fails = []
    for x, o, e in zip(items, outs, enc):
        ids = [int(t) for t in o[0][0]]
        x["host_ok"] = accept(tok.decode(ids, skip_special_tokens=True), x["answer"], x["verifier"], ended=ended(ids))
        if not x["host_ok"]:
            fails.append(dict(x, prompt_ids=[int(t) for t in e[0]]))
    rng = random.Random(SEED)
    rng.shuffle(fails)
    keep = fails[:300]
    n = {m: [sum(x["domain"] == m for x in keep), sum(x["domain"] == m for x in fails), sum(x["domain"] == m for x in items)] for m in MATH}
    save_json("confirmation_set.json", dict(
        criterion="host greedy, 768 tokens, fails strict_verify.accept; question text absent from every stored run "
                  "(literal phrase search over runs/), gsm8k rows only from train index 6960 on",
        limitation="runs that used a question without storing its text cannot be ruled out",
        kept_failed_candidates=n, questions=keep))
    log("[reserve] kept / failed / candidates", n)


# ================================================================ extract
def phase_extract(_a) -> None:
    """Host activations at the concept layer: question memories, and block means of the EVO traces."""
    t0 = time.time()
    role = load_json("splits.json")["role"]
    recs = {r["qid"]: r for r in v6_records()}
    traces: List[Dict] = []
    for r in recs.values():
        if role[r["qid"]] in ("evo_train", "evo_val"):
            traces.append(dict(qid=r["qid"], ids=r["resp_ids"], role=role[r["qid"]]))
    for r in v6_harvest():
        if role[r["qid"]] in ("evo_train", "evo_val"):
            traces += [dict(qid=r["qid"], ids=c["resp_ids"], role=role[r["qid"]]) for c in r["cands"]]
    seen, keep = set(), []
    for t in traces:
        ids = [int(x) for x in t["ids"][:MAX_TOK]]
        key = (t["qid"], tuple(ids))
        if len(ids) >= 17 and key not in seen:
            seen.add(key)
            keep.append(dict(t, ids=ids, ended=ended(ids)))
    for r in recs.values():
        if role[r["qid"]] == "gate_sel" and r["domain"] in MATH and 17 <= len(r["resp_ids"]) <= MAX_TOK:
            keep.append(dict(qid=r["qid"], ids=[int(x) for x in r["resp_ids"]], role="gate_sel", ended=ended(r["resp_ids"])))
    qids = sorted({t["qid"] for t in keep} | {q for q, x in role.items() if x in ("gate_sel", "evo_val") and recs[q]["domain"] in MATH})
    pids = {q: [int(x) for x in recs[q]["prompt_ids"]] for q in qids}
    first = pids[qids[0]]
    n_header = next(i for i in range(len(first)) if any(p[i] != first[i] for p in pids.values()))
    host = HostReader(MODEL, CONCEPT_LAYER)

    def batches(rows, length, budget=16384):
        rows = sorted(rows, key=length)
        cur: List = []
        for r in rows:
            if cur and (len(cur) + 1) * length(r) > budget:
                yield cur
                cur = []
            cur.append(r)
        yield cur

    prompts = {}
    for b in batches(qids, lambda q: len(pids[q])):
        for q, h in zip(b, host([pids[q] for q in b])):
            prompts[q] = dict(h=h[-256:].to(torch.float16).cpu(), feats=prompt_features(h, n_header).cpu(), last=pids[q][-1])
    log(f"[extract] {len(prompts)} questions, header {n_header} tokens, {time.time() - t0:.0f}s")
    for b in batches(keep, lambda t: len(pids[t["qid"]]) + len(t["ids"])):
        for t, h in zip(b, host([pids[t["qid"]] + t["ids"] for t in b])):
            r = h[len(pids[t["qid"]]):].float()
            t["c_raw"] = torch.stack([r[a:e].mean(0) for a, e in block_spans(len(r))]).to(torch.float16).cpu()
    torch.save(dict(prompts=prompts, traces=keep, n_header=n_header), OUT / "extract.pt")
    n = defaultdict(int)
    for t in keep:
        n[t["role"]] += 1
    save_json("extract_report.json", dict(traces=dict(n), questions=len(prompts), blocks=sum(len(t["c_raw"]) for t in keep),
                                          n_header=n_header, seconds=time.time() - t0))
    log(f"[extract] traces {dict(n)}, {time.time() - t0:.0f}s")


def load_extract() -> Dict:
    return torch.load(OUT / "extract.pt", map_location="cpu", weights_only=False, mmap=True)


# ================================================================ surrogate
def phase_surrogate(_a) -> None:
    d = load_extract()
    tr = [t for t in d["traces"] if t["role"] == "evo_train"]
    va = [t for t in d["traces"] if t["role"] == "evo_val"]
    space = ConceptSpace.fit(torch.cat([t["c_raw"] for t in tr]).cuda())
    enc = lambda rows: [(t["qid"], space.encode(t["c_raw"].cuda()), t["ended"]) for t in rows]  # noqa: E731
    sur = LinearDreamSurrogate.fit(space, d["n_header"], {q: p["feats"] for q, p in d["prompts"].items()}, enc(tr), enc(va))
    torch.save(sur.state_dict(), OUT / "surrogate.pt")
    save_json("surrogate_report.json", sur.info)
    log("[surrogate]", json.dumps(sur.info, indent=1))


def load_surrogate(device="cuda") -> LinearDreamSurrogate:
    return LinearDreamSurrogate.from_state_dict(torch.load(OUT / "surrogate.pt", weights_only=False)).to(device)


# ================================================================ decoder
def host_embeddings() -> Tuple[torch.Tensor, torch.Tensor]:
    from safetensors import safe_open
    with safe_open(f"{MODEL}/model.safetensors", "pt") as f:
        e = f.get_tensor("model.embed_tokens.weight")
        h = f.get_tensor("lm_head.weight") if "lm_head.weight" in f.keys() else e
    return e, h


def decoder_rows(d: Dict, roles: Sequence[str], sur: LinearDreamSurrogate, kind: str) -> Tuple[List[Dict], Dict]:
    rows = []
    for t in d["traces"]:
        if t["role"] in roles:
            z = t["c_raw"].float() if kind == "1536" else sur.space.encode(t["c_raw"].to(sur.W.device)).cpu()
            rows.append(dict(qid=t["qid"], z=z, resp=torch.tensor(t["ids"]), prompt_last=d["prompts"][t["qid"]]["last"], ended=t["ended"]))
    qs = {r["qid"] for r in rows}
    prompts = {q: dict(h=p["h"], p=sur.prompt_summary(p["feats"].to(sur.W.device)).cpu()) for q, p in d["prompts"].items() if q in qs}
    return rows, prompts


def phase_train(a) -> None:
    d, sur = load_extract(), load_surrogate()
    tr, ptr = decoder_rows(d, ["evo_train"], sur, a.concept)
    va, pva = decoder_rows(d, ["evo_val"], sur, a.concept)
    vocab = sorted(set(range(20000)) | {EOS} | {int(x) for r in tr for x in r["resp"].tolist()})
    torch.manual_seed(42)
    dec = ConceptDecoder128(torch.tensor(vocab), d_concept=int(a.concept), ctx_len=a.ctx, eos_id=EOS).cuda()
    dec.attach_host(*host_embeddings())
    log(f"[train] concept={a.concept} ctx={a.ctx} traces {len(tr)}/{len(va)} vocab {len(vocab)}")
    m = train_decoder(dec, tr, va, {**ptr, **pva}, epochs=a.epochs, log=log)
    name = f"decoder_{a.concept}_ctx{a.ctx}"
    dec.save(OUT / f"{name}.pt", metrics=m)
    save_json(f"{name}_train.json", dict(m, vocab=len(vocab), peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30))
    log(f"[train] best epoch {m['best_epoch']} val acc {m['best_val_acc']:.4f} in {m['seconds']:.0f}s")


def load_decoder(name: str) -> ConceptDecoder128:
    return ConceptDecoder128.load(OUT / f"{name}.pt").attach_host(*host_embeddings())


# ================================================================ P0.1 autonomy
def _dream_from_questions(inp: Dict, decoder: str) -> Dict:
    host = HostReader(MODEL, CONCEPT_LAYER)
    h = [host([ids])[0] for ids in inp["prompt_ids"]]
    gen = DreamGenerator(load_surrogate(), load_decoder(decoder))
    z, toks = gen.generate(inp["prompt_ids"], h, seed=inp["seed"], n_paths=inp["n_paths"], tau=inp["tau"], n_blocks=inp["n_blocks"])
    out = dict(z=z.cpu(), toks=toks.cpu(), reads=host.n_reads)
    del host, gen, h, z, toks
    gc.collect()                       # the host's hook is a reference cycle: free it before the next one is loaded
    torch.cuda.empty_cache()
    return out


def phase_p01_worker(a) -> None:
    """Isolated process: sees a file with question tokens, seed and budget, plus the frozen parameters."""
    inp = json.loads(Path(a.inp).read_text())
    assert set(inp) == {"prompt_ids", "seed", "n_paths", "tau", "n_blocks"}
    torch.save(_dream_from_questions(inp, a.decoder), a.out)


def phase_p01(a) -> None:
    role = load_json("splits.json")["role"]
    recs = [dict(r) for r in v6_records() if role[r["qid"]] == "gate_sel" and r["domain"] in MATH][:12]
    budget = dict(seed=11, n_paths=8, tau=0.5, n_blocks=24)

    def run(rows):
        return _dream_from_questions(dict(prompt_ids=[[int(x) for x in r["prompt_ids"]] for r in rows], **budget), a.decoder)

    base = run(recs)
    rng = random.Random(0)
    scr = [dict(r) for r in recs]
    order = list(range(len(scr)))
    rng.shuffle(order)
    for r, j in zip(scr, order):               # swap or erase everything stored about the answer
        r.update(answer=recs[j]["answer"][::-1], resp_ids=recs[j]["resp_ids"][: rng.randint(1, 40)], text="", ok=not r["ok"],
                 token_entropies=None, proprio_stats=None, concept_beats=None, max_new_tokens=1)
    alt = run(scr)
    inp, out = OUT / "_p01_in.json", OUT / "_p01_out.pt"
    inp.write_text(json.dumps(dict(prompt_ids=[[int(x) for x in r["prompt_ids"]] for r in recs], **budget)))
    subprocess.run([sys.executable, __file__, "p01_worker", "--inp", str(inp), "--out", str(out), "--decoder", a.decoder], check=True)
    iso = torch.load(out)
    inp.unlink()
    out.unlink()
    same = lambda x, y: bool(torch.equal(x["z"], y["z"]) and torch.equal(x["toks"], y["toks"]))  # noqa: E731

    # Causality of the concept map: changing the end of a real trace must not touch the blocks before the change.
    host, space = HostReader(MODEL, CONCEPT_LAYER), load_surrogate().space
    worst, checked = 0.0, 0
    for r in [r for r in recs if len(r["resp_ids"]) >= 64][:8]:
        p, y = [int(x) for x in r["prompt_ids"]], [int(x) for x in r["resp_ids"][:128]]
        cut = len(y) // 2 // K
        y2 = y[:cut * K] + [rng.randrange(20000) for _ in y[cut * K:]]
        enc = lambda ids: space.encode(torch.stack([b.float().mean(0) for b in host([p + ids])[0][len(p):].split(K)]))  # noqa: E731,B023
        z1, z2 = enc(y), enc(y2)
        worst = max(worst, float((z1[:cut] - z2[:cut]).abs().max()))
        assert float((z1[cut:] - z2[cut:]).abs().max()) > 0
        checked += cut
    rep = dict(questions=len(recs), scrambled_records_identical=same(base, alt), isolated_process_identical=same(base, iso),
               host_reads_per_question=iso["reads"] / len(recs), prefix_blocks_checked=checked, prefix_max_abs_change=worst,
               different_questions_differ=not torch.equal(base["z"][0], base["z"][1]), decoder=a.decoder)
    rep["passed"] = bool(rep["scrambled_records_identical"] and rep["isolated_process_identical"]
                         and rep["host_reads_per_question"] == 1 and worst == 0 and rep["different_questions_differ"])
    save_json("p01_report.json", rep)
    log("[P0.1]", json.dumps(rep, indent=1))


# ================================================================ P1
def phase_p1(a) -> None:
    tok, d, sur = tokenizer(), load_extract(), load_surrogate()
    recs = {r["qid"]: r for r in v6_records()}
    kind = a.decoder.split("_")[1]
    dec = load_decoder(a.decoder)
    rows, prompts = decoder_rows(d, ["gate_sel"], sur, kind)
    rows = [r for r in rows if accept(tok.decode(r["resp"], skip_special_tokens=True), recs[r["qid"]]["answer"],
                                      recs[r["qid"]]["verifier"], ended=r["ended"])]
    rows.sort(key=lambda r: len(r["z"]))
    res: Dict[str, Any] = dict(decoder=a.decoder, denominator={m: sum(recs[r["qid"]]["domain"] == m for r in rows) for m in MATH},
                               denominator_qids=[r["qid"] for r in rows])
    cov = torch.isin(torch.cat([r["resp"] for r in rows]), dec.vocab_ids.cpu()).float()
    res["vocab_coverage"] = float(cov.mean())
    res["rows"] = []
    for mode in ("causal", "parallel"):
        got = {}
        for i in range(0, len(rows), 32):
            b = rows[i:i + 32]
            T = max(len(r["z"]) for r in b)
            z = torch.zeros(len(b), 1, T, int(kind))
            for j, r in enumerate(b):
                z[j, 0, :len(r["z"])] = r["z"]
            out = dec.decode([prompts[r["qid"]]["h"] for r in b], z.cuda(), torch.stack([prompts[r["qid"]]["p"] for r in b]).cuda(),
                             [r["prompt_last"] for r in b], mode=mode, n_blocks=torch.tensor([len(r["z"]) for r in b]))
            for j, r in enumerate(b):
                g = recs[r["qid"]]
                t = tok.decode(out[j, 0], skip_special_tokens=True)
                e = bool(dec.ended[j, 0])
                got[r["qid"]] = accept(t, g["answer"], g["verifier"], ended=e)
                res["rows"].append(dict(qid=r["qid"], mode=mode, accepted=got[r["qid"]], ended=e, n_blocks=len(r["z"]), text=t))
        res[mode] = dict(accepted=sum(got.values()), n=len(got), rate=sum(got.values()) / len(got),
                         by_domain={m: [sum(v for q, v in got.items() if recs[q]["domain"] == m), res["denominator"][m]] for m in MATH},
                         upto_256=[sum(got[r["qid"]] for r in rows if len(r["resp"]) <= 256), sum(len(r["resp"]) <= 256 for r in rows)],
                         ended=sum(x["ended"] for x in res["rows"] if x["mode"] == mode))
    res["passed"] = res["causal"]["rate"] >= 0.5 if kind == "128" else None      # 1536 is only a ceiling, not a gate
    save_json(f"p1_{a.decoder}.json", res)
    log(f"[P1] {a.decoder}", json.dumps({k: v for k, v in res.items() if k not in ("rows", "denominator_qids")}, indent=1))


# ================================================================ dreams (tau, P2, P4)
def dream_arm(gen: DreamGenerator, tok, qs: List[Dict], h: Dict[str, torch.Tensor], arm: str, tau: float, seed: int,
              golds: Dict[str, List[Tuple[str, str]]], *, n_paths: int = 64, q_batch: int = 8, mode: str = "causal") -> Dict:
    """One arm over a question list. `golds[domain]`: (qid, answer) of every question of that domain in the split."""
    order = sorted(range(len(qs)), key=lambda i: (qs[i]["domain"], len(qs[i]["prompt_ids"])))
    qs = [qs[i] for i in order]
    t_gen = t_ver = 0.0
    n_tok = 0
    out = []
    for m in MATH:                                       # swaps stay inside a domain, so batches do too
        dom = [q for q in qs if q["domain"] == m]
        for i in range(0, len(dom), q_batch):
            b = dom[i:i + q_batch]
            donors = None
            if arm == "swapped":                         # dreamed for the question half a domain away
                donors = [dom[(i + j + len(dom) // 2) % len(dom)] for j in range(len(b))]
            torch.cuda.synchronize()
            t0 = time.time()
            if donors is None:
                _, toks = gen.generate([q["prompt_ids"] for q in b], [h[q["qid"]] for q in b], seed=seed, n_paths=n_paths,
                                       tau=tau, arm=arm, mode=mode)
            else:
                z = torch.stack([gen.concepts(q["prompt_ids"], h[q["qid"]], seed=seed, n_paths=n_paths, tau=tau)[0] for q in donors])
                p = torch.stack([gen.concepts(q["prompt_ids"], h[q["qid"]], seed=seed, n_paths=1, tau=tau, n_blocks=1)[1] for q in b])
                toks = gen.dec.decode([h[q["qid"]][-gen.max_prompt:] for q in b], z, p, [q["prompt_ids"][-1] for q in b], mode=mode)
            end = gen.dec.ended.cpu()
            toks = toks.cpu()
            torch.cuda.synchronize()
            t_gen += time.time() - t0
            t0 = time.time()
            for j, q in enumerate(b):
                n_tok += int((toks[j] != EOS).sum() + end[j].sum())
                texts = tok.batch_decode(toks[j], skip_special_tokens=True)
                preds = [math_prediction(t, q["verifier"], ended=bool(e)) for t, e in zip(texts, end[j])]
                others = [g for qid, g in golds[m] if qid != q["qid"]]
                sc = adjusted_pass_at_k(preds, q["answer"], others, q["verifier"], [k for k in KS if k <= n_paths])
                out.append(dict(qid=q["qid"], domain=m, score=sc, ended=int(end[j].sum()), stated=sum(p is not None for p in preds),
                                distinct_answers=len({p for p in preds if p is not None}), n_paths=n_paths, preds=preds, texts=texts))
            t_ver += time.time() - t0
    return dict(arm=arm, tau=tau, rows=sorted(out, key=lambda r: r["qid"]), seconds_generate=t_gen, seconds_verify=t_ver, tokens=n_tok)


def summarize(r: Dict) -> Dict:
    rows = r["rows"]
    n = len(rows)
    s = {f"{f}@{k}": sum(x["score"][k][f] for x in rows) / n for k in rows[0]["score"] for f in ("raw", "chance", "adj")}
    tot = sum(x["n_paths"] for x in rows)
    return dict(arm=r["arm"], tau=r["tau"], n=n, **s, ended=sum(x["ended"] for x in rows) / tot, stated=sum(x["stated"] for x in rows) / tot,
                distinct_answers=sum(x["distinct_answers"] for x in rows) / n, seconds_generate=r["seconds_generate"],
                seconds_verify=r["seconds_verify"], tokens=r["tokens"], tok_per_s=r["tokens"] / max(1e-9, r["seconds_generate"]))


def _questions(role_name: str, tok) -> Tuple[List[Dict], Dict[str, List[Tuple[str, str]]]]:
    """Math questions of a split that the host solves, and every answer of the split for the chance control."""
    role = load_json("splits.json")["role"]
    recs = [r for r in v6_records() if role[r["qid"]] == role_name and r["domain"] in MATH]
    golds: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for r in recs:
        golds[r["domain"]].append((r["qid"], r["answer"]))
    qs = [dict(qid=r["qid"], domain=r["domain"], prompt_ids=[int(x) for x in r["prompt_ids"]], answer=r["answer"], verifier=r["verifier"])
          for r in recs if strict_ok(r, r["resp_ids"], tok.decode(r["resp_ids"], skip_special_tokens=True), r["ok"])]
    return qs, golds


def _read_questions(qs: List[Dict]) -> Tuple[Dict[str, torch.Tensor], float]:
    host = HostReader(MODEL, CONCEPT_LAYER)
    host([qs[0]["prompt_ids"]])
    torch.cuda.synchronize()
    t0 = time.time()
    h = {q["qid"]: host([q["prompt_ids"]])[0].clone() for q in qs}
    torch.cuda.synchronize()
    dt = time.time() - t0
    del host
    gc.collect()
    torch.cuda.empty_cache()
    return h, dt


def phase_tau(a) -> None:
    """tau is chosen on EVO only, by adjusted Pass@64 of the full generator, before P2 is looked at."""
    tok = tokenizer()
    qs, golds = _questions("evo_val", tok)
    h, _ = _read_questions(qs)
    gen = DreamGenerator(load_surrogate(), load_decoder(a.decoder))
    res = []
    for tau in TAUS:
        r = dream_arm(gen, tok, qs, h, "full", tau, SEED, golds)
        res.append(summarize(r))
        log("[tau]", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res[-1].items()}))
        with gzip.open(OUT / f"tau_{tau}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False)
    best = max(res, key=lambda s: (s["adj@64"], s["adj@16"], -s["tau"]))
    save_json("tau_report.json", dict(decoder=a.decoder, n=len(qs), grid=res, tau=best["tau"]))
    log(f"[tau] chosen {best['tau']} on {len(qs)} EVO questions")


def phase_p2(a) -> None:
    tok = tokenizer()
    tau = load_json("tau_report.json")["tau"]
    qs, golds = _questions("gate_sel", tok)
    protocol = dict(decoder=a.decoder, tau=tau, seed=SEED, mode="causal", n_paths=64, arms=ARMS, qids=sorted(q["qid"] for q in qs))
    save_json("p2_protocol.json", protocol)            # frozen before any dream is generated
    h, t_read = _read_questions(qs)
    gen = DreamGenerator(load_surrogate(), load_decoder(a.decoder))
    runs = {}
    for arm in ARMS:
        runs[arm] = dream_arm(gen, tok, qs, h, arm, tau, SEED, golds)
        with gzip.open(OUT / f"p2_{arm}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(runs[arm], f, ensure_ascii=False)
        s = summarize(runs[arm])
        log("[P2]", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}))
    par = summarize(dream_arm(gen, tok, qs, h, "full", tau, SEED, golds, mode="parallel"))
    full = {r["qid"]: r for r in runs["full"]["rows"]}
    cmp = {}
    for arm in ARMS[1:]:
        o = {r["qid"]: r for r in runs[arm]["rows"]}
        diff = [full[q]["score"][64]["adj"] - o[q]["score"][64]["adj"] for q in full]
        cmp[arm] = dict(diff=sum(diff) / len(diff), ci95=boot_ci(diff), p=sign_flip_p(diff),
                        only_full=sum(full[q]["score"][64]["raw"] > o[q]["score"][64]["raw"] for q in full),
                        only_other=sum(full[q]["score"][64]["raw"] < o[q]["score"][64]["raw"] for q in full),
                        ended_diff=sum((full[q]["ended"] - o[q]["ended"]) / 64 for q in full) / len(full))
    s = summarize(runs["full"])
    beats = lambda x: x["diff"] > 0 and x["p"] < 0.05  # noqa: E731
    hits = [(q, i, t) for q, r in full.items() for i, (p, t) in enumerate(zip(r["preds"], r["texts"]))
            if p is not None and accept(t, next(x["answer"] for x in qs if x["qid"] == q), next(x["verifier"] for x in qs if x["qid"] == q), ended=True)]
    eq = [written_equalities(t) for _, _, t in hits]
    cost = dict(host_read_s=t_read, generate_s=s["seconds_generate"], verify_s=s["seconds_verify"], tok_per_s=s["tok_per_s"],
                solved_adjusted=s["adj@64"] * len(qs),
                solved_per_minute=s["adj@64"] * len(qs) / ((t_read + s["seconds_generate"] + s["seconds_verify"]) / 60),
                parallel=par, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    rep = dict(protocol, passed=bool(s["adj@64"] >= 0.20 and beats(cmp["swapped"]) and beats(cmp["constant"])),
               memory_helps=beats(cmp["no_memory"]) and beats(cmp["no_memory_refit"]),
               arms_summary={arm: summarize(r) for arm, r in runs.items()},
               by_domain={arm: {m: summarize(dict(r, rows=[x for x in r["rows"] if x["domain"] == m])) for m in MATH} for arm, r in runs.items()},
               full_minus=cmp, correct_paths=len(hits), correct_paths_with_false_equality=sum(b > 0 for b, _ in eq),
               correct_paths_with_equalities=sum(t > 0 for _, t in eq), samples=[dict(qid=q, path=i, text=t) for q, i, t in hits[:12]], p4_cost=cost)
    save_json("p2_report.json", rep)
    log("[P2]", json.dumps({k: v for k, v in rep.items() if k not in ("qids", "samples", "by_domain")}, indent=1))


def phase_rescore(_a) -> None:
    """Scores the stored texts again with the current verifier. The original files are left as they are."""
    tok = tokenizer()
    recs = {r["qid"]: r for r in v6_records()}
    rep: Dict = dict(p1={}, tau=[], p2={})
    for f in ("p1_decoder_128_ctx1", "p1_decoder_1536_ctx1"):
        d = load_json(f + ".json")
        for mode in ("causal", "parallel"):
            rows = [r for r in d["rows"] if r["mode"] == mode]
            ok = [accept(r["text"], recs[r["qid"]]["answer"], recs[r["qid"]]["verifier"], ended=r["ended"]) for r in rows]
            rep["p1"][f"{f} {mode}"] = dict(before=sum(r["accepted"] for r in rows), after=sum(ok), n=len(rows))

    def again(name, golds):
        with gzip.open(OUT / f"{name}.json.gz", "rt", encoding="utf-8") as f:
            run = json.load(f)
        for r in run["rows"]:
            v = recs[r["qid"]]["verifier"]
            r["preds"] = [None if p is None else math_prediction(t, v, ended=True) for p, t in zip(r["preds"], r["texts"])]
            r["stated"] = sum(p is not None for p in r["preds"])
            r["score"] = adjusted_pass_at_k(r["preds"], recs[r["qid"]]["answer"], [g for q, g in golds[r["domain"]] if q != r["qid"]], v, KS)
        return run

    qv, gv = _questions("evo_val", tok)
    qg, gg = _questions("gate_sel", tok)
    old = load_json("p2_report.json")
    rep["same_questions"] = sorted(q["qid"] for q in qg) == old["qids"]
    keys = ("raw@64", "chance@64", "adj@64", "stated")
    for t in TAUS:
        rep["tau"].append(dict(tau=t, **{k: summarize(again(f"tau_{t}", gv))[k] for k in keys}))
    runs = {arm: again(f"p2_{arm}", gg) for arm in ARMS}
    full = {r["qid"]: r["score"][64] for r in runs["full"]["rows"]}
    for arm in ARMS:
        s = summarize(runs[arm])
        rep["p2"][arm] = dict({k: s[k] for k in keys}, adj64_before=old["arms_summary"][arm]["adj@64"])
        if arm != "full":
            o = {r["qid"]: r["score"][64] for r in runs[arm]["rows"]}
            rep["p2"][arm]["p_vs_full"] = sign_flip_p([full[q]["adj"] - o[q]["adj"] for q in full])
    save_json("rescore_report.json", rep)
    log("[rescore]", json.dumps(rep, indent=1))


PHASES = dict(rescore=phase_rescore, splits=phase_splits, p0=phase_p0, reserve=phase_reserve, extract=phase_extract, surrogate=phase_surrogate, train=phase_train, p01=phase_p01,
              p01_worker=phase_p01_worker, p1=phase_p1, tau=phase_tau, p2=phase_p2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--decoder", default="decoder_128_ctx1")
    ap.add_argument("--concept", default="128", choices=["128", "1536"])
    ap.add_argument("--ctx", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--inp")
    ap.add_argument("--out")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PHASES[a.phase](a)


if __name__ == "__main__":
    main()
