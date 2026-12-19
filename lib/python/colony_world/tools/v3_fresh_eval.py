#!/usr/bin/env python3
"""Frozen-bundle evaluation of the V3 Null-Expert MoE / MoLE on questions the MoE line never used, with per-question logs.

The 3,650 questions of `EVAL_SPECS` were reused through every V3 iteration, so a p-value on them is optimistic.
This tool trains and tunes nothing: it loads two finished bundles (`mole`, `v33`) and runs them on fresh questions.

Arms (one vLLM engine, greedy, same prompts and limits as `v3_train_concept_mole.py --phase eval_live`):
  base_a       host from scratch (reference)
  base_b       host from scratch again            -> vLLM noise floor
  base_split   host through the MoE path, nothing routed (12-token draft + continuation) -> noise of the null path
  mole         end-to-end MoLE bundle, live routing
  v33          V3.3 bundle (K-Means + advantage router), live routing
  expert_null  MoLE expert k* on the questions MoLE did NOT route -> what the router left on the table / avoided
  wrong        expert (k*+1)%E on the routed questions            -> is the specialisation real?
  rand         expert k* with the rows of every lora_B permuted, on the routed questions (same norm and rank,
               scrambled output direction)                        -> does any perturbation of that size do it?

Phases: `run` (resumable per domain, writes `records/<domain>.jsonl`) and `analyze` (no GPU; `summary.json`, `summary.md`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

RUNS = ROOT / "runs"
DOMAINS = ["gsm8k_std", "gsm_symbolic_calc", "math", "mbpp", "mmlu_pro", "arc_challenge", "commonsense_qa", "C"]

# Fixed before the first run; `analyze` applies it as written.
DECISION_RULE = dict(
    primary="mole vs base_a, pooled over the 7 non-C domains, net = gained - lost",
    test="two-sided sign-flip permutation over clusters (gsm_symbolic: template; other domains: question)",
    confirmed="net > 0 and p < 0.05 against base_a AND against base_b",
    safeguard="C: no more lost answers than base_b loses against base_a",
    mechanism="mole beats rand on the routed questions (p < 0.05); otherwise the gain is not attributable to what was learned",
    caveats=[
        "one training seed per bundle",
        "mbpp: only 90 fresh questions, and v33 calibrated its router on them (excluded from v33 totals)",
        "gsm8k_std test[500:1319] was used by the earlier two-organ colony work, never by the MoE line",
        "gsm_symbolic: same 100 templates as the old test, different instances",
    ],
)


# ---------------------------------------------------------------- fresh questions

def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def _used_prompts() -> Set[str]:
    """Every prompt the MoE line trained on, calibrated on or evaluated on (normalised)."""
    import torch
    from colony_world.benchmarks import load_benchmark
    from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS
    from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
    used: Set[str] = set()
    for d, n in EVAL_SPECS:
        used.update(_norm(it["prompt"]) for it in load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n)["reserved"][:n])
    for d, n, *_ in SCALED_TRAIN_SPECS:
        used.update(_norm(it["prompt"]) for it in load_benchmark(d, n_life=n, n_holdout=0, n_reserved=250 if d == "C" else 500)["life"][:n])
    rv = RUNS / "v3-moe-adv-router" / "router_val_data.pt"
    used.update(_norm(r["prompt"]) for r in torch.load(rv, map_location="cpu", weights_only=False, mmap=True)["rows"])
    return used


def build_fresh(limit: int = 0) -> Dict[str, List[Dict[str, Any]]]:
    from colony_world.benchmarks import (
        _fetch_hf_rows, _fetch_hf_rows_strided, _format_math500_row, _format_mbpp_row, _format_mmlu_pro_row, load_benchmark,
    )
    raw: Dict[str, List[Dict[str, Any]]] = {}
    raw["gsm8k_std"] = load_benchmark("gsm8k_std", n_life=1, n_holdout=0, n_reserved=1319)["reserved"][500:]
    # Ordered by (instance, template): the old test is instances 0-3; take 8 later instances of the 100 templates.
    gs = load_benchmark("gsm_symbolic_calc", n_life=1, n_holdout=0, n_reserved=1800)["reserved"][1000:1800]
    raw["gsm_symbolic_calc"] = [dict(it, cluster="tmpl" + it["id"].split("/")[1].rsplit("_", 1)[0]) for it in gs]
    m = _fetch_hf_rows_strided("qwedsacf/competition_math", "default", "train", [i * 1000 + 600 for i in range(12)], 50)
    m500 = {_norm(r["problem"]) for r in _fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", 500)}
    raw["math"] = [it for it in (_format_math500_row(r, i, "math") for i, r in enumerate(m) if _norm(r["problem"]) not in m500) if it["answer"]]
    raw["mbpp"] = [_format_mbpp_row(r, i) for i, r in enumerate(_fetch_hf_rows("google-research-datasets/mbpp", "full", "validation", 90))]
    mp = _fetch_hf_rows_strided("TIGER-Lab/MMLU-Pro", "default", "test", [i * 1000 + 700 for i in range(12)], 60)
    raw["mmlu_pro"] = [_format_mmlu_pro_row(r, i) for i, r in enumerate(mp)]
    raw["arc_challenge"] = load_benchmark("arc_challenge", n_life=1, n_holdout=0, n_reserved=1172)["reserved"][500:]
    raw["commonsense_qa"] = load_benchmark("commonsense_qa", n_life=1, n_holdout=0, n_reserved=1221)["reserved"][500:]
    raw["C"] = load_benchmark("C", n_life=1, n_holdout=0, n_reserved=500)["reserved"][250:]

    used = _used_prompts()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for d in DOMAINS:
        keep, seen, n_used, n_dup = [], set(), 0, 0
        for it in raw[d]:
            k = _norm(it["prompt"])
            # mbpp validation calibrated the v33 router only: kept, and flagged in DECISION_RULE. C prompts repeat by design.
            if k in used and d not in ("mbpp", "C"):
                n_used += 1
                continue
            if k in seen:
                n_dup += 1
                continue
            seen.add(k)
            keep.append(dict(it, domain=d, cluster=it.get("cluster", it["id"])))
        if d == "C":
            n_used = sum(_norm(it["prompt"]) in used for it in keep)
        print(f"  [fresh] {d:18s} {len(raw[d]):4d} rows -> {len(keep):4d} kept (already used: {n_used}{' (kept)' if d == 'C' else ' dropped'}, duplicates: {n_dup})", flush=True)
        out[d] = keep[:limit] if limit else keep
    return out


# ---------------------------------------------------------------- run

def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def _make_rand_adapters(src: Dict[int, Path], dst: Path, seed: int) -> Dict[int, Path]:
    """Same A, same norm and rank, but every lora_B writes to permuted output coordinates."""
    import shutil
    import torch
    from safetensors.torch import load_file, save_file
    out = {}
    for k, p in src.items():
        d = dst / f"expert_c{k}"
        out[k] = d
        if (d / "adapter_model.safetensors").exists() and (d / "adapter_config.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(seed + k)
        sd = load_file(str(p / "adapter_model.safetensors"))
        sd = {n: (t[torch.randperm(t.shape[0], generator=g)].contiguous() if "lora_B" in n else t) for n, t in sd.items()}
        save_file(sd, str(d / "adapter_model.safetensors"))
        shutil.copy(p / "adapter_config.json", d / "adapter_config.json")
    return out


def phase_run(args, out: Path) -> None:
    import torch
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import NullExpertMoEBundle, NullExpertMoEEngine
    from colony_world.benchmarks import extract_answer, verify_answers_batch
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.tools.v3_train_concept_mole import _resolve_eos_id
    from colony_world.v3.concept_mole import ConceptGatedRouter
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    rec_dir = out / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    fresh = build_fresh(args.limit)

    mole, v33, split = (NullExpertMoEBundle.load(p) for p in (args.mole, args.v33, args.mole))
    split.router["tau_null"] = -1.0  # p_null < -1 never holds: every question takes the null path
    E = mole.num_experts
    captured: List[torch.Tensor] = []
    mole._cached_mole_router = ConceptGatedRouter.from_export_state(mole.router)
    mole._cached_mole_router.register_forward_hook(lambda m, i, o: captured.append(o[1].detach().cpu()))
    rand_paths = _make_rand_adapters(mole.expert_paths, out / "rand_adapters", args.seed)

    manifest = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), model=args.model, decision_rule=DECISION_RULE, args={k: str(v) for k, v in vars(args).items()},
        git_head=_git("rev-parse", "HEAD"), git_dirty=_git("status", "--short").splitlines(), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), n={d: len(v) for d, v in fresh.items()},
        question_ids_sha={d: hashlib.sha256("\n".join(i["id"] for i in v).encode()).hexdigest()[:16] for d, v in fresh.items()},
        bundles={n: dict(path=str(b.root), router=_sha(b.root / "router.pt"),
                         experts={k: _sha(p / "adapter_model.safetensors") for k, p in b.expert_paths.items()}) for n, b in (("mole", mole), ("v33", v33))},
        rand={k: _sha(p / "adapter_model.safetensors") for k, p in rand_paths.items()},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(args.model)
    eos = _resolve_eos_id(tok)
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.model, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=args.vllm_max_seqs,
                           top_k=20, enable_prefix_caching=True, enable_lora=True, max_loras=E, max_lora_rank=max(mole.lora_r, v33.lora_r))

    # vLLM caches adapters by integer id and both bundles number theirs 1..E, so each family needs its own range.
    def reqs(name: str, base: int, paths: Dict[int, Path]) -> Dict[int, Any]:
        return {k: LoRARequest(f"{name}_c{k}", base + k, str(p)) for k, p in paths.items()}
    lr_mole, lr_v33, lr_rand = reqs("mole", 11, mole.expert_paths), reqs("v33", 21, v33.expert_paths), reqs("rand", 31, rand_paths)
    engines = {}
    for name, b, lr in (("mole", mole, lr_mole), ("v33", v33, lr_v33), ("base_split", split, {})):
        engines[name] = NullExpertMoEEngine(eng, b, device="cuda")
        engines[name]._lora_reqs = dict(lr)
        assert b.tap_layers == mole.tap_layers and b.chunk_size == mole.chunk_size

    tap = lambda on: (eng.enable_concept_tap(mole.tap_layers, chunk_size=mole.chunk_size, capture_prompt_end=True) if on else eng.disable_concept_tap())

    def plain(enc, idx, mts, loras):
        tap(False)
        t = time.time()
        o = eng.generate_routed([enc[i] for i in idx], [(None, 0.0)] * len(idx), n=1, temperature=0.0,
                                max_tokens=[mts[i] for i in idx], eos_id=eos, lora_requests=loras) if idx else []
        return {i: o[j][0] for j, i in enumerate(idx)}, time.time() - t

    t_all = time.time()
    try:
        eng.acquire()
        for d in DOMAINS:
            f = rec_dir / f"{d}.jsonl"
            if f.exists():
                print(f"[{d}] already done, skipping", flush=True)
                continue
            items = fresh[d]
            n, prompts, ver = len(items), [it["prompt"] for it in items], str(items[0]["verifier"])
            golds, mts = [it["answer"] for it in items], [int(it["max_new_tokens"]) for it in items]
            enc = [engines["mole"]._encode_text_prompt(p, max_prompt_len=MAX_MODEL_LEN - mt - 32) for p, mt in zip(prompts, mts)]
            everything = list(range(n))
            arms: Dict[str, Dict[int, Tuple[List[int], bool, str]]] = {}
            wall: Dict[str, float] = {}
            tele: Dict[str, Dict[str, Any]] = {}

            def moe(name: str):
                tap(True)
                t = time.time()
                o, tel = engines[name].generate_chat_moe(prompts, max_tokens=mts, eos_id=eos)
                arms[name], wall[name], tele[name] = dict(enumerate(o)), time.time() - t, tel

            arms["base_a"], wall["base_a"] = plain(enc, everything, mts, None)
            captured.clear()
            moe("mole")
            probs = torch.cat(captured)
            moe("v33")
            moe("base_split")
            arms["base_b"], wall["base_b"] = plain(enc, everything, mts, None)
            ks, routed = tele["mole"]["k_star"], tele["mole"]["routed_mask"]
            assert len(probs) == n and sum(tele["base_split"]["routed_mask"]) == 0
            on, off = [i for i in everything if routed[i]], [i for i in everything if not routed[i]]
            arms["expert_null"], wall["expert_null"] = plain(enc, off, mts, [lr_mole[ks[i]] for i in off])
            arms["wrong"], wall["wrong"] = plain(enc, on, mts, [lr_mole[(ks[i] + 1) % E] for i in on])
            arms["rand"], wall["rand"] = plain(enc, on, mts, [lr_rand[ks[i]] for i in on])

            okm: Dict[str, Dict[int, bool]] = {}
            for a, o in arms.items():
                idx = sorted(o)
                okm[a] = dict(zip(idx, verify_answers_batch([o[i][2] for i in idx], [golds[i] for i in idx], ver)))

            def lcp(a: List[int], b: List[int]) -> int:
                return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

            v_tau = v33.router["tau_by_k"]
            with open(f.with_suffix(".tmp"), "w", encoding="utf-8") as fh:
                for i, it in enumerate(items):
                    r = dict(
                        id=it["id"], domain=d, cluster=it["cluster"], meta=it.get("meta", {}), gold=it["answer"] if ver != "python_exec" else None,
                        prompt=it["prompt"], prompt_tokens=len(enc[i][0]), max_new=mts[i],
                        mole=dict(routed=bool(routed[i]), k=int(ks[i]), g=[round(float(x), 5) for x in probs[i]]),
                        v33=dict(routed=bool(tele["v33"]["routed_mask"][i]), k=int(tele["v33"]["k_star"][i]),
                                 score=round(float(tele["v33"]["adv_scores"][i]), 5),
                                 tau=float(v_tau.get(int(tele["v33"]["k_star"][i]), v33.router["tau_glob"]))),
                        arms={},
                    )
                    for a, o in arms.items():
                        if i in o:
                            ids, eos_hit, txt = o[i]
                            r["arms"][a] = dict(ok=bool(okm[a][i]), n=len(ids), eos=bool(eos_hit), same=ids == arms["base_a"][i][0],
                                                diverge=lcp(ids, arms["base_a"][i][0]), ans=str(extract_answer(txt, ver))[:200] if ver != "python_exec" else None, text=txt)
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.with_suffix(".tmp").replace(f)
            (rec_dir / f"{d}.meta.json").write_text(json.dumps(dict(
                wall_s={a: round(x, 2) for a, x in wall.items()}, mole_pass2_s=tele["mole"]["dt_pass2_s"],
                tok={a: sum(len(x[0]) for x in o.values()) for a, o in arms.items()},
                tok_draft=tele["mole"]["tok_draft"], tok_pass2=tele["mole"]["tok_pass2"]), indent=2), encoding="utf-8")
            acc = " ".join(f"{a}={sum(okm[a].values())}" for a in ("base_a", "base_b", "base_split", "mole", "v33"))
            onn = " ".join(f"{a}={sum(okm[a][i] for i in on)}" for a in ("base_a", "mole", "wrong", "rand"))
            print(f"[{d}] n={n} | {acc} | routed={len(on)} ({onn}) | {sum(wall.values()):.0f}s | total {time.time()-t_all:.0f}s", flush=True)
    finally:
        eng.release()


# ---------------------------------------------------------------- analyze

def _mcnemar(g: int, l: int) -> float:
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(g, l) + 1)) / 2 ** n)


def compare(rows, a: str, b: str, n_perm: int = 20000, seed: int = 0) -> Dict[str, Any]:
    """Arm `a` against arm `b` on the rows where both exist. Cluster sign-flip p and cluster bootstrap 95 % CI (pp)."""
    import numpy as np
    rows = [r for r in rows if a in r["arms"] and b in r["arms"]]
    if not rows:
        return dict(n=0)
    diff, size = defaultdict(int), Counter()
    g = l = 0
    for r in rows:
        x = int(r["arms"][a]["ok"]) - int(r["arms"][b]["ok"])
        g, l = g + (x > 0), l + (x < 0)
        c = (r["domain"], r["cluster"])
        diff[c] += x
        size[c] += 1
    rng = np.random.default_rng(seed)
    v = np.array([diff[c] for c in size], float)
    s = np.array([size[c] for c in size], float)
    nz = v[v != 0]
    p = 1.0
    if len(nz):
        ge = sum(int((np.abs((rng.integers(0, 2, (1000, len(nz))) * 2 - 1) @ nz) >= abs(nz.sum())).sum()) for _ in range(n_perm // 1000))
        p = (ge + 1) / (n_perm + 1)
    boot = []
    for _ in range(2000):
        j = rng.integers(0, len(v), len(v))
        boot.append(100 * v[j].sum() / s[j].sum())
    return dict(n=len(rows), ok_a=sum(r["arms"][a]["ok"] for r in rows), ok_b=sum(r["arms"][b]["ok"] for r in rows), gained=g, lost=l, net=g - l,
                pp=round(100 * (g - l) / len(rows), 2), ci95=[round(float(q), 2) for q in np.percentile(boot, [2.5, 97.5])],
                p_cluster=round(p, 5), p_mcnemar=round(_mcnemar(g, l), 5), clusters=len(size))


def _auc(pos: List[float], neg: List[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    return round(sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / (len(pos) * len(neg)), 3)


def phase_analyze(args, out: Path) -> None:
    rows, meta = [], {}
    for d in DOMAINS:
        f = out / "records" / f"{d}.jsonl"
        if f.exists():
            rows += [json.loads(x) for x in open(f, encoding="utf-8")]
            meta[d] = json.loads((out / "records" / f"{d}.meta.json").read_text(encoding="utf-8"))
    doms = [d for d in DOMAINS if d in meta]
    by = {d: [r for r in rows if r["domain"] == d] for d in doms}
    seven = [r for r in rows if r["domain"] != "C"]
    no_mbpp = [r for r in seven if r["domain"] != "mbpp"]
    on = [r for r in seven if r["mole"]["routed"]]
    off = [r for r in seven if not r["mole"]["routed"]]
    S: Dict[str, Any] = dict(decision_rule=DECISION_RULE, domains_done=doms)
    L: List[str] = ["# Fresh-question evaluation of the frozen V3 bundles", ""]

    def table(title: str, pairs, groups) -> None:
        L.extend([f"## {title}", "", "| Questions | Arm vs reference | n | Reference | Arm | Gained / lost | Net | pp [95 % CI] | p (cluster) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        S[title] = {}
        for gname, rs in groups:
            for a, b in pairs:
                c = compare(rs, a, b)
                S[title][f"{gname}: {a} vs {b}"] = c
                if c["n"]:
                    L.append(f"| {gname} | {a} vs {b} | {c['n']} | {c['ok_b']} | {c['ok_a']} | {c['gained']} / {c['lost']} | {c['net']:+d} | {c['pp']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['p_cluster']} |")
        L.append("")

    per = [(d, by[d]) for d in doms]
    table("Primary", [("mole", "base_a"), ("mole", "base_b"), ("mole", "base_split")], [("7 domains", seven)])
    table("V3.3 (mbpp excluded)", [("v33", "base_a"), ("v33", "base_b"), ("mole", "v33")], [("6 domains", no_mbpp)])
    table("Noise floor", [("base_b", "base_a"), ("base_split", "base_a")], [("7 domains", seven)] + per)
    table("MoLE by domain", [("mole", "base_a")], per)
    table("V3.3 by domain", [("v33", "base_a")], per)
    table("Where the MoLE change comes from", [("mole", "base_a")], [("routed", on), ("not routed", off)])
    table("Is it what was learned? (routed questions)", [("mole", "base_a"), ("wrong", "base_a"), ("rand", "base_a"), ("mole", "rand"), ("mole", "wrong")],
          [("routed", on)] + [(f"routed {d}", [r for r in by[d] if r["mole"]["routed"]]) for d in doms if d != "C"])
    table("Expert forced where the router said no", [("expert_null", "base_a")], [("not routed", off)] + [(f"not routed {d}", [r for r in by[d] if not r["mole"]["routed"]]) for d in doms])
    table("By expert (routed)", [("mole", "base_a"), ("rand", "base_a")], [(f"e{k}", [r for r in on if r["mole"]["k"] == k]) for k in sorted({r["mole"]["k"] for r in on})])
    table("By subject", [("mole", "base_a")], [(f"math {s}", [r for r in by.get("math", []) if r["meta"].get("subject") == s]) for s in sorted({r["meta"].get("subject", "") for r in by.get("math", [])})]
          + [(f"mmlu {s}", [r for r in by.get("mmlu_pro", []) if r["meta"].get("category") == s]) for s in sorted({r["meta"].get("category", "") for r in by.get("mmlu_pro", [])})])

    # Router quality: the expert's answer is known for every question (live if routed, forced if not).
    L.extend(["## Router", "", "The expert's outcome is known on every question: live where routed, forced where not.", "",
              "| Domain | Routed | both right | gained | lost | both wrong | gained that were routed | lost that were routed | AUC gained vs lost | AUC base wrong vs right | Net always-expert | Net live |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    S["router"] = {}
    for dn, rs in [("7 domains", seven)] + per:
        q = defaultdict(list)
        for r in rs:
            e = r["arms"]["mole"] if r["mole"]["routed"] else r["arms"]["expert_null"]
            q[(r["arms"]["base_a"]["ok"], e["ok"])].append(r)
        G, X = q[(False, True)], q[(True, False)]
        sc = lambda rr: [1 - r["mole"]["g"][0] for r in rr]
        rt = lambda rr: sum(r["mole"]["routed"] for r in rr)
        z = dict(n=len(rs), routed_pct=round(100 * rt(rs) / max(1, len(rs)), 1), both_right=len(q[(True, True)]), gained=len(G), lost=len(X), both_wrong=len(q[(False, False)]),
                 gained_routed=rt(G), lost_routed=rt(X), auc_gained_vs_lost=_auc(sc(G), sc(X)),
                 auc_base_wrong_vs_right=_auc(sc(G + q[(False, False)]), sc(X + q[(True, True)])), net_always=len(G) - len(X), net_live=rt(G) - rt(X))
        S["router"][dn] = z
        L.append(f"| {dn} | {z['routed_pct']} % | {z['both_right']} | {len(G)} | {len(X)} | {z['both_wrong']} | {rt(G)} | {rt(X)} | {z['auc_gained_vs_lost']} | {z['auc_base_wrong_vs_right']} | {z['net_always']:+d} | {z['net_live']:+d} |")

    L.extend(["", "## Length, truncation and divergence", "", "| Domain | Arm | Mean tokens | Cut by the limit | Text identical to base_a | Median first different token |", "|---|---|---:|---:|---:|---:|"])
    S["length"] = {}
    for d in doms:
        for a in ("base_a", "base_b", "base_split", "mole", "v33", "wrong", "rand"):
            x = [r["arms"][a] for r in by[d] if a in r["arms"]]
            if not x:
                continue
            dv = sorted(y["diverge"] for y in x if not y["same"])
            z = dict(n=len(x), tokens=round(sum(y["n"] for y in x) / len(x), 1), cut_pct=round(100 * sum(not y["eos"] for y in x) / len(x), 1),
                     same_pct=round(100 * sum(y["same"] for y in x) / len(x), 1), median_diverge=dv[len(dv) // 2] if dv else None)
            S["length"][f"{d}/{a}"] = z
            L.append(f"| {d} | {a} (n={len(x)}) | {z['tokens']} | {z['cut_pct']} % | {z['same_pct']} % | {z['median_diverge']} |")

    L.extend(["", "## Cost", "", "| Domain | base_a s | base_b s | mole s | v33 s | mole tokens (draft + pass 2) / base_a tokens |", "|---|---:|---:|---:|---:|---:|"])
    for d in doms:
        w, m = meta[d]["wall_s"], meta[d]
        L.append(f"| {d} | {w['base_a']} | {w['base_b']} | {w['mole']} | {w['v33']} | {(m['tok_draft'] + m['tok_pass2']) / max(1, m['tok']['base_a']):.2f}x |")
    S["cost"] = meta

    pa, pb = S["Primary"]["7 domains: mole vs base_a"], S["Primary"]["7 domains: mole vs base_b"]
    mr = S["Is it what was learned? (routed questions)"]["routed: mole vs rand"]
    c = S["MoLE by domain"].get("C: mole vs base_a", {})
    cb = S["Noise floor"].get("C: base_b vs base_a", {})
    S["verdict"] = dict(
        complete=doms == DOMAINS, confirmed=bool(pa["net"] > 0 and pa["p_cluster"] < 0.05 and pb["net"] > 0 and pb["p_cluster"] < 0.05),
        c_safe=(c["lost"] <= cb["lost"]) if c.get("n") else None, attributable_to_learning=bool(mr["n"] and mr["net"] > 0 and mr["p_cluster"] < 0.05))
    L[1:1] = ["", "Verdict by the rule fixed before the run: `" + json.dumps(S["verdict"]) + "`", "", "Rule: " + json.dumps(DECISION_RULE, ensure_ascii=False)]
    (out / "summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["run", "analyze"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--mole", default=str(RUNS / "v3-concept-mole-qwen15" / "concept_mole.moe_colony"))
    ap.add_argument("--v33", default=str(RUNS / "v3-hito33-moe-serving" / "qwen15_null_expert_moe_mtp2_lossless.moe_colony"))
    ap.add_argument("--out-dir", default=str(RUNS / "v3-fresh-eval"))
    ap.add_argument("--limit", type=int, default=0, help="first N questions per domain (smoke test)")
    ap.add_argument("--vllm-max-seqs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7, help="seed of the permuted control adapters")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (phase_run if args.phase == "run" else phase_analyze)(args, out)


if __name__ == "__main__":
    main()
