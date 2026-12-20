#!/usr/bin/env python3
"""E1's recipe at MoLE level: a colony that alarms on the host draft and then picks, among finished candidates
compared as concept beats (contrastive retina, ColBERT-style), whether to keep the draft (null expert) or switch.

Candidates per question (k_alt = 7, as E1): the greedy answer of each of the 4 experts of the delivered MoLE
(`runs/v3-mole-keep/base_s44`, each expert from token 0, as the MoLE serves them) + 3 host samples
(temp 0.75, top_p 0.95, plain prompt: no hand-written suffix). Candidate 0 is the host greedy draft.

Nothing delivered is modified:
  - harvest format = `v3_hard_ood_eval.harvest_domain_split` (s1 / s2 with 7-layer compressed concepts + proprio),
  - features = `build_e1_domain_tensors_oof`, colony = `SeedCodeSymbiontColony` with the E1 settings, whose commit
    fitness already scores rescues - 3 x damages (`damage_mult` = 3.0),
  - REM = stacked epochs (joint x3, one single-domain, joint x2), discarded when the gate score
    (rescues - 3 x damages, any alarm on C disqualifies) gets worse, 3 seeds, best gate exported,
  - serving = `TwoOrganAdaptiveEngine` as delivered; only its stage-2 generation call is redirected so that
    alternatives 0-3 come from the experts and 4-6 from host samples.

Questions: never seen by the experts' training (SCALED_TRAIN_SPECS), the 3,650 EVAL_SPECS or the fresh set.
Phases: harvest -> tensors -> evolve -> eval (fresh questions, live) -> report.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
N_EXP, N_SAMP, TEMP = 4, 3, 0.75
POOL: List[Tuple[str, int]] = [            # (domain, questions); sources in _pool. mbpp has no free questions.
    ("gsm8k_std", 600), ("gsm_symbolic_calc", 600), ("math", 600), ("mmlu_pro", 600),
    ("commonsense_qa", 600),                # arc_challenge: no free rows (train, validation, test all used)
]


def _experts(runs: Path) -> Dict[int, str]:
    from colony_serving import NullExpertMoEBundle
    b = NullExpertMoEBundle.load(runs / "v3-mole-keep" / "base_s44" / "concept_mole.moe_colony")
    return {int(k): str(p) for k, p in b.expert_paths.items()}


def _pool(runs: Path, limit: int) -> Dict[str, List[Dict[str, Any]]]:
    """Rows next to the ones the fresh set uses, minus everything the MoE line or the fresh set has seen."""
    from colony_world.benchmarks import (
        _fetch_hf_rows, _fetch_hf_rows_strided, _format_math500_row, _format_mmlu_pro_row, load_benchmark,
    )
    from colony_world.tools import v3_fresh_eval as fe
    fe.RUNS = runs
    banned = fe._used_prompts() | {fe._norm(x["prompt"]) for v in fe.build_fresh(0).values() for x in v}
    raw: Dict[str, List[Dict[str, Any]]] = {}
    raw["gsm8k_std"] = load_benchmark("gsm8k_std", n_life=6000, n_holdout=0, n_reserved=1)["life"][3600:]
    raw["gsm_symbolic_calc"] = load_benchmark("gsm_symbolic_calc", n_life=1, n_holdout=0, n_reserved=2400)["reserved"][1800:2400]
    m = _fetch_hf_rows_strided("qwedsacf/competition_math", "default", "train", [i * 1000 + 700 for i in range(12)], 50)
    m500 = {fe._norm(r["problem"]) for r in _fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", 500)}
    raw["math"] = [it for it in (_format_math500_row(r, i, "math") for i, r in enumerate(m) if fe._norm(r["problem"]) not in m500) if it["answer"]]
    mp = _fetch_hf_rows_strided("TIGER-Lab/MMLU-Pro", "default", "test", [i * 1000 + 800 for i in range(12)], 50)
    raw["mmlu_pro"] = [_format_mmlu_pro_row(r, i) for i, r in enumerate(mp)]
    raw["commonsense_qa"] = load_benchmark("commonsense_qa", n_life=700, n_holdout=0, n_reserved=1)["life"]
    out = {}
    for d, n in POOL:
        seen, items = set(), []
        for it in raw[d]:
            k = fe._norm(it["prompt"])
            if k in banned or k in seen:
                continue
            seen.add(k)
            items.append(it)
        print(f"  [pool] {d:18s} {len(raw[d]):4d} rows -> {len(items):4d} free", flush=True)
        out[d] = items[: (limit or n)]
    c = load_benchmark("C", n_life=250, n_holdout=0, n_reserved=250)["life"][:250]   # control: drafts only
    out["C"] = c[:limit] if limit else c
    return out


def _compressor(runs: Path, out: Path) -> Dict[int, Dict[str, Any]]:
    p = out / "compressor_7L.pt"
    if not p.exists():
        h = torch.load(runs / "v3-mobile-7L" / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
        torch.save(h["comp"], p)
    return torch.load(p, map_location="cpu", weights_only=False)


def phase_harvest(args, out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.tools.v3_hard_ood_eval import encode_prompts
    from colony_world.v3.mobile_colony import compress_concept_seq
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    hv = out / ("harvest_smoke" if args.limit else "harvest")
    hv.mkdir(parents=True, exist_ok=True)
    comp = _compressor(runs, out)
    pool = _pool(runs, args.limit)
    (hv / "pool_ids.json").write_text(json.dumps({d: [str(it.get("id", "")) for it in v] for d, v in pool.items()}), encoding="utf-8")
    lreq = {k: LoRARequest(f"exp{k}", k + 1, p) for k, p in _experts(runs).items()}
    tok = AutoTokenizer.from_pretrained(MODEL)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
                           enable_lora=True, max_loras=4, max_lora_rank=16)
    eng.acquire()
    eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)

    def cz(c):
        d = c if isinstance(c, dict) else {}
        return {int(li): compress_concept_seq(d.get(int(li)), comp[int(li)]) for li in LAYERS_7}

    t0 = time.time()
    try:
        for d, items in pool.items():
            f = hv / f"{d}.pt"
            if f.exists():
                continue
            Q, ver, mt = len(items), str(items[0]["verifier"]), int(items[0].get("max_new_tokens", 256))
            golds = [it["answer"] for it in items]
            enc = encode_prompts(tok, [it["prompt"] for it in items], max_prompt_len=MAX_MODEL_LEN - mt - 32)
            g_o, g_c, g_pr = eng.generate_routed(enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=mt, eos_id=im_end,
                                                 return_concepts=True, return_proprio=True, logprobs_k=5)
            ok1 = verify_answers_batch([g_o[i][0][2] for i in range(Q)], golds, ver)
            c1 = [cz(g_c[i]) for i in range(Q)]
            s1 = dict(max_tok=mt, ok=ok1, ntok=[len(g_o[i][0][0]) for i in range(Q)],
                      comp_by_l={int(li): [c1[i][int(li)] for i in range(Q)] for li in LAYERS_7},
                      proprio=[g_pr[i][0] for i in range(Q)], ids=[str(it.get("id", "")) for it in items])
            del g_o, g_c, g_pr, c1
            s2: Dict[int, Dict[str, Any]] = {}
            if d != "C":
                for b0 in range(0, Q, 50):
                    sub = list(range(b0, min(Q, b0 + 50)))
                    pe = [enc[i] for i in sub for _ in range(N_EXP)]
                    le = [lreq[k] for _ in sub for k in range(N_EXP)]
                    e_o, e_c, e_pr = eng.generate_routed(pe, [(None, 0.0)] * len(pe), n=1, temperature=0.0, max_tokens=mt, eos_id=im_end,
                                                         return_concepts=True, return_proprio=True, logprobs_k=5, lora_requests=le)
                    ps = [enc[i] for i in sub for _ in range(N_SAMP)]
                    s_o, s_c, s_pr = eng.generate_routed(ps, [(None, 0.0)] * len(ps), n=1, temperature=TEMP, top_p=0.95, max_tokens=mt,
                                                         seed=args.seed + b0, eos_id=im_end, return_concepts=True, return_proprio=True, logprobs_k=5)
                    ok_e = verify_answers_batch([x[0][2] for x in e_o], [golds[i] for i in sub for _ in range(N_EXP)], ver)
                    ok_s = verify_answers_batch([x[0][2] for x in s_o], [golds[i] for i in sub for _ in range(N_SAMP)], ver)
                    for j, i in enumerate(sub):
                        rows = [(e_o[j * N_EXP + k], e_c[j * N_EXP + k], e_pr[j * N_EXP + k], ok_e[j * N_EXP + k]) for k in range(N_EXP)]
                        rows += [(s_o[j * N_SAMP + k], s_c[j * N_SAMP + k], s_pr[j * N_SAMP + k], ok_s[j * N_SAMP + k]) for k in range(N_SAMP)]
                        cl = [cz(r[1]) for r in rows]
                        s2[i] = dict(ok=[bool(r[3]) for r in rows], ntok=[len(r[0][0][0]) for r in rows],
                                     comp_by_l={int(li): [c[int(li)] for c in cl] for li in LAYERS_7},
                                     proprio=[r[2][0] for r in rows], delib=False)
                    del e_o, e_c, e_pr, s_o, s_c, s_pr
            torch.save(dict(domain=d, s1=s1, s2=s2), f)
            if d != "C":
                yok = torch.tensor([s2[i]["ok"] for i in range(Q)])
                d_ok = torch.tensor(ok1)
                print(f"[{d}] Q={Q} draft_ok={int(d_ok.sum())} | expert ok {yok[:, :N_EXP].sum(0).tolist()} sample ok {yok[:, N_EXP:].sum(0).tolist()} "
                      f"| rescuable by experts {int((~d_ok & yok[:, :N_EXP].any(1)).sum())} by samples {int((~d_ok & yok[:, N_EXP:].any(1)).sum())} "
                      f"any {int((~d_ok & yok.any(1)).sum())} | {time.time() - t0:.0f}s", flush=True)
            else:
                print(f"[C] Q={Q} draft_ok={sum(ok1)} | {time.time() - t0:.0f}s", flush=True)
    finally:
        eng.release()


def _domains(hv: Path) -> List[str]:
    return [d for d, _ in POOL if (hv / f"{d}.pt").exists()]


def phase_tensors(args, out: Path) -> None:
    from colony_world.v3 import build_e1_domain_tensors_oof, fit_multilayer_passing_manifold
    from colony_world.tools.v3_e1_contrastive_retina import _build_ctrl_e1
    hv = out / ("harvest_smoke" if args.limit else "harvest")
    doms = _domains(hv)
    h = {d: torch.load(hv / f"{d}.pt", map_location="cpu", weights_only=False) for d in doms + ["C"]}
    s1 = {d: h[d]["s1"] for d in doms + ["C"]}
    s2 = {d: h[d]["s2"] for d in doms}
    passing = {int(li): [] for li in LAYERS_7}
    for d in doms:                                   # as E1: up to 250 passing drafts per domain and layer
        for li in LAYERS_7:
            seqs = [c for ok, c in zip(s1[d]["ok"], s1[d]["comp_by_l"][li]) if ok and c is not None and c[0].shape[0] >= 2]
            passing[li].extend(seqs[:250])
    man = fit_multilayer_passing_manifold(passing, concept_dim=64, ridge_lam=5.0)
    ret, tr = build_e1_domain_tensors_oof(s1, s2, doms, LAYERS_7, man, s1_ctrl=s1["C"], k_alt=N_EXP + N_SAMP, n_folds=5)
    torch.save(dict(tr=tr, c_tr=_build_ctrl_e1(ret, s1["C"], man), manifold=man, retina=ret, domains=doms),
               out / ("tensors_smoke.pt" if args.limit else "tensors.pt"))
    for d in doms:
        t = tr[d]
        print(f"[{d}] Q={t['y_fail'].shape[0]} fail={int(t['y_fail'].sum())} rescuable={int((t['y_fail'] & t['y_ok'][:, 1:].any(1)).sum())}", flush=True)


def phase_evolve(args, out: Path) -> None:
    from colony_world.tools import v3_rem_stacked as rs
    t = torch.load(out / ("tensors_smoke.pt" if args.limit else "tensors.pt"), map_location="cpu", weights_only=False)
    doms = t["domains"]
    evo, gate = rs.split_gate(t["tr"], args.gate_frac, 0)
    plan = args.plan.split(",")
    best = None
    log: Dict[str, Any] = {}
    for seed in args.seeds:
        arm = rs.Arm(evo, t["c_tr"], seed, args.gens)
        keep_col, keep_score, hist = None, None, []
        for ep, kind in enumerate(plan):
            if kind == "single":
                lost = {d: r["lost"] for d, r in rs.measure(arm.col, evo, t["c_tr"])["domains"].items()}
                ds = [max(lost, key=lost.get)]
            else:
                ds = doms
            t0 = time.time()
            arm.run_epoch(ds)
            g = rs.measure(arm.col, gate, t["c_tr"])
            sc = rs.gate_score(g, arm.col.cfg.damage_mult)
            kept = keep_col is None or sc >= keep_score
            hist.append(dict(epoch=ep + 1, kind=kind, domains=ds, gate=g, score=sc, kept=kept))
            print(f"[s{seed}] epoch {ep + 1} {kind:6s} {'' if kind == 'joint' else ds[0]} {rs.line('gate', g)} score={sc:.0f} "
                  f"{'KEPT' if kept else 'DISCARDED'} ({time.time() - t0:.0f}s)", flush=True)
            if kept:
                keep_col, keep_score = copy.deepcopy(arm.col), sc
            else:
                arm.col = copy.deepcopy(keep_col)
        p3 = copy.deepcopy(keep_col)
        p3.prune_top_k_layers(3, 3)
        rs.recalibrate(p3, t["tr"])
        g3 = rs.measure(p3, gate, t["c_tr"])
        s3 = rs.gate_score(g3, p3.cfg.damage_mult)
        print(f"[s{seed}] pruned3 {rs.line('gate', g3)} score={s3:.0f} | per domain "
              + " ".join(f"{d}:{r['resc']}/{r['dam']}" for d, r in g3["domains"].items()), flush=True)
        log[f"s{seed}"] = dict(history=hist, pruned3_gate=g3, pruned3_score=s3)
        if best is None or s3 > best[0]:
            best = (s3, seed, p3)
        if args.export_all:
            _export(args, out, t, doms, seed, p3, g3, out / f"select_s{seed}.colony")
    if args.export_all:
        (out / "evolve_log_all.json").write_text(json.dumps(log, default=str, indent=1), encoding="utf-8")
        return
    _, seed, p3 = best
    print(f"exporting seed {seed} (best pruned3 gate score)", flush=True)
    _export(args, out, t, doms, seed, p3, log[f"s{seed}"]["pruned3_gate"], out / ("select_smoke.colony" if args.limit else "select.colony"))
    (out / ("evolve_log_smoke.json" if args.limit else "evolve_log.json")).write_text(json.dumps(log, default=str, indent=1), encoding="utf-8")


def _export(args, out: Path, t, doms, seed, p3, g3, bdir: Path) -> None:
    from colony_serving import TwoOrganSymbiontBundle
    from colony_world.v3 import ContrastiveSensoryRetina
    TwoOrganSymbiontBundle.export(
        bdir, f"mole_select_s{seed}_pruned3", p3, L=28, H=8960, d_model=1536, chunk_size=6,
        capture_prompt_end=True, use_birth_seed=True, delib_short_max_tokens=24, delib_max_tokens=256,
        k_alt=N_EXP + N_SAMP, temp=TEMP, compressor=_compressor(Path(args.runs_dir), out),
        retina=ContrastiveSensoryRetina(LAYERS_7, t["manifold"], t["retina"]), domain_tags=doms,
        metrics=dict(seed=seed, gate=g3["net"]))


def phase_eval(args, out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    fe.RUNS = runs
    fresh = fe.build_fresh(args.limit)
    rec = out / ("records_smoke" if args.limit else (f"records_rep{args.rep}" if args.rep else "records"))
    rec.mkdir(parents=True, exist_ok=True)
    lreq = {k: LoRARequest(f"exp{k}", k + 1, p) for k, p in _experts(runs).items()}
    tok = AutoTokenizer.from_pretrained(MODEL)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
                           enable_lora=True, max_loras=4, max_lora_rank=16)
    if args.rep:
        sels = {f"select_s{s}": TwoOrganAdaptiveEngine(eng, TwoOrganSymbiontBundle.load(out / f"select_s{s}.colony"), device="cuda")
                for s in args.seeds}
    else:
        sels = {"select": TwoOrganAdaptiveEngine(eng, TwoOrganSymbiontBundle.load(out / ("select_smoke.colony" if args.limit else "select.colony")), device="cuda")}
    eval_seed = 41 + args.rep if args.rep else 42
    e1 = TwoOrganAdaptiveEngine(eng, TwoOrganSymbiontBundle.load(runs / "v3-e1-retina" / "symbiont_e1_univ7_pruned3.colony"), device="cuda")
    orig = eng.generate_routed
    mode = {"experts": False}
    picks: List[int] = []
    s1_capture: Dict[str, Any] = {"active": False, "outs": None}

    def _spy(critic):
        """Records the candidate index each flagged question gets (0 draft, 1-4 experts, 5-7 host samples); no behaviour change."""
        f = critic.select_candidate

        def wrapped(*a, **k):
            r = f(*a, **k)
            picks.extend(int(x) for x in r[1].flatten().tolist())
            return r
        critic.select_candidate = wrapped

    for _e in [*sels.values(), e1]:
        _spy(_e.bundle.critic)

    def routed(prompts, routes, n=1, temperature=0.0, **k):
        """Stage 2 of the selector: of each group of 7 alternatives, 0-3 come from the experts, 4-6 are host samples."""
        if not (mode["experts"] and float(temperature) > 0.0):
            res = orig(prompts, routes, n=n, temperature=temperature, **k)
            if s1_capture["active"] and float(temperature) == 0.0:
                s1_capture["outs"] = res[0] if isinstance(res, tuple) else res
                s1_capture["active"] = False
            return res
        K = N_EXP + N_SAMP
        assert len(prompts) % K == 0
        G = len(prompts) // K
        mts = k.pop("max_tokens")
        mts = mts if isinstance(mts, (list, tuple)) else [mts] * len(prompts)
        ie = [g * K + m for g in range(G) for m in range(N_EXP)]
        is_ = [g * K + m for g in range(G) for m in range(N_EXP, K)]
        a = orig([prompts[i] for i in ie], [routes[i] for i in ie], n=1, temperature=0.0, max_tokens=[mts[i] for i in ie],
                 lora_requests=[lreq[i % K] for i in ie], **{x: v for x, v in k.items() if x not in ("top_p", "seed")})
        b = orig([prompts[i] for i in is_], [routes[i] for i in is_], n=1, temperature=temperature, max_tokens=[mts[i] for i in is_], **k)
        merged = []
        for part in range(len(a) if isinstance(a, tuple) else 1):
            pa, pb = (a[part], b[part]) if isinstance(a, tuple) else (a, b)
            m = [None] * len(prompts)
            for j, i in enumerate(ie):
                m[i] = pa[j]
            for j, i in enumerate(is_):
                m[i] = pb[j]
            merged.append(m)
        return tuple(merged) if isinstance(a, tuple) else merged[0]

    eng.generate_routed = routed
    t0 = time.time()
    try:
        for d, items in fresh.items():
            f = rec / f"{d}.json"
            if f.exists():
                continue
            prompts, golds, ver = [x["prompt"] for x in items], [x["answer"] for x in items], str(items[0]["verifier"])
            mts = [int(x["max_new_tokens"]) for x in items]
            res: Dict[str, Any] = dict(ids=[x["id"] for x in items], arms={})
            for a in ["host_a", *sels, "e1_plain", "host_b"]:
                mode["experts"] = a in sels
                eng_a = sels.get(a, e1)
                if a.startswith("host"):
                    o, tel = e1.generate_chat_adaptive(prompts, max_tokens=mts, eos_id=im_end, seed=eval_seed, tau_override=1e9)
                    extra: Dict[str, Any] = {}
                else:
                    picks.clear()
                    s1_capture["outs"] = None
                    s1_capture["active"] = True
                    try:
                        o, tel = eng_a.generate_chat_adaptive(prompts, max_tokens=mts, eos_id=im_end, seed=eval_seed, use_deliberation=False)
                    finally:
                        s1_capture["active"] = False
                    trig = [bool(x) for x in tel["triggered"]]
                    extra = dict(triggered=trig, overrides=int(tel["overrides"]))
                    if len(picks) == sum(trig):
                        it = iter(picks)
                        extra["choice"] = [next(it) if t else -1 for t in trig]
                    if s1_capture["outs"] is not None:
                        s1_o = [x[0] for x in s1_capture["outs"]]
                        extra["draft_ok"] = [bool(x) for x in verify_answers_batch([x[2] for x in s1_o], golds, ver)]
                        extra["draft_n"] = [len(x[0]) for x in s1_o]
                res["arms"][a] = dict(ok=[bool(x) for x in verify_answers_batch([x[2] for x in o], golds, ver)], n=[len(x[0]) for x in o], **extra)
            f.write_text(json.dumps(res), encoding="utf-8")
            print(f"[{d}] n={len(items)} " + " ".join(f"{a}={sum(r['ok'])}" for a, r in res["arms"].items())
                  + " | trig " + " ".join(f"{a} {sum(res['arms'][a]['triggered'])}" for a in [*sels, "e1_plain"]) + f" | {time.time() - t0:.0f}s", flush=True)
    finally:
        eng.release()


def _own_draft_stats(recs: Dict[str, Any], a: str, doms: Sequence[str]) -> Dict[str, Any]:
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    rescues = damages = kept_ok = kept_bad = changed_ok = changed_bad = alarms = 0
    has_choice = bool(doms) and all("choice" in recs[d]["arms"][a] for d in doms)
    has_trig = bool(doms) and all("triggered" in recs[d]["arms"][a] for d in doms)
    for d in doms:
        r = recs[d]["arms"][a]
        d_oks, f_oks = r["draft_ok"], r["ok"]
        trigs = r["triggered"] if has_trig else [False] * len(f_oks)
        choices = r["choice"] if has_choice else [None] * len(f_oks)
        for d_ok, f_ok, tr, c in zip(d_oks, f_oks, trigs, choices):
            d_ok, f_ok = bool(d_ok), bool(f_ok)
            if f_ok and not d_ok:
                rescues += 1
            elif d_ok and not f_ok:
                damages += 1
            if tr:
                alarms += 1
            if has_choice and c is not None and int(c) >= 0:
                if int(c) == 0:
                    kept_ok += int(d_ok)
                    kept_bad += int(not d_ok)
                else:
                    changed_ok += int(f_ok)
                    changed_bad += int(not f_ok)
    return dict(
        rescues=rescues,
        damages=damages,
        net=rescues - damages,
        ratio=rescues / max(1, damages),
        p=mcnemar_p(rescues, damages),
        alarms=alarms,
        has_choice=has_choice,
        kept_draft_ok=kept_ok,
        kept_draft_bad=kept_bad,
        changed_ok=changed_ok,
        changed_bad=changed_bad,
    )


def phase_report(args, out: Path) -> None:
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    recs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / ("records_smoke" if args.limit else "records")).glob("*.json"))}
    arms = list(next(iter(recs.values()))["arms"])
    real = [d for d in recs if d != "C"]
    sel_key = "select" if "select" in arms else next((k for k in arms if k.startswith("select")), None)
    e1_key = "e1_plain" if "e1_plain" in arms else None
    hdr_alarm = f"   alarm {sel_key or 'select'}/e1" if (sel_key or e1_key) else ""
    print(f"{'':18s}{'n':>6s}" + "".join(f"{a:>10s}" for a in arms) + hdr_alarm)
    for d, r in recs.items():
        al_str = ""
        if sel_key and e1_key:
            al_str = f"   {sum(r['arms'][sel_key].get('triggered', []))}/{sum(r['arms'][e1_key].get('triggered', []))}"
        elif sel_key:
            al_str = f"   {sum(r['arms'][sel_key].get('triggered', []))}/-"
        print(f"{d:18s}{len(r['ids']):6d}" + "".join(f"{sum(r['arms'][a]['ok']):10d}" for a in arms) + al_str)

    def pair(a, b, doms):
        g = sum(y and not x for d in doms for x, y in zip(recs[d]["arms"][a]["ok"], recs[d]["arms"][b]["ok"]))
        l = sum(x and not y for d in doms for x, y in zip(recs[d]["arms"][a]["ok"], recs[d]["arms"][b]["ok"]))
        return g, l, f"+{g}/-{l} net {g - l:+d} ratio {g / max(1, l):.2f} p={mcnemar_p(g, l):.4f}"

    for a in arms[1:]:
        if "host_a" in arms:
            print(f"{a:9s} vs host_a: {pair('host_a', a, real)[2]} | C {pair('host_a', a, ['C'])[2] if 'C' in recs else ''}")
            print("          per domain " + " ".join(f"{d}:+{pair('host_a', a, [d])[0]}/-{pair('host_a', a, [d])[1]}" for d in real))
        if real and all("draft_ok" in recs[d]["arms"][a] for d in real):
            od = _own_draft_stats(recs, a, real)
            od_c = _own_draft_stats(recs, a, ["C"]) if ("C" in recs and "draft_ok" in recs["C"]["arms"][a]) else None
            c_str = f" | C +{od_c['rescues']}/-{od_c['damages']} net {od_c['net']:+d}" if od_c else ""
            dec_str = (
                f" | decisions kept_draft_ok={od['kept_draft_ok']} kept_draft_bad={od['kept_draft_bad']}"
                f" changed_ok={od['changed_ok']} changed_bad={od['changed_bad']}"
                if od["has_choice"] else ""
            )
            print(
                f"          vs own draft_ok: +{od['rescues']}/-{od['damages']} net {od['net']:+d} "
                f"ratio {od['ratio']:.2f} p={od['p']:.4f}{c_str}{dec_str}"
            )
            print("          own draft per domain " + " ".join(
                f"{d}:+{_own_draft_stats(recs, a, [d])['rescues']}/-{_own_draft_stats(recs, a, [d])['damages']}" for d in real
            ))
    if sel_key and e1_key:
        print(f"{sel_key} vs {e1_key}: {pair(e1_key, sel_key, real)[2]}")


def phase_report_reps(args, out: Path) -> None:
    """Every selector seed and E1 against both host passes of the same eval pass, per pass, then mean and spread."""
    import statistics as st
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    cand_dirs = [("rep0 (records)", out / "records")] + [(f"rep{r}", out / f"records_rep{r}") for r in range(1, 10)]
    dirs = [(name, dd) for name, dd in cand_dirs if dd.is_dir() and any(dd.glob("*.json"))]
    summ: Dict[str, list] = {}
    for name, dd in dirs:
        recs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(dd.glob("*.json"))}
        real = [d for d in recs if d != "C"]
        if not real:
            continue
        arms = list(recs[real[0]]["arms"])
        print(f"== {name}: {len(real)} families, {sum(len(recs[d]['ids']) for d in real)} questions")
        for a in arms:
            if a == "host_a":
                continue
            for base in (["host_a", "host_b"] if a != "host_b" else ["host_a"]):
                if base not in recs[real[0]]["arms"]:
                    continue
                g = sum(y and not x for d in real for x, y in zip(recs[d]["arms"][base]["ok"], recs[d]["arms"][a]["ok"]))
                l = sum(x and not y for d in real for x, y in zip(recs[d]["arms"][base]["ok"], recs[d]["arms"][a]["ok"]))
                c = sum(recs["C"]["arms"][a].get("triggered", [])) if "C" in recs else 0
                print(f"  {a:13s} vs {base}: +{g}/-{l} net {g - l:+d} ratio {g / max(1, l):.2f} p={mcnemar_p(g, l):.4f}"
                      + (f" C_alarms={c}" if "triggered" in recs[real[0]]["arms"][a] else ""))
                key = ("select" if a.startswith("select") else a) + " vs " + base
                summ.setdefault(key, []).append((f"{name}:{a}", g, l))
            has_draft_ok = all("draft_ok" in recs[d]["arms"][a] for d in real)
            if has_draft_ok:
                od = _own_draft_stats(recs, a, real)
                c_al = sum(recs["C"]["arms"][a].get("triggered", [])) if "C" in recs else 0
                c_dmg = _own_draft_stats(recs, a, ["C"])["damages"] if ("C" in recs and "draft_ok" in recs["C"]["arms"][a]) else None
                c_info = (f" C_alarms={c_al}" if "triggered" in recs[real[0]]["arms"][a] else "") + (f" C_damages={c_dmg}" if c_dmg is not None else "")
                print(f"  {a:13s} vs draft_ok: +{od['rescues']}/-{od['damages']} net {od['net']:+d} "
                      f"ratio {od['ratio']:.2f} p={od['p']:.4f}{c_info}")
                if od["has_choice"]:
                    print(f"      own-draft decisions: kept_draft_ok={od['kept_draft_ok']} kept_draft_bad={od['kept_draft_bad']} "
                          f"changed_ok={od['changed_ok']} changed_bad={od['changed_bad']}")
                key_own = ("select" if a.startswith("select") else a) + " vs draft_ok"
                summ.setdefault(key_own, []).append((f"{name}:{a}", od["rescues"], od["damages"]))
            if all("choice" in recs[d]["arms"][a] for d in real) and (has_draft_ok or "host_a" in recs[real[0]]["arms"]):
                src = lambda c: "no alarm" if c < 0 else "draft" if c == 0 else "expert" if c <= N_EXP else "sample"
                for what, cond in (("rescues", lambda x, y: y and not x), ("damages", lambda x, y: x and not y),
                                   ("all alarms", lambda x, y: True)):
                    cnt: Dict[str, int] = {}
                    for d in real:
                        r = recs[d]["arms"]
                        ref_ok = r[a]["draft_ok"] if has_draft_ok else r["host_a"]["ok"]
                        for x, y, c in zip(ref_ok, r[a]["ok"], r[a]["choice"]):
                            if cond(x, y) and (what != "all alarms" or c >= 0):
                                k = src(c) if a.startswith("select") or c <= 0 else "sample"
                                cnt[k] = cnt.get(k, 0) + 1
                    print(f"      {what:10s} by chosen candidate: " + " ".join(f"{k}={v}" for k, v in sorted(cnt.items())))
            if "triggered" in recs[real[0]]["arms"][a]:
                if "host_a" in recs[real[0]]["arms"]:
                    print("      per domain " + " ".join(
                        f"{d}:+{sum(y and not x for x, y in zip(recs[d]['arms']['host_a']['ok'], recs[d]['arms'][a]['ok']))}"
                        f"/-{sum(x and not y for x, y in zip(recs[d]['arms']['host_a']['ok'], recs[d]['arms'][a]['ok']))}" for d in real))
                if has_draft_ok:
                    print("      per domain (own draft) " + " ".join(
                        f"{d}:+{_own_draft_stats(recs, a, [d])['rescues']}/-{_own_draft_stats(recs, a, [d])['damages']}" for d in real))
    print("== summary over every (pass, seed)")
    for k, v in summ.items():
        nets, rat = [g - l for _, g, l in v], [g / max(1, l) for _, g, l in v]
        sd = lambda x: st.stdev(x) if len(x) > 1 else 0.0
        print(f"  {k:22s} n={len(v)} net mean {st.mean(nets):+.1f} sd {sd(nets):.1f} min {min(nets):+d} max {max(nets):+d} | "
              f"ratio mean {st.mean(rat):.2f} min {min(rat):.2f} max {max(rat):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["harvest", "tensors", "evolve", "eval", "report", "report_reps"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--seed", type=int, default=1042, help="harvest: sampling seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="evolve: colony seeds")
    ap.add_argument("--plan", default="joint,joint,joint,single,joint,joint")
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--gate-frac", type=float, default=0.20)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N questions per domain")
    ap.add_argument("--export-all", action="store_true", help="evolve: export every seed as select_s{seed}.colony (log in evolve_log_all.json)")
    ap.add_argument("--rep", type=int, default=0, help="eval: repeated pass N with select_s{seed}.colony for every --seeds, "
                                                      "sampling seed 41+N, records in records_repN (0 = original single-colony eval)")
    args = ap.parse_args()
    out = Path(args.runs_dir) / "v3-mole-select"
    out.mkdir(parents=True, exist_ok=True)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
