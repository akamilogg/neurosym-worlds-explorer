#!/usr/bin/env python3
"""Scaled Two-Organ Evolutionary Symbiont (Dual-Layer L20+L26 + M=8 Cluster ColBERT + Living Organ 2 mlp.down_proj).

Executes BOTH scaling vectors end-to-end with strict scientific A/B controls, zero regexes, 100% frozen host,
and Mode 1 (`efficiency`) 100% untouched:
  - Phase 1: Evolve `K_sp=3` maximally complementary living Organ 2 `v3_ssm_graph` (`mlp.down_proj`) specialists
             on hard host-failed training problems via greedy submodular set-cover + Evo-Devo crossover!
  - Phase 2: Harvest `800` train + `200` disjoint val `gsm8k_std` (`M=8`: 1 greedy + 7 pulses) + `100` `C` with
             FREE dual-layer `ConceptTap([L_mid, L_late])` + FREE top-5 logprob proprioception (cached!).
             Also harvests Organ 2 specialist pulses on the 200 val qs for exact Arm A vs Arm C val comparison.
  - Phase 3: Fit dual-layer passing-only Dream manifold (`L_mid + L_late`), evolve Dual-Layer `LivingCriticColony`
             with Top-3 Cluster Latent ColBERT Consensus (`M=4` vs `M=8`, single- vs dual-layer, Arm A vs Arm C),
             and export production Mode 2 `TwoOrganSymbiontBundle` (`colony_serving`).
  - Phase 4: OFFICIAL `1,319`-q BLIND ADAPTIVE TWO-STAGE A/B TEST + `250` `C` comparing head-to-head on the exact
             same Organ-1A-flagged subset:
               * Clean Host (`1.00x`)
               * Arm A: Scaled Dual-Layer Critic + `K_alt=7` clean-host neuromodulatory pulses
               * Arm C: Scaled Dual-Layer Critic + `4` clean-host + `3` Living Organ 2 `mlp.down_proj` pulses!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_serving import TwoOrganSymbiontBundle
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    CriticOrganConfig,
    DIM_COMMIT,
    DIM_SINGLE,
    EvoDevoConfig,
    EvoDevoDeveloper,
    LivingCriticColony,
    auroc_score,
    extract_cross_candidate_features,
    extract_single_features,
    fit_passing_manifold,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


class _DummyHostModel:
    def to(self, *args, **kwargs):
        return self


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def _split_c(raw_c: Any, l_mid: int, l_late: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if raw_c is None:
        return None, None
    if isinstance(raw_c, dict):
        return raw_c.get(l_late), raw_c.get(l_mid)
    return raw_c, None


def evolve_organ2_specialists(
    eng: ColonyVLLMEngine,
    dev_map: EvoDevoDeveloper,
    fail_items: List[Dict[str, Any]],
    fail_prompts: List[Tuple[List[int], int]],
    *,
    out_dir: Path,
    k_sp: int = 3,
    n_init: int = 12,
    n_cross: int = 6,
    beta: float = 0.06,
    gate_bias: float = -1.2,
    temp: float = 0.65,
    max_tokens: int = 640,
    eos_id: int,
    seed: int = 42,
) -> List[Tuple[str, Path]]:
    """Evolve `k_sp` maximally complementary living Organ 2 `v3_ssm_graph` (`mlp.down_proj`) specialists!"""
    sp_dir = out_dir / "organ2_specialists"
    meta_path = sp_dir / "organ2_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            m = json.load(f)
        res = [(e["cid"], Path(e["path"])) for e in m["specialists"]]
        if all(p.exists() for _, p in res):
            print(f"Loaded cached Organ 2 specialists ({len(res)}) from {sp_dir} | {m['coverage_summary']}", flush=True)
            return res

    sp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Q = len(fail_items)
    print(
        f"\n=== PHASE 1: Evolving {k_sp} Complementary Organ 2 (`v3_ssm_graph` mlp.down_proj) Specialists "
        f"on {Q} Hard Failed Train Qs ({n_init} init + {n_cross} crossovers) ===",
        flush=True,
    )
    eng.disable_concept_tap()
    tmp_dir = Path(tempfile.mkdtemp(prefix="organ2_evo_"))
    rng = torch.Generator().manual_seed(seed + 777)

    # Gen 1: Diverse exploratory Evo-Devo population (stronger gate_bias=-1.2 & beta=0.06 for Stage-2 exploration!)
    cands: List[Tuple[str, torch.Tensor, List[bool]]] = []

    def _eval_thetas(tag_prefix: str, thetas: List[torch.Tensor]) -> List[Tuple[str, torch.Tensor, List[bool]]]:
        cids = []
        for i, th in enumerate(thetas):
            cid = f"{tag_prefix}_{i}"
            bp = dev_map.export_bundle(
                th, tmp_dir / f"{cid}.colony", cid,
                comm_decay=0.70, gate_bias=gate_bias, beta=beta,
            )
            eng.register_bundle(bp, colony_id=cid, overwrite=True)
            cids.append(cid)
        all_p, all_r = [], []
        for cid in cids:
            all_p.extend(fail_prompts)
            all_r.extend([(cid, 1.0)] * Q)
        outs = eng.generate_routed(
            all_p, all_r, n=1, temperature=temp, top_p=0.95, max_tokens=max_tokens, seed=seed, eos_id=eos_id,
        )
        eng.unregister_bundles(cids)
        out_list = []
        for wi, (cid, th) in enumerate(zip(cids, thetas)):
            chunk = outs[wi * Q:(wi + 1) * Q]
            oks = [bool(verify_answer(row[0][2], it["answer"], it["verifier"])) for it, row in zip(fail_items, chunk)]
            out_list.append((cid, th, oks))
        return out_list

    init_thetas = [dev_map.init_dna(seed=seed + 17 * i, init_gate_bias=0.0).cpu() for i in range(n_init)]
    g1 = _eval_thetas("o2g1", init_thetas)
    cands.extend(g1)
    g1_sorted = sorted(g1, key=lambda x: sum(x[2]), reverse=True)
    print(
        f"  Organ 2 Gen 1 ({n_init} colonies, {time.time() - t0:.1f}s) | "
        f"top rescues={[sum(x[2]) for x in g1_sorted[:5]]}/{Q}",
        flush=True,
    )

    # Gen 2: Complementary species/module crossover among top 6 parents!
    top_parents = g1_sorted[:min(6, len(g1_sorted))]
    cross_thetas = []
    for ci in range(n_cross):
        pa = top_parents[ci % len(top_parents)][1]
        pb = top_parents[(ci + 1 + (ci // len(top_parents))) % len(top_parents)][1]
        ch = dev_map.crossover(pa, pb, gen=rng, mode=("species" if ci % 2 == 0 else "module"))
        ch = (ch + 0.12 * torch.randn(dev_map.dna_dim, generator=rng)).clamp(-3.5, 3.5)
        cross_thetas.append(ch)
    g2 = _eval_thetas("o2g2", cross_thetas)
    cands.extend(g2)
    print(
        f"  Organ 2 Gen 2 ({n_cross} crossovers, {time.time() - t0:.1f}s) | "
        f"rescues={[sum(x[2]) for x in g2]}/{Q}",
        flush=True,
    )

    # Greedy submodular set-cover: pick `k_sp` maximally complementary specialists!
    covered = [False] * Q
    selected: List[Tuple[str, torch.Tensor, List[bool]]] = []
    pool = list(cands)
    for si in range(min(k_sp, len(pool))):
        best_i = -1
        best_gain = -1
        best_tot = -1
        for pi, (_, _, oks) in enumerate(pool):
            gain = sum(1 for q in range(Q) if oks[q] and (not covered[q]))
            tot = sum(oks)
            if (gain > best_gain) or (gain == best_gain and tot > best_tot):
                best_gain = gain
                best_tot = tot
                best_i = pi
        picked = pool.pop(best_i)
        selected.append(picked)
        for q in range(Q):
            if picked[2][q]:
                covered[q] = True

    union_cov = sum(covered)
    spec_paths: List[Tuple[str, Path]] = []
    for si, (cid_orig, th, oks) in enumerate(selected):
        cid_s = f"org2_sp{si}"
        bdir = sp_dir / f"{cid_s}.colony"
        dev_map.export_bundle(
            th, bdir, cid_s,
            comm_decay=0.70, gate_bias=gate_bias, beta=beta,
            metrics=dict(hard_train_rescues=sum(oks), hard_train_n=Q, orig_cid=cid_orig),
        )
        spec_paths.append((cid_s, bdir))

    cov_summary = (
        f"individual={[sum(x[2]) for x in selected]}/{Q}, "
        f"union_coverage={union_cov}/{Q} ({100*union_cov/Q:.1f}%)"
    )
    with open(meta_path, "w") as f:
        json.dump(
            dict(
                specialists=[{"cid": c, "path": str(p)} for c, p in spec_paths],
                coverage_summary=cov_summary,
                elapsed_s=round(time.time() - t0, 1),
            ),
            f,
            indent=2,
        )
    print(f"  Selected {len(spec_paths)} Complementary Organ 2 Specialists in {time.time() - t0:.1f}s | {cov_summary}", flush=True)
    return spec_paths


def harvest_dual_split(
    eng: ColonyVLLMEngine,
    items: List[Dict[str, Any]],
    prompts: List[Tuple[List[int], int]],
    *,
    l_mid: int,
    l_late: int,
    k_alt: int,
    max_tokens: int,
    eos_id: int,
    seed: int = 42,
    temp: float = 0.75,
    organ2_specs: Optional[List[Tuple[str, Path]]] = None,
    organ2_temp: float = 0.65,
    chunk_q: int = 200,
    tag: str = "split",
) -> List[Dict[str, Any]]:
    """Harvest `1` greedy draft + `k_alt` clean-host pulses (+ optional Organ 2 pulses!) in VRAM-safe chunks."""
    Q = len(items)
    records: List[Dict[str, Any]] = [None] * Q  # type: ignore

    for s0 in range(0, Q, chunk_q):
        s1 = min(Q, s0 + chunk_q)
        tc = time.time()
        sub_items = items[s0:s1]
        sub_prompts = prompts[s0:s1]
        n_sub = s1 - s0

        g_outs, g_concepts, g_proprio = eng.generate_routed(
            sub_prompts, [(None, 0.0)] * n_sub, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        for li, it in enumerate(sub_items):
            qi = s0 + li
            seq, _, txt = g_outs[li][0]
            cl, cm = _split_c(g_concepts[li], l_mid, l_late)
            records[qi] = dict(
                ok=[bool(verify_answer(txt, it["answer"], it["verifier"]))],
                toks=[len(seq)],
                c_late=[cl],
                c_mid=[cm],
                proprio=[g_proprio[li][0]],
                o2_ok=[],
                o2_toks=[],
                o2_c_late=[],
                o2_c_mid=[],
                o2_proprio=[],
            )

        if k_alt > 0:
            s_p, s_r, s_i = [], [], []
            for li in range(n_sub):
                for _ in range(k_alt):
                    s_p.append(sub_prompts[li])
                    s_r.append((None, 0.0))
                    s_i.append(s0 + li)
            s_outs, s_concepts, s_proprio = eng.generate_routed(
                s_p, s_r, n=1, temperature=temp, top_p=0.95, max_tokens=max_tokens,
                seed=seed + s0, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            for qi, row, rc, pr in zip(s_i, s_outs, s_concepts, s_proprio):
                seq, _, txt = row[0]
                cl, cm = _split_c(rc, l_mid, l_late)
                records[qi]["ok"].append(bool(verify_answer(txt, items[qi]["answer"], items[qi]["verifier"])))
                records[qi]["toks"].append(len(seq))
                records[qi]["c_late"].append(cl)
                records[qi]["c_mid"].append(cm)
                records[qi]["proprio"].append(pr[0])

        print(f"    [{tag}] chunk {s0}..{s1}/{Q} (M={1+k_alt}) done in {time.time() - tc:.1f}s", flush=True)

    # Run Organ 2 specialists ONE BY ONE (register -> run -> unregister) so VRAM never spills into PCIe!
    if organ2_specs:
        for si, (cid_s, bdir) in enumerate(organ2_specs):
            t_o2 = time.time()
            eng.register_bundle(bdir, colony_id=cid_s, overwrite=True)
            o_outs, o_concepts, o_proprio = eng.generate_routed(
                prompts, [(cid_s, 1.0)] * Q, n=1, temperature=organ2_temp, top_p=0.95, max_tokens=max_tokens,
                seed=seed + 500 + si * 31, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            eng.unregister_bundles([cid_s])
            for qi, (row, rc, pr) in enumerate(zip(o_outs, o_concepts, o_proprio)):
                seq, _, txt = row[0]
                cl, cm = _split_c(rc, l_mid, l_late)
                records[qi]["o2_ok"].append(bool(verify_answer(txt, items[qi]["answer"], items[qi]["verifier"])))
                records[qi]["o2_toks"].append(len(seq))
                records[qi]["o2_c_late"].append(cl)
                records[qi]["o2_c_mid"].append(cm)
                records[qi]["o2_proprio"].append(pr[0])
            print(f"    [{tag}] Organ 2 specialist {cid_s} ({Q} qs) done in {time.time() - t_o2:.1f}s", flush=True)
    return records


def featurize_dual_records(
    records: List[Dict[str, Any]],
    manifold: Dict[str, Any],
    *,
    max_tokens: int,
    m_use: Optional[int] = None,
    use_mid: bool = True,
    hybrid_o2: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Featurize harvested records into `(X_single, X_commit, y_ok, toks)` for any `m_use` or Arm C hybrid."""
    Q = len(records)
    M_avail = len(records[0]["ok"])
    M = M_avail if m_use is None else min(int(m_use), M_avail)
    X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
    X_cm = torch.zeros(Q, M, DIM_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    toks = torch.zeros(Q, M, dtype=torch.float32)

    for qi, rec in enumerate(records):
        if hybrid_o2 and rec.get("o2_ok"):
            n_o2 = min(len(rec["o2_ok"]), M - 1)
            n_ch = M - 1 - n_o2
            oks = [rec["ok"][0]] + rec["ok"][1:1 + n_ch] + rec["o2_ok"][:n_o2]
            tks = [rec["toks"][0]] + rec["toks"][1:1 + n_ch] + rec["o2_toks"][:n_o2]
            cl_l = [rec["c_late"][0]] + rec["c_late"][1:1 + n_ch] + rec["o2_c_late"][:n_o2]
            cm_l = [rec["c_mid"][0]] + rec["c_mid"][1:1 + n_ch] + rec["o2_c_mid"][:n_o2]
            pr_l = [rec["proprio"][0]] + rec["proprio"][1:1 + n_ch] + rec["o2_proprio"][:n_o2]
        else:
            oks = rec["ok"][:M]
            tks = rec["toks"][:M]
            cl_l = rec["c_late"][:M]
            cm_l = rec["c_mid"][:M]
            pr_l = rec["proprio"][:M]

        sf_list = []
        for m in range(M):
            sf = extract_single_features(
                pr_l[m], cl_l[m], manifold,
                concepts_mid=(cm_l[m] if use_mid else None),
                max_tokens=max_tokens,
            )
            sf_list.append(sf)
            y_ok[qi, m] = bool(oks[m])
            toks[qi, m] = float(tks[m])
        sf_m = torch.stack(sf_list, dim=0)
        xc_m = extract_cross_candidate_features(
            sf_m, cl_l, concepts_mid_list=(cm_l if use_mid else None),
        )
        X_s[qi] = sf_m[0]
        X_cm[qi] = torch.cat([sf_m, xc_m], dim=-1)
    return X_s, X_cm, y_ok, toks


def eval_critic(
    critic: LivingCriticColony,
    X_s: torch.Tensor,
    X_cm: torch.Tensor,
    y_ok: torch.Tensor,
    toks: torch.Tensor,
    *,
    X_c_s: Optional[torch.Tensor] = None,
    tau_override: Optional[float] = None,
) -> Dict[str, Any]:
    pred = critic.predict_closed_loop(X_s, X_cm, tau_override=tau_override)
    draft_ok = y_ok[:, 0]
    chosen_ok = y_ok.gather(1, pred["chosen_idx"][:, None]).squeeze(1)
    trig = pred["triggered"]
    Q, M = y_ok.shape
    resc = int(((~draft_ok) & chosen_ok).sum().item())
    brok = int((draft_ok & (~chosen_ok)).sum().item())
    host_r = int(draft_ok.sum().item())
    sym_r = int(chosen_ok.sum().item())
    trig_rate = float(trig.float().mean().item())
    fail_rec = float((trig & (~draft_ok)).sum().item() / max(int((~draft_ok).sum().item()), 1))
    pass_fpr = float((trig & draft_ok).sum().item() / max(int(draft_ok.sum().item()), 1))
    base_tok = float(toks[:, 0].sum().item())
    used_tok = float((toks[:, 0] + trig.float() * toks[:, 1:].sum(dim=1)).sum().item())
    c_trig = 0.0
    if X_c_s is not None and X_c_s.numel() > 0:
        cr, ct = critic.score_trigger(X_c_s)
        if tau_override is not None:
            ct = cr > float(tau_override)
        c_trig = float(ct.float().mean().item())
    return dict(
        Q=Q, M=M, host_right=host_r, sym_right=sym_r, sym_acc=sym_r / Q,
        delta_pp=100.0 * (sym_r - host_r) / Q, resc=resc, brok=brok, net=resc - brok,
        p_mcnemar=mcnemar_exact_p(resc, brok), pass_at_m=int(y_ok.any(1).sum().item()),
        auroc=auroc_score(~draft_ok, pred["risk"]),
        trig_rate=trig_rate, fail_recall=fail_rec, pass_fpr=pass_fpr,
        compute_mult=1.0 + trig_rate * (M - 1), tok_compute_mult=used_tok / max(base_tok, 1.0),
        c_trig_rate=c_trig,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-two-organ-scaled"))
    ap.add_argument("--host-ok-cache", default=str(ROOT / "runs" / "v3-vllm-rl-gsm8k-std" / "host_train_ok_1200.json"))
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--k-alt", type=int, default=7, help="Stage-2 pulses on flagged prompts (M = 1 + k_alt = 8)")
    ap.add_argument("--k-sp", type=int, default=3, help="Number of complementary Organ 2 mlp.down_proj specialists")
    ap.add_argument("--trigger-rate", type=float, default=0.28)
    ap.add_argument("--damage-mult", type=float, default=3.0)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--organ2-temp", type=float, default=0.65)
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-blind", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end < 0:
        im_end = tok.eos_token_id
    with open(Path(args.model) / "config.json") as f:
        mcfg = json.load(f)
    L = int(mcfg["num_hidden_layers"])
    H = int(mcfg["intermediate_size"])
    D = int(mcfg["hidden_size"])
    # 100% architecture-agnostic dual-layer tap: ~74% depth (L20 on 28L) + L-2 (L26 on 28L)
    l_mid = int(round(0.74 * (L - 1)))
    l_late = L - 2
    tap_layers = [l_mid, l_late]
    print(f"Scaled Two-Organ Symbiont | host=(L={L}, H={H}, D={D}) | tap_layers={tap_layers} | M={1+args.k_alt}", flush=True)

    b_gsm = load_benchmark("gsm8k_std", n_life=args.n_train + args.n_val, n_holdout=1, n_reserved=1319)
    train_items = b_gsm["life"][:args.n_train]
    val_items = b_gsm["life"][args.n_train:args.n_train + args.n_val]
    blind_items = b_gsm["reserved"]

    b_c = load_benchmark("C", n_life=100, n_holdout=1, n_reserved=250)
    c_train_items = b_c["life"][:50]
    c_val_items = b_c["life"][50:100]
    c_blind_items = b_c["reserved"]

    eng: Optional[ColonyVLLMEngine] = None

    def _get_eng() -> ColonyVLLMEngine:
        nonlocal eng
        if eng is None:
            eng = ColonyVLLMEngine(
                _DummyHostModel(), "cuda", tok, args.model, beta=0.06,
                max_model_len=1536, max_num_seqs=64, log=lambda m: print(m, flush=True),
            )
            eng.acquire()
        return eng

    try:
        # ---------------- PHASE 1: Evolve Complementary Organ 2 (`v3_ssm_graph` mlp.down_proj) Specialists ----------------
        ed_cfg = EvoDevoConfig(L=L, H=H, D=D, N=84, n_species=6, patch_seed=args.seed)
        dev_map = EvoDevoDeveloper(ed_cfg, device="cpu")
        with open(args.host_ok_cache) as f:
            h_ok_1200 = json.load(f)["ok"]
        hard_fail_ids = [i for i, ok in enumerate(h_ok_1200[:args.n_train]) if not ok][:40]
        hard_fail_items = [train_items[i] for i in hard_fail_ids]
        hard_fail_prompts = encode_items(tok, hard_fail_items)

        e = _get_eng()
        organ2_specs = evolve_organ2_specialists(
            e, dev_map, hard_fail_items, hard_fail_prompts,
            out_dir=out_dir, k_sp=args.k_sp, n_init=12, n_cross=6,
            beta=0.06, gate_bias=-1.2, temp=args.organ2_temp,
            max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed,
        )

        # Enable dual-layer ConceptTap([L_mid, L_late]) (Organ 2 bundles hot-loaded ONLY when needed to prevent VRAM spillover!)
        o2_cids = [cid_s for cid_s, _ in organ2_specs]
        e.enable_concept_tap(tap_layers, chunk_size=args.chunk_size)

        # ---------------- PHASE 2: Dual-Layer L20+L26 M=8 Harvest (cached!) ----------------
        harvest_cache = out_dir / f"harvest_dual_tr{args.n_train}_val{args.n_val}_k{args.k_alt}.pt"
        if harvest_cache.exists():
            print(f"Loaded cached dual-layer harvest from {harvest_cache}", flush=True)
            data = torch.load(harvest_cache, map_location="cpu", weights_only=False)
        else:
            t_h = time.time()
            print(
                f"\n=== PHASE 2: Dual-Layer {tap_layers} M={1+args.k_alt} Harvest "
                f"({args.n_train} train + {args.n_val} val [+Organ 2 A/B] + 100 C) ===",
                flush=True,
            )
            tr_p = encode_items(tok, train_items)
            va_p = encode_items(tok, val_items)
            ctr_p = encode_items(tok, c_train_items)
            cva_p = encode_items(tok, c_val_items)

            tr_rec = harvest_dual_split(
                e, train_items, tr_p, l_mid=l_mid, l_late=l_late, k_alt=args.k_alt,
                max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed, temp=args.temp,
                chunk_q=200, tag="train",
            )
            va_rec = harvest_dual_split(
                e, val_items, va_p, l_mid=l_mid, l_late=l_late, k_alt=args.k_alt,
                max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed + 10, temp=args.temp,
                organ2_specs=organ2_specs, organ2_temp=args.organ2_temp,
                chunk_q=200, tag="val",
            )
            ctr_rec = harvest_dual_split(
                e, c_train_items, ctr_p, l_mid=l_mid, l_late=l_late, k_alt=0, max_tokens=24, eos_id=im_end,
                chunk_q=50, tag="c_tr",
            )
            cva_rec = harvest_dual_split(
                e, c_val_items, cva_p, l_mid=l_mid, l_late=l_late, k_alt=0, max_tokens=24, eos_id=im_end,
                chunk_q=50, tag="c_va",
            )
            data = dict(train=tr_rec, val=va_rec, c_train=ctr_rec, c_val=cva_rec, tap_layers=tap_layers)
            torch.save(data, harvest_cache)
            print(f"Dual-layer harvest cached in {time.time() - t_h:.1f}s -> {harvest_cache}", flush=True)

        tr_rec, va_rec = data["train"], data["val"]
        ctr_rec, cva_rec = data["c_train"], data["c_val"]

        # ---------------- PHASE 3: Dual-Layer Manifold + LivingCriticColony Evolution + Val A/B ----------------
        print("\n=== PHASE 3: Fitting Dual-Layer Passing Manifold & Evolving Scaled LivingCriticColony ===", flush=True)
        t_e = time.time()
        pass_late = [r["c_late"][0] for r in tr_rec if r["ok"][0] and r["c_late"][0] is not None]
        pass_mid = [r["c_mid"][0] for r in tr_rec if r["ok"][0] and r["c_mid"][0] is not None]
        manifold = fit_passing_manifold(pass_late, pass_concepts_mid=pass_mid, concept_dim=64, ridge_lam=5.0)
        print(
            f"Dual Passing Manifold ({len(pass_late)} pass traces) | "
            f"L{l_late} Dream: {manifold['cos_persist']:.4f}->{manifold['cos_dream']:.4f} | "
            f"L{l_mid} Dream: {manifold['mid']['cos_persist']:.4f}->{manifold['mid']['cos_dream']:.4f}",
            flush=True,
        )

        # Featurize train (M=8 dual-layer) + C
        X_tr_s, X_tr_cm, y_tr_ok, tok_tr = featurize_dual_records(tr_rec, manifold, max_tokens=args.max_tokens, use_mid=True)
        X_ctr_s, _, _, _ = featurize_dual_records(ctr_rec, manifold, max_tokens=24, m_use=1, use_mid=True)
        X_cva_s, _, _, _ = featurize_dual_records(cva_rec, manifold, max_tokens=24, m_use=1, use_mid=True)

        # Evolve Scaled Dual-Layer M=8 Critic!
        cfg_crit = CriticOrganConfig(
            n_agents=16, target_trigger_rate=args.trigger_rate, damage_mult=args.damage_mult,
            c_trigger_pen=2.5, w_evo=64, gens=300, sigma=0.14, lr=0.06, seed=args.seed,
        )
        critic_m8 = LivingCriticColony(manifold, cfg=cfg_crit)
        tr_st = critic_m8.evolve(X_tr_s, ~y_tr_ok[:, 0], X_tr_cm, y_tr_ok, X_c_tr=X_ctr_s, device="cuda")
        print(
            f"Evolved Dual-Layer M=8 LivingCriticColony in {time.time() - t_e:.1f}s | "
            f"params={tr_st['total_params']:,} | train AUROC={tr_st['train_trigger_auroc']:.4f} | "
            f"train net={tr_st['train_net']:+d} ({tr_st['train_resc']}r/{tr_st['train_brok']}b) | delta={tr_st['delta_override']:.3f}",
            flush=True,
        )

        # Compare M=4 vs M=8 (Arm A) vs M=8 Hybrid w/ Organ 2 mlp.down_proj (Arm C) on disjoint val (n=200 + 50 C)!
        print("\n--- Disjoint Val (n=200 + 50 C): M=4 vs M=8 Dual-Layer (Arm A) vs Organ 2 Hybrid (Arm C) ---", flush=True)
        val_comp: Dict[str, Any] = {}
        for label, m_u, u_mid, hyb in (
            ("M4_L26_only", 4, False, False),
            ("M4_L20+L26", 4, True, False),
            ("M8_L20+L26_ArmA", 8, True, False),
            ("M8_L20+L26_ArmC_Org2", 8, True, True),
        ):
            Xv_s, Xv_cm, yv_ok, tv = featurize_dual_records(
                va_rec, manifold, max_tokens=args.max_tokens, m_use=m_u, use_mid=u_mid, hybrid_o2=hyb,
            )
            st = eval_critic(critic_m8, Xv_s, Xv_cm, yv_ok, tv, X_c_s=X_cva_s)
            val_comp[label] = st
            print(
                f"  [{label:22s}] VAL={st['sym_right']}/{st['Q']} ({100*st['sym_acc']:.2f}%, {st['delta_pp']:+.2f} pp, "
                f"{st['resc']}r/{st['brok']}b, p={st['p_mcnemar']:.4f}) | pass@M={st['pass_at_m']}/{st['Q']} | "
                f"AUROC={st['auroc']:.3f}, comp={st['compute_mult']:.2f}x | C_trig={100*st['c_trig_rate']:.1f}%",
                flush=True,
            )

        # Export production Mode 2 (`capability`) `TwoOrganSymbiontBundle`!
        prod_bundle_dir = out_dir / "symbiont_v3_two_organ.colony"
        TwoOrganSymbiontBundle.export(
            prod_bundle_dir, "v3_two_organ_gsm8k", critic_m8,
            L=L, H=H, d_model=D, tap_layers=tap_layers, chunk_size=args.chunk_size,
            k_alt=args.k_alt, temp=args.temp,
            organ2_bundles=organ2_specs, organ2_dose=1.0, organ2_pulses=len(organ2_specs),
            domain_tags=["gsm8k_std"], metrics=val_comp,
        )
        print(f"Exported Mode 2 (`capability`) TwoOrganSymbiontBundle -> {prod_bundle_dir}", flush=True)

        report: Dict[str, Any] = dict(
            tap_layers=tap_layers,
            train_stats=tr_st,
            val_comparison=val_comp,
            prod_bundle=str(prod_bundle_dir),
        )

        # ---------------- PHASE 4: OFFICIAL 1,319-q BLIND ADAPTIVE A/B TEST + 250 C ----------------
        if args.run_blind:
            print(
                f"\n=== PHASE 4: OFFICIAL BLIND 1,319-Q ADAPTIVE A/B TEST (Arm A Clean vs Arm C Organ 2 mlp.down_proj) ===",
                flush=True,
            )
            bl_p = encode_items(tok, blind_items)
            cb_p = encode_items(tok, c_blind_items)
            Q_bl, Q_cb = len(blind_items), len(c_blind_items)

            # STAGE 1: Fast Ballistic System-1 Greedy Pass (1.0x) on ALL 1,319 + 250 C!
            t_s1 = time.time()
            g_outs, g_concepts, g_proprio = e.generate_routed(
                bl_p, [(None, 0.0)] * Q_bl, n=1, temperature=0.0, max_tokens=768, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            c_outs, c_concepts, c_proprio = e.generate_routed(
                cb_p, [(None, 0.0)] * Q_cb, n=1, temperature=0.0, max_tokens=24, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            dt_s1 = time.time() - t_s1

            host_bl_ok, host_bl_tok = [], []
            bl_c_late0, bl_c_mid0 = [], []
            X_bl_s = torch.zeros(Q_bl, DIM_SINGLE, dtype=torch.float32)
            for i, it in enumerate(blind_items):
                seq, _, txt = g_outs[i][0]
                host_bl_ok.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
                host_bl_tok.append(len(seq))
                cl, cm = _split_c(g_concepts[i], l_mid, l_late)
                bl_c_late0.append(cl); bl_c_mid0.append(cm)
                X_bl_s[i] = extract_single_features(g_proprio[i][0], cl, manifold, concepts_mid=cm, max_tokens=768)

            host_c_ok = []
            X_cb_s = torch.zeros(Q_cb, DIM_SINGLE, dtype=torch.float32)
            for i, it in enumerate(c_blind_items):
                _, _, txt = c_outs[i][0]
                host_c_ok.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
                cl, cm = _split_c(c_concepts[i], l_mid, l_late)
                X_cb_s[i] = extract_single_features(c_proprio[i][0], cl, manifold, concepts_mid=cm, max_tokens=24)

            host_bl_t = torch.tensor(host_bl_ok, dtype=torch.bool)
            bl_risk, bl_trig = critic_m8.score_trigger(X_bl_s)
            _, cb_trig = critic_m8.score_trigger(X_cb_s)
            bl_auroc = auroc_score(~host_bl_t, bl_risk)
            flagged_ids = bl_trig.nonzero(as_tuple=False).flatten().tolist()
            c_flagged_ids = cb_trig.nonzero(as_tuple=False).flatten().tolist()
            bl_fail_rec = float((bl_trig & (~host_bl_t)).sum().item() / max(int((~host_bl_t).sum().item()), 1))
            bl_pass_fpr = float((bl_trig & host_bl_t).sum().item() / max(int(host_bl_t.sum().item()), 1))

            print(
                f"  Stage 1 (Ballistic Greedy, {dt_s1:.1f}s) | Clean Host={sum(host_bl_ok)}/{Q_bl} ({100*sum(host_bl_ok)/Q_bl:.2f}%) | C={sum(host_c_ok)}/{Q_cb}",
                flush=True,
            )
            print(
                f"  Organ 1A Dual-Layer LIVE | Blind AUROC={bl_auroc:.4f} | Flagged={len(flagged_ids)}/{Q_bl} ({100*len(flagged_ids)/Q_bl:.1f}%) | "
                f"FailRec={100*bl_fail_rec:.1f}% vs PassFPR={100*bl_pass_fpr:.1f}% (sel={bl_fail_rec/max(bl_pass_fpr,1e-4):.2f}x) | C_trig={len(c_flagged_ids)}/{Q_cb}",
                flush=True,
            )

            # STAGE 2A: 7 clean-host neuromodulatory pulses ONLY on flagged prompts!
            t_2a = time.time()
            s2a_p, s2a_r, s2a_m = [], [], []
            for qi in flagged_ids:
                for k in range(args.k_alt):
                    s2a_p.append(bl_p[qi]); s2a_r.append((None, 0.0)); s2a_m.append((qi, k))
            s2a_outs, s2a_c, s2a_pr = e.generate_routed(
                s2a_p, s2a_r, n=1, temperature=args.temp, top_p=0.95, max_tokens=768,
                seed=args.seed + 999, eos_id=im_end, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            dt_2a = time.time() - t_2a

            alt_a: Dict[int, List[Tuple[bool, int, Any, Any, Any]]] = {qi: [] for qi in flagged_ids}
            for (qi, _), row, rc, pr in zip(s2a_m, s2a_outs, s2a_c, s2a_pr):
                seq, _, txt = row[0]
                cl, cm = _split_c(rc, l_mid, l_late)
                alt_a[qi].append((bool(verify_answer(txt, blind_items[qi]["answer"], blind_items[qi]["verifier"])), len(seq), cl, cm, pr[0]))

            # STAGE 2C: 3 Living Organ 2 (`v3_ssm_graph` mlp.down_proj) specialist pulses ONE BY ONE (zero VRAM spillover!)
            t_2c = time.time()
            alt_o2: Dict[int, List[Tuple[bool, int, Any, Any, Any]]] = {qi: [] for qi in flagged_ids}
            fl_prompts = [bl_p[qi] for qi in flagged_ids]
            for si, (cid_s, bdir) in enumerate(organ2_specs):
                e.register_bundle(bdir, colony_id=cid_s, overwrite=True)
                s2c_outs, s2c_c, s2c_pr = e.generate_routed(
                    fl_prompts, [(cid_s, 1.0)] * len(fl_prompts), n=1, temperature=args.organ2_temp, top_p=0.95,
                    max_tokens=768, seed=args.seed + 1999 + si * 31, eos_id=im_end,
                    return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                e.unregister_bundles([cid_s])
                for qi, row, rc, pr in zip(flagged_ids, s2c_outs, s2c_c, s2c_pr):
                    seq, _, txt = row[0]
                    cl, cm = _split_c(rc, l_mid, l_late)
                    alt_o2[qi].append((bool(verify_answer(txt, blind_items[qi]["answer"], blind_items[qi]["verifier"])), len(seq), cl, cm, pr[0]))
            dt_2c = time.time() - t_2c

            def _score_arm(arm_name: str, get_alts_fn) -> Dict[str, Any]:
                M = 1 + args.k_alt
                X_cm = torch.zeros(len(flagged_ids), M, DIM_COMMIT, dtype=torch.float32)
                y_fl = torch.zeros(len(flagged_ids), M, dtype=torch.bool)
                extra_toks = 0
                for fi, qi in enumerate(flagged_ids):
                    alts_q = get_alts_fn(qi)
                    cl_l = [bl_c_late0[qi]] + [x[2] for x in alts_q]
                    cm_l = [bl_c_mid0[qi]] + [x[3] for x in alts_q]
                    sf_l = [X_bl_s[qi]] + [
                        extract_single_features(x[4], x[2], manifold, concepts_mid=x[3], max_tokens=768)
                        for x in alts_q
                    ]
                    y_fl[fi, 0] = host_bl_ok[qi]
                    for k, x in enumerate(alts_q):
                        y_fl[fi, k + 1] = x[0]
                        extra_toks += x[1]
                    sf_m = torch.stack(sf_l, dim=0)
                    xc_m = extract_cross_candidate_features(sf_m, cl_l, concepts_mid_list=cm_l)
                    X_cm[fi] = torch.cat([sf_m, xc_m], dim=-1)
                _, chosen = critic_m8.select_candidate(X_cm)
                sym_ok = list(host_bl_ok)
                n_ov = 0
                for fi, qi in enumerate(flagged_ids):
                    cm_i = int(chosen[fi].item())
                    if cm_i > 0:
                        n_ov += 1
                        sym_ok[qi] = bool(y_fl[fi, cm_i].item())
                resc = sum(1 for h, s in zip(host_bl_ok, sym_ok) if (not h) and s)
                brok = sum(1 for h, s in zip(host_bl_ok, sym_ok) if h and (not s))
                net = resc - brok
                p_mc = mcnemar_exact_p(resc, brok)
                fl_oracle = int((~y_fl[:, 0] & y_fl.any(dim=1)).sum().item())
                comp_m = 1.0 + (len(flagged_ids) / Q_bl) * args.k_alt
                tok_m = (sum(host_bl_tok) + extra_toks) / max(sum(host_bl_tok), 1)
                print(
                    f"  >>> BLIND [{arm_name:24s}] {sum(sym_ok)}/{Q_bl} ({100*sum(sym_ok)/Q_bl:.2f}%, "
                    f"{100*net/Q_bl:+.2f} pp, {resc}r/{brok}b, p={p_mc:.6f}) | "
                    f"comp={comp_m:.2f}x (tok {tok_m:.2f}x) | overrides={n_ov}/{len(flagged_ids)} | oracle_ceil=+{fl_oracle}",
                    flush=True,
                )
                return dict(
                    sym_ok=sym_ok, sym_right=sum(sym_ok), sym_acc=sum(sym_ok) / Q_bl,
                    delta_pp=100.0 * net / Q_bl, resc=resc, brok=brok, net=net, p_mcnemar=p_mc,
                    overrides=n_ov, flagged_oracle_resc=fl_oracle, compute_mult=comp_m, tok_compute_mult=tok_m,
                )

            n_o2 = min(len(o2_cids), args.k_alt)
            n_ch = args.k_alt - n_o2
            res_a = _score_arm("ArmA_Clean_K7", lambda qi: alt_a[qi][:args.k_alt])
            res_c = _score_arm("ArmC_Hybrid_4Clean+3Org2", lambda qi: alt_a[qi][:n_ch] + alt_o2[qi][:n_o2])

            # Paired Arm C vs Arm A McNemar comparison!
            c_beats_a = sum(1 for a, c in zip(res_a["sym_ok"], res_c["sym_ok"]) if (not a) and c)
            a_beats_c = sum(1 for a, c in zip(res_a["sym_ok"], res_c["sym_ok"]) if a and (not c))
            p_ca = mcnemar_exact_p(c_beats_a, a_beats_c)
            print(
                f"  >>> PAIRED Arm C vs Arm A: C_wins={c_beats_a}, A_wins={a_beats_c}, net={c_beats_a - a_beats_c:+d}, p={p_ca:.4f}",
                flush=True,
            )

            # Strip raw bool lists before JSON dump
            for d in (res_a, res_c):
                d.pop("sym_ok", None)
            report["blind_1319"] = dict(
                host_right=sum(host_bl_ok), host_acc=sum(host_bl_ok) / Q_bl,
                host_c_right=sum(host_c_ok), c_flagged=len(c_flagged_ids),
                auroc=bl_auroc, flagged=len(flagged_ids), flagged_rate=len(flagged_ids) / Q_bl,
                fail_recall=bl_fail_rec, pass_fpr=bl_pass_fpr,
                selectivity=bl_fail_rec / max(bl_pass_fpr, 1e-4),
                dt_s1=round(dt_s1, 1), dt_2a=round(dt_2a, 1), dt_2c=round(dt_2c, 1),
                arm_a=res_a, arm_c=res_c,
                arm_c_vs_a=dict(c_wins=c_beats_a, a_wins=a_beats_c, p_mcnemar=p_ca),
            )

        with open(out_dir / "summary.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nDone in {(time.time() - t0)/60:.1f} min -> {out_dir / 'summary.json'}", flush=True)
    finally:
        if eng is not None:
            eng.close()


if __name__ == "__main__":
    main()
