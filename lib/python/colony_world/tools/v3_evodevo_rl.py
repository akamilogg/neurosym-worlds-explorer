#!/usr/bin/env python3
"""Day/Night Evo-Devo + Latent Concept Dreaming + ColBERT-Guided Anti-Damage Evolution (Mode 2).

Shatters the three barriers that stalled single-pass evolution while keeping Mode 1 (`efficiency`) untouched
and the host 100% frozen (actuation strictly via `mlp.down_proj` through native `V3SSMGraphOp`):
  1. Compact Indirect Evo-Devo DNA (`~3,264` genes vs `160K` raw weights -> ~50x higher ES SNR,
     with species templates + depth morphogens + biologically structured species/module crossover).
  2. Night Latent Concept-Beat Dreaming Surrogate (`K=12` token beats, Ridge world model `W_dream`,
     screening 72 candidates in <0.5s on GPU with strict anti-damage selectivity filtering on `frag_ok` & `C`).
  3. Day vLLM Consolidate with zero-extra-pass live `L-2` (`L26`) centered ColBERT `MaxSim` dense guidance
     AND explicit multi-tier anti-damage penalties (super-linear break penalty on fragile `ok`, severe `C`
     penalty, dense `L26` conceptual drift penalty on `ok`, and zero-damage survival bonus).
"""
from __future__ import annotations

import argparse
import gc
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    DreamScoreWeights,
    DreamSurrogateEvaluator,
    EvoDevoConfig,
    EvoDevoDeveloper,
    build_dream_pool,
    colbert_maxsim_single,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


class _DummyHostModel:
    """Placeholder so `ColonyVLLMEngine` runs standalone without holding a duplicate HF model in VRAM."""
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


def _norm_centered(E: Optional[torch.Tensor], mu: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if E is None or E.numel() == 0:
        return None
    x = E.float()
    if mu is not None:
        x = x - mu.float().view(1, -1)
    return F.normalize(x, dim=-1)


def build_or_load_colbert_bank(
    eng: ColonyVLLMEngine,
    tok,
    train_items: List[Dict[str, Any]],
    train_prompts: List[Tuple[List[int], int]],
    c_train_items: List[Dict[str, Any]],
    c_train_prompts: List[Tuple[List[int], int]],
    host_ok: List[bool],
    *,
    cache_path: Path,
    concept_layer: int,
    chunk_size: int,
    eos_id: int,
    max_tokens: int = 640,
    max_fail_bank: int = 100,
    max_pass_bank: int = 100,
) -> Dict[str, Any]:
    """Build (or load cached) on-policy L-2 ColBERT Reference Bank + genuine fragile-ok ranking via vLLM ConceptTap."""
    if cache_path.exists():
        print(f"Loaded cached ColBERT Reference Bank from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    fail_ids = [i for i, ok in enumerate(host_ok) if not ok][:max_fail_bank]
    pass_ids = [i for i, ok in enumerate(host_ok) if ok][:max_pass_bank]
    print(
        f"\n=== PHASE 0: Building On-Policy ColBERT Reference Bank (L{concept_layer}, K={chunk_size}) "
        f"on {len(fail_ids)} fail + {len(pass_ids)} pass + {len(c_train_items)} C ===",
        flush=True,
    )
    eng.enable_concept_tap(concept_layer, chunk_size=chunk_size)

    # 1. Greedy clean-host rollouts for fail + pass + C to capture exact greedy concept trajectories
    all_g_prompts = (
        [train_prompts[i] for i in fail_ids]
        + [train_prompts[i] for i in pass_ids]
        + list(c_train_prompts)
    )
    all_g_routes = [(None, 0.0)] * len(all_g_prompts)
    g_outs, g_concepts = eng.generate_routed(
        all_g_prompts, all_g_routes, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id, return_concepts=True,
    )
    n_f, n_p = len(fail_ids), len(pass_ids)
    g_fail_outs, g_fail_c = g_outs[:n_f], g_concepts[:n_f]
    g_pass_outs, g_pass_c = g_outs[n_f:n_f + n_p], g_concepts[n_f:n_f + n_p]
    g_c_outs, g_c_c = g_outs[n_f + n_p:], g_concepts[n_f + n_p:]

    # 2. Sample K=6 stochastic clean-host rollouts on fail_ids (as separate n=1 requests for 1:1 ConceptTap!)
    K_samp = 6
    s_prompts, s_routes, s_meta = [], [], []
    for loc_i, qid in enumerate(fail_ids):
        for k in range(K_samp):
            s_prompts.append(train_prompts[qid])
            s_routes.append((None, 0.0))
            s_meta.append((loc_i, qid, k))
    s_outs, s_concepts = eng.generate_routed(
        s_prompts, s_routes, n=1, temperature=0.75, top_p=0.95, max_tokens=max_tokens,
        seed=42, eos_id=eos_id, return_concepts=True,
    )
    best_win: Dict[int, Tuple[List[int], torch.Tensor]] = {}
    for (loc_i, qid, _), row, c_mat in zip(s_meta, s_outs, s_concepts):
        if qid in best_win or c_mat is None:
            continue
        tids, _, txt = row[0]
        if verify_answer(txt, train_items[qid]["answer"], train_items[qid]["verifier"]):
            best_win[qid] = (tids, c_mat)

    fail_bank: Dict[int, Dict[str, Any]] = {}
    for loc_i, qid in enumerate(fail_ids):
        neg_tids, _, _ = g_fail_outs[loc_i][0]
        c_neg = g_fail_c[loc_i]
        win = best_win.get(qid)
        if win is None or c_neg is None:
            continue
        pos_tids, c_pos = win
        mu_q = torch.cat([c_pos.float(), c_neg.float()], dim=0).mean(0).to(torch.float16)
        ep = _norm_centered(c_pos, mu_q)
        en = _norm_centered(c_neg, mu_q)
        base_cb = colbert_maxsim_single(en, ep) - colbert_maxsim_single(en, en)
        fail_bank[qid] = dict(
            qid=qid,
            p_ids=train_prompts[qid][0],
            neg_ids=neg_tids,
            pos_ids=pos_tids,
            mu_q=mu_q,
            E_pos=ep.to(torch.float16),
            E_neg=en.to(torch.float16),
            base_cb=float(base_cb),
        )

    # 3. Sample K_frag=3 stochastic clean-host rollouts on pass_ids to rank REAL fragile-ok questions!
    eng.disable_concept_tap()
    K_frag = 3
    f_prompts, f_routes, f_meta = [], [], []
    for loc_i, qid in enumerate(pass_ids):
        for k in range(K_frag):
            f_prompts.append(train_prompts[qid])
            f_routes.append((None, 0.0))
            f_meta.append((loc_i, qid))
    f_outs = eng.generate_routed(
        f_prompts, f_routes, n=1, temperature=0.75, top_p=0.95, max_tokens=max_tokens,
        seed=1337, eos_id=eos_id, return_concepts=False,
    )
    pass_hits = {qid: 0 for qid in pass_ids}
    for (_, qid), row in zip(f_meta, f_outs):
        _, _, txt = row[0]
        if verify_answer(txt, train_items[qid]["answer"], train_items[qid]["verifier"]):
            pass_hits[qid] += 1

    pass_bank: Dict[int, Dict[str, Any]] = {}
    for loc_i, qid in enumerate(pass_ids):
        g_tids, _, g_txt = g_pass_outs[loc_i][0]
        c_ok = g_pass_c[loc_i]
        if c_ok is None or not verify_answer(g_txt, train_items[qid]["answer"], train_items[qid]["verifier"]):
            continue
        mu_q = c_ok.float().mean(0).to(torch.float16)
        e_ok = _norm_centered(c_ok, mu_q)
        fragility = 1.0 - (pass_hits[qid] / float(K_frag))  # 0.0 = rock solid, 0.75-1.0 = super fragile!
        pass_bank[qid] = dict(
            qid=qid,
            p_ids=train_prompts[qid][0],
            gen_ids=g_tids,
            mu_q=mu_q,
            E_ok=e_ok.to(torch.float16),
            fragility=float(fragility),
            tok_len=len(g_tids),
        )

    c_bank: List[Dict[str, Any]] = []
    for loc_i, it in enumerate(c_train_items):
        g_tids, _, g_txt = g_c_outs[loc_i][0]
        c_mat = g_c_c[loc_i]
        if c_mat is None or not verify_answer(g_txt, it["answer"], it["verifier"]):
            continue
        mu_q = c_mat.float().mean(0).to(torch.float16)
        c_bank.append(dict(
            ci=loc_i,
            p_ids=c_train_prompts[loc_i][0],
            gen_ids=g_tids,
            mu_q=mu_q,
            E_ok=_norm_centered(c_mat, mu_q).to(torch.float16),
        ))

    n_frag = sum(1 for v in pass_bank.values() if v["fragility"] > 0.0)
    print(
        f"ColBERT Bank built in {time.time() - t0:.1f}s | fail_with_ref+={len(fail_bank)}/{len(fail_ids)} "
        f"| pass_bank={len(pass_bank)} (genuine fragile_ok={n_frag}) | c_bank={len(c_bank)}",
        flush=True,
    )
    bank = dict(fail_bank=fail_bank, pass_bank=pass_bank, c_bank=c_bank, concept_layer=concept_layer, chunk_size=chunk_size)
    torch.save(bank, cache_path)
    return bank


def eval_colonies_with_colbert(
    eng: ColonyVLLMEngine,
    cids: List[str],
    *,
    fail_qids: List[int],
    ok_qids: List[int],
    c_idxs: List[int],
    train_items: List[Dict[str, Any]],
    train_prompts: List[Tuple[List[int], int]],
    c_items: List[Dict[str, Any]],
    c_prompts: List[Tuple[List[int], int]],
    fail_bank: Dict[int, Dict[str, Any]],
    pass_bank: Dict[int, Dict[str, Any]],
    c_bank_by_i: Dict[int, Dict[str, Any]],
    dose: float,
    max_tokens: int,
    eos_id: int,
) -> Dict[str, Dict[str, Any]]:
    """Run all candidate colonies on stratified `(fail, ok, C)` in ONE heterogeneous vLLM pass with free L-2 concepts!"""
    q_prompts = (
        [train_prompts[q] for q in fail_qids]
        + [train_prompts[q] for q in ok_qids]
        + [c_prompts[ci] for ci in c_idxs]
    )
    Q_f, Q_ok, Q_c = len(fail_qids), len(ok_qids), len(c_idxs)
    Q_tot = Q_f + Q_ok + Q_c

    all_prompts = []
    all_routes = []
    for cid in cids:
        all_prompts.extend(q_prompts)
        all_routes.extend([(cid, float(dose))] * Q_tot)

    outs, concepts = eng.generate_routed(
        all_prompts, all_routes, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id, return_concepts=True,
    )

    stats: Dict[str, Dict[str, Any]] = {}
    for w_i, cid in enumerate(cids):
        off = w_i * Q_tot
        resc = 0
        brok = 0
        c_brok = 0
        cb_gains = []
        ok_drifts = []
        tot_tok = 0

        # 1. Fail slice: rescues + centered L-2 ColBERT MaxSim shift toward host ref+ and away from ref-
        for j, qid in enumerate(fail_qids):
            seq, _, txt = outs[off + j][0]
            tot_tok += len(seq)
            if verify_answer(txt, train_items[qid]["answer"], train_items[qid]["verifier"]):
                resc += 1
            ref = fail_bank.get(qid)
            c_mat = concepts[off + j]
            if ref is not None and c_mat is not None:
                ec = _norm_centered(c_mat, ref["mu_q"])
                sc = colbert_maxsim_single(ec, ref["E_pos"]) - colbert_maxsim_single(ec, ref["E_neg"])
                cb_gains.append(sc - ref["base_cb"])

        # 2. Pass / fragile_ok slice: breaks + dense L-2 pre-damage conceptual drift away from host ok trace!
        for j, qid in enumerate(ok_qids):
            idx = off + Q_f + j
            seq, _, txt = outs[idx][0]
            tot_tok += len(seq)
            if not verify_answer(txt, train_items[qid]["answer"], train_items[qid]["verifier"]):
                brok += 1
            ref = pass_bank.get(qid)
            c_mat = concepts[idx]
            if ref is not None and c_mat is not None:
                ec = _norm_centered(c_mat, ref["mu_q"])
                # Drift in [0, 2]: 0 = identical concepts to winning host trace; high = destabilizing ok trace!
                ok_drifts.append(max(0.0, 1.0 - colbert_maxsim_single(ec, ref["E_ok"])))

        # 3. Control C slice: strict preservation!
        for j, ci in enumerate(c_idxs):
            idx = off + Q_f + Q_ok + j
            seq, _, txt = outs[idx][0]
            tot_tok += len(seq)
            if not verify_answer(txt, c_items[ci]["answer"], c_items[ci]["verifier"]):
                c_brok += 1

        stats[cid] = dict(
            resc=resc,
            brok=brok,
            c_brok=c_brok,
            cb_gain=float(sum(cb_gains) / max(len(cb_gains), 1)),
            ok_drift=float(sum(ok_drifts) / max(len(ok_drifts), 1)),
            mean_tok=tot_tok / max(Q_tot, 1),
        )
    return stats


def compute_anti_damage_fitness(
    st: Dict[str, Any],
    *,
    n_fail: int,
    n_ok: int,
    damage_mult: float,
    damage_quad: float,
    c_damage_mult: float,
    w_colbert: float,
    w_ok_drift: float,
    zero_dmg_bonus: float,
) -> float:
    """Asymmetric ColBERT + Anti-Damage fitness that strongly penalizes seeds failing to avoid damages."""
    resc = float(st["resc"])
    brok = float(st["brok"])
    c_brok = float(st["c_brok"])
    cb_term = float(w_colbert) * float(st["cb_gain"]) * float(n_fail)
    drift_pen = float(w_ok_drift) * float(st["ok_drift"]) * float(n_ok)
    quad_pen = float(damage_quad) * (max(0.0, brok - 1.0) ** 2)
    dmg_pen = float(damage_mult) * brok + quad_pen + float(c_damage_mult) * c_brok + drift_pen
    bonus = float(zero_dmg_bonus) if (resc > 0.0 and brok == 0.0 and c_brok == 0.0) else 0.0
    return resc + cb_term - dmg_pen + bonus


def eval_disjoint_holdout(
    eng: ColonyVLLMEngine,
    cids: List[Optional[str]],
    eval_items: List[Dict[str, Any]],
    eval_prompts: List[Tuple[List[int], int]],
    c_eval_items: List[Dict[str, Any]],
    c_eval_prompts: List[Tuple[List[int], int]],
    *,
    dose: float,
    max_tokens: int,
    eos_id: int,
) -> Dict[Optional[str], Dict[str, Any]]:
    """Evaluate one or more bundles on disjoint holdout gsm8k_std + C (concept_tap disabled for speed)."""
    eng.disable_concept_tap()
    Q_g, Q_c = len(eval_items), len(c_eval_items)
    Q_tot = Q_g + Q_c
    all_p, all_r = [], []
    for cid in cids:
        fs = 0.0 if cid is None else float(dose)
        all_p.extend(eval_prompts)
        all_p.extend(c_eval_prompts)
        all_r.extend([(cid, fs)] * Q_tot)
    outs = eng.generate_routed(all_p, all_r, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id)
    res: Dict[Optional[str], Dict[str, Any]] = {}
    for wi, cid in enumerate(cids):
        off = wi * Q_tot
        g_ok, c_ok = [], []
        g_tok = 0
        for j, it in enumerate(eval_items):
            seq, _, txt = outs[off + j][0]
            g_tok += len(seq)
            g_ok.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
        for j, it in enumerate(c_eval_items):
            _, _, txt = outs[off + Q_g + j][0]
            c_ok.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
        res[cid] = dict(
            g_ok=g_ok,
            g_right=sum(g_ok),
            c_right=sum(c_ok),
            g_tok=g_tok / max(Q_g, 1),
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-evodevo-gsm8k-std"))
    ap.add_argument("--host-ok-cache", default=str(ROOT / "runs" / "v3-vllm-rl-gsm8k-std" / "host_train_ok_1200.json"))
    ap.add_argument("--n-life", type=int, default=1200)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--n-c-train", type=int, default=24)
    ap.add_argument("--n-c-eval", type=int, default=50)
    ap.add_argument("--gens", type=int, default=16, help="Day/Night Evo-Devo generations")
    ap.add_argument("--dream-pairs", type=int, default=32, help="Antithetic pairs screened in Night Dreaming")
    ap.add_argument("--dream-cross", type=int, default=8, help="Species/module crossovers screened in Night Dreaming")
    ap.add_argument("--vllm-pairs", type=int, default=4, help="Top Dream-vetted antithetic pairs sent to vLLM")
    ap.add_argument("--vllm-cross", type=int, default=2, help="Top Dream-vetted crossovers sent to vLLM")
    ap.add_argument("--batch-fail", type=int, default=14)
    ap.add_argument("--batch-ok", type=int, default=18)
    ap.add_argument("--batch-c", type=int, default=6)
    ap.add_argument("--N", type=int, default=84)
    ap.add_argument("--species", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.14)
    ap.add_argument("--sigma-min", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--gate-bias", type=float, default=-2.2)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--comm-decay", type=float, default=0.70)
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--chunk-size", type=int, default=12)
    # Anti-damage + ColBERT weights
    ap.add_argument("--damage-mult", type=float, default=2.5, help="Linear asymmetric penalty per broken ok q")
    ap.add_argument("--damage-quad", type=float, default=0.75, help="Extra quadratic penalty for >1 breaks")
    ap.add_argument("--c-damage-mult", type=float, default=4.0, help="Severe penalty per broken C control q")
    ap.add_argument("--w-colbert", type=float, default=1.5, help="Dense centered L-2 ColBERT gain weight on fail")
    ap.add_argument("--w-ok-drift", type=float, default=1.0, help="Dense L-2 pre-damage drift penalty on ok")
    ap.add_argument("--zero-dmg-bonus", type=float, default=0.5, help="Bonus when resc>0 and brok==0 and c_brok==0")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end < 0:
        im_end = tok.eos_token_id

    # Inspect frozen host dimensions directly from config (100% architecture-agnostic!)
    with open(Path(args.model) / "config.json") as f:
        mcfg = json.load(f)
    L = int(mcfg["num_hidden_layers"])
    H = int(mcfg["intermediate_size"])
    D = int(mcfg["hidden_size"])
    concept_layer = L - 2

    ed_cfg = EvoDevoConfig(L=L, H=H, D=D, N=args.N, n_species=args.species, patch_seed=args.seed)
    dev_map = EvoDevoDeveloper(ed_cfg, device="cpu")
    print(
        f"Evo-Devo V3 initialized | host=(L={L}, H={H}, D={D}) | N={args.N}, S={args.species} "
        f"| DNA dim={dev_map.dna_dim:,} (~{160776 / dev_map.dna_dim:.1f}x compact!) | concept_layer=L{concept_layer}",
        flush=True,
    )

    # Load strict train / disjoint holdout / disjoint C splits
    b_gsm = load_benchmark("gsm8k_std", n_life=args.n_life + args.n_eval, n_holdout=1, n_reserved=1)
    train_items = b_gsm["life"][:args.n_life]
    eval_items = b_gsm["life"][args.n_life:args.n_life + args.n_eval]

    b_c = load_benchmark("C", n_life=args.n_c_train + args.n_c_eval, n_holdout=1, n_reserved=1)
    c_train_items = b_c["life"][:args.n_c_train]
    c_eval_items = b_c["life"][args.n_c_train:args.n_c_train + args.n_c_eval]

    train_prompts = encode_items(tok, train_items)
    eval_prompts = encode_items(tok, eval_items)
    c_train_prompts = encode_items(tok, c_train_items)
    c_eval_prompts = encode_items(tok, c_eval_items)

    eng = ColonyVLLMEngine(
        _DummyHostModel(), "cuda", tok, args.model,
        beta=args.beta, max_model_len=2048, max_num_seqs=64,
        log=lambda m: print(m, flush=True),
    )

    # 1. Host baseline on train (reuses existing cache if available)
    host_cache = Path(args.host_ok_cache)
    local_host_cache = out_dir / "host_train_ok.json"
    if host_cache.exists():
        with open(host_cache) as f:
            hc = json.load(f)
        host_ok = hc["ok"][:args.n_life]
        print(f"Loaded host train baseline ({sum(host_ok)}/{len(host_ok)} = {100*sum(host_ok)/len(host_ok):.1f}%) from {host_cache}", flush=True)
    elif local_host_cache.exists():
        with open(local_host_cache) as f:
            host_ok = json.load(f)["ok"]
    else:
        eng.acquire()
        outs = eng.generate_routed(
            train_prompts, [(None, 0.0)] * len(train_prompts), n=1, temperature=0.0, max_tokens=args.max_tokens, eos_id=im_end,
        )
        host_ok = [bool(verify_answer(row[0][2], it["answer"], it["verifier"])) for it, row in zip(train_items, outs)]
        with open(local_host_cache, "w") as f:
            json.dump({"ok": host_ok}, f)
        print(f"Computed host train baseline: {sum(host_ok)}/{len(host_ok)} ({100*sum(host_ok)/len(host_ok):.1f}%)", flush=True)

    # 2. Phase 0: On-Policy ColBERT Reference Bank + Genuine Fragile-OK Ranking
    bank_path = out_dir / "colbert_ref_bank.pt"
    bank = build_or_load_colbert_bank(
        eng, tok, train_items, train_prompts, c_train_items, c_train_prompts, host_ok,
        cache_path=bank_path, concept_layer=concept_layer, chunk_size=args.chunk_size,
        eos_id=im_end, max_tokens=args.max_tokens,
    )
    fail_bank: Dict[int, Dict[str, Any]] = bank["fail_bank"]
    pass_bank: Dict[int, Dict[str, Any]] = bank["pass_bank"]
    c_bank: List[Dict[str, Any]] = bank["c_bank"]
    c_bank_by_i = {rec["ci"]: rec for rec in c_bank}

    # 3. Phase 1: Night Latent Concept-Beat Dreaming Pool (cached on disk!)
    dream_pool_path = out_dir / "dream_pool.pt"
    if dream_pool_path.exists():
        dream_pool = torch.load(dream_pool_path, map_location="cpu", weights_only=False)
        print(f"Loaded cached Night Dreaming Pool from {dream_pool_path}: {dream_pool['meta']}", flush=True)
    else:
        eng.release()
        gc.collect()
        torch.cuda.empty_cache()
        print("\n=== PHASE 1: Building Night Latent Concept-Beat Dreaming Pool (HF frozen host) ===", flush=True)
        t_dp = time.time()
        hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
        hf_model.eval()
        for p in hf_model.parameters():
            p.requires_grad_(False)

        # Pick 28 fail traces, 28 MOST FRAGILE ok traces, and 12 C traces for Dream Sleep!
        fail_for_dream = list(fail_bank.values())[:28]
        ok_sorted_frag = sorted(pass_bank.values(), key=lambda r: (-r["fragility"], -r["tok_len"]))
        ok_for_dream = ok_sorted_frag[:28]
        c_for_dream = c_bank[:12]

        dream_pool = build_dream_pool(
            hf_model, dev_map,
            fail_traces=fail_for_dream,
            ok_traces=ok_for_dream,
            c_traces=c_for_dream,
            chunk_size=args.chunk_size,
            concept_layer=concept_layer,
            concept_dim=128,
            device="cuda",
        )
        torch.save(dream_pool, dream_pool_path)
        del hf_model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Dream Pool built in {time.time() - t_dp:.1f}s | {dream_pool['meta']}", flush=True)

    # Acquire resident vLLM engine ONCE for all generations + attach VRAM-tiny GPU Dream Evaluator!
    eng.acquire()
    dream_eval = DreamSurrogateEvaluator(
        dream_pool, dev_map,
        comm_decay=args.comm_decay, gate_bias=args.gate_bias, beta=args.beta, device="cuda",
    )
    dream_weights = DreamScoreWeights(
        w_colbert=1.5,
        w_drift_ok=3.0,
        w_drift_c=4.0,
        w_act_ok=1.5,
        w_act_c=2.5,
        w_selectivity=3.0,
        ok_fail_ratio_cap=0.72,
        c_fail_ratio_cap=0.45,
        dream_horizon=3,
    )

    # Evaluate clean host on disjoint holdout + C ONCE!
    h_eval_cache = out_dir / "host_eval_baseline.json"
    if h_eval_cache.exists():
        with open(h_eval_cache) as f:
            h_eval = json.load(f)
    else:
        h_res = eval_disjoint_holdout(
            eng, [None], eval_items, eval_prompts, c_eval_items, c_eval_prompts,
            dose=0.0, max_tokens=args.max_tokens, eos_id=im_end,
        )[None]
        h_eval = h_res
        with open(h_eval_cache, "w") as f:
            json.dump(h_eval, f)
    print(
        f"Disjoint Holdout Host Baseline | gsm8k_std={h_eval['g_right']}/{len(eval_items)} "
        f"({100*h_eval['g_right']/len(eval_items):.2f}%, tok={h_eval['g_tok']:.1f}) "
        f"| C={h_eval['c_right']}/{len(c_eval_items)}",
        flush=True,
    )

    # Enable live L-2 ConceptTap for evolution loop!
    eng.enable_concept_tap(concept_layer, chunk_size=args.chunk_size)

    # Prepare stratified pools for sampling training mini-batches
    fail_pool_ids = sorted(fail_bank.keys())
    ok_sorted_ids = [r["qid"] for r in sorted(pass_bank.values(), key=lambda r: (-r["fragility"], -r["tok_len"]))]
    n_frag_split = max(1, len(ok_sorted_ids) // 2)
    frag_ok_pool = ok_sorted_ids[:n_frag_split]
    solid_ok_pool = ok_sorted_ids[n_frag_split:] or ok_sorted_ids
    c_pool_idxs = [r["ci"] for r in c_bank]

    # Initialize or resume Evo-Devo DNA + Adam state + Hall-of-Fame archive
    state_path = out_dir / "evodevo_state.pt"
    champ_bundle_dir = out_dir / "champion_evodevo.colony"
    champ_dna_path = out_dir / "champion_evodevo_dna.pt"
    if args.resume and state_path.exists():
        st_ck = torch.load(state_path, map_location="cpu", weights_only=False)
        theta = st_ck["theta"].float()
        adam_m = st_ck["adam_m"].float()
        adam_v = st_ck["adam_v"].float()
        start_gen = int(st_ck["gen"]) + 1
        archive: List[Tuple[float, int, torch.Tensor]] = st_ck["archive"]
        best_val_net = int(st_ck["best_val_net"])
        best_val_score = float(st_ck["best_val_score"])
        best_champ_theta = st_ck["best_champ_theta"].float()
        history: List[Dict[str, Any]] = st_ck["history"]
        print(f"Resumed Evo-Devo state at gen {start_gen} | best_val_net={best_val_net:+d}", flush=True)
    else:
        theta = dev_map.init_dna(seed=args.seed, init_gate_bias=-0.35).cpu()
        adam_m = torch.zeros_like(theta)
        adam_v = torch.zeros_like(theta)
        start_gen = 1
        archive = [(0.0, 0, theta.clone())]
        best_val_net = 0
        best_val_score = 0.0
        best_champ_theta = theta.clone()
        history = []

    rng = torch.Generator().manual_seed(args.seed + 1000 * start_gen)
    tmp_dir = Path(tempfile.mkdtemp(prefix="evodevo_bundles_"))
    print(
        f"\n=== PHASE 2: Day/Night Evo-Devo Evolution ({start_gen}..{start_gen + args.gens - 1}) | "
        f"Dream {2*args.dream_pairs + args.dream_cross} -> vLLM {2*args.vllm_pairs + args.vllm_cross} | "
        f"dmg_mult={args.damage_mult}, dmg_quad={args.damage_quad}, c_mult={args.c_damage_mult}, "
        f"w_cb={args.w_colbert}, w_ok_drift={args.w_ok_drift} ===",
        flush=True,
    )

    try:
        end_gen = start_gen + args.gens - 1
        for gen in range(start_gen, end_gen + 1):
            t_g = time.time()
            # Smooth cosine annealing of ES sigma
            prog = (gen - start_gen) / max(args.gens - 1, 1)
            sigma = args.sigma_min + 0.5 * (args.sigma - args.sigma_min) * (1.0 + math.cos(math.pi * prog))

            # ---------------- NIGHT: Latent Concept Dreaming Pre-Screen (~0.4s GPU) ----------------
            eps_all = torch.randn(args.dream_pairs, dev_map.dna_dim, generator=rng)
            cand_pairs_pos = (theta.unsqueeze(0) + sigma * eps_all).clamp(-3.5, 3.5)
            cand_pairs_neg = (theta.unsqueeze(0) - sigma * eps_all).clamp(-3.5, 3.5)

            # Biologically structured crossovers from Hall-of-Fame archive
            cross_list: List[torch.Tensor] = []
            for ci in range(args.dream_cross):
                if len(archive) >= 2:
                    i_a = int(torch.randint(0, len(archive), (1,), generator=rng).item())
                    i_b = int(torch.randint(0, len(archive), (1,), generator=rng).item())
                    if i_a == i_b:
                        i_b = (i_a + 1) % len(archive)
                    pa, pb = archive[i_a][2], archive[i_b][2]
                else:
                    pa = theta
                    pb = (theta + sigma * torch.randn(dev_map.dna_dim, generator=rng)).clamp(-3.5, 3.5)
                mode = "species" if (ci % 2 == 0) else "module"
                ch = dev_map.crossover(pa, pb, gen=rng, mode=mode)
                ch = (ch + (0.5 * sigma) * torch.randn(dev_map.dna_dim, generator=rng)).clamp(-3.5, 3.5)
                cross_list.append(ch)
            cand_cross = torch.stack(cross_list, dim=0) if cross_list else torch.empty(0, dev_map.dna_dim)

            all_dream_thetas = torch.cat([cand_pairs_pos, cand_pairs_neg, cand_cross], dim=0)
            t_dr = time.time()
            dr = dream_eval.evaluate_population(all_dream_thetas, weights=dream_weights, chunk_size=16)
            dt_dream = time.time() - t_dr

            np_d = args.dream_pairs
            sc_pos = dr["score"][:np_d]
            sc_neg = dr["score"][np_d:2 * np_d]
            # Rank antithetic pairs by anti-damage quality + directional signal contrast!
            pair_rank_score = torch.maximum(sc_pos, sc_neg) + 0.5 * (sc_pos - sc_neg).abs()
            top_pair_idx = torch.topk(pair_rank_score, k=min(args.vllm_pairs, np_d)).indices.tolist()

            sc_cross = dr["score"][2 * np_d:]
            n_vc = min(args.vllm_cross, len(sc_cross))
            top_cross_idx = torch.topk(sc_cross, k=n_vc).indices.tolist() if n_vc > 0 else []

            # Export and register ONLY the Dream-vetted top candidates in vLLM!
            cids: List[str] = []
            cand_thetas: Dict[str, torch.Tensor] = {}
            pair_cids: List[Tuple[int, str, str]] = []
            for p_rank, pi in enumerate(top_pair_idx):
                cid_p = f"ed_g{gen}_p{p_rank}_pos"
                cid_n = f"ed_g{gen}_p{p_rank}_neg"
                for cid_x, th_x in ((cid_p, cand_pairs_pos[pi]), (cid_n, cand_pairs_neg[pi])):
                    bpath = dev_map.export_bundle(
                        th_x, tmp_dir / f"{cid_x}.colony", cid_x,
                        comm_decay=args.comm_decay, gate_bias=args.gate_bias, beta=args.beta,
                    )
                    eng.register_bundle(bpath, colony_id=cid_x, overwrite=True)
                    cids.append(cid_x)
                    cand_thetas[cid_x] = th_x
                pair_cids.append((pi, cid_p, cid_n))

            cross_cids: List[str] = []
            for c_rank, ci in enumerate(top_cross_idx):
                cid_c = f"ed_g{gen}_x{c_rank}"
                th_c = cand_cross[ci]
                bpath = dev_map.export_bundle(
                    th_c, tmp_dir / f"{cid_c}.colony", cid_c,
                    comm_decay=args.comm_decay, gate_bias=args.gate_bias, beta=args.beta,
                )
                eng.register_bundle(bpath, colony_id=cid_c, overwrite=True)
                cids.append(cid_c)
                cross_cids.append(cid_c)
                cand_thetas[cid_c] = th_c

            # ---------------- DAY: vLLM Consolidate + Live L-2 ColBERT + Anti-Damage ----------------
            # Stratified batch: 14 fail + 18 ok (70% fragile!) + 6 C
            bf = min(args.batch_fail, len(fail_pool_ids))
            f_perm = torch.randperm(len(fail_pool_ids), generator=rng)[:bf].tolist()
            b_fail_qids = [fail_pool_ids[i] for i in f_perm]

            n_frag_pick = min(int(round(0.70 * args.batch_ok)), len(frag_ok_pool))
            n_sol_pick = min(args.batch_ok - n_frag_pick, len(solid_ok_pool))
            b_ok_qids = (
                [frag_ok_pool[i] for i in torch.randperm(len(frag_ok_pool), generator=rng)[:n_frag_pick].tolist()]
                + [solid_ok_pool[i] for i in torch.randperm(len(solid_ok_pool), generator=rng)[:n_sol_pick].tolist()]
            )
            bc = min(args.batch_c, len(c_pool_idxs))
            b_c_idxs = [c_pool_idxs[i] for i in torch.randperm(len(c_pool_idxs), generator=rng)[:bc].tolist()]

            t_vl = time.time()
            v_stats = eval_colonies_with_colbert(
                eng, cids,
                fail_qids=b_fail_qids, ok_qids=b_ok_qids, c_idxs=b_c_idxs,
                train_items=train_items, train_prompts=train_prompts,
                c_items=c_train_items, c_prompts=c_train_prompts,
                fail_bank=fail_bank, pass_bank=pass_bank, c_bank_by_i=c_bank_by_i,
                dose=args.dose, max_tokens=args.max_tokens, eos_id=im_end,
            )
            dt_vllm = time.time() - t_vl
            eng.unregister_bundles(cids)

            # Compute rich Anti-Damage + ColBERT fitness for every candidate
            fits: Dict[str, float] = {}
            for cid in cids:
                fits[cid] = compute_anti_damage_fitness(
                    v_stats[cid],
                    n_fail=len(b_fail_qids),
                    n_ok=len(b_ok_qids),
                    damage_mult=args.damage_mult,
                    damage_quad=args.damage_quad,
                    c_damage_mult=args.c_damage_mult,
                    w_colbert=args.w_colbert,
                    w_ok_drift=args.w_ok_drift,
                    zero_dmg_bonus=args.zero_dmg_bonus,
                )

            # Centered antithetic ES gradient over the Dream-vetted pairs (Adam update on compact DNA!)
            diffs = torch.tensor([fits[cp] - fits[cn] for _, cp, cn in pair_cids], dtype=torch.float32)
            diff_std = float(diffs.std(unbiased=False).item())
            grad = torch.zeros_like(theta)
            if diff_std > 1e-6:
                for (pi, cp, cn), d_val in zip(pair_cids, diffs.tolist()):
                    grad.add_(eps_all[pi], alpha=(d_val / (2.0 * diff_std * len(pair_cids))))
                # Adam ascent step
                b1, b2, eps_a = 0.85, 0.99, 1e-8
                adam_m.mul_(b1).add_(grad, alpha=1.0 - b1)
                adam_v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                m_hat = adam_m / (1.0 - b1 ** gen)
                v_hat = adam_v / (1.0 - b2 ** gen)
                theta = (theta + args.lr * m_hat / (v_hat.sqrt() + eps_a)).clamp(-3.5, 3.5)

            # Hall-of-Fame elitism: prioritize candidates that AVOID DAMAGES (brok + c_brok == 0 or lowest)!
            best_cid = max(cids, key=lambda c: fits[c])
            best_st = v_stats[best_cid]
            best_fit = fits[best_cid]
            best_tot_brok = best_st["brok"] + best_st["c_brok"]

            # Insert into archive (keep top 6 sorted by fitness, penalizing high breaks)
            archive.append((float(best_fit), int(best_tot_brok), cand_thetas[best_cid].clone()))
            archive.sort(key=lambda x: (x[0] - 0.5 * x[1]), reverse=True)
            archive = archive[:6]

            # If a zero-damage (or strictly winning) crossover/candidate beat everything cleanly, pull theta gently toward it!
            if best_st["resc"] > 0 and best_tot_brok == 0:
                theta = (0.80 * theta + 0.20 * cand_thetas[best_cid]).clamp(-3.5, 3.5)

            # Summary telemetry
            avg_resc = sum(v_stats[c]["resc"] for c in cids) / len(cids)
            avg_brok = sum(v_stats[c]["brok"] for c in cids) / len(cids)
            avg_cb = sum(v_stats[c]["cb_gain"] for c in cids) / len(cids)
            avg_dr = sum(v_stats[c]["ok_drift"] for c in cids) / len(cids)
            dr_g_f = float(dr["gate_fail"].mean().item())
            dr_g_ok = float(dr["gate_ok"].mean().item())
            dr_g_c = float(dr["gate_c"].mean().item())

            rec = dict(
                gen=gen, sigma=sigma, dt_dream=dt_dream, dt_vllm=dt_vllm,
                best_cid=best_cid, best_fit=best_fit,
                best_resc=best_st["resc"], best_brok=best_st["brok"], best_c_brok=best_st["c_brok"],
                best_cb_gain=best_st["cb_gain"], best_ok_drift=best_st["ok_drift"],
                avg_resc=avg_resc, avg_brok=avg_brok, avg_cb=avg_cb, avg_ok_drift=avg_dr,
                dream_gate_fail=dr_g_f, dream_gate_ok=dr_g_ok, dream_gate_c=dr_g_c,
            )
            history.append(rec)
            print(
                f"Gen {gen:02d}/{end_gen:02d} [{dt_dream:.2f}s dream + {dt_vllm:.1f}s vLLM] | "
                f"best={best_cid} fit={best_fit:+.2f} (resc={best_st['resc']}/{bf}, brok={best_st['brok']}/{len(b_ok_qids)}, "
                f"c_brok={best_st['c_brok']}/{bc}, cb={best_st['cb_gain']:+.4f}, ok_drift={best_st['ok_drift']:.4f}) | "
                f"pop avg r={avg_resc:.2f} b={avg_brok:.2f} | dream gate(f/ok/c)={dr_g_f:.3f}/{dr_g_ok:.3f}/{dr_g_c:.3f}",
                flush=True,
            )

            # Periodic Disjoint Holdout Validation (150 unseen gsm8k_std + 50 unseen C)!
            if (gen % args.eval_every == 0) or (gen == end_gen):
                val_cands: List[Tuple[str, torch.Tensor]] = [("mean", theta)]
                if archive and not torch.allclose(archive[0][2], theta):
                    val_cands.append(("elite", archive[0][2]))
                val_cids = []
                for tag_v, th_v in val_cands:
                    cid_v = f"val_g{gen}_{tag_v}"
                    bp = dev_map.export_bundle(
                        th_v, tmp_dir / f"{cid_v}.colony", cid_v,
                        comm_decay=args.comm_decay, gate_bias=args.gate_bias, beta=args.beta,
                    )
                    eng.register_bundle(bp, colony_id=cid_v, overwrite=True)
                    val_cids.append((tag_v, cid_v, th_v))

                t_ev = time.time()
                vres = eval_disjoint_holdout(
                    eng, [c for _, c, _ in val_cids], eval_items, eval_prompts, c_eval_items, c_eval_prompts,
                    dose=args.dose, max_tokens=args.max_tokens, eos_id=im_end,
                )
                eng.unregister_bundles([c for _, c, _ in val_cids])
                # Re-enable ConceptTap for next generation!
                eng.enable_concept_tap(concept_layer, chunk_size=args.chunk_size)

                for tag_v, cid_v, th_v in val_cids:
                    r_v = vres[cid_v]
                    resc_v = sum(1 for h, c in zip(h_eval["g_ok"], r_v["g_ok"]) if (not h) and c)
                    brok_v = sum(1 for h, c in zip(h_eval["g_ok"], r_v["g_ok"]) if h and (not c))
                    net_v = resc_v - brok_v
                    p_mc = mcnemar_exact_p(resc_v, brok_v)
                    c_ok_v = r_v["c_right"]
                    # Anti-damage validation score: strictly rewards net gain + penalizes breaks & C drop
                    val_sc = net_v - 0.5 * brok_v - 3.0 * max(0, h_eval["c_right"] - c_ok_v)
                    print(
                        f"  >>> HOLDOUT [{tag_v:5s}] [{time.time() - t_ev:.1f}s] gsm8k={r_v['g_right']}/{len(eval_items)} "
                        f"({100*r_v['g_right']/len(eval_items):.2f}%, {net_v:+d} [{resc_v}r/{brok_v}b], p={p_mc:.4f}, tok={r_v['g_tok']:.1f}) "
                        f"| C={c_ok_v}/{len(c_eval_items)} | val_score={val_sc:+.2f}",
                        flush=True,
                    )
                    if c_ok_v >= h_eval["c_right"] and (net_v > best_val_net or (net_v == best_val_net and val_sc > best_val_score)):
                        best_val_net = net_v
                        best_val_score = val_sc
                        best_champ_theta = th_v.clone()
                        dev_map.export_bundle(
                            best_champ_theta, champ_bundle_dir, "v3_evodevo_champ",
                            comm_decay=args.comm_decay, gate_bias=args.gate_bias, beta=args.beta,
                            metrics=dict(
                                gen=gen, tag=tag_v,
                                holdout_right=r_v["g_right"], holdout_n=len(eval_items),
                                resc=resc_v, brok=brok_v, net=net_v, p_mcnemar=p_mc,
                                c_right=c_ok_v, c_n=len(c_eval_items),
                            ),
                        )
                        torch.save(dict(theta=best_champ_theta, cfg=ed_cfg.__dict__, gen=gen), champ_dna_path)
                        print(f"      *** NEW CHAMPION SAVED -> {champ_bundle_dir} (net={net_v:+d}, {resc_v}r/{brok_v}b) ***", flush=True)

            # Save resumable checkpoint every generation
            torch.save(
                dict(
                    gen=gen, theta=theta, adam_m=adam_m, adam_v=adam_v,
                    archive=archive, best_val_net=best_val_net, best_val_score=best_val_score,
                    best_champ_theta=best_champ_theta, history=history, cfg=ed_cfg.__dict__,
                ),
                state_path,
            )

        # Ensure a champion bundle always exists on disk even if best_val_net <= 0 (for honest blind/ablation audit!)
        if not champ_bundle_dir.exists():
            dev_map.export_bundle(
                best_champ_theta, champ_bundle_dir, "v3_evodevo_champ",
                comm_decay=args.comm_decay, gate_bias=args.gate_bias, beta=args.beta,
                metrics=dict(gen=end_gen, best_val_net=best_val_net),
            )
            torch.save(dict(theta=best_champ_theta, cfg=ed_cfg.__dict__, gen=end_gen), champ_dna_path)

        # Final cut_comm causal check on disjoint holdout for the champion!
        print("\n=== FINAL CAUSAL COMMUNICATION CHECK (live vs cut_comm on disjoint holdout) ===", flush=True)
        b_live = dev_map.export_bundle(
            best_champ_theta, tmp_dir / "final_live.colony", "final_live",
            comm_decay=args.comm_decay, comm_mode="live", gate_bias=args.gate_bias, beta=args.beta,
        )
        b_cut = dev_map.export_bundle(
            best_champ_theta, tmp_dir / "final_cut.colony", "final_cut",
            comm_decay=args.comm_decay, comm_mode="cut", gate_bias=args.gate_bias, beta=args.beta,
        )
        eng.register_bundle(b_live, colony_id="final_live", overwrite=True)
        eng.register_bundle(b_cut, colony_id="final_cut", overwrite=True)
        fres = eval_disjoint_holdout(
            eng, ["final_live", "final_cut"], eval_items, eval_prompts, c_eval_items, c_eval_prompts,
            dose=args.dose, max_tokens=args.max_tokens, eos_id=im_end,
        )
        for nm in ("final_live", "final_cut"):
            r_v = fres[nm]
            resc_v = sum(1 for h, c in zip(h_eval["g_ok"], r_v["g_ok"]) if (not h) and c)
            brok_v = sum(1 for h, c in zip(h_eval["g_ok"], r_v["g_ok"]) if h and (not c))
            print(
                f"  {nm:10s}: gsm8k={r_v['g_right']}/{len(eval_items)} ({100*r_v['g_right']/len(eval_items):.2f}%, "
                f"{resc_v - brok_v:+d} [{resc_v}r/{brok_v}b], p={mcnemar_exact_p(resc_v, brok_v):.4f}, tok={r_v['g_tok']:.1f}) "
                f"| C={r_v['c_right']}/{len(c_eval_items)}",
                flush=True,
            )

        summary = dict(
            dna_dim=dev_map.dna_dim,
            host_eval=dict(g_right=h_eval["g_right"], g_n=len(eval_items), c_right=h_eval["c_right"], c_n=len(c_eval_items)),
            best_val_net=best_val_net,
            best_val_score=best_val_score,
            final_live=dict(g_right=fres["final_live"]["g_right"], c_right=fres["final_live"]["c_right"]),
            final_cut=dict(g_right=fres["final_cut"]["g_right"], c_right=fres["final_cut"]["c_right"]),
            elapsed_s=time.time() - t0,
            history=history,
        )
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nDone in {(time.time() - t0)/60:.1f} min. Summary -> {out_dir / 'summary.json'}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
