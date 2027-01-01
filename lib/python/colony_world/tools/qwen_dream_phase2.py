#!/usr/bin/env python3
"""Phase-2 Real-Host Colony Calibration on Qwen2.5-1.5B (`neuron_off=True, beta=0.0`).

Evolves `ProceduralColony(N=12288, neuron_off=True, beta=0.0)` directly on `Qwen2.5-1.5B`
(L=28, D=1536, H=8960, 7,840 patches of 32 neurons) using strictly-disjoint partitions of
`runs/v3-e3-scaled/e3_v2_dataset.pt` (certified 0% overlap with all 3,650 blind `EVAL_SPECS`
Crucible prompts; `gsm_symbolic_calc` & `commonsense_qa` remain 100% zero-shot OOD).

Key properties:
  - Phase-1 -> Phase-2 Transfer Audit: half of initial worlds are uniform, half are depth-seeded
    from Phase-1's validated SmolLM2 relative-layer density profile (`L0` evacuated, mid-trunk
    protected, early/late bands colonized). Mode-B selection logs which lineage wins.
  - Mode-A (`B=1, grad_accum=2, T_cap=256`, chunked `lm_head` CE, `weight_decay=0.0`): fits in
    ~6.2 GB VRAM (~0.7s/step) on RTX 4060 8 GB, balancing passing-anchor protection + rescue
    NLL against crisp 0/1 per-neuron shutdown (`-w_off * poff + w_grey * grey`).
  - Mode-B (Triton free generation + real strict `verify_answers_batch` verifiers): protects
    `C = 100%` and passing-anchor accuracy while maximizing crisp 0/1 per-neuron shutdown (`h80`).
  - Final `CAL_VAL` Gate evaluates `no_colony`, `hybrid`, `hybrid_hard_bin` (exact 0/1),
    `hybrid_hard_bin_alltok` (prompt + answer), 5 seeds `rand_bin_withinL`, and 5 seeds
    `rand_bin_global_noL0`, and exports `m_qwen_hard_bin_mask.pt` (`(28, 8960)`) for Stage 3
    masked LoRA consolidation (`Uso 1` vs `Uso 2` vs `Global` vs `Random`).
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.smol_dream_phase1 import (
    _clone_colony,
    make_random_neuron_global_no_l0_mask,
    make_random_neuron_within_layer_mask,
    rep4_rate,
)
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _encode_chat
from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
from colony_world.v3.concept_mole import active_mole_gates
from colony_world.v3.procedural_colony import COORDS, ColonyHost, ProceduralColony
from colony_world.v3.regime_host import gate_for_regime

MODEL_DEFAULT = "runs/.models/qwen15"
DATASET_DEFAULT = "runs/v3-e3-scaled/e3_v2_dataset.pt"
PHASE1_CHAMP_DEFAULT = "runs/smol-dream-phase1/hybrid_neuron_hard/champ_hybrid.pt"
OUT_DEFAULT = "runs/qwen-dream-phase2"


# ---------------------------------------------------------------------------
# Strict zero-leakage dataset matching & CAL_EVO / CAL_VAL split
# ---------------------------------------------------------------------------

def _build_ground_truth_lookup(tok: Any) -> Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]]:
    """Recover exact `(answer, verifier, max_new_tokens)` for every train item in `e3_v2_dataset.pt`."""
    lookup: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
    for dname, n_req, _k_alt, _max_anc in SCALED_TRAIN_SPECS:
        n_res_chk = 500 if dname not in ("C", "asdiv_calc", "openbookqa") else (250 if dname == "C" else 500)
        b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=n_res_chk)
        items = b["life"][:n_req]
        if not items:
            continue
        max_tok = int(items[0]["max_new_tokens"])
        ver = str(items[0]["verifier"])
        prompts = [it["prompt"] for it in items]
        enc = _encode_chat(tok, prompts, max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
        for it, (pids, _plen) in zip(items, enc):
            lookup[(dname, tuple(pids))] = dict(
                answer=it["answer"],
                verifier=ver,
                max_new_tokens=max_tok,
            )
    return lookup


def build_qwen_cal_panels(
    dataset_path: Path,
    tok: Any,
    *,
    seed: int = 101,
    n_evo_folds: int = 4,
) -> Dict[str, Any]:
    """Split `e3_v2_dataset.pt` into strictly prompt-disjoint `cal_train`, `evo_folds`, and `cal_val`."""
    ds = torch.load(dataset_path, map_location="cpu", weights_only=False)
    lookup = _build_ground_truth_lookup(tok)

    def _enrich(raw_list: Sequence[Dict[str, Any]], default_kind: str) -> List[Dict[str, Any]]:
        out = []
        seen = set()
        for ex in raw_list:
            dom = str(ex["domain"])
            key = (dom, tuple(ex["prompt_ids"]))
            if key in seen:
                continue
            gt = lookup.get(key)
            if gt is None and ("answer" in ex and "verifier" in ex and "max_new_tokens" in ex):
                gt = dict(answer=ex["answer"], verifier=ex["verifier"], max_new_tokens=int(ex["max_new_tokens"]))
            if gt is None:
                continue
            seen.add(key)
            row = dict(ex)
            ex_kind = str(ex.get("kind", ""))
            row["kind"] = "regression_repair" if ex_kind == "regression_repair" else default_kind
            row["answer"] = gt["answer"]
            row["verifier"] = gt["verifier"]
            row["max_new_tokens"] = int(gt["max_new_tokens"])
            out.append(row)
        return out

    anchors_all = _enrich(ds["sft_anchors"], "anchor")
    dpo_enriched = _enrich(ds["dpo_pairs"], "rescue")
    rescues_all = [r for r in dpo_enriched if r["kind"] != "regression_repair"]
    reg_repairs_all = [r for r in dpo_enriched if r["kind"] == "regression_repair"]

    rng = random.Random(seed)
    by_dom_anc: Dict[str, List[Dict[str, Any]]] = {}
    for r in anchors_all:
        by_dom_anc.setdefault(r["domain"], []).append(r)
    for arr in by_dom_anc.values():
        rng.shuffle(arr)

    by_dom_res: Dict[str, List[Dict[str, Any]]] = {}
    for r in rescues_all:
        by_dom_res.setdefault(r["domain"], []).append(r)
    for arr in by_dom_res.values():
        rng.shuffle(arr)

    by_dom_reg: Dict[str, List[Dict[str, Any]]] = {}
    for r in reg_repairs_all:
        by_dom_reg.setdefault(r["domain"], []).append(r)
    for arr in by_dom_reg.values():
        rng.shuffle(arr)

    # 1) Carve strictly held-out CAL_VAL (~96 base items + up to 16 REG_REPAIR items when present!)
    val_items: List[Dict[str, Any]] = []
    val_anc_quotas = {
        "C": 16, "gsm8k_std": 8, "math500": 8, "asdiv_calc": 8,
        "mbpp": 8, "mmlu_pro": 6, "arc_challenge": 6, "openbookqa": 4,
    }
    val_res_quotas = {
        "gsm8k_std": 8, "math500": 8, "asdiv_calc": 4,
        "mbpp": 4, "mmlu_pro": 3, "arc_challenge": 3, "openbookqa": 2,
    }
    val_pids = set()
    for dom, q in val_anc_quotas.items():
        take = by_dom_anc.get(dom, [])[:q]
        val_items.extend(take)
        val_pids.update(tuple(x["prompt_ids"]) for x in take)
        by_dom_anc[dom] = by_dom_anc.get(dom, [])[q:]
    for dom, q in val_res_quotas.items():
        rem = [x for x in by_dom_res.get(dom, []) if tuple(x["prompt_ids"]) not in val_pids]
        take = rem[:q]
        val_items.extend(take)
        val_pids.update(tuple(x["prompt_ids"]) for x in take)
        by_dom_res[dom] = rem[q:]

    # Carve balanced held-out REG_REPAIR items into CAL_VAL (up to 16 total, max ~3/dom)
    if reg_repairs_all:
        reg_val_added = 0
        dom_keys_reg = sorted(by_dom_reg.keys())
        for round_i in range(4):
            for dom in dom_keys_reg:
                if reg_val_added >= 16:
                    break
                rem = [x for x in by_dom_reg[dom] if tuple(x["prompt_ids"]) not in val_pids]
                if rem:
                    pick = rem[0]
                    val_items.append(pick)
                    val_pids.add(tuple(pick["prompt_ids"]))
                    by_dom_reg[dom] = rem[1:]
                    reg_val_added += 1

    # 2) Build rotating CAL_EVO folds (each fold = 32 base Qs + up to 6 REG_REPAIR Qs when present!)
    fold_anc_q = {
        "C": 6, "gsm8k_std": 3, "math500": 3, "asdiv_calc": 3,
        "mbpp": 3, "mmlu_pro": 2, "arc_challenge": 2, "openbookqa": 2,
    }
    fold_res_q = {
        "gsm8k_std": 2, "math500": 2, "asdiv_calc": 1,
        "mbpp": 1, "mmlu_pro": 1, "arc_challenge": 1,
    }
    reg_pool_flat = [x for arr in by_dom_reg.values() for x in arr if tuple(x["prompt_ids"]) not in val_pids]
    rng.shuffle(reg_pool_flat)
    evo_folds: List[List[Dict[str, Any]]] = []
    for f_i in range(max(1, int(n_evo_folds))):
        f_items: List[Dict[str, Any]] = []
        for dom, q in fold_anc_q.items():
            pool_d = by_dom_anc.get(dom, [])
            s_i = f_i * q
            f_items.extend(pool_d[s_i:s_i + q])
        for dom, q in fold_res_q.items():
            pool_d = by_dom_res.get(dom, [])
            s_i = f_i * q
            f_items.extend(pool_d[s_i:s_i + q])
        if reg_pool_flat:
            s_r = f_i * 6
            f_items.extend(reg_pool_flat[s_r:s_r + 6])
        evo_folds.append(f_items)

    # 3) Mode-A train pools: ALL anchors, rescues & reg_repairs strictly disjoint from CAL_VAL!
    train_anchors = [x for arr in by_dom_anc.values() for x in arr if tuple(x["prompt_ids"]) not in val_pids]
    train_rescues = [x for arr in by_dom_res.values() for x in arr if tuple(x["prompt_ids"]) not in val_pids]
    train_reg_repairs = [x for x in reg_pool_flat if tuple(x["prompt_ids"]) not in val_pids]

    # Assert strict prompt disjointness between CAL_VAL and ALL train/evo pools
    evo_pids = {tuple(x["prompt_ids"]) for fl in evo_folds for x in fl}
    tr_pids = (
        {tuple(x["prompt_ids"]) for x in train_anchors}
        | {tuple(x["prompt_ids"]) for x in train_rescues}
        | {tuple(x["prompt_ids"]) for x in train_reg_repairs}
    )
    assert not (val_pids & evo_pids), "Leakage between CAL_VAL and CAL_EVO!"
    assert not (val_pids & tr_pids), "Leakage between CAL_VAL and CAL_TRAIN!"

    return dict(
        evo_folds=evo_folds,
        cal_val=val_items,
        train_anchors=train_anchors,
        train_rescues=train_rescues,
        train_reg_repairs=train_reg_repairs,
    )


# ---------------------------------------------------------------------------
# Phase-1 -> Phase-2 depth-seeded world initialization
# ---------------------------------------------------------------------------

def _load_phase1_depth_probs(phase1_champ_path: Path, target_L: int) -> Optional[torch.Tensor]:
    """Resample Phase-1 SmolLM2 relative-layer agent density onto `target_L` layers."""
    if not phase1_champ_path.exists():
        return None
    sd = torch.load(phase1_champ_path, map_location="cpu", weights_only=False)
    lw = sd["layer_w"].long()
    src_L = int(sd.get("L", int(lw.max().item()) + 1))
    cnt = torch.bincount(lw, minlength=src_L).float()
    # Smooth slightly with 15% uniform floor so every layer remains reachable
    p_src = cnt / cnt.sum().clamp_min(1.0)
    p_src = 0.85 * p_src + 0.15 * (1.0 / float(src_L))
    # Linear interpolation to `target_L`
    p_tgt = F.interpolate(p_src.view(1, 1, src_L), size=target_L, mode="linear", align_corners=True).view(target_L)
    return (p_tgt / p_tgt.sum().clamp_min(1e-8)).clamp_min(1e-4)


def init_qwen_worlds(
    n_worlds: int,
    n_agents: int,
    *,
    L: int,
    D: int,
    H: int,
    seed: int = 101,
    beta: float = 0.0,
    phase1_depth_probs: Optional[torch.Tensor] = None,
    device: str = "cuda",
) -> Tuple[List[ProceduralColony], List[str]]:
    """Create `n_worlds` worlds: half uniform, half depth-seeded from Phase-1 SmolLM2 prior."""
    pop: List[ProceduralColony] = []
    origins: List[str] = []
    half = n_worlds // 2
    for w in range(n_worlds):
        col = ProceduralColony(
            n_agents, seed=seed + 1009 * w, L=L, D=D, H=H, last_layer=L - 1,
            n_species=64, bridge_frac=0.4, beta=beta, basis_seed=42,
            neuron_off=True, blacklist=False, device=device,
        )
        col.fast = True
        g_w = torch.Generator().manual_seed(seed + 7919 * w + 3)
        with torch.no_grad():
            col.birth.copy_((torch.randn(col.birth.shape, generator=g_w) * 0.12).clamp(-1.0, 1.0).to(col.dev))
            if phase1_depth_probs is not None and w >= half:
                lw_new = torch.multinomial(phase1_depth_probs, n_agents, replacement=True, generator=g_w).to(col.dev)
                col.layer_w.copy_(lw_new)
                # Keep `layer_r <= layer_w` causal invariant strictly intact
                is_br = (torch.rand(n_agents, generator=g_w).to(col.dev) < 0.4) & (lw_new > 0)
                lr_new = lw_new.clone()
                if is_br.any():
                    lr_new[is_br] = (torch.rand(n_agents, generator=g_w).to(col.dev) * lw_new.float()).long()[is_br]
                col.layer_r.copy_(lr_new)
                origins.append("p1_depth")
            else:
                origins.append("uniform")
            col.code.copy_(col.birth)
        col.refresh()
        pop.append(col)
    return pop, origins


# ---------------------------------------------------------------------------
# Fast Mode-B generation + real strict benchmark verification + off-map telemetry
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_qwen_mode_b(
    host: ColonyHost,
    tok: Any,
    items: Sequence[Dict[str, Any]],
    *,
    colony: Optional[ProceduralColony] = None,
    static_patch_off: Optional[torch.Tensor] = None,
    static_apply_prompt: bool = False,
    max_new: int = 256,
    batch_size: int = 32,
    n_regimes: int = 0,
) -> Dict[str, Any]:
    """Free greedy generation on `Qwen2.5-1.5B` (or frozen regime host `H_g^v2`) with Triton `ProceduralColony`."""
    eos = int(tok.convert_tokens_to_ids("<|im_end|>"))
    L_layers = len(host.layers)
    H_mlp = host.layers[0].mlp.down_proj.in_features
    dev, dt = host.dev, host.dt
    Q = len(items)

    # Static binary control hook
    static_hooks = []
    if static_patch_off is not None and colony is None:
        m_in = static_patch_off.to(dev, dtype=torch.float32).clamp(0.0, 1.0)
        mask_exp = (1.0 - m_in).to(dt) if m_in.shape[-1] == H_mlp else (1.0 - m_in).repeat_interleave(32, dim=-1).to(dt)

        def _mk_hook(li: int):
            m_l = mask_exp[li]
            def _h(_mod, args):
                u = args[0]
                if static_apply_prompt or u.shape[1] == 1:
                    return (u * m_l,)
                out = u.clone()
                out[:, -1:] = out[:, -1:] * m_l
                return (out,)
            return _h

        for li in range(L_layers):
            static_hooks.append(host.layers[li].mlp.down_proj.register_forward_pre_hook(_mk_hook(li)))

    host.colony = colony
    w_neuron_flat = None
    if colony is not None and colony.neuron_off:
        w_neuron_flat = (colony.layer_w[:, None] * H_mlp + colony.neurons).reshape(-1).to(dev)

    off_layer_sum = torch.zeros(L_layers, device=dev, dtype=torch.float32)
    off_neuron_sum = torch.zeros(L_layers, H_mlp, device=dev, dtype=torch.float32) if (colony is not None and colony.neuron_off) else None
    off_always_sum = torch.zeros(L_layers, H_mlp, device=dev, dtype=torch.float32) if (colony is not None and colony.neuron_off) else None
    off_steps_total = 0.0

    def _record_off(live_b: int, active_mask: torch.Tensor) -> None:
        nonlocal off_steps_total
        if colony is not None and colony.sensory_off and "G_lay" in colony.ctx:
            am = active_mask.float()
            g_lh = colony.ctx["G_lay"][:live_b].float()
            if colony.blacklist:
                g_lh = 1.0 - g_lh
            off_neuron_sum.add_((g_lh * am[:, None, None]).sum(dim=0))
            off_always_sum.add_(((g_lh >= 0.80).float() * am[:, None, None]).sum(dim=0))
            off_layer_sum.add_((g_lh.mean(dim=2) * am[:, None]).sum(dim=0))
            off_steps_total += float(am.sum().item())
        elif colony is not None and "O" in colony.ctx:
            O_buf = colony.ctx["O"][:live_b].float()
            am = active_mask.float()
            if O_buf.dim() == 4:
                O_buf = O_buf[:, -1, :, :]
            g_flat = torch.zeros(live_b, L_layers * H_mlp, device=dev, dtype=torch.float32)
            g_flat.index_add_(1, w_neuron_flat, O_buf.reshape(live_b, -1))
            g_flat.clamp_(max=1.0)
            g_lh = g_flat.view(live_b, L_layers, H_mlp)
            off_neuron_sum.add_((g_lh * am[:, None, None]).sum(dim=0))
            off_always_sum.add_(((g_lh >= 0.80).float() * am[:, None, None]).sum(dim=0))
            off_layer_sum.add_((g_lh.mean(dim=2) * am[:, None]).sum(dim=0))
            off_steps_total += float(am.sum().item())
        elif static_patch_off is not None:
            am = float(active_mask.float().sum().item())
            off_layer_sum.add_(static_patch_off.to(dev, dtype=torch.float32).mean(dim=1) * am)
            off_steps_total += am

    all_tokens: List[List[int]] = [None] * Q  # type: ignore
    all_ended: List[bool] = [False] * Q
    all_texts: List[str] = [""] * Q

    # Length-sorted dynamic token-budget batching grouped by `regime_k` (so every prompt in a batch shares
    # the exact same frozen regime adapter `active_mole_gates(g_k)` with zero merging and <= 4.8 GB VRAM!).
    batches: List[Tuple[Optional[int], List[int]]] = []
    max_prefill_toks = 1024 if (colony is not None and colony.sensory_off) else 2560
    by_reg: Dict[Optional[int], List[int]] = {}
    for idx in range(Q):
        rk = items[idx].get("regime_k", None) if n_regimes > 0 else None
        by_reg.setdefault(rk, []).append(idx)
    for rk, reg_idxs in by_reg.items():
        reg_idxs.sort(key=lambda idx: len(items[idx]["prompt_ids"]))
        cur_b: List[int] = []
        for idx in reg_idxs:
            p_len = len(items[idx]["prompt_ids"])
            if cur_b and (len(cur_b) >= batch_size or (len(cur_b) + 1) * p_len > max_prefill_toks):
                batches.append((rk, cur_b))
                cur_b = []
            cur_b.append(idx)
        if cur_b:
            batches.append((rk, cur_b))

    try:
        for batch_rk, batch_idxs in batches:
            g_reg = gate_for_regime(batch_rk, n_regimes, dev)
            sub_p = [items[i]["prompt_ids"] for i in batch_idxs]
            B = len(sub_p)
            L_p = max(map(len, sub_p))
            ids = torch.full((B, L_p), eos, dtype=torch.long, device=dev)
            att = torch.zeros(B, L_p + max_new, dtype=torch.bool, device=dev)
            for i, p in enumerate(sub_p):
                ids[i, L_p - len(p):] = torch.tensor(p, device=dev)
                att[i, L_p - len(p):] = True
            pos = (att.long().cumsum(-1) - 1).clamp_min(0)
            kv = [[torch.zeros(B, host.nk, L_p + max_new, host.hd, device=dev, dtype=dt) for _ in host.layers] for _ in range(2)]
            st: Dict[str, torch.Tensor] = {}
            tri = torch.tril(torch.ones(L_p, L_p, dtype=torch.bool, device=dev))
            mask0 = (tri[None] & att[:, None, :L_p])[:, None] | torch.eye(L_p, dtype=torch.bool, device=dev)

            def fwd_step(tok_in, p_in, a_pos, mk_in, first: bool):
                if colony is not None:
                    on = torch.zeros(tok_in.shape, device=dev)
                    on[:, -1] = 1
                    colony.begin(*tok_in.shape, on=on, mask=att[:, a_pos:a_pos + tok_in.shape[1]], state=st, act_last=first and tok_in.shape[1] > 1)
                x = F.embedding(tok_in, host.m.model.embed_tokens.weight)
                with active_mole_gates(g_reg):
                    for l in range(L_layers):
                        x = host._layer(l, x, p_in, mk_in, kv, a_pos)
                return host._rms(x[:, -1], host.m.model.norm.weight) @ host.m.lm_head.weight.T

            live = torch.arange(B, device=dev)
            x_tok = fwd_step(ids, pos[:, :L_p], 0, mask0, True).argmax(-1)
            _record_off(B, torch.ones(B, dtype=torch.bool, device=dev))
            out = torch.full((B, max_new), eos, dtype=torch.long, device=dev)
            out[:, 0] = x_tok

            for c_i in range(L_p, L_p + max_new - 1):
                step_i = c_i - L_p + 1
                if (c_i - L_p) % 16 == 0:
                    keep = x_tok != eos
                    r = int(keep.sum().item())
                    if r == 0:
                        break
                    if r < 0.8 * len(live):
                        live, x_tok, att, pos = live[keep], x_tok[keep], att[keep], pos[keep]
                        kv = [[z[keep] for z in Z] for Z in kv]
                        if st:
                            st = ProceduralColony.select(st, keep)
                active = x_tok != eos
                y_tok = fwd_step(x_tok[:, None], pos[:, c_i:c_i + 1], c_i, att[:, None, None, :c_i + 1], False).argmax(-1)
                _record_off(len(live), active)
                x_tok = torch.where(x_tok == eos, x_tok, y_tok)
                out[live, step_i] = x_tok

            out_cpu = out.cpu()
            for loc_i, orig_i in enumerate(batch_idxs):
                row = out_cpu[loc_i].tolist()
                if eos in row:
                    t_i = row.index(eos)
                    all_tokens[orig_i] = row[:t_i + 1]
                    all_ended[orig_i] = True
                    all_texts[orig_i] = tok.decode(row[:t_i], skip_special_tokens=True)
                else:
                    all_tokens[orig_i] = row
                    all_ended[orig_i] = False
                    all_texts[orig_i] = tok.decode(row, skip_special_tokens=True)
            del kv, st, ids, att, pos, mask0, out
            if colony is not None:
                colony._buf = None
                colony._cache.clear()
            torch.cuda.empty_cache()
    finally:
        host.colony = None
        if colony is not None:
            colony._buf = None
            colony._cache.clear()
        for h in static_hooks:
            h.remove()
        torch.cuda.empty_cache()

    # Exact strict benchmark verification grouped by verifier type
    ok_flags = [False] * Q
    by_ver: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        by_ver.setdefault(str(it["verifier"]), []).append(i)
    for ver, idxs in by_ver.items():
        texts_v = [all_texts[i] for i in idxs]
        golds_v = [items[i]["answer"] for i in idxs]
        res_v = verify_answers_batch(texts_v, golds_v, ver)
        for i, flag in zip(idxs, res_v):
            ok_flags[i] = bool(flag)

    c_idxs = [i for i, it in enumerate(items) if it["domain"] == "C"]
    anc_idxs = [i for i, it in enumerate(items) if it["kind"] == "anchor"]
    nonc_anc = [i for i, it in enumerate(items) if it["kind"] == "anchor" and it["domain"] != "C"]
    res_idxs = [i for i, it in enumerate(items) if it["kind"] == "rescue"]
    reg_idxs = [i for i, it in enumerate(items) if it["kind"] == "regression_repair"]

    def _rate(idxs: List[int]) -> float:
        return sum(ok_flags[i] for i in idxs) / float(max(1, len(idxs)))

    by_dom: Dict[str, Dict[str, Any]] = {}
    for i, it in enumerate(items):
        d = str(it["domain"])
        st_d = by_dom.setdefault(d, dict(n=0, ok=0, anc_n=0, anc_ok=0, res_n=0, res_ok=0, reg_n=0, reg_ok=0))
        st_d["n"] += 1
        st_d["ok"] += int(ok_flags[i])
        if it["kind"] == "anchor":
            st_d["anc_n"] += 1; st_d["anc_ok"] += int(ok_flags[i])
        elif it["kind"] == "regression_repair":
            st_d["reg_n"] += 1; st_d["reg_ok"] += int(ok_flags[i])
        else:
            st_d["res_n"] += 1; st_d["res_ok"] += int(ok_flags[i])

    layer_off = (off_layer_sum / max(1.0, off_steps_total)).cpu()
    nmap = (off_neuron_sum / max(1.0, off_steps_total)).cpu() if off_neuron_sum is not None else None
    amap = (off_always_sum / max(1.0, off_steps_total)).cpu() if off_always_sum is not None else None
    if nmap is None and static_patch_off is not None:
        m_st = static_patch_off.float().cpu().clamp(0.0, 1.0)
        nmap = m_st if m_st.shape[-1] == H_mlp else m_st.repeat_interleave(32, dim=-1)

    poff = float(layer_off.mean().item())
    h50 = float((nmap >= 0.50).float().mean().item()) if nmap is not None else 0.0
    h80 = float((nmap >= 0.80).float().mean().item()) if nmap is not None else 0.0
    always85 = float((amap >= 0.85).float().mean().item()) if amap is not None else h80
    grey = float((nmap * (1.0 - nmap)).mean().item()) if nmap is not None else 0.0

    return dict(
        n=Q,
        c_ok=sum(ok_flags[i] for i in c_idxs),
        c_n=len(c_idxs),
        c_acc=round(_rate(c_idxs), 4),
        anc_ok=sum(ok_flags[i] for i in anc_idxs),
        anc_n=len(anc_idxs),
        anc_acc=round(_rate(anc_idxs), 4),
        nonc_anc_acc=round(_rate(nonc_anc), 4),
        res_ok=sum(ok_flags[i] for i in res_idxs),
        res_n=len(res_idxs),
        res_acc=round(_rate(res_idxs), 4),
        reg_ok=sum(ok_flags[i] for i in reg_idxs),
        reg_n=len(reg_idxs),
        reg_acc=round(_rate(reg_idxs), 4) if reg_idxs else 0.0,
        ended_rate=round(sum(all_ended) / float(max(1, Q)), 4),
        rep4=round(sum(rep4_rate(t) for t in all_tokens) / float(max(1, Q)), 4),
        patch_off=round(poff, 4),
        hard_off_50=round(h50, 4),
        hard_off_80=round(h80, 4),
        always_off_85=round(always85, 4),
        grey_frac=round(grey, 4),
        layer_off_profile=[round(float(v), 4) for v in layer_off.tolist()],
        neuron_off_map=nmap,
        neuron_always_off_frac=amap,
        by_domain=by_dom,
    )


def compute_qwen_fitness(
    m: Dict[str, Any],
    base: Dict[str, Any],
    *,
    w_patch_off: float = 0.25,
    w_hard_off: float = 0.70,
    anc_tol: float = 0.03,
) -> float:
    """Real-host Mode-B fitness: strict C=100% & anchor protection + rescue reward + crisp 0/1 shutdown."""
    c_acc = float(m["c_acc"])
    anc_acc = float(m["anc_acc"])
    res_acc = float(m["res_acc"])
    ended = float(m["ended_rate"])
    rep = float(m["rep4"])
    poff = float(m["patch_off"])
    h80 = float(m["hard_off_80"])

    pen = (
        8.0 * max(0.0, float(base["c_acc"]) - c_acc)
        + 4.5 * max(0.0, float(base["anc_acc"]) - float(anc_tol) - anc_acc)
        + 2.0 * max(0.0, float(base["ended_rate"]) - 0.06 - ended)
        + 1.5 * max(0.0, rep - float(base["rep4"]) - 0.05)
    )
    return (anc_acc + 0.40 * res_acc) + float(w_patch_off) * poff + float(w_hard_off) * h80 - pen


# ---------------------------------------------------------------------------
# Mode-A lifetime learning (`B=1, grad_accum=2, chunked lm_head, weight_decay=0`)
# ---------------------------------------------------------------------------

def qwen_mode_a_lifetime_and_reproduce(
    col: ProceduralColony,
    host: ColonyHost,
    train_anchors: Sequence[Dict[str, Any]],
    train_rescues: Sequence[Dict[str, Any]],
    eos: int,
    *,
    seed: int,
    life_steps: int = 6,
    t_cap: int = 256,
    lr: float = 0.06,
    w_patch_off: float = 0.85,
    w_grey: float = 0.12,
    anc_nll_margin: float = 0.18,
    w_rescue_nll: float = 0.35,
) -> Dict[str, Any]:
    """Run `life_steps` Mode-A optimizer steps (each step = 1 anchor + 1 rescue at `B=1`, ~6.2 GB VRAM)."""
    dev = col.dev
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    L_layers = len(host.layers)
    W_lm = host.m.lm_head.weight

    col.code = col.birth.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([col.code], lr=lr, weight_decay=0.0)
    credit_acc = torch.zeros(col.n, device=dev, dtype=torch.float32)
    host.colony = col

    def _chunk_ce(hc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(F.linear(hc, W_lm).float(), tc, reduction="sum")

    def _one_seq_loss(ex: Dict[str, Any], is_anchor: bool) -> Tuple[torch.Tensor, float, float]:
        seq = (ex["prompt_ids"] + ex["chosen_ids"])[:t_cap]
        plen = min(len(ex["prompt_ids"]), len(seq) - 2)
        T_l = len(seq)
        ids = torch.tensor([seq], dtype=torch.long, device=dev)
        mk = torch.ones(1, T_l, device=dev)
        on = torch.zeros(1, T_l, device=dev)
        on[0, plen - 1:T_l] = 1.0

        col.amp = torch.ones(col.n, device=dev, requires_grad=True)
        col.begin(1, T_l, on=on, mask=mk)
        x = F.embedding(ids, host.m.model.embed_tokens.weight)
        pos = torch.arange(T_l, device=dev)[None]
        cau = torch.tril(torch.ones(T_l, T_l, dtype=torch.bool, device=dev))[None, None]
        for l in range(L_layers):
            x = host._layer(l, x, pos, cau)
        h_fin = host._rms(x, host.m.model.norm.weight)
        hs = h_fin[0, plen - 1:T_l - 1]
        ts = ids[0, plen:T_l]
        ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for s_i in range(0, len(ts), 64):
            ce_sum = ce_sum + _ckpt(_chunk_ce, hs[s_i:s_i + 64], ts[s_i:s_i + 64], use_reentrant=False)
        nll = ce_sum / float(max(1, len(ts)))

        on_sum = on.sum().clamp_min(1.0)
        g_sum = torch.zeros((), device=dev, dtype=torch.float32)
        grey_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for l in range(L_layers):
            if col.pairs[l]:
                o_l = torch.cat([col.ctx["off"][r][:, :, k] for r, k in col.pairs[l]], dim=2).float()
                ids_l = torch.cat([col.span[r][0] + k for r, k in col.pairs[l]])
                g_l = torch.zeros(1, T_l, col.H, device=dev, dtype=torch.float32).index_add(
                    2, col.neurons[ids_l].flatten(), o_l.flatten(2)
                ).clamp(max=1.0)
                g_sum = g_sum + (g_l.mean(dim=-1) * on).sum() / on_sum
                grey_sum = grey_sum + ((g_l * (1.0 - g_l)).mean(dim=-1) * on).sum() / on_sum
        poff_t = g_sum / float(L_layers)
        grey_t = grey_sum / float(L_layers)

        if is_anchor:
            # Hard barrier on passing anchors (C + domain anchors): keep NLL tight while pushing crisp 0/1 off!
            c_mult = 2.0 if ex.get("domain") == "C" else 1.0
            fid = c_mult * (1.20 * F.relu(nll - float(anc_nll_margin)) + 0.12 * nll)
        else:
            # Verified rescue trace: rewards shutting off neurons that interfere with rescued answers!
            fid = float(w_rescue_nll) * nll
        loss = fid - float(w_patch_off) * poff_t + float(w_grey) * grey_t
        return loss, float(nll.item()), float(poff_t.item())

    nll_last = 0.0
    off_last = 0.0
    try:
        for _st in range(max(1, life_steps)):
            opt.zero_grad(set_to_none=True)
            anc_ex = train_anchors[rng.randrange(len(train_anchors))]
            res_ex = train_rescues[rng.randrange(len(train_rescues))]

            l_anc, n_a, o_a = _one_seq_loss(anc_ex, is_anchor=True)
            (0.5 * l_anc).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}

            l_res, n_r, o_r = _one_seq_loss(res_ex, is_anchor=False)
            (0.5 * l_res).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}

            torch.nn.utils.clip_grad_norm_([col.code], 1.0)
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)
            nll_last = 0.5 * (n_a + n_r)
            off_last = 0.5 * (o_a + o_r)
    finally:
        host.colony = None
        col.amp = None
        col.ctx = {}
        col._buf = None
        col._cache.clear()

    col.code = col.code.detach().clone()
    col.reproduce(credit_acc, gen)
    torch.cuda.empty_cache()
    return dict(nll=round(nll_last, 4), off=round(off_last, 4), credit=credit_acc.detach().cpu())


@torch.no_grad()
def next_gen_worlds(
    pop: Sequence[ProceduralColony],
    origins: Sequence[str],
    order: Sequence[int],
    credits: Sequence[Optional[torch.Tensor]],
    *,
    seed: int,
) -> Tuple[List[ProceduralColony], List[str]]:
    """Elitism (w0 safety elite, w1..w2 evolving clones of top-2) + cross-world credit recombination."""
    rng = random.Random(seed)
    n_pop = len(pop)
    n_parents = max(2, n_pop // 2)
    parent_idxs = list(order[:n_parents])
    children = [_clone_colony(pop[parent_idxs[0]]), _clone_colony(pop[parent_idxs[0]])]
    ch_orig = [origins[parent_idxs[0]], origins[parent_idxs[0]]]
    if n_pop > 2:
        children.append(_clone_colony(pop[parent_idxs[1]]))
        ch_orig.append(origins[parent_idxs[1]])
    ci = 0
    while len(children) < n_pop:
        ia, ib = rng.sample(parent_idxs, 2)
        pa, pb = pop[ia], pop[ib]
        ca = credits[ia] if credits[ia] is not None else torch.zeros(pa.n)
        cb = credits[ib] if credits[ib] is not None else torch.zeros(pb.n)
        ch = ProceduralColony.recombine([(pa, ca), (pb, cb)], seed=seed + 131 * ci + 7)
        ch.fast = True
        children.append(ch)
        ch_orig.append(f"x({origins[ia]}+{origins[ib]})")
        ci += 1
    return children, ch_orig


def _strip_json(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, torch.Tensor)}


# ---------------------------------------------------------------------------
# Main Phase-2 Real-Host Calibration Pipeline
# ---------------------------------------------------------------------------

def run_phase2(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_kw = dict(w_patch_off=args.w_patch_off, w_hard_off=args.w_hard_off, anc_tol=args.anc_tol)

    print(
        f"=== Qwen2.5-1.5B Phase-2 Real-Host Calibration | N={args.n_agents}, W={args.n_worlds}, G={args.n_gens}, "
        f"beta={args.beta}, life=({args.life_steps}x lr={args.life_lr}), w_off=({args.w_patch_off},hard={args.w_hard_off},grey={args.w_grey}) ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = int(tok.convert_tokens_to_ids("<|im_end|>"))
    panels = build_qwen_cal_panels(Path(args.dataset), tok, seed=args.seed, n_evo_folds=args.evo_folds)
    print(
        f"Panels (strict disjoint from 3,650 EVAL_SPECS): "
        f"EVO={len(panels['evo_folds'])}x{len(panels['evo_folds'][0])} | "
        f"CAL_VAL={len(panels['cal_val'])} ({dict(Counter(x['domain'] for x in panels['cal_val']))}) | "
        f"TRAIN anc={len(panels['train_anchors'])}, res={len(panels['train_rescues'])}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    host = ColonyHost(model, concept_layer=26)
    L, D, H = model.config.num_hidden_layers, model.config.hidden_size, model.config.intermediate_size

    # Baselines (no-colony Qwen2.5-1.5B)
    base_evo_folds = [
        _strip_json(evaluate_qwen_mode_b(host, tok, fl, colony=None, max_new=args.max_new, batch_size=args.batch_size))
        for fl in panels["evo_folds"]
    ]
    base_val = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, max_new=args.val_max_new, batch_size=args.batch_size))
    print(
        f"[BASE Qwen1.5B] EVO0: C={base_evo_folds[0]['c_ok']}/{base_evo_folds[0]['c_n']} "
        f"anc={base_evo_folds[0]['anc_ok']}/{base_evo_folds[0]['anc_n']} res={base_evo_folds[0]['res_ok']}/{base_evo_folds[0]['res_n']} | "
        f"CAL_VAL(max={args.val_max_new}): C={base_val['c_ok']}/{base_val['c_n']} "
        f"anc={base_val['anc_ok']}/{base_val['anc_n']} ({base_val['anc_acc']*100:.1f}%) "
        f"res={base_val['res_ok']}/{base_val['res_n']} ({base_val['res_acc']*100:.1f}%) end={base_val['ended_rate']:.2f}",
        flush=True,
    )

    p1_probs = _load_phase1_depth_probs(Path(args.phase1_champ), L) if args.phase1_champ else None
    pop, origins = init_qwen_worlds(
        args.n_worlds, args.n_agents, L=L, D=D, H=H, seed=args.seed, beta=args.beta,
        phase1_depth_probs=p1_probs, device="cuda",
    )
    credits: List[Optional[torch.Tensor]] = [None] * args.n_worlds
    best_col: Optional[ProceduralColony] = None
    best_val_fit = -1e18
    best_val_rec: Optional[Dict[str, Any]] = None
    gen_logs: List[Dict[str, Any]] = []

    eff_w_off = float(args.w_patch_off) + float(args.w_hard_off)
    for g in range(args.n_gens):
        tg = time.time()
        fold_i = g % len(panels["evo_folds"])
        cur_evo = panels["evo_folds"][fold_i]
        cur_base = base_evo_folds[fold_i]

        start_i = 0 if g == 0 else 1
        for wi in range(start_i, len(pop)):
            ls = qwen_mode_a_lifetime_and_reproduce(
                pop[wi], host, panels["train_anchors"], panels["train_rescues"], eos,
                seed=args.seed + 10000 * g + 97 * wi,
                life_steps=args.life_steps, t_cap=args.t_cap, lr=args.life_lr,
                w_patch_off=eff_w_off, w_grey=args.w_grey,
                anc_nll_margin=args.anc_nll_margin, w_rescue_nll=args.w_rescue_nll,
            )
            credits[wi] = ls["credit"]

        gc.collect(); torch.cuda.empty_cache()
        evo_ms, evo_fs = [], []
        for wi, col in enumerate(pop):
            m = evaluate_qwen_mode_b(host, tok, cur_evo, colony=col, max_new=args.max_new, batch_size=args.batch_size)
            m.pop("neuron_off_map", None)
            f = compute_qwen_fitness(m, cur_base, **fit_kw)
            evo_ms.append(m)
            evo_fs.append(f)

        order = sorted(range(len(pop)), key=lambda i: -evo_fs[i])
        top_i = order[0]
        top_m = evo_ms[top_i]

        val_rec = None
        if g == 0 or (g + 1) % 2 == 0 or g == args.n_gens - 1:
            for cand_i in order[:max(1, int(args.val_top_k))]:
                vm = evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=pop[cand_i], max_new=args.val_max_new, batch_size=args.batch_size)
                vm.pop("neuron_off_map", None)
                vf = compute_qwen_fitness(vm, base_val, **fit_kw)
                if vf > best_val_fit:
                    best_val_fit = vf
                    best_col = _clone_colony(pop[cand_i])
                    best_val_rec = dict(fit=round(vf, 5), world_idx=cand_i, origin=origins[cand_i], **vm)
                if val_rec is None or vf > val_rec["fit"]:
                    val_rec = dict(fit=round(vf, 5), world_idx=cand_i, origin=origins[cand_i], **vm)

        dt_g = time.time() - tg
        h80_all = [float(em["hard_off_80"]) for em in evo_ms]
        log_row = dict(
            gen=g + 1, fold=fold_i, seconds=round(dt_g, 1),
            top_world=top_i, top_origin=origins[top_i],
            top_evo_fit=round(evo_fs[top_i], 5),
            base_evo_fit=round(compute_qwen_fitness(cur_base, cur_base, **fit_kw), 5),
            top_c=f"{top_m['c_ok']}/{top_m['c_n']}",
            top_anc=f"{top_m['anc_ok']}/{top_m['anc_n']}",
            top_res=f"{top_m['res_ok']}/{top_m['res_n']}",
            top_poff=top_m["patch_off"], top_h50=top_m["hard_off_50"],
            top_h80=top_m["hard_off_80"], top_grey=top_m["grey_frac"],
            pop_h80=[round(min(h80_all), 4), round(max(h80_all), 4)],
            val_top=val_rec, best_val_fit=round(best_val_fit, 5),
        )
        gen_logs.append(log_row)
        v_s = (
            f" | VAL fit={val_rec['fit']:+.4f} C={val_rec['c_ok']}/{val_rec['c_n']} "
            f"anc={val_rec['anc_ok']}/{val_rec['anc_n']} res={val_rec['res_ok']}/{val_rec['res_n']} "
            f"poff={val_rec['patch_off']:.3f} h80={val_rec['hard_off_80']:.3f}"
            if val_rec else ""
        )
        print(
            f"  [qwen-p2 g{g+1:2d}/{args.n_gens} f{fold_i} w{top_i}({origins[top_i]})] "
            f"EVO fit={evo_fs[top_i]:+.4f} (base={log_row['base_evo_fit']:+.4f}) "
            f"C={top_m['c_ok']}/{top_m['c_n']} anc={top_m['anc_ok']}/{top_m['anc_n']} res={top_m['res_ok']}/{top_m['res_n']} "
            f"poff={top_m['patch_off']:.3f} h50={top_m['hard_off_50']:.3f} h80={top_m['hard_off_80']:.3f} grey={top_m['grey_frac']:.3f} "
            f"[pop_h80={min(h80_all):.3f}..{max(h80_all):.3f}]{v_s} ({dt_g:.1f}s)",
            flush=True,
        )

        if g < args.n_gens - 1:
            pop, origins = next_gen_worlds(pop, origins, order, credits, seed=args.seed + 50000 + 313 * g)
            credits = [credits[order[0]], credits[order[0]]] + ([credits[order[1]]] if args.n_worlds > 2 else []) + [None] * max(0, args.n_worlds - 3)

    assert best_col is not None and best_val_rec is not None
    torch.save(best_col.state_dict(), out_dir / "champ_qwen_p2.pt")

    # ------------------------------------------------------------------
    # Strict CAL_VAL Gate with exact 0/1 binary mask & 5+5 random controls
    # ------------------------------------------------------------------
    print(f"\n=== CAL_VAL GATE EVALUATION ({len(panels['cal_val'])} Qs, max_new={args.val_max_new}) ===", flush=True)
    m_ch_raw = evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=best_col, max_new=args.val_max_new, batch_size=args.batch_size)
    nmap = m_ch_raw.pop("neuron_off_map")
    torch.save(nmap, out_dir / "m_qwen_neuron_off_map.pt")
    bin_mask = (nmap >= 0.50).float()
    torch.save(bin_mask, out_dir / "m_qwen_hard_bin_mask.pt")

    val_table: Dict[str, Any] = {}
    val_table["no_colony"] = dict(fit=round(compute_qwen_fitness(base_val, base_val, **fit_kw), 5), **base_val)
    val_table["hybrid"] = dict(fit=round(compute_qwen_fitness(m_ch_raw, base_val, **fit_kw), 5), **m_ch_raw)

    m_hb = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=bin_mask, max_new=args.val_max_new, batch_size=args.batch_size))
    val_table["hybrid_hard_bin"] = dict(fit=round(compute_qwen_fitness(m_hb, base_val, **fit_kw), 5), **m_hb)

    m_hb_all = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=bin_mask, static_apply_prompt=True, max_new=args.val_max_new, batch_size=args.batch_size))
    val_table["hybrid_hard_bin_alltok"] = dict(fit=round(compute_qwen_fitness(m_hb_all, base_val, **fit_kw), 5), **m_hb_all)

    def _avg_ctrl(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        nr = float(len(runs))
        return dict(
            n=runs[0]["n"],
            fit=round(sum(x["fit"] for x in runs) / nr, 5),
            c_ok=round(sum(x["c_ok"] for x in runs) / nr, 2),
            c_n=runs[0]["c_n"],
            c_acc=round(sum(x["c_acc"] for x in runs) / nr, 4),
            anc_ok=round(sum(x["anc_ok"] for x in runs) / nr, 2),
            anc_n=runs[0]["anc_n"],
            anc_acc=round(sum(x["anc_acc"] for x in runs) / nr, 4),
            res_ok=round(sum(x["res_ok"] for x in runs) / nr, 2),
            res_n=runs[0]["res_n"],
            res_acc=round(sum(x["res_acc"] for x in runs) / nr, 4),
            ended_rate=round(sum(x["ended_rate"] for x in runs) / nr, 4),
            rep4=round(sum(x["rep4"] for x in runs) / nr, 4),
            patch_off=round(sum(x["patch_off"] for x in runs) / nr, 4),
            hard_off_50=round(sum(x["hard_off_50"] for x in runs) / nr, 4),
            hard_off_80=round(sum(x["hard_off_80"] for x in runs) / nr, 4),
            grey_frac=0.0,
            seeds=runs,
        )

    n_cs = max(1, int(args.n_ctrl_seeds))
    rw_runs = []
    for rs in range(701, 701 + n_cs):
        rm = make_random_neuron_within_layer_mask(bin_mask, seed=rs)
        mr = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=rm, max_new=args.val_max_new, batch_size=args.batch_size))
        mr["fit"] = round(compute_qwen_fitness(mr, base_val, **fit_kw), 5)
        rw_runs.append(mr)
    val_table["rand_bin_withinL"] = _avg_ctrl(rw_runs)

    rg_runs = []
    for rs in range(801, 801 + n_cs):
        rm = make_random_neuron_global_no_l0_mask(bin_mask, seed=rs)
        mr = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=rm, max_new=args.val_max_new, batch_size=args.batch_size))
        mr["fit"] = round(compute_qwen_fitness(mr, base_val, **fit_kw), 5)
        rg_runs.append(mr)
    val_table["rand_bin_global_noL0"] = _avg_ctrl(rg_runs)

    for k, v in val_table.items():
        print(
            f"  [CAL_VAL {k:24s}] fit={v['fit']:+.4f} C={v['c_ok']}/{v['c_n']} "
            f"anc={v['anc_ok']}/{v['anc_n']} ({v['anc_acc']*100:5.1f}%) "
            f"res={v['res_ok']}/{v['res_n']} ({v['res_acc']*100:5.1f}%) "
            f"end={v['ended_rate']:.2f} rep={v['rep4']:.3f} "
            f"poff={v['patch_off']:.3f} h80={v['hard_off_80']:.3f} grey={v['grey_frac']:.3f}",
            flush=True,
        )

    summary = dict(
        config=vars(args),
        base_evo_folds=base_evo_folds,
        base_val=base_val,
        best_val=best_val_rec,
        generations=gen_logs,
        cal_val_comparison=val_table,
        n_silenced_neurons=int(bin_mask.sum().item()),
        n_total_neurons=int(bin_mask.numel()),
        silenced_frac=round(float(bin_mask.mean().item()), 5),
        total_seconds=round(time.time() - t_all, 1),
    )
    (out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'phase2_summary.json'} & m_qwen_hard_bin_mask.pt ({summary['n_silenced_neurons']}/{summary['n_total_neurons']} = {summary['silenced_frac']*100:.2f}%) in {summary['total_seconds']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--dataset", default=DATASET_DEFAULT)
    ap.add_argument("--phase1-champ", default=PHASE1_CHAMP_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--n-agents", type=int, default=8192)
    ap.add_argument("--n-worlds", type=int, default=8)
    ap.add_argument("--n-gens", type=int, default=10)
    ap.add_argument("--evo-folds", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--val-max-new", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--t-cap", type=int, default=224)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--life-steps", type=int, default=6)
    ap.add_argument("--life-lr", type=float, default=0.06)
    ap.add_argument("--w-patch-off", type=float, default=0.25)
    ap.add_argument("--w-hard-off", type=float, default=0.70)
    ap.add_argument("--w-grey", type=float, default=0.12)
    ap.add_argument("--anc-tol", type=float, default=0.03)
    ap.add_argument("--anc-nll-margin", type=float, default=0.18)
    ap.add_argument("--w-rescue-nll", type=float, default=0.35)
    ap.add_argument("--val-top-k", type=int, default=1)
    ap.add_argument("--n-ctrl-seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    run_phase2(args)


if __name__ == "__main__":
    main()
