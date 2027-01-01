#!/usr/bin/env python3
"""Phase 1 (REAL Design): Fast True Evolution of `ProceduralColony` on `SmolLM2-135M`
guided by Dory2's real ColBERT reasoning trajectories + symbolic math verifier +
anchor damage protection (`aciertos -> fallos`) + selective neuron shutdown (`poff_smol`) +
Baldwin/Lamarck in-life learning write-back to germline `birth` + random-world control per generation!

Outputs top-3 diverse evolved germline champions ready for real cross-host transplant
(`SmolLM2-135M [30L, 576D, 1536H] -> Dory2.0-4B [52L / 23 MLP, 3072D, 12288H]`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.tools.smol_dream_phase1 import (
    _clone_colony,
    _sym_colbert,
    generate_mode_b_with_telemetry,
    rep4_rate,
)
from colony_world.v3.procedural_colony import COORDS, ColonyHost, ProceduralColony
from colony_world.v3.strict_verify import accept

DATA_DEFAULT = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
OUT_DEFAULT = ROOT / "runs/dory2-real-colony/phase1_smol/evo_20g"


# ---------------------------------------------------------------------------
# True In-Life Learning (Mode-A): adapts `col.code` from germline `col.birth`
# using Dory2 ColBERT targets + anchor KL protection + selective neuron-off,
# returning exact per-agent causal credit `-col.amp.grad` for Baldwin write-back!
# ---------------------------------------------------------------------------

def smol_mode_a_lifetime(
    col: ProceduralColony,
    host: ColonyHost,
    maps: nn.ModuleList,
    dory_train_items: Sequence[Dict[str, Any]],
    smol_train_anchors: Sequence[Dict[str, Any]],
    *,
    eos_id: int,
    seed: int,
    life_steps: int = 3,
    lr: float = 0.025,
    w_colbert: float = 1.0,
    w_anchor_kl: float = 4.0,
    w_poff_target: float = 0.25,
    target_poff: float = 0.15,
    map_layers: Tuple[int, int] = (13, 27),
) -> Dict[str, Any]:
    """Fast unified in-life gradient adaptation on `col.code` (NEVER host weights!) from germline `col.birth`.

    Packs 1 Dory2 ColBERT trace + 1 SmolLM2 anchor into ONE single `B=2, T<=208` forward/backward per step
    (~10x faster than separate T=320 passes!) while computing exact per-agent causal credit `-col.amp.grad`
    for Baldwin write-back (`col.reproduce(credit)`) into `col.birth`.
    """
    dev = col.dev
    rng = random.Random(seed)
    col.code = col.birth.detach().clone().requires_grad_(True)
    col.amp = torch.ones(col.n, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([col.code], lr=float(lr))
    credit_acc = torch.zeros(col.n, device=dev, dtype=torch.float32)

    L_layers = len(host.layers)
    cos_vals, kl_vals, poff_vals = [], [], []
    max_T = 208

    def _run_host_tf(ids_t: torch.Tensor, att_t: torch.Tensor, on_t: torch.Tensor, *, with_colony: bool):
        B_b, T_b = ids_t.shape
        pos = (att_t.long().cumsum(-1) - 1).clamp_min(0)
        tri = torch.tril(torch.ones(T_b, T_b, dtype=torch.bool, device=dev))
        mk = (tri[None] & att_t[:, None, :])[:, None] | torch.eye(T_b, dtype=torch.bool, device=dev)
        if with_colony:
            host.colony = col
            col.begin(B_b, T_b, on=on_t, mask=att_t.float(), state=None, act_last=False)
        else:
            host.colony = None
        x = F.embedding(ids_t, host.m.model.embed_tokens.weight)
        h_a = h_b = None
        for l_i in range(L_layers):
            x = host._layer(l_i, x, pos, mk)
            if l_i == map_layers[0]:
                h_a = x
            elif l_i == map_layers[1]:
                h_b = x
        lg = host._rms(x, host.m.model.norm.weight) @ host.m.lm_head.weight.T
        return lg, h_a, h_b

    try:
        for _step in range(int(life_steps)):
            opt.zero_grad(set_to_none=True)
            if col.amp.grad is not None:
                col.amp.grad.zero_()

            ex_d = rng.choice(dory_train_items)
            ex_a = rng.choice(smol_train_anchors)
            sq_d = ex_d["seq_ids"][:max_T]
            sq_a = (ex_a["prompt_ids"] + ex_a["base_gen_ids"] + [eos_id])[:max_T]
            T_b = max(len(sq_d), len(sq_a))

            ids_b = torch.full((2, T_b), eos_id, dtype=torch.long, device=dev)
            att_b = torch.zeros((2, T_b), dtype=torch.bool, device=dev)
            on_b = torch.zeros((2, T_b), dtype=torch.float32, device=dev)

            ids_b[0, :len(sq_d)] = torch.tensor(sq_d, dtype=torch.long, device=dev)
            att_b[0, :len(sq_d)] = True
            pl_d = min(int(ex_d["plen"]), len(sq_d) - 1)
            on_b[0, max(0, pl_d - 1):len(sq_d)] = 1.0

            ids_b[1, :len(sq_a)] = torch.tensor(sq_a, dtype=torch.long, device=dev)
            att_b[1, :len(sq_a)] = True
            pl_a = min(len(ex_a["prompt_ids"]), len(sq_a) - 1)
            on_b[1, max(0, pl_a - 1):len(sq_a)] = 1.0

            # Clean reference logits on row 1 (anchor) only — zero grad!
            with torch.no_grad():
                lg_clean_a, _, _ = _run_host_tf(ids_b[1:2], att_b[1:2], on_b[1:2], with_colony=False)
                p_clean_a = F.softmax(lg_clean_a[0].float(), dim=-1)

            # Single unified forward with ProceduralColony on B=2 (row 0: Dory2 ColBERT, row 1: SmolLM2 Anchor KL!)
            lg_col, ha_b, hb_b = _run_host_tf(ids_b, att_b, on_b, with_colony=True)

            # 1) Dory2 ColBERT trajectory cosine loss on row 0
            loss_cb = torch.zeros((), device=dev, dtype=torch.float32)
            if len(sq_d) > pl_d:
                p0 = F.normalize(maps[0](ha_b[0, pl_d:len(sq_d)].float()), dim=-1)
                p1 = F.normalize(maps[1](hb_b[0, pl_d:len(sq_d)].float()), dim=-1)
                ref = ex_d["ref_states"].float().to(dev)
                Kd = ref.shape[0]
                map_k = torch.linspace(0, max(0, Kd - 1), steps=len(sq_d) - pl_d, device=dev).round().long()
                c0 = (p0 * ref[map_k, 0]).sum(dim=-1).mean()
                c1 = (p1 * ref[map_k, 1]).sum(dim=-1).mean()
                loss_cb = 1.0 - 0.5 * (c0 + c1)

            # 2) Strong anchor protection KL loss on row 1 (`no dañar`!)
            logp_col_a = F.log_softmax(lg_col[1].float(), dim=-1)
            kl_tok = (p_clean_a * (p_clean_a.clamp_min(1e-8).log() - logp_col_a)).sum(dim=-1)
            loss_kl = (kl_tok * on_b[1]).sum() / on_b[1].sum().clamp_min(1.0)

            # 3) Differentiable selective neuron-shutdown signal (crisp & progressive!)
            gm_list, gr_list = [], []
            for v in col.ctx.get("g_stat", {}).values():
                if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], torch.Tensor):
                    gm_list.append(v[0])
                    gr_list.append(v[1])
                elif isinstance(v, torch.Tensor):
                    gm_list.append(v)
            if gm_list:
                poff_t = torch.stack(gm_list).mean()
                grey_t = torch.stack(gr_list).mean() if gr_list else torch.zeros((), device=dev, dtype=torch.float32)
            else:
                poff_t = torch.zeros((), device=dev, dtype=torch.float32)
                grey_t = torch.zeros((), device=dev, dtype=torch.float32)
            loss_poff = F.relu(float(target_poff) - poff_t) + 0.25 * F.relu(poff_t - 0.45) + 0.15 * grey_t

            loss = float(w_colbert) * loss_cb + float(w_anchor_kl) * loss_kl + float(w_poff_target) * loss_poff
            loss.backward()
            torch.nn.utils.clip_grad_norm_([col.code], 0.5)
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)
            cos_vals.append(float(1.0 - loss_cb.item()))
            kl_vals.append(float(loss_kl.item()))
            poff_vals.append(float(poff_t.item()))
    finally:
        host.colony = None
        col.amp = None
        col.code = col.code.detach().clone()
        col.refresh()

    return dict(
        credit=credit_acc.detach().cpu(),
        mean_cos=round(sum(cos_vals) / max(1, len(cos_vals)), 4),
        mean_kl=round(sum(kl_vals) / max(1, len(kl_vals)), 4),
        mean_poff_tf=round(sum(poff_vals) / max(1, len(poff_vals)), 4),
    )


# ---------------------------------------------------------------------------
# Free-generation Mode-B evaluation on SmolLM2:
#   - Dory2 ColBERT contrastive alignment + integrity
#   - Real symbolic verifier on SmolLM2 anchors (damage) + fails (rescues)
#   - Exact relative neuron shutdown (`poff_smol`, `hard_off_50`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _generate_smol_causal_wake(
    host: ColonyHost,
    maps: nn.ModuleList,
    prompts: Sequence[Sequence[int]],
    *,
    colony: Optional[ProceduralColony],
    eos_id: int,
    max_new: int = 192,
    entropy_thresh: float = 0.85,
    wake_steps: int = 4,
    map_layers: Tuple[int, int] = (13, 27),
) -> Dict[str, Any]:
    """Fast 1-pass Triton generation on SmolLM2 with EXACT causal entropy-wake parity to Dory2's `ProceduralColonyOp`!

    - When `entropy_thresh > 0`: observes silently (`on=0`, updating causal `ema, A, Az, life, u_ema`) on confident
      tokens; wakes (`on=1`) for `wake_steps` tokens whenever `H_{t-1} >= entropy_thresh`!
    - Measures `poff_active` (mean fraction of MLP neurons silenced when awake across active layers) in exact
      1-to-1 correspondence with `ProceduralColonyOp._apply_slotted`'s `poff_mean` on Dory2!
    """
    B = len(prompts)
    L_p = max(map(len, prompts))
    L_layers = len(host.layers)
    H_mlp = host.layers[0].mlp.down_proj.in_features
    dev, dt = host.dev, host.dt

    ids = torch.full((B, L_p), eos_id, dtype=torch.long, device=dev)
    att = torch.zeros(B, L_p + max_new, dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L_p - len(p):] = torch.tensor(p, device=dev)
        att[i, L_p - len(p):] = True
    pos = (att.long().cumsum(-1) - 1).clamp_min(0)
    kv = [[torch.zeros(B, host.nk, L_p + max_new, host.hd, device=dev, dtype=dt) for _ in host.layers] for _ in range(2)]
    st: Dict[str, torch.Tensor] = {}
    tri = torch.tril(torch.ones(L_p, L_p, dtype=torch.bool, device=dev))
    mask0 = (tri[None] & att[:, None, :L_p])[:, None] | torch.eye(L_p, dtype=torch.bool, device=dev)

    host.colony = colony
    proj_states = torch.zeros(B, max_new, 2, 128, device=dev, dtype=torch.float16)
    off_sum = 0.0
    off_h50_sum = 0.0
    off_cnt = 0.0
    tot_toks = 0
    awake_toks = 0

    active_layer_mask = None
    if colony is not None:
        has_w = torch.tensor([len(colony.writers[l]) > 0 for l in range(L_layers)], device=dev, dtype=torch.bool)
        active_layer_mask = has_w

    def _ent(lg: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(lg.float(), dim=-1)
        return (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0)

    def _fwd(tok_in, p_in, a_pos, mk_in, first: bool, step_idx: int, live_idx: torch.Tensor, on_rows: torch.Tensor):
        if colony is not None:
            T_c = tok_in.shape[1]
            on_m = torch.zeros((tok_in.shape[0], T_c), device=dev, dtype=torch.float32)
            on_m[:, -1] = on_rows.float()
            obs_only = not bool((on_rows > 0).any().item())
            colony.begin(
                tok_in.shape[0], T_c, on=on_m, mask=att[:, a_pos:a_pos + T_c],
                state=st, act_last=(first and T_c > 1), observe_only=obs_only,
            )
        x = F.embedding(tok_in, host.m.model.embed_tokens.weight)
        h_a = h_b = None
        for l_i in range(L_layers):
            x = host._layer(l_i, x, p_in, mk_in, kv, a_pos)
            if l_i == map_layers[0]:
                h_a = x[:, -1]
            elif l_i == map_layers[1]:
                h_b = x[:, -1]
        if step_idx < max_new and h_a is not None and h_b is not None:
            proj_states[live_idx, step_idx, 0] = maps[0](h_a.float()).to(torch.float16)
            proj_states[live_idx, step_idx, 1] = maps[1](h_b.float()).to(torch.float16)
        return host._rms(x[:, -1], host.m.model.norm.weight) @ host.m.lm_head.weight.T

    def _record_poff(live_b: int, awake_mask: torch.Tensor):
        nonlocal off_sum, off_h50_sum, off_cnt
        if colony is None or not bool(awake_mask.any().item()):
            return
        if "G_lay" in colony.ctx:
            g_lh = colony.ctx["G_lay"][:live_b].float()  # (live_b, L, H)
            if active_layer_mask is not None and bool(active_layer_mask.any().item()):
                g_lh = g_lh[:, active_layer_mask, :]
            am = awake_mask.float()
            # Mean off fraction across active layers & H neurons — exact mirror of Dory2 `poff_mean`!
            per_row_off = g_lh.mean(dim=(1, 2))
            per_row_h50 = (g_lh >= 0.50).float().mean(dim=(1, 2))
            off_sum += float((per_row_off * am).sum().item())
            off_h50_sum += float((per_row_h50 * am).sum().item())
            off_cnt += float(am.sum().item())

    try:
        live = torch.arange(B, device=dev)
        wake_rem = torch.zeros(B, dtype=torch.long, device=dev)
        use_gate = (colony is not None and float(entropy_thresh) > 0.0)
        on0 = torch.zeros(B, dtype=torch.bool, device=dev) if use_gate else torch.ones(B, dtype=torch.bool, device=dev)
        lg0 = _fwd(ids, pos[:, :L_p], 0, mask0, True, 0, live, on0)
        if not use_gate:
            _record_poff(B, on0)
        tot_toks += B
        awake_toks += int(on0.sum().item())
        if use_gate:
            H0 = _ent(lg0)
            wake_rem = torch.where(H0 >= float(entropy_thresh), torch.full_like(wake_rem, int(wake_steps)), wake_rem)
        x_tok = lg0.argmax(-1)
        out = torch.full((B, max_new), eos_id, dtype=torch.long, device=dev)
        out[:, 0] = x_tok

        for c_i in range(L_p, L_p + max_new - 1):
            step_i = c_i - L_p + 1
            if (c_i - L_p) % 16 == 0:
                keep = x_tok != eos_id
                r = int(keep.sum().item())
                if r == 0:
                    break
                if r < 0.8 * len(live):
                    live, x_tok, att, pos, wake_rem = live[keep], x_tok[keep], att[keep], pos[keep], wake_rem[keep]
                    kv = [[z[keep] for z in Z] for Z in kv]
                    if st:
                        st = ProceduralColony.select(st, keep)
            active = x_tok != eos_id
            if not bool(active.any().item()):
                break
            on_c = (active & (wake_rem > 0)) if use_gate else active
            lg = _fwd(x_tok[:, None], pos[:, c_i:c_i + 1], c_i, att[:, None, None, :c_i + 1], False, step_i, live, on_c)
            _record_poff(len(live), on_c)
            tot_toks += int(active.sum().item())
            awake_toks += int(on_c.sum().item())
            if use_gate:
                Hc = _ent(lg)
                wake_rem = torch.where(
                    active & (Hc >= float(entropy_thresh)),
                    torch.full_like(wake_rem, int(wake_steps)),
                    (wake_rem - 1).clamp_min(0),
                )
            y_tok = lg.argmax(-1)
            x_tok = torch.where(x_tok == eos_id, x_tok, y_tok)
            out[live, step_i] = x_tok
    finally:
        host.colony = None

    out_cpu = out.cpu()
    lengths, ended = [], []
    for i in range(B):
        row = out_cpu[i].tolist()
        if eos_id in row:
            lengths.append(row.index(eos_id) + 1)
            ended.append(True)
        else:
            lengths.append(max_new)
            ended.append(False)

    return dict(
        tokens=out_cpu,
        lengths=lengths,
        ended=ended,
        proj_states=proj_states,
        patch_off=(off_sum / max(1.0, off_cnt)),
        hard_off_50=(off_h50_sum / max(1.0, off_cnt)),
        awake_rate=(awake_toks / float(max(1, tot_toks))),
    )


@torch.no_grad()
def evaluate_smol_world(
    host: ColonyHost,
    maps: nn.ModuleList,
    tok: Any,
    *,
    dory_items: Sequence[Dict[str, Any]],
    anchors: Sequence[Dict[str, Any]],
    fails: Sequence[Dict[str, Any]],
    colony: Optional[ProceduralColony],
    eos_id: int,
    max_new: int = 192,
    entropy_thresh: float = 0.85,
    wake_steps: int = 4,
    batch_size: int = 64,
) -> Dict[str, Any]:
    # Concatenate all prompts into one fast Triton batch pass!
    n_d, n_a, n_f = len(dory_items), len(anchors), len(fails)
    all_prompts = (
        [x["prompt_ids"] for x in dory_items]
        + [x["prompt_ids"] for x in anchors]
        + [x["prompt_ids"] for x in fails]
    )
    N = len(all_prompts)
    all_toks: List[List[int]] = []
    all_lens: List[int] = []
    all_ended: List[bool] = []
    dory_proj: List[torch.Tensor] = []

    poff_sum = h50_sum = awake_sum = 0.0
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        out = _generate_smol_causal_wake(
            host, maps, all_prompts[s:e], colony=colony,
            max_new=max_new, eos_id=eos_id,
            entropy_thresh=entropy_thresh, wake_steps=wake_steps,
        )
        w_b = float(e - s)
        poff_sum += float(out["patch_off"]) * w_b
        h50_sum += float(out.get("hard_off_50", 0.0)) * w_b
        awake_sum += float(out.get("awake_rate", 0.0)) * w_b
        for loc_i in range(e - s):
            gi = s + loc_i
            t_i = max(1, int(out["lengths"][loc_i]))
            all_toks.append(out["tokens"][loc_i, :t_i].tolist())
            all_lens.append(t_i)
            all_ended.append(bool(out["ended"][loc_i]))
            if gi < n_d:
                dory_proj.append(out["proj_states"][loc_i, :t_i].float().cpu())
        del out["proj_states"]

    # 1) Dory2 ColBERT contrastive alignment over `dory_items`
    sim_s = cb_s = 0.0
    for i in range(n_d):
        g = dory_proj[i]
        g0, g1 = F.normalize(g[:, 0], dim=-1), F.normalize(g[:, 1], dim=-1)
        rs = dory_items[i]["ref_states"].float()
        ro = dory_items[(i + 1) % n_d]["ref_states"].float()
        s0 = _sym_colbert(g0, rs[:, 0]); s1 = _sym_colbert(g1, rs[:, 1])
        c0 = s0 - _sym_colbert(g0, ro[:, 0]); c1 = s1 - _sym_colbert(g1, ro[:, 1])
        sim_s += 0.5 * (s0 + s1)
        cb_s += 0.5 * (c0 + c1)
    sim_dory = sim_s / max(1, n_d)
    cb_dory = cb_s / max(1, n_d)

    # 2) Real symbolic verifier on `anchors` (`aciertos -> fallos` damage!)
    anc_kept = 0
    for j in range(n_a):
        gi = n_d + j
        txt = tok.decode(all_toks[gi], skip_special_tokens=True)
        if accept(txt, str(anchors[j]["answer"]), "boxed", ended=all_ended[gi]):
            anc_kept += 1
    anc_damaged = n_a - anc_kept

    # 3) Real symbolic verifier on `fails` (real rescues!)
    rescues = 0
    for j in range(n_f):
        gi = n_d + n_a + j
        txt = tok.decode(all_toks[gi], skip_special_tokens=True)
        if accept(txt, str(fails[j]["answer"]), "boxed", ended=all_ended[gi]):
            rescues += 1

    rep_mean = sum(rep4_rate(t) for t in all_toks) / max(1, N)
    ended_rate = sum(all_ended) / max(1, N)
    return dict(
        sim_dory=round(sim_dory, 5),
        cb_dory=round(cb_dory, 5),
        anc_kept=int(anc_kept),
        anc_n=int(n_a),
        anc_damaged=int(anc_damaged),
        anc_rate=round(anc_kept / max(1, n_a), 4),
        rescues=int(rescues),
        fail_n=int(n_f),
        rescue_rate=round(rescues / max(1, n_f), 4),
        poff_smol=round(poff_sum / max(1, N), 4),
        hard_off_50=round(h50_sum / max(1, N), 4),
        awake_rate=round(awake_sum / max(1, N), 4),
        ended_rate=round(ended_rate, 4),
        rep4=round(rep_mean, 4),
        mean_len=round(sum(all_lens) / max(1, N), 1),
    )


def compute_phase1_fitness(m: Dict[str, Any], base: Dict[str, Any]) -> float:
    """Explicit multi-signal Phase-1 fitness matching every requirement:
      + real verifier rescues
      - heavy penalty for damaging solved anchors (`aciertos -> fallos`)
      + contrastive ColBERT alignment to Dory2's reasoning traces
      + relative neuron shutdown reward (`poff_smol` + `hard_off_50`)
      - anti-collapse barriers (`sim_dory`, `ended_rate`, `rep4`)
    """
    anc_drop = max(0.0, float(base["anc_rate"]) - float(m["anc_rate"]))
    rescue_gain = float(m["rescue_rate"]) - float(base["rescue_rate"])
    cb_gain = float(m["cb_dory"]) - float(base["cb_dory"])
    poff = float(m["poff_smol"])
    h50 = float(m["hard_off_50"])
    sim_drop = max(0.0, float(base["sim_dory"]) - 0.015 - float(m["sim_dory"]))
    end_drop = max(0.0, float(base["ended_rate"]) - 0.06 - float(m["ended_rate"]))
    rep_inc = max(0.0, float(m["rep4"]) - float(base["rep4"]) - 0.04)
    # Soft upper barrier on extreme shutdown so colony can't game poff by silencing 90% and dying
    over_off = max(0.0, poff - 0.50)
    return (
        1.50 * rescue_gain
        - 3.50 * anc_drop
        + 2.00 * cb_gain
        + 0.45 * poff
        + 0.15 * h50
        - 4.00 * sim_drop
        - 2.50 * end_drop
        - 2.00 * rep_inc
        - 2.00 * over_off
    )


def _new_random_colony(n_agents: int, L: int, D: int, H: int, beta: float, seed: int, device: str = "cuda") -> ProceduralColony:
    col = ProceduralColony(
        n_agents, seed=seed, L=L, D=D, H=H, last_layer=L - 2,
        n_species=64, bridge_frac=0.70, beta=beta, basis_seed=42,
        neuron_off=True, blacklist=False, sensory_off=True, device=device,
    )
    col.fast = True
    g = torch.Generator().manual_seed(seed + 7919)
    with torch.no_grad():
        # Protect Layer 0 (massive-activation input sink) & final readout layer (architecture-general!)
        col.layer_r.clamp_(1, L - 2)
        col.layer_w.clamp_(1, L - 2)
        col.layer_w.copy_(torch.maximum(col.layer_w, col.layer_r))
        col.birth.copy_((torch.randn(col.birth.shape, generator=g) * 0.10).clamp(-1.0, 1.0).to(col.dev))
        col.code.copy_(col.birth)
    col.refresh()
    return col


def _protect_boundary_layers(col: ProceduralColony) -> None:
    """Keep all agents on interior layers `[1 .. L-2]` (protects L0 attention-sink & final readout)."""
    with torch.no_grad():
        col.layer_r.clamp_(1, col.L - 2)
        col.layer_w.clamp_(1, col.L - 2)
        col.layer_w.copy_(torch.maximum(col.layer_w, col.layer_r))
    col.refresh()


@torch.no_grad()
def next_generation_with_random_control(
    pop: Sequence[ProceduralColony],
    credits: Sequence[Optional[torch.Tensor]],
    order: Sequence[int],
    *,
    n_random_ctrl: int,
    seed: int,
) -> List[ProceduralColony]:
    """Build next generation:
      - slot 0: untouched champion elite (strict elitism)
      - slots 1..2: Baldwin-assimilated top-2 parents (ready for next lifetime)
      - slots 3..(W - n_random_ctrl - 1): cross-world `recombine` + mutations of top winners
      - last `n_random_ctrl` slots: fresh random colonies (continuous Evolution vs Random control!)
    """
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed + 13)
    W = len(pop)
    n_evo = W - int(n_random_ctrl)
    # Exclude random-control indices only if they didn't beat evolved worlds — actually rank ALL worlds fairly!
    top_k = max(2, min(6, n_evo // 2))
    parents = list(order[:top_k])

    # Keep slot 0 intact (exact best adult), assimilate Baldwin write-back on clones of top parents!
    elite_intact = _clone_colony(pop[order[0]])
    assimilated: Dict[int, ProceduralColony] = {}
    for rank_i, wi in enumerate(parents):
        c_copy = _clone_colony(pop[wi])
        cr = credits[wi] if (credits[wi] is not None) else torch.zeros(c_copy.n)
        c_copy.reproduce(cr, torch.Generator().manual_seed(seed + 1009 * rank_i + 7), mlp_layers=list(range(1, c_copy.L - 1)))
        _protect_boundary_layers(c_copy)
        assimilated[wi] = c_copy

    children: List[ProceduralColony] = [elite_intact]
    if n_evo >= 2:
        children.append(_clone_colony(assimilated[parents[0]]))
    if n_evo >= 3:
        children.append(_clone_colony(assimilated[parents[1]]))

    ci = 0
    while len(children) < n_evo:
        ia, ib = rng.sample(parents, 2)
        pa, pb = assimilated[ia], assimilated[ib]
        ca = credits[ia] if credits[ia] is not None else torch.zeros(pa.n)
        cb = credits[ib] if credits[ib] is not None else torch.zeros(pb.n)
        ch = ProceduralColony.recombine([(pa, ca), (pb, cb)], seed=seed + 173 * ci + 19)
        # Add mild extra germline diversity on half of recombinants
        if ci % 2 == 1:
            ch.birth.add_(torch.randn(ch.birth.shape, generator=gen).to(ch.dev) * 0.05).clamp_(-1.0, 1.0)
            ch.code.copy_(ch.birth)
            ch.refresh()
        ch.fast = True
        children.append(ch)
        ci += 1

    # Fresh random worlds every generation to benchmark Evolution vs Chance continuously!
    p0 = pop[0]
    for ri in range(int(n_random_ctrl)):
        children.append(_new_random_colony(p0.n, p0.L, p0.D, p0.H, p0.beta, seed=seed + 90001 + 313 * ri, device=str(p0.dev)))
    return children


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--n-agents", type=int, default=2048)
    ap.add_argument("--n-gens", type=int, default=15)
    ap.add_argument("--n-worlds", type=int, default=12)
    ap.add_argument("--n-random-ctrl", type=int, default=2)
    ap.add_argument("--life-steps", type=int, default=3)
    ap.add_argument("--life-lr", type=float, default=0.025)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--entropy-thresh", type=float, default=0.90)
    ap.add_argument("--wake-steps", type=int, default=3)
    ap.add_argument("--n-mode-a-worlds", type=int, default=6, help="How many evolving worlds run Mode-A in-life gradient learning per gen")
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live_log.jsonl"

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    smol_path = str(data["smol_model_path"])
    eos_id = int(data["eos_id"])

    tok = AutoTokenizer.from_pretrained(smol_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(smol_path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    host = ColonyHost(model, concept_layer=27)

    d_in = int(model.config.hidden_size)
    maps = nn.ModuleList([nn.Linear(d_in, 128), nn.Linear(d_in, 128)]).to("cuda").eval()
    maps.load_state_dict(data["maps_state_dict"])
    for p in maps.parameters():
        p.requires_grad_(False)

    L, D, H = len(host.layers), d_in, int(model.config.intermediate_size)

    # Strictly disjoint splits inside SmolLM2 Phase 1:
    #   - Dory2 ColBERT: 55 train (3 rotating folds of 18) + 20 val
    #   - SmolLM2 math anchors & fails: train (3 rotating folds) + val (strictly held out)
    dory_tr = [x for x in data["dory_smol_items"] if x["split"] == "train"]
    dory_va = [x for x in data["dory_smol_items"] if x["split"] == "val"]

    rng = random.Random(args.seed)
    anc_all = list(data["smol_anchors"])
    fail_all = list(data["smol_fails"])
    rng.shuffle(anc_all)
    rng.shuffle(fail_all)

    n_anc_val = max(12, min(24, len(anc_all) // 3))
    n_fail_val = max(16, min(32, len(fail_all) // 4))
    anc_va, anc_tr = anc_all[:n_anc_val], anc_all[n_anc_val:]
    fail_va, fail_tr = fail_all[:n_fail_val], fail_all[n_fail_val:]

    # Build 3 rotating evo folds so evolution cannot memorize one tiny set
    n_folds = 3
    evo_folds = []
    for fi in range(n_folds):
        d_sl = dory_tr[fi * 18:(fi + 1) * 18]
        a_sz = max(8, min(16, len(anc_tr) // n_folds))
        f_sz = max(12, min(20, len(fail_tr) // n_folds))
        a_sl = anc_tr[(fi * a_sz) % max(1, len(anc_tr)):][:a_sz]
        if len(a_sl) < a_sz:
            a_sl = (a_sl + anc_tr)[:a_sz]
        f_sl = fail_tr[(fi * f_sz) % max(1, len(fail_tr)):][:f_sz]
        if len(f_sl) < f_sz:
            f_sl = (f_sl + fail_tr)[:f_sz]
        evo_folds.append(dict(dory=d_sl, anchors=a_sl, fails=f_sl))

    print(
        f"=== PHASE 1 REAL EVOLUTION ON SmolLM2-135M ===\n"
        f"  Arch: ProceduralColony(n={args.n_agents}, L={L}, D={D}, H={H}, sensory_off=True, bridge_frac=0.70, beta={args.beta})\n"
        f"  Evo: {args.n_gens} gens x {args.n_worlds} worlds (incl. {args.n_random_ctrl} fresh random controls/gen) + Mode-A lifetime ({args.life_steps} steps) + Baldwin write-back\n"
        f"  Splits: Dory2 ColBERT train={len(dory_tr)}/val={len(dory_va)} | Smol anchors train={len(anc_tr)}/val={len(anc_va)} | Smol fails train={len(fail_tr)}/val={len(fail_va)}",
        flush=True,
    )

    base_folds = [
        evaluate_smol_world(
            host, maps, tok, dory_items=f["dory"], anchors=f["anchors"], fails=f["fails"],
            colony=None, eos_id=eos_id, max_new=args.max_new,
            entropy_thresh=args.entropy_thresh, wake_steps=args.wake_steps,
        )
        for f in evo_folds
    ]
    base_val = evaluate_smol_world(
        host, maps, tok, dory_items=dory_va, anchors=anc_va, fails=fail_va,
        colony=None, eos_id=eos_id, max_new=args.max_new,
        entropy_thresh=args.entropy_thresh, wake_steps=args.wake_steps,
    )
    print(
        f"  [BASE SmolLM2 VAL] cb_dory={base_val['cb_dory']:+.4f} sim={base_val['sim_dory']:.4f} "
        f"anc={base_val['anc_kept']}/{base_val['anc_n']} rescues={base_val['rescues']}/{base_val['fail_n']} "
        f"end={base_val['ended_rate']:.2f} rep4={base_val['rep4']:.3f}",
        flush=True,
    )

    pop = [
        _new_random_colony(args.n_agents, L, D, H, args.beta, seed=args.seed + 1009 * w, device="cuda")
        for w in range(args.n_worlds)
    ]
    credits: List[Optional[torch.Tensor]] = [None] * args.n_worlds

    # Track top-3 diverse champions by held-out VAL fitness (never using test!)
    val_hall_of_fame: List[Tuple[float, int, Dict[str, Any], Dict[str, Any]]] = []  # (val_fit, gen, val_m, state_dict)
    history: List[Dict[str, Any]] = []
    n_evo_slots = args.n_worlds - args.n_random_ctrl

    for g in range(args.n_gens):
        tg = time.time()
        fi = g % n_folds
        cur_f = evo_folds[fi]
        cur_base = base_folds[fi]

        # 1) Real in-life learning (Mode-A) for evolving worlds with progressive shutdown curriculum (0.05 -> 0.20)
        #    so colonies first learn to preserve anchors (`no dañar`) and then prune more redundant neurons!
        start_w = 0 if g == 0 else 1
        end_ma = min(n_evo_slots, start_w + int(args.n_mode_a_worlds))
        prog = float(g) / float(max(1, args.n_gens - 1))
        cur_target_poff = 0.05 + 0.17 * prog
        life_logs = []
        for wi in range(start_w, end_ma):
            ls = smol_mode_a_lifetime(
                pop[wi], host, maps, dory_tr, anc_tr,
                eos_id=eos_id, seed=args.seed + 10000 * g + 97 * wi,
                life_steps=args.life_steps, lr=args.life_lr,
                w_colbert=1.0, w_anchor_kl=4.0, w_poff_target=0.25,
                target_poff=cur_target_poff,
            )
            credits[wi] = ls["credit"]
            life_logs.append(ls)
        for wi in range(end_ma, args.n_worlds):
            credits[wi] = None

        # 2) Free-generation Mode-B evaluation of ALL worlds with causal entropy-wake (exact parity with Dory2!)
        evo_ms, evo_fs = [], []
        for wi, col in enumerate(pop):
            m = evaluate_smol_world(
                host, maps, tok, dory_items=cur_f["dory"], anchors=cur_f["anchors"], fails=cur_f["fails"],
                colony=col, eos_id=eos_id, max_new=args.max_new,
                entropy_thresh=args.entropy_thresh, wake_steps=args.wake_steps,
            )
            evo_ms.append(m)
            evo_fs.append(compute_phase1_fitness(m, cur_base))

        order = sorted(range(args.n_worlds), key=lambda i: evo_fs[i], reverse=True)
        evo_best_i = max(range(n_evo_slots), key=lambda i: evo_fs[i])
        rnd_best_i = max(range(n_evo_slots, args.n_worlds), key=lambda i: evo_fs[i]) if args.n_random_ctrl > 0 else order[-1]

        # 3) Validate top evolved world AND best random world on strictly held-out VAL
        top_i = order[0]
        m_val = evaluate_smol_world(
            host, maps, tok, dory_items=dory_va, anchors=anc_va, fails=fail_va,
            colony=pop[top_i], eos_id=eos_id, max_new=args.max_new,
            entropy_thresh=args.entropy_thresh, wake_steps=args.wake_steps,
        )
        f_val = compute_phase1_fitness(m_val, base_val)
        m_rnd_val = evaluate_smol_world(
            host, maps, tok, dory_items=dory_va, anchors=anc_va, fails=fail_va,
            colony=pop[rnd_best_i], eos_id=eos_id, max_new=args.max_new,
            entropy_thresh=args.entropy_thresh, wake_steps=args.wake_steps,
        )
        f_rnd_val = compute_phase1_fitness(m_rnd_val, base_val)

        # Save snapshot in hall of fame if top-3 on VAL (with Baldwin germline assimilated copy too!)
        cand_sd = pop[top_i].state_dict()
        win_germ = _clone_colony(pop[top_i])
        if credits[top_i] is not None:
            win_germ.reproduce(credits[top_i], torch.Generator().manual_seed(args.seed + 55555 + g), mlp_layers=list(range(1, win_germ.L - 1)))
            _protect_boundary_layers(win_germ)
        val_hall_of_fame.append((float(f_val), g + 1, dict(m_val), win_germ.state_dict()))
        val_hall_of_fame.sort(key=lambda x: x[0], reverse=True)
        # Keep top-3 from distinct generations for genuine lineage diversity!
        dedup_hof = []
        seen_gens = set()
        for item in val_hall_of_fame:
            if item[1] not in seen_gens:
                dedup_hof.append(item)
                seen_gens.add(item[1])
            if len(dedup_hof) >= 3:
                break
        val_hall_of_fame = dedup_hof

        rec = dict(
            gen=g + 1,
            fold=fi,
            top_world=int(top_i),
            top_is_random=bool(top_i >= n_evo_slots),
            evo_best_fit=round(evo_fs[evo_best_i], 4),
            rnd_best_fit=round(evo_fs[rnd_best_i], 4),
            evo_top=evo_ms[top_i],
            val_fit=round(f_val, 4),
            rnd_val_fit=round(f_rnd_val, 4),
            val=m_val,
            rnd_val=m_rnd_val,
            seconds=round(time.time() - tg, 1),
        )
        history.append(rec)
        with live_log.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")

        print(
            f"  [G{g+1:02d}/{args.n_gens} f{fi} w{top_i:02d}{'*RND' if top_i>=n_evo_slots else ''}] "
            f"EVO fit={evo_fs[evo_best_i]:+.4f} vs RND={evo_fs[rnd_best_i]:+.4f} | "
            f"VAL fit={f_val:+.4f} (RND={f_rnd_val:+.4f}) "
            f"cb={m_val['cb_dory']:+.4f} anc={m_val['anc_kept']}/{m_val['anc_n']} "
            f"res={m_val['rescues']}/{m_val['fail_n']} poff={m_val['poff_smol']*100:.1f}% "
            f"h50={m_val['hard_off_50']*100:.1f}% ({rec['seconds']:.1f}s)",
            flush=True,
        )

        # Checkpoint current #1 champion on disk after every generation!
        torch.save(val_hall_of_fame[0][3], out_dir / "smol_champ_0.pt")

        # 4) Baldwin write-back (`birth <- 0.5*birth + 0.5*code`) + cross-world recombination + fresh random controls
        if g < args.n_gens - 1:
            pop = next_generation_with_random_control(
                pop, credits, order, n_random_ctrl=args.n_random_ctrl, seed=args.seed + 7001 * g,
            )

    # Save top-3 diverse champions & summary
    champs_meta = []
    for rank_i, (vf, gen_i, vm, sd) in enumerate(val_hall_of_fame):
        cp = out_dir / f"smol_champ_{rank_i}.pt"
        torch.save(sd, cp)
        champs_meta.append(dict(rank=rank_i, gen=gen_i, val_fit=round(vf, 5), val=vm, path=str(cp)))

    # Also save 1 fresh random SmolLM2 colony as matched random-transplant control!
    rnd_ctrl = _new_random_colony(args.n_agents, L, D, H, args.beta, seed=args.seed + 777777, device="cpu")
    rnd_p = out_dir / "smol_random_ctrl.pt"
    torch.save(rnd_ctrl.state_dict(), rnd_p)

    summary = dict(
        config=vars(args),
        base_val=base_val,
        champions=champs_meta,
        random_ctrl_path=str(rnd_p),
        poff_smol_floor=float(champs_meta[0]["val"]["poff_smol"]),
        total_seconds=round(time.time() - t_start, 1),
        history=history,
    )
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== PHASE 1 DONE in {summary['total_seconds']:.1f}s ===\n"
        f"  Top-1 Champion (Gen {champs_meta[0]['gen']}): VAL fit={champs_meta[0]['val_fit']:+.4f} | "
        f"cb={champs_meta[0]['val']['cb_dory']:+.4f} (base {base_val['cb_dory']:+.4f}) | "
        f"anc={champs_meta[0]['val']['anc_kept']}/{champs_meta[0]['val']['anc_n']} | "
        f"rescues={champs_meta[0]['val']['rescues']}/{champs_meta[0]['val']['fail_n']} | "
        f"poff_smol_floor={summary['poff_smol_floor']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
