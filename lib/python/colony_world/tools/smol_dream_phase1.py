"""Phase-1 Dream ES on SmolLM2-135M (tok3_e3) with ProceduralColony (N=4096).

Compares two evolutionary regimes under the exact same Mode-B free-generation objective,
initial worlds, splits, and held-out controls:
  - `mode_b`: Pure Mode-B ES (zero gradients; world selection + crossover + layer-aware mutation).
  - `hybrid`: Mode-B free-generation selection + lightweight Mode-A causal credit & epigenetic
              reproduction (`amp.grad` over all N=4096 individuals on mini-batches).

Objective in Mode B (free generation from prompts, no target tokens fed):
  - Contrastive ColBERT similarity of SmolLM2 L14/L28 projected states (`tok3_maps.pt`) to
    Qwen2.5-1.5B L13/L26 archived states (`host_states.pt`), minus similarity to a foreign
    same-domain question (prevents mean-state collapse).
  - Real generation integrity barriers: EOS completion rate + 4-gram repetition guard.
  - Layer-concentrated switch-off reward (`patch_off` + `layer_off_conc = mean_l(g_l^2)`)
    encouraging the colony to shut down entire task-irrelevant layers while preserving Qwen
    state fidelity and generation quality.

Held-out evaluation (`HELD_TEST`, including 100% OOD `openbook` + strict GSM8K verifier):
  Compares `no_colony`, `random_colony`, `random_matched_off` (same silence rate on random
  layers/patches), `mode_b` champion, and `hybrid` champion.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from colony_world.v3.procedural_colony import COORDS, ColonyHost, ProceduralColony
from colony_world.v3.strict_verify import accept, math_prediction

SMOL_DIR = Path("runs/spiral-graph/state_traffic_01/predictor/smol")
OUT_DEFAULT = Path("runs/smol-dream-phase1")
SEOS = 2


# ---------------------------------------------------------------------------
# Metrics: contrastive ColBERT state similarity, 4-gram repetition, strict GSM8K
# ---------------------------------------------------------------------------

def rep4_rate(ids: Sequence[int]) -> float:
    if len(ids) < 8:
        return 0.0
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1.0 - (len(set(grams)) / float(len(grams)))


def _sym_colbert(a: torch.Tensor, b: torch.Tensor) -> float:
    """Symmetric ColBERT MaxSim between two L2-normalized sequences `(Ta, D)` and `(Tb, D)`."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0
    sim = a @ b.T
    return 0.5 * (float(sim.max(dim=1).values.mean().item()) + float(sim.max(dim=0).values.mean().item()))


def score_free_states(
    gen_states: torch.Tensor,
    gen_lens: Sequence[int],
    ref_states: Sequence[torch.Tensor],
    other_idx: Sequence[int],
) -> Tuple[float, float, float, float]:
    """Compute `(sim_self, cb_contrast, sim13, sim26)` from `(B, T, 2, 128)` generated states."""
    B = len(gen_lens)
    s13_all = s26_all = cb_all = 0.0
    n_valid = 0
    for i in range(B):
        t_i = max(1, int(gen_lens[i]))
        g = gen_states[i, :t_i].float()  # (t_i, 2, 128)
        g0 = F.normalize(g[:, 0], dim=-1)
        g1 = F.normalize(g[:, 1], dim=-1)
        r_self = ref_states[i].to(g.device, dtype=torch.float32)  # (Tr, 2, 128)
        r_oth = ref_states[other_idx[i]].to(g.device, dtype=torch.float32)
        r0 = F.normalize(r_self[:, 0], dim=-1)
        r1 = F.normalize(r_self[:, 1], dim=-1)
        o0 = F.normalize(r_oth[:, 0], dim=-1)
        o1 = F.normalize(r_oth[:, 1], dim=-1)
        s0 = _sym_colbert(g0, r0)
        s1 = _sym_colbert(g1, r1)
        c0 = s0 - _sym_colbert(g0, o0)
        c1 = s1 - _sym_colbert(g1, o1)
        s13_all += s0
        s26_all += s1
        cb_all += 0.5 * (c0 + c1)
        n_valid += 1
    inv = 1.0 / float(max(1, n_valid))
    sim13 = s13_all * inv
    sim26 = s26_all * inv
    return 0.5 * (sim13 + sim26), cb_all * inv, sim13, sim26


def compute_fitness(
    m: Dict[str, Any],
    base: Dict[str, Any],
    *,
    w_patch_off: float = 0.25,
    w_layer_conc: float = 0.45,
    w_hard_off: float = 0.0,
    sim_tol: float = 0.012,
    cb_tol: float = 0.010,
    poff_band_lo: float = 0.0,
    poff_band_hi: float = 1.0,
    w_band: float = 0.0,
    l0_cap: float = 1.0,
    w_l0_cap: float = 0.0,
) -> float:
    """Unified Mode-B fitness: Qwen state fidelity + switch-off - collapse barrier - optional Lagrangian band/L0 cap."""
    sim = float(m["sim_self"])
    cb = float(m["cb_contrast"])
    ended = float(m["ended_rate"])
    rep = float(m["rep4"])
    poff = float(m["patch_off"])
    lconc = float(m["layer_off_conc"])
    hard80 = float(m.get("hard_off_80", 0.0))
    lprof = m.get("layer_off_profile") or [0.0]
    l0_off = float(lprof[0]) if lprof else 0.0

    # Hard anti-collapse barriers relative to base (no-colony SmolLM2)
    pen = (
        3.5 * max(0.0, float(base["sim_self"]) - float(sim_tol) - sim)
        + 3.5 * max(0.0, float(base["cb_contrast"]) - float(cb_tol) - cb)
        + 2.0 * max(0.0, float(base["ended_rate"]) - 0.08 - ended)
        + 1.5 * max(0.0, rep - float(base["rep4"]) - 0.05)
    )
    if float(w_band) > 0.0:
        pen += float(w_band) * (max(0.0, float(poff_band_lo) - poff) + 0.5 * max(0.0, poff - float(poff_band_hi)))
    if float(w_l0_cap) > 0.0:
        pen += float(w_l0_cap) * max(0.0, l0_off - float(l0_cap))
    return (cb + 0.5 * sim) + float(w_patch_off) * poff + float(w_layer_conc) * lconc + float(w_hard_off) * hard80 - pen


# ---------------------------------------------------------------------------
# Fast Mode-B generation capturing L14/L28 projected states + exact layer switch-off
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_mode_b_with_telemetry(
    host: ColonyHost,
    maps: nn.ModuleList,
    prompts: Sequence[Sequence[int]],
    *,
    colony: Optional[ProceduralColony] = None,
    static_patch_off: Optional[torch.Tensor] = None,
    static_apply_prompt: bool = False,
    max_new: int = 192,
    eos: int = SEOS,
    tau: float = 0.0,
    top_p: float = 0.95,
    row_seeds: Optional[Sequence[int]] = None,
    map_layers: Tuple[int, int] = (13, 27),
) -> Dict[str, Any]:
    """Run free autoregressive generation on SmolLM2 with Triton `ProceduralColony`, returning:
      - `tokens`: `(B, max_new)` int64 on CPU
      - `lengths`: `(B,)` generated tokens before/including EOS
      - `ended`: `(B,)` bool
      - `proj_states`: `(B, max_new, 2, 128)` FP16 projected states at `map_layers` on GPU
      - `patch_off_mean`: float (mean fraction of MLP patches silenced across all layers & gen steps)
      - `layer_off_profile`: list of `L` floats (mean fraction of MLP patches silenced per layer)
      - `layer_off_conc`: float = `mean_l(g_l^2)` (rewards shutting down whole layers!)
      - `layers_off_50`: int (count of layers with `g_l >= 0.50`)
      - `layers_off_80`: int (count of layers with `g_l >= 0.80`)
    """
    B = len(prompts)
    L_p = max(map(len, prompts))
    L_layers = len(host.layers)
    nmp = host.layers[0].mlp.down_proj.in_features // 32
    dev, dt = host.dev, host.dt

    uniforms = None
    if row_seeds is not None:
        uniforms = torch.stack([
            torch.rand(max_new, generator=torch.Generator().manual_seed(int(s)))
            for s in row_seeds
        ]).to(dev)

    ids = torch.full((B, L_p), eos, dtype=torch.long, device=dev)
    att = torch.zeros(B, L_p + max_new, dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L_p - len(p):] = torch.tensor(p, device=dev)
        att[i, L_p - len(p):] = True
    pos = (att.long().cumsum(-1) - 1).clamp_min(0)
    kv = [[torch.zeros(B, host.nk, L_p + max_new, host.hd, device=dev, dtype=dt) for _ in host.layers] for _ in range(2)]
    st: Dict[str, torch.Tensor] = {}
    tri = torch.tril(torch.ones(L_p, L_p, dtype=torch.bool, device=dev))
    mask0 = (tri[None] & att[:, None, :L_p])[:, None] | torch.eye(L_p, dtype=torch.bool, device=dev)

    # Optional static control hook: accepts either `(L, nmp)` patch mask OR `(L, H)` exact per-neuron mask!
    H_mlp = host.layers[0].mlp.down_proj.in_features
    static_hooks = []
    if static_patch_off is not None and colony is None:
        m_in = static_patch_off.to(dev, dtype=torch.float32).clamp(0.0, 1.0)
        if m_in.shape[-1] == H_mlp:
            mask_exp = (1.0 - m_in).to(dt)
        else:
            mask_exp = (1.0 - m_in).repeat_interleave(32, dim=-1).to(dt)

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
    proj_states = torch.zeros(B, max_new, 2, 128, device=dev, dtype=torch.float16)
    off_layer_sum = torch.zeros(L_layers, device=dev, dtype=torch.float32)
    off_neuron_sum = torch.zeros(L_layers, H_mlp, device=dev, dtype=torch.float32) if (colony is not None and colony.neuron_off) else None
    off_steps_total = 0.0

    # Precompute writer mapping for O(N) layer/neuron-off telemetry after each Triton step
    w_patch_flat = None
    w_neuron_flat = None
    if colony is not None:
        w_patch_flat = (colony.layer_w * nmp + colony.mlp_w).to(dev)
        if colony.neuron_off:
            w_neuron_flat = (colony.layer_w[:, None] * H_mlp + colony.neurons).reshape(-1).to(dev)

    def _record_off(live_b: int, active_mask: torch.Tensor) -> None:
        nonlocal off_steps_total
        if colony is not None and colony.sensory_off and "G_lay" in colony.ctx:
            am = active_mask.float()
            g_lh = colony.ctx["G_lay"][:live_b].float()
            if colony.blacklist:
                g_lh = 1.0 - g_lh
            off_neuron_sum.add_((g_lh * am[:, None, None]).sum(dim=0))
            off_layer_sum.add_((g_lh.mean(dim=2) * am[:, None]).sum(dim=0))
            off_steps_total += float(am.sum().item())
        elif colony is not None and "O" in colony.ctx:
            O_buf = colony.ctx["O"][:live_b].float()
            am = active_mask.float()
            if colony.neuron_off:
                if O_buf.dim() == 4:
                    O_buf = O_buf[:, -1, :, :]  # (live_b, N, 32)
                g_flat = torch.zeros(live_b, L_layers * H_mlp, device=dev, dtype=torch.float32)
                g_flat.index_add_(1, w_neuron_flat, O_buf.reshape(live_b, -1))
                g_flat.clamp_(max=1.0)
                g_lh = g_flat.view(live_b, L_layers, H_mlp)
                if colony.blacklist:
                    # In blacklist mode `g_lh` is active mask `a`; report `1 - a` as unified off-map!
                    g_lh = 1.0 - g_lh
                off_neuron_sum.add_((g_lh * am[:, None, None]).sum(dim=0))
                off_layer_sum.add_((g_lh.mean(dim=2) * am[:, None]).sum(dim=0))
            else:
                if O_buf.dim() == 3:
                    O_buf = O_buf[:, -1, :]
                g_flat = torch.zeros(live_b, L_layers * nmp, device=dev, dtype=torch.float32)
                g_flat.index_add_(1, w_patch_flat, O_buf)
                g_flat.clamp_(max=1.0)
                g_lay = g_flat.view(live_b, L_layers, nmp).mean(dim=2)
                off_layer_sum.add_((g_lay * am[:, None]).sum(dim=0))
            off_steps_total += float(am.sum().item())
        elif static_patch_off is not None:
            am = float(active_mask.float().sum().item())
            off_layer_sum.add_(static_patch_off.to(dev, dtype=torch.float32).mean(dim=1) * am)
            off_steps_total += am

    def fwd_step(tok_in, p_in, a_pos, mk_in, first: bool, step_idx: int, live_idx: torch.Tensor):
        if colony is not None:
            on = torch.zeros(tok_in.shape, device=dev)
            on[:, -1] = 1
            colony.begin(*tok_in.shape, on=on, mask=att[:, a_pos:a_pos + tok_in.shape[1]], state=st, act_last=first and tok_in.shape[1] > 1)
        x = F.embedding(tok_in, host.m.model.embed_tokens.weight)
        h_a = h_b = None
        for l in range(L_layers):
            x = host._layer(l, x, p_in, mk_in, kv, a_pos)
            if l == map_layers[0]:
                h_a = x[:, -1]
            elif l == map_layers[1]:
                h_b = x[:, -1]
        if step_idx < max_new and h_a is not None and h_b is not None:
            proj_states[live_idx, step_idx, 0] = maps[0](h_a.float()).to(torch.float16)
            proj_states[live_idx, step_idx, 1] = maps[1](h_b.float()).to(torch.float16)
        return host._rms(x[:, -1], host.m.model.norm.weight) @ host.m.lm_head.weight.T

    def pick(lg, step_i: int, live_idx: torch.Tensor):
        if tau <= 1e-6:
            return lg.argmax(-1)
        probs, ix = torch.softmax(lg.float() / tau, -1).topk(min(256, lg.shape[-1]))
        probs = probs * ((probs.cumsum(-1) - probs) < top_p)
        cdf = probs.cumsum(-1)
        if uniforms is not None:
            u = uniforms[live_idx, step_i, None] * cdf[:, -1:]
            j = (cdf <= u).sum(-1, keepdim=True).clamp_max(probs.size(1) - 1)
            return ix.gather(1, j)[:, 0]
        return ix.gather(1, torch.multinomial(probs, 1))[:, 0]

    try:
        live = torch.arange(B, device=dev)
        lg0 = fwd_step(ids, pos[:, :L_p], 0, mask0, True, 0, live)
        _record_off(B, torch.ones(B, dtype=torch.bool, device=dev))
        x_tok = pick(lg0, 0, live)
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
            lg = fwd_step(x_tok[:, None], pos[:, c_i:c_i + 1], c_i, att[:, None, None, :c_i + 1], False, step_i, live)
            _record_off(len(live), active)
            y_tok = pick(lg, step_i, live)
            x_tok = torch.where(x_tok == eos, x_tok, y_tok)
            out[live, step_i] = x_tok
    finally:
        host.colony = None
        for h in static_hooks:
            h.remove()

    out_cpu = out.cpu()
    lengths: List[int] = []
    ended: List[bool] = []
    for i in range(B):
        row = out_cpu[i].tolist()
        if eos in row:
            lengths.append(row.index(eos) + 1)
            ended.append(True)
        else:
            lengths.append(max_new)
            ended.append(False)

    layer_off = (off_layer_sum / max(1.0, off_steps_total)).cpu()
    neuron_off_map = (off_neuron_sum / max(1.0, off_steps_total)).cpu() if off_neuron_sum is not None else None
    if neuron_off_map is None and static_patch_off is not None:
        m_st = static_patch_off.float().cpu().clamp(0.0, 1.0)
        neuron_off_map = m_st if m_st.shape[-1] == H_mlp else m_st.repeat_interleave(32, dim=-1)
    layer_off_list = [round(float(v), 4) for v in layer_off.tolist()]
    patch_off_mean = float(layer_off.mean().item())
    layer_off_conc = float((layer_off * layer_off).mean().item())
    hard_off_50 = float((neuron_off_map >= 0.50).float().mean().item()) if neuron_off_map is not None else 0.0
    hard_off_80 = float((neuron_off_map >= 0.80).float().mean().item()) if neuron_off_map is not None else 0.0
    grey_frac = float((neuron_off_map * (1.0 - neuron_off_map)).mean().item()) if neuron_off_map is not None else 0.0
    return dict(
        tokens=out_cpu,
        lengths=lengths,
        ended=ended,
        proj_states=proj_states,
        patch_off=patch_off_mean,
        hard_off_50=hard_off_50,
        hard_off_80=hard_off_80,
        grey_frac=grey_frac,
        layer_off_conc=layer_off_conc,
        layer_off_profile=layer_off_list,
        neuron_off_map=neuron_off_map,
        layers_off_50=int((layer_off >= 0.50).sum().item()),
        layers_off_80=int((layer_off >= 0.80).sum().item()),
    )


def evaluate_colony_mode_b(
    host: ColonyHost,
    maps: nn.ModuleList,
    panel: Dict[str, Any],
    *,
    colony: Optional[ProceduralColony] = None,
    static_patch_off: Optional[torch.Tensor] = None,
    static_apply_prompt: bool = False,
    tokenizer: Any = None,
    max_new: int = 192,
    batch_size: int = 48,
    tau: float = 0.0,
    seed: int = 101,
) -> Dict[str, Any]:
    """Evaluate a colony (or baseline / static-off control) on a full panel in Mode B."""
    prompts = panel["prompts"]
    refs = panel["ref_states"]
    others = panel["other_idx"]
    golds = panel.get("golds")
    domains = panel["domains"]
    Q = len(prompts)

    all_tokens: List[List[int]] = []
    all_lens: List[int] = []
    all_ended: List[bool] = []
    sim_self_sum = cb_sum = sim13_sum = sim26_sum = 0.0
    poff_sum = lconc_sum = h50_sum = h80_sum = grey_sum = 0.0
    lprof_sum = torch.zeros(len(host.layers), dtype=torch.float64)
    nmap_sum: Optional[torch.Tensor] = None
    per_dom_stats: Dict[str, Dict[str, float]] = {}

    for s in range(0, Q, batch_size):
        e = min(Q, s + batch_size)
        sub_p = prompts[s:e]
        r_seeds = [seed + 1000 * i for i in range(s, e)] if tau > 0 else None
        out = generate_mode_b_with_telemetry(
            host, maps, sub_p, colony=colony, static_patch_off=static_patch_off,
            static_apply_prompt=static_apply_prompt,
            max_new=max_new, tau=tau, row_seeds=r_seeds,
        )
        # Re-index `other_idx` within full panel by passing refs directly
        sub_refs = [refs[i] for i in range(s, e)]
        sub_oth_refs = [refs[others[i]] for i in range(s, e)]
        # Compute contrastive ColBERT per item for exact domain breakdowns too
        for loc_i in range(e - s):
            gi = s + loc_i
            t_i = max(1, int(out["lengths"][loc_i]))
            g = out["proj_states"][loc_i, :t_i].float()
            g0, g1 = F.normalize(g[:, 0], dim=-1), F.normalize(g[:, 1], dim=-1)
            rs = sub_refs[loc_i].to(g.device, dtype=torch.float32)
            ro = sub_oth_refs[loc_i].to(g.device, dtype=torch.float32)
            s0 = _sym_colbert(g0, F.normalize(rs[:, 0], dim=-1))
            s1 = _sym_colbert(g1, F.normalize(rs[:, 1], dim=-1))
            c0 = s0 - _sym_colbert(g0, F.normalize(ro[:, 0], dim=-1))
            c1 = s1 - _sym_colbert(g1, F.normalize(ro[:, 1], dim=-1))
            ss = 0.5 * (s0 + s1)
            cb = 0.5 * (c0 + c1)
            sim_self_sum += ss; cb_sum += cb; sim13_sum += s0; sim26_sum += s1
            dom = domains[gi]
            ds = per_dom_stats.setdefault(dom, dict(n=0, sim_self=0.0, cb=0.0, ended=0.0, rep4=0.0))
            toks_i = out["tokens"][loc_i, :t_i].tolist()
            all_tokens.append(toks_i)
            all_lens.append(t_i)
            all_ended.append(bool(out["ended"][loc_i]))
            ds["n"] += 1; ds["sim_self"] += ss; ds["cb"] += cb
            ds["ended"] += float(out["ended"][loc_i]); ds["rep4"] += rep4_rate(toks_i)

        w_b = float(e - s)
        poff_sum += out["patch_off"] * w_b
        lconc_sum += out["layer_off_conc"] * w_b
        h50_sum += out.get("hard_off_50", 0.0) * w_b
        h80_sum += out.get("hard_off_80", 0.0) * w_b
        grey_sum += out.get("grey_frac", 0.0) * w_b
        lprof_sum += torch.tensor(out["layer_off_profile"], dtype=torch.float64) * w_b
        if out.get("neuron_off_map") is not None:
            nm = out["neuron_off_map"].double() * w_b
            nmap_sum = nm if nmap_sum is None else (nmap_sum + nm)
        del out["proj_states"]

    lprof = (lprof_sum / float(max(1, Q))).tolist()
    lprof_t = torch.tensor(lprof)
    nmap_mean = (nmap_sum / float(max(1, Q))).float() if nmap_sum is not None else None
    rep_mean = sum(rep4_rate(t) for t in all_tokens) / float(max(1, Q))
    ended_rate = sum(all_ended) / float(max(1, Q))

    # Optional strict GSM8K verification when gold answers + tokenizer are provided
    gsm_ok = gsm_n = 0
    if tokenizer is not None and golds is not None:
        for i in range(Q):
            if golds[i] is None:
                continue
            gsm_n += 1
            txt = tokenizer.decode(all_tokens[i], skip_special_tokens=True)
            if accept(txt, str(golds[i]), "boxed", ended=all_ended[i]):
                gsm_ok += 1

    dom_summary = {
        d: dict(
            n=int(v["n"]),
            sim_self=round(v["sim_self"] / max(1, v["n"]), 4),
            cb_contrast=round(v["cb"] / max(1, v["n"]), 4),
            ended_rate=round(v["ended"] / max(1, v["n"]), 4),
            rep4=round(v["rep4"] / max(1, v["n"]), 4),
        )
        for d, v in per_dom_stats.items()
    }
    return dict(
        n=Q,
        sim_self=round(sim_self_sum / max(1, Q), 5),
        cb_contrast=round(cb_sum / max(1, Q), 5),
        sim13=round(sim13_sum / max(1, Q), 5),
        sim26=round(sim26_sum / max(1, Q), 5),
        ended_rate=round(ended_rate, 4),
        rep4=round(rep_mean, 4),
        mean_len=round(sum(all_lens) / max(1, Q), 1),
        patch_off=round(poff_sum / max(1, Q), 4),
        hard_off_50=round(h50_sum / max(1, Q), 4),
        hard_off_80=round(h80_sum / max(1, Q), 4),
        grey_frac=round(grey_sum / max(1, Q), 4),
        layer_off_conc=round(lconc_sum / max(1, Q), 4),
        layers_off_30=int((lprof_t >= 0.30).sum().item()),
        layers_off_50=int((lprof_t >= 0.50).sum().item()),
        layers_off_80=int((lprof_t >= 0.80).sum().item()),
        layer_off_profile=[round(v, 4) for v in lprof],
        neuron_off_map=nmap_mean,
        gsm_strict_ok=gsm_ok,
        gsm_strict_n=gsm_n,
        by_domain=dom_summary,
    )


# ---------------------------------------------------------------------------
# Evolutionary operators: Mode B pure vs Hybrid (Mode A causal credit + epigenetics)
# ---------------------------------------------------------------------------

def _clone_colony(c: ProceduralColony) -> ProceduralColony:
    x = ProceduralColony(
        c.n, L=c.L, D=c.D, H=c.H, last_layer=c.last, beta=c.beta,
        rho_mod=c.cfg.rho_mod, basis_seed=c.basis.seed,
        neuron_off=c.neuron_off, blacklist=c.blacklist, sensory_off=c.sensory_off,
        device=str(c.dev),
    )
    x.fast = c.fast
    for k in ("species", "birth", "code") + COORDS:
        setattr(x, k, getattr(c, k).clone())
    x.refresh()
    return x


def _init_world_population(
    n_worlds: int,
    n_agents: int,
    *,
    L: int,
    D: int,
    H: int,
    seed: int = 101,
    beta: float = 0.06,
    min_cand_layers: int = 2,
    max_cand_layers: int = 6,
    neuron_off: bool = False,
    blacklist: bool = False,
    sensory_off: bool = False,
    device: str = "cuda",
) -> List[ProceduralColony]:
    """Create `n_worlds` diverse starting colonies.
    When `neuron_off=True`, `blacklist=True`, or `sensory_off=True`, ZERO layer bias is injected."""
    pop: List[ProceduralColony] = []
    rng = random.Random(seed)
    for w in range(n_worlds):
        col = ProceduralColony(
            n_agents, seed=seed + 1009 * w, L=L, D=D, H=H, last_layer=L - 1,
            n_species=64, bridge_frac=0.4, beta=beta, basis_seed=42,
            neuron_off=neuron_off, blacklist=blacklist, sensory_off=sensory_off, device=device,
        )
        col.fast = True
        if neuron_off or blacklist or sensory_off:
            g_w = torch.Generator().manual_seed(seed + 7919 * w + 3)
            init_std = 0.18 if sensory_off else 0.12
            with torch.no_grad():
                col.birth.copy_((torch.randn(col.birth.shape, generator=g_w) * init_std).clamp(-1.0, 1.0).to(col.dev))
                col.code.copy_(col.birth)
        else:
            elig = list(range(1, max(2, L - 1)))
            lo = max(1, min(int(min_cand_layers), len(elig)))
            hi = max(lo, min(int(max_cand_layers), len(elig)))
            n_cand_layers = rng.randint(lo, hi)
            cand_layers = rng.sample(elig, n_cand_layers)
            with torch.no_grad():
                for li in cand_layers:
                    m = (col.layer_w == li)
                    if m.any():
                        col.birth[m] = (col.birth[m] + 1.8 * col.u_off[None, :]).clamp(-1.0, 1.0)
                col.code.copy_(col.birth)
        col.refresh()
        pop.append(col)
    return pop


@torch.no_grad()
def mode_b_offspring(
    pop: Sequence[ProceduralColony],
    order: Sequence[int],
    *,
    seed: int,
    mut_std: float = 0.07,
    off_bias: float = 0.0,
    credits: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> List[ProceduralColony]:
    """Cross-world reproduction.
    When `neuron_off=True` (zero layer bias), preserves spatial neuron clusters cleanly via
    elitism + `ProceduralColony.recombine` (credit-ranked elite immigration & code crossover)
    without whole-layer macro-mutations or random resets."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    n_pop = len(pop)
    n_parents = max(2, n_pop // 2)
    parent_idxs = list(order[:n_parents])
    parents = [pop[i] for i in parent_idxs]
    children = [_clone_colony(parents[0]), _clone_colony(parents[1])]

    if parents[0].neuron_off:
        # Index 0: unmodified safety elite; indices 1..2: evolving clones of top-2; rest: cross-world recombine!
        children = [_clone_colony(parents[0]), _clone_colony(parents[0])]
        if n_pop > 2:
            children.append(_clone_colony(parents[1]))
        ci = 0
        while len(children) < n_pop:
            ia, ib = rng.sample(parent_idxs, 2)
            pa, pb = pop[ia], pop[ib]
            ca = credits[ia] if (credits is not None and credits[ia] is not None) else torch.zeros(pa.n)
            cb = credits[ib] if (credits is not None and credits[ib] is not None) else torch.zeros(pb.n)
            ch = ProceduralColony.recombine([(pa, ca), (pb, cb)], seed=seed + 131 * ci + 7)
            ch.fast = pa.fast
            children.append(ch)
            ci += 1
        return children

    while len(children) < n_pop:
        a, b = rng.sample(parents, 2)
        c = _clone_colony(a)
        dev = c.dev
        if rng.random() < 0.5:
            take_layers = torch.tensor([rng.random() < 0.5 for _ in range(c.L)], device=dev)
            pick = take_layers[c.layer_w]
        else:
            pick = (torch.rand(c.n, generator=gen) < 0.5).to(dev)
        for name in ("species", "birth") + COORDS:
            v = getattr(c, name)
            v[pick] = getattr(b, name)[pick]

        c.birth = (c.birth + float(mut_std) * torch.randn(c.birth.shape, generator=gen).to(dev)).clamp(-1.0, 1.0)

        elig_l = list(range(1, c.L)) if c.L > 1 else [0]
        n_mut_l = rng.randint(1, min(3, len(elig_l)))
        deltas = [-1.2, -0.7, +1.0, +1.6, +2.0] if off_bias > 0 else [-1.4, -0.8, +0.9, +1.6]
        for li in rng.sample(elig_l, n_mut_l):
            m = (c.layer_w == li)
            if m.any():
                delta = rng.choice(deltas)
                c.birth[m] = (c.birth[m] + delta * c.u_off[None, :]).clamp(-1.0, 1.0)

        moves = (torch.rand(c.n, generator=gen) < 0.10).to(dev)
        if moves.any():
            donor = ProceduralColony(
                c.n, seed=rng.randrange(2 ** 31), L=c.L, D=c.D, H=c.H,
                last_layer=c.last, device=str(dev),
            )
            for name in COORDS:
                getattr(c, name)[moves] = getattr(donor, name)[moves]
        c.code.copy_(c.birth)
        c.refresh()
        children.append(c)
    return children


def hybrid_mode_a_lifetime_and_reproduce(
    col: ProceduralColony,
    host: ColonyHost,
    maps: nn.ModuleList,
    train_pool: Dict[str, Any],
    *,
    seed: int,
    life_steps: int = 3,
    batch_size: int = 4,
    t_cap: int = 256,
    lr: float = 0.08,
    w_patch_off: float = 0.35,
    w_layer_conc: float = 0.55,
    w_grey: float = 0.0,
    nll_margin: float = 0.30,
    poff_band_lo: float = 0.0,
    poff_band_hi: float = 1.0,
    w_band: float = 0.0,
    l0_cap: float = 1.0,
    w_l0_cap: float = 0.0,
    map_layers: Tuple[int, int] = (13, 27),
    do_reproduce: bool = True,
) -> Dict[str, Any]:
    """Run `life_steps` lightweight Mode-A `fwd+bwd` steps on `SmolLM2` for `col`:
      1. Adapts `col.code` directly from germline `col.birth` toward Qwen L13/L26 state alignment
         + low NLL + crisp per-neuron shutdown.
      2. Computes exact per-individual causal credit `-col.amp.grad` over ALL `N=4096` individuals!
      3. When `do_reproduce=True`, runs `col.reproduce(credit)` immediately. When `do_reproduce=False`
         (True Baldwin Life-Cycle), preserves the learned adult `col.code` so Mode-B evaluates the
         post-lifetime adult + online plasticity BEFORE Baldwin write-back (`birth <- 0.5*birth + 0.5*code`).
    """
    dev = col.dev
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    L_layers = len(host.layers)
    nmp = col.nmp
    Q = len(train_pool["seqs"])

    col.code = col.birth.detach().clone().requires_grad_(True)
    # Note: weight_decay=0.0 is critical! With N=4096 agents, per-agent loss gradient is ~1e-5,
    # so Adam L2 weight_decay=0.01 (~3e-3) drowns out the real gradient 300x and collapses code -> 0.
    opt = torch.optim.Adam([col.code], lr=lr, weight_decay=0.0)
    credit_acc = torch.zeros(col.n, device=dev, dtype=torch.float32)
    host.colony = col
    loss_last = 0.0
    cos_last = 0.0
    off_last = 0.0

    try:
        for st_i in range(max(1, life_steps)):
            idx_b = rng.sample(range(Q), min(batch_size, Q))
            seqs = [train_pool["seqs"][i][:t_cap] for i in idx_b]
            plens = [min(train_pool["plens"][i], len(s) - 2) for i, s in zip(idx_b, seqs)]
            B_loc, T_loc = len(seqs), max(map(len, seqs))
            ids = torch.full((B_loc, T_loc), SEOS, dtype=torch.long, device=dev)
            mk = torch.zeros(B_loc, T_loc, device=dev)
            on = torch.zeros(B_loc, T_loc, device=dev)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
                mk[j, :len(s)] = 1.0
                on[j, plens[j] - 1:len(s)] = 1.0

            col.amp = torch.ones(col.n, device=dev, requires_grad=True)
            col.begin(B_loc, T_loc, on=on, mask=mk)
            x = F.embedding(ids, host.m.model.embed_tokens.weight)
            pos = torch.arange(T_loc, device=dev)[None].expand(B_loc, T_loc)
            cau = torch.tril(torch.ones(T_loc, T_loc, dtype=torch.bool, device=dev))[None, None]
            h14 = h28 = None
            for l in range(L_layers):
                x = host._layer(l, x, pos, cau)
                if l == map_layers[0]:
                    h14 = x
                elif l == map_layers[1]:
                    h28 = x

            # 1) Qwen state alignment on alignment points within `t_cap`
            c_terms = []
            for j, gi in enumerate(idx_b):
                p_j = plens[j]
                L_j = len(seqs[j])
                at_raw = train_pool["tok_at"][gi]
                pts = [k for k, a in enumerate(at_raw) if (p_j + a) < L_j]
                if not pts:
                    continue
                pos_idx = torch.tensor([p_j + at_raw[k] for k in pts], device=dev, dtype=torch.long)
                tgt = train_pool["ref_states"][gi][pts].to(dev, dtype=torch.float32)  # (K, 2, 128)
                z0 = maps[0](h14[j, pos_idx].float())
                z1 = maps[1](h28[j, pos_idx].float())
                c_terms.append(0.5 * (F.cosine_similarity(z0, tgt[:, 0], dim=-1).mean()
                                      + F.cosine_similarity(z1, tgt[:, 1], dim=-1).mean()))
            cos_t = torch.stack(c_terms).mean() if c_terms else torch.zeros((), device=dev)

            # 2) NLL fidelity guard on answer tokens (prevents collapse!)
            h_fin = host._rms(x, host.m.model.norm.weight)
            W_lm = host.m.lm_head.weight
            ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
            n_tok = 0
            for j, gi in enumerate(idx_b):
                p_j = plens[j]
                L_j = len(seqs[j])
                if L_j - p_j < 2:
                    continue
                lg = F.linear(h_fin[j, p_j - 1:L_j - 1], W_lm).float()
                ce_sum = ce_sum + F.cross_entropy(lg, ids[j, p_j:L_j], reduction="sum")
                n_tok += (L_j - p_j)
            nll_t = ce_sum / float(max(1, n_tok))

            # 3) Differentiable switch-off + anti-grey binarization penalty `g * (1 - g)`!
            on_sum = on.sum().clamp_min(1.0)
            g_layers = []
            grey_layers = []
            for l in range(L_layers):
                if col.sensory_off:
                    if l in col.ctx["g_stat"]:
                        gm_l, gr_l = col.ctx["g_stat"][l]
                        g_layers.append(gm_l)
                        grey_layers.append(gr_l)
                    else:
                        g_layers.append(torch.ones((), device=dev, dtype=torch.float32) if col.blacklist else torch.zeros((), device=dev, dtype=torch.float32))
                        grey_layers.append(torch.zeros((), device=dev, dtype=torch.float32))
                elif col.pairs[l]:
                    o_l = torch.cat([col.ctx["off"][r][:, :, k] for r, k in col.pairs[l]], dim=2).float()
                    ids_l = torch.cat([col.span[r][0] + k for r, k in col.pairs[l]])
                    if col.neuron_off:
                        g_l = torch.zeros(B_loc, T_loc, col.H, device=dev, dtype=torch.float32).index_add(
                            2, col.neurons[ids_l].flatten(), o_l.flatten(2)
                        ).clamp(max=1.0)
                        if col.blacklist:
                            g_l = 1.0 - g_l
                    else:
                        g_l = torch.zeros(B_loc, T_loc, nmp, device=dev, dtype=torch.float32).index_add(
                            2, col.mlp_w[ids_l], o_l
                        ).clamp(max=1.0)
                    g_mean_l = (g_l.mean(dim=-1) * on).sum() / on_sum
                    grey_mean_l = ((g_l * (1.0 - g_l)).mean(dim=-1) * on).sum() / on_sum
                    g_layers.append(g_mean_l)
                    grey_layers.append(grey_mean_l)
                else:
                    g_layers.append(torch.ones((), device=dev, dtype=torch.float32) if col.blacklist else torch.zeros((), device=dev, dtype=torch.float32))
                    grey_layers.append(torch.zeros((), device=dev, dtype=torch.float32))
            g_vec = torch.stack(g_layers)
            patch_off_t = g_vec.mean()
            layer_conc_t = (g_vec * g_vec).mean()
            grey_t = torch.stack(grey_layers).mean()

            # Barrier-aligned differentiable loss: protect Qwen state alignment & NLL while keeping poff in band & L0 clean!
            nll_pen = F.relu(nll_t - float(nll_margin))
            band_pen = (
                float(w_band) * (F.relu(float(poff_band_lo) - patch_off_t) + 0.5 * F.relu(patch_off_t - float(poff_band_hi)))
                if float(w_band) > 0.0 else 0.0
            )
            l0_pen = float(w_l0_cap) * F.relu(g_vec[0] - float(l0_cap)) if float(w_l0_cap) > 0.0 else 0.0
            loss = (
                2.0 * (1.0 - cos_t)
                + 0.65 * nll_pen
                + 0.05 * nll_t
                - float(w_patch_off) * patch_off_t
                - float(w_layer_conc) * layer_conc_t
                + float(w_grey) * grey_t
                + band_pen
                + l0_pen
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            torch.nn.utils.clip_grad_norm_([col.code], 1.0)
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)
            loss_last = float(loss.item())
            cos_last = float(cos_t.item())
            off_last = float(patch_off_t.item())
            col.amp = None
            col.ctx = {}
    finally:
        host.colony = None
        col.amp = None
        col.ctx = {}

    # In True Baldwin mode (`do_reproduce=False`), preserve learned adult `col.code` for Mode-B evaluation!
    col.code = col.code.detach().clone().contiguous()
    col._cache.clear()
    col._buf = None
    life_delta = float((col.code.float() - col.birth.float()).norm(dim=-1).mean().item())
    if do_reproduce:
        col.reproduce(credit_acc, gen)
    torch.cuda.empty_cache()
    return dict(loss=round(loss_last, 4), cos=round(cos_last, 4), off=round(off_last, 4),
                life_delta=round(life_delta, 4), credit=credit_acc.detach().cpu())


# ---------------------------------------------------------------------------
# Dataset panels (strictly separated train / val / test + OOD openbook + GSM8K gold)
# ---------------------------------------------------------------------------

def _build_panel(
    rows: Sequence[Dict[str, Any]],
    states: Sequence[torch.Tensor],
    indices: Sequence[int],
    *,
    qtok: Any = None,
    gold_by_prompt: Optional[Dict[Tuple[int, ...], str]] = None,
) -> Dict[str, Any]:
    prompts, seqs, plens, tok_at, ref_states, domains, golds = [], [], [], [], [], [], []
    by_dom: Dict[str, List[int]] = {}
    for loc_i, idx in enumerate(indices):
        r = rows[idx]
        prompts.append(r["sp"])
        seqs.append(r["sp"] + r["tok"])
        plens.append(len(r["sp"]))
        tok_at.append(r["tok_at"])
        ref_states.append(states[idx])
        dom = str(r["domain"])
        domains.append(dom)
        by_dom.setdefault(dom, []).append(loc_i)
        gold = None
        if dom == "gsm":
            if gold_by_prompt is not None and tuple(r["qp"]) in gold_by_prompt:
                gold = gold_by_prompt[tuple(r["qp"])]
            elif qtok is not None:
                gold = math_prediction(qtok.decode(r["qa"], skip_special_tokens=True), "boxed", ended=True)
        golds.append(gold)

    other_idx = [0] * len(indices)
    for dom, idxs in by_dom.items():
        for k, loc_i in enumerate(idxs):
            other_idx[loc_i] = idxs[(k + 1) % len(idxs)] if len(idxs) > 1 else (loc_i + 1) % max(1, len(indices))

    return dict(
        indices=list(indices),
        prompts=prompts,
        seqs=seqs,
        plens=plens,
        tok_at=tok_at,
        ref_states=ref_states,
        other_idx=other_idx,
        domains=domains,
        golds=golds,
    )


def build_panels(
    smol_dir: Path = SMOL_DIR,
    *,
    seed: int = 103,
    domain_filter: str = "all",
    n_evo_gsm: int = 24,
    n_evo_sci: int = 12,
    n_evo_cs: int = 12,
    n_evo_folds: int = 1,
    n_val_gsm: int = 24,
    n_val_sci: int = 12,
    n_val_cs: int = 12,
    n_test_gsm: int = 48,
    n_test_sci: int = 16,
    n_test_cs: int = 16,
    n_test_ob: int = 16,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from colony_world.tools.conceptlm_solve import gold_answers
    from colony_world.tools.vector_fit import read

    rows = torch.load(smol_dir / "data.pt", map_location="cpu", weights_only=False)
    states = torch.load(smol_dir / "host_states.pt", map_location="cpu", weights_only=False)
    qtok = AutoTokenizer.from_pretrained("runs/.models/qwen15", local_files_only=True)

    # Map exact GSM8K ground-truth answers from traffic.json where available
    gold_by_prompt: Dict[Tuple[int, ...], str] = {}
    tr_path = Path("runs/spiral-graph/concept_lm_01/traffic.json")
    if tr_path.exists():
        golds_all = gold_answers()
        traffic = read(tr_path)["rows"]
        for t in traffic:
            gold_by_prompt[tuple(t["p"])] = golds_all[t["index"]]

    rng = random.Random(seed)

    def _pick(split: str, domain: str, k: int) -> List[int]:
        seen = set()
        cand = []
        for i, r in enumerate(rows):
            if r["split"] != split or r["domain"] != domain or states[i] is None:
                continue
            key = tuple(r["sp"])
            if key in seen:
                continue
            seen.add(key)
            cand.append(i)
        rng.shuffle(cand)
        return cand[:k]

    n_f = max(1, int(n_evo_folds))
    evo_folds: List[Dict[str, Any]] = []
    all_evo_idx: List[int] = []
    if domain_filter != "all":
        n_per_fold = n_evo_gsm + n_evo_sci + n_evo_cs
        evo_dom_all = _pick("train", domain_filter, n_per_fold * n_f)
        for f_i in range(n_f):
            f_idx = evo_dom_all[f_i * n_per_fold:(f_i + 1) * n_per_fold] if len(evo_dom_all) >= (f_i + 1) * n_per_fold else evo_dom_all[:n_per_fold]
            all_evo_idx.extend(f_idx)
            evo_folds.append(_build_panel(rows, states, f_idx, qtok=qtok, gold_by_prompt=gold_by_prompt))
        val_idx = _pick("val", domain_filter, n_val_gsm + n_val_sci + n_val_cs)
    else:
        evo_g_all = _pick("train", "gsm", n_evo_gsm * n_f)
        evo_s_all = _pick("train", "science", n_evo_sci * n_f)
        evo_c_all = _pick("train", "commonsense", n_evo_cs * n_f)
        for f_i in range(n_f):
            g_slice = evo_g_all[f_i * n_evo_gsm:(f_i + 1) * n_evo_gsm] if len(evo_g_all) >= (f_i + 1) * n_evo_gsm else evo_g_all[:n_evo_gsm]
            s_slice = evo_s_all[f_i * n_evo_sci:(f_i + 1) * n_evo_sci] if len(evo_s_all) >= (f_i + 1) * n_evo_sci else evo_s_all[:n_evo_sci]
            c_slice = evo_c_all[f_i * n_evo_cs:(f_i + 1) * n_evo_cs] if len(evo_c_all) >= (f_i + 1) * n_evo_cs else evo_c_all[:n_evo_cs]
            f_idx = g_slice + s_slice + c_slice
            all_evo_idx.extend(f_idx)
            evo_folds.append(_build_panel(rows, states, f_idx, qtok=qtok, gold_by_prompt=gold_by_prompt))
        val_idx = _pick("val", "gsm", n_val_gsm) + _pick("val", "science", n_val_sci) + _pick("val", "commonsense", n_val_cs)
    test_idx = (
        _pick("test", "gsm", n_test_gsm)
        + _pick("test", "science", n_test_sci)
        + _pick("test", "commonsense", n_test_cs)
        + _pick("test", "openbook", n_test_ob)
    )

    # Assert strict prompt disjointness across ALL EVO folds, VAL, TEST
    sp_evo = {tuple(rows[i]["sp"]) for i in all_evo_idx}
    sp_val = {tuple(rows[i]["sp"]) for i in val_idx}
    sp_test = {tuple(rows[i]["sp"]) for i in test_idx}
    assert not (sp_evo & sp_val) and not (sp_evo & sp_test) and not (sp_val & sp_test), "Prompt leakage across splits!"

    return dict(
        evo=evo_folds[0],
        evo_folds=evo_folds,
        evo_all=_build_panel(rows, states, list(dict.fromkeys(all_evo_idx)), qtok=qtok, gold_by_prompt=gold_by_prompt),
        val=_build_panel(rows, states, val_idx, qtok=qtok, gold_by_prompt=gold_by_prompt),
        test=_build_panel(rows, states, test_idx, qtok=qtok, gold_by_prompt=gold_by_prompt),
    )


# ---------------------------------------------------------------------------
# Run one arm (`mode_b` or `hybrid`) + final held-out test with matched controls
# ---------------------------------------------------------------------------

def run_evolution_arm(
    arm_name: str,
    host: ColonyHost,
    maps: nn.ModuleList,
    panels: Dict[str, Any],
    base_evo_folds: Sequence[Dict[str, Any]],
    base_val: Dict[str, Any],
    *,
    out_dir: Path,
    n_worlds: int = 10,
    n_agents: int = 4096,
    n_gens: int = 10,
    max_new: int = 256,
    beta: float = 0.06,
    seed: int = 101,
    hybrid_life_steps: int = 5,
    life_lr: float = 0.08,
    w_patch_off: float = 0.25,
    w_layer_conc: float = 0.45,
    w_hard_off: float = 0.0,
    w_grey: float = 0.0,
    sim_tol: float = 0.012,
    cb_tol: float = 0.010,
    nll_margin: float = 0.30,
    min_cand_layers: int = 2,
    max_cand_layers: int = 6,
    off_bias: float = 0.0,
    neuron_off: bool = False,
    blacklist: bool = False,
    sensory_off: bool = False,
    baldwin: bool = False,
    seed_germlines: Optional[Sequence[str]] = None,
    poff_band_lo: float = 0.0,
    poff_band_hi: float = 1.0,
    w_band: float = 0.0,
    l0_cap: float = 1.0,
    w_l0_cap: float = 0.0,
    island_gens: int = 0,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    assert arm_name in ("mode_b", "hybrid")
    t0 = time.time()
    L = len(host.layers)
    D = host.m.config.hidden_size
    H = host.m.config.intermediate_size
    evo_folds = panels.get("evo_folds") or [panels["evo"]]
    evo_credit_pool = panels.get("evo_all") or panels["evo"]
    baldwin_cycle = bool(sensory_off or baldwin)
    fit_kw = dict(
        w_patch_off=w_patch_off, w_layer_conc=w_layer_conc, w_hard_off=w_hard_off,
        sim_tol=sim_tol, cb_tol=cb_tol,
        poff_band_lo=poff_band_lo, poff_band_hi=poff_band_hi, w_band=w_band,
        l0_cap=l0_cap, w_l0_cap=w_l0_cap,
    )

    pop = _init_world_population(
        n_worlds, n_agents, L=L, D=D, H=H, seed=seed, beta=beta,
        min_cand_layers=min_cand_layers, max_cand_layers=max_cand_layers,
        neuron_off=neuron_off, blacklist=blacklist, sensory_off=sensory_off, device=str(host.dev),
    )
    world_origins: List[str] = ["fresh_random"] * n_worlds
    if seed_germlines:
        # Closed-loop Gen-1 -> Gen-2 tournament: half evolved lineages (exact + back-transplanted +
        # recombined + mutated/noisy) vs half fresh random founders!
        loaded_srcs: List[ProceduralColony] = []
        for sp_path in seed_germlines:
            sd_s = torch.load(sp_path, map_location="cpu", weights_only=False)
            c_s = ProceduralColony.from_state(sd_s, device="cpu")
            c_tr = ProceduralColony.transplant(
                c_s, L=L, D=D, H=H, n_agents=n_agents, seed=seed + 37 * len(loaded_srcs),
                mut_std=0.0, from_germline=True, device=str(host.dev),
            )
            c_tr.fast = True
            loaded_srcs.append(c_tr)
        n_evo_slots = max(1, n_worlds // 2)
        for slot in range(min(n_evo_slots, n_worlds)):
            if slot < len(loaded_srcs):
                pop[slot] = _clone_colony(loaded_srcs[slot])
                world_origins[slot] = f"evolved_src{slot}"
            elif len(loaded_srcs) >= 2 and slot == len(loaded_srcs):
                # Recombine Gen-1 SmolLM2 + Gen-1 Qwen back-transplanted germlines + noise!
                pa, pb = loaded_srcs[0], loaded_srcs[1]
                ch_r = ProceduralColony.recombine(
                    [(pa, torch.zeros(pa.n)), (pb, torch.zeros(pb.n))],
                    seed=seed + 9001 + slot,
                )
                g_m = torch.Generator().manual_seed(seed + 9101 + slot)
                with torch.no_grad():
                    ch_r.birth.copy_((ch_r.birth + 0.06 * torch.randn(ch_r.birth.shape, generator=g_m).to(ch_r.dev)).clamp(-1.0, 1.0))
                    ch_r.code.copy_(ch_r.birth)
                ch_r.fast = True
                ch_r.refresh()
                pop[slot] = ch_r
                world_origins[slot] = "evolved_recomb"
            else:
                src_k = loaded_srcs[slot % len(loaded_srcs)]
                ch_m = ProceduralColony.transplant(
                    src_k, L=L, D=D, H=H, n_agents=n_agents, seed=seed + 9201 + slot,
                    mut_std=0.10, from_germline=True, device=str(host.dev),
                )
                ch_m.fast = True
                pop[slot] = ch_m
                world_origins[slot] = f"evolved_mut{slot}"
        print(f"  [GEN-2 LINEAGE TOURNAMENT] World origins: {world_origins}", flush=True)
    best_col: Optional[ProceduralColony] = None
    best_val_fit = -1e18
    best_val_metrics: Optional[Dict[str, Any]] = None
    gen_logs: List[Dict[str, Any]] = []
    world_credits: List[Optional[torch.Tensor]] = [None] * n_worlds

    print(
        f"\n=== [{arm_name.upper()}] Starting N={n_agents}, W={n_worlds}, G={n_gens}, max_new={max_new}, "
        f"neuron_off={neuron_off}, sensory_off={sensory_off}, baldwin={baldwin_cycle}, blacklist={blacklist}, "
        f"folds={len(evo_folds)}, w_off=({w_patch_off},{w_layer_conc},hard={w_hard_off},grey={w_grey}), "
        f"life=({hybrid_life_steps}x lr={life_lr}), tol=({sim_tol},{cb_tol}) ===",
        flush=True,
    )
    for g in range(n_gens):
        tg = time.time()
        fold_i = g % len(evo_folds)
        cur_evo = evo_folds[fold_i]
        cur_base_evo = base_evo_folds[fold_i]
        life_deltas: List[float] = []
        if arm_name == "hybrid":
            # In neuron_off/sensory_off mode, index 0 is safety elite while index 1 (clone of #0) + children ALL keep evolving!
            start_i = 0 if g == 0 else (1 if (neuron_off or sensory_off) else 2)
            # Scale Mode-A push strength to match Mode-B total shutdown incentive `(w_patch_off + w_hard_off)`
            eff_w_off = float(w_patch_off) + float(w_hard_off)
            for wi in range(start_i, len(pop)):
                ls = hybrid_mode_a_lifetime_and_reproduce(
                    pop[wi], host, maps, evo_credit_pool,
                    seed=seed + 10000 * g + 97 * wi,
                    life_steps=hybrid_life_steps, batch_size=4, t_cap=256,
                    lr=float(life_lr),
                    w_patch_off=eff_w_off,
                    w_layer_conc=float(w_layer_conc),
                    w_grey=float(w_grey),
                    nll_margin=nll_margin,
                    poff_band_lo=poff_band_lo, poff_band_hi=poff_band_hi, w_band=w_band,
                    l0_cap=l0_cap, w_l0_cap=w_l0_cap,
                    do_reproduce=not baldwin_cycle,
                )
                world_credits[wi] = ls["credit"]
                life_deltas.append(float(ls.get("life_delta", 0.0)))

        # Evaluate ALL worlds on the rotating EVO fold in Mode B (post-lifetime adults when baldwin_cycle=True!)
        evo_metrics = []
        evo_fits = []
        for wi, col in enumerate(pop):
            m = evaluate_colony_mode_b(host, maps, cur_evo, colony=col, max_new=max_new, batch_size=48)
            f = compute_fitness(m, cur_base_evo, **fit_kw)
            evo_metrics.append(m)
            evo_fits.append(f)

        order = sorted(range(len(pop)), key=lambda i: -evo_fits[i])
        top_i = order[0]
        top_m = evo_metrics[top_i]

        # Validate top-2 on held-out GATE_VAL every 2 generations (and final gen) for strict rollback selection!
        val_rec = None
        if g == 0 or (g + 1) % 2 == 0 or g == n_gens - 1:
            for cand_i in order[:2]:
                vm = evaluate_colony_mode_b(host, maps, panels["val"], colony=pop[cand_i], tokenizer=tokenizer, max_new=max_new, batch_size=48)
                vm.pop("neuron_off_map", None)
                vf = compute_fitness(vm, base_val, **fit_kw)
                if vf > best_val_fit:
                    best_val_fit = vf
                    best_col = _clone_colony(pop[cand_i])
                    if baldwin_cycle:
                        # Write winning lifetime learning back into germline `birth` while keeping adult `code` for HELD_TEST!
                        with torch.no_grad():
                            alpha_h = best_col.cfg.inherit_alpha
                            best_col.birth.copy_(((1.0 - alpha_h) * best_col.birth + alpha_h * best_col.code).clamp(-1.0, 1.0))
                    best_val_metrics = dict(fit=round(vf, 5), **vm)
                if val_rec is None or vf > val_rec["fit"]:
                    val_rec = dict(fit=round(vf, 5), world_idx=cand_i, **vm)

        dt_g = time.time() - tg
        h80_all = [float(em.get("hard_off_80", 0.0)) for em in evo_metrics]
        top_col = pop[top_i]
        eta_mean = float((0.40 * torch.sigmoid(4.0 * (top_col.code.float() @ top_col.u_eta) - 1.5)).mean().item()) if sensory_off else 0.0
        mean_ld = (sum(life_deltas) / len(life_deltas)) if life_deltas else 0.0
        log_row = dict(
            gen=g + 1,
            fold=fold_i,
            seconds=round(dt_g, 1),
            top_evo_fit=round(evo_fits[top_i], 5),
            mean_evo_fit=round(sum(evo_fits) / len(evo_fits), 5),
            top_world_idx=int(top_i),
            top_origin=world_origins[top_i],
            pop_origins=list(world_origins),
            pop_fits=[round(x, 4) for x in evo_fits],
            pop_h80_min=round(min(h80_all), 4),
            pop_h80_max=round(max(h80_all), 4),
            top_evo_sim=top_m["sim_self"],
            top_evo_cb=top_m["cb_contrast"],
            top_evo_ended=top_m["ended_rate"],
            top_evo_poff=top_m["patch_off"],
            top_evo_h50=top_m.get("hard_off_50", 0.0),
            top_evo_h80=top_m.get("hard_off_80", 0.0),
            top_evo_grey=top_m.get("grey_frac", 0.0),
            top_evo_lconc=top_m["layer_off_conc"],
            top_evo_l50=top_m["layers_off_50"],
            top_evo_l80=top_m["layers_off_80"],
            eta_mean=round(eta_mean, 4),
            life_delta=round(mean_ld, 4),
            val_top=val_rec,
            best_val_fit=round(best_val_fit, 5),
        )
        gen_logs.append(log_row)
        v_s = f" | VAL fit={val_rec['fit']:+.4f} cb={val_rec['cb_contrast']:+.4f} poff={val_rec['patch_off']:.3f} h80={val_rec.get('hard_off_80',0):.3f}" if val_rec else ""
        b_s = f" eta={eta_mean:.3f} ld={mean_ld:.3f}" if sensory_off else ""
        print(
            f"  [{arm_name:6s} g{g+1:2d}/{n_gens} f{fold_i} w{top_i}({world_origins[top_i]})] EVO top_fit={evo_fits[top_i]:+.4f} (base={compute_fitness(cur_base_evo, cur_base_evo, **fit_kw):+.4f}) "
            f"sim={top_m['sim_self']:.4f} cb={top_m['cb_contrast']:+.4f} end={top_m['ended_rate']:.2f} "
            f"poff={top_m['patch_off']:.3f} h50={top_m.get('hard_off_50',0):.3f} h80={top_m.get('hard_off_80',0):.3f} grey={top_m.get('grey_frac',0):.3f} "
            f"[pop_h80={min(h80_all):.3f}..{max(h80_all):.3f}]{b_s}{v_s} ({dt_g:.1f}s)",
            flush=True,
        )

        # Next generation offspring: True Baldwin write-back (`birth <- 0.5*birth + 0.5*code_learned` + mitosis) AFTER Mode-B selection!
        if g < n_gens - 1:
            if arm_name == "hybrid" and baldwin_cycle:
                def _repro_island(idxs: List[int], target_k: int, salt: int) -> Tuple[List[ProceduralColony], List[str], List[Optional[torch.Tensor]]]:
                    ord_sub = sorted(idxs, key=lambda i: -evo_fits[i])
                    n_p = max(1, len(ord_sub) // 2)
                    p_germs, p_creds = [], []
                    for pi in ord_sub[:n_p]:
                        pg = _clone_colony(pop[pi])
                        with torch.no_grad():
                            ah = pg.cfg.inherit_alpha
                            pg.birth.copy_(((1.0 - ah) * pg.birth + ah * pg.code).clamp(-1.0, 1.0))
                            pg.code.copy_(pg.birth)
                        p_germs.append(pg)
                        p_creds.append(world_credits[pi] if world_credits[pi] is not None else torch.zeros(pg.n))
                    rng_i = random.Random(seed + 50000 + 313 * g + salt)
                    out_p: List[ProceduralColony] = [_clone_colony(pop[ord_sub[0]])]
                    out_o: List[str] = [world_origins[ord_sub[0]]]
                    out_c: List[Optional[torch.Tensor]] = [p_creds[0]]
                    for rk in range(min(2, len(p_germs))):
                        if len(out_p) >= target_k:
                            break
                        cm = _clone_colony(pop[ord_sub[rk]])
                        cm.reproduce(p_creds[rk], torch.Generator().manual_seed(seed + 70000 + 313 * g + 17 * rk + salt))
                        out_p.append(cm); out_o.append(world_origins[ord_sub[rk]]); out_c.append(None)
                    ci = 0
                    while len(out_p) < target_k:
                        if len(p_germs) >= 2:
                            ia, ib = rng_i.sample(range(len(p_germs)), 2)
                            ch = ProceduralColony.recombine([(p_germs[ia], p_creds[ia]), (p_germs[ib], p_creds[ib])], seed=seed + 50000 + 313 * g + 131 * ci + 7 + salt)
                            oa, ob = world_origins[ord_sub[ia]], world_origins[ord_sub[ib]]
                            o_tag = oa if oa == ob else ("evolved+rand" if ("fresh" in oa or "fresh" in ob) else "evolved_recomb")
                        else:
                            ch = _clone_colony(pop[ord_sub[0]])
                            ch.reproduce(p_creds[0], torch.Generator().manual_seed(seed + 80000 + 313 * g + 29 * ci + salt))
                            o_tag = world_origins[ord_sub[0]]
                        ch.fast = True
                        out_p.append(ch); out_o.append(o_tag); out_c.append(None)
                        ci += 1
                    return out_p, out_o, out_c

                if int(island_gens) > 0 and g < int(island_gens) and seed_germlines and n_worlds >= 4:
                    # Protected speciation islands: evolved half & fresh-random half evolve separately before merging!
                    half = n_worlds // 2
                    pA, oA, cA = _repro_island(list(range(0, half)), half, salt=11)
                    pB, oB, cB = _repro_island(list(range(half, n_worlds)), n_worlds - half, salt=97)
                    pop = pA + pB
                    world_origins = oA + oB
                    world_credits = cA + cB
                else:
                    pop, world_origins, world_credits = _repro_island(list(range(n_worlds)), n_worlds, salt=0)
            else:
                pop = mode_b_offspring(pop, order, seed=seed + 50000 + 313 * g, off_bias=off_bias, credits=world_credits)
                world_credits = [world_credits[order[0]], world_credits[order[1]]] + [None] * (n_worlds - 2)

    assert best_col is not None and best_val_metrics is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_col.state_dict(), out_dir / f"champ_{arm_name}.pt")
    report = dict(
        arm=arm_name,
        n_worlds=n_worlds,
        n_agents=n_agents,
        n_gens=n_gens,
        max_new=max_new,
        beta=beta,
        fit_kw=fit_kw,
        total_seconds=round(time.time() - t0, 1),
        best_val=best_val_metrics,
        generations=gen_logs,
    )
    (out_dir / f"report_{arm_name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return dict(champion=best_col, report=report)


def make_random_matched_off_mask(
    layer_off_profile: Sequence[float],
    nmp: int,
    seed: int,
    *,
    protect_l0: bool = False,
) -> torch.Tensor:
    """Create a static `(L, nmp)` silence mask with the EXACT same global mean silence rate,
    concentrated on randomly permuted layers (if `protect_l0=True`, keeps L0 intact and permutes `1..L-1`)."""
    rng = random.Random(seed)
    perm = list(layer_off_profile)
    if protect_l0 and len(perm) > 1:
        tail = perm[1:]
        rng.shuffle(tail)
        perm = [perm[0]] + tail
    else:
        rng.shuffle(perm)
    return torch.tensor(perm, dtype=torch.float32)[:, None].expand(len(perm), nmp).contiguous()


def make_random_neuron_within_layer_mask(neuron_off_map: torch.Tensor, seed: int) -> torch.Tensor:
    """Permute the EXACT learned per-neuron silence distribution randomly WITHIN each layer."""
    L, H = neuron_off_map.shape
    g = torch.Generator().manual_seed(int(seed))
    out = torch.empty_like(neuron_off_map)
    for l in range(L):
        out[l] = neuron_off_map[l, torch.randperm(H, generator=g)]
    return out


def make_random_neuron_global_no_l0_mask(neuron_off_map: torch.Tensor, seed: int) -> torch.Tensor:
    """Permute the EXACT learned per-neuron silence values across ALL layers 1..L-1 (keeping L0 fixed)."""
    L, H = neuron_off_map.shape
    g = torch.Generator().manual_seed(int(seed))
    out = neuron_off_map.clone()
    if L > 1:
        flat = out[1:].reshape(-1)
        out[1:] = flat[torch.randperm(flat.numel(), generator=g)].view(L - 1, H)
    return out


def _strip_json(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not isinstance(v, torch.Tensor)}


def run_experiment(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_kw = dict(
        w_patch_off=args.w_patch_off, w_layer_conc=args.w_layer_conc, w_hard_off=args.w_hard_off,
        sim_tol=args.sim_tol, cb_tol=args.cb_tol,
        poff_band_lo=args.poff_band_lo, poff_band_hi=args.poff_band_hi, w_band=args.w_band,
        l0_cap=args.l0_cap, w_l0_cap=args.w_l0_cap,
    )

    print(
        f"=== SmolLM2-135M Phase-1 Dream ES ({args.arm}) | N={args.n_agents}, W={args.n_worlds}, G={args.n_gens}, "
        f"neuron_off={args.neuron_off}, blacklist={args.blacklist}, domain={args.domain_filter}, "
        f"folds={args.evo_folds}, max_new={args.max_new}, test_max_new={args.test_max_new} ===",
        flush=True,
    )
    smol_dir = Path(args.smol_dir)
    panels = build_panels(smol_dir, seed=args.seed, domain_filter=args.domain_filter, n_evo_folds=args.evo_folds)
    print(
        f"Panels (strict disjoint prompts, dir={smol_dir}): EVO={len(panels['evo_all']['prompts'])} ({len(panels['evo_folds'])} folds x {len(panels['evo']['prompts'])}) "
        f"| VAL={len(panels['val']['prompts'])} | TEST={len(panels['test']['prompts'])} "
        f"(TEST domains={dict(Counter(panels['test']['domains']))})",
        flush=True,
    )

    smol_model_dir = Path(args.smol_model) if args.smol_model else (SMOL_DIR / "tok3_e3_model")
    maps_path = Path(args.maps_path) if args.maps_path else (smol_dir / "tok3_maps.pt")
    if not maps_path.exists():
        maps_path = SMOL_DIR / "tok3_maps.pt"
    tok = AutoTokenizer.from_pretrained(smol_model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(smol_model_dir, dtype=torch.bfloat16).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    maps = nn.ModuleList([nn.Linear(576, 128), nn.Linear(576, 128)]).to("cuda")
    maps.load_state_dict(torch.load(maps_path, map_location="cuda", weights_only=False))
    maps.eval()
    for p in maps.parameters():
        p.requires_grad_(False)

    host = ColonyHost(model, concept_layer=28)
    L, D, H = model.config.num_hidden_layers, model.config.hidden_size, model.config.intermediate_size
    nmp = H // 32

    # Baselines (no-colony) on every rotating EVO fold, VAL, and TEST
    base_evo_folds = [
        _strip_json(evaluate_colony_mode_b(host, maps, f_p, colony=None, tokenizer=tok, max_new=args.max_new))
        for f_p in panels["evo_folds"]
    ]
    base_val = _strip_json(evaluate_colony_mode_b(host, maps, panels["val"], colony=None, tokenizer=tok, max_new=args.max_new))
    base_test = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=None, tokenizer=tok, max_new=args.test_max_new))
    print(
        f"[BASE no-colony] EVO0: sim={base_evo_folds[0]['sim_self']:.4f} cb={base_evo_folds[0]['cb_contrast']:+.4f} end={base_evo_folds[0]['ended_rate']:.2f} "
        f"| VAL: sim={base_val['sim_self']:.4f} cb={base_val['cb_contrast']:+.4f} gsm={base_val['gsm_strict_ok']}/{base_val['gsm_strict_n']} "
        f"| TEST(max={args.test_max_new}): sim={base_test['sim_self']:.4f} cb={base_test['cb_contrast']:+.4f} end={base_test['ended_rate']:.2f} gsm={base_test['gsm_strict_ok']}/{base_test['gsm_strict_n']}",
        flush=True,
    )

    seed_germs = [x.strip() for x in args.seed_germlines.split(",") if x.strip()] if args.seed_germlines else None
    arms_to_run = ["mode_b", "hybrid"] if args.arm == "both" else [args.arm]
    arm_results: Dict[str, Any] = {}
    for arm in arms_to_run:
        res = run_evolution_arm(
            arm, host, maps, panels, base_evo_folds, base_val,
            out_dir=out_dir, n_worlds=args.n_worlds, n_agents=args.n_agents,
            n_gens=args.n_gens, max_new=args.max_new, beta=args.beta,
            seed=args.seed, hybrid_life_steps=args.life_steps, life_lr=args.life_lr,
            w_patch_off=args.w_patch_off, w_layer_conc=args.w_layer_conc,
            w_hard_off=args.w_hard_off, w_grey=args.w_grey,
            sim_tol=args.sim_tol, cb_tol=args.cb_tol, nll_margin=args.nll_margin,
            min_cand_layers=args.min_cand_layers, max_cand_layers=args.max_cand_layers,
            off_bias=args.off_bias, neuron_off=args.neuron_off or args.blacklist or args.sensory_off,
            blacklist=args.blacklist, sensory_off=args.sensory_off, baldwin=args.baldwin,
            seed_germlines=seed_germs,
            poff_band_lo=args.poff_band_lo, poff_band_hi=args.poff_band_hi, w_band=args.w_band,
            l0_cap=args.l0_cap, w_l0_cap=args.w_l0_cap, island_gens=args.island_gens,
            tokenizer=tok,
        )
        arm_results[arm] = res
        gc.collect(); torch.cuda.empty_cache()

    champs: Dict[str, ProceduralColony] = {}
    for arm in ("mode_b", "hybrid"):
        if arm in arm_results:
            champs[arm] = arm_results[arm]["champion"]
        elif (out_dir / f"champ_{arm}.pt").exists():
            champs[arm] = ProceduralColony.from_state(torch.load(out_dir / f"champ_{arm}.pt", map_location="cpu", weights_only=False), device="cuda")

    # Held-out TEST evaluation + surgical neuron-level & ablation controls!
    print(f"\n=== HELD-OUT TEST EVALUATION (96 Qs, max_new={args.test_max_new}, incl. OOD OpenBookQA + strict GSM8K) ===", flush=True)
    rand_col = ProceduralColony(
        args.n_agents, seed=9001, L=L, D=D, H=H, last_layer=L - 1,
        n_species=64, bridge_frac=0.4, beta=args.beta, basis_seed=42,
        neuron_off=args.neuron_off or args.blacklist or args.sensory_off,
        blacklist=args.blacklist, sensory_off=args.sensory_off, device="cuda",
    )
    rand_col.fast = True

    test_table: Dict[str, Any] = {}
    test_table["no_colony"] = dict(fit=round(compute_fitness(base_test, base_test, **fit_kw), 5), **base_test)
    m_rand = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=rand_col, tokenizer=tok, max_new=args.test_max_new))
    test_table["random_colony"] = dict(fit=round(compute_fitness(m_rand, base_test, **fit_kw), 5), **m_rand)

    def _avg_ctrl(runs: List[Dict[str, Any]], ref_m: Dict[str, Any]) -> Dict[str, Any]:
        n_r = float(len(runs))
        return dict(
            n=runs[0]["n"],
            fit=round(sum(x["fit"] for x in runs) / n_r, 5),
            sim_self=round(sum(x["sim_self"] for x in runs) / n_r, 5),
            cb_contrast=round(sum(x["cb_contrast"] for x in runs) / n_r, 5),
            ended_rate=round(sum(x["ended_rate"] for x in runs) / n_r, 4),
            rep4=round(sum(x["rep4"] for x in runs) / n_r, 4),
            patch_off=round(sum(x["patch_off"] for x in runs) / n_r, 4),
            hard_off_50=round(sum(x.get("hard_off_50", 0.0) for x in runs) / n_r, 4),
            hard_off_80=round(sum(x.get("hard_off_80", 0.0) for x in runs) / n_r, 4),
            grey_frac=round(sum(x.get("grey_frac", 0.0) for x in runs) / n_r, 4),
            layer_off_conc=round(sum(x["layer_off_conc"] for x in runs) / n_r, 4),
            layers_off_50=ref_m["layers_off_50"],
            layers_off_80=ref_m["layers_off_80"],
            gsm_strict_ok=round(sum(x["gsm_strict_ok"] for x in runs) / n_r, 2),
            gsm_strict_n=runs[0]["gsm_strict_n"],
            seeds=runs,
        )

    for arm, ch in champs.items():
        m_ch_raw = evaluate_colony_mode_b(host, maps, panels["test"], colony=ch, tokenizer=tok, max_new=args.test_max_new)
        nmap = m_ch_raw.pop("neuron_off_map", None)
        test_table[arm] = dict(fit=round(compute_fitness(m_ch_raw, base_test, **fit_kw), 5), **m_ch_raw)

        if nmap is not None:
            torch.save(nmap, out_dir / f"champ_{arm}_neuron_off_map.pt")
            # Control 1: exact learned off-only (beta=0 -> isolates whether writes help or hurt!)
            ch_off_only = _clone_colony(ch)
            ch_off_only.beta = 0.0
            m_oo = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=ch_off_only, tokenizer=tok, max_new=args.test_max_new))
            test_table[f"{arm}_off_only"] = dict(fit=round(compute_fitness(m_oo, base_test, **fit_kw), 5), **m_oo)

            # Control 2: HARD BINARY 0/1 mask (`nmap >= 0.50`) — zero grey attenuation!
            bin_mask = (nmap >= 0.50).float()
            torch.save(bin_mask, out_dir / f"champ_{arm}_hard_bin_mask.pt")
            m_hb = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=None, static_patch_off=bin_mask, tokenizer=tok, max_new=args.test_max_new))
            test_table[f"{arm}_hard_bin"] = dict(fit=round(compute_fitness(m_hb, base_test, **fit_kw), 5), **m_hb)

            # Control 2b (strict all-token check): apply exact binary 0/1 mask to BOTH prompt AND answer tokens!
            m_hb_all = _strip_json(evaluate_colony_mode_b(
                host, maps, panels["test"], colony=None, static_patch_off=bin_mask,
                static_apply_prompt=True, tokenizer=tok, max_new=args.test_max_new,
            ))
            test_table[f"{arm}_hard_bin_alltok"] = dict(fit=round(compute_fitness(m_hb_all, base_test, **fit_kw), 5), **m_hb_all)

            # Control 3: exact binary 0/1 mask randomly permuted WITHIN each layer (5 seeds!)
            rw_runs = []
            for rs in (701, 702, 703, 704, 705):
                rm = make_random_neuron_within_layer_mask(bin_mask, seed=rs)
                mr = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=None, static_patch_off=rm, tokenizer=tok, max_new=args.test_max_new))
                mr["fit"] = round(compute_fitness(mr, base_test, **fit_kw), 5)
                rw_runs.append(mr)
            test_table[f"rand_bin_withinL_{arm}"] = _avg_ctrl(rw_runs, m_hb)

            # Control 4: exact binary 0/1 mask permuted globally across layers 1..L-1 (5 seeds, L0 protected!)
            rg_runs = []
            for rs in (801, 802, 803, 804, 805):
                rm = make_random_neuron_global_no_l0_mask(bin_mask, seed=rs)
                mr = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=None, static_patch_off=rm, tokenizer=tok, max_new=args.test_max_new))
                mr["fit"] = round(compute_fitness(mr, base_test, **fit_kw), 5)
                rg_runs.append(mr)
            test_table[f"rand_bin_global_noL0_{arm}"] = _avg_ctrl(rg_runs, m_hb)
        else:
            rand_off_runs = []
            for rs in (701, 702, 703, 704, 705):
                rmask = make_random_matched_off_mask(m_ch_raw["layer_off_profile"], nmp, seed=rs, protect_l0=True)
                mr = _strip_json(evaluate_colony_mode_b(host, maps, panels["test"], colony=None, static_patch_off=rmask, tokenizer=tok, max_new=args.test_max_new))
                mr["fit"] = round(compute_fitness(mr, base_test, **fit_kw), 5)
                rand_off_runs.append(mr)
            test_table[f"rand_matched_noL0_{arm}"] = _avg_ctrl(rand_off_runs, m_ch_raw)

    for k, v in test_table.items():
        print(
            f"  [TEST {k:30s}] fit={v['fit']:+.4f} sim={v['sim_self']:.4f} cb={v['cb_contrast']:+.4f} "
            f"end={v['ended_rate']:.2f} rep={v['rep4']:.3f} poff={v['patch_off']:.3f} "
            f"h50={v.get('hard_off_50',0):.3f} h80={v.get('hard_off_80',0):.3f} grey={v.get('grey_frac',0):.3f} "
            f"gsm={v['gsm_strict_ok']}/{v['gsm_strict_n']}",
            flush=True,
        )

    summary = dict(
        config=vars(args),
        base_evo_folds=base_evo_folds,
        base_val=base_val,
        test_comparison=test_table,
        total_seconds=round(time.time() - t_all, 1),
    )
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'comparison_summary.json'} in {summary['total_seconds']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="both", choices=["both", "mode_b", "hybrid"])
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--n-agents", type=int, default=4096)
    ap.add_argument("--n-worlds", type=int, default=10)
    ap.add_argument("--n-gens", type=int, default=8)
    ap.add_argument("--evo-folds", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--test-max-new", type=int, default=256)
    ap.add_argument("--beta", type=float, default=0.06)
    ap.add_argument("--life-steps", type=int, default=3)
    ap.add_argument("--life-lr", type=float, default=0.08)
    ap.add_argument("--w-patch-off", type=float, default=0.25)
    ap.add_argument("--w-layer-conc", type=float, default=0.45)
    ap.add_argument("--w-hard-off", type=float, default=0.0)
    ap.add_argument("--w-grey", type=float, default=0.0)
    ap.add_argument("--sim-tol", type=float, default=0.012)
    ap.add_argument("--cb-tol", type=float, default=0.010)
    ap.add_argument("--nll-margin", type=float, default=0.30)
    ap.add_argument("--min-cand-layers", type=int, default=2)
    ap.add_argument("--max-cand-layers", type=int, default=6)
    ap.add_argument("--off-bias", type=float, default=0.0)
    ap.add_argument("--neuron-off", action="store_true")
    ap.add_argument("--blacklist", action="store_true")
    ap.add_argument("--sensory-off", action="store_true")
    ap.add_argument("--baldwin", action="store_true")
    ap.add_argument("--smol-dir", default=str(SMOL_DIR))
    ap.add_argument("--smol-model", default="")
    ap.add_argument("--maps-path", default="")
    ap.add_argument("--seed-germlines", default="")
    ap.add_argument("--poff-band-lo", type=float, default=0.0)
    ap.add_argument("--poff-band-hi", type=float, default=1.0)
    ap.add_argument("--w-band", type=float, default=0.0)
    ap.add_argument("--l0-cap", type=float, default=1.0)
    ap.add_argument("--w-l0-cap", type=float, default=0.0)
    ap.add_argument("--island-gens", type=int, default=0)
    ap.add_argument("--domain-filter", default="all", choices=["all", "gsm", "science", "commonsense"])
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
