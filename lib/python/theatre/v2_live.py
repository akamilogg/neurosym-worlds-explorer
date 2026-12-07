"""Quirófano V2 — Open-brain live surgical theatre for 24-layer connected V2 colonies (ColonyNet).

Launch on GPU with any trained V2 colony checkpoint & pool:
    python -m theatre.v2_live --colony runs/v2-onpolicy-lin-sc00/colony.pt \
        --pool runs/v2-onpolicy-lin-pool/onpolicy_pool.pt --world 7 --port 8768

Then open http://127.0.0.1:8768/ to operate live on the colony:
  - Instant A/B/C counterfactual generation: Host only vs Intact Colony vs Operated Colony.
  - Spatial & layer lesions (silence actuators, silence bus emissions, or both; species silencing).
  - Bus surgery: cut individual channels c0..c7 or inject artificial signal pulses across layers.
  - Physical transplant: move parasites from a layer or spatial region into another layer.
  - Artificial host stimulus: inject activation pulses into Qwen's down_proj input and watch
    both the colony's live reaction (gate/bus delta) and the generated text change in real time.
  - Every task and surgical action is logged reproducibly to runs/theatre-v2/<timestamp>/session.jsonl.
"""
import argparse
import copy
import http.server
import json
import math
import os
import random
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, os.path.join(root, "lib", "python"))

from colony_world.colony_net import ColonyNet  # noqa: E402
from colony_world.tools.colony_sleep import _start_of, load_full_host  # noqa: E402
from colony_world.tools.onpolicy_sleep import (  # noqa: E402
    DEFAULT_COT_SUFFIX,
    apply_reasoning_prompt,
    extract_final_answer,
)
from parasite_world.tasks import make  # noqa: E402
from theatre.layout import positions, ring  # noqa: E402

STATIC = Path(__file__).parent / "static"


def default_surgery():
    return dict(
        f_scale=1.0,
        mode="live",                 # "live" | "cut"
        silence_act_layers=[],       # list[int]
        silence_emit_layers=[],      # list[int]
        silence_species=[],          # list[int]
        lesion_circles=[],           # list[{id, x, y, r, mode: 'both'|'act'|'emit'}]
        cut_channels=[],             # list[int]
        bus_stimuli=[],              # list[{id, channel, from_layer, to_layer, value}]
        host_stimuli=[],             # list[{id, layer, x, y, r, strength}] (r<=0 -> whole layer)
        transplants=[],              # list[{id, src_layer, dst_layer, x, y, r, frac}]
    )


class SurgicalColonyHook:
    """Single-pass 24-layer V2 colony hook with real-time surgical interventions and telemetry.

    Supports:
      - Exact intact execution matching `SinglePassColonyHook` (live x_l, causal PCA-8 z_l, 2-hop bus, step_decay).
      - Layer/spatial/species lesions (act, emit, or both).
      - Channel cuts & artificial bus signal injections.
      - Artificial host stimuli injected into down_proj input h_l BEFORE the colony perceives it!
      - Per-token telemetry capture (24L write norms, 24L×8C bus states, causal edges, and per-parasite
        live activity for rendering every individual parasite on the 24-ring map).
    """

    def __init__(self, model, colony: ColonyNet, world_j: int, mu_x, sd_x, beta: float,
                 node_pos_xy, layers=None, pca_bases=None, surgery=None):
        self.model = model
        self.colony = colony
        self.world_j = int(world_j)
        self.dev = colony.dev
        self.L = colony.L
        self.H = colony.H
        self.C = colony.C
        self.Kg = colony.Kg if (pca_bases is not None and colony.Kg > 0) else 0
        self.beta = float(beta)
        self.layers = list(range(self.L)) if layers is None else list(layers)
        self.mu_x = mu_x.float().to(self.dev).view(self.L, self.H)
        self.sd_x = sd_x.float().to(self.dev).view(self.L, self.H).clamp_min(1e-6)
        self.node_pos = node_pos_xy.float().cpu()  # (L*H, 2)
        self.pca_bases = None
        if self.Kg > 0:
            self.pca_bases = [
                dict(
                    mu=pca_bases[i]["mu"].float().to(self.dev),
                    B=pca_bases[i]["B"].float().to(self.dev),
                    sd=pca_bases[i]["sd"].float().to(self.dev).clamp_min(1e-6),
                )
                for i in range(self.L)
            ]

        self.surgery = default_surgery()
        if surgery:
            self.surgery.update(copy.deepcopy(surgery))

        # Precompute intact base parasite arrays for world_j (fast reset/transplant!)
        s = slice(self.world_j * colony.N, (self.world_j + 1) * colony.N)
        al = colony.alive[s]
        idx = torch.arange(self.world_j * colony.N, (self.world_j + 1) * colony.N, device=self.dev)[al]
        self.base_idx = idx
        self.base_node = colony.node[idx].clone()
        self.base_spc = colony.spc[idx].clone()
        self.base_E = colony.E[idx].clone()
        self.base_age = colony.age[idx].clone()
        We = colony._effective_weights(self.base_spc, colony.code[idx])  # (n, p_out, p_in)
        self.base_We = We.detach().clone()
        self.n_total = max(len(idx), 1)
        self.per_l_avg = max(self.n_total / float(self.L), 1.0)
        self.pre_global = 1.0 / math.sqrt(self.per_l_avg)

        self.start = 0
        self.armed = False
        self.record_telemetry = False
        self._bus_sum = None
        self._bus_cnt = None
        self._prev_s_in = [None] * self.L
        self._layer_z = [None] * self.L
        self._cur_step_data = None
        self.steps_telemetry = []
        self.handles = []

        self._rebuild_surgical_tables()

        for i, li in enumerate(self.layers):
            if self.Kg > 0:
                def z_hook(module, inputs, i=i):
                    if not self.armed:
                        return None
                    h_in = inputs[0].float()
                    b = self.pca_bases[i]
                    self._layer_z[i] = (((h_in - b["mu"]) @ b["B"]) / b["sd"]).clamp(-3.0, 3.0)
                    return None
                self.handles.append(model.model.layers[li].register_forward_pre_hook(z_hook))

            def hook(module, inputs, i=i):
                if not self.armed:
                    return None
                return self._layer_forward(i, inputs[0])
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def set_surgery(self, surgery_dict):
        self.surgery = default_surgery()
        if surgery_dict:
            self.surgery.update(copy.deepcopy(surgery_dict))
        self._rebuild_surgical_tables()

    def _rebuild_surgical_tables(self):
        """Apply transplants, lesions, species silencing, and host stimulus masks into fast per-layer GPU dicts."""
        sg = self.surgery
        nd = self.base_node.clone()
        transplanted_mask = torch.zeros(len(nd), dtype=torch.bool, device=self.dev)

        # 1. Physical transplants (move parasites between layers or from a circle to a destination layer!)
        rng = random.Random(2026)
        for tr in sg.get("transplants", []):
            dst_l = max(0, min(self.L - 1, int(tr.get("dst_layer", 0))))
            frac = max(0.0, min(1.0, float(tr.get("frac", 1.0))))
            cur_lay = nd // self.H
            if tr.get("r", 0) and float(tr["r"]) > 0:
                pos_cur = self.node_pos[nd.cpu()]
                dx = pos_cur[:, 0] - float(tr["x"])
                dy = pos_cur[:, 1] - float(tr["y"])
                sel = ((dx * dx + dy * dy) <= float(tr["r"]) ** 2).to(self.dev)
            else:
                src_l = int(tr.get("src_layer", 0))
                sel = (cur_lay == src_l)
            sel_ix = sel.nonzero().squeeze(1).tolist()
            if sel_ix:
                k_mv = max(1, int(round(len(sel_ix) * frac)))
                chosen = sel_ix[:k_mv] if k_mv >= len(sel_ix) else rng.sample(sel_ix, k_mv)
                # Map to neurons in dst_l (preserving relative angle/neuron index modulo H)
                for ci in chosen:
                    neu_i = int(nd[ci]) % self.H
                    nd[ci] = dst_l * self.H + neu_i
                    transplanted_mask[ci] = True

        self.cur_node = nd
        self.cur_transplanted = transplanted_mask
        lay = nd // self.H
        neu = nd % self.H
        pos_xy = self.node_pos[nd.cpu()]  # (n, 2) CPU

        # Recompute static features using CURRENT layer (so moved parasites know their new layer!)
        f_stat = torch.stack([
            torch.ones(len(nd), device=self.dev),
            self.base_E / self.colony.cfg.threshold,
            self.base_age / 50.0,
            lay.float() / float(self.L),
        ], dim=1)
        o_stat = torch.einsum("nop,np->no", self.base_We[:, :, :4], f_stat)
        wx = self.base_We[:, :, 4]
        wz = self.base_We[:, :, 5:5 + self.Kg] if self.Kg > 0 else None

        # 2. Compute per-parasite act/emit lesion masks
        act_off = torch.zeros(len(nd), dtype=torch.bool, device=self.dev)
        emit_off = torch.zeros(len(nd), dtype=torch.bool, device=self.dev)
        for l_i in sg.get("silence_act_layers", []):
            act_off |= (lay == int(l_i))
        for l_i in sg.get("silence_emit_layers", []):
            emit_off |= (lay == int(l_i))
        for sp_i in sg.get("silence_species", []):
            m_sp = (self.base_spc == int(sp_i))
            act_off |= m_sp
            emit_off |= m_sp
        for circ in sg.get("lesion_circles", []):
            r = float(circ.get("r", 0.08))
            dx = pos_xy[:, 0] - float(circ.get("x", 0.0))
            dy = pos_xy[:, 1] - float(circ.get("y", 0.0))
            inside = ((dx * dx + dy * dy) <= r * r).to(self.dev)
            mode = circ.get("mode", "both")
            if mode in ("both", "act"):
                act_off |= inside
            if mode in ("both", "emit"):
                emit_off |= inside

        self.cur_act_off = act_off
        self.cur_emit_off = emit_off

        # 3. Precompute per-layer host stimulus vectors (L, H)
        self.host_stim_by_layer = {}
        for hs_item in sg.get("host_stimuli", []):
            li = max(0, min(self.L - 1, int(hs_item.get("layer", 0))))
            strength = float(hs_item.get("strength", 0.0))
            if abs(strength) < 1e-6:
                continue
            r_rad = float(hs_item.get("r", 0.0))
            vec = self.host_stim_by_layer.get(li, torch.zeros(self.H, device=self.dev))
            if r_rad > 0.0:
                l_pos = self.node_pos[li * self.H:(li + 1) * self.H]
                dx = l_pos[:, 0] - float(hs_item.get("x", 0.0))
                dy = l_pos[:, 1] - float(hs_item.get("y", 0.0))
                w_m = ((dx * dx + dy * dy) <= r_rad * r_rad).float().to(self.dev)
                if w_m.sum() > 0:
                    vec = vec + strength * (w_m / w_m.norm().clamp_min(1e-6))
            else:
                vec = vec + (strength / math.sqrt(self.H)) * torch.ones(self.H, device=self.dev)
            self.host_stim_by_layer[li] = vec

        # 4. Precompute channel cut mask (C,) and per-layer bus stimulus (L, C)
        self.ch_mask = torch.ones(self.C, device=self.dev)
        for ci in sg.get("cut_channels", []):
            if 0 <= int(ci) < self.C:
                self.ch_mask[int(ci)] = 0.0
        self.bus_stim_lc = torch.zeros(self.L, self.C, device=self.dev)
        for bs in sg.get("bus_stimuli", []):
            ci = int(bs.get("channel", 0))
            if 0 <= ci < self.C:
                l0 = max(0, min(self.L - 1, int(bs.get("from_layer", 0))))
                l1 = max(l0, min(self.L - 1, int(bs.get("to_layer", self.L - 1))))
                self.bus_stim_lc[l0:l1 + 1, ci] += float(bs.get("value", 0.0))

        # 5. Build per-layer parasite tables
        self.by_layer = {}
        for l_i in range(self.L):
            m = (lay == l_i)
            if not bool(m.any()):
                self.by_layer[l_i] = None
                continue
            alpha = torch.tanh(o_stat[m, 0])
            p_emit = torch.sigmoid(o_stat[m, 2])
            alpha = torch.where(act_off[m], torch.zeros_like(alpha), alpha)
            p_emit = torch.where(emit_off[m], torch.zeros_like(p_emit), p_emit)
            self.by_layer[l_i] = dict(
                p_idx=m.nonzero().squeeze(1),  # index into 0..n_total-1 for telemetry!
                neu=neu[m],
                alpha=alpha,
                gamma0=o_stat[m, 1] + self.colony.cfg.gate_bias,
                wx_g=wx[m, 1],
                wz_g=(wz[m, 1] if wz is not None else None),
                p_emit=p_emit,
                u_read=o_stat[m, 4:4 + self.C],
                e0=o_stat[m, 4 + self.C:4 + 2 * self.C],
                wx_e=wx[m, 4 + self.C:4 + 2 * self.C],
                wz_e=(wz[m, 4 + self.C:4 + 2 * self.C] if wz is not None else None),
                relay=torch.tanh(o_stat[m, 4 + 2 * self.C:4 + 3 * self.C]),
            )

    def _layer_forward(self, l_i, x):
        # x: (B, T, H) -> B == 1 in live single-prompt surgery
        B, T, H = x.shape
        if l_i == 0:
            self._bus_sum = torch.zeros(B, T, self.C, device=x.device, dtype=torch.float32)
            self._bus_cnt = torch.zeros(1, device=x.device, dtype=torch.float32)
            if T > 1:
                self._prev_s_in = [None] * self.L
                self._td_state = None
            if self.record_telemetry:
                self._cur_step_data = dict(
                    bus=torch.zeros(self.L, self.C),
                    act_norm=torch.zeros(self.L),
                    emit_norm=torch.zeros(self.L),
                    p_act=torch.zeros(self.n_total),
                    p_gate=torch.zeros(self.n_total),
                    p_emit=torch.zeros(self.n_total),
                    p_bdep=torch.zeros(self.n_total),
                    E_lc=torch.zeros(self.L, self.C),
                    U_lc=torch.zeros(self.L, self.C),
                    denom=torch.ones(self.L),
                )

        # Optional artificial HOST stimulus injected into down_proj input BEFORE colony perception!
        x_in = x
        if l_i in self.host_stim_by_layer:
            stim_vec = self.host_stim_by_layer[l_i]
            h0 = x.float()
            scale_h = self.beta * h0.norm(dim=2, keepdim=True)
            if T == 1 or self.start == 0:
                x_in = x + (scale_h * stim_vec[None, None, :]).to(x.dtype)
            elif self.start < T:
                x_in = x.clone()
                x_in[:, self.start:] = x_in[:, self.start:] + (scale_h[:, self.start:] * stim_vec[None, None, :]).to(x.dtype)

        spec = self.by_layer[l_i]
        h = x_in.float()

        # 1. Incoming causal bus + channel mask + artificial bus stimulus + temporal step_decay
        cut_all = (self.surgery.get("mode", "live") == "cut") or (self.colony.cfg.channel_mode == "cut")
        denom_l = (self._bus_cnt + 1.0).sqrt()
        s_in = torch.zeros_like(self._bus_sum) if cut_all else (self._bus_sum / denom_l)
        s_in = s_in * self.ch_mask[None, None, :]
        # Artificial bus stimulus applies even if a layer had quiet natural emissions!
        stim_bus = self.bus_stim_lc[l_i]
        if float(stim_bus.abs().sum()) > 0.0:
            s_in = s_in + stim_bus[None, None, :]

        rho = self.colony.cfg.step_decay
        top_down = bool(getattr(self.colony.cfg, "top_down", False))
        if rho > 0.0 and not cut_all:
            if top_down:
                if T == 1 and getattr(self, "_td_state", None) is not None and self._td_state.shape[0] == B:
                    s_in = s_in + self._td_state
            else:
                if T == 1 and self._prev_s_in[l_i] is not None and self._prev_s_in[l_i].shape[0] == B:
                    s_in = rho * self._prev_s_in[l_i] + s_in
                self._prev_s_in[l_i] = s_in[:, -1:, :].detach()

        if self.record_telemetry:
            self._cur_step_data["bus"][l_i] = s_in[0, -1].detach().cpu()
            self._cur_step_data["denom"][l_i] = float(denom_l.item())

        if spec is None:
            if l_i == self.L - 1 and top_down and rho > 0.0 and not cut_all:
                s_end_last = (self._bus_sum[:, -1:, :] / (self._bus_cnt + 1.0).sqrt()).detach()
                if T == 1 and getattr(self, "_td_state", None) is not None and self._td_state.shape[0] == B:
                    self._td_state = rho * (self._td_state + s_end_last)
                else:
                    self._td_state = rho * s_end_last
            if l_i == self.L - 1 and self.record_telemetry:
                self.steps_telemetry.append(self._cur_step_data)
            return (x_in,) if x_in is not x else None

        neu = spec["neu"]
        x_l = ((h[:, :, neu] - self.mu_x[l_i, neu]) / self.sd_x[l_i, neu]).clamp(-3.0, 3.0)
        z_l = self._layer_z[l_i] if self.Kg > 0 else None

        # 2. Actuator modulation
        bus_dot = torch.einsum("btc,nc->btn", s_in, spec["u_read"])
        gamma_loc = spec["gamma0"][None, None, :] + spec["wx_g"][None, None, :] * x_l
        if z_l is not None and spec["wz_g"] is not None:
            gamma_loc = gamma_loc + torch.einsum("btd,nd->btn", z_l, spec["wz_g"])
        gate = torch.sigmoid(gamma_loc + bus_dot)
        a = spec["alpha"][None, None, :] * gate  # (B, T, n_l)

        # 3. Publish layer-l emissions into running causal bus
        e_base = spec["e0"][None, None, :, :] + x_l.unsqueeze(-1) * spec["wx_e"][None, None, :, :]
        if z_l is not None and spec["wz_e"] is not None:
            e_base = e_base + torch.einsum("btd,ncd->btnc", z_l, spec["wz_e"])
        if self.colony.cfg.n_hops >= 2 and not cut_all:
            e_vec = torch.tanh(e_base + spec["relay"][None, None, :, :] * (x_l.unsqueeze(-1) * s_in.unsqueeze(2) + s_in.unsqueeze(2)))
        else:
            e_vec = torch.tanh(e_base)
        if not cut_all:
            emit_sum = torch.einsum("btnc,n->btc", e_vec, spec["p_emit"])
            self._bus_sum = self._bus_sum + emit_sum
            self._bus_cnt = self._bus_cnt + spec["p_emit"].sum()
        else:
            emit_sum = torch.zeros(B, T, self.C, device=x.device)

        # 4. Scatter layer write with density-preserving scaling + layer cap
        D_l = torch.zeros(B, T, H, device=x.device, dtype=torch.float32)
        D_l.index_add_(2, neu, a * self.pre_global)
        nrm_l = D_l.norm(dim=2, keepdim=True)
        cap = self.colony.cfg.layer_cap
        D_l = D_l * torch.where(nrm_l > cap, cap / nrm_l.clamp_min(1e-12), torch.ones_like(nrm_l))

        f_scale = float(self.surgery.get("f_scale", 1.0))
        if self.record_telemetry:
            p_ix = spec["p_idx"].cpu()
            a_last = (a[0, -1] * f_scale).detach().cpu()
            g_last = gate[0, -1].detach().cpu()
            em_last = (spec["p_emit"] * e_vec[0, -1].norm(dim=1)).detach().cpu()
            bd_last = (bus_dot[0, -1].abs() / (bus_dot[0, -1].abs() + gamma_loc[0, -1].abs() + 1.0)).detach().cpu()
            self._cur_step_data["p_act"][p_ix] = a_last
            self._cur_step_data["p_gate"][p_ix] = g_last
            self._cur_step_data["p_emit"][p_ix] = em_last
            self._cur_step_data["p_bdep"][p_ix] = bd_last
            self._cur_step_data["act_norm"][l_i] = float((f_scale * D_l[0, -1].norm()).item())
            self._cur_step_data["emit_norm"][l_i] = float(emit_sum[0, -1].norm().item())
            self._cur_step_data["E_lc"][l_i] = emit_sum[0, -1].detach().cpu()
            sens = (spec["alpha"].abs() * gate[0, -1] * (1.0 - gate[0, -1])).detach()
            self._cur_step_data["U_lc"][l_i] = torch.einsum("n,nc->c", sens, spec["u_read"]).detach().cpu()
            if l_i == self.L - 1:
                self.steps_telemetry.append(self._cur_step_data)

        if l_i == self.L - 1 and top_down and rho > 0.0 and not cut_all:
            s_end_last = (self._bus_sum[:, -1:, :] / (self._bus_cnt + 1.0).sqrt()).detach()
            if T == 1 and getattr(self, "_td_state", None) is not None and self._td_state.shape[0] == B:
                self._td_state = rho * (self._td_state + s_end_last)
            else:
                self._td_state = rho * s_end_last

        # Inject colony write into Qwen's down_proj input
        if f_scale == 0.0:
            return (x_in,) if x_in is not x else None
        if T == 1 or self.start == 0:
            delta = (f_scale * self.beta * h.norm(dim=2, keepdim=True)) * D_l
            return (x_in + delta.to(x.dtype),)
        y = x_in.clone()
        if self.start < T:
            delta = (f_scale * self.beta * h[:, self.start:].norm(dim=2, keepdim=True)) * D_l[:, self.start:]
            y[:, self.start:] = y[:, self.start:] + delta.to(x.dtype)
        return (y,)

    def arm(self, start=0, record=False):
        self.start = int(start)
        self.armed = True
        self.record_telemetry = bool(record)
        self._prev_s_in = [None] * self.L
        self._td_state = None
        self.steps_telemetry = []

    def disarm(self):
        self.armed = False
        self.record_telemetry = False

    def close(self):
        self.armed = False
        for h_ in self.handles:
            h_.remove()
        self.handles = []


def _top_causal_edges(E_lc, U_lc, denom, top_k=24):
    """Compute top causal layer-to-layer edges L_src -> L_dst for a single step."""
    L = E_lc.shape[0]
    edges = []
    for ls in range(L):
        for ld in range(ls + 1, L):
            v = float((E_lc[ls] * U_lc[ld]).sum().abs()) / max(float(denom[ld]), 1.0)
            if v > 1e-4:
                edges.append((v, ls, ld))
    edges.sort(reverse=True)
    return [[ls, ld, round(v, 3)] for v, ls, ld in edges[:top_k]]


class V2SurgeonSession:
    """Thread-safe open-brain live surgical session over one Qwen model + one V2 ColonyNet world."""

    def __init__(self, model, tok, plain, im_end, colony: ColonyNet, pool: dict, world_j: int,
                 out_dir: Path, colony_label: str = "", replay_path: Path = None):
        self.lock = threading.Lock()
        self.model = model
        self.tok = tok
        self.plain = plain
        self.im_end = im_end
        self.dev = colony.dev
        self.colony = colony
        self.pool = pool
        self.world_j = int(world_j)
        self.colony_label = colony_label
        self.replay_path = Path(replay_path) if (replay_path and Path(replay_path).exists()) else None
        self.L, self.H, self.C = colony.L, colony.H, colony.C
        self.layers = list(range(pool.get("lo", 0), pool.get("lo", 0) + self.L))

        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "session.jsonl"

        # Compute exact PCA concentric-ring positions for all L*H neurons once (~2s)
        self.node_pos = positions(model, self.layers)  # (L*H, 2) float32 CPU
        self.rings = ring(self.layers)

        self.hook = SurgicalColonyHook(
            model, colony, world_j=self.world_j, mu_x=pool["mu_x"], sd_x=pool["sd_x"],
            beta=pool["beta"], node_pos_xy=self.node_pos, layers=self.layers,
            pca_bases=pool.get("pca_bases"), surgery=default_surgery(),
        )
        self.intact_surgery = default_surgery()
        # Use champion scale if stored in pool/args, else 1.0
        self.task_counter = 0
        self.last_result = None
        self._ab_cache = {}  # (prompt, max_nt) -> (base_txt, base_toks, intact_txt, intact_toks, intact_tel)
        self.history = []
        self._log_event("session_start", dict(
            colony=colony_label, world=self.world_j, L=self.L, H=self.H, C=self.C,
            alive=self.hook.n_total, pca_k=self.hook.Kg,
        ))

    def _log_event(self, kind, payload):
        rec = dict(ts=round(time.time(), 3), kind=kind, **payload)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def meta(self):
        with self.lock:
            spc_counts = {}
            for s in self.hook.base_spc.cpu().tolist():
                spc_counts[s] = spc_counts.get(s, 0) + 1
            top_species = sorted(spc_counts.items(), key=lambda kv: -kv[1])[:12]
            return dict(
                colony_label=self.colony_label,
                world=self.world_j,
                L=self.L, H=self.H, C=self.C,
                alive=self.hook.n_total,
                rings=[[round(a, 4), round(b, 4)] for a, b in self.rings],
                top_species=[dict(id=k, count=v) for k, v in top_species],
                surgery=copy.deepcopy(self.hook.surgery),
                session_dir=str(self.out_dir),
                has_replay=bool(self.replay_path and self.replay_path.exists()),
            )

    def parasite_layout(self):
        """Return current (post-transplant) static coordinates and status of all alive parasites."""
        with self.lock:
            nd = self.hook.cur_node.cpu()
            pos = self.node_pos[nd]
            return dict(
                x=[round(float(v), 4) for v in pos[:, 0]],
                y=[round(float(v), 4) for v in pos[:, 1]],
                layer=(nd // self.H).tolist(),
                neuron=(nd % self.H).tolist(),
                species=self.hook.base_spc.cpu().tolist(),
                act_off=self.hook.cur_act_off.cpu().tolist(),
                emit_off=self.hook.cur_emit_off.cpu().tolist(),
                transplanted=self.hook.cur_transplanted.cpu().tolist(),
            )

    def update_surgery(self, surgery_dict):
        with self.lock:
            self.hook.set_surgery(surgery_dict)
            self._log_event("surgery", dict(surgery=self.hook.surgery))
            return dict(surgery=copy.deepcopy(self.hook.surgery), layout=self._layout_unlocked())

    def _layout_unlocked(self):
        nd = self.hook.cur_node.cpu()
        pos = self.node_pos[nd]
        return dict(
            x=[round(float(v), 4) for v in pos[:, 0]],
            y=[round(float(v), 4) for v in pos[:, 1]],
            layer=(nd // self.H).tolist(),
            neuron=(nd % self.H).tolist(),
            species=self.hook.base_spc.cpu().tolist(),
            act_off=self.hook.cur_act_off.cpu().tolist(),
            emit_off=self.hook.cur_emit_off.cpu().tolist(),
            transplanted=self.hook.cur_transplanted.cpu().tolist(),
        )

    def reset_surgery(self):
        return self.update_surgery(default_surgery())

    def make_preset_task(self, preset: str):
        self.task_counter += 1
        idx = 3000 + self.task_counter  # confirmation partition (unseen during training!)
        if preset == "linear_cot":
            t = make("confirmation", "linear", idx)
            return dict(prompt=apply_reasoning_prompt(t["prompt"], DEFAULT_COT_SUFFIX),
                        answer=t["answer"], direct=False, family="linear_cot", max_new_tokens=96)
        if preset in ("add2", "table1", "compare2", "update2first", "update2last", "mid3", "archivedq8", "linear"):
            t = make("confirmation", preset, idx)
            return dict(prompt=t["prompt"], answer=t["answer"], direct=True, family=preset, max_new_tokens=16)
        if preset == "archivedp4":
            t = make("confirmation", "archivedp4", 3000 + 2 * self.task_counter)
            return dict(prompt=t["prompt"], answer=t["answer"], direct=True, family=preset, max_new_tokens=16)
        raise ValueError(f"Unknown preset: {preset}")

    def _generate_one(self, pid, st, max_new_tokens, armed=False, record=False):
        inp = torch.tensor([pid], dtype=torch.long, device=self.dev)
        if armed:
            self.hook.arm(start=st, record=record)
        else:
            self.hook.disarm()
        try:
            with torch.no_grad():
                out = self.model.generate(
                    input_ids=inp, max_new_tokens=max_new_tokens, do_sample=False,
                    eos_token_id=self.im_end,
                    pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id,
                )
        finally:
            self.hook.disarm()
        seq = out[0, len(pid):].tolist()
        if self.im_end in seq:
            seq = seq[:seq.index(self.im_end)]
        txt = self.tok.decode(seq, skip_special_tokens=True)
        toks = [self.tok.decode([tid]) for tid in seq]
        return txt, toks, list(self.hook.steps_telemetry) if record else []

    def run_counterfactual(self, prompt: str, answer: str = "", direct: bool = False, max_new_tokens: int = 96):
        """Run exact A/B/C counterfactual: Qwen solo vs Intact Colony vs Operated Colony with full telemetry."""
        with self.lock:
            t0 = time.time()
            pid = self.plain.encode(prompt)
            st = _start_of(self.plain, prompt)
            max_nt = max(4, min(160, int(max_new_tokens)))

            # A & B. Cached Base + Intact per (prompt, max_nt) so live surgical tweaks run 3x faster!
            cache_key = (prompt, max_nt)
            if cache_key in self._ab_cache:
                base_txt, base_toks, intact_txt, intact_toks, intact_tel = self._ab_cache[cache_key]
            else:
                base_txt, base_toks, _ = self._generate_one(pid, st, max_nt, armed=False, record=False)
                saved_sg = copy.deepcopy(self.hook.surgery)
                self.hook.set_surgery(self.intact_surgery)
                intact_txt, intact_toks, intact_tel = self._generate_one(pid, st, max_nt, armed=True, record=True)
                self.hook.set_surgery(saved_sg)
                if len(self._ab_cache) >= 16:
                    self._ab_cache.clear()
                self._ab_cache[cache_key] = (base_txt, base_toks, intact_txt, intact_toks, intact_tel)

            # C. Operated colony (user's active surgical interventions!)
            op_txt, op_toks, op_tel = self._generate_one(pid, st, max_nt, armed=True, record=True)

            def score(txt):
                if not answer:
                    return None
                return extract_final_answer(txt, direct=direct) == str(answer).strip()

            # Serialize per-token telemetry cleanly for the browser (all steps for bus/layer bars,
            # and per-parasite arrays for each step capped at 48 steps so JSON stays tiny & instant!)
            def pack_steps(tel, ref_tel=None):
                steps = []
                for ti, sd in enumerate(tel[:48]):
                    p_act = sd["p_act"]
                    p_delta = (p_act - ref_tel[ti]["p_act"]) if (ref_tel is not None and ti < len(ref_tel)) else torch.zeros_like(p_act)
                    steps.append(dict(
                        bus=[[round(float(v), 2) for v in row] for row in sd["bus"].tolist()],
                        act_norm=[round(float(v), 3) for v in sd["act_norm"].tolist()],
                        emit_norm=[round(float(v), 3) for v in sd["emit_norm"].tolist()],
                        edges=_top_causal_edges(sd["E_lc"], sd["U_lc"], sd["denom"], top_k=20),
                        p_act=[round(float(v), 3) for v in p_act.tolist()],
                        p_gate=[round(float(v), 2) for v in sd["p_gate"].tolist()],
                        p_emit=[round(float(v), 2) for v in sd["p_emit"].tolist()],
                        p_bdep=[round(float(v), 2) for v in sd["p_bdep"].tolist()],
                        p_delta=[round(float(v), 3) for v in p_delta.tolist()],
                    ))
                return steps

            elapsed_ms = round((time.time() - t0) * 1000.0, 1)
            res = dict(
                prompt=prompt, answer=answer, direct=direct, elapsed_ms=elapsed_ms,
                base=dict(text=base_txt, tokens=base_toks, ok=score(base_txt)),
                intact=dict(text=intact_txt, tokens=intact_toks, ok=score(intact_txt)),
                operated=dict(text=op_txt, tokens=op_toks, ok=score(op_txt)),
                # Telemetry for operated colony (with p_delta = operated - intact!) and intact step 0 bus for comparison
                steps=pack_steps(op_tel, ref_tel=intact_tel),
                intact_bus0=[[round(float(v), 2) for v in row] for row in intact_tel[0]["bus"].tolist()] if intact_tel else [],
                layout=self._layout_unlocked(),
                surgery=copy.deepcopy(self.hook.surgery),
            )
            self.last_result = res
            self.history.append(dict(
                ts=round(time.time(), 2), prompt=prompt[:90], answer=answer,
                base_ok=res["base"]["ok"], intact_ok=res["intact"]["ok"], operated_ok=res["operated"]["ok"],
                elapsed_ms=elapsed_ms,
            ))
            self.history = self.history[-20:]
            self._log_event("run", dict(
                prompt=prompt, answer=answer, direct=direct, elapsed_ms=elapsed_ms,
                base=base_txt, intact=intact_txt, operated=op_txt,
                base_ok=res["base"]["ok"], intact_ok=res["intact"]["ok"], operated_ok=res["operated"]["ok"],
                surgery=self.hook.surgery,
            ))
            return res

    def close(self):
        self.hook.close()


def make_handler(session: V2SurgeonSession):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(STATIC), **kw)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass

        def _reply_json(self, data, code=200):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            if url.path in ("/", "/index.html"):
                self.path = "/v2_surgeon.html"
                return super().do_GET()
            if url.path == "/api/meta":
                return self._reply_json(session.meta())
            if url.path == "/api/layout":
                return self._reply_json(session.parasite_layout())
            if url.path == "/api/history":
                return self._reply_json(dict(history=session.history))
            if url.path == "/api/replay":
                if not session.replay_path or not session.replay_path.exists():
                    return self._reply_json(dict(error="no replay loaded"), 404)
                body = session.replay_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if url.path == "/api/preset":
                q = urllib.parse.parse_qs(url.query)
                name = q.get("name", ["linear_cot"])[0]
                try:
                    return self._reply_json(session.make_preset_task(name))
                except ValueError as e:
                    return self._reply_json(dict(error=str(e)), 400)
            if url.path.startswith("/api/"):
                return self._reply_json(dict(error="not found"), 404)
            return super().do_GET()

        def do_POST(self):
            url = urllib.parse.urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                if url.path == "/api/surgery":
                    return self._reply_json(session.update_surgery(body))
                if url.path == "/api/reset":
                    return self._reply_json(session.reset_surgery())
                if url.path == "/api/run":
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        return self._reply_json(dict(error="empty prompt"), 400)
                    return self._reply_json(session.run_counterfactual(
                        prompt=prompt,
                        answer=str(body.get("answer", "")),
                        direct=bool(body.get("direct", False)),
                        max_new_tokens=int(body.get("max_new_tokens", 96)),
                    ))
            except Exception as e:
                return self._reply_json(dict(error=str(e)), 400)
            return self._reply_json(dict(error="not found"), 404)

    return Handler


def main():
    ap = argparse.ArgumentParser(prog="theatre.v2_live")
    ap.add_argument("--colony", required=True, help="path to V2 colony.pt (or roundK_colony.pt)")
    ap.add_argument("--pool", required=True, help="path to pool_v2.pt or onpolicy_pool.pt (for mu_x, sd_x, pca_bases)")
    ap.add_argument("--world", type=int, default=7, help="world index inside colony.pt (default 7 = champion)")
    ap.add_argument("--replay", default="", help="optional replay.json (auto-detects <colony_dir>/replay.json)")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--out", default="", help="session log directory (default runs/theatre-v2/<timestamp>)")
    a = ap.parse_args()

    pool = torch.load(a.pool, weights_only=False)
    sd = torch.load(a.colony, weights_only=False)
    L = pool["L"]
    lo = pool.get("lo", 0)
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=(lo, lo + L), beta=pool["beta"])
    hs["writer"].close()
    dev = hs["dev"]
    colony = ColonyNet.from_state_dict(sd, device=dev)

    out_dir = Path(a.out) if a.out else (Path(root) / "runs" / "theatre-v2" / time.strftime("%Y%m%d-%H%M%S"))
    label = f"{Path(a.colony).parent.name} (w={a.world})"
    auto_rep = Path(a.replay) if a.replay else (Path(a.colony).parent / "replay.json")
    session = V2SurgeonSession(
        hs["model"], hs["tok"], hs["plain"], hs["im_end"],
        colony=colony, pool=pool, world_j=a.world, out_dir=out_dir, colony_label=label,
        replay_path=auto_rep if auto_rep.exists() else None,
    )
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(session)) as httpd:
        print(f"Quirófano V2 live: http://127.0.0.1:{a.port}/  |  {label}  |  session {out_dir}", flush=True)
        try:
            httpd.serve_forever()
        finally:
            session.close()


if __name__ == "__main__":
    main()
