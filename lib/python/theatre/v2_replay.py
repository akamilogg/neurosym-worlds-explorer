"""Quirófano V2 Replay Recorder — captures tick-by-tick morphogenesis of winning V2 colonies across Day/Night cycles.

Records lightweight keyframes (`replay.json`) showing how ~2,200 parasites migrate across the 24 concentric rings
of Qwen2.5-0.5B-Instruct, speciate, form layer hubs, wire causal inter-layer bus highways, and separate task
regimes (`R` vs `C` or `T/L/Q` across successive nights) from tick 0 to consolidation.

Example (on-policy / teacher reasoning pool, recording winning world 7 vs dormant world 1):
    python -m theatre.v2_replay --pool ../../runs/v2-teacher-phi35-proj-pool/onpolicy_pool.pt \
        --out ../../runs/v2-teacher-phi35-proj-sc00/replay.json \
        --worlds-record 7,1 --worlds 8 --ticks 2500 --every 50 --step-credit 0.0 --seed 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, os.path.join(root, "lib", "python"))

from colony_world.colony_net import (  # noqa: E402
    ColonyConfig,
    ColonyNet,
    compute_seq_verdict_and_credit_weights,
    density_preserving_scales,
)
from colony_world.dual_surrogate import prioritized_question_probs  # noqa: E402
from colony_world.tools.colony_sleep import load_full_host  # noqa: E402
from colony_world.tools.parasite_ps1 import graph  # noqa: E402
from theatre.layout import positions, ring  # noqa: E402


@torch.no_grad()
def capture_keyframe(colony: ColonyNet, world_ids: list, node_pos_xy, pool: dict,
                     probe_steps: torch.Tensor, n_probe_r: int, eval_qs_r, eval_qs_c,
                     seq_idx_gpu, G_gpu, X_gpu, Z_gpu, m0_gpu,
                     tick: int, phase: str, round_idx: int = 1):
    """Capture one high-resolution structural + functional keyframe for each world in `world_ids`."""
    dev = colony.dev
    L, H, C, W = colony.L, colony.H, colony.C, colony.W
    idx = colony.alive.nonzero().squeeze(1)
    wi = colony.wid[idx]
    nd = colony.node[idx]
    lay = nd // H

    # 1. Forward on balanced probe steps (R first, then C) to measure live act, emit, bus, causal edges & R-vs-C separation
    X_p = pool["X"][probe_steps].float().to(dev)
    Z_p = pool["Z"][probe_steps].float().to(dev) if pool.get("Z") is not None else None
    x_i = X_p[:, nd].T
    z_i = Z_p[:, lay, :].transpose(0, 1) if (Z_p is not None and colony.Kg > 0) else None
    aq, _, cache = colony.forward_steps(idx, x_i, z_i, return_cache=True)

    # 2. Fast surrogate score on eval_qs_r and eval_qs_c across ALL W worlds (single pass)
    def eval_sur(q_list):
        if not q_list:
            return torch.zeros(W)
        qs_t = torch.tensor(q_list, dtype=torch.long, device=dev)
        Sg = seq_idx_gpu[qs_t]
        okg = Sg >= 0
        flat_s = Sg[okg]
        xs = X_gpu[flat_s][:, nd].float().T
        zs = Z_gpu[flat_s][:, lay, :].float().transpose(0, 1) if (Z_gpu is not None and colony.Kg > 0) else None
        a_q, _ = colony.forward_steps(idx, xs, zs, return_cache=False)
        sc, _, _ = density_preserving_scales(
            a_q, nd, wi, W, L, H, colony.cfg.node_cap,
            colony.cfg.budget_mode, colony.cfg.layer_cap, colony.cfg.global_cap,
        )
        Gs = G_gpu[flat_s][:, nd].float().T
        sh_f = torch.zeros(W, len(flat_s), device=dev).index_add_(0, wi, colony.cfg.f_scale * a_q * sc * Gs)
        shk = torch.zeros(W, len(q_list), Sg.shape[1], device=dev)
        shk[:, okg] = sh_f
        mk = m0_gpu[Sg.clamp_min(0)].unsqueeze(0).expand(W, -1, -1)
        v, _, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, okg.unsqueeze(0).expand(W, -1, -1))
        return v.sum(dim=1).cpu()

    sur_r = eval_sur(eval_qs_r)
    sur_c = eval_sur(eval_qs_c)

    S_in = cache["S_in"].cpu()
    per_world = {}
    for w in world_ids:
        m = (wi == w)
        if not bool(m.any()):
            per_world[str(w)] = dict(alive=0, species=0)
            continue
        nd_w = nd[m].cpu()
        lay_w = lay[m].cpu()
        sp_w = colony.spc[idx[m]].cpu()
        E_w = colony.E[idx[m]].cpu()
        pos_w = node_pos_xy[nd_w]

        alpha_w = cache["alpha"][m].abs().cpu()
        gate_w = cache["gate"][m].cpu()
        aq_abs_w = aq[m].abs().cpu()
        bus_dot_w = cache["bus_dot"][m].abs().cpu()
        gamma_w = cache["gamma_q"][m].abs().cpu()
        p_emit_w = cache["p_emit"][m].cpu()
        emit_w = cache["emit_final"][m].cpu()
        u_read_w = cache["u_read"][m].cpu()
        denom_w = cache["denom"][w].cpu()

        p_act = aq_abs_w.mean(dim=1)
        p_emit_str = p_emit_w * emit_w.norm(dim=2).mean(dim=1)
        p_bdep = (bus_dot_w / (bus_dot_w + gamma_w + 1.0)).mean(dim=1)

        # Layer profiles & causal edges L_src -> L_dst
        layer_cnt = torch.zeros(L)
        layer_act = torch.zeros(L)
        E_mat = torch.zeros(L, len(probe_steps), C)
        U_mat = torch.zeros(L, len(probe_steps), C)
        for l_i in range(L):
            ml = (lay_w == l_i)
            layer_cnt[l_i] = float(ml.sum())
            if ml.any():
                layer_act[l_i] = float(p_act[ml].sum())
                E_mat[l_i] = (p_emit_w[ml, None, None] * emit_w[ml]).sum(dim=0)
                sens = alpha_w[ml, None] * gate_w[ml] * (1.0 - gate_w[ml])
                U_mat[l_i] = torch.einsum("ns,nc->sc", sens, u_read_w[ml])

        edges = []
        tot_f, deep_f, long_f, l01_f = 0.0, 0.0, 0.0, 0.0
        for ls in range(L):
            for ld in range(ls + 1, L):
                v = float((E_mat[ls] * U_mat[ld]).sum(dim=1).abs().mean()) / max(float(denom_w[ld]), 1.0)
                tot_f += v
                if ld >= 10:
                    deep_f += v
                if (ld - ls) >= 4:
                    long_f += v
                if ls == 0 and ld == 1:
                    l01_f = v
                if v > 1e-4:
                    edges.append((v, ls, ld))
        edges.sort(reverse=True)
        tot_f = max(tot_f, 1e-9)

        # Bus R vs C separation (Cohen's d across layers 6..23) + final-layer bus vectors
        S_w = S_in[w]  # (B_p, L, C)
        S_R = S_w[:n_probe_r].mean(dim=0)
        S_C = S_w[n_probe_r:].mean(dim=0)
        S_std = S_w.std(dim=0).clamp_min(1e-6)
        sep_lc = (S_R - S_C).abs() / S_std
        ch_sep = [round(float(sep_lc[6:, c].mean()), 2) for c in range(C)]

        # Compact quantized parasite arrays (keeps 51 keyframes ~1.8 MB total!)
        per_world[str(w)] = dict(
            alive=int(m.sum()),
            species=int(sp_w.unique().numel()),
            sur_R=round(float(sur_r[w]), 1),
            sur_C=round(float(sur_c[w]), 1),
            bus_dep=round(float(p_bdep.mean()), 3),
            rc_sep=round(float(sep_lc[6:].mean()), 3),
            deep_f=round(deep_f / tot_f, 3),
            long_f=round(long_f / tot_f, 3),
            l01_f=round(l01_f / tot_f, 4),
            ch_sep=ch_sep,
            bus_R_end=[round(float(v), 2) for v in S_R[-1].tolist()],
            bus_C_end=[round(float(v), 2) for v in S_C[-1].tolist()],
            layer_cnt=[int(v) for v in layer_cnt.tolist()],
            layer_act=[round(float(v), 1) for v in layer_act.tolist()],
            edges=[[ls, ld, round(v, 3)] for v, ls, ld in edges[:20]],
            # Per-parasite state (rounded to 2–3 decimals for ultra-fast browser playback!)
            x=[round(float(v), 3) for v in pos_w[:, 0].tolist()],
            y=[round(float(v), 3) for v in pos_w[:, 1].tolist()],
            sp=sp_w.tolist(),
            act=[round(float(v), 2) for v in p_act.tolist()],
            emit=[round(float(v), 2) for v in p_emit_str.tolist()],
            bdep=[round(float(v), 2) for v in p_bdep.tolist()],
            E=[round(float(v), 1) for v in E_w.tolist()],
        )

    return dict(tick=int(tick), phase=phase, round=int(round_idx), worlds=per_world)


def main():
    ap = argparse.ArgumentParser(prog="theatre.v2_replay")
    ap.add_argument("--pool", required=True, help="path to onpolicy_pool.pt")
    ap.add_argument("--out", required=True, help="output replay.json path")
    ap.add_argument("--worlds-record", default="7,1", help="comma-separated world indices to record (e.g. winner,dormant)")
    ap.add_argument("--labels", default="", help="optional comma-separated labels for recorded worlds")
    ap.add_argument("--mode", default="live", choices=("live", "cut", "shuffle", "no_credit"))
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=4096)
    ap.add_argument("--n0", type=int, default=2048)
    ap.add_argument("--bus-dim", type=int, default=8)
    ap.add_argument("--n-hops", type=int, default=2)
    ap.add_argument("--step-decay", type=float, default=0.5)
    ap.add_argument("--channel-credit", type=float, default=0.4)
    ap.add_argument("--step-credit", type=float, default=0.0)
    ap.add_argument("--prefix-credit", action="store_true")
    ap.add_argument("--kappa", type=float, default=120.0)
    ap.add_argument("--margin-noise", type=float, default=0.1)
    ap.add_argument("--prio-temp", type=float, default=1.5)
    ap.add_argument("--learn", default="lamarck", choices=("none", "lamarck"))
    ap.add_argument("--ticks", type=int, default=2500)
    ap.add_argument("--every", type=int, default=50, help="record one keyframe every N ticks")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    pool = torch.load(a.pool, weights_only=False)
    L, H, lo, beta = pool["L"], pool["H"], pool.get("lo", 0), pool["beta"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute exact 24-ring neuron PCA positions once from Qwen
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=(lo, lo + L), beta=beta)
    hs["writer"].close()
    node_pos = positions(hs["model"], list(range(lo, lo + L)))
    rings = [[round(r0, 4), round(r1, 4)] for r0, r1 in ring(list(range(lo, lo + L)))]
    del hs
    torch.cuda.empty_cache()

    sub_path = os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt")
    nbr, cw = graph(lo, L, H, dev) if os.path.exists(sub_path) else (None, None)
    pca_dim = pool["Z"].shape[2] if pool.get("Z") is not None else 0

    seq_idx = pool["seq_idx"].to(dev)
    G_gpu = pool["G"].view(pool["G"].shape[0], L * H).to(dev)
    X_gpu = pool["X"].to(dev)
    Z_gpu = pool["Z"].to(dev) if pool.get("Z") is not None else None
    m0_gpu = pool["m0"].to(dev)
    seq_m = m0_gpu.unsqueeze(0).expand(a.worlds, -1).clone()

    r_ix, c_ix = pool["life_idx"]["R"], pool["life_idx"]["C"]
    gw = torch.zeros(seq_idx.shape[0], device=dev)
    gw[r_ix] = 0.5 / len(r_ix)
    gw[c_ix] = 0.5 / len(c_ix)
    prio_w = prioritized_question_probs(seq_idx, seq_m, prio_temp=a.prio_temp, prio_floor=0.15)
    probs = (gw * prio_w)
    probs = probs / probs.sum().clamp_min(1e-12)

    cfg = ColonyConfig(
        L=L, H=H, W=a.worlds, n_max=a.n_max, n0=a.n0, bus_dim=a.bus_dim, pca_dim=pca_dim,
        n_hops=a.n_hops, step_decay=a.step_decay, budget_mode="global",
        layer_cap=1.0, global_cap=1.0, gate_bias=1.5,
        channel_credit=a.channel_credit, channel_mode=a.mode, kappa=a.kappa,
        step_credit=a.step_credit, prefix_credit=a.prefix_credit,
        margin_noise=a.margin_noise, prio_temp=a.prio_temp, learn_mode=a.learn,
    )
    colony = ColonyNet(cfg, device=dev, seed=a.seed, nbr=nbr, cw=cw)
    g_sample = torch.Generator(device=dev).manual_seed(a.seed + 101)

    w_rec = [int(x) for x in a.worlds_record.split(",") if x.strip()]
    lbls = a.labels.split(",") if a.labels else [f"w{w}" for w in w_rec]
    w_labels = {str(w): (lbls[i] if i < len(lbls) else f"w{w}") for i, w in enumerate(w_rec)}

    # Balanced probe steps (48 R + 48 C) for consistent frame-to-frame R-vs-C bus & edge measurements
    r_steps = [int(pool["seq_idx"][q, 0]) for q in r_ix[:48]]
    c_steps = [int(pool["seq_idx"][q, 0]) for q in c_ix[:48]]
    probe_steps = torch.tensor(r_steps + c_steps, dtype=torch.long)

    frames = []
    # Tick 0 = Day baseline (before sleep begins!)
    frames.append(capture_keyframe(
        colony, w_rec, node_pos, pool, probe_steps, len(r_steps), r_ix, c_ix,
        seq_idx, G_gpu, X_gpu, Z_gpu, m0_gpu, tick=0, phase="DÍA · Inicio (antes del sueño)",
    ))
    print(f"Replay recording: worlds={w_rec}, ticks=0..{a.ticks} every {a.every}...", flush=True)

    for tick in range(1, a.ticks + 1):
        qb = torch.multinomial(probs, a.batch, replacement=True, generator=g_sample)
        colony.sleep_tick(qb, seq_idx, G_gpu, seq_m, X_gpu, Z_gpu)
        if tick % a.every == 0 or tick == a.ticks:
            phase = "CONSOLIDACIÓN · Fin del sueño" if tick == a.ticks else f"SUEÑO · Evolución (tick {tick})"
            kf = capture_keyframe(
                colony, w_rec, node_pos, pool, probe_steps, len(r_steps), r_ix, c_ix,
                seq_idx, G_gpu, X_gpu, Z_gpu, m0_gpu, tick=tick, phase=phase,
            )
            frames.append(kf)
            if tick % 500 == 0 or tick == a.ticks:
                w0_s = kf["worlds"][str(w_rec[0])]
                print(f"  tick {tick:4d}/{a.ticks} ({time.time() - t0:5.1f}s) w{w_rec[0]}: "
                      f"alive={w0_s['alive']} sp={w0_s['species']} surR={w0_s['sur_R']:+.1f} surC={w0_s['sur_C']:+.1f} "
                      f"deep={w0_s['deep_f']:.2f} bdep={w0_s['bus_dep']:.2f} sep={w0_s['rc_sep']:.2f}", flush=True)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        meta=dict(
            pool=str(a.pool), mode=a.mode, L=L, H=H, C=a.bus_dim, ticks=a.ticks, every=a.every,
            step_credit=a.step_credit, prefix_credit=a.prefix_credit, learn=a.learn, seed=a.seed,
            rings=rings, recorded_worlds=w_rec, world_labels=w_labels,
            n_train_R=len(r_ix), n_train_C=len(c_ix),
            day_stats=pool.get("day_stats", {}),
        ),
        frames=frames,
    )
    json.dump(payload, open(out_path, "w", encoding="utf-8"), separators=(",", ":"))
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved evolutionary replay {out_path} ({len(frames)} keyframes, {sz_mb:.2f} MB) in {time.time() - t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
