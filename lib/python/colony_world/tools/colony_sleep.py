"""Unified V2 runner for unrestricted full-host connected parasite colonies + DualSurrogate (Sleep & Fast-Day).

Migrates cleanly to the target architecture (SPEC-ARQUITECTURA-COLONIAS-V2):
  - Full 24-layer Qwen habitat by default (zero hardcoded regions; density-preserving global norm budget).
  - Parasites with own causal inter-layer bus (1-hop skips l1 -> l2, 2-hop nonlinear relays, signed backward credit).
  - DualSurrogate powering BOTH fast Sleep (prioritized frontier + noisy margin + fixed whole-answer seq credit)
    AND Fast-Day (calibrated on a small exact 1-pass anchor slice with automatic Trust-Region Gate).
  - Disjoint holdout post-homeostasis `--verify` (11-scale fast screening + top-2 exact 1-pass confirmation).
  - Native falsifiable control suite: `live`, `cut`, `shuffle`, `no_credit`.

Subcommands:
  trace <pool_dir> --groups "T=archivedp4+archivedp8;C=table1+add2+compare2+update2last+update2first;L=mid3;Q=archivedq8"
        Single-pass multi-step trace across ALL 24 layers with unreachable-step pruning & per-step X/PCA-8 Z.
  sleep <out_dir> --pool <pool_dir>/pool_v2.pt --train-groups T,L,C [--mode live|cut|shuffle|no_credit]
        Single-night sleep phase with ColonyNet, logging emergent layer profiles & reserved surrogate metrics.
  nights <out_dir> --pool <pool_dir>/pool_v2.pt --days T,L,Q [--always C] [--mode live|cut|shuffle|no_credit]
        Full multi-night Day->Sleep->Holdout-Verify->Exact-Judge chain (V2 equivalent of SPEC-NOCHES-SUCESIVAS),
        plus live SinglePassColonyHook evaluation on reserved questions.
  day-verify <out_dir> --pool <pool_dir>/pool_v2.pt --colony <out_dir>/colony.pt [--anchors 32]
        Calibrates DualSurrogate on exact 1-pass anchors and evaluates SinglePassColonyHook on reserved questions.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))

from colony_world.colony_net import (  # noqa: E402
    ColonyConfig,
    ColonyNet,
    compute_seq_verdict_and_credit_weights,
    density_preserving_scales,
)
from colony_world.dual_surrogate import (  # noqa: E402
    DualSurrogate,
    SinglePassColonyHook,
    fast_seq_trace,
    forced_steps_exact,
    prioritized_question_probs,
)
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer  # noqa: E402
from colony_world.tools.parasite_judge import paired_questions, world_stats  # noqa: E402
from colony_world.tools.parasite_ps1 import graph  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

LIFE_START = 2000
MAX_NEW = 8


def parse_groups(s):
    return {k: v.split("+") for k, v in (x.split("=") for x in s.split(";") if x)}


def parse_int_map(s):
    if not s:
        return {}
    return {k: int(v) for k, v in (x.split("=") for x in s.split(",") if x)}


def load_full_host(tasks, layers=None, beta=0.04, dtype=torch.float32, attn_implementation="eager", model_path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if dtype == "auto":
        dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    m_path = Path(root) / "runs" / ".models" / "qwen05" if model_path is None else Path(model_path)
    tok = AutoTokenizer.from_pretrained(m_path, local_files_only=True)
    req_attn = attn_implementation
    if req_attn == "auto":
        # Transformers requires torch >= 2.1.1 for SDPA; auto-enable on RTX 3090/3080Ti/4060 with newer torch
        tv = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:3] if p.isdigit())
        req_attn = "sdpa" if (dev.type == "cuda" and tv >= (2, 1, 1)) else "eager"
    prev_dt = torch.get_default_dtype()
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                m_path, torch_dtype=dtype, local_files_only=True,
                attn_implementation=req_attn,
            ).to(dev).eval().requires_grad_(False)
        except (ImportError, ValueError):
            torch.set_default_dtype(prev_dt)
            req_attn = "eager"
            model = AutoModelForCausalLM.from_pretrained(
                m_path, torch_dtype=dtype, local_files_only=True,
                attn_implementation="eager",
            ).to(dev).eval().requires_grad_(False)
    finally:
        torch.set_default_dtype(prev_dt)
    L_all = model.config.num_hidden_layers
    H = model.config.intermediate_size
    lo, hi = (0, L_all) if layers is None else layers
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, tasks, MAX_NEW + 2), capture=False)
    plain.close()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    writer = Writer(model, list(range(lo, hi)), beta)
    return dict(model=model, tok=tok, plain=plain, im_end=im_end, writer=writer,
                layers=list(range(lo, hi)), lo=lo, L=hi - lo, H=H, beta=beta, dev=dev,
                dtype=dtype, attn_implementation=req_attn)


def _compact_subset(pool, q_indices, dev):
    """Extract ONLY the step rows needed for `q_indices` onto `dev` so VRAM stays <3.5 GB on 8 GB GPUs."""
    L, H = pool["L"], pool["H"]
    seq_full = pool["seq_idx"][q_indices]  # (Q, Kmax)
    ok = seq_full >= 0
    flat_orig = seq_full[ok]
    uniq, inv = torch.unique(flat_orig, return_inverse=True)
    # Remap seq_idx to 0..len(uniq)-1
    seq_local = torch.full_like(seq_full, -1)
    seq_local[ok] = inv
    G_sub = pool["G"][uniq].view(len(uniq), L * H).to(dev)
    X_sub = pool["X"][uniq].to(dev)
    Z_sub = pool["Z"][uniq].to(dev) if pool.get("Z") is not None else None
    m0_sub = pool["m0"][uniq].float().to(dev)
    return dict(seq_idx=seq_local.to(dev), uniq=uniq, G=G_sub, X=X_sub, Z=Z_sub, m0=m0_sub)


def _start_of(plain, prompt):
    pid = plain.encode(prompt)
    Pf = len(plain.prefix())
    return Pf if 0 < Pf < len(pid) and pid[:Pf] == plain.prefix() else 0


def cmd_trace(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    groups = parse_groups(a.groups)
    res_map = parse_int_map(a.reserved_map)
    life_map = parse_int_map(a.life_map)
    tasks, life_idx, hold_idx, res_idx = [], {}, {}, {}

    def add(ts):
        i0 = len(tasks)
        tasks.extend(ts)
        return list(range(i0, len(tasks)))

    for g, fams in groups.items():
        n_l = life_map.get(g, a.life_per_group)
        n_h = a.holdout_per_group
        n_r = res_map.get(g, a.reserved_per_group)
        if any(f in ("archivedp4", "archivedp8", "mem1", "mem1_long") for f in fams):
            unit = 2 * len(fams)
            n_l = max(unit, (n_l // unit) * unit)
            n_h = max(unit, (n_h // unit) * unit)
            n_r = max(unit, (n_r // unit) * unit)
        life_idx[g] = add(stream("life", fams, n_l, start=LIFE_START))
        hold_idx[g] = add(stream("life", fams, n_h, start=LIFE_START + 1000))
        res_idx[g] = add(stream("confirmation", fams, n_r, start=3000))

    layers = tuple(int(x) for x in a.layers.split(":")) if a.layers else None
    hs = load_full_host(tasks, layers=layers, beta=a.beta)
    fit_ix = [i for ix in life_idx.values() for i in ix]
    print(f"V2 fast_seq_trace: {len(tasks)} tasks, layers {hs['lo']}:{hs['lo'] + hs['L']}, "
          f"cutoff {a.margin_cutoff}, pca_k {a.pca_k}", flush=True)
    tr = fast_seq_trace(hs["model"], hs["tok"], hs["plain"], hs["layers"], hs["beta"], tasks,
                        hs["im_end"], margin_cutoff=a.margin_cutoff, pca_k=a.pca_k,
                        fit_pca_indices=fit_ix, log=lambda m: print(m, flush=True))
    hs["writer"].close()

    # Log Qwen baseline accuracy on each group's reserved questions
    for g, ix in res_idx.items():
        r_ok = 0
        for q in ix:
            r0, r1 = int(tr["off"][q]), int(tr["off"][q + 1])
            r_ok += int(float(tr["m0"][r0:r1].min()) > 0)
        print(f"  Qwen baseline reserved {g}: {r_ok}/{len(ix)} ({100.0 * r_ok / len(ix):.1f}%)", flush=True)

    pool = dict(
        groups=groups, tasks=tasks, life=life_idx, holdout=hold_idx, reserved=res_idx,
        lo=hs["lo"], L=hs["L"], H=hs["H"], beta=hs["beta"], **tr,
    )
    torch.save(pool, out / "pool_v2.pt")
    print(f"Saved {out / 'pool_v2.pt'} ({tr['total_steps']} steps, {tr['pruned']} pruned) in {time.time() - t0:.1f}s",
          flush=True)


def cmd_extend(a):
    """Extend an existing pool_v2.pt with new task groups WITHOUT re-tracing old groups!
    Keeps the exact normalization (mu_x, sd_x) and PCA-k bases of the original pool so earlier
    colonies see identical percepts on all questions."""
    t0 = time.time()
    pool = torch.load(a.pool, weights_only=False)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_groups = parse_groups(a.groups)
    res_map = parse_int_map(a.reserved_map)
    life_map = parse_int_map(a.life_map)

    base_q = len(pool["tasks"])
    new_tasks = []

    def add(ts):
        i0 = base_q + len(new_tasks)
        new_tasks.extend(ts)
        return list(range(i0, base_q + len(new_tasks)))

    for g, fams in new_groups.items():
        assert g not in pool["groups"], f"group {g} already in pool"
        n_l = life_map.get(g, a.life_per_group)
        n_h = a.holdout_per_group
        n_r = res_map.get(g, a.reserved_per_group)
        pool["groups"][g] = fams
        pool["life"][g] = add(stream("life", fams, n_l, start=LIFE_START))
        pool["holdout"][g] = add(stream("life", fams, n_h, start=LIFE_START + 1000))
        pool["reserved"][g] = add(stream("confirmation", fams, n_r, start=3000))

    hs = load_full_host(pool["tasks"] + new_tasks, layers=(pool["lo"], pool["lo"] + pool["L"]), beta=pool["beta"])
    L, H = pool["L"], pool["H"]
    pca_k = len(pool["pca_bases"][0]["sd"]) if pool.get("pca_bases") else 0
    print(f"V2 extend: tracing {len(new_tasks)} new tasks ({list(new_groups)}), layers {pool['lo']}:{pool['lo'] + L}",
          flush=True)

    # Trace new tasks capturing raw down_proj inputs & residuals, then project onto ORIGINAL pool's mu_x/sd_x & PCA!
    dev = hs["dev"]
    model, tok, plain, im_end = hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers, beta = hs["layers"], hs["beta"]
    q_list, k_list, m_list, G_list, X_list, R_list = [], [], [], [], [], []
    pruned, total_steps = 0, 0
    for qi_rel, t in enumerate(new_tasks):
        pid = plain.encode(t["prompt"])
        st = _start_of(plain, t["prompt"])
        ref = tok.encode(t["answer"], add_special_tokens=False) + [im_end]
        ids = pid + ref[:-1]
        T_len, K = len(ids), len(ref)
        total_steps += K
        deltas = [torch.zeros(T_len, H, device=dev, requires_grad=True) for _ in layers]
        norms, down_in, handles = [None] * L, [None] * L, []
        for i, li in enumerate(layers):
            def hook(module, inputs, i=i):
                x = inputs[0]
                h = x[0].float()
                norms[i] = h.norm(dim=1).detach()
                down_in[i] = h.detach()
                return (x + deltas[i][None].to(x.dtype),)
            handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
        try:
            with torch.enable_grad():
                o = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=(pca_k > 0))
                pos = torch.arange(len(pid) - 1, T_len, device=dev)
                lg = model.lm_head(o.last_hidden_state[0, pos]).float()
                rt = torch.tensor(ref, device=dev)
                right_lg = lg.gather(1, rt[:, None]).squeeze(1)
                other_lg = lg.clone()
                other_lg.scatter_(1, rt[:, None], -float("inf"))
                ms = right_lg - other_lg.max(dim=1).values
                active_ks = [k for k in range(K) if float(ms[k]) <= a.margin_cutoff]
                pruned += K - len(active_ks)
                step_Gs = [torch.zeros(L, H, dtype=torch.half) for _ in range(K)]
                for idx_k, k in enumerate(active_ks):
                    g = torch.autograd.grad(ms[k], deltas, retain_graph=(idx_k < len(active_ks) - 1))
                    end_pos = len(pid) + k
                    Gk = torch.stack([(beta * norms[i][st:end_pos, None] * g[i][st:end_pos]).sum(0) for i in range(L)])
                    step_Gs[k] = Gk.half().cpu()
                for k in range(K):
                    p_idx = len(pid) - 1 + k
                    q_list.append(base_q + qi_rel)
                    k_list.append(k)
                    m_list.append(float(ms[k].detach().cpu()))
                    G_list.append(step_Gs[k])
                    X_list.append(torch.cat([down_in[i][p_idx] for i in range(L)]).half().cpu())
                    if pca_k > 0:
                        R_list.append(torch.stack([o.hidden_states[li + 1][0, p_idx].detach().half().cpu() for li in layers]))
        finally:
            for h_ in handles:
                h_.remove()
        if (qi_rel + 1) % 100 == 0:
            print(f"  extend: {qi_rel + 1}/{len(new_tasks)} ({pruned}/{total_steps} pruned)", flush=True)
    hs["writer"].close()

    # Apply original pool's exact standardization & PCA bases!
    X_new = ((torch.stack(X_list).float() - pool["mu_x"].float()) / pool["sd_x"].float().clamp_min(1e-6)).clamp(-3.0, 3.0).half()
    Z_new = None
    if pca_k > 0 and R_list:
        R_t = torch.stack(R_list).float()
        Z_cols = []
        for l_idx in range(L):
            b = pool["pca_bases"][l_idx]
            z_l = (((R_t[:, l_idx] - b["mu"].float()) @ b["B"].float()) / b["sd"].float().clamp_min(1e-6)).clamp(-3.0, 3.0)
            Z_cols.append(z_l)
        Z_new = torch.stack(Z_cols, dim=1).half()

    pool["tasks"] = list(pool["tasks"]) + new_tasks
    base_s = len(pool["m0"])
    pool["q"] = torch.cat([pool["q"], torch.tensor(q_list, dtype=torch.long)])
    pool["k"] = torch.cat([pool["k"], torch.tensor(k_list, dtype=torch.long)])
    pool["m0"] = torch.cat([pool["m0"], torch.tensor(m_list, dtype=torch.float32)])
    pool["G"] = torch.cat([pool["G"], torch.stack(G_list)])
    pool["X"] = torch.cat([pool["X"], X_new])
    if Z_new is not None:
        pool["Z"] = torch.cat([pool["Z"], Z_new])

    # Rebuild off and dense padded seq_idx
    n_tot = len(pool["tasks"])
    off = torch.zeros(n_tot + 1, dtype=torch.long)
    off[1:] = torch.bincount(pool["q"], minlength=n_tot).cumsum(0)
    Kmax = int((off[1:] - off[:-1]).max())
    seq_idx = torch.full((n_tot, Kmax), -1, dtype=torch.long)
    for qi in range(n_tot):
        r0, r1 = int(off[qi]), int(off[qi + 1])
        seq_idx[qi, :r1 - r0] = torch.arange(r0, r1)
    pool["off"] = off
    pool["seq_idx"] = seq_idx
    pool["total_steps"] = len(pool["m0"])

    for g in new_groups:
        ix = pool["reserved"][g]
        r_ok = sum(int(float(pool["m0"][int(off[q]):int(off[q + 1])].min()) > 0) for q in ix)
        print(f"  Qwen baseline reserved {g}: {r_ok}/{len(ix)} ({100.0 * r_ok / len(ix):.1f}%)", flush=True)
    torch.save(pool, out)
    print(f"Saved extended pool {out} ({n_tot} tasks, {len(pool['m0'])} steps) in {time.time() - t0:.1f}s", flush=True)


def _eval_colony_surrogate(colony, pool, q_indices, base_m_full=None, chunk=50):
    """Evaluate a ColonyNet on `q_indices` in small chunks (low VRAM) returning net per world (W,)."""
    dev = colony.dev
    L, H, W = colony.L, colony.H, colony.W
    idx_a = colony.alive.nonzero().squeeze(1)
    if len(idx_a) == 0:
        return torch.zeros(W)
    nd, wi = colony.node[idx_a], colony.wid[idx_a]
    lay = nd // H
    net_w = torch.zeros(W, device=dev)
    for c0 in range(0, len(q_indices), chunk):
        qs = q_indices[c0:c0 + chunk]
        sub = _compact_subset(pool, qs, dev)
        Sg = sub["seq_idx"]
        okg = Sg >= 0
        flat_s = Sg[okg]
        x_s = sub["X"][flat_s][:, nd].float().T
        z_s = sub["Z"][flat_s][:, lay, :].float().transpose(0, 1) if sub["Z"] is not None else None
        aq, _ = colony.forward_steps(idx_a, x_s, z_s, return_cache=False)
        sc, _, _ = density_preserving_scales(aq, nd, wi, W, L, H, colony.cfg.node_cap,
                                             colony.cfg.budget_mode, colony.cfg.layer_cap, colony.cfg.global_cap)
        Gs = sub["G"][flat_s][:, nd].float().T
        sh_flat = torch.zeros(W, len(flat_s), device=dev).index_add_(0, wi, colony.cfg.f_scale * aq * sc * Gs)
        shk = torch.zeros(W, len(qs), Sg.shape[1], device=dev)
        shk[:, okg] = sh_flat
        if base_m_full is None:
            mk = sub["m0"][Sg.clamp_min(0)].unsqueeze(0).expand(W, -1, -1)
        else:
            mk = base_m_full[:, sub["uniq"].cpu()][:, Sg.clamp_min(0).cpu()].to(dev)
        v, _, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, okg.unsqueeze(0).expand(W, -1, -1))
        net_w += v.sum(1)
    return net_w.cpu()


def _stack_writes_for_questions(stack, pool, q_indices, dev, chunk=25):
    """Compute prompt-end (per-question) stacked writes D (W, Q, L, H) for a list of (colony, scales) members."""
    L, H = pool["L"], pool["H"]
    W = stack[0][0].W
    # Use the first step (prompt-end) of each question for Writer compatibility
    first_steps = [int(pool["off"][q]) for q in q_indices]
    out = torch.zeros(W, len(q_indices), L, H, device="cpu", dtype=torch.float32)
    for c0 in range(0, len(q_indices), chunk):
        fs = first_steps[c0:c0 + chunk]
        Xc = pool["X"][fs].float().to(dev)
        Zc = pool["Z"][fs].float().to(dev) if pool.get("Z") is not None else None
        Dc = torch.zeros(W, len(fs), L, H, device=dev)
        for col, sc_w in stack:
            for w in range(W):
                if sc_w[w] != 0.0:
                    Dc[w] += float(sc_w[w]) * col.population_writes_on_steps(w, Xc, Zc)
        out[:, c0:c0 + chunk] = Dc.cpu()
    return out


def _stack_step_writes(stack, pool, step_ids, dev, chunk=40):
    """Compute per-step stacked writes D_s (W, N_s, L, H) on CPU for DualSurrogate & homeostasis."""
    L, H = pool["L"], pool["H"]
    W = stack[0][0].W
    out = torch.zeros(W, len(step_ids), L, H, device="cpu", dtype=torch.float32)
    for c0 in range(0, len(step_ids), chunk):
        st = step_ids[c0:c0 + chunk]
        Xc = pool["X"][st].float().to(dev)
        Zc = pool["Z"][st].float().to(dev) if pool.get("Z") is not None else None
        Dc = torch.zeros(W, len(st), L, H, device=dev)
        for col, sc_w in stack:
            for w in range(W):
                if sc_w[w] != 0.0:
                    Dc[w] += float(sc_w[w]) * col.population_writes_on_steps(w, Xc, Zc)
        out[:, c0:c0 + chunk] = Dc.cpu()
    return out


def cmd_sleep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = torch.load(a.pool, weights_only=False)
    L, H, lo = pool["L"], pool["H"], pool["lo"]

    train_groups = a.train_groups.split(",")
    q_train = [i for g in train_groups for i in pool["life"][g]]
    sub = _compact_subset(pool, q_train, dev)
    pca_dim = sub["Z"].shape[2] if sub["Z"] is not None else 0

    sub_path = os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt")
    nbr, cw = graph(lo, L, H, dev) if os.path.exists(sub_path) else (None, None)

    cfg = ColonyConfig(
        L=L, H=H, W=a.worlds, n_max=a.n_max, n0=a.n0, bus_dim=a.bus_dim, pca_dim=pca_dim,
        n_hops=a.n_hops, step_decay=a.step_decay, budget_mode=a.budget_mode,
        layer_cap=a.layer_cap, global_cap=a.global_cap, gate_bias=a.gate_bias,
        channel_credit=a.channel_credit, channel_mode=a.mode, kappa=a.kappa,
        step_credit=a.step_credit,
        margin_noise=a.margin_noise, prio_temp=a.prio_temp, learn_mode=a.learn,
        diagnostic_split=a.diagnostic_split,
    )
    colony = ColonyNet(cfg, device=dev, seed=a.seed, nbr=nbr, cw=cw)
    seq_m = sub["m0"].unsqueeze(0).expand(a.worlds, -1).clone()
    probs = prioritized_question_probs(sub["seq_idx"], seq_m, prio_temp=a.prio_temp, prio_floor=cfg.prio_floor)
    g_sample = torch.Generator(device=dev).manual_seed(a.seed + 101)

    history = []
    for tick in range(1, a.ticks + 1):
        q_batch = torch.multinomial(probs, a.batch, replacement=True, generator=g_sample)
        stats = colony.sleep_tick(q_batch, sub["seq_idx"], sub["G"], seq_m, sub["X"], sub["Z"])
        if tick % a.log_every == 0 or tick == a.ticks:
            prof = colony.layer_profile()
            res_net = {g: round(float(_eval_colony_surrogate(colony, pool, ix).mean()), 1)
                       for g, ix in pool["reserved"].items()}
            entry = dict(tick=tick, elapsed=round(time.time() - t0, 1), **stats,
                         reserved_surrogate=res_net, layer_profile=[round(x, 3) for x in prof])
            history.append(entry)
            print(f"tick {tick:4d} ({entry['elapsed']:5.1f}s) alive={stats['alive']:.0f} "
                  f"norm={stats['mean_layer_norm']:.2f}(max {stats['max_layer_norm']:.2f}) "
                  f"bus_share={stats['bus_credit_abs']:.2f} res_sur={res_net}", flush=True)

    torch.save(colony.state_dict(), out / "colony.pt")
    json.dump(dict(args=vars(a), cfg=cfg.to_dict(), history=history), open(out / "sleep.json", "w"), indent=1)
    print(f"Saved {out / 'colony.pt'} in {time.time() - t0:.1f}s", flush=True)


def cmd_nights(a):
    """Full V2 multi-night Day -> Sleep -> Post-H1 Holdout Verify -> Exact 1-Pass Judge chain!

    Directly replicates the successive nights paradigm (T -> L=mid3 -> Q=archivedq8, always rehearsing C)
    using unrestricted 24-layer ColonyNet with own causal bus + DualSurrogate (Sleep & Fast-Day) + 1-pass exact judge.
    """
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    pool = torch.load(a.pool, weights_only=False)
    L, H, lo, beta = pool["L"], pool["H"], pool["lo"], pool["beta"]
    days = a.days.split(",")
    always = [x for x in a.always.split(",") if x]
    W = a.worlds
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_path = os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt")
    nbr, cw = graph(lo, L, H, dev) if os.path.exists(sub_path) else (None, None)
    pca_dim = pool["Z"].shape[2] if pool.get("Z") is not None else 0

    # Load Qwen once for fast 1-pass anchor Day, Holdout Verify, and Exact Reserved Judge
    hs = load_full_host(pool["tasks"], layers=(lo, lo + L), beta=beta)
    # Precompute Qwen baseline exact verdicts on reserved (from pool m0: 100% exact greedy equivalence)
    res_all = [i for g in pool["groups"] for i in pool["reserved"][g]]
    qwen_res_right = {}
    for g, ix in pool["reserved"].items():
        qwen_res_right[g] = torch.tensor([float(pool["m0"][int(pool["off"][q]):int(pool["off"][q + 1])].min()) > 0
                                          for q in ix], dtype=torch.bool)

    stack = []  # list of (ColonyNet, scale_per_world list[float])
    start_round = 1
    if a.resume_from:
        src = Path(a.resume_from)
        src_rep = json.load(open(src / "nights_report.json"))
        prev_rounds = src_rep["rounds"]
        # Reconstruct exact cumulative post-H1 scales for each previous round's colony
        cum_scales = []
        for rr in prev_rounds:
            sc = list(rr["chosen_scales"])
            cum_scales.append(sc)
            h1 = rr["h1_factors"]
            for s_prev in cum_scales:
                for w in range(W):
                    s_prev[w] *= h1[w]
        for idx_r, rr in enumerate(prev_rounds):
            sd_r = torch.load(src / f"round{rr['round']}_colony.pt", weights_only=False)
            col_r = ColonyNet.from_state_dict(sd_r, device=dev, nbr=nbr, cw=cw)
            stack.append((col_r, cum_scales[idx_r]))
        start_round = len(prev_rounds) + 1
        log(f"Resumed {len(stack)} frozen colonies from {src} (continuing at round {start_round})")

    report = dict(args=vars(a), days=days, always=always, resumed_from=a.resume_from, rounds=[])
    log(f"=== V2 NIGHTS CHAIN ({a.mode}, budget={a.budget_mode}, 24L={L}, W={W}, ticks={a.ticks}, "
        f"n_hops={a.n_hops}, bus={a.bus_dim}, step_decay={a.step_decay}, per_step={a.per_step}, "
        f"step_credit={a.step_credit}, learn={a.learn}, noise={a.margin_noise}, prio={a.prio_temp}) ===")

    for rnd in range(start_round, len(days) + 1):
        day_g = days[rnd - 1]
        rt0 = time.time()
        earlier = [g for g in days[:rnd - 1]] + [g for g in always if g not in days[:rnd - 1] and g != day_g]
        active_groups = [day_g] + earlier
        log(f"\n--- ROUND {rnd}: day={day_g}, rehearsal={earlier} ---")

        # Build balanced day training questions (50% day_g, 50% shared across earlier with guaranteed C quota)
        day_qs = list(pool["life"][day_g])
        rest_qs = []
        for g in earlier:
            rest_qs.extend(pool["life"][g])
        lived_qs = day_qs + rest_qs
        # Question sampling weights: 50% total mass on day_g, 50% split evenly across earlier groups
        group_weight = torch.zeros(len(lived_qs), device=dev)
        if earlier:
            group_weight[:len(day_qs)] = 0.5 / len(day_qs)
            off_q = len(day_qs)
            for g in earlier:
                ng = len(pool["life"][g])
                group_weight[off_q:off_q + ng] = (0.5 / len(earlier)) / ng
                off_q += ng
        else:
            group_weight[:] = 1.0 / len(lived_qs)

        sub_life = _compact_subset(pool, lived_qs, dev)
        uniq_life = sub_life["uniq"].tolist()

        # ---------------- DAY (DualSurrogate Fast-Day calibrated on exact 1-pass anchors) ----------------
        day_t0 = time.time()
        ds = DualSurrogate(pool["seq_idx"], pool["m0"], pool["G"].view(pool["G"].shape[0], L * H), f_scale=1.0)
        if not stack:
            seq_m_life = sub_life["m0"].unsqueeze(0).expand(W, -1).clone()
            gate_stats = dict(gate_ok=True, median_gap_linear=0.0, median_gap_calibrated=0.0,
                              step_agree_linear=1.0, step_agree_calibrated=1.0)
            log(f"  Day {rnd}: clean Qwen baseline (0 stack members), {len(lived_qs)} questions, 0.0s")
        else:
            # Compute linear shifts and norm^2 of frozen stack on lived steps
            D_life = _stack_step_writes(stack, pool, uniq_life, dev)  # (W, N_u, L, H) CPU
            G_u = sub_life["G"].float().cpu()
            lin_life = torch.einsum("wnlh,nlh->wn", D_life, G_u.view(len(uniq_life), L, H))  # (W, N_u)
            norm2_life = D_life.pow(2).sum(dim=3).mean(dim=2)                                # (W, N_u)

            # Exact 1-pass anchor calibration on a stratified subset of lived questions!
            anc_per_g = max(4, a.anchors // len(active_groups))
            anc_local_qs = []
            off_q = 0
            for g in active_groups:
                ng = len(pool["life"][g])
                step_g = max(1, ng // anc_per_g)
                anc_local_qs.extend(range(off_q, off_q + ng, step_g)[:anc_per_g])
                off_q += ng

            anc_step_local, anc_step_orig = [], []
            m_real_anc_list = []
            # Map each anchor question to its exact 1-pass forced_steps margins across ALL W worlds!
            for lq in anc_local_qs:
                q_orig = lived_qs[lq]
                row_loc = [int(s) for s in sub_life["seq_idx"][lq].cpu() if int(s) >= 0]
                row_orig = [uniq_life[s] for s in row_loc]
                anc_step_local.extend(row_loc)
                anc_step_orig.extend(row_orig)
                Dq = D_life[:, row_loc].to(dev) if a.per_step else D_life[:, row_loc[0]].to(dev)
                Fq = torch.ones(W, device=dev)
                st = _start_of(hs["plain"], pool["tasks"][q_orig]["prompt"])
                mk = forced_steps_exact(hs["model"], hs["tok"], hs["plain"], hs["writer"],
                                        pool["tasks"][q_orig], Dq, Fq, st, hs["im_end"])  # (W, K)
                m_real_anc_list.append(mk)
            m_real_anc = torch.cat(m_real_anc_list, dim=1)  # (W, N_anc)
            anc_loc_t = torch.tensor(anc_step_local, dtype=torch.long)
            anc_orig_t = torch.tensor(anc_step_orig, dtype=torch.long)
            gate_stats = ds.calibrate_from_anchors(
                anc_orig_t, lin_life[:, anc_loc_t], norm2_life[:, anc_loc_t], m_real_anc,
                gap_tol=a.gap_tol, agree_tol=a.agree_tol
            )
            # Predict calibrated margins on ALL lived steps, and substitute exact measured m_real on anchors!
            seq_m_cpu = ds.predict_margins(torch.tensor(uniq_life, dtype=torch.long), lin_life, norm2_life)
            seq_m_cpu[:, anc_loc_t] = m_real_anc
            seq_m_life = seq_m_cpu.to(dev)
            del D_life
            log(f"  Day {rnd} (DualSurrogate, {len(anc_local_qs)} exact anchors, {time.time() - day_t0:.1f}s): "
                f"gap lin={gate_stats['median_gap_linear']:.2f}->cal={gate_stats['median_gap_calibrated']:.2f}, "
                f"agree lin={gate_stats['step_agree_linear']:.3f}->cal={gate_stats['step_agree_calibrated']:.3f}, "
                f"gate_ok={gate_stats['gate_ok']}, params={tuple(round(x, 3) for x in gate_stats['params']['__global__'])}")

        # ---------------- NIGHT (V2 Unrestricted 24L Connected ColonyNet Sleep) ----------------
        night_t0 = time.time()
        cfg = ColonyConfig(
            L=L, H=H, W=W, n_max=a.n_max, n0=a.n0, bus_dim=a.bus_dim, pca_dim=pca_dim,
            n_hops=a.n_hops, step_decay=a.step_decay, budget_mode=a.budget_mode,
            layer_cap=a.layer_cap, global_cap=a.global_cap, gate_bias=a.gate_bias,
            channel_credit=a.channel_credit, channel_mode=a.mode, kappa=a.kappa,
            step_credit=a.step_credit,
            margin_noise=a.margin_noise, prio_temp=a.prio_temp, learn_mode=a.learn,
            diagnostic_split=a.diagnostic_split,
        )
        colony = ColonyNet(cfg, device=dev, seed=a.seed + 100 * rnd, nbr=nbr, cw=cw)
        # Combine balanced group weights with prioritized frontier weights!
        prio_w = prioritized_question_probs(sub_life["seq_idx"], seq_m_life,
                                            prio_temp=a.prio_temp, prio_floor=cfg.prio_floor)
        probs = group_weight * prio_w
        probs = probs / probs.sum().clamp_min(1e-12)
        g_sample = torch.Generator(device=dev).manual_seed(a.seed + 1000 * rnd)

        for tick in range(1, a.ticks + 1):
            q_batch = torch.multinomial(probs, a.batch, replacement=True, generator=g_sample)
            stats = colony.sleep_tick(q_batch, sub_life["seq_idx"], sub_life["G"], seq_m_life,
                                      sub_life["X"], sub_life["Z"])
            if tick % a.log_every == 0 or tick == a.ticks:
                log(f"    night {rnd} tick {tick:4d}/{a.ticks} ({time.time() - night_t0:5.1f}s) "
                    f"alive={stats['alive']:.0f} net={stats['net']:+.2f} "
                    f"norm={stats['mean_layer_norm']:.2f}(max {stats['max_layer_norm']:.2f}) "
                    f"bus={stats['bus_credit_abs']:.2f}")

        prof = colony.layer_profile()
        b_early = sum(prof[:11])
        b_mid = sum(prof[11:18])
        b_late = sum(prof[18:])
        log(f"  Night {rnd} emergent 24L distribution: early(0-10)={b_early:.2f}, mid(11-17)={b_mid:.2f}, "
            f"late(18-23)={b_late:.2f}")

        # Free life subset from GPU before verify & judge
        del sub_life, seq_m_life
        torch.cuda.empty_cache()

        # ---------------- CONSOLIDATE: Post-H1 Disjoint Holdout Verify (11-scale screen -> exact 1-pass confirm) ---
        ver_t0 = time.time()
        hold_qs = [q for g in active_groups for q in pool["holdout"][g]]
        hold_g_masks = {}
        off_h = 0
        for g in active_groups:
            nh = len(pool["holdout"][g])
            m_g = torch.zeros(len(hold_qs), dtype=torch.bool)
            m_g[off_h:off_h + nh] = True
            hold_g_masks[g] = m_g
            off_h += nh

        # Compute old stack writes & new colony writes on holdout (per-step if --per-step, else prompt-end)
        sub_h = _compact_subset(pool, hold_qs, torch.device("cpu"))
        uniq_h = sub_h["uniq"].tolist()
        if a.per_step:
            D_new_hs = _stack_step_writes([(colony, [1.0] * W)], pool, uniq_h, dev)  # (W, N_uh, L, H) CPU
            D_old_hs = (_stack_step_writes(stack, pool, uniq_h, dev) if stack else torch.zeros_like(D_new_hs))
            D_new_h, D_old_h = D_new_hs, D_old_hs
            G_hu = sub_h["G"].float().view(len(uniq_h), L, H)
            lin_old_h = torch.einsum("wnlh,nlh->wn", D_old_hs, G_hu)
            lin_new_h = torch.einsum("wnlh,nlh->wn", D_new_hs, G_hu)
            q_of_u = None
        else:
            D_new_h = _stack_writes_for_questions([(colony, [1.0] * W)], pool, hold_qs, dev)  # (W, Qh, L, H) CPU
            D_old_h = (_stack_writes_for_questions(stack, pool, hold_qs, dev) if stack else torch.zeros_like(D_new_h))
            step_to_q = {}
            for lq in range(len(hold_qs)):
                for s_ in sub_h["seq_idx"][lq].tolist():
                    if s_ >= 0:
                        step_to_q[s_] = lq
            q_of_u = torch.tensor([step_to_q[u] for u in range(len(uniq_h))], dtype=torch.long)
            G_hu = sub_h["G"].float().view(len(uniq_h), L, H)
            lin_old_h = torch.einsum("wnlh,nlh->wn", D_old_h[:, q_of_u], G_hu)
            lin_new_h = torch.einsum("wnlh,nlh->wn", D_new_h[:, q_of_u], G_hu)

        def post_h1_factor(s_val):
            D_comb = D_old_h + s_val * D_new_h
            max_l = D_comb.norm(dim=3).mean(dim=1).max(dim=1).values  # (W,)
            return 1.0 / max_l.clamp_min(1.0)

        # Fast 11-scale DualSurrogate screen on holdout
        fine_scales = [round(0.1 * k, 1) for k in range(11)]

        def norm2_fn(s_val):
            c_w = post_h1_factor(s_val)
            D_s = c_w[:, None, None, None] * (D_old_h + s_val * D_new_h)
            n2 = (D_s if a.per_step else D_s[:, q_of_u]).pow(2).sum(dim=3).mean(dim=2)
            return c_w, n2

        ds_h = DualSurrogate(sub_h["seq_idx"], sub_h["m0"], sub_h["G"], f_scale=1.0)
        ds_h.params = dict(ds.params)
        _, cand_scales = ds_h.screen_scales(torch.arange(len(hold_qs)), lin_old_h, lin_new_h, norm2_fn,
                                            fine_scales, group_masks=hold_g_masks)
        cand_scales = sorted(set(cand_scales) | {0.0, 0.5, 1.0})

        # Confirm candidate scales in EXACT 1-pass forced_steps on the disjoint holdout (POST-H1!)
        c_by_s = {s_: post_h1_factor(s_) for s_ in cand_scales}
        right_h = torch.zeros(W, len(cand_scales), len(hold_qs))
        for lq, q_orig in enumerate(hold_qs):
            if a.per_step:
                row_loc = [int(s) for s in sub_h["seq_idx"][lq] if int(s) >= 0]
                D_rows = torch.cat([
                    (c_by_s[s_][:, None, None, None] * (D_old_h[:, row_loc] + s_ * D_new_h[:, row_loc])).to(dev)
                    for s_ in cand_scales
                ], dim=0)
            else:
                D_rows = torch.cat([
                    (c_by_s[s_][:, None, None] * (D_old_h[:, lq] + s_ * D_new_h[:, lq])).to(dev)
                    for s_ in cand_scales
                ], dim=0)
            F_rows = torch.ones(len(D_rows), device=dev)
            st = _start_of(hs["plain"], pool["tasks"][q_orig]["prompt"])
            mk = forced_steps_exact(hs["model"], hs["tok"], hs["plain"], hs["writer"],
                                    pool["tasks"][q_orig], D_rows, F_rows, st, hs["im_end"])
            r_ok = (mk.min(dim=1).values > 0).float()
            right_h[:, :, lq] = r_ok.view(len(cand_scales), W).T

        # Balanced group accuracy across active groups on holdout (prevents C from being drowned out!)
        bal_score = sum(right_h[:, :, gm].mean(dim=2) for gm in hold_g_masks.values()) / len(hold_g_masks)
        chosen = []
        for w in range(W):
            best_si = max(range(len(cand_scales)), key=lambda si: (float(bal_score[w, si]), cand_scales[si]))
            chosen.append(cand_scales[best_si])

        # Apply chosen scale + post-H1 factor uniformly to stack
        stack.append((colony, list(chosen)))
        D_final_h = torch.zeros_like(D_old_h)
        for w in range(W):
            D_final_h[w] = D_old_h[w] + chosen[w] * D_new_h[w]
        max_l_before = D_final_h.norm(dim=3).mean(dim=1).max(dim=1).values
        h1_c = (1.0 / max_l_before.clamp_min(1.0)).tolist()
        for col_m, sc_m in stack:
            for w in range(W):
                sc_m[w] *= h1_c[w]
        log(f"  Consolidate {rnd} ({len(hold_qs)} holdout qs, {time.time() - ver_t0:.1f}s): "
            f"scales={cand_scales}, bal_acc={[round(float(x), 3) for x in bal_score.mean(0)]}, "
            f"chosen_mean={sum(chosen)/W:.2f}, H1_c_mean={sum(h1_c)/W:.2f}")
        torch.save(colony.state_dict(), out / f"round{rnd}_colony.pt")

        # ---------------- EXACT 1-PASS JUDGE ON RESERVED ----------------
        jd_t0 = time.time()
        res_right = torch.zeros(W, len(res_all), dtype=torch.bool)
        res_step_right = [None] * len(res_all)
        if a.per_step:
            sub_r = _compact_subset(pool, res_all, torch.device("cpu"))
            D_res_s = _stack_step_writes(stack, pool, sub_r["uniq"].tolist(), dev)  # (W, N_ur, L, H) CPU
            for lq, q_orig in enumerate(res_all):
                row_loc = [int(s) for s in sub_r["seq_idx"][lq] if int(s) >= 0]
                Dq = D_res_s[:, row_loc].to(dev)
                Fq = torch.ones(W, device=dev)
                st = _start_of(hs["plain"], pool["tasks"][q_orig]["prompt"])
                mk = forced_steps_exact(hs["model"], hs["tok"], hs["plain"], hs["writer"],
                                        pool["tasks"][q_orig], Dq, Fq, st, hs["im_end"])
                res_right[:, lq] = (mk.min(dim=1).values > 0)
                res_step_right[lq] = (mk > 0).cpu()
            del D_res_s
        else:
            D_res = _stack_writes_for_questions(stack, pool, res_all, dev)  # (W, Q_res, L, H) CPU
            for lq, q_orig in enumerate(res_all):
                Dq = D_res[:, lq].to(dev)
                Fq = torch.ones(W, device=dev)
                st = _start_of(hs["plain"], pool["tasks"][q_orig]["prompt"])
                mk = forced_steps_exact(hs["model"], hs["tok"], hs["plain"], hs["writer"],
                                        pool["tasks"][q_orig], Dq, Fq, st, hs["im_end"])
                res_right[:, lq] = (mk.min(dim=1).values > 0)
                res_step_right[lq] = (mk > 0).cpu()
            del D_res

        rnd_res = {}
        tot_net = 0.0
        off_r = 0
        for g, ix in pool["reserved"].items():
            nr = len(ix)
            qr = qwen_res_right[g]
            net_mat = (res_right[:, off_r:off_r + nr].int() - qr.int()[None]).T  # (Q_g, W)
            ws = world_stats(net_mat)
            pq = paired_questions(net_mat, torch.zeros_like(net_mat))
            tot_net += ws["mean"]
            # Per-step token accuracy breakdown (zero extra host passes!)
            max_k = max(int(pool["off"][q + 1] - pool["off"][q]) for q in ix)
            per_k = []
            for k_i in range(max_k):
                q_ok_k, col_ok_k, n_k = 0, torch.zeros(W), 0
                for j_loc, q_orig in enumerate(ix):
                    r0, r1 = int(pool["off"][q_orig]), int(pool["off"][q_orig + 1])
                    if k_i < (r1 - r0):
                        n_k += 1
                        q_ok_k += int(float(pool["m0"][r0 + k_i]) > 0)
                        col_ok_k += res_step_right[off_r + j_loc][:, k_i].float()
                net_k = col_ok_k - q_ok_k
                per_k.append(dict(k=k_i, n=n_k, qwen=q_ok_k, net=round(float(net_k.mean()), 2)))
            rnd_res[g] = dict(
                n=nr, qwen=int(qr.sum()), net=round(ws["mean"], 2), se=round(ws["se"], 2),
                pos=ws["positive"], neg=ws["negative"], p_worlds=ws["p_t"],
                p_questions=pq["p"], q_better=pq["better"], q_worse=pq["worse"],
                per_step=per_k,
            )
            step_str = ""
            if max_k > 2:
                step_str = " | steps: " + ", ".join(f"k{d['k']}:{d['net']:+.1f}/{d['n']}(q={d['qwen']})" for d in per_k)
            log(f"  [Judge R{rnd}] {g:3s} (Qwen {int(qr.sum()):3d}/{nr}): {ws['mean']:+6.1f} ± {ws['se']:.1f} "
                f"({ws['positive']}+/{ws['negative']}-, p_w={ws['p_t']:.2g}, p_q={pq['p']:.2g} "
                f"[{pq['better']}+/{pq['worse']}-]){step_str}")
            off_r += nr
        log(f"  [Judge R{rnd}] TOTAL vs Qwen: {tot_net:+.1f} ({time.time() - jd_t0:.1f}s; round {time.time() - rt0:.1f}s)")

        report["rounds"].append(dict(
            round=rnd, day=day_g, rehearsal=earlier, day_gate=gate_stats,
            layer_profile=[round(x, 4) for x in prof],
            layer_blocks=dict(early=round(b_early, 3), mid=round(b_mid, 3), late=round(b_late, 3)),
            verify_scales=cand_scales, chosen_scales=chosen, h1_factors=h1_c,
            reserved_exact=rnd_res, total_net=round(tot_net, 2),
            elapsed=round(time.time() - rt0, 1),
        ))

    # ---------------- FINAL LIVE SINGLE-PASS HOOK CHECK (World 0, last consolidated colony) ----------------
    hs["writer"].close()
    last_col, last_sc = stack[-1]
    hook = SinglePassColonyHook(hs["model"], last_col, world_j=0, mu_x=pool["mu_x"], sd_x=pool["sd_x"],
                                beta=beta, layers=hs["layers"], f_scale=float(last_sc[0]))
    sp_report = {}
    try:
        for g, ix in pool["reserved"].items():
            c_ok = 0
            for q in ix:
                t = pool["tasks"][q]
                pid = hs["plain"].encode(t["prompt"])
                st = _start_of(hs["plain"], t["prompt"])
                ref = hs["tok"].encode(t["answer"], add_special_tokens=False) + [hs["im_end"]]
                ids = torch.tensor([pid + ref[:-1]], device=dev)
                rt = torch.tensor(ref, device=dev)
                with torch.no_grad():
                    hook.arm(start=st)
                    lg = hs["model"].lm_head(hs["model"].model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]).float()
                    r1 = lg.gather(1, rt[:, None]).squeeze(1)
                    lg.scatter_(1, rt[:, None], -float("inf"))
                    c_ok += int((r1 - lg.max(1).values).min() > 0)
            q_ok = int(qwen_res_right[g].sum())
            sp_report[g] = dict(n=len(ix), qwen=q_ok, single_pass=c_ok, net=c_ok - q_ok)
        log("  [SinglePass live world0, last colony] "
            + ", ".join(f"{g}:{v['net']:+d}" for g, v in sp_report.items())
            + f" | total {sum(v['net'] for v in sp_report.values()):+d}")
    finally:
        hook.close()

    report["single_pass_world0_last"] = sp_report
    report["total_elapsed"] = round(time.time() - t_all, 1)
    json.dump(report, open(out / "nights_report.json", "w"), indent=1)
    log(f"\n=== DONE {out / 'nights_report.json'} in {report['total_elapsed']:.1f}s ===")


def cmd_day_verify(a):
    """Fast-Day anchor calibration + live SinglePassColonyHook exact reserved evaluation."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool = torch.load(a.pool, weights_only=False)
    sd = torch.load(a.colony, weights_only=False)
    L, H, lo, beta = pool["L"], pool["H"], pool["lo"], pool["beta"]
    hs = load_full_host(pool["tasks"], layers=(lo, lo + L), beta=beta)
    dev = hs["dev"]
    colony = ColonyNet.from_state_dict(sd, device=dev)

    hold_all = [i for ix in pool["holdout"].values() for i in ix]
    anchors = hold_all[:min(a.anchors, len(hold_all))]
    seq_idx = pool["seq_idx"]
    seq_G = pool["G"].view(pool["G"].shape[0], L * H)
    ds = DualSurrogate(seq_idx, pool["m0"], seq_G, f_scale=colony.cfg.f_scale)

    anc_steps = [int(s) for q in anchors for s in seq_idx[q] if int(s) >= 0]
    D_anc = colony.population_writes_on_steps(0, pool["X"][anc_steps].float().to(dev),
                                              pool["Z"][anc_steps].float().to(dev) if pool.get("Z") is not None else None)
    lin_anc = (colony.cfg.f_scale * (D_anc.view(len(anc_steps), -1) * seq_G[anc_steps].float().to(dev)).sum(1)).unsqueeze(0)
    norm2_anc = (colony.cfg.f_scale ** 2 * D_anc.pow(2).sum(2).mean(1)).unsqueeze(0)

    m_real_list = []
    pos = 0
    for q in anchors:
        ks = [int(s) for s in seq_idx[q] if int(s) >= 0]
        Dq = D_anc[pos:pos + 1]
        F = torch.tensor([colony.cfg.f_scale], device=dev)
        st = _start_of(hs["plain"], pool["tasks"][q]["prompt"])
        mk = forced_steps_exact(hs["model"], hs["tok"], hs["plain"], hs["writer"], pool["tasks"][q], Dq, F, st, hs["im_end"])
        m_real_list.append(mk[0])
        pos += len(ks)
    m_real_anc = torch.cat(m_real_list).unsqueeze(0).to(dev)
    gate = ds.calibrate_from_anchors(torch.tensor(anc_steps), lin_anc, norm2_anc, m_real_anc)
    print(f"DualSurrogate Trust-Region Gate ({len(anchors)} anchors): "
          f"gap linear={gate['median_gap_linear']:.2f} -> cal={gate['median_gap_calibrated']:.2f}, "
          f"agree linear={gate['step_agree_linear']:.3f} -> cal={gate['step_agree_calibrated']:.3f}, "
          f"gate_ok={gate['gate_ok']}", flush=True)

    hs["writer"].close()
    hook = SinglePassColonyHook(hs["model"], colony, world_j=0, mu_x=pool["mu_x"], sd_x=pool["sd_x"],
                                beta=beta, layers=hs["layers"], f_scale=colony.cfg.f_scale)
    res_report = {}
    try:
        for g, ix in pool["reserved"].items():
            q_right, c_right = 0, 0
            for q in ix:
                t = pool["tasks"][q]
                pid = hs["plain"].encode(t["prompt"])
                st = _start_of(hs["plain"], t["prompt"])
                ref = hs["tok"].encode(t["answer"], add_special_tokens=False) + [hs["im_end"]]
                ids = torch.tensor([pid + ref[:-1]], device=dev)
                rt = torch.tensor(ref, device=dev)
                with torch.no_grad():
                    hook.disarm()
                    lg0 = hs["model"].lm_head(hs["model"].model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]).float()
                    r0 = lg0.gather(1, rt[:, None]).squeeze(1)
                    lg0.scatter_(1, rt[:, None], -float("inf"))
                    q_right += int((r0 - lg0.max(1).values).min() > 0)

                    hook.arm(start=st)
                    lg1 = hs["model"].lm_head(hs["model"].model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]).float()
                    r1 = lg1.gather(1, rt[:, None]).squeeze(1)
                    lg1.scatter_(1, rt[:, None], -float("inf"))
                    c_right += int((r1 - lg1.max(1).values).min() > 0)
            res_report[g] = dict(n=len(ix), qwen=q_right, colony_single_pass=c_right, net=c_right - q_right)
            print(f"  [SinglePass live] {g}: Qwen {q_right}/{len(ix)} -> Colony {c_right}/{len(ix)} "
                  f"(net {c_right - q_right:+d})", flush=True)
    finally:
        hook.close()

    json.dump(dict(gate=gate, reserved_single_pass=res_report, elapsed=round(time.time() - t0, 1)),
              open(out / "day_verify.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("trace")
    p.add_argument("out")
    p.add_argument("--groups", required=True)
    p.add_argument("--layers", default="", help="default empty = ALL layers of the host (0:24)")
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--life-per-group", type=int, default=200)
    p.add_argument("--life-map", default="", help="optional per-group life counts, e.g. C=250")
    p.add_argument("--holdout-per-group", type=int, default=48)
    p.add_argument("--reserved-per-group", type=int, default=200)
    p.add_argument("--reserved-map", default="", help="optional per-group reserved counts, e.g. C=500")
    p.add_argument("--margin-cutoff", type=float, default=8.0)
    p.add_argument("--pca-k", type=int, default=8)

    p = sub.add_parser("extend")
    p.add_argument("out", help="output extended pool_v2.pt path")
    p.add_argument("--pool", required=True, help="base pool_v2.pt to extend")
    p.add_argument("--groups", required=True, help="new groups to trace and append, e.g. Lin=linear")
    p.add_argument("--life-per-group", type=int, default=200)
    p.add_argument("--life-map", default="")
    p.add_argument("--holdout-per-group", type=int, default=48)
    p.add_argument("--reserved-per-group", type=int, default=200)
    p.add_argument("--reserved-map", default="")
    p.add_argument("--margin-cutoff", type=float, default=8.0)

    for name in ("sleep", "nights"):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--pool", required=True)
        if name == "sleep":
            p.add_argument("--train-groups", required=True)
        else:
            p.add_argument("--days", required=True, help="comma-separated successive day groups, e.g. T,L,Q,Lin")
            p.add_argument("--always", default="C", help="comma-separated always-rehearsed groups")
            p.add_argument("--resume-from", default="", help="resume a previous nights run directory (loads R1..Rk stack)")
            p.add_argument("--per-step", action="store_true",
                           help="execute true per-step writes D(k) at each generation step k in Day, Verify & Judge")
            p.add_argument("--anchors", type=int, default=32, help="exact 1-pass anchor questions for DualSurrogate")
            p.add_argument("--gap-tol", type=float, default=1.0)
            p.add_argument("--agree-tol", type=float, default=0.92)
        p.add_argument("--mode", default="live", choices=("live", "cut", "shuffle", "no_credit"))
        p.add_argument("--budget-mode", default="global", choices=("global", "per_layer"))
        p.add_argument("--worlds", type=int, default=16)
        p.add_argument("--n-max", type=int, default=4096)
        p.add_argument("--n0", type=int, default=2048)
        p.add_argument("--bus-dim", type=int, default=8)
        p.add_argument("--n-hops", type=int, default=2)
        p.add_argument("--step-decay", type=float, default=0.0)
        p.add_argument("--layer-cap", type=float, default=1.0)
        p.add_argument("--global-cap", type=float, default=1.0)
        p.add_argument("--gate-bias", type=float, default=1.5)
        p.add_argument("--channel-credit", type=float, default=0.4)
        p.add_argument("--step-credit", type=float, default=0.0,
                       help="bounded partial-step credit weight on still-failing multi-token questions (e.g. 0.3)")
        p.add_argument("--kappa", type=float, default=120.0)
        p.add_argument("--margin-noise", type=float, default=0.15)
        p.add_argument("--prio-temp", type=float, default=1.5)
        p.add_argument("--learn", default="none", choices=("none", "lamarck"))
        p.add_argument("--diagnostic-split", type=int, default=-1)
        p.add_argument("--ticks", type=int, default=1500)
        p.add_argument("--batch", type=int, default=24)
        p.add_argument("--log-every", type=int, default=300)
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("day-verify")
    p.add_argument("out")
    p.add_argument("--pool", required=True)
    p.add_argument("--colony", required=True)
    p.add_argument("--anchors", type=int, default=32)

    a = ap.parse_args()
    {"trace": cmd_trace, "extend": cmd_extend, "sleep": cmd_sleep, "nights": cmd_nights, "day-verify": cmd_day_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
