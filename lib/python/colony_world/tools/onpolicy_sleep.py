"""Task-agnostic On-Policy Day-Replay & Reasoning Consolidation for V2 Connected Colonies.

Implements the general production-style Day -> Sleep -> Free-Greedy Judge loop without any
task-specific scratchpad templates or intermediate parsers:
  1. `collect`: Simulates Day / production serving on `life` prompts using a generic reasoning
     instruction, keeps verified self-generated traces (closest-to-greedy successful rollouts),
     and applies automatic bifurcation pruning (`m_0 <= margin_cutoff`, keeping all `m_0 <= 0`)
     so ~90% of already-greedy prose is pruned before Sleep.
  2. `run`: Runs fast 24L V2 `ColonyNet` Sleep (`step_credit` / `prefix_credit`, `live` vs `cut`,
     rehearsing general safeguard `C`), selects per-world consolidation scale on disjoint `holdout`
     via REAL batched free autoregressive greedy generation (`SinglePassColonyHook`), and judges
     ALL worlds on unseen `reserved` target + `C` questions via REAL free greedy generation.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))

from colony_world.colony_net import ColonyConfig, ColonyNet  # noqa: E402
from colony_world.dual_surrogate import SinglePassColonyHook, prioritized_question_probs  # noqa: E402
from colony_world.tools.colony_sleep import LIFE_START, _start_of, load_full_host  # noqa: E402
from colony_world.tools.parasite_judge import paired_questions, world_stats  # noqa: E402
from colony_world.tools.parasite_ps1 import graph  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

DEFAULT_COT_SUFFIX = "Be concise (2-3 short lines, no LaTeX). End with 'Answer: <number>'."
DEFAULT_C_FAMS = ["table1", "add2", "compare2", "update2last", "update2first"]


def apply_reasoning_prompt(prompt: str, suffix: str) -> str:
    if "Answer with the number only." in prompt:
        return prompt.replace("Answer with the number only.", suffix)
    return prompt.rstrip() + " " + suffix


def extract_final_answer(text: str, direct: bool = False) -> str:
    """Task-agnostic final-answer extractor (exact strip for direct, 'Answer: ...' or last number for reasoning)."""
    s = text.strip()
    if direct:
        return s
    m = re.findall(r"Answer\s*:\s*([+-]?\d+)", s, flags=re.IGNORECASE)
    if m:
        return str(int(m[-1]))
    nums = re.findall(r"(?<![\w])([+-]?\d+)(?![\w])", s)
    return str(int(nums[-1])) if nums else ""


def _batched_greedy_eval(model, tok, plain, tasks, im_end, dev, hook=None, direct=False,
                         max_new_tokens=128, batch_size=50):
    """Run real batched autoregressive greedy generation (optionally with live SinglePassColonyHook).

    Returns:
        right: (Q,) bool tensor
        texts: list[str]
        lens:  list[int]
    """
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts_rel = [_start_of(plain, t["prompt"]) for t in tasks]
    right = torch.zeros(len(tasks), dtype=torch.bool)
    texts, lens = [], []

    for i0 in range(0, len(tasks), batch_size):
        b = enc[i0:i0 + batch_size]
        st_b = starts_rel[i0:i0 + batch_size]
        mx = max(len(x) for x in b)
        inp = torch.full((len(b), mx), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros_like(inp)
        st_row = torch.zeros(len(b), dtype=torch.long, device=dev)
        for j, x in enumerate(b):
            pad_len = mx - len(x)
            inp[j, pad_len:] = torch.tensor(x, device=dev)
            attn[j, pad_len:] = 1
            st_row[j] = pad_len + st_b[j]
        if hook is not None:
            hook.arm(start=st_row)
        with torch.no_grad():
            out = model.generate(
                input_ids=inp, attention_mask=attn, max_new_tokens=max_new_tokens,
                do_sample=False, eos_token_id=im_end, pad_token_id=pad_id,
            )
        if hook is not None:
            hook.disarm()
        for j in range(len(b)):
            seq = out[j, mx:].tolist()
            if im_end in seq:
                seq = seq[:seq.index(im_end) + 1]
            lens.append(len(seq))
            txt = tok.decode(seq, skip_special_tokens=True)
            texts.append(txt)
            pred = extract_final_answer(txt, direct=direct)
            right[i0 + j] = (pred == tasks[i0 + j]["answer"])
    return right, texts, lens


def _token_margins_no_grad(model, pid, ref, dev):
    ids = torch.tensor([pid + ref[:-1]], device=dev)
    rt = torch.tensor(ref, device=dev)
    with torch.no_grad():
        lg = model.lm_head(model.model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]).float()
        r1 = lg.gather(1, rt[:, None]).squeeze(1)
        lg.scatter_(1, rt[:, None], -float("inf"))
        return (r1 - lg.max(1).values).cpu()


def cmd_collect(a):
    """Collect on-policy reasoning traces on `life`, prune to critical bifurcations, and trace 24L V2 pool."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    target_fams = a.target.split("+")
    c_fams = a.c_fams.split("+")

    def wrap_cot(ts):
        out_ts = []
        for t in ts:
            t2 = dict(t)
            t2["prompt"] = apply_reasoning_prompt(t["prompt"], a.cot_suffix)
            out_ts.append(t2)
        return out_ts

    life_r = wrap_cot(stream("life", target_fams, a.life_target, start=LIFE_START))
    hold_r = wrap_cot(stream("life", target_fams, a.holdout, start=LIFE_START + 1000))
    res_r = wrap_cot(stream("confirmation", target_fams, a.reserved_target, start=3000))

    life_c = stream("life", c_fams, a.life_c, start=LIFE_START)
    hold_c = stream("life", c_fams, a.holdout, start=LIFE_START + 1000)
    res_c = stream("confirmation", c_fams, a.reserved_c, start=3000)

    hs = load_full_host(life_r + life_c, layers=(0, 24), beta=a.beta)
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers, L, H, beta = hs["layers"], hs["L"], hs["H"], hs["beta"]
    hs["writer"].close()
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # 1. Baseline free greedy on holdout & reserved (target + C)
    print(f"On-policy Day collect: evaluating Qwen greedy baselines...", flush=True)
    hold_r_base, _, hold_r_lens = _batched_greedy_eval(model, tok, plain, hold_r, im_end, dev, direct=False,
                                                       max_new_tokens=a.max_new_tokens, batch_size=24)
    res_r_base, res_r_txts, res_r_lens = _batched_greedy_eval(model, tok, plain, res_r, im_end, dev, direct=False,
                                                              max_new_tokens=a.max_new_tokens, batch_size=50)
    hold_c_base, _, _ = _batched_greedy_eval(model, tok, plain, hold_c, im_end, dev, direct=True,
                                             max_new_tokens=8, batch_size=48)
    res_c_base, _, _ = _batched_greedy_eval(model, tok, plain, res_c, im_end, dev, direct=True,
                                            max_new_tokens=8, batch_size=100)
    print(f"  Qwen greedy baseline: R holdout={int(hold_r_base.sum())}/{len(hold_r)}, "
          f"R reserved={int(res_r_base.sum())}/{len(res_r)} (avg_len={sum(res_r_lens)/len(res_r_lens):.1f}) | "
          f"C holdout={int(hold_c_base.sum())}/{len(hold_c)}, C reserved={int(res_c_base.sum())}/{len(res_c)} "
          f"[{time.time() - t0:.1f}s]", flush=True)

    # 2. On-policy Day on `life_r` (or external same-family teacher traces if --teacher-traces is passed)
    enc_life_r = [plain.encode(t["prompt"]) for t in life_r]
    life_r_refs = [None] * len(life_r)
    n_greedy_ok, n_sample_disc, n_teacher_used = 0, 0, 0

    teacher_map = {}
    if a.teacher_traces:
        raw_t = json.load(open(a.teacher_traces, encoding="utf-8"))
        for row in raw_t:
            if row.get("ok") and row.get("text"):
                teacher_map[int(row["q"])] = row["text"]
        print(f"  Loaded {len(teacher_map)} verified teacher traces from {a.teacher_traces} (mode={a.teacher_mode})", flush=True)

    if a.teacher_traces and a.teacher_mode == "raw":
        # Pure off-policy teacher traces *tal cual* (exact test of same-family style tax!)
        for qi in range(len(life_r)):
            if qi in teacher_map:
                life_r_refs[qi] = tok.encode(teacher_map[qi], add_special_tokens=False) + [im_end]
                n_teacher_used += 1
        fail_qs = []
    else:
        print(f"  Sampling on-policy traces on {len(life_r)} life questions (N={a.samples}, T={a.temperature})...", flush=True)
        g_right, g_txts, g_lens = _batched_greedy_eval(model, tok, plain, life_r, im_end, dev, direct=False,
                                                       max_new_tokens=a.max_new_tokens, batch_size=50)
        for qi in range(len(life_r)):
            if bool(g_right[qi]):
                n_greedy_ok += 1
                life_r_refs[qi] = tok.encode(g_txts[qi], add_special_tokens=False) + [im_end]

        # Sample ONLY on greedy failures (just like production retry/exploration, saves GPU time!)
        fail_qs = [qi for qi in range(len(life_r)) if not bool(g_right[qi])]
        N = a.samples
        for i0 in range(0, len(fail_qs), 10):
            chunk_q = fail_qs[i0:i0 + 10]
            b = [enc_life_r[qi] for qi in chunk_q]
            mx = max(len(x) for x in b)
            rep = [x for x in b for _ in range(N)]
            inp = torch.full((len(rep), mx), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros_like(inp)
            for j, x in enumerate(rep):
                inp[j, mx - len(x):] = torch.tensor(x, device=dev)
                attn[j, mx - len(x):] = 1
            torch.manual_seed(a.seed + i0)
            with torch.no_grad():
                out_g = model.generate(
                    input_ids=inp, attention_mask=attn, max_new_tokens=a.max_new_tokens,
                    do_sample=True, temperature=a.temperature, top_p=0.95,
                    eos_token_id=im_end, pad_token_id=pad_id,
                )
            for bi, qi in enumerate(chunk_q):
                cands = []
                for r in range(N):
                    seq = out_g[bi * N + r, mx:].tolist()
                    if im_end in seq:
                        seq = seq[:seq.index(im_end) + 1]
                    txt = tok.decode(seq, skip_special_tokens=True)
                    if extract_final_answer(txt, direct=False) == life_r[qi]["answer"]:
                        if not seq or seq[-1] != im_end:
                            seq = seq + [im_end]
                        ms = _token_margins_no_grad(model, enc_life_r[qi], seq, dev)
                        cands.append((int((ms <= 0).sum()), -float(ms.clamp_max(0).sum()), len(seq), seq))
                if cands:
                    cands.sort(key=lambda x: (x[0], x[1], x[2]))
                    life_r_refs[qi] = cands[0][3]
                    n_sample_disc += 1
                elif a.teacher_traces and a.teacher_mode == "fallback" and qi in teacher_map:
                    life_r_refs[qi] = tok.encode(teacher_map[qi], add_special_tokens=False) + [im_end]
                    n_teacher_used += 1

    kept_r = [(life_r[qi], life_r_refs[qi]) for qi in range(len(life_r)) if life_r_refs[qi] is not None]
    print(f"  Day yield: greedy={n_greedy_ok}/{len(life_r)}, sampled={n_sample_disc}/{len(fail_qs)}, "
          f"teacher={n_teacher_used}, total_kept={len(kept_r)}/{len(life_r)} ({100*len(kept_r)/len(life_r):.1f}%) "
          f"[{time.time() - t0:.1f}s]", flush=True)

    # 3. Single-pass 24L trace with AUTOMATIC BIFURCATION PRUNING + causal layer-input PCA-8!
    # We store ONLY the critical active steps per trace (all m0<=0 bifurcations + tightest frontier <= margin_cutoff,
    # capped at max_steps_r per reasoning trace, preserving causal token order k0 < k1 < ...).
    train_items = []
    for t, ref in kept_r:
        train_items.append(("R", t, ref, a.margin_cutoff_r, a.max_steps_r))
    for t in life_c:
        ref_c = tok.encode(t["answer"], add_special_tokens=False) + [im_end]
        train_items.append(("C", t, ref_c, 8.0, 8))

    q_list, k_list, m_list, G_list, X_list, R_list = [], [], [], [], [], []
    life_idx = {"R": [], "C": []}
    tot_raw_toks, tot_kept_steps, tot_neg_bifs = 0, 0, 0
    for qi, (grp, t, ref, m_cut, max_s) in enumerate(train_items):
        life_idx[grp].append(qi)
        pid = plain.encode(t["prompt"])
        st = _start_of(plain, t["prompt"])
        ids = pid + ref[:-1]
        T_len, K = len(ids), len(ref)
        if grp == "R":
            tot_raw_toks += K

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
                o = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=(a.pca_k > 0))
                pos = torch.arange(len(pid) - 1, T_len, device=dev)
                lg = model.lm_head(o.last_hidden_state[0, pos]).float()
                rt = torch.tensor(ref, device=dev)
                right_lg = lg.gather(1, rt[:, None]).squeeze(1)
                other_lg = lg.clone()
                other_lg.scatter_(1, rt[:, None], -float("inf"))
                ms = right_lg - other_lg.max(dim=1).values

                # Automatic bifurcation pruning: keep ALL m<=0 first, then lowest margins <= m_cut up to max_s
                ms_cpu = ms.detach().cpu()
                neg_ks = [k for k in range(K) if float(ms_cpu[k]) <= 0.0]
                pos_cand = sorted([k for k in range(K) if 0.0 < float(ms_cpu[k]) <= m_cut],
                                  key=lambda k: float(ms_cpu[k]))
                if len(neg_ks) >= max_s:
                    # Keep the first max_s failing bifurcations in causal order
                    active_ks = neg_ks[:max_s]
                else:
                    active_ks = sorted(neg_ks + pos_cand[:max_s - len(neg_ks)])
                if not active_ks:
                    # Always keep the single lowest-margin step so the trace is represented
                    active_ks = [int(ms_cpu.argmin())]
                if grp == "R":
                    tot_kept_steps += len(active_ks)
                    tot_neg_bifs += len(neg_ks)

                for idx_k, k in enumerate(active_ks):
                    g = torch.autograd.grad(ms[k], deltas, retain_graph=(idx_k < len(active_ks) - 1))
                    end_pos = len(pid) + k
                    Gk = torch.stack([(beta * norms[i][st:end_pos, None] * g[i][st:end_pos]).sum(0) for i in range(L)])
                    p_idx = len(pid) - 1 + k
                    q_list.append(qi)
                    k_list.append(k)
                    m_list.append(float(ms_cpu[k]))
                    G_list.append(Gk.half().cpu())
                    X_list.append(torch.cat([down_in[i][p_idx] for i in range(L)]).half().cpu())
                    if a.pca_k > 0:
                        # Strictly causal layer INPUT hidden_states[li] (matches SinglePassColonyHook 100%!)
                        R_list.append(torch.stack([o.hidden_states[li][0, p_idx].detach().half().cpu() for li in layers]))
        finally:
            for h_ in handles:
                h_.remove()
        if (qi + 1) % 100 == 0 or qi == len(train_items) - 1:
            print(f"  trace: {qi + 1}/{len(train_items)} (R pruned {tot_raw_toks - tot_kept_steps}/{tot_raw_toks} toks, "
                  f"avg kept={tot_kept_steps/max(len(life_idx['R']), 1):.1f}, avg bifs={tot_neg_bifs/max(len(life_idx['R']), 1):.1f})",
                  flush=True)

    # Standardize X and compute causal layer-input PCA-k bases
    X_raw = torch.stack(X_list).float()
    mu_x = X_raw.mean(dim=0)
    sd_x = X_raw.std(dim=0).clamp_min(1e-6)
    X_norm = ((X_raw - mu_x) / sd_x).clamp(-3.0, 3.0).half()

    Z_norm, pca_bases = None, None
    if a.pca_k > 0 and R_list:
        R_t = torch.stack(R_list).float()  # (N_s, L, d_model)
        Z_cols, pca_bases = [], []
        for l_idx in range(L):
            rl = R_t[:, l_idx, :]
            mu_l = rl.mean(dim=0)
            rc = rl - mu_l
            _, _, Vt = torch.linalg.svd(rc, full_matrices=False)
            B = Vt[:a.pca_k].T.contiguous()
            proj = rc @ B
            sd_l = proj.std(dim=0).clamp_min(1e-6)
            Z_cols.append((proj / sd_l).clamp(-3.0, 3.0))
            pca_bases.append(dict(mu=mu_l.half(), B=B.half(), sd=sd_l.half()))
        Z_norm = torch.stack(Z_cols, dim=1).half()

    n_q = len(train_items)
    q_t = torch.tensor(q_list, dtype=torch.long)
    off = torch.zeros(n_q + 1, dtype=torch.long)
    off[1:] = torch.bincount(q_t, minlength=n_q).cumsum(0)
    Kmax = int((off[1:] - off[:-1]).max())
    seq_idx = torch.full((n_q, Kmax), -1, dtype=torch.long)
    for qi in range(n_q):
        r0, r1 = int(off[qi]), int(off[qi + 1])
        seq_idx[qi, :r1 - r0] = torch.arange(r0, r1)

    pool = dict(
        lo=0, L=L, H=H, beta=beta, cot_suffix=a.cot_suffix, max_new_tokens=a.max_new_tokens,
        target_fams=target_fams, c_fams=c_fams,
        life_idx=life_idx,
        q=q_t, k=torch.tensor(k_list, dtype=torch.long),
        m0=torch.tensor(m_list, dtype=torch.float32),
        G=torch.stack(G_list), X=X_norm, mu_x=mu_x.half(), sd_x=sd_x.half(),
        Z=Z_norm, pca_bases=pca_bases, off=off, seq_idx=seq_idx,
        hold_r=hold_r, hold_c=hold_c, res_r=res_r, res_c=res_c,
        qwen_base=dict(
            hold_r=hold_r_base, hold_c=hold_c_base, res_r=res_r_base, res_c=res_c_base,
            res_r_avg_len=round(sum(res_r_lens) / len(res_r_lens), 1),
            res_r_sample_txts=res_r_txts[:5],
        ),
        day_stats=dict(
            life_total=len(life_r), greedy_ok=n_greedy_ok, newly_discovered=n_sample_disc,
            kept_total=len(kept_r), raw_toks=tot_raw_toks, kept_steps=tot_kept_steps,
            neg_bifs=tot_neg_bifs,
        ),
    )
    torch.save(pool, out / "onpolicy_pool.pt")
    print(f"Saved {out / 'onpolicy_pool.pt'} ({n_q} train qs, {len(m_list)} pruned steps) in {time.time() - t0:.1f}s",
          flush=True)


def cmd_run(a):
    """Run V2 Sleep on the collected on-policy pool, verify on disjoint holdout, and judge in FREE GREEDY mode."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    pool = torch.load(a.pool, weights_only=False)
    L, H, beta = pool["L"], pool["H"], pool["beta"]
    W = a.worlds
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_path = os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt")
    nbr, cw = graph(0, L, H, dev) if os.path.exists(sub_path) else (None, None)
    pca_dim = pool["Z"].shape[2] if pool.get("Z") is not None else 0

    log(f"=== ON-POLICY V2 SLEEP ({a.mode}, 24L, W={W}, ticks={a.ticks}, step_decay={a.step_decay}, "
        f"step_credit={a.step_credit}, prefix_credit={a.prefix_credit}, learn={a.learn}, pca={pca_dim}) ===")

    # ---------------- 1. SLEEP (GPU vectorized ColonyNet) ----------------
    st0 = time.time()
    seq_idx = pool["seq_idx"].to(dev)
    G_gpu = pool["G"].view(pool["G"].shape[0], L * H).to(dev)
    X_gpu = pool["X"].to(dev)
    Z_gpu = pool["Z"].to(dev) if pool.get("Z") is not None else None
    seq_m = pool["m0"].to(dev).unsqueeze(0).expand(W, -1).clone()

    # Balanced 50/50 group weight (R reasoning vs C general safeguard) * prioritized frontier weight
    n_q = seq_idx.shape[0]
    gw = torch.zeros(n_q, device=dev)
    r_ix, c_ix = pool["life_idx"]["R"], pool["life_idx"]["C"]
    gw[r_ix] = 0.5 / len(r_ix)
    gw[c_ix] = 0.5 / len(c_ix)
    prio_w = prioritized_question_probs(seq_idx, seq_m, prio_temp=a.prio_temp, prio_floor=0.15)
    probs = (gw * prio_w)
    probs = probs / probs.sum().clamp_min(1e-12)

    cfg = ColonyConfig(
        L=L, H=H, W=W, n_max=a.n_max, n0=a.n0, bus_dim=a.bus_dim, pca_dim=pca_dim,
        n_hops=a.n_hops, step_decay=a.step_decay, budget_mode="global",
        layer_cap=1.0, global_cap=1.0, gate_bias=1.5,
        channel_credit=a.channel_credit, channel_mode=a.mode, kappa=a.kappa,
        step_credit=a.step_credit, prefix_credit=a.prefix_credit,
        margin_noise=a.margin_noise, prio_temp=a.prio_temp, learn_mode=a.learn,
    )
    colony = ColonyNet(cfg, device=dev, seed=a.seed, nbr=nbr, cw=cw)
    g_sample = torch.Generator(device=dev).manual_seed(a.seed + 101)

    for tick in range(1, a.ticks + 1):
        qb = torch.multinomial(probs, a.batch, replacement=True, generator=g_sample)
        stats = colony.sleep_tick(qb, seq_idx, G_gpu, seq_m, X_gpu, Z_gpu)
        if tick % a.log_every == 0 or tick == a.ticks:
            log(f"  sleep tick {tick:4d}/{a.ticks} ({time.time() - st0:5.1f}s) alive={stats['alive']:.0f} "
                f"net={stats['net']:+.2f} norm={stats['mean_layer_norm']:.2f}(max {stats['max_layer_norm']:.2f}) "
                f"bus={stats['bus_credit_abs']:.2f}")

    prof = colony.layer_profile()
    b_early, b_mid, b_late = sum(prof[:11]), sum(prof[11:18]), sum(prof[18:])
    log(f"  Emergent 24L distribution: early={b_early:.2f}, mid={b_mid:.2f}, late={b_late:.2f} (sleep {time.time()-st0:.1f}s)")
    torch.save(colony.state_dict(), out / "colony.pt")

    del seq_idx, G_gpu, X_gpu, Z_gpu, seq_m
    torch.cuda.empty_cache()

    # ---------------- 2. DISJOINT HOLDOUT SCALE SELECTION (REAL FREE GREEDY GENERATION!) ----------------
    vt0 = time.time()
    hs = load_full_host(pool["hold_r"] + pool["hold_c"], layers=(0, L), beta=beta)
    model, tok, plain, im_end = hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    hs["writer"].close()

    q_hold_r = pool["qwen_base"]["hold_r"]
    q_hold_c = pool["qwen_base"]["hold_c"]
    base_bal = 0.5 * float(q_hold_r.float().mean()) + 0.5 * float(q_hold_c.float().mean())
    scales = [float(x) for x in a.verify_scales.split(",")]
    chosen_scales = []
    hold_scores = []

    for w in range(W):
        hook = SinglePassColonyHook(model, colony, world_j=w, mu_x=pool["mu_x"], sd_x=pool["sd_x"],
                                    beta=beta, layers=hs["layers"], f_scale=1.0, pca_bases=pool.get("pca_bases"))
        try:
            best_s, best_sc = 0.0, base_bal
            w_sc = {0.0: round(base_bal, 4)}
            for s_val in scales:
                if s_val == 0.0:
                    continue
                hook.f_scale = s_val
                hr, _, _ = _batched_greedy_eval(model, tok, plain, pool["hold_r"], im_end, dev, hook=hook,
                                                direct=False, max_new_tokens=pool["max_new_tokens"], batch_size=24)
                hc, _, _ = _batched_greedy_eval(model, tok, plain, pool["hold_c"], im_end, dev, hook=hook,
                                                direct=True, max_new_tokens=8, batch_size=48)
                bal = 0.5 * float(hr.float().mean()) + 0.5 * float(hc.float().mean())
                w_sc[s_val] = round(bal, 4)
                if bal > best_sc or (bal == best_sc and s_val > best_s):
                    best_sc, best_s = bal, s_val
            chosen_scales.append(best_s)
            hold_scores.append(w_sc)
        finally:
            hook.close()
    log(f"  Holdout FREE-GREEDY verify ({time.time() - vt0:.1f}s): base_bal={base_bal:.3f}, "
        f"chosen_scales={chosen_scales} (mean={sum(chosen_scales)/W:.2f})")

    # ---------------- 3. EXACT RESERVED FREE AUTOREGRESSIVE GREEDY JUDGE (ALL W WORLDS!) ----------------
    jt0 = time.time()
    q_res_r = pool["qwen_base"]["res_r"]
    q_res_c = pool["qwen_base"]["res_c"]
    res_r_right = torch.zeros(W, len(pool["res_r"]), dtype=torch.bool)
    res_c_right = torch.zeros(W, len(pool["res_c"]), dtype=torch.bool)
    res_r_mean_lens = []
    best_w = max(range(W), key=lambda w: max(hold_scores[w].values()))
    champion_examples = []

    for w in range(W):
        if chosen_scales[w] == 0.0:
            res_r_right[w] = q_res_r
            res_c_right[w] = q_res_c
            res_r_mean_lens.append(pool["qwen_base"]["res_r_avg_len"])
            continue
        hook = SinglePassColonyHook(model, colony, world_j=w, mu_x=pool["mu_x"], sd_x=pool["sd_x"],
                                    beta=beta, layers=hs["layers"], f_scale=chosen_scales[w],
                                    pca_bases=pool.get("pca_bases"))
        try:
            rr, txts_r, lens_r = _batched_greedy_eval(model, tok, plain, pool["res_r"], im_end, dev, hook=hook,
                                                      direct=False, max_new_tokens=pool["max_new_tokens"], batch_size=50)
            rc, _, _ = _batched_greedy_eval(model, tok, plain, pool["res_c"], im_end, dev, hook=hook,
                                            direct=True, max_new_tokens=8, batch_size=100)
            res_r_right[w] = rr
            res_c_right[w] = rc
            res_r_mean_lens.append(round(sum(lens_r) / len(lens_r), 1))
            if w == best_w:
                for qi in range(len(pool["res_r"])):
                    if bool(rr[qi]) and not bool(q_res_r[qi]) and len(champion_examples) < 3:
                        champion_examples.append(dict(
                            q=qi, prompt=pool["res_r"][qi]["prompt"], gold=pool["res_r"][qi]["answer"],
                            colony_gen=txts_r[qi],
                        ))
        finally:
            hook.close()

    net_r = (res_r_right.int() - q_res_r.int()[None]).T  # (Q_r, W)
    net_c = (res_c_right.int() - q_res_c.int()[None]).T  # (Q_c, W)
    ws_r, pq_r = world_stats(net_r), paired_questions(net_r, torch.zeros_like(net_r))
    ws_c, pq_c = world_stats(net_c), paired_questions(net_c, torch.zeros_like(net_c))
    tot = ws_r["mean"] + ws_c["mean"]

    # Holdout-selected deployable champion w* (chosen strictly by disjoint holdout score!)
    champ_r = int(res_r_right[best_w].sum())
    champ_c = int(res_c_right[best_w].sum())
    champ_r_net = champ_r - int(q_res_r.sum())
    champ_c_net = champ_c - int(q_res_c.sum())
    champ_hold = max(hold_scores[best_w].values())
    per_world_res = [
        dict(w=w, scale=chosen_scales[w], hold_bal=max(hold_scores[w].values()),
             R_net=int(res_r_right[w].sum()) - int(q_res_r.sum()),
             C_net=int(res_c_right[w].sum()) - int(q_res_c.sum()),
             len_R=res_r_mean_lens[w])
        for w in range(W)
    ]

    log(f"  [FREE-GREEDY Judge] R (Qwen {int(q_res_r.sum()):3d}/{len(pool['res_r'])}, len {pool['qwen_base']['res_r_avg_len']} -> "
        f"{sum(res_r_mean_lens)/W:.1f}): {ws_r['mean']:+6.1f} ± {ws_r['se']:.1f} "
        f"({ws_r['positive']}+/{ws_r['negative']}-, p_w={ws_r['p_t']:.2g}, p_q={pq_r['p']:.2g} "
        f"[{pq_r['better']}+/{pq_r['worse']}-])")
    log(f"  [FREE-GREEDY Judge] C (Qwen {int(q_res_c.sum()):3d}/{len(pool['res_c'])}): {ws_c['mean']:+6.1f} ± {ws_c['se']:.1f} "
        f"({ws_c['positive']}+/{ws_c['negative']}-, p_w={ws_c['p_t']:.2g}, p_q={pq_c['p']:.2g} "
        f"[{pq_c['better']}+/{pq_c['worse']}-])")
    log(f"  [FREE-GREEDY Judge] TOTAL vs Qwen: {tot:+.1f} (judge {time.time()-jt0:.1f}s; total {time.time()-t_all:.1f}s)")
    log(f"  [Holdout Champion w*={best_w}] s={chosen_scales[best_w]}, hold_bal={champ_hold:.3f} -> "
        f"R={champ_r}/{len(pool['res_r'])} ({champ_r_net:+d}, {100*champ_r/len(pool['res_r']):.1f}%, len={res_r_mean_lens[best_w]}) | "
        f"C={champ_c}/{len(pool['res_c'])} ({champ_c_net:+d}, {100*champ_c/len(pool['res_c']):.1f}%) | "
        f"TOTAL={champ_r_net + champ_c_net:+d}")
    if champion_examples:
        log(f"  Sample rescued unseen reserved trace (w*={best_w}): {champion_examples[0]['colony_gen']!r} (gold={champion_examples[0]['gold']})")

    rep = dict(
        args=vars(a),
        layer_blocks=dict(early=round(b_early, 3), mid=round(b_mid, 3), late=round(b_late, 3)),
        chosen_scales=chosen_scales, hold_scores=hold_scores,
        res_r_mean_lens=res_r_mean_lens,
        per_world_reserved=per_world_res,
        holdout_champion=dict(
            w=best_w, scale=chosen_scales[best_w], hold_bal=champ_hold,
            R_right=champ_r, R_net=champ_r_net, R_pct=round(100 * champ_r / len(pool["res_r"]), 2),
            C_right=champ_c, C_net=champ_c_net, C_pct=round(100 * champ_c / len(pool["res_c"]), 2),
            total_net=champ_r_net + champ_c_net, len_R=res_r_mean_lens[best_w],
        ),
        reserved_free_greedy=dict(
            R=dict(n=len(pool["res_r"]), qwen=int(q_res_r.sum()), net=round(ws_r["mean"], 2), se=round(ws_r["se"], 2),
                   pos=ws_r["positive"], neg=ws_r["negative"], p_worlds=ws_r["p_t"],
                   p_questions=pq_r["p"], q_better=pq_r["better"], q_worse=pq_r["worse"]),
            C=dict(n=len(pool["res_c"]), qwen=int(q_res_c.sum()), net=round(ws_c["mean"], 2), se=round(ws_c["se"], 2),
                   pos=ws_c["positive"], neg=ws_c["negative"], p_worlds=ws_c["p_t"],
                   p_questions=pq_c["p"], q_better=pq_c["better"], q_worse=pq_c["worse"]),
            total_net=round(tot, 2),
        ),
        champion_examples=champion_examples,
        elapsed=round(time.time() - t_all, 1),
    )
    json.dump(rep, open(out / "onpolicy_report.json", "w"), indent=1)
    log(f"=== DONE {out / 'onpolicy_report.json'} ===")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect")
    p.add_argument("out")
    p.add_argument("--target", default="linear")
    p.add_argument("--c-fams", default="+".join(DEFAULT_C_FAMS))
    p.add_argument("--cot-suffix", default=DEFAULT_COT_SUFFIX)
    p.add_argument("--life-target", type=int, default=200)
    p.add_argument("--life-c", type=int, default=250)
    p.add_argument("--holdout", type=int, default=48)
    p.add_argument("--reserved-target", type=int, default=200)
    p.add_argument("--reserved-c", type=int, default=500)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--margin-cutoff-r", type=float, default=1.5)
    p.add_argument("--max-steps-r", type=int, default=10)
    p.add_argument("--pca-k", type=int, default=8)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--teacher-traces", default="", help="optional JSON of verified external/same-family teacher traces")
    p.add_argument("--teacher-mode", default="raw", choices=("raw", "fallback"))
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("run")
    p.add_argument("out")
    p.add_argument("--pool", required=True)
    p.add_argument("--mode", default="live", choices=("live", "cut", "shuffle", "no_credit"))
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--n-max", type=int, default=4096)
    p.add_argument("--n0", type=int, default=2048)
    p.add_argument("--bus-dim", type=int, default=8)
    p.add_argument("--n-hops", type=int, default=2)
    p.add_argument("--step-decay", type=float, default=0.5)
    p.add_argument("--channel-credit", type=float, default=0.4)
    p.add_argument("--step-credit", type=float, default=0.3)
    p.add_argument("--prefix-credit", action="store_true")
    p.add_argument("--kappa", type=float, default=120.0)
    p.add_argument("--margin-noise", type=float, default=0.1)
    p.add_argument("--prio-temp", type=float, default=1.5)
    p.add_argument("--learn", default="lamarck", choices=("none", "lamarck"))
    p.add_argument("--ticks", type=int, default=2500)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--verify-scales", default="0.0,0.3,0.5,0.7,1.0")
    p.add_argument("--seed", type=int, default=0)

    a = ap.parse_args()
    {"collect": cmd_collect, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
