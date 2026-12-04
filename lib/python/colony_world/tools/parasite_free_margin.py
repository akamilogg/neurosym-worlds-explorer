"""COMPOSICION §13.2: the free-generation margin of a frozen host - Qwen alone, or Qwen + a frozen population A (world
by world, or a multi-layer stack A + B + ...) - per question, and its G; optionally the forced margin and its G too.

The host's greedy free generation (with A's write per question, as the exact judge writes it: f * beta * ||h|| * D_A on
every position from the chat prefix's end) gives its verdict. Then:
- wrong: the first step k where the generation parts from the right answer's tokens (+ the end token);
  m = logit(right token) - logit(the host's token) after the prompt and the shared k tokens;
- right: the step of its generation (up to the end token included) with the smallest gap between its token and the
  runner-up; m = logit(its token) - logit(the runner-up) there: if any step's token changes, the answer changes.
G = sum over positions from the prefix's end of beta * ||h_t|| * dm/d(down_proj input_t), per hooked layer, h the input
before any write (the Writer's norm), A's write active: a write w of B moves m by f * w . G at first order (B's write
adds to A's, with its own norm budget). The forced margin (margin_ids: the table's contrast, else the right token
against the best wrong one) and its G likewise (skippable with --no-forced).
A's writes: from a PS1 state (--base-run, --base-arm), world j's population deciding with its percept on each question
(--percept), checked against the run's saved writes on the reserved questions. Supports semicolon-separated stacked
runs (--base-run runA;runB --base-arm "armA;armB") and batched bf16/fp32 tracing (--batch-size, --dtype, --reuse-from).

Usage: parasite_free_margin.py <out_dir> [--sets life] [--no-forced] [--batch-size 8] [--dtype fp32]
       [--base-run runs/parasite-p-s0/p1-fix --base-arm "lamarck, tables, perceives" --worlds 0]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer  # noqa: E402
from colony_world.tools.host_b2a_surrogate import margin_ids  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from colony_world.tools.parasite_ps1 import decide_parasites, graph, world_writes, z_pca  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import verdict  # noqa: E402


def z_percept(emb, part, n_q, mu=None, sd=None):
    """The own neuron's activation at the prompt's last token, z-scored on the development set and clipped to +-3
    (as parasite_ps1.py): (Q, NODES); and the development mean and sd."""
    X = emb["sets"][part]["neuron_last"].float().reshape(n_q, -1)
    if mu is None:
        mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    return ((X - mu) / sd).clamp(-3, 3), mu, sd


def population_writes(st, arm, j, X, ra, nbr, cw, L, H, dev, chunk=100, Z=None):
    """World j of `arm` in a PS1 state, frozen: its write per question, (Q, L, H), each question's write held to its
    layer norms as in the run (--write-scale sqrtn / sqrtn-cap / cap). Supports blind, own-neuron (`perceives`), and
    `pca-gate` arms."""
    N, wpa = st["n_max"], st["worlds_per_arm"]
    w = st["arms"].index(arm) * wpa + j
    s = slice(w * N, (w + 1) * N)
    al = st["alive"][s]
    nd, sp, cd, E, age = (st[k][s][al].to(dev) for k in ("node", "spc", "code", "E", "age"))
    n = len(nd)
    W0, U, V = st["W0"].to(dev), st["U"].to(dev), st["V"].to(dev)
    field = st["field"][w:w + 1].to(dev)
    uses_pca = "pca-gate" in arm
    sees = ("perceives" in arm) and not uses_pca
    ws = ra["write_scale"]
    per_node = ra["node_cap"] if ws == "sqrtn-cap" else 1
    Q_total = Z.shape[0] if uses_pca else X.shape[0]
    layer_nd = nd // H
    out = []
    for c0 in range(0, Q_total, chunk):
        c1 = min(c0 + chunk, Q_total)
        Q = c1 - c0
        if uses_pca:
            assert Z is not None, "pca-gate arm requires Z (z_pca)"
            Zc = Z[c0:c1].to(dev)  # (Q, L, k)
            zq = Zc[:, layer_nd].transpose(0, 1)  # (n, Q, k)
            aq = decide_parasites(nd, torch.zeros(n, dtype=torch.long, device=dev), E, age, sp, cd, field, nbr, cw,
                                  W0, U, V, L, H, ra["threshold"], zq=zq)[0]
        else:
            Xc = X[c0:c1].to(dev)
            xq = Xc[:, nd].T if sees else torch.zeros(n, Q, device=dev)
            aq = decide_parasites(nd, torch.zeros(n, dtype=torch.long, device=dev), E, age, sp, cd, field, nbr, cw,
                                  W0, U, V, L, H, ra["threshold"], xq=xq)[0]
        qq = torch.arange(Q, device=dev)[None].expand(n, -1).reshape(-1)
        wv, _ = world_writes(aq.reshape(-1), nd[:, None].expand(-1, Q).reshape(-1), qq, Q, L, H, ws != "cap",
                             per_node)
        out.append(wv.view(Q, L, H))
    return torch.cat(out)


def margin_G(model, layers, beta, ids, start, a_tok, b_tok, D, f):
    """At the host (with the write D (L, H) of A, or None): m = logit(a_tok) - logit(b_tok) (b_tok None: the best other
    token) after ids, and G (L, H) = sum_{t >= start} beta ||h_t|| dm/d(input_t), h before any write."""
    dev = next(model.parameters()).device
    T, H = len(ids), model.config.intermediate_size
    deltas = [torch.zeros(T, H, device=dev, requires_grad=True) for _ in layers]
    norms = [None] * len(layers)
    handles = []
    for i, li in enumerate(layers):
        def hook(module, inputs, i=i):
            x = inputs[0]
            h = x[0].float()
            nrm = h.norm(dim=1)  # (T,)
            norms[i] = nrm.detach()
            add = deltas[i]
            if D is not None:
                wa = torch.zeros(T, H, device=dev)
                wa[start:] = f * beta * nrm[start:, None] * D[i][None]  # A follows h, as in the host
                add = add + wa
            return (x + add[None].to(x.dtype),)
        handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with torch.enable_grad():
            lg = model(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float()
            if b_tok is None:
                other = lg.clone()
                other[a_tok] = -float("inf")
                m = lg[a_tok] - other.max()
            else:
                m = lg[a_tok] - lg[b_tok]
            g = torch.autograd.grad(m, deltas)
    finally:
        for h_ in handles:
            h_.remove()
    G = torch.stack([(beta * norms[i][start:, None] * g[i][start:]).sum(0) for i in range(len(layers))])
    return float(m), G


def margin_G_batch(model, layers, beta, ids_list, starts, a_toks, b_toks, D_batch, f, pad_id=0):
    """Batched exact equivalent of margin_G using right-padding: because causal attention never attends past each row's
    real length, positions 0..len(ids)-1 keep their exact RoPE coordinates and activations, and one backward on
    sum_b m_b yields every row's exact G (B, L, H)."""
    B = len(ids_list)
    if B == 0:
        return [], torch.zeros(0, len(layers), model.config.intermediate_size)
    dev = next(model.parameters()).device
    H = model.config.intermediate_size
    lengths = [len(x) for x in ids_list]
    T_max = max(lengths)
    input_ids = torch.full((B, T_max), pad_id, dtype=torch.long, device=dev)
    for b, ids in enumerate(ids_list):
        input_ids[b, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
    len_t = torch.tensor(lengths, dtype=torch.long, device=dev)
    start_t = torch.tensor(starts, dtype=torch.long, device=dev)
    pos = torch.arange(T_max, device=dev)[None, :]
    active = ((pos >= start_t[:, None]) & (pos < len_t[:, None])).float()  # (B, T_max)
    D_dev = D_batch.to(dev).float() if D_batch is not None else None
    deltas = [torch.zeros(B, T_max, H, device=dev, requires_grad=True) for _ in layers]
    norms = [None] * len(layers)
    handles = []
    for i, li in enumerate(layers):
        def hook(module, inputs, i=i):
            x = inputs[0]
            h = x.float()
            nrm = h.norm(dim=2)  # (B, T_max)
            norms[i] = nrm.detach()
            add = deltas[i]
            if D_dev is not None:
                wa = (f * beta) * (active * nrm)[:, :, None] * D_dev[:, i, :][:, None, :]
                add = add + wa
            return (x + add.to(x.dtype),)
        handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with torch.enable_grad():
            logits = model(input_ids=input_ids).logits
            lg = logits[torch.arange(B, device=dev), len_t - 1].float()  # (B, V)
            ms = []
            for b in range(B):
                if b_toks[b] is None:
                    other = lg[b].clone()
                    other[a_toks[b]] = -float("inf")
                    ms.append(lg[b, a_toks[b]] - other.max())
                else:
                    ms.append(lg[b, a_toks[b]] - lg[b, b_toks[b]])
            m_vec = torch.stack(ms)
            g = torch.autograd.grad(m_vec.sum(), deltas)
    finally:
        for h_ in handles:
            h_.remove()
    G = torch.stack([(beta * (active * norms[i])[:, :, None] * g[i]).sum(1) for i in range(len(layers))], dim=1)
    return [float(v) for v in m_vec.detach().cpu().tolist()], G


@torch.no_grad()
def free_steps(model, writer, ids, D, f, start, max_new, eos):
    """The host's greedy generation (one row, A's write D or none), with each step's token, runner-up and gap."""
    dev = next(model.parameters()).device
    H = model.config.intermediate_size
    Dr = (D if D is not None else torch.zeros(len(writer.handles), H, device=dev))[None]
    writer.arm(Dr, torch.tensor([f if D is not None else 0.], device=dev), start)
    steps = []
    try:
        o = model.model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
        past = o.past_key_values
        lg = model.lm_head(o.last_hidden_state[:, -1]).float()[0]
        for step in range(max_new):
            tv = lg.topk(2)
            nxt = int(tv.indices[0])
            steps.append((nxt, int(tv.indices[1]), float(tv.values[0] - tv.values[1])))
            if nxt in eos or step == max_new - 1:
                break
            o = model.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past, use_cache=True)
            past = o.past_key_values
            lg = model.lm_head(o.last_hidden_state[:, -1]).float()[0]
    finally:
        writer.disarm()
    return steps


@torch.no_grad()
def free_steps_batch(model, writer, ids_list, D_batch, f, starts, max_new, eos, pad_id=0):
    """Batched greedy generation for B prompts of possibly different lengths using left-padding, explicit attention_mask
    and position_ids, and per-row Writer start offsets. Matches free_steps token-for-token in fp32."""
    B = len(ids_list)
    if B == 0:
        return []
    dev = next(model.parameters()).device
    H = model.config.intermediate_size
    L = len(writer.handles)
    lengths = [len(x) for x in ids_list]
    T_max = max(lengths)
    pad_lens = [T_max - ln for ln in lengths]
    input_ids = torch.full((B, T_max), pad_id, dtype=torch.long, device=dev)
    attn_mask = torch.zeros((B, T_max), dtype=torch.long, device=dev)
    for b, ids in enumerate(ids_list):
        p = pad_lens[b]
        input_ids[b, p:] = torch.tensor(ids, dtype=torch.long, device=dev)
        attn_mask[b, p:] = 1
    pos_ids = (attn_mask.cumsum(dim=1) - 1).clamp_min(0)
    w_starts = torch.tensor([pad_lens[b] + starts[b] for b in range(B)], dtype=torch.long, device=dev)
    if D_batch is None:
        Dr = torch.zeros(B, L, H, device=dev)
        Fr = torch.zeros(B, device=dev)
    else:
        Dr = D_batch.to(dev).float()
        Fr = torch.full((B,), float(f), device=dev)
    writer.arm(Dr, Fr, w_starts)
    steps_per_row = [[] for _ in range(B)]
    done = [False] * B
    try:
        o = model.model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
        past = o.past_key_values
        lg = model.lm_head(o.last_hidden_state[:, -1]).float()  # (B, V)
        next_pos = pos_ids[:, -1:] + 1
        for step in range(max_new):
            tv = lg.topk(2, dim=-1)
            nxts = tv.indices[:, 0].tolist()
            runs = tv.indices[:, 1].tolist()
            gaps = (tv.values[:, 0] - tv.values[:, 1]).tolist()
            all_done = True
            for b in range(B):
                if not done[b]:
                    steps_per_row[b].append((int(nxts[b]), int(runs[b]), float(gaps[b])))
                    if nxts[b] in eos:
                        done[b] = True
                if not done[b]:
                    all_done = False
            if all_done or step == max_new - 1:
                break
            nxt_t = tv.indices[:, 0][:, None]
            attn_mask = torch.cat([attn_mask, torch.ones(B, 1, dtype=torch.long, device=dev)], dim=1)
            o = model.model(input_ids=nxt_t, attention_mask=attn_mask, position_ids=next_pos,
                            past_key_values=past, use_cache=True)
            past = o.past_key_values
            next_pos = next_pos + 1
            lg = model.lm_head(o.last_hidden_state[:, -1]).float()
    finally:
        writer.disarm()
    return steps_per_row


def one_question(model, tok, plain, writer, Pf, eos, im_end, layers, beta, t, D, f, max_new):
    """Everything of one question at one host: its free verdict, its free margin (m, G, step, kind) and its forced
    margin (m, G)."""
    pid = plain.encode(t["prompt"])
    start = Pf if 0 < Pf < len(pid) and pid[:Pf] == plain.prefix() else 0
    steps = free_steps(model, writer, pid, D, f, start, max_new, eos)
    toks = [s_[0] for s_ in steps]
    cut = []
    for v in toks:
        if v in eos:
            break
        cut.append(v)
    right = bool(verdict(tok.decode(cut), t["answer"]))
    valid = True
    if right:
        k = min(range(len(steps)), key=lambda i: steps[i][2])
        a_tok, b_tok = steps[k][0], steps[k][1]
        ctx = pid + toks[:k]
    else:
        ref = tok.encode(t["answer"], add_special_tokens=False) + [im_end]
        k = next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), None)
        if k is None:  # the generation is a prefix of the right answer, cut by max_new: no step to read
            valid, k = False, min(len(toks), len(ref)) - 1
        a_tok, b_tok = ref[k], toks[k]
        ctx = pid + ref[:k]
    m_free, G_free = margin_G(model, layers, beta, ctx, start, a_tok, b_tok, D, f)
    if not right and valid and m_free > 0:  # the teacher-forced context should give the host's token: a check
        valid = False
    ids_f, r_f, w_f = margin_ids(plain, t)
    m_forced, G_forced = margin_G(model, layers, beta, ids_f, start, r_f, w_f, D, f)
    return dict(right=right, valid=valid, step=k, a_tok=a_tok, b_tok=b_tok, m_free=m_free, G_free=G_free.half().cpu(),
                m_forced=m_forced, G_forced=G_forced.half().cpu(), gap_free=steps[k][2] if right else None)


def trace_part_batched(model, tok, plain, writer, Pf, eos, im_end, layers, beta, tasks, D_all, f, max_new,
                       batch_size=16, compute_forced=True, prev_part=None, reuse_tol=-1.0, log=None, tag=""):
    """Trace every question of a partition (`life` or `reserved`) in length-sorted batches.
    If `prev_part` is given and `reuse_tol >= 0`, questions whose free verdict, critical step, and (a_tok, b_tok)
    are unchanged (and gap change <= reuse_tol when right) reuse `prev_part`'s `G_free` without running a backward."""
    Q = len(tasks)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (
        tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0)
    prefix = plain.prefix()
    pids = [plain.encode(t["prompt"]) for t in tasks]
    starts = [Pf if 0 < Pf < len(pid) and pid[:Pf] == prefix else 0 for pid in pids]
    order = sorted(range(Q), key=lambda i: len(pids[i]))

    # 1. Batched greedy free generation
    steps_all = [None] * Q
    for c0 in range(0, Q, batch_size):
        idxs = order[c0:c0 + batch_size]
        D_b = None if D_all is None else D_all[idxs]
        st_b = free_steps_batch(model, writer, [pids[i] for i in idxs], D_b, f, [starts[i] for i in idxs],
                                max_new, eos, pad_id=pad_id)
        for i, st in zip(idxs, st_b):
            steps_all[i] = st

    # 2. Classify each question's critical step & check reuse eligibility
    right_l = [False] * Q
    valid_l = [True] * Q
    step_l = [0] * Q
    a_tok_l = [0] * Q
    b_tok_l = [0] * Q
    ctx_l = [None] * Q
    gap_l = [None] * Q
    need_free_grad = []
    reused = 0
    can_reuse = (prev_part is not None and reuse_tol >= 0 and "a_tok" in prev_part and "b_tok" in prev_part
                 and prev_part["ids"] == [t["id"] for t in tasks])
    m_free_l = [0.0] * Q
    G_free_l = [None] * Q

    for i, t in enumerate(tasks):
        steps = steps_all[i]
        toks = [s_[0] for s_ in steps]
        cut = []
        for v in toks:
            if v in eos:
                break
            cut.append(v)
        right = bool(verdict(tok.decode(cut), t["answer"]))
        valid = True
        if right:
            k = min(range(len(steps)), key=lambda j: steps[j][2])
            a_tok, b_tok = steps[k][0], steps[k][1]
            ctx = pids[i] + toks[:k]
            gap = steps[k][2]
        else:
            ref = tok.encode(t["answer"], add_special_tokens=False) + [im_end]
            k = next((j for j, (x, y) in enumerate(zip(toks, ref)) if x != y), None)
            if k is None:
                valid, k = False, min(len(toks), len(ref)) - 1
            a_tok, b_tok = ref[k], toks[k]
            ctx = pids[i] + ref[:k]
            gap = None
        right_l[i], valid_l[i], step_l[i] = right, valid, k
        a_tok_l[i], b_tok_l[i], ctx_l[i], gap_l[i] = a_tok, b_tok, ctx, gap

        if can_reuse:
            same = (bool(prev_part["right"][i]) == right and bool(prev_part["valid"][i]) == valid
                    and int(prev_part["step"][i]) == k and int(prev_part["a_tok"][i]) == a_tok
                    and int(prev_part["b_tok"][i]) == b_tok)
            if same and right:
                same = abs(gap - float(prev_part["m_free"][i])) <= reuse_tol
            if same:
                m_free_l[i] = float(gap) if right else float(prev_part["m_free"][i])
                G_free_l[i] = prev_part["G_free"][i].clone()
                reused += 1
                continue
        need_free_grad.append(i)

    # 3. Batched free-margin backwards (length-sorted)
    need_free_grad.sort(key=lambda i: len(ctx_l[i]))
    for c0 in range(0, len(need_free_grad), batch_size):
        idxs = need_free_grad[c0:c0 + batch_size]
        D_b = None if D_all is None else D_all[idxs]
        ms, Gs = margin_G_batch(model, layers, beta, [ctx_l[i] for i in idxs], [starts[i] for i in idxs],
                                [a_tok_l[i] for i in idxs], [b_tok_l[i] for i in idxs], D_b, f, pad_id=pad_id)
        Gs_cpu = Gs.half().cpu()
        for pos_i, i in enumerate(idxs):
            m_free_l[i] = ms[pos_i]
            G_free_l[i] = Gs_cpu[pos_i]
            if not right_l[i] and valid_l[i] and ms[pos_i] > 0:
                valid_l[i] = False
        if log and ((c0 + len(idxs)) % 200 < batch_size or c0 + len(idxs) == len(need_free_grad)):
            log(f"  {tag}: free_grad {c0 + len(idxs)}/{len(need_free_grad)} (reused {reused})")

    out = dict(right=torch.tensor(right_l),
               valid=torch.tensor(valid_l),
               step=torch.tensor(step_l),
               a_tok=torch.tensor(a_tok_l),
               b_tok=torch.tensor(b_tok_l),
               m_free=torch.tensor(m_free_l),
               G_free=torch.stack(G_free_l),
               reused=reused,
               ids=[t["id"] for t in tasks],
               ctx=ctx_l, start=starts)  # the critical step's context and the write's start (SPEC-NOCHES-SUCESIVAS)

    # 4. Optional batched forced-margin backwards
    if compute_forced:
        f_ids, r_f, w_f = [], [], []
        for t in tasks:
            ids_, r_, w_ = margin_ids(plain, t)
            f_ids.append(ids_)
            r_f.append(r_)
            w_f.append(w_)
        f_order = sorted(range(Q), key=lambda i: len(f_ids[i]))
        m_forced_l = [0.0] * Q
        G_forced_l = [None] * Q
        for c0 in range(0, Q, batch_size):
            idxs = f_order[c0:c0 + batch_size]
            D_b = None if D_all is None else D_all[idxs]
            ms, Gs = margin_G_batch(model, layers, beta, [f_ids[i] for i in idxs], [starts[i] for i in idxs],
                                    [r_f[i] for i in idxs], [w_f[i] for i in idxs], D_b, f, pad_id=pad_id)
            Gs_cpu = Gs.half().cpu()
            for pos_i, i in enumerate(idxs):
                m_forced_l[i] = ms[pos_i]
                G_forced_l[i] = Gs_cpu[pos_i]
        out["m_forced"] = torch.tensor(m_forced_l)
        out["G_forced"] = torch.stack(G_forced_l)
    return out


def parse_worlds(s):
    if "-" in s:
        a_, b_ = s.split("-")
        return list(range(int(a_), int(b_) + 1))
    return [int(x) for x in s.split(",")]


def resolve_dtype(spec, dev):
    if spec == "auto":
        if dev.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return {"fp32": torch.float32, "float32": torch.float32,
            "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
            "fp16": torch.float16, "float16": torch.float16}[spec]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--percept", default=os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt"))
    ap.add_argument("--sets", default="reserved,life")
    ap.add_argument("--base-run", default="",
                    help="a PS1 run (or semicolon-separated stack runA;runB) whose population(s) are frozen into the host")
    ap.add_argument("--base-arm", default="lamarck, tables, perceives",
                    help="arm name(s), semicolon-separated if --base-run is a stack")
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4,
                    help="questions per batch (1 = original serial path; 8 overflows the 12 GB card on the reserved questions, COMPOSICION §16.5)")
    ap.add_argument("--dtype", default="fp32", choices=("auto", "bf16", "fp16", "fp32"),
                    help="model dtype; fp32 matches the serial trace (G to 1e-4) and the exact judge; bf16 flips 7 of "
                         "400 free verdicts and errs 13%% on G (COMPOSICION §16.1), so it is not the default")
    ap.add_argument("--no-forced", action="store_true", help="skip the forced margin backward (~2x faster)")
    ap.add_argument("--reuse-from", default="",
                    help="optional previous host dir/file (e.g. qwen/qwen.pt) to reuse unchanged questions' G_free")
    ap.add_argument("--reuse-tol", type=float, default=-1.0,
                    help="if >= 0 with --reuse-from, reuse G_free when verdict/step/tokens match and |dgap| <= tol")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(a.dtype, dev)
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L = hi - lo
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", dtype)
    H = model.config.intermediate_size
    P = pools(b1)
    sets = {"life": P["life tables"] + P["life outside"], "reserved": P["reserved tables"] + P["reserved outside"]}
    want = [x for x in a.sets.split(",") if x]
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, sets["life"] + sets["reserved"], a.max_new + 2), capture=False)
    plain.close()
    Pf = len(plain.prefix())
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = {tok.eos_token_id, im_end}
    writer = Writer(model, layers, beta)
    hosts = [None]
    stack_specs = []
    if a.base_run:
        run_list = [x.strip() for x in a.base_run.split(";") if x.strip()]
        arm_list = [x.strip() for x in a.base_arm.split(";") if x.strip()]
        assert len(run_list) == len(arm_list), "--base-run and --base-arm must have the same number of ';'-separated entries"
        emb = torch.load(a.percept, weights_only=False)
        Xl, mu, sd = z_percept(emb, "life", len(sets["life"]))
        Xr, _, _ = z_percept(emb, "reserved", len(sets["reserved"]), mu, sd)
        Zl = z_pca(emb, "life", L, len(sets["life"])) if "bases" in emb else None
        Zr = z_pca(emb, "reserved", L, len(sets["reserved"])) if "bases" in emb else None
        nbr, cw = graph(lo, L, H, dev)
        for r_path, r_arm in zip(run_list, arm_list):
            st = torch.load(Path(r_path) / "state.pt", weights_only=False)
            ra = json.load(open(Path(r_path) / "ps1.json"))["args"]
            saved = torch.load(Path(r_path) / "writes.pt", weights_only=False) if (Path(r_path) / "writes.pt").exists() else {}
            stack_specs.append((r_path, r_arm, st, ra, saved))
        f = float(stack_specs[0][3]["f"])
        assert all(float(sp[3]["f"]) == f for sp in stack_specs), "stacked base runs must share f"
        hosts = parse_worlds(a.worlds)
    else:
        f = 1.0
    log(f"free_margin: dtype={dtype}, batch_size={a.batch_size}, sets={want}, forced={not a.no_forced}, "
        f"stack_depth={len(stack_specs)}, worlds={hosts}; {time.time() - t0:.0f}s")

    for j in hosts:
        name = "qwen" if j is None else f"world{j}"
        res = dict(base_run=a.base_run, base_arm=a.base_arm, world=j, f=f, layers=b1["layers"],
                   dtype=str(dtype), batch_size=a.batch_size)
        DA = None
        if j is not None:
            DA = {}
            for part, X_, Z_ in (("life", Xl, Zl), ("reserved", Xr, Zr)):
                if part not in want and not (part == "reserved" and len(stack_specs) == 1 and stack_specs[0][4].get("qwrites") is not None):
                    continue
                acc = None
                for r_path, r_arm, st, ra, saved in stack_specs:
                    w_part = population_writes(st, r_arm, j, X_, ra, nbr, cw, L, H, dev, Z=Z_)
                    acc = w_part if acc is None else (acc + w_part)
                DA[part] = acc
            # Verification check against saved reserved writes when freezing a single run
            if len(stack_specs) == 1 and "reserved" in DA:
                saved = stack_specs[0][4]
                qw = saved.get("qwrites")
                if qw is not None:
                    w_ = saved["arms"].index(stack_specs[0][1]) * (len(saved["arm_of"]) // len(saved["arms"])) + j
                    m_ = qw["wid"] == w_
                    LH = L * H
                    chk = torch.zeros(len(sets["reserved"]), LH)
                    for q in range(len(sets["reserved"])):
                        chk[q] = torch.zeros(LH).index_add_(0, qw["node"][m_], qw["A"][m_, q].float())
                    err = float((chk - DA["reserved"].view(-1, LH).cpu()).abs().max())
                    log(f"  {name}: A's reserved writes against the run's saved ones: max |diff| {err:.1e}")
                    assert err < 5e-3, "A's rebuilt writes do not match the run's"
            res["DA_norm"] = {k: float(v.norm(dim=2).mean()) for k, v in DA.items()}

        prev_host = None
        if a.reuse_from:
            rp = Path(a.reuse_from)
            if rp.is_dir():
                cand = rp / f"{name}.pt"
                rp = cand if cand.exists() else (rp / "qwen.pt")
            if rp.exists():
                prev_host = torch.load(rp, weights_only=False)

        for part in want:
            prev_part = prev_host.get(part) if prev_host is not None else None
            D_part = None if j is None else DA[part]
            r_ = trace_part_batched(model, tok, plain, writer, Pf, eos, im_end, layers, beta, sets[part], D_part, f,
                                    a.max_new, batch_size=a.batch_size, compute_forced=not a.no_forced,
                                    prev_part=prev_part, reuse_tol=a.reuse_tol, log=log, tag=f"{name} {part}")
            res[part] = r_
            log(f"  {name} {part}: right {int(r_['right'].sum())}/{len(sets[part])}, invalid {int((~r_['valid']).sum())}, "
                f"reused {r_['reused']}; free margin median right {float(r_['m_free'][r_['right']].median()):.2f}, wrong "
                f"{float(r_['m_free'][~r_['right']].median()) if bool((~r_['right']).any()) else float('nan'):.2f}; "
                f"{time.time() - t0:.0f}s")
        torch.save(res, out / f"{name}.pt")
    writer.close()
    log(f"written {out}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
