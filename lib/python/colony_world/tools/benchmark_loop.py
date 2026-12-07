"""True Multi-Night Day/Night Multi-Benchmark Scaling Loop for V2 Connected Colonies.

Executes a sequence of real benchmarks (e.g., gsm8k, arc_easy, linear_cot + general safeguard C)
in a continuous biological Day -> Sleep -> Disjoint-Holdout Consolidation -> Reserved Judge loop:
  - Day r runs with the consolidated stack[0..r-1] ACTIVE inside `MultiColonySinglePassHook`
    (true Day-to-Day bootstrapping: earlier nights improve pass@N and local tracing for Night r!).
  - Traces exact 24-layer bifurcations (m0, G, X, causal layer-input PCA-8 Z) AROUND `Qwen + stack`,
    eliminating stale-gradient drift across successive nights.
  - Sleep r evolves W parallel worlds on GPU (~90s) balancing the new benchmark (50%) and rehearsal
    of earlier benchmarks + C (50%).
  - Consolidate r selects the deployable champion (w*, s*) strictly on disjoint holdout across ALL
    active benchmarks via REAL batched autoregressive greedy generation (with combined H1 cap).
  - Judge r evaluates ALL reserved benchmark test sets after every round to track true scaling.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))

from colony_world.benchmarks import load_benchmark, verify_answer  # noqa: E402
from colony_world.colony_net import (  # noqa: E402
    ColonyConfig,
    ColonyNet,
    compute_seq_verdict_and_credit_weights,
    density_preserving_scales,
)
from colony_world.dual_surrogate import MultiColonySinglePassHook, prioritized_question_probs  # noqa: E402
from colony_world.tools.colony_sleep import _start_of, load_full_host  # noqa: E402
from colony_world.tools.parasite_ps1 import graph  # noqa: E402


def batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=None, batch_size=32, return_seqs=False):
    """Evaluate a list of benchmark tasks via REAL batched free autoregressive greedy generation."""
    if not tasks:
        empty = (torch.zeros(0, dtype=torch.bool), [], [])
        return (*empty, []) if return_seqs else empty
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts_rel = [_start_of(plain, t["prompt"]) for t in tasks]
    max_nt = max(int(t.get("max_new_tokens", 128)) for t in tasks)
    right = torch.zeros(len(tasks), dtype=torch.bool)
    texts, lens, seqs = [], [], []

    for i0 in range(0, len(tasks), batch_size):
        b = enc[i0:i0 + batch_size]
        st_b = starts_rel[i0:i0 + batch_size]
        mx = max(len(x) for x in b)
        inp = torch.full((len(b), mx), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros_like(inp)
        st_row = torch.zeros(len(b), dtype=torch.long, device=dev)
        for j, x in enumerate(b):
            pl = mx - len(x)
            inp[j, pl:] = torch.tensor(x, device=dev)
            attn[j, pl:] = 1
            st_row[j] = pl + st_b[j]
        if hook is not None:
            hook.arm(start=st_row)
        with torch.no_grad():
            out = model.generate(
                input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                do_sample=False, eos_token_id=im_end, pad_token_id=pad_id,
            )
        if hook is not None:
            hook.disarm()
        for j in range(len(b)):
            raw_seq = out[j, mx:].tolist()
            hit_eos = im_end in raw_seq
            seq = raw_seq[:raw_seq.index(im_end) + 1] if hit_eos else raw_seq
            lens.append(len(seq))
            seqs.append((seq, hit_eos))
            txt = tok.decode(seq, skip_special_tokens=True)
            texts.append(txt)
            t = tasks[i0 + j]
            right[i0 + j] = verify_answer(txt, t["answer"], t["verifier"])
    return (right, texts, lens, seqs) if return_seqs else (right, texts, lens)


def _token_margins_live(model, pid, ref, dev, hook=None, start=0):
    ids = torch.tensor([pid + ref[:-1]], device=dev)
    rt = torch.tensor(ref, device=dev)
    if hook is not None:
        hook.arm(start=start)
    try:
        with torch.no_grad():
            lg = model.lm_head(model.model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]).float()
            r1 = lg.gather(1, rt[:, None]).squeeze(1)
            lg.scatter_(1, rt[:, None], -float("inf"))
            return (r1 - lg.max(1).values).cpu()
    finally:
        if hook is not None:
            hook.disarm()


def parse_teacher_spec(spec: str):
    """Parse `--teacher-model` spec: either a single path/id or `bench=path,bench2=path2` map."""
    if not spec or not spec.strip():
        return {}
    out = {}
    for tok_s in spec.split(","):
        tok_s = tok_s.strip()
        if not tok_s:
            continue
        if "=" in tok_s:
            k, v = tok_s.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out["*"] = tok_s
    return out


def ensure_teacher_traces(teacher_spec: dict, bench_map: dict, round_list: list, cache_dir: Path, log):
    """Pre-generate & cache greedy teacher traces BEFORE loading the student host (zero VRAM contention!).

    Returns `{bench_name: [dict(q, ok, hit_eos, len, text), ...]}` for every round benchmark that has a teacher.
    """
    if not teacher_spec:
        return {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Group benchmarks by teacher model path so each teacher loads at most once
    by_model = {}
    for b_name in round_list:
        t_path = teacher_spec.get(b_name) or teacher_spec.get("*")
        if t_path:
            by_model.setdefault(t_path, []).append(b_name)

    traces = {}
    for t_path, b_names in by_model.items():
        m_tag = Path(t_path).name.replace("/", "_").replace("\\", "_")
        missing = []
        for b_name in b_names:
            tasks = bench_map[b_name]["life"]
            c_file = cache_dir / f"{m_tag}_{b_name}_n{len(tasks)}.json"
            if c_file.exists():
                rows = json.load(open(c_file, encoding="utf-8"))
                if len(rows) == len(tasks):
                    n_ok = sum(1 for r in rows if r["ok"])
                    log(f"  [Teacher cache hit] {m_tag} on {b_name}: {n_ok}/{len(tasks)} "
                        f"({100*n_ok/max(len(tasks),1):.1f}%) <- {c_file.name}")
                    traces[b_name] = rows
                    continue
            missing.append((b_name, tasks, c_file))

        if not missing:
            continue

        t0 = time.time()
        tok_t = AutoTokenizer.from_pretrained(t_path)
        tok_t.padding_side = "left"
        if tok_t.pad_token_id is None:
            tok_t.pad_token_id = tok_t.eos_token_id
        # Use bf16; for larger teachers (e.g. Phi-3.5 3.8B on 8GB GPU), device_map='auto' avoids OOM cleanly
        use_auto = ("phi" in m_tag.lower() or "3b" in m_tag.lower() or "4b" in m_tag.lower() or "7b" in m_tag.lower())
        if use_auto:
            model_t = AutoModelForCausalLM.from_pretrained(
                t_path, torch_dtype=torch.bfloat16,
                device_map="auto", max_memory={0: "7200MiB", "cpu": "24GiB"},
            ).eval()
            bs = 20
        else:
            model_t = AutoModelForCausalLM.from_pretrained(
                t_path, torch_dtype=torch.bfloat16,
            ).to("cuda:0").eval()
            bs = 32
        dev0 = torch.device("cuda:0")
        log(f"  [Teacher loaded] {m_tag} in {time.time() - t0:.1f}s (device_map={'auto' if use_auto else 'cuda:0'})")

        try:
            for b_name, tasks, c_file in missing:
                tb = time.time()
                max_nt = max(int(t.get("max_new_tokens", 128)) + 48 for t in tasks)
                prompts = []
                for t in tasks:
                    msgs = [{"role": "user", "content": t["prompt"]}]
                    txt_p = tok_t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    prompts.append(tok_t.encode(txt_p, add_special_tokens=False))
                rows = []
                n_ok = 0
                for i0 in range(0, len(tasks), bs):
                    b = prompts[i0:i0 + bs]
                    mx = max(len(x) for x in b)
                    inp = torch.full((len(b), mx), tok_t.pad_token_id, dtype=torch.long, device=dev0)
                    attn = torch.zeros_like(inp)
                    for j, x in enumerate(b):
                        inp[j, mx - len(x):] = torch.tensor(x, device=dev0)
                        attn[j, mx - len(x):] = 1
                    with torch.no_grad():
                        out = model_t.generate(
                            input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                            do_sample=False, eos_token_id=tok_t.eos_token_id, pad_token_id=tok_t.pad_token_id,
                        )
                    for j in range(len(b)):
                        qi = i0 + j
                        seq = out[j, mx:].tolist()
                        hit_eos = tok_t.eos_token_id in seq
                        if hit_eos:
                            seq = seq[:seq.index(tok_t.eos_token_id)]
                        txt = tok_t.decode(seq, skip_special_tokens=True).strip()
                        ok = hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"])
                        n_ok += int(ok)
                        rows.append(dict(q=qi, ok=ok, hit_eos=hit_eos, len=len(seq), text=txt))
                json.dump(rows, open(c_file, "w", encoding="utf-8"), indent=1)
                log(f"  [Teacher gen] {m_tag} on {b_name}: {n_ok}/{len(tasks)} "
                    f"({100*n_ok/max(len(tasks),1):.1f}%), avg_len={sum(r['len'] for r in rows)/max(len(rows),1):.1f} "
                    f"[{time.time()-tb:.1f}s -> {c_file.name}]")
                traces[b_name] = rows
        finally:
            del model_t
            gc.collect()
            torch.cuda.empty_cache()

    return traces


def sample_day_traces(model, tok, plain, tasks, im_end, dev, stack_members, beta, layers,
                      samples=8, temperature=0.6, max_bifs=8, min_margin=-6.0, seed=0,
                      teacher_rows=None, teacher_mode="hybrid", proj_samples=3):
    """Run Day exploration on `tasks` WITH `stack_members` ACTIVE, returning clean reachable traces.

    Applies three 100% task-agnostic quality filters:
      1. Exact generated token IDs (zero BPE decode->encode drift).
      2. Clean EOS termination (`im_end in seq` — eliminates mid-sentence `-24` margin poison!).
      3. Reachability & consistency filter (`n_bifs <= max_bifs`, `worst_m >= min_margin`, and on MCQ
         requiring >= 2/N verified hits for on-policy rollouts to suppress 1-in-4 coin-flip noise).

    When `teacher_rows` is supplied (`teacher_mode` in {'hybrid', 'project', 'raw'}):
      - `hybrid` (recommended): keeps clean on-policy traces first; for remaining failures where the
        teacher succeeded, generates `1 greedy + proj_samples` student dialect rewrites (plus raw teacher
        trace candidate) and picks the minimum-bifurcation verified candidate passing the reachability gate!
      - `project`: skips on-policy sampling on greedy failures and uses projected/raw teacher rescues directly.
      - `raw`: uses verified raw teacher traces directly on greedy failures (best for same-family concise teachers).
    """
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts_rel = [_start_of(plain, t["prompt"]) for t in tasks]
    max_nt = max(int(t.get("max_new_tokens", 128)) for t in tasks)

    hook = MultiColonySinglePassHook(model, stack_members, beta=beta, layers=layers) if stack_members else None
    n_dropped_trunc, n_dropped_unreach, n_dropped_lucky = 0, 0, 0
    n_teacher_proj, n_teacher_raw = 0, 0
    try:
        # 1. Greedy pass@1 with current stack active (keep exact generated token IDs!)
        g_ok, _, _, g_seqs = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook,
                                                  batch_size=32, return_seqs=True)
        refs = [None] * len(tasks)
        n_greedy, n_disc = 0, 0
        for qi in range(len(tasks)):
            if bool(g_ok[qi]):
                seq, hit_eos = g_seqs[qi]
                if hit_eos:
                    n_greedy += 1
                    refs[qi] = seq

        # 2. On-policy sampling on greedy failures (skipped only if teacher_rows provided and mode != 'hybrid')
        do_onpolicy = (teacher_rows is None) or (teacher_mode == "hybrid")
        fail_qs = [qi for qi in range(len(tasks)) if refs[qi] is None]
        if do_onpolicy and samples > 0:
            for i0 in range(0, len(fail_qs), 8):
                chunk_q = fail_qs[i0:i0 + 8]
                b = [enc[qi] for qi in chunk_q]
                st_b = [starts_rel[qi] for qi in chunk_q]
                mx = max(len(x) for x in b)
                rep = [x for x in b for _ in range(samples)]
                st_rep = [s for s in st_b for _ in range(samples)]
                inp = torch.full((len(rep), mx), pad_id, dtype=torch.long, device=dev)
                attn = torch.zeros_like(inp)
                st_row = torch.zeros(len(rep), dtype=torch.long, device=dev)
                for j, x in enumerate(rep):
                    pl = mx - len(x)
                    inp[j, pl:] = torch.tensor(x, device=dev)
                    attn[j, pl:] = 1
                    st_row[j] = pl + st_rep[j]
                torch.manual_seed(seed + i0)
                if hook is not None:
                    hook.arm(start=st_row)
                with torch.no_grad():
                    out_g = model.generate(
                        input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                        do_sample=True, temperature=temperature, top_p=0.95,
                        eos_token_id=im_end, pad_token_id=pad_id,
                    )
                if hook is not None:
                    hook.disarm()

                for bi, qi in enumerate(chunk_q):
                    cands = []
                    n_hits_clean = 0
                    t = tasks[qi]
                    for r in range(samples):
                        raw_seq = out_g[bi * samples + r, mx:].tolist()
                        if im_end not in raw_seq:
                            n_dropped_trunc += 1
                            continue
                        seq = raw_seq[:raw_seq.index(im_end) + 1]
                        txt = tok.decode(seq, skip_special_tokens=True)
                        if verify_answer(txt, t["answer"], t["verifier"]):
                            n_hits_clean += 1
                            ms = _token_margins_live(model, enc[qi], seq, dev, hook=hook, start=starts_rel[qi])
                            nb = int((ms <= 0).sum())
                            worst_m = float(ms.min())
                            if nb <= max_bifs and worst_m >= min_margin:
                                cands.append((nb, -float(ms.clamp_max(0).sum()), len(seq), seq))
                            else:
                                n_dropped_unreach += 1
                    min_req_hits = 2 if t["verifier"] == "mcq" else 1
                    if cands and n_hits_clean >= min_req_hits:
                        cands.sort(key=lambda x: (x[0], x[1], x[2]))
                        refs[qi] = cands[0][3]
                        n_disc += 1
                    elif cands and n_hits_clean < min_req_hits:
                        n_dropped_lucky += 1

        # 3. Teacher rescue + task-agnostic student dialect projection on remaining unresolved failures!
        if teacher_rows is not None:
            t_by_q = {r["q"]: r for r in teacher_rows if r.get("ok") and r.get("text")}
            rem_qs = [qi for qi in range(len(tasks)) if refs[qi] is None and qi in t_by_q]
            if rem_qs:
                # Build rewrite prompts for dialect projection (only if mode != 'raw')
                rew_enc = {}
                if teacher_mode != "raw":
                    for qi in rem_qs:
                        p_rew = (
                            "Rewrite the reference solution below in your own concise, clear style (no LaTeX), "
                            "keeping the exact same final answer format requested in the question.\n"
                            f"Question: {tasks[qi]['prompt']}\n"
                            f"Reference solution:\n{t_by_q[qi]['text']}"
                        )
                        rew_enc[qi] = plain.encode(p_rew)

                for i0 in range(0, len(rem_qs), 16):
                    chunk_q = rem_qs[i0:i0 + 16]
                    # Evaluate raw teacher trace candidate for each question
                    cands_by_q = {qi: [] for qi in chunk_q}
                    for qi in chunk_q:
                        raw_txt = t_by_q[qi]["text"]
                        raw_seq = tok.encode(raw_txt, add_special_tokens=False) + [im_end]
                        if len(raw_seq) <= max_nt + 32:
                            ms = _token_margins_live(model, enc[qi], raw_seq, dev, hook=hook, start=starts_rel[qi])
                            nb, wm = int((ms <= 0).sum()), float(ms.min())
                            if nb <= max_bifs and wm >= min_margin:
                                cands_by_q[qi].append((nb, -float(ms.clamp_max(0).sum()), len(raw_seq), raw_seq, "raw"))

                    # Generate 1 greedy + `proj_samples` sampled student dialect rewrites (without colony hook
                    # during rewrite conditioning; margins are evaluated WITH current stack hook!)
                    if teacher_mode != "raw":
                        b = [rew_enc[qi] for qi in chunk_q]
                        mx = max(len(x) for x in b)
                        inp = torch.full((len(b), mx), pad_id, dtype=torch.long, device=dev)
                        attn = torch.zeros_like(inp)
                        for j, x in enumerate(b):
                            inp[j, mx - len(x):] = torch.tensor(x, device=dev)
                            attn[j, mx - len(x):] = 1
                        with torch.no_grad():
                            out_gr = model.generate(
                                input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                                do_sample=False, eos_token_id=im_end, pad_token_id=pad_id,
                            )
                        proj_seqs_by_q = {qi: [out_gr[j, mx:].tolist()] for j, qi in enumerate(chunk_q)}

                        if proj_samples > 0:
                            rep = [x for x in b for _ in range(proj_samples)]
                            inp_s = torch.full((len(rep), mx), pad_id, dtype=torch.long, device=dev)
                            attn_s = torch.zeros_like(inp_s)
                            for j, x in enumerate(rep):
                                inp_s[j, mx - len(x):] = torch.tensor(x, device=dev)
                                attn_s[j, mx - len(x):] = 1
                            torch.manual_seed(seed + 7777 + i0)
                            with torch.no_grad():
                                out_sp = model.generate(
                                    input_ids=inp_s, attention_mask=attn_s, max_new_tokens=max_nt,
                                    do_sample=True, temperature=0.6, top_p=0.95,
                                    eos_token_id=im_end, pad_token_id=pad_id,
                                )
                            for j, qi in enumerate(chunk_q):
                                for r in range(proj_samples):
                                    proj_seqs_by_q[qi].append(out_sp[j * proj_samples + r, mx:].tolist())

                        for qi in chunk_q:
                            t = tasks[qi]
                            seen_s = set()
                            for raw_seq in proj_seqs_by_q[qi]:
                                if im_end not in raw_seq:
                                    continue
                                seq = raw_seq[:raw_seq.index(im_end) + 1]
                                key = tuple(seq)
                                if key in seen_s:
                                    continue
                                seen_s.add(key)
                                txt = tok.decode(seq, skip_special_tokens=True)
                                if verify_answer(txt, t["answer"], t["verifier"]):
                                    ms = _token_margins_live(model, enc[qi], seq, dev, hook=hook, start=starts_rel[qi])
                                    nb, wm = int((ms <= 0).sum()), float(ms.min())
                                    if nb <= max_bifs and wm >= min_margin:
                                        cands_by_q[qi].append((nb, -float(ms.clamp_max(0).sum()), len(seq), seq, "proj"))

                    for qi in chunk_q:
                        cands = cands_by_q[qi]
                        if cands:
                            cands.sort(key=lambda x: (x[0], x[1], x[2]))
                            refs[qi] = cands[0][3]
                            n_disc += 1
                            if cands[0][4] == "proj":
                                n_teacher_proj += 1
                            else:
                                n_teacher_raw += 1
    finally:
        if hook is not None:
            hook.close()

    kept = [(tasks[qi], refs[qi]) for qi in range(len(tasks)) if refs[qi] is not None]
    return kept, dict(
        total=len(tasks), greedy_ok=n_greedy, newly_discovered=n_disc, kept=len(kept),
        teacher_proj=n_teacher_proj, teacher_raw=n_teacher_raw,
        dropped_trunc=n_dropped_trunc, dropped_unreach=n_dropped_unreach, dropped_lucky=n_dropped_lucky,
    )


def trace_round_pool(model, tok, plain, im_end, dev, train_items, stack_members, layers, beta, pca_k=8):
    """Trace exact 24L bifurcations (m0, G, X, causal layer-input PCA-8 Z) AROUND `Qwen + stack`!

    `train_items`: list of (group_name, task_dict, ref_token_ids, margin_cutoff, max_steps).
    """
    L = len(layers)
    H = model.config.intermediate_size
    stack_hook = (
        MultiColonySinglePassHook(model, stack_members, beta=beta, layers=layers, detach_writes=True)
        if stack_members else None
    )

    q_list, k_list, m_list, G_list, X_list, R_list = [], [], [], [], [], []
    group_idx = {}
    tot_raw, tot_kept, tot_bifs = 0, 0, 0

    try:
        for qi, (grp, t, ref, m_cut, max_s) in enumerate(train_items):
            group_idx.setdefault(grp, []).append(qi)
            pid = plain.encode(t["prompt"])
            st = _start_of(plain, t["prompt"])
            ids = pid + ref[:-1]
            T_len, K = len(ids), len(ref)
            if grp != "C":
                tot_raw += K

            deltas = [torch.zeros(T_len, H, device=dev, requires_grad=True) for _ in layers]
            norms, down_in, handles = [None] * L, [None] * L, []
            # Register our delta/capture hook AFTER stack_hook so down_in sees `h_l + D_stack`!
            for i, li in enumerate(layers):
                def hook(module, inputs, i=i):
                    x = inputs[0]
                    h = x[0].float()
                    norms[i] = h.norm(dim=1).detach()
                    down_in[i] = h.detach()
                    return (x + deltas[i][None].to(x.dtype),)
                handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

            try:
                if stack_hook is not None:
                    stack_hook.arm(start=st)
                with torch.enable_grad():
                    o = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=(pca_k > 0))
                    pos = torch.arange(len(pid) - 1, T_len, device=dev)
                    lg = model.lm_head(o.last_hidden_state[0, pos]).float()
                    rt = torch.tensor(ref, device=dev)
                    right_lg = lg.gather(1, rt[:, None]).squeeze(1)
                    other_lg = lg.clone()
                    other_lg.scatter_(1, rt[:, None], -float("inf"))
                    ms = right_lg - other_lg.max(dim=1).values

                    ms_cpu = ms.detach().cpu()
                    neg_ks = [k for k in range(K) if float(ms_cpu[k]) <= 0.0]
                    pos_cand = sorted([k for k in range(K) if 0.0 < float(ms_cpu[k]) <= m_cut],
                                      key=lambda k: float(ms_cpu[k]))
                    if len(neg_ks) >= max_s:
                        active_ks = neg_ks[:max_s]
                    else:
                        active_ks = sorted(neg_ks + pos_cand[:max_s - len(neg_ks)])
                    if not active_ks:
                        active_ks = [int(ms_cpu.argmin())]
                    if grp != "C":
                        tot_kept += len(active_ks)
                        tot_bifs += len(neg_ks)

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
                        if pca_k > 0:
                            R_list.append(torch.stack([o.hidden_states[li][0, p_idx].detach().half().cpu() for li in layers]))
            finally:
                if stack_hook is not None:
                    stack_hook.disarm()
                for h_ in handles:
                    h_.remove()
    finally:
        if stack_hook is not None:
            stack_hook.close()

    X_raw = torch.stack(X_list).float()
    mu_x = X_raw.mean(dim=0)
    sd_x = X_raw.std(dim=0).clamp_min(1e-6)
    X_norm = ((X_raw - mu_x) / sd_x).clamp(-3.0, 3.0).half()

    Z_norm, pca_bases = None, None
    if pca_k > 0 and R_list:
        R_t = torch.stack(R_list).float()
        Z_cols, pca_bases = [], []
        for l_idx in range(L):
            rl = R_t[:, l_idx, :]
            mu_l = rl.mean(dim=0)
            rc = rl - mu_l
            _, _, Vt = torch.linalg.svd(rc, full_matrices=False)
            B = Vt[:pca_k].T.contiguous()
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

    return dict(
        L=L, H=H, beta=beta, group_idx=group_idx,
        q=q_t, k=torch.tensor(k_list, dtype=torch.long),
        m0=torch.tensor(m_list, dtype=torch.float32),
        G=torch.stack(G_list), X=X_norm, mu_x=mu_x.half(), sd_x=sd_x.half(),
        Z=Z_norm, pca_bases=pca_bases, off=off, seq_idx=seq_idx,
        trace_stats=dict(raw_toks=tot_raw, kept_steps=tot_kept, neg_bifs=tot_bifs),
    )


@torch.no_grad()
def screen_top_worlds_surrogate(colony: ColonyNet, rpool: dict, active_groups: list, top_k: int = 3):
    """Rank all W worlds in <0.2s using balanced surrogate net across active groups (5x faster Consolidate!)."""
    dev = colony.dev
    W, L, H = colony.W, colony.L, colony.H
    idx = colony.alive.nonzero().squeeze(1)
    if len(idx) == 0:
        return list(range(min(top_k, W))), [0.0] * W
    nd, wi = colony.node[idx], colony.wid[idx]
    lay = nd // H
    seq_idx = rpool["seq_idx"].to(dev)
    G_gpu = rpool["G"].view(rpool["G"].shape[0], L * H).to(dev)
    X_gpu = rpool["X"].to(dev)
    Z_gpu = rpool["Z"].to(dev) if rpool.get("Z") is not None else None
    m0_gpu = rpool["m0"].to(dev)

    score_w = torch.zeros(W, device=dev)
    n_g = 0
    for g in active_groups:
        q_ix = rpool["group_idx"].get(g, [])
        if not q_ix:
            continue
        n_g += 1
        qs_t = torch.tensor(q_ix, dtype=torch.long, device=dev)
        Sg = seq_idx[qs_t]
        okg = Sg >= 0
        flat_s = Sg[okg]
        step_q_g = torch.arange(len(q_ix), device=dev)[:, None].expand_as(Sg)[okg]
        xs = X_gpu[flat_s][:, nd].float().T
        zs = Z_gpu[flat_s][:, lay, :].float().transpose(0, 1) if (Z_gpu is not None and colony.Kg > 0) else None
        a_q, _ = colony.forward_steps(idx, xs, zs, step_q_idx=step_q_g, return_cache=False)
        sc, _, _ = density_preserving_scales(
            a_q, nd, wi, W, L, H, colony.cfg.node_cap,
            colony.cfg.budget_mode, colony.cfg.layer_cap, colony.cfg.global_cap,
        )
        Gs = G_gpu[flat_s][:, nd].float().T
        sh_f = torch.zeros(W, len(flat_s), device=dev).index_add_(0, wi, colony.cfg.f_scale * a_q * sc * Gs)
        shk = torch.zeros(W, len(q_ix), Sg.shape[1], device=dev)
        shk[:, okg] = sh_f
        mk = m0_gpu[Sg.clamp_min(0)].unsqueeze(0).expand(W, -1, -1)
        v, _, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, okg.unsqueeze(0).expand(W, -1, -1))
        # Balanced per-group accuracy delta + small partial-token flip tie-breaker
        part = (((mk + shk) > 0).float() - (mk > 0).float()).masked_fill(~okg[None], 0.0).mean(dim=(1, 2))
        score_w += v.mean(dim=1) + 0.15 * part

    scores = (score_w / max(n_g, 1)).cpu().tolist()
    ranked = sorted(range(W), key=lambda w: scores[w], reverse=True)
    return ranked[:max(1, min(top_k, W))], [round(x, 4) for x in scores]


def eval_suite(model, tok, plain, im_end, dev, bench_map, split, stack_members, beta, layers):
    """Evaluate `Qwen + stack` across all benchmarks in `bench_map` on `split` ('holdout' or 'reserved')."""
    hook = MultiColonySinglePassHook(model, stack_members, beta=beta, layers=layers) if stack_members else None
    out = {}
    try:
        for name, b in bench_map.items():
            ts = b[split]
            bs = 64 if b["verifier"] == "exact" else 32
            ok, _, lens = batched_greedy_bench(model, tok, plain, ts, im_end, dev, hook=hook, batch_size=bs)
            n_ok = int(ok.sum())
            out[name] = dict(
                right=n_ok, n=len(ts), pct=round(100.0 * n_ok / max(len(ts), 1), 2),
                avg_len=round(sum(lens) / max(len(lens), 1), 1),
            )
    finally:
        if hook is not None:
            hook.close()
    return out


def main():
    ap = argparse.ArgumentParser(prog="colony_world.tools.benchmark_loop")
    ap.add_argument("out", help="output directory for logs, stack checkpoints, and benchmark_report.json")
    ap.add_argument("--rounds", required=True, help="comma-separated benchmark sequence, e.g. linear_cot,arc_easy,gsm8k")
    ap.add_argument("--always", default="C", help="safeguard benchmark always rehearsed (empty to disable)")
    ap.add_argument("--n-life", type=int, default=160)
    ap.add_argument("--n-life-c", type=int, default=160)
    ap.add_argument("--n-holdout", type=int, default=48)
    ap.add_argument("--n-reserved", type=int, default=150)
    ap.add_argument("--n-reserved-c", type=int, default=250)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-bifs", type=int, default=8, help="max m0<=0 bifurcations per reachable sampled trace")
    ap.add_argument("--min-margin", type=float, default=-6.0, help="worst allowed token margin on sampled traces")
    ap.add_argument("--margin-cutoff", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--rehearsal-cap", type=int, default=96, help="max traces per earlier benchmark in rehearsal")
    ap.add_argument("--mode", default="live", choices=("live", "cut", "shuffle", "no_credit"))
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--step-decay", type=float, default=0.5)
    ap.add_argument("--no-top-down", dest="top_down", action="store_false", default=True,
                    help="disable default top-down cross-token feedback loop L0..L-1(t-1) -> L0..L-1(t)")
    ap.add_argument("--step-credit", type=float, default=0.35)
    ap.add_argument("--anneal-credit", action="store_true",
                    help="linearly anneal step_credit -> 0 over the last 25%% of sleep ticks")
    ap.add_argument("--prefix-credit", action="store_true")
    ap.add_argument("--channel-credit", type=float, default=0.4)
    ap.add_argument("--margin-noise", type=float, default=0.1)
    ap.add_argument("--prio-temp", type=float, default=1.5)
    ap.add_argument("--learn", default="lamarck", choices=("none", "lamarck"))
    ap.add_argument("--verify-scales", default="0.5,0.8,1.0")
    ap.add_argument("--top-k-verify", type=int, default=3,
                    help="surrogate pre-screen top-K worlds before exact autoregressive holdout verify (5x speedup!)")
    ap.add_argument("--teacher-model", default="",
                    help="optional teacher path/id or per-bench map (e.g. arc_challenge=../../runs/.models/qwen15,gsm8k=../../runs/.models/phi35)")
    ap.add_argument("--teacher-mode", default="hybrid", choices=("hybrid", "project", "raw"),
                    help="how to combine teacher rescues with student exploration")
    ap.add_argument("--proj-samples", type=int, default=3,
                    help="sampled student dialect rewrites per teacher rescue (in addition to 1 greedy rewrite)")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--pca-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_all = time.time()
    round_list = [x.strip() for x in a.rounds.split(",") if x.strip()]
    always_list = [x.strip() for x in a.always.split(",") if x.strip()]
    unique_benches = list(dict.fromkeys(round_list + always_list))

    # 1. Load all benchmarks (strictly disjoint life / holdout / reserved)
    bench_map = {}
    for name in unique_benches:
        if name == "C":
            bench_map[name] = load_benchmark("C", n_life=a.n_life_c, n_holdout=a.n_holdout, n_reserved=a.n_reserved_c)
        else:
            bench_map[name] = load_benchmark(name, n_life=a.n_life, n_holdout=a.n_holdout, n_reserved=a.n_reserved)

    # 1.5 Pre-generate & cache teacher traces BEFORE loading Qwen-0.5B (full 8GB VRAM for each!)
    teacher_spec = parse_teacher_spec(a.teacher_model)
    teacher_traces = ensure_teacher_traces(
        teacher_spec, bench_map, round_list, Path(root) / "runs" / ".teachers", log,
    )

    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=(0, 24), beta=a.beta)
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers, L, H = hs["layers"], hs["L"], hs["H"]

    sub_path = os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt")
    nbr, cw = graph(0, L, H, dev) if os.path.exists(sub_path) else (None, None)

    log(f"=== V2 MULTI-BENCHMARK DAY/NIGHT LOOP ({a.mode}, 24L, W={a.worlds}, ticks={a.ticks}, "
        f"rounds={round_list}, always={always_list}, sc={a.step_credit}, td={a.top_down}, learn={a.learn}) ===")

    # 2. Round 0 baseline on ALL reserved & holdout sets (clean Qwen)
    t0_b = time.time()
    base_res = eval_suite(model, tok, plain, im_end, dev, bench_map, "reserved", [], a.beta, layers)
    base_hold = eval_suite(model, tok, plain, im_end, dev, bench_map, "holdout", [], a.beta, layers)
    avg_base = round(sum(v["pct"] for v in base_res.values()) / len(base_res), 2)
    log(f"  [Round 0 · Qwen Base ({time.time()-t0_b:.1f}s)] " +
        " | ".join(f"{k}:{v['right']}/{v['n']} ({v['pct']:.1f}%)" for k, v in base_res.items()) +
        f" || AVG={avg_base:.2f}%")

    # Rehearsal bank stores verified (task, ref) traces for each seen benchmark
    rehearsal_bank = {}
    if "C" in bench_map:
        rehearsal_bank["C"] = [
            (t, tok.encode(t["answer"], add_special_tokens=False) + [im_end])
            for t in bench_map["C"]["life"]
        ]

    stack = []  # list of MultiColonySinglePassHook member dicts
    cur_hold_scores = dict(base_hold)
    report = dict(
        args=vars(a), rounds_seq=round_list, always=always_list,
        baseline_reserved=base_res, baseline_avg_pct=avg_base, rounds=[],
    )

    cand_scales = [float(x) for x in a.verify_scales.split(",") if float(x) > 0.0]

    # 3. Successive Day -> Sleep -> Consolidate -> Judge rounds
    for rnd, b_name in enumerate(round_list, start=1):
        rt0 = time.time()
        seen_earlier = [g for g in dict.fromkeys(round_list[:rnd - 1] + always_list) if g != b_name]
        active_groups = [b_name] + seen_earlier
        log(f"\n--- ROUND {rnd}/{len(round_list)}: DAY={b_name}, REHEARSAL={seen_earlier} (stack={len(stack)}) ---")

        # ---------------- DAY r (with stack[0..r-1] ACTIVE!) ----------------
        dt0 = time.time()
        kept_cur, day_stats = sample_day_traces(
            model, tok, plain, bench_map[b_name]["life"], im_end, dev,
            stack_members=stack, beta=a.beta, layers=layers,
            samples=a.samples, temperature=a.temperature,
            max_bifs=a.max_bifs, min_margin=a.min_margin, seed=a.seed + 1000 * rnd,
            teacher_rows=teacher_traces.get(b_name), teacher_mode=a.teacher_mode,
            proj_samples=a.proj_samples,
        )
        rehearsal_bank[b_name] = kept_cur
        log(f"  Day {rnd} ({b_name}, {time.time()-dt0:.1f}s): greedy={day_stats['greedy_ok']}/{day_stats['total']}, "
            f"discovered={day_stats['newly_discovered']} (t_proj={day_stats['teacher_proj']}, t_raw={day_stats['teacher_raw']}), "
            f"kept={day_stats['kept']}/{day_stats['total']} "
            f"({100*day_stats['kept']/max(day_stats['total'],1):.1f}%, "
            f"filtered trunc={day_stats['dropped_trunc']}/unreach={day_stats['dropped_unreach']}/lucky={day_stats['dropped_lucky']})")

        if not kept_cur:
            log(f"  Day {rnd}: 0 verified traces discovered on {b_name}; skipping round.")
            continue

        # Build round training items: current benchmark + rehearsal of earlier benchmarks & C
        train_items = []
        for t, ref in kept_cur:
            train_items.append((b_name, t, ref, a.margin_cutoff, a.max_steps))
        for g in seen_earlier:
            items_g = rehearsal_bank.get(g, [])
            if g == "C":
                for t, ref in items_g:
                    train_items.append(("C", t, ref, 8.0, 8))
            else:
                for t, ref in items_g[:a.rehearsal_cap]:
                    train_items.append((g, t, ref, a.margin_cutoff, a.max_steps))

        tt0 = time.time()
        rpool = trace_round_pool(model, tok, plain, im_end, dev, train_items, stack, layers, a.beta, pca_k=a.pca_k)
        ts = rpool["trace_stats"]
        pruned_pct = 100.0 * (ts["raw_toks"] - ts["kept_steps"]) / max(ts["raw_toks"], 1)
        log(f"  Trace {rnd} around Qwen+stack ({time.time()-tt0:.1f}s): {len(train_items)} qs, "
            f"{len(rpool['m0'])} steps (pruned {pruned_pct:.1f}%, bifs={ts['neg_bifs']})")

        # ---------------- SLEEP r (24L ColonyNet, W parallel worlds) ----------------
        st0 = time.time()
        seq_idx = rpool["seq_idx"].to(dev)
        G_gpu = rpool["G"].view(rpool["G"].shape[0], L * H).to(dev)
        X_gpu = rpool["X"].to(dev)
        Z_gpu = rpool["Z"].to(dev) if rpool.get("Z") is not None else None
        seq_m = rpool["m0"].to(dev).unsqueeze(0).expand(a.worlds, -1).clone()

        gw = torch.zeros(seq_idx.shape[0], device=dev)
        cur_ix = rpool["group_idx"][b_name]
        other_grps = [g for g in seen_earlier if g in rpool["group_idx"]]
        if other_grps:
            gw[cur_ix] = 0.5 / len(cur_ix)
            for g in other_grps:
                g_ix = rpool["group_idx"][g]
                gw[g_ix] = (0.5 / len(other_grps)) / len(g_ix)
        else:
            gw[cur_ix] = 1.0 / len(cur_ix)
        prio_w = prioritized_question_probs(seq_idx, seq_m, prio_temp=a.prio_temp, prio_floor=0.15)
        probs = (gw * prio_w)
        probs = probs / probs.sum().clamp_min(1e-12)

        cfg = ColonyConfig(
            L=L, H=H, W=a.worlds, n_max=4096, n0=2048, bus_dim=8, pca_dim=a.pca_k,
            n_hops=2, step_decay=a.step_decay, top_down=a.top_down, budget_mode="global",
            layer_cap=1.0, global_cap=1.0, gate_bias=1.5,
            channel_credit=a.channel_credit, channel_mode=a.mode, kappa=120.0,
            step_credit=a.step_credit, prefix_credit=a.prefix_credit,
            margin_noise=a.margin_noise, prio_temp=a.prio_temp, learn_mode=a.learn,
        )
        colony = ColonyNet(cfg, device=dev, seed=a.seed + 100 * rnd, nbr=nbr, cw=cw)
        g_samp = torch.Generator(device=dev).manual_seed(a.seed + 500 * rnd)

        for tick in range(1, a.ticks + 1):
            qb = torch.multinomial(probs, a.batch, replacement=True, generator=g_samp)
            sc_ov = None
            if a.anneal_credit and a.step_credit > 0.0:
                t_start = int(0.75 * a.ticks)
                if tick > t_start:
                    frac = 1.0 - (tick - t_start) / max(1, a.ticks - t_start)
                    sc_ov = a.step_credit * max(0.0, frac)
            stats = colony.sleep_tick(qb, seq_idx, G_gpu, seq_m, X_gpu, Z_gpu, step_credit_override=sc_ov)
            if tick % 500 == 0 or tick == a.ticks:
                log(f"    sleep {rnd} tick {tick:4d}/{a.ticks} ({time.time()-st0:5.1f}s) "
                    f"alive={stats['alive']:.0f} net={stats['net']:+.2f} "
                    f"norm={stats['mean_layer_norm']:.2f} bus={stats['bus_credit_abs']:.2f}")

        # Fast surrogate pre-screen (<0.2s) to select top-K candidate worlds before exact holdout verify!
        top_ws, sur_scores = screen_top_worlds_surrogate(colony, rpool, active_groups, top_k=a.top_k_verify)

        del seq_idx, G_gpu, X_gpu, Z_gpu, seq_m
        torch.cuda.empty_cache()

        # ---------------- CONSOLIDATE r (Disjoint Holdout Champion (w*, s*) in REAL Free-Greedy!) ----------------
        vt0 = time.time()
        active_bench_map = {g: bench_map[g] for g in active_groups}
        base_bal = sum(cur_hold_scores[g]["pct"] for g in active_groups) / len(active_groups)
        best_w, best_s, best_bal, best_h_detail = -1, 0.0, base_bal, dict(cur_hold_scores)

        for w in top_ws:
            for s_val in cand_scales:
                cand_member = dict(
                    colony=colony, world_j=w, f_scale=s_val,
                    mu_x=rpool["mu_x"], sd_x=rpool["sd_x"], pca_bases=rpool["pca_bases"],
                )
                h_res = eval_suite(model, tok, plain, im_end, dev, active_bench_map, "holdout",
                                   stack + [cand_member], a.beta, layers)
                bal = sum(h_res[g]["pct"] for g in active_groups) / len(active_groups)
                # Target non-regression gate: do NOT accept a round colony that sacrifices the day's own
                # target benchmark B_r on holdout just to harvest cheap points on C!
                target_ok = h_res[b_name]["pct"] >= cur_hold_scores[b_name]["pct"] - 1e-6
                if target_ok and bal > best_bal + 1e-6:
                    best_w, best_s, best_bal, best_h_detail = w, s_val, bal, h_res

        accepted = (best_w >= 0 and best_s > 0.0)
        if accepted:
            champ_member = dict(
                colony=colony, world_j=best_w, f_scale=best_s,
                mu_x=rpool["mu_x"], sd_x=rpool["sd_x"], pca_bases=rpool["pca_bases"],
            )
            stack.append(champ_member)
            cur_hold_scores.update(best_h_detail)
            torch.save(dict(
                round=rnd, benchmark=b_name, world_j=best_w, f_scale=best_s,
                colony_state=colony.state_dict(), mu_x=rpool["mu_x"], sd_x=rpool["sd_x"],
                pca_bases=rpool["pca_bases"],
            ), out / f"round{rnd}_champion.pt")
        log(f"  Consolidate {rnd} ({time.time()-vt0:.1f}s, top_ws={top_ws}, sur={sur_scores}): "
            f"hold_bal {base_bal:.2f}% -> {best_bal:.2f}% | accepted={accepted} (w*={best_w}, s*={best_s})")

        # ---------------- JUDGE r (ALL Reserved Benchmarks in REAL Free-Greedy!) ----------------
        jt0 = time.time()
        res_r = eval_suite(model, tok, plain, im_end, dev, bench_map, "reserved", stack, a.beta, layers)
        avg_r = round(sum(v["pct"] for v in res_r.values()) / len(res_r), 2)
        parts = []
        for k, v in res_r.items():
            d0 = v["right"] - base_res[k]["right"]
            parts.append(f"{k}:{v['right']}/{v['n']} ({v['pct']:.1f}%, {d0:+d})")
        log(f"  [Judge R{rnd} ({time.time()-jt0:.1f}s)] " + " | ".join(parts) +
            f" || AVG={avg_r:.2f}% ({avg_r - avg_base:+.2f} pts) [round {time.time()-rt0:.1f}s]")

        report["rounds"].append(dict(
            round=rnd, benchmark=b_name, rehearsal=seen_earlier,
            day_stats=day_stats, trace_stats=ts,
            holdout_before=round(base_bal, 2), holdout_after=round(best_bal, 2),
            accepted=accepted, champion_w=best_w, champion_s=best_s, stack_size=len(stack),
            reserved=res_r, avg_pct=avg_r, delta_avg_pct=round(avg_r - avg_base, 2),
            elapsed=round(time.time() - rt0, 1),
        ))
        json.dump(report, open(out / "benchmark_report.json", "w", encoding="utf-8"), indent=1)

    report["total_elapsed"] = round(time.time() - t_all, 1)
    json.dump(report, open(out / "benchmark_report.json", "w", encoding="utf-8"), indent=1)
    log(f"\n=== DONE {out / 'benchmark_report.json'} in {report['total_elapsed']:.1f}s ===")


if __name__ == "__main__":
    main()
