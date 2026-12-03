"""COMPOSICION §13.2: the free-generation margin of a frozen host - Qwen alone, or Qwen + a frozen population A (world
by world) - per question, and its G; the forced margin and its G at the same host too.

The host's greedy free generation (with A's write per question, as the exact judge writes it: f * beta * ||h|| * D_A on
every position from the chat prefix's end) gives its verdict. Then:
- wrong: the first step k where the generation parts from the right answer's tokens (+ the end token);
  m = logit(right token) - logit(the host's token) after the prompt and the shared k tokens;
- right: the step of its generation (up to the end token included) with the smallest gap between its token and the
  runner-up; m = logit(its token) - logit(the runner-up) there: if any step's token changes, the answer changes.
G = sum over positions from the prefix's end of beta * ||h_t|| * dm/d(down_proj input_t), per hooked layer, h the input
before any write (the Writer's norm), A's write active: a write w of B moves m by f * w . G at first order (B's write
adds to A's, with its own norm budget). The forced margin (margin_ids: the table's contrast, else the right token
against the best wrong one) and its G likewise.
A's writes: from a PS1 state (--base-run, --base-arm), world j's population deciding with its percept on each question
(--percept), checked against the run's saved writes on the reserved questions.

Usage: parasite_free_margin.py <out_dir> [--sets reserved,life] [--base-run runs/parasite-p-s0/p1-fix
       --base-arm "lamarck, tables, perceives" --worlds 0-7]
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
from colony_world.tools.parasite_ps1 import decide_parasites, graph, world_writes  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import verdict  # noqa: E402


def z_percept(emb, part, n_q, mu=None, sd=None):
    """The own neuron's activation at the prompt's last token, z-scored on the development set and clipped to +-3
    (as parasite_ps1.py): (Q, NODES); and the development mean and sd."""
    X = emb["sets"][part]["neuron_last"].float().reshape(n_q, -1)
    if mu is None:
        mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    return ((X - mu) / sd).clamp(-3, 3), mu, sd


def population_writes(st, arm, j, X, ra, nbr, cw, L, H, dev, chunk=100):
    """World j of `arm` in a PS1 state, frozen: its write per question, (Q, L, H), each question's write held to its
    layer norms as in the run (--write-scale sqrtn / sqrtn-cap / cap)."""
    N, wpa = st["n_max"], st["worlds_per_arm"]
    w = st["arms"].index(arm) * wpa + j
    s = slice(w * N, (w + 1) * N)
    al = st["alive"][s]
    nd, sp, cd, E, age = (st[k][s][al].to(dev) for k in ("node", "spc", "code", "E", "age"))
    n = len(nd)
    W0, U, V = st["W0"].to(dev), st["U"].to(dev), st["V"].to(dev)
    field = st["field"][w:w + 1].to(dev)
    sees = "perceives" in arm
    ws = ra["write_scale"]
    per_node = ra["node_cap"] if ws == "sqrtn-cap" else 1
    out = []
    for c0 in range(0, X.shape[0], chunk):
        Xc = X[c0:c0 + chunk].to(dev)
        Q = Xc.shape[0]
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
    return dict(right=right, valid=valid, step=k, m_free=m_free, G_free=G_free.half().cpu(), m_forced=m_forced,
                G_forced=G_forced.half().cpu(), gap_free=steps[k][2] if right else None)


def parse_worlds(s):
    if "-" in s:
        a_, b_ = s.split("-")
        return list(range(int(a_), int(b_) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--percept", default=os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt"))
    ap.add_argument("--sets", default="reserved,life")
    ap.add_argument("--base-run", default="", help="a PS1 run whose population A is frozen into the host")
    ap.add_argument("--base-arm", default="lamarck, tables, perceives")
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--max-new", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    dev = torch.device("cuda")
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L = hi - lo
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    P = pools(b1)
    sets = {"life": P["life tables"] + P["life outside"], "reserved": P["reserved tables"] + P["reserved outside"]}
    want = a.sets.split(",")
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, sets["life"] + sets["reserved"], a.max_new + 2), capture=False)
    plain.close()
    Pf = len(plain.prefix())
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = {tok.eos_token_id, im_end}
    writer = Writer(model, layers, beta)
    hosts = [None]
    if a.base_run:
        st = torch.load(Path(a.base_run) / "state.pt", weights_only=False)
        ra = json.load(open(Path(a.base_run) / "ps1.json"))["args"]
        f = float(ra["f"])
        emb = torch.load(a.percept, weights_only=False)
        Xl, mu, sd = z_percept(emb, "life", len(sets["life"]))
        Xr, _, _ = z_percept(emb, "reserved", len(sets["reserved"]), mu, sd)
        nbr, cw = graph(lo, L, H, dev)
        saved = torch.load(Path(a.base_run) / "writes.pt", weights_only=False)
        hosts = parse_worlds(a.worlds)
    else:
        f = 1.0
    for j in hosts:
        name = "qwen" if j is None else f"world{j}"
        res = dict(base_run=a.base_run, base_arm=a.base_arm, world=j, f=f, layers=b1["layers"])
        if j is not None:
            DA = {"life": population_writes(st, a.base_arm, j, Xl, ra, nbr, cw, L, H, dev),
                  "reserved": population_writes(st, a.base_arm, j, Xr, ra, nbr, cw, L, H, dev)}
            qw = saved.get("qwrites")
            if qw is not None:  # the reserved writes against the run's own
                w_ = saved["arms"].index(a.base_arm) * (len(saved["arm_of"]) // len(saved["arms"])) + j
                m_ = qw["wid"] == w_
                LH = L * H
                chk = torch.zeros(len(sets["reserved"]), LH)
                for q in range(len(sets["reserved"])):
                    chk[q] = torch.zeros(LH).index_add_(0, qw["node"][m_], qw["A"][m_, q].float())
                err = float((chk - DA["reserved"].view(-1, LH).cpu()).abs().max())
                log(f"  {name}: A's reserved writes against the run's saved ones: max |diff| {err:.1e}")
                assert err < 5e-3, "A's rebuilt writes do not match the run's"
            res["DA_norm"] = {k: float(v.norm(dim=2).mean()) for k, v in DA.items()}
        for part in want:
            rows = []
            for qi, t in enumerate(sets[part]):
                D = None if j is None else DA[part][qi]
                rows.append(one_question(model, tok, plain, writer, Pf, eos, im_end, layers, beta, t, D, f,
                                         a.max_new))
                if qi % 200 == 199:
                    log(f"  {name} {part}: {qi + 1}; {time.time() - t0:.0f}s")
            res[part] = dict(right=torch.tensor([r["right"] for r in rows]),
                             valid=torch.tensor([r["valid"] for r in rows]),
                             step=torch.tensor([r["step"] for r in rows]),
                             m_free=torch.tensor([r["m_free"] for r in rows]),
                             G_free=torch.stack([r["G_free"] for r in rows]),
                             m_forced=torch.tensor([r["m_forced"] for r in rows]),
                             G_forced=torch.stack([r["G_forced"] for r in rows]),
                             ids=[t["id"] for t in sets[part]])
            r_ = res[part]
            log(f"  {name} {part}: right {int(r_['right'].sum())}/{len(rows)}, invalid {int((~r_['valid']).sum())}; "
                f"free margin median right {float(r_['m_free'][r_['right']].median()):.2f}, wrong "
                f"{float(r_['m_free'][~r_['right']].median()) if bool((~r_['right']).any()) else float('nan'):.2f}; "
                f"{time.time() - t0:.0f}s")
        torch.save(res, out / f"{name}.pt")
    writer.close()
    log(f"written {out}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
