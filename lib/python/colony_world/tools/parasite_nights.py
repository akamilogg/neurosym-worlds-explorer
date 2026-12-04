"""SPEC-NOCHES-SUCESIVAS: rounds of a day (the real host, Qwen with each world's frozen stack, answering new questions)
and a night (a new population living on Qwen's fixed surrogate, replaying what the day lived; parasite_ps1.py --night).

Subcommands:
  n0 <out> [--families add3,sub2,mul1,mid3] [--n 100]
      Qwen alone on each candidate family (free generation): accuracy, and the share of questions whose free margin is
      near 0, where a bounded write can change the verdict.
  pool <out> --groups "T=archivedp4+archivedp8;C=table1+...;L=mul1;Q=archivedq8" [--rounds 2,3] [--per-round 200]
      Qwen's free trace (verdict, margin, G, the critical step's context) and the own-neuron percept of every pool
      question: per group and round a slice of new development questions; per group its reserved questions (T and C:
      B3's reserved questions, as every earlier judge; the others: 200 new ones). Done once: G never changes.
  init <chain> --pool P --days T,L,Q [--no-rehearsal] [--homeostasis] [--a-run R --a-arm A --a-worlds 8] [--worlds 24]
      A chain: its stack (A_{w mod a_worlds} in world w, scale 1), its days and its policies. --days with one entry
      and no A: the joint reference (one population on Qwen, every group mixed).
  day <chain> --round k [--per-day 200]
      The day: every world's real host (Qwen + its stack, exact, free generation) on the round's new questions (half of
      the day's group and half shared by the earlier groups and C; without rehearsal, all of the day's group). Per world
      and question: the verdict, the real margin at Qwen's critical context (the quantity G linearizes), and the margin
      the surrogate predicts there (m_qwen + f sum_k s_k D_k . G). Writes round<k>/night.pt for the night.
  consolidate <chain> --round k
      Appends the night's population (round<k>/night run) to the stack; with --homeostasis, rescales every world's whole
      stack by one factor so that its mean per-layer norm over the day's questions is at most 1.
  judge <chain> --round k [--ablate]
      The exact judge on every group's reserved questions: Qwen alone and each world's stack (with --ablate, also the
      stack without each of its members), per group against Qwen, with the surrogate's prediction beside it.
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
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer  # noqa: E402
from colony_world.tools.host_b2a_surrogate import NICHE, OUTSIDE  # noqa: E402
from colony_world.tools.parasite_free_margin import margin_G_batch, population_writes, trace_part_batched  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from colony_world.tools.parasite_ps1 import graph  # noqa: E402
from parasite_world.host import Host, cache_length, encode  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402

B1 = os.path.join(root, "runs", "colony-host-b1")
EMB = os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt")
LIFE_START = 2000  # pool development questions start here: after every slice an earlier life used
MAX_NEW = 8


def logger(path):
    f = open(path, "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        f.write(msg + "\n")
        f.flush()
    return log


def b1_args():
    b1 = json.load(open(os.path.join(B1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    return b1, beta, lo, hi


def load_host(tasks):
    """Qwen in fp32 (the exact judge's dtype), its chat prefix, a Writer on the colony layers."""
    from parasite_world.__main__ import load
    b1, beta, lo, hi = b1_args()
    dev = torch.device("cuda")
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, tasks, MAX_NEW + 2), capture=False)
    plain.close()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    writer = Writer(model, list(range(lo, hi)), beta)
    return dict(model=model, tok=tok, plain=plain, Pf=len(plain.prefix()), im_end=im_end,
                eos={tok.eos_token_id, im_end}, writer=writer, layers=list(range(lo, hi)), beta=beta, lo=lo,
                L=hi - lo, H=H, dev=dev)


def trace(hs, tasks, batch_size=4, log=None, tag=""):
    return trace_part_batched(hs["model"], hs["tok"], hs["plain"], hs["writer"], hs["Pf"], hs["eos"], hs["im_end"],
                              hs["layers"], hs["beta"], tasks, None, 1.0, MAX_NEW, batch_size=batch_size,
                              compute_forced=False, log=log, tag=tag)


@torch.no_grad()
def percepts(hs, tasks):
    """The own neuron's activation (down_proj input) at the prompt's last token, every colony neuron: (Q, L*H) half."""
    model, dev, cap = hs["model"], hs["dev"], {}
    handles = []
    for li in hs["layers"]:
        def hook(module, inputs, li=li):
            cap[li] = inputs[0][0, -1].detach()
        handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    out = []
    try:
        for t in tasks:
            model.model(input_ids=torch.tensor([encode(hs["tok"], t["prompt"])], device=dev))
            out.append(torch.cat([cap[li] for li in hs["layers"]]).half().cpu())
    finally:
        for h in handles:
            h.remove()
    return torch.stack(out)


# ---------------------------------------------------------------- n0

def cmd_n0(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = logger(out / "log.txt")
    fams = a.families.split(",")
    tasks = {f: stream("life", [f], a.n, start=LIFE_START) for f in fams}
    hs = load_host([t for v in tasks.values() for t in v])
    rep = {}
    for f in fams:
        r = trace(hs, tasks[f], batch_size=a.batch_size)
        ok = r["valid"]
        m = r["m_free"]
        near = {f"|m|<{x}": float(((m.abs() < x) & ok).float().mean()) for x in (0.5, 1, 2)}
        rep[f] = dict(right=float(r["right"].float().mean()), valid=float(ok.float().mean()),
                      wrong_near=float(((~r["right"]) & ok & (m > -1)).float().mean()),
                      right_near=float((r["right"] & ok & (m < 1)).float().mean()), **near)
        log(f"{f}: right {rep[f]['right']:.2f}, valid {rep[f]['valid']:.2f}, wrong with m > -1 "
            f"{rep[f]['wrong_near']:.2f}, right with m < 1 {rep[f]['right_near']:.2f}, "
            + ", ".join(f"{k} {v:.2f}" for k, v in near.items()))
    json.dump(rep, open(out / "n0.json", "w"), indent=1)


# ---------------------------------------------------------------- pool

def parse_groups(s):
    return {k: v.split("+") for k, v in (x.split("=") for x in s.split(";") if x)}


def cmd_pool(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = logger(out / "log.txt")
    t0 = time.time()
    groups = parse_groups(a.groups)
    rounds = [int(x) for x in a.rounds.split(",")]
    b1, *_ = b1_args()
    P = pools(b1)
    tasks, life, reserved = [], {}, {}

    def add(ts):
        i0 = len(tasks)
        tasks.extend(ts)
        return list(range(i0, len(tasks)))
    for g, fams in groups.items():
        life[g] = {}
        for k, r in enumerate(rounds):  # a slice of new questions per round, the same in every chain
            start = LIFE_START + k * a.per_round
            if any(f in ("archivedp4", "archivedp8") for f in fams):  # paired scenes: whole, round robin
                assert a.per_round % (2 * len(fams)) == 0
            life[g][r] = add(stream("life", fams, a.per_round, start=start))
        if fams == NICHE:
            reserved[g] = add(P["reserved tables"])
        elif fams == OUTSIDE:
            reserved[g] = add(P["reserved outside"])
        else:
            reserved[g] = add([t for f in fams for t in stream("confirmation", [f], a.reserved // len(fams),
                                                                   start=3000)])
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(ids), "a question in two slices"
    log(f"pool: {len(tasks)} questions; groups {groups}; rounds {rounds}")
    hs = load_host(tasks)
    r = trace(hs, tasks, batch_size=a.batch_size, log=log, tag="pool")
    log(f"  traced: right {int(r['right'].sum())}/{len(tasks)}, invalid {int((~r['valid']).sum())}; "
        f"{time.time() - t0:.0f}s")
    X = percepts(hs, tasks)
    emb = torch.load(EMB, weights_only=False)
    Xd = emb["sets"]["life"]["neuron_last"].float().reshape(len(emb["sets"]["life"]["ids"]), -1)
    mu, sd = Xd.mean(0), Xd.std(0).clamp_min(1e-6)  # the development normalization every earlier population used
    rid = {q: i for i, q in enumerate(emb["sets"]["reserved"]["ids"])}
    both = [i for i, q in enumerate(ids) if q in rid]
    if both:  # a check: the same percepts as the diagnostic's on the questions both have
        Xe = emb["sets"]["reserved"]["neuron_last"].float().reshape(len(rid), -1)[[rid[ids[i]] for i in both]]
        err = float((X[both].float() - Xe).abs().max())
        log(f"  percepts against embeddings.pt on {len(both)} reserved questions: max |diff| {err:.1e}")
    qwen = Path(root) / "runs" / "parasite-stack-virtual" / "qwen" / "qwen.pt"
    if qwen.exists():  # a check: the same free trace as the earlier host files on the questions both have
        q0 = torch.load(qwen, weights_only=False)["reserved"]
        qi = {q: i for i, q in enumerate(q0["ids"])}
        both = [i for i, q in enumerate(ids) if q in qi]
        j = [qi[ids[i]] for i in both]
        agree = float((r["right"][both] == q0["right"][j]).float().mean())
        gerr = float((r["G_free"][both].float() - q0["G_free"][j].float()).norm() / q0["G_free"][j].float().norm())
        log(f"  trace against {qwen.parent.name}/qwen.pt on {len(both)} questions: verdicts agree {agree:.3f}, "
            f"relative G error {gerr:.1e}")
    for g in groups:
        for rr, ix in life[g].items():
            log(f"  {g} round {rr}: Qwen right {float(r['right'][ix].float().mean()):.2f}")
        log(f"  {g} reserved: Qwen right {int(r['right'][reserved[g]].sum())}/{len(reserved[g])}")
    torch.save(dict(groups=groups, rounds=rounds, life=life, reserved=reserved, tasks=tasks, right=r["right"],
                    valid=r["valid"], step=r["step"], a_tok=r["a_tok"], b_tok=r["b_tok"], m=r["m_free"],
                    G=r["G_free"], ctx=r["ctx"], start=r["start"], X=X, mu=mu.half(), sd=sd.half(), lo=hs["lo"],
                    L=hs["L"], H=hs["H"], beta=hs["beta"]), out / "pool.pt")
    log(f"written {out / 'pool.pt'}; {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- chain state

def load_chain(path):
    return json.load(open(Path(path) / "chain.json"))


def save_chain(path, ch):
    json.dump(ch, open(Path(path) / "chain.json", "w"), indent=1)


def cmd_init(a):
    out = Path(a.chain)
    out.mkdir(parents=True, exist_ok=True)
    stack = []
    if a.a_run:
        stack.append(dict(run=a.a_run, arm=a.a_arm, world_of=[w % a.a_worlds for w in range(a.worlds)],
                          scale=[1.] * a.worlds, round=1))
    ch = dict(pool=a.pool, days=a.days.split(","), rehearsal=not a.no_rehearsal, homeostasis=a.homeostasis,
              relinearize=a.relinearize, verify=a.verify,
              worlds=a.worlds, a_worlds=a.a_worlds if a.a_run else 0, f=1.0, stack=stack, log=[])
    save_chain(out, ch)
    print(json.dumps(ch, indent=1))


def normalized(pool, idx, dev):
    return ((pool["X"][idx].float() - pool["mu"].float()) / pool["sd"].float()).clamp(-3, 3).to(dev)


class Stack:
    """The chain's frozen populations, each world's write per question: sum_k s_kw D_k(world_of_k[w]) (Q, L, H)."""

    def __init__(self, ch, L, H, lo, dev):
        self.L, self.H, self.dev = L, H, dev
        self.nbr, self.cw = graph(lo, L, H, dev)
        self.members = []
        for m in ch["stack"]:
            st = torch.load(Path(root) / m["run"] / "state.pt", weights_only=False)
            ra = json.load(open(Path(root) / m["run"] / "ps1.json"))["args"]
            self.members.append((m, st, ra))

    def writes(self, k, w, X):
        """Member k's write in world w on the questions whose normalized percepts are X: (Q, L, H), unscaled."""
        m, st, ra = self.members[k]
        return population_writes(st, m["arm"], m["world_of"][w], X, ra, self.nbr, self.cw, self.L, self.H, self.dev)


def round_questions(pool, ch, rnd, per_day):
    """The day's new questions: per group, the first n of its round slice (the joint reference: every group, slices
    of every round, in equal parts). Returns pool indices and the day's group first (the night's "tables")."""
    days = ch["days"]
    rs = pool["rounds"]
    if len(days) == 1 and not ch["stack"]:  # the joint reference: every group mixed
        gs = list(pool["groups"])
        per = per_day // len(gs)
        pick = {g: [i for r in rs for i in pool["life"][g][r]][:per] for g in gs}
        return [i for g in gs for i in pick[g]], [], {g: len(v) for g, v in pick.items()}
    day = days[rnd - 1]
    slice_ = lambda g: pool["life"][g][rnd]  # noqa: E731
    if not ch["rehearsal"]:
        own = slice_(day)[:per_day]
        return own, [], {day: len(own)}
    earlier = [g for g in days[:rnd - 1]] + [g for g in pool["groups"] if g not in days]
    own = slice_(day)[:per_day // 2]
    rest, counts = [], {day: len(own)}
    share = per_day - len(own)
    for k, g in enumerate(earlier):
        n = share // len(earlier) + (1 if k < share % len(earlier) else 0)
        if "archivedp4" in pool["groups"][g]:
            n -= n % 4  # whole paired scenes, both table sizes
        rest += slice_(g)[:n]
        counts[g] = n
    return own, rest, counts


@torch.no_grad()
def generate_rows(hs, t, D, F, start, ctx=None, a_tok=None, b_tok=None):
    """Greedy free generation of R rows on one question (D (R, L, H)), each row's verdict; with ctx, also each row's
    margin logit(a_tok) - logit(b_tok) after the teacher-forced ctx (the cache cropped back to the prompt)."""
    model, dev, writer, eos = hs["model"], hs["dev"], hs["writer"], hs["eos"]
    R = D.shape[0]
    pid = hs["plain"].encode(t["prompt"])
    ends = torch.tensor(sorted(eos), device=dev)
    writer.arm(D, F, start)
    m = None
    try:
        o = model.model(input_ids=torch.tensor([pid] * R, device=dev), use_cache=True)
        past = o.past_key_values
        lg0 = model.lm_head(o.last_hidden_state[:, -1]).float()
        nxt = lg0.argmax(-1)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        new = []
        for step in range(MAX_NEW):
            new.append(nxt)
            done |= torch.isin(nxt, ends)
            if bool(done.all()) or step == MAX_NEW - 1:
                break
            o = model.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
        if ctx is not None:
            assert ctx[:len(pid)] == pid
            if len(ctx) == len(pid):
                lg = lg0
            else:
                if hasattr(past, "crop"):
                    past.crop(len(pid))
                else:  # the legacy cache: per layer (key, value), each (R, heads, T, d)
                    past = tuple((k_[:, :, :len(pid)], v_[:, :, :len(pid)]) for k_, v_ in past)
                writer.arm(D, F, 0)  # every fed position is past the prefix: written whole
                o = model.model(input_ids=torch.tensor([ctx[len(pid):]] * R, device=dev), past_key_values=past,
                                use_cache=True)
                lg = model.lm_head(o.last_hidden_state[:, -1]).float()
            m = (lg[:, a_tok] - lg[:, b_tok]).cpu()
    finally:
        writer.disarm()
    toks = torch.stack(new, 1).tolist()
    right = []
    for row in toks:
        cut = []
        for v in row:
            if v in eos:
                break
            cut.append(v)
        right.append(bool(verdict(hs["tok"].decode(cut), t["answer"])))
    return torch.tensor(right), m


def stack_D(stack, W, X, idx_q, scales, skip=None):
    """(W, Q, L, H) every world's stack write on the questions X, without member `skip`."""
    D = None
    for k in range(len(stack.members)):
        if k == skip:
            continue
        for w in range(W):
            d = stack.writes(k, w, X) * scales[k][w]
            if D is None:
                D = torch.zeros(W, len(idx_q), stack.L, stack.H, device=stack.dev)
            D[w] += d
    return D if D is not None else torch.zeros(W, len(idx_q), stack.L, stack.H, device=stack.dev)


def cmd_day(a):
    chd = Path(a.chain)
    ch = load_chain(chd)
    rd = chd / f"round{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    log = logger(rd / "day.txt")
    t0 = time.time()
    pool = torch.load(Path(root) / ch["pool"], weights_only=False)
    own, rest, counts = round_questions(pool, ch, a.round, a.per_day)
    lived = own + rest
    tasks = [pool["tasks"][i] for i in lived]
    hs = load_host(tasks + [pool["tasks"][i] for g in pool["reserved"] for i in pool["reserved"][g]])
    dev, L, H, W, f = hs["dev"], hs["L"], hs["H"], ch["worlds"], ch["f"]
    stack = Stack(ch, L, H, hs["lo"], dev)
    scales = [m["scale"] for m in ch["stack"]]
    log(f"day {a.round}: {len(lived)} new questions {counts}; {W} worlds, stack of {len(ch['stack'])}; "
        f"{time.time() - t0:.0f}s")
    G = pool["G"][lived].float().to(dev).view(len(lived), -1)
    ok = pool["valid"][lived].to(dev)
    mq = pool["m"][lived].float().to(dev)
    Xl = normalized(pool, lived, dev)
    right = torch.zeros(W, len(lived), dtype=torch.bool)
    m_real = torch.zeros(W, len(lived))
    m_pred = torch.zeros(W, len(lived))
    qwen_right = torch.zeros(len(lived), dtype=torch.bool)
    qwen_m = torch.zeros(len(lived))
    G_real = torch.zeros(W, len(lived), L, H, dtype=torch.half) if ch.get("relinearize") else None
    for c0 in range(0, len(lived), a.chunk):
        cq = list(range(c0, min(c0 + a.chunk, len(lived))))
        Dc = stack_D(stack, W, Xl[cq], cq, scales)  # (W, Qc, L, H)
        m_pred[:, cq] = (mq[cq][None] + f * (Dc.view(W, len(cq), -1) * G[cq][None]).sum(2)).cpu()
        for j, q in enumerate(cq):
            i = lived[q]
            D = torch.cat([torch.zeros(1, L, H, device=dev), Dc[:, j]])
            F = torch.cat([torch.zeros(1, device=dev), torch.full((W,), f, device=dev)])
            r_, m_ = generate_rows(hs, pool["tasks"][i], D, F, pool["start"][i], pool["ctx"][i],
                                   int(pool["a_tok"][i]), int(pool["b_tok"][i]))
            qwen_right[q], qwen_m[q] = r_[0], m_[0]
            right[:, q], m_real[:, q] = r_[1:], m_[1:]
            if G_real is not None:  # relinearize: each world's margin and G at its real host, Qwen's critical context
                ms = []
                for w0 in range(0, W, a.grad_batch):  # the full logits of a backward: a few rows at a time
                    nb_ = min(a.grad_batch, W - w0)
                    ms_, Gs = margin_G_batch(hs["model"], hs["layers"], hs["beta"], [pool["ctx"][i]] * nb_,
                                             [pool["start"][i]] * nb_, [int(pool["a_tok"][i])] * nb_,
                                             [int(pool["b_tok"][i])] * nb_, Dc[w0:w0 + nb_, j], f)
                    G_real[w0:w0 + nb_, q] = Gs.half().cpu()
                    ms += ms_
                gm = float((torch.tensor(ms) - m_[1:]).abs().max())
                assert gm < 1e-2, f"the backward's margin differs from the forward's by {gm}"
        log(f"  {c0 + len(cq)}/{len(lived)}; {time.time() - t0:.0f}s")
    agree = float((qwen_right == pool["right"][lived]).float().mean())
    okq = pool["valid"][lived]
    merr = float((qwen_m[okq] - pool["m"][lived][okq].float()).abs().max()) if bool(okq.any()) else float("nan")
    log(f"  Qwen row against the pool's trace: verdicts agree {agree:.3f}, margin max |diff| {merr:.1e}")
    # the night's margins: the day's real margin, its sign held to the day's verdict; unreadable at Qwen: inert
    okc = ok.cpu()
    m_n = torch.where(right, m_real.clamp_min(1e-4), m_real.clamp_max(-1e-4))
    m_n = torch.where(okc[None], m_n, (right.float() * 2 - 1) * 1e-4)
    # the gap between surrogate and reality, by group: the verdict change against Qwen, predicted and real
    grp = {}
    for g in pool["groups"]:
        gi = {i for r in pool["life"][g].values() for i in r}
        grp[g] = torch.tensor([i in gi for i in lived])
    q_r = pool["right"][lived]
    real_net = right.int() - q_r.int()[None]
    pred_net = (m_pred > 0).int() - q_r.int()[None]
    summary = dict(round=a.round, counts=counts, groups={})
    for g, sel in grp.items():
        if not bool(sel.any()):
            continue
        rn, pn = real_net[:, sel].sum(1).float(), pred_net[:, sel].sum(1).float()
        flips = (real_net[:, sel] != 0) | (pred_net[:, sel] != 0)
        seen = float(((real_net[:, sel] == pred_net[:, sel]) & flips).sum() / flips.sum().clamp_min(1))
        summary["groups"][g] = dict(n=int(sel.sum()), qwen_right=int(q_r[sel].sum()),
                                    stack_right=float(right[:, sel].sum(1).float().mean()),
                                    real_net=float(rn.mean()), predicted_net=float(pn.mean()), changes_seen=seen,
                                    margin_gap=float((m_pred[:, sel] - m_real[:, sel])[:, okc[sel]].abs().median()))
        s = summary["groups"][g]
        log(f"  {g}: {s['n']} questions, Qwen right {s['qwen_right']}, stack right {s['stack_right']:.1f}; net vs Qwen "
            f"real {s['real_net']:+.1f}, surrogate {s['predicted_net']:+.1f}; changes the surrogate gets "
            f"{s['changes_seen']:.2f}; median |m_pred - m_real| {s['margin_gap']:.2f}")
    # the night's file: the cache's layout (parasite_ps1.py --night); the day's group as the "tables"
    res_idx = [i for g in pool["groups"] for i in pool["reserved"][g]]
    first_g = next(iter(pool["groups"]))
    n_rt = len(pool["reserved"][first_g])
    Xr = normalized(pool, res_idx, dev)
    Gr = pool["G"][res_idx].float().to(dev).view(len(res_idx), -1)
    okr = pool["valid"][res_idx].to(dev)
    rp = torch.zeros(W, len(res_idx))
    for c0 in range(0, len(res_idx), a.chunk):
        cq = list(range(c0, min(c0 + a.chunk, len(res_idx))))
        Dc = stack_D(stack, W, Xr[cq], cq, scales)
        rp[:, cq] = (pool["m"][res_idx][cq].float().to(dev)[None]
                     + f * (Dc.view(W, len(cq), -1) * Gr[cq][None]).sum(2)).cpu()
    rr = pool["right"][res_idx]
    rp = torch.where(okr.cpu()[None], rp, (rr.float() * 2 - 1)[None] * 1e-4)

    def part(ix, fam=False):
        g_ = pool["G"][ix].clone()
        g_[~pool["valid"][ix]] = 0
        d = dict(G=g_, m0=pool["m"][ix].float(), id=[pool["tasks"][i]["id"] for i in ix])
        if fam:
            d["family"] = [pool["tasks"][i]["family"] for i in ix]
        return d
    data = {"life tables": part(own), "life outside": part(rest, True),
            "reserved tables": part(res_idx[:n_rt]), "reserved outside": part(res_idx[n_rt:], True)}
    if G_real is not None:
        G_real[:, ~okc] = 0
        q_g = pool["G"][lived].to(dev).float().view(len(lived), -1)
        cosg = torch.stack([torch.nn.functional.cosine_similarity(  # world by world: little host memory
            G_real[w].to(dev).float().view(len(lived), -1), q_g, dim=1).cpu() for w in range(W)])
        del q_g
        for g, sel in grp.items():
            if bool(sel.any()):
                summary["groups"][g]["cos_G_real_qwen"] = float(cosg[:, sel & okc].mean())
        log("  relinearized: cosine of each world's G with Qwen's, by group: " + ", ".join(
            f"{g} {summary['groups'][g]['cos_G_real_qwen']:.2f}" for g in summary["groups"]))
    torch.save(dict(data=data, life_m=m_n, life_G=G_real, reserved_m=rp, Xl=Xl.half().cpu(), Xr=Xr.half().cpu(), lived=lived,
                    right=right, m_real=m_real, m_pred=m_pred, qwen_right=qwen_right, summary=summary,
                    worlds=W), rd / "night.pt")
    ch["log"].append(dict(step="day", **summary))
    save_chain(chd, ch)
    log(f"written {rd / 'night.pt'}; {time.time() - t0:.0f}s")


def cmd_consolidate(a):
    chd = Path(a.chain)
    ch = load_chain(chd)
    rd = chd / f"round{a.round}"
    run = (rd / "night").resolve()
    log = logger(rd / "consolidate.txt")
    if any(m.get("round") == a.round for m in ch["stack"]):
        log(f"round {a.round} already in the stack")
        return
    pool = torch.load(Path(root) / ch["pool"], weights_only=False)
    night = torch.load(rd / "night.pt", weights_only=False)
    W = ch["worlds"]
    ch["stack"].append(dict(run=str(run.relative_to(Path(root).resolve())).replace("\\", "/"), arm="night",
                            world_of=list(range(W)), scale=[1.] * W, round=a.round))
    entry = dict(step="consolidate", round=a.round)
    if ch.get("verify"):  # the night proposes a direction, the world picks the step: exact, on the day's questions
        lived = night["lived"]
        tasks = [pool["tasks"][i] for i in lived]
        hs = load_host(tasks)
        dev, L, H = hs["dev"], hs["L"], hs["H"]
        stack = Stack(ch, L, H, hs["lo"], dev)
        K = len(stack.members) - 1  # the new member
        S = [float(x) for x in ch["verify"].split(",")]
        X = night["Xl"].float().to(dev)
        scales = [m["scale"] for m in ch["stack"]]
        right = torch.zeros(W, len(S), len(lived))
        for c0 in range(0, len(lived), a.chunk):
            cq = list(range(c0, min(c0 + a.chunk, len(lived))))
            Dold = stack_D(stack, W, X[cq], cq, scales, skip=K)
            Bn = torch.stack([stack.writes(K, w, X[cq]) for w in range(W)])  # (W, Qc, L, H)
            for j, q in enumerate(cq):
                D = torch.cat([Dold[:, j] + s_ * Bn[:, j] for s_ in S])  # rows: scale-major
                F = torch.full((len(D),), ch["f"], device=dev)
                r_ = generate_rows(hs, tasks[q], D, F, pool["start"][lived[q]])[0]
                right[:, :, q] = r_.view(len(S), W).T.float()
        tot = right.sum(2)  # (W, len(S))
        best = torch.tensor([max(range(len(S)), key=lambda k: (float(tot[w, k]), S[k])) for w in range(W)])
        chosen = [S[int(b)] for b in best]
        ch["stack"][-1]["scale"] = chosen
        entry.update(verify_scales=S, right=tot.tolist(), chosen=chosen)
        log(f"round {a.round}: verified on the {len(lived)} questions of the day; right by scale {S}: "
            f"{[round(float(x), 1) for x in tot.mean(0)]} (mean over worlds); chosen {chosen}")
    if ch["homeostasis"]:
        dev = torch.device("cuda")
        stack = Stack(ch, pool["L"], pool["H"], pool["lo"], dev)
        X = night["Xl"].float().to(dev)
        scales = [m["scale"] for m in ch["stack"]]
        norm = torch.stack([stack_D(stack, W, X[c0:c0 + a.chunk], list(range(len(X[c0:c0 + a.chunk]))), scales)
                            .norm(dim=3).sum(dim=(1, 2)).cpu() for c0 in range(0, len(X), a.chunk)]).sum(0) / (
            len(X) * pool["L"])  # (W,) the mean per-layer norm over the day's questions  # (W,) the mean per-layer norm over the day's questions
        c = 1 / norm.clamp_min(1)
        for m in ch["stack"]:
            m["scale"] = [s * float(c[w]) for w, s in enumerate(m["scale"])]
        entry.update(norm_before=norm.tolist(), factor=c.tolist())
        log(f"round {a.round}: stack norm before {float(norm.mean()):.2f} (max {float(norm.max()):.2f}); factor "
            f"{float(c.mean()):.2f}")
    ch["log"].append(entry)
    save_chain(chd, ch)
    log(f"stack: {[(m['run'], m['arm']) for m in ch['stack']]}")


def cmd_judge(a):
    from colony_world.tools.parasite_judge import world_stats
    chd = Path(a.chain)
    ch = load_chain(chd)
    rd = chd / f"round{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    log = logger(rd / "judge.txt")
    t0 = time.time()
    pool = torch.load(Path(root) / ch["pool"], weights_only=False)
    res_idx = [i for g in pool["groups"] for i in pool["reserved"][g]]
    hs = load_host([pool["tasks"][i] for i in res_idx])
    dev, L, H, W, f = hs["dev"], hs["L"], hs["H"], ch["worlds"], ch["f"]
    stack = Stack(ch, L, H, hs["lo"], dev)
    K = len(stack.members)
    scales = [m["scale"] for m in ch["stack"]]
    abl = list(range(K)) if (a.ablate and K > 1) else []
    R = 1 + W * (1 + len(abl))
    X = normalized(pool, res_idx, dev)
    G = pool["G"][res_idx].float().to(dev).view(len(res_idx), -1)
    Q = len(res_idx)
    right = torch.zeros(R, Q, dtype=torch.bool)
    pred = torch.zeros(W, Q)
    for c0 in range(0, Q, a.chunk):
        cq = list(range(c0, min(c0 + a.chunk, Q)))
        Ds = [stack_D(stack, W, X[cq], cq, scales)] + [stack_D(stack, W, X[cq], cq, scales, skip=k) for k in abl]
        pred[:, cq] = (pool["m"][res_idx][cq].float().to(dev)[None]
                       + f * (Ds[0].view(W, len(cq), -1) * G[cq][None]).sum(2)).cpu()
        for j, q in enumerate(cq):
            D = torch.cat([torch.zeros(1, L, H, device=dev)] + [d[:, j] for d in Ds])
            F = torch.cat([torch.zeros(1, device=dev), torch.full((R - 1,), f, device=dev)])
            i = res_idx[q]
            right[:, q] = generate_rows(hs, pool["tasks"][i], D, F, pool["start"][i])[0]
        log(f"  {c0 + len(cq)}/{Q}; {time.time() - t0:.0f}s")
    qr = right[0]
    agree = float((qr == pool["right"][res_idx]).float().mean())
    ok = pool["valid"][res_idx]
    pred_right = torch.where(ok[None], pred > 0, pool["right"][res_idx][None])
    out = dict(round=a.round, stack=[(m["run"], m["arm"]) for m in ch["stack"]], qwen_agree=agree, groups={})
    log(f"round {a.round}: {Q} reserved questions, {W} worlds, stack of {K}; Qwen against the pool {agree:.3f}")
    a_of = [w % ch["a_worlds"] for w in range(W)] if ch["a_worlds"] else list(range(W))
    for g in pool["groups"]:
        sel = torch.tensor([i in set(pool["reserved"][g]) for i in res_idx])
        net = lambda rows: (rows[:, sel].int() - qr[sel].int()[None]).T  # noqa: E731  (Q_g, W)
        full = world_stats(net(right[1:1 + W]))
        byA = torch.tensor(full["per_world"]).float()
        groupsA = torch.stack([byA[[w for w in range(W) if a_of[w] == j]].mean() for j in sorted(set(a_of))])
        se_A = float(groupsA.std() / math.sqrt(len(groupsA))) if len(groupsA) > 1 else float("nan")
        p_net = (pred_right[:, sel].int() - qr[sel].int()[None]).sum(1).float()
        e = dict(n=int(sel.sum()), qwen_right=int(qr[sel].sum()), net=full["mean"], se_worlds=full["se"],
                 se_over_A=se_A, positive=full["positive"], negative=full["negative"], p_t=full["p_t"],
                 per_world=full["per_world"], predicted=float(p_net.mean()))
        for kk, k in enumerate(abl):
            rows = right[1 + W * (1 + kk):1 + W * (2 + kk)]
            e[f"without {k}"] = world_stats(net(rows))["mean"]
        out["groups"][g] = e
        log(f"  {g}: Qwen {e['qwen_right']}/{e['n']}; stack {e['net']:+.1f} ± {e['se_worlds']:.1f} (± {se_A:.1f} over "
            f"the A's), {e['positive']}+/{e['negative']}-, p {e['p_t']:.3g}; surrogate {e['predicted']:+.1f}"
            + "".join(f"; without {k}: {e[f'without {k}']:+.1f}" for k in abl))
    tot = sum(out["groups"][g]["net"] for g in out["groups"])
    log(f"  total {tot:+.1f}; {time.time() - t0:.0f}s")
    json.dump(out, open(rd / "judge.json", "w"), indent=1)
    ch["log"].append(dict(step="judge", round=a.round, total=tot,
                          groups={g: out["groups"][g]["net"] for g in out["groups"]}))
    save_chain(chd, ch)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("n0")
    p.add_argument("out")
    p.add_argument("--families", default="add3,sub2,mul1,mid3")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p = sub.add_parser("pool")
    p.add_argument("out")
    p.add_argument("--groups", required=True)
    p.add_argument("--rounds", default="2,3")
    p.add_argument("--per-round", type=int, default=200)
    p.add_argument("--reserved", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p = sub.add_parser("init")
    p.add_argument("chain")
    p.add_argument("--pool", required=True, help="the pool.pt, relative to the repository")
    p.add_argument("--days", required=True)
    p.add_argument("--no-rehearsal", action="store_true")
    p.add_argument("--homeostasis", action="store_true")
    p.add_argument("--relinearize", action="store_true", help="the day also gives each world's G at its real host")
    p.add_argument("--verify", default="", help="scales of the new member tried in exact on the day's questions, "
                                                 "e.g. 0,0.25,0.5,1: each world keeps its best")
    p.add_argument("--a-run", default="")
    p.add_argument("--a-arm", default="lamarck, tables, perceives")
    p.add_argument("--a-worlds", type=int, default=8)
    p.add_argument("--worlds", type=int, default=24)
    for name in ("day", "consolidate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("chain")
        p.add_argument("--round", type=int, required=True)
        p.add_argument("--per-day", type=int, default=200)
        p.add_argument("--chunk", type=int, default=25)
        p.add_argument("--ablate", action="store_true")
        p.add_argument("--grad-batch", type=int, default=4, help="rows per backward when relinearizing")
    a = ap.parse_args()
    {"n0": cmd_n0, "pool": cmd_pool, "init": cmd_init, "day": cmd_day, "consolidate": cmd_consolidate,
     "judge": cmd_judge}[a.cmd](a)


if __name__ == "__main__":
    main()
