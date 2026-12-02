"""PS1 (SPEC-PARASITOS-RECIPROCIDAD §7, §8): a world of parasites on the surrogate.

Parasites live on the neurons of Qwen's MLP graph in layers 0..10 (the parasite substrate: the k strongest |W.W| edges
both ways, at most --node-cap per neuron), each with a species seed and a 64-number code that select a small generated
map (as the ecosystem's §6.2: W(s, c) = W0(s) + sum_k c_k u_k(s) v_k(s)^T) from its percepts to its decisions. One
decision per task (§7.2): its write a in [-1, 1] on its own neuron, whether to move, and how much the neighbours' energy
field draws it. A world's write per layer is the sum of its parasites' a on their neurons, held to norm 1 (the bound
beta * ||h|| shared by all who write in that layer, as the ecosystem's projection). Its first-order shift of question q's
margin is f * sum_l w_l . G_{q,l} (G from parasite_p0.py's cache), and its verdict against the host alone
1[m0 + shift > 0] - 1[m0 > 0].
Every tick all worlds serve the same --batch questions (half the paired tables, half the competent families). The
world's verdicts pay kappa per rescue, charge kappa per damage, shared by its credit (§7.3):
- eligibility: in proportion to |a|;
- influence: a rescue to those whose own contribution a_i * s_l * G_{q,l_i,n_i} pushed the right way, a damage from
  those who pushed the wrong way, in proportion;
- ablation: each species its counterfactual verdict - the world's minus the world without that species (exact at
  first order) - shared by its members in proportion to |a|.
Then transmission: a fraction tau of what each earned is laid on its neuron and flows one step along the edges (by
conductance) to whoever lives on the neighbours. Plus a basal income shared by the living, metabolism, chance mortality,
movement along edges, birth with recombination inside the species and mutation, new species now and then. Controls:
shuffled (each tick the pay vector of a paired influence world, sampled onto this world's living and rescaled to its
total), niche-only (influence, paid on the tables alone) and no pay. Measured on the reserved questions: rescues and
damages of each world's write, its cosine with B's directions, where the parasites gather, and whether a parasite's
lifetime contribution predicts its children. The final writes are saved for the exact judge.
--write-scale sqrtn (§10, option B): each parasite's write is divided by the square root of how many parasites live in
its layer in its world, so the layer's norm is the root mean square of their writes (each on its own neuron): the bound
is reached only if nearly all write at full strength, and the population can lower its strength; "cap" (the default)
keeps the projection alone, which saturates the bound whenever a few hundred write.
--verdict exact (PSx, §12, option A of §10): the life is paid by the exact verdict, in free generation with the key-value
cache, of each world's write against the host alone (tools/parasite_judge.exact_one; the same development questions),
without gradients; the shares still come from the operator's first-order attribution (G). Its arms (ARMS_X) start from
a surrogate run's final populations (--resume <run>/state.pt, each arm from its source arm, world by world). Credit
"influence+form": a rescue to whoever pushed the right way and a damage of the margin (the exact forced margin turned
wrong too) from whoever pushed the wrong way, as "influence"; a damage of form (the forced margin still right, the free
answer wrong: what the first order cannot see) from everyone who writes, by their share of the world's write energy
(a_i s_l)^2. "influence" charges every damage by G, so a damage of form where no one pushed the wrong way costs no one.
Credit "divergence" (§13, D1): every verdict change is shared by whoever pushed the divergence margin up - the host
alone's d = logit(the world's token) - logit(its own) at the first step where their free generations part
(parasite_divergence), its G from one backward of the host alone per new (question, step, pair), cached - in
proportion to c_i = f a_i s_l G^d[l_i, n_i] > 0: +kappa for a rescue, -kappa for a damage (--arm-set d).
Every run saves its state (state.pt) at every log and at the end, for a later start.
Usage: parasite_ps1.py <out_dir> [--ticks 2000] [--worlds-per-arm 8] [--n-max 4096] [--write-scale cap|sqrtn]
       parasite_ps1.py <out_dir> --verdict exact --resume runs/parasite-ps1-sqrtn2/state.pt --write-scale sqrtn
                       --ticks 300 --log-every 25
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.tools.host_b1 import directions, row_space_bases  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402

ARMS = [  # name, credit, tau, pay, source arm (for a start from a saved state)
    ("eligibility, tau 0", "eligibility", 0., "full", None),
    ("influence, tau 0", "influence", 0., "full", None),
    ("influence, tau 0.2", "influence", .2, "full", None),
    ("influence, tau 0.5", "influence", .5, "full", None),
    ("ablation, tau 0.2", "ablation", .2, "full", None),
    ("shuffled (yoked to influence, tau 0.2)", "influence", .2, "shuffled", None),
    ("niche-only (influence, tau 0.2)", "influence", .2, "niche", None),
    ("no pay", "influence", .2, "none", None),
]
ARMS_D = [  # D1 (§13.5): all from PSx's "influence, tau 0" worlds
    ("divergence, tau 0", "divergence", 0., "full", "influence, tau 0"),
    ("influence, tau 0", "influence", 0., "full", "influence, tau 0"),
    ("shuffled (yoked to divergence, tau 0)", "divergence", 0., "shuffled", "influence, tau 0"),
    ("no pay", "influence", 0., "none", "influence, tau 0"),
]
ARMS_X = [  # PSx: paid by the exact verdict, each from the surrogate run's matching arm
    ("influence, tau 0", "influence", 0., "full", "influence, tau 0"),
    ("influence+form, tau 0", "influence+form", 0., "full", "influence, tau 0"),
    ("influence+form, tau 0.2", "influence+form", .2, "full", "influence, tau 0.2"),
    ("niche-only (influence+form, tau 0.2)", "influence+form", .2, "niche", "niche-only (influence, tau 0.2)"),
    ("shuffled (yoked to influence+form, tau 0.2)", "influence+form", .2, "shuffled",
     "shuffled (yoked to influence, tau 0.2)"),
    ("no pay", "influence", .2, "none", "no pay"),
]
P_IN, P_OUT, K = 6, 3, 64  # percepts, outputs, code length


def decide_parasites(nd, w_of, E_, age_, sp, cd, field, nbr, cw, W0, U, V, L, H, threshold):
    """Per individual (its neuron nd, world w_of, energy, age, species, code): its write a, its chance to move, its pull
    towards the neighbours' field (the generated map W(s, c) = W0(s) + sum_k c_k u_k(s) v_k(s)^T on its percepts)."""
    fh = field[w_of, nd]
    fn = (field[w_of[:, None], nbr[nd]] * cw[nd]).sum(1)
    p = torch.stack([torch.ones_like(fh), E_ / threshold, age_ / 50., (nd // H).float() / L,
                     torch.tanh(fh), torch.tanh(fn)], 1)  # (n, P)
    vp = torch.einsum("nkp,np->nk", V[sp], p)  # (n, K)
    o = torch.einsum("nop,np->no", W0[sp], p) + torch.einsum("nko,nk->no", U[sp], cd * vp)
    return torch.tanh(o[:, 0]), torch.sigmoid(o[:, 1] - 2.), o[:, 2]


def world_writes(av, nd, wi, Wn, L, H, sqrtn):
    """(Wn, L * H) the worlds' writes, each layer held to norm 1, and (Wn, L) each layer's scale of its parasites' a
    (with sqrtn, 1 / sqrt(the parasites of its layer and world) times the projection's)."""
    dev = av.device
    lw = wi * L + nd // H
    pre = torch.ones(Wn * L, device=dev)
    if sqrtn:
        cnt = torch.zeros(Wn * L, device=dev).index_add_(0, lw, torch.ones_like(av))
        pre = 1 / cnt.clamp_min(1).sqrt()
    wv = torch.zeros(Wn * L * H, device=dev).index_add_(0, wi * L * H + nd, av * pre[lw]).view(Wn, L, H)
    nrm = wv.norm(dim=2, keepdim=True)
    proj = torch.where(nrm > 1, 1 / nrm.clamp_min(1e-12), torch.ones_like(nrm)).view(Wn * L)
    return (wv * proj.view(Wn, L, 1)).view(Wn, L * H), (pre * proj).view(Wn, L)


def graph(lo, L, H, dev):
    """The parasite substrate's edges among the neurons of layers lo..lo+L-1: (NODES, K) neighbours (itself where there
    is none) and conductances normalized per neuron."""
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    NODES, first = L * H, lo * H
    nbr = sub.nbr[first:first + NODES] - first
    ok = sub.valid[first:first + NODES] & (nbr >= 0) & (nbr < NODES)
    nbr = torch.where(ok, nbr, torch.arange(NODES, device=dev)[:, None])
    cw = torch.where(ok, sub.w[first:first + NODES], torch.zeros_like(sub.w[first:first + NODES]))
    return nbr, cw / cw.sum(1, keepdim=True).clamp_min(1e-12)


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx = torch.tensor(x).argsort().argsort().float()
    ry = torch.tensor(y).argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--arms", default="", help="indices of ARMS to run (all if empty)")
    ap.add_argument("--worlds-per-arm", type=int, default=8)
    ap.add_argument("--n-max", type=int, default=4096)
    ap.add_argument("--n0", type=int, default=2048)
    ap.add_argument("--node-cap", type=int, default=4)
    ap.add_argument("--species", type=int, default=16, help="species per world at the start")
    ap.add_argument("--p-species", type=float, default=.002, help="a newborn's chance of founding a species")
    ap.add_argument("--f", type=float, default=1.0)
    ap.add_argument("--ticks", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--kappa", type=float, default=300., help="energy per rescue (and per damage) of a world")
    ap.add_argument("--basal", type=float, default=2400., help="a world's basal income per tick, shared by the living")
    ap.add_argument("--metabolism", type=float, default=1.)
    ap.add_argument("--threshold", type=float, default=6.)
    ap.add_argument("--mortality", type=float, default=.02)
    ap.add_argument("--sigma", type=float, default=.1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-scale", default="cap", choices=("cap", "sqrtn"))
    ap.add_argument("--verdict", default="surrogate", choices=("surrogate", "exact"))
    ap.add_argument("--resume", default="", help="a saved state.pt to start from (each arm from its source arm)")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--arm-set", default="", choices=("", "ps", "x", "d"),
                    help="ps: ARMS, x: ARMS_X, d: ARMS_D (default: x with --verdict exact, else ps)")
    ap.add_argument("--same-arm", action="store_true",
                    help="with --resume, each arm starts from the arm of its own name (a continuation)")
    ap.add_argument("--gcache-max", type=int, default=6000, help="divergence G kept (about 100 KB each)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    dev = torch.device("cuda")
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    L = hi - lo
    data = torch.load(a.cache, weights_only=False)
    H = data["life tables"]["G"].shape[2]
    LG = torch.cat([data["life tables"]["G"], data["life outside"]["G"]]).float().to(dev).view(-1, L * H)
    Lm0 = torch.cat([data["life tables"]["m0"], data["life outside"]["m0"]]).to(dev)
    n_tab = len(data["life tables"]["m0"])
    RG = torch.cat([data["reserved tables"]["G"], data["reserved outside"]["G"]]).float().to(dev).view(-1, L * H)
    Rm0 = torch.cat([data["reserved tables"]["m0"], data["reserved outside"]["m0"]]).to(dev)
    r_tab = torch.arange(len(Rm0), device=dev) < len(data["reserved tables"]["m0"])
    # B's directions, for the cosine
    unit = lambda x: torch.nn.functional.normalize(x, dim=-1)  # noqa: E731
    refs = {"mean optimum": unit(LG.view(-1, L, H).sum(0))}
    mixed = os.path.join(root, "runs", "colony-host-b2a-surrogate", "genome_1.pt")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    B64 = row_space_bases(model, list(range(lo, hi)), 64, b1["seed"], dev)
    if a.verdict == "exact":
        from colony_world.host_link import Conduits
        from colony_world.tools.host_b1 import Writer
        from colony_world.tools.parasite_judge import exact_one_shared as exact_one
        from colony_world.tools.parasite_divergence import divergence_G, first_divergence
        from colony_world.tools.parasite_p0 import pools
        from parasite_world.host import Host, cache_length
        P = pools(b1)
        tasks = P["life tables"] + P["life outside"]  # the cache's order: LG's rows
        assert len(tasks) == len(Lm0)
        plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                     max_len=cache_length(tok, tasks, a.max_new + 2), capture=False)
        plain.close()
        Pf = len(plain.prefix())
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
        beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
        writer = Writer(model, list(range(lo, hi)), beta)
    else:
        del model
        torch.cuda.empty_cache()
    if os.path.exists(mixed):
        refs["static mixed"] = directions(B64, torch.load(mixed, weights_only=True)["static"].to(dev)[None])[0]
    b3x = os.path.join(root, "runs", "colony-host-b3x", "population_s0_contingent.pt")
    if os.path.exists(b3x):
        pop_ = torch.load(b3x, weights_only=True)
        d_ = directions(B64[..., :pop_["k"]], pop_["c"].to(dev))
        refs["B3a-x mean"] = unit((d_ * pop_["E"].to(dev).clamp_min(0)[:, None, None]).sum(0))
    top750 = torch.zeros(L, H, dtype=torch.bool, device=dev).scatter_(
        1, refs["mean optimum"].abs().topk(750, dim=1).indices, True).view(-1)
    # the graph: the substrate's layers lo..hi-1
    NODES = L * H
    nbr, cw = graph(lo, L, H, dev)
    KN = nbr.shape[1]
    layer_of = torch.arange(NODES, device=dev) // H
    # arms and worlds
    pool = {"ps": ARMS, "x": ARMS_X, "d": ARMS_D}[a.arm_set or ("x" if a.verdict == "exact" else "ps")]
    assert a.verdict == "exact" or not any(x[1] == "divergence" for x in pool), "divergence needs --verdict exact"
    sel = [int(x) for x in a.arms.split(",")] if a.arms else list(range(len(pool)))
    arms = [pool[i] for i in sel]
    Wn = len(arms) * a.worlds_per_arm
    arm_of = torch.tensor([i for i in range(len(arms)) for _ in range(a.worlds_per_arm)], device=dev)
    # a shuffled world pays its paired world's vector: the arm fully paid with the same credit and tau
    sh = next((x for x in arms if x[3] == "shuffled"), None)
    ref_arm = None if sh is None else next(
        (i for i, x in enumerate(arms) if x[3] == "full" and x[1] == sh[1] and x[2] == sh[2]), None)
    assert sh is None or ref_arm is not None, "a shuffled arm needs its fully paid twin"
    N = a.n_max
    T = Wn * N
    g0 = torch.Generator(device=dev).manual_seed(a.seed)
    # the species' generated maps: W0 (S, O, P), U (S, K, O), V (S, K, P); new species draw new rows
    S_MAX = 4096
    W0 = torch.randn(S_MAX, P_OUT, P_IN, device=dev, generator=g0) / math.sqrt(P_IN)
    U = torch.randn(S_MAX, K, P_OUT, device=dev, generator=g0) / math.sqrt(K)
    V = torch.randn(S_MAX, K, P_IN, device=dev, generator=g0) / math.sqrt(P_IN)
    # state
    alive = torch.zeros(T, dtype=torch.bool, device=dev)
    node = torch.zeros(T, dtype=torch.long, device=dev)
    spc = torch.zeros(T, dtype=torch.long, device=dev)
    code = torch.zeros(T, K, device=dev)
    E = torch.zeros(T, device=dev)
    age = torch.zeros(T, device=dev)
    kids = torch.zeros(T, device=dev)
    contrib = torch.zeros(T, device=dev)  # its lifetime direct contribution to the margins it served
    lived = torch.zeros(T, device=dev)  # ticks lived in this run
    wid = torch.arange(T, device=dev) // N
    # the same start in every world: n0 parasites at random neurons, `species` species, random codes
    init_node = torch.randint(0, NODES, (a.n0,), device=dev, generator=g0)
    init_sp = torch.randint(0, a.species, (a.n0,), device=dev, generator=g0)
    init_code = (torch.rand(a.n0, K, device=dev, generator=g0) * 2 - 1)
    for w in range(Wn):
        s = slice(w * N, w * N + a.n0)
        alive[s], node[s], spc[s], code[s], E[s] = True, init_node, init_sp, init_code, a.threshold / 2
    next_species = a.species
    field = torch.zeros(Wn, NODES, device=dev)
    if a.resume:  # each arm's worlds from its source arm's worlds, one by one; the species' maps as they were
        st = torch.load(a.resume, weights_only=False)
        assert st["n_max"] == N and st["write_scale"] == a.write_scale, "the start must share n-max and write-scale"
        W0, U, V = st["W0"].to(dev), st["U"].to(dev), st["V"].to(dev)
        next_species = st["next_species"]
        for k, arm in enumerate(arms):
            sk = st["arms"].index(arm[0] if a.same_arm else arm[4])
            for j in range(a.worlds_per_arm):
                w, ws_ = k * a.worlds_per_arm + j, sk * st["worlds_per_arm"] + j % st["worlds_per_arm"]
                d_, s_ = slice(w * N, (w + 1) * N), slice(ws_ * N, (ws_ + 1) * N)
                for name_, x_ in (("alive", alive), ("node", node), ("spc", spc), ("code", code), ("E", E),
                                  ("age", age)):
                    x_[d_] = st[name_][s_].to(dev)
                field[w] = st["field"][ws_].to(dev)
        log(f"  started from {a.resume} (its tick {st.get('tick', '?')}): "
            + ", ".join(f"{arm[0]} <- {arm[0] if a.same_arm else arm[4]}" for arm in arms))
    gcache, g_stats = {}, dict(new=0, used=0, no_divergence=0)
    tally = torch.zeros(Wn, 5, device=dev)  # served: rescues, damages of the margin, damages of form, outside dmg
    records = {i: [] for i in range(len(arms))}  # tensors (lifetime contribution per tick, children) at death
    births = torch.zeros(len(arms), device=dev)
    history = []
    gq = torch.Generator().manual_seed(a.seed + 1)
    gr = torch.Generator(device=dev).manual_seed(a.seed + 2)
    t0 = time.time()

    def world_write(av, nd, wi):
        """(Wn, NODES) the worlds' writes, each layer held to norm 1, and per individual its scale (with
        --write-scale sqrtn, 1 / sqrt(the parasites of its layer and world) times the projection's)."""
        return world_writes(av, nd, wi, Wn, L, H, a.write_scale == "sqrtn")

    def measure(tick):
        idx = alive.nonzero().squeeze(1)
        out_ = dict(tick=tick, arms={})
        if len(idx) == 0:
            return out_
        dec = decide(idx)
        wv, _ = world_write(dec[0], node[idx], wid[idx])
        shift = a.f * wv @ RG.T  # (Wn, Q)
        m = Rm0[None] + shift
        res = ((m > 0) & (Rm0[None] <= 0)).float()
        dam = ((m <= 0) & (Rm0[None] > 0)).float()
        cos = {k: (torch.nn.functional.normalize(wv.view(Wn, L, H), dim=2) * u[None]).sum(2).mean(1)
               for k, u in refs.items()}
        occ_top = torch.zeros(Wn, device=dev).index_add_(0, wid[idx], top750[node[idx]].float())
        wnorm = wv.view(Wn, L, H).norm(dim=2).mean(1)
        n_w = torch.zeros(Wn, device=dev).index_add_(0, wid[idx], torch.ones(len(idx), device=dev))
        for i, arm in enumerate(arms):
            ws = (arm_of == i)
            out_["arms"][arm[0]] = dict(
                alive=float(n_w[ws].mean()),
                tables=[float(res[ws][:, r_tab].sum(1).mean()), float(dam[ws][:, r_tab].sum(1).mean())],
                outside=[float(res[ws][:, ~r_tab].sum(1).mean()), float(dam[ws][:, ~r_tab].sum(1).mean())],
                cos={k: float(v[ws].mean()) for k, v in cos.items()},
                in_top750=float((occ_top[ws] / n_w[ws].clamp_min(1)).mean()),
                write_norm=float(wnorm[ws].mean()),
                species=float(sum(len(torch.unique(spc[idx][wid[idx] == w])) for w in ws.nonzero().squeeze(1).tolist())
                              / max(int(ws.sum()), 1)))
        return out_

    def decide(idx):
        """Per living individual: its write a, its chance to move, its pull towards the neighbours' field."""
        return decide_parasites(node[idx], wid[idx], E[idx], age[idx], spc[idx], code[idx], field, nbr, cw, W0, U, V,
                                L, H, a.threshold)

    def save_state(tick):
        """The whole state, for a later start (--resume): at every log and at the end, so a crash loses little."""
        torch.save(dict(alive=alive.cpu(), node=node.cpu(), spc=spc.cpu(), code=code.cpu(), E=E.cpu(), age=age.cpu(),
                        field=field.cpu(), W0=W0.cpu(), U=U.cpu(), V=V.cpu(), next_species=next_species,
                        arms=[x[0] for x in arms], worlds_per_arm=a.worlds_per_arm, n_max=N,
                        write_scale=a.write_scale, tick=tick), out / "state.pt.tmp")
        os.replace(out / "state.pt.tmp", out / "state.pt")

    for tick in range(a.ticks):
        idx = alive.nonzero().squeeze(1)
        n = len(idx)
        if n == 0:
            log("every world is extinct")
            break
        nb = a.batch // 2
        qi = torch.cat([torch.randint(0, n_tab, (nb,), generator=gq),
                        torch.randint(n_tab, len(Lm0), (a.batch - nb,), generator=gq)]).to(dev)
        is_t = qi < n_tab
        av, pmove, pull = decide(idx)
        wi, nd = wid[idx], node[idx]
        wv, scale = world_write(av, nd, wi)
        Gq = LG[qi]  # (Q, NODES)
        shift = a.f * wv @ Gq.T  # (Wn, Q)
        m0q = Lm0[qi]
        if a.verdict == "exact":
            Dx = torch.cat([torch.zeros(1, L, H, device=dev), wv.view(Wn, L, H)])
            Fx = torch.full((Wn + 1,), a.f, device=dev)
            Fx[0] = 0.
            fo, fr, tk = [], [], []
            for q in qi.tolist():
                f_, v_, t_ = exact_one(model, tok, plain, writer, Pf, eos, tasks[q], Dx, Fx, a.max_new, tokens=True)
                fo.append(f_)
                fr.append(v_)
                tk.append(t_)
            fo, fr = torch.stack(fo, 1).to(dev), torch.stack(fr, 1).to(dev)  # (Wn + 1, Q)
            v = fr[1:].float() - fr[:1].float()
            form = (v < 0) & (fo[1:] > 0)  # the free answer turned wrong, the forced margin still right
            tally[:, 0] += (v > 0).float().sum(1)
            tally[:, 1] += ((v < 0) & ~form).float().sum(1)
            tally[:, 2] += form.float().sum(1)
            tally[:, 3] += ((v < 0) & ~is_t[None]).float().sum(1)
            # the divergence margins' G, for the worlds paid by the divergence credit (§13.2)
            div_w = torch.tensor([arms[k][1] == "divergence" and arms[k][3] in ("full", "niche")
                                  for k in range(len(arms))], device=dev)[arm_of]
            Gdiv = None
            if bool(div_w.any()):
                Gdiv = torch.zeros(Wn, len(qi), NODES, device=dev)
                need = {}
                for j in range(len(qi)):
                    for w in ((v[:, j] != 0) & div_w).nonzero().squeeze(1).tolist():
                        t0_, tw_ = tk[j][0], tk[j][w + 1]
                        k = first_divergence(t0_, tw_, eos)
                        if k is None or k >= len(t0_) or k >= len(tw_):
                            g_stats["no_divergence"] += 1
                            continue
                        need.setdefault((j, k), {}).setdefault((tw_[k], t0_[k]), []).append(w)
                if len(gcache) > a.gcache_max:
                    gcache.clear()
                for (j, k), pm in need.items():
                    q = int(qi[j])
                    miss = [p_ for p_ in pm if (q, k) + p_ not in gcache]
                    if miss:
                        pid = plain.encode(tasks[q]["prompt"])
                        st_ = Pf if 0 < Pf < len(pid) and pid[:Pf] == plain.prefix() else 0
                        ids = pid + list(tk[j][0][:k])
                        for c0 in range(0, len(miss), 8):
                            _, Gd = divergence_G(model, list(range(lo, hi)), beta, ids, st_, miss[c0:c0 + 8])
                            for p_, g_ in zip(miss[c0:c0 + 8], Gd):
                                gcache[(q, k) + p_] = g_.reshape(-1).half().cpu()
                        g_stats["new"] += len(miss)
                    for p_, ws in pm.items():
                        g_ = gcache[(q, k) + p_].to(dev).float()
                        g_stats["used"] += len(ws)
                        for w in ws:
                            Gdiv[w, j] = g_
        else:
            v = ((m0q[None] + shift) > 0).float() - (m0q[None] > 0).float()  # (Wn, Q)
            form = torch.zeros_like(v, dtype=torch.bool)
            Gdiv = None
        # each individual's own contribution to each question's margin
        ci = a.f * (av * scale[wi, layer_of[nd]])[:, None] * Gq[:, nd].T  # (n, Q)
        contrib[idx] += ci.sum(1)
        lived[idx] += 1
        pay = torch.zeros(n, device=dev)
        arm_i = arm_of[wi]
        credit = [arms[k][1] for k in range(len(arms))]
        paymode = [arms[k][3] for k in range(len(arms))]
        vq = v.clone()
        niche = torch.tensor([p_ == "niche" for p_ in paymode], device=dev)
        vq[niche[arm_of]] = vq[niche[arm_of]] * is_t[None].float()
        vi = vq[wi]  # (n, Q)
        absa = av.abs()
        # eligibility
        tot_abs = torch.zeros(Wn, device=dev).index_add_(0, wi, absa)
        pay_el = a.kappa * vi.sum(1) * absa / tot_abs[wi].clamp_min(1e-12)
        # influence
        pos, neg = ci.clamp_min(0), (-ci).clamp_min(0)
        sp_ = torch.zeros(Wn, a.batch, device=dev).index_add_(0, wi, pos)
        sn_ = torch.zeros(Wn, a.batch, device=dev).index_add_(0, wi, neg)
        wr = torch.where(vi > 0, pos / sp_[wi].clamp_min(1e-12), torch.where(vi < 0, neg / sn_[wi].clamp_min(1e-12),
                                                                             torch.zeros_like(ci)))
        pay_in = a.kappa * (vi * wr).sum(1)
        # influence+form: a damage of form from everyone who writes, by their share of the write energy
        en = (av * scale[wi, layer_of[nd]]) ** 2
        tot_en = torch.zeros(Wn, device=dev).index_add_(0, wi, en)
        wr_f = torch.where(form[wi], (en / tot_en[wi].clamp_min(1e-12))[:, None].expand_as(ci), wr)
        pay_if = a.kappa * (vi * wr_f).sum(1)
        # divergence: every change to whoever pushed its divergence margin up, in proportion
        if Gdiv is not None:
            cd = (a.f * (av * scale[wi, layer_of[nd]])[:, None] * Gdiv[wi, :, nd]).clamp_min(0)  # (n, Q)
            sd = torch.zeros(Wn, a.batch, device=dev).index_add_(0, wi, cd)
            pay_dv = a.kappa * (vi * cd / sd[wi].clamp_min(1e-12)).sum(1)
        else:
            pay_dv = torch.zeros_like(pay_in)
        # ablation by species (first order: the world's shift less that species' contributions)
        gid = wi * S_MAX + spc[idx]
        ug, inv = torch.unique(gid, return_inverse=True)
        cs = torch.zeros(len(ug), a.batch, device=dev).index_add_(0, inv, ci)
        gw = ug // S_MAX
        m_all = m0q[None] + shift[gw]
        m_wo = m_all - cs
        v_s = ((m_all > 0).float() - (m_wo > 0).float())  # the species' counterfactual verdicts
        v_s = torch.where(niche[arm_of[gw]][:, None], v_s * is_t[None].float(), v_s)
        abs_g = torch.zeros(len(ug), device=dev).index_add_(0, inv, absa)
        pay_ab = a.kappa * v_s.sum(1)[inv] * absa / abs_g[inv].clamp_min(1e-12)
        is_el = torch.tensor([c_ == "eligibility" for c_ in credit], device=dev)[arm_i]
        is_ab = torch.tensor([c_ == "ablation" for c_ in credit], device=dev)[arm_i]
        is_if = torch.tensor([c_ == "influence+form" for c_ in credit], device=dev)[arm_i]
        is_dv = torch.tensor([c_ == "divergence" for c_ in credit], device=dev)[arm_i]
        pay = torch.where(is_el, pay_el, torch.where(is_ab, pay_ab, torch.where(is_if, pay_if,
                                                                             torch.where(is_dv, pay_dv, pay_in))))
        none = torch.tensor([p_ == "none" for p_ in paymode], device=dev)[arm_i]
        pay = torch.where(none, torch.zeros_like(pay), pay)
        # shuffled: the paired influence-tau-0.2 world's pay vector, sampled onto this world's living
        if ref_arm is not None:
            for k, arm in enumerate(arms):
                if arm[3] != "shuffled":
                    continue
                for j in range(a.worlds_per_arm):
                    w_t, w_s = k * a.worlds_per_arm + j, ref_arm * a.worlds_per_arm + j
                    mt, ms = wi == w_t, wi == w_s
                    nt, src = int(mt.sum()), pay[ms]
                    if nt == 0 or len(src) == 0:
                        pay[mt] = 0.
                        continue
                    smp = src[torch.randint(0, len(src), (nt,), device=dev, generator=gr)]
                    pay[mt] = smp + (src.sum() - smp.sum()) / nt
        # transmission: tau of what was earned flows one step to the neighbours' occupants
        tau = torch.tensor([arm[2] for arm in arms], device=dev)[arm_i]
        give = tau * pay.clamp_min(0)
        pay = pay - give
        dep = torch.zeros(Wn * NODES, device=dev).index_add_(0, wi * NODES + nd, give).view(Wn, NODES)
        flow = torch.zeros(Wn, NODES, device=dev)
        flow.index_add_(1, nbr.reshape(-1), (dep[:, :, None] * cw[None]).reshape(Wn, -1))
        occ = torch.zeros(Wn * NODES, device=dev).index_add_(0, wi * NODES + nd, torch.ones(n, device=dev))
        got = flow.view(-1)[wi * NODES + nd] / occ[wi * NODES + nd].clamp_min(1)
        field = 0.5 * field + flow  # the field the parasites perceive: what flowed recently
        # energy
        n_w = torch.zeros(Wn, device=dev).index_add_(0, wi, torch.ones(n, device=dev))
        E[idx] += a.basal / n_w[wi] + pay + got - a.metabolism
        age[idx] += 1
        dead = idx[(E[idx] <= 0) | (torch.rand(n, device=dev, generator=gr) < a.mortality)]
        if len(dead):
            rec_ = torch.stack([contrib[dead] / lived[dead].clamp_min(1), kids[dead]], 1)
            ad = arm_of[wid[dead]]
            for ar in range(len(arms)):
                if sum(len(x) for x in records[ar]) < 200000:
                    records[ar].append(rec_[ad == ar].cpu())
            alive[dead] = False
        # movement: to a neighbour by its field (pull) plus chance, where there is room
        idx = alive.nonzero().squeeze(1)
        if len(idx):
            av, pmove, pull = decide(idx)
            mv = torch.rand(len(idx), device=dev, generator=gr) < pmove
            mi = idx[mv]
            if len(mi):
                cand = nbr[node[mi]]  # (m, KN)
                sc = pull[mv][:, None] * field[wid[mi][:, None], cand] + torch.log(cw[node[mi]].clamp_min(1e-9)) \
                    - torch.log(-torch.log(torch.rand(len(mi), KN, device=dev, generator=gr).clamp(1e-9, 1 - 1e-9)))
                tgt = cand.gather(1, sc.argmax(1, keepdim=True)).squeeze(1)
                occ = torch.zeros(Wn * NODES, device=dev).index_add_(0, wid[idx] * NODES + node[idx],
                                                                     torch.ones(len(idx), device=dev))
                room = occ[wid[mi] * NODES + tgt] < a.node_cap
                node[mi[room]] = tgt[room]
        # births: with recombination inside the species, and mutation; room at the parent's neuron or a neighbour's
        idx = alive.nonzero().squeeze(1)
        ready = idx[E[idx] > a.threshold]
        if len(ready):
            free = (~alive).nonzero().squeeze(1)
            fw = wid[free]
            # match each ready parent to a free slot of its own world
            order = torch.argsort(fw)
            free, fw = free[order], fw[order]
            first_free = torch.searchsorted(fw, torch.arange(Wn, device=dev))
            n_free = torch.searchsorted(fw, torch.arange(Wn, device=dev), right=True) - first_free
            rw = wid[ready]
            ro = torch.argsort(rw)
            ready, rw = ready[ro], rw[ro]
            rank = torch.arange(len(ready), device=dev) - torch.searchsorted(rw, rw)
            okb = rank < n_free[rw]
            ready, rw, rank = ready[okb], rw[okb], rank[okb]
            if len(ready):
                slots = free[first_free[rw] + rank]
                # a mate: another ready parent of the same world and species, else itself
                mate = ready[torch.randperm(len(ready), device=dev, generator=gr)]
                same = (wid[mate] == rw) & (spc[mate] == spc[ready])
                cc = torch.where(same[:, None], (code[ready] + code[mate]) / 2, code[ready])
                cc = (cc + a.sigma * torch.randn(cc.shape, device=dev, generator=gr)).clamp(-1, 1)
                sp_new = spc[ready].clone()
                newsp = torch.rand(len(ready), device=dev, generator=gr) < a.p_species
                k_new = int(newsp.sum())
                if k_new and next_species + k_new < S_MAX:
                    sp_new[newsp] = torch.arange(next_species, next_species + k_new, device=dev)
                    cc[newsp] = torch.rand(k_new, K, device=dev, generator=gr) * 2 - 1
                    next_species += k_new
                nd_new = node[ready]
                hop = nbr[nd_new, torch.randint(0, KN, (len(ready),), device=dev, generator=gr)]
                occ = torch.zeros(Wn * NODES, device=dev).index_add_(0, wid[idx] * NODES + node[idx],
                                                                     torch.ones(len(idx), device=dev))
                nd_new = torch.where(occ[rw * NODES + nd_new] < a.node_cap, nd_new, hop)
                E[ready] /= 2
                kids[ready] += 1
                alive[slots], node[slots], spc[slots], code[slots] = True, nd_new, sp_new, cc
                E[slots], age[slots], kids[slots], contrib[slots], lived[slots] = E[ready], 0., 0., 0., 0.
                births.index_add_(0, arm_of[rw], torch.ones(len(ready), device=dev))
        if tick % a.log_every == a.log_every - 1 or tick == a.ticks - 1:
            h = measure(tick + 1)
            history.append(h)
            save_state(tick + 1)
            log(f"  tick {tick + 1} ({time.time() - t0:.0f}s):")
            for name, x in h["arms"].items():
                log(f"     {name}: n {x['alive']:.0f}, sp {x['species']:.0f}; tables {x['tables'][0]:.1f}/"
                    f"{x['tables'][1]:.1f}, outside {x['outside'][0]:.1f}/{x['outside'][1]:.1f}; cos "
                    + " ".join(f"{k} {v:+.3f}" for k, v in x["cos"].items())
                    + f"; in top750 {x['in_top750']:.2f}; |w| {x['write_norm']:.2f}")
            if a.verdict == "exact":
                for i, arm in enumerate(arms):
                    t_ = tally[arm_of == i].mean(0) / (tick + 1)
                    h["arms"][arm[0]]["exact_per_tick"] = t_[:4].tolist()
                    log(f"     exact, {arm[0]}: per tick rescued {t_[0]:.2f}, damaged (margin) {t_[1]:.2f}, "
                        f"(form) {t_[2]:.2f}; outside damaged {t_[3]:.2f}")
                if g_stats["used"]:
                    log(f"     divergence G: {g_stats['new']} computed, {g_stats['used']} used, "
                        f"{g_stats['no_divergence']} changes without a divergence; cache {len(gcache)}")
    # the end: persistence against contribution, and the final writes for the exact judge
    summary = {}
    for i, arm in enumerate(arms):
        rec = torch.cat(records[i]) if records[i] else torch.zeros(0, 2)
        rec = rec[torch.randperm(len(rec), generator=torch.Generator().manual_seed(0))[:50000]]
        summary[arm[0]] = dict(final=history[-1]["arms"].get(arm[0]) if history else None,
                               births=float(births[i]),
                               rho_contribution_children=spearman(rec[:, 0].tolist(), rec[:, 1].tolist()))
        log(f"  {arm[0]}: births {float(births[i]):.0f}, rho(contribution per tick, children) "
            f"{summary[arm[0]]['rho_contribution_children']:+.3f}")
    idx = alive.nonzero().squeeze(1)
    if len(idx):
        wv, _ = world_write(decide(idx)[0], node[idx], wid[idx])
        torch.save(dict(writes=wv.view(Wn, L, H).half().cpu(), arms=[x[0] for x in arms],
                        arm_of=arm_of.cpu(), f=a.f, layers=b1["layers"]), out / "writes.pt")
    save_state(a.ticks)
    if a.verdict == "exact":
        writer.close()
        torch.save(dict(tally=tally.cpu(), arm_of=arm_of.cpu()), out / "tally.pt")
    json.dump(dict(args=vars(a), arms=[x[0] for x in arms], history=history, summary=summary),
              open(out / "ps1.json", "w"), indent=1)
    log(f"written {out / 'ps1.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
