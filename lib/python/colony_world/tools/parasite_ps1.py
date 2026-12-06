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
Every run saves its state (state.pt) at every log and at the end, for a later start, with its random generators.
R1 (§15.3, §15.5): each neuron holds at most --node-cap parasites, enforced for births (the parent's neuron or a
neighbour's with room, else no birth) and moves (in a random order against the updated occupancy); the ids of extinct
species are recycled (with new maps), so speciation never stops; the mate is local (same world and species, on the
parent's neuron or a neighbour's; else a clone with mutation); each world j of an arm starts from its own population,
the same j in every arm; --write-scale sqrtn-cap divides by sqrt(node_cap * parasites of the layer). The measures add
the cosine projected on the rows of W_down (what Qwen sees) and the share of the write outside them, the norm before the
projection, the share of positive writers, the most crowded neuron; the exact tallies are per window.
R2: in an exact life, only the worlds paid by their own verdict (full or niche) are served to the host; the host
alone's answer to each development question is computed once and kept.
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
ARMS_R3 = [  # R3 (§15.5): all from the surrogate run's "influence, tau 0" worlds, world j from its world j
    ("divergence, tau 0", "divergence", 0., "full", "influence, tau 0"),
    ("influence, tau 0", "influence", 0., "full", "influence, tau 0"),
    ("niche-only (divergence, tau 0)", "divergence", 0., "niche", "influence, tau 0"),
    ("shuffled (yoked to divergence, tau 0)", "divergence", 0., "shuffled", "influence, tau 0"),
    ("no pay", "influence", 0., "none", "influence, tau 0"),
]
ARMS_L1 = [  # SPEC-PARASITOS-APRENDIZAJE §5: + learning in life (none / baldwin / lamarck), tasks (mixed / blocks)
    ("darwin (a)", "influence", 0., "full", None, "none", "mixed"),
    ("baldwin (a)", "influence", 0., "full", None, "baldwin", "mixed"),
    ("lamarck (a)", "influence", 0., "full", None, "lamarck", "mixed"),
    ("darwin (b)", "influence", 0., "full", None, "none", "blocks"),
    ("baldwin (b)", "influence", 0., "full", None, "baldwin", "blocks"),
    ("lamarck (b)", "influence", 0., "full", None, "lamarck", "blocks"),
]


def learn_of(arm):
    return arm[5] if len(arm) > 5 else "none"


def tasks_of(arm):
    return arm[6] if len(arm) > 6 else "mixed"


ARMS_F1 = [  # COMPOSICION §3, F1: populations that learn one task each (Lamarck), and the reference
    ("lamarck, tables", "influence", 0., "niche", None, "lamarck", "mixed"),
    ("lamarck, competent", "influence", 0., "outside", None, "lamarck", "mixed"),
    ("lamarck, both", "influence", 0., "full", None, "lamarck", "mixed"),
]
ARMS_F2 = [  # COMPOSICION §3, F2: a joint life, all fully paid, from parasite_fuse.py's state
    ("fused", "influence", 0., "full", None, "lamarck", "mixed"),
    ("tables alone", "influence", 0., "full", None, "lamarck", "mixed"),
    ("competent alone", "influence", 0., "full", None, "lamarck", "mixed"),
    ("both", "influence", 0., "full", None, "lamarck", "mixed"),
]


def form_of(arm):
    """L1f (APRENDIZAJE §13): its learning sees an exact sample per episode, credited by the divergence."""
    return len(arm) > 7 and arm[7] == "form"


ARMS_L1F = [  # APRENDIZAJE §13: the learning of the last two sees the exact free generation once per episode
    ("darwin (a)", "influence", 0., "full", None, "none", "mixed"),
    ("baldwin (a)", "influence", 0., "full", None, "baldwin", "mixed"),
    ("lamarck (a)", "influence", 0., "full", None, "lamarck", "mixed"),
    ("baldwin (a, form)", "influence", 0., "full", None, "baldwin", "mixed", "form"),
    ("lamarck (a, form)", "influence", 0., "full", None, "lamarck", "mixed", "form"),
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
ARMS_P1 = [  # COMPOSICION §8: F1 with and without the perception of the own neuron, paired world by world
    ("lamarck, tables", "influence", 0., "niche", None, "lamarck", "mixed"),
    ("lamarck, competent", "influence", 0., "outside", None, "lamarck", "mixed"),
    ("lamarck, both", "influence", 0., "full", None, "lamarck", "mixed"),
    ("lamarck, tables, perceives", "influence", 0., "niche", None, "lamarck", "mixed", "", "own"),
    ("lamarck, competent, perceives", "influence", 0., "outside", None, "lamarck", "mixed", "", "own"),
    ("lamarck, both, perceives", "influence", 0., "full", None, "lamarck", "mixed", "", "own"),
]
ARMS_P2 = [x + ("", "own") for x in ARMS_F2]  # F2 from the perceiving F1 populations
ARMS_S1 = [  # COMPOSICION §13: B (from scratch, perceiving, Lamarck) on a frozen host: Qwen + A_j, or Qwen alone;
    # the surrogate's margin at that host: of its free generation, or forced
    ("stacked, free", "influence", 0., "full", None, "lamarck", "mixed", "", "own", "A", "free"),
    ("stacked, free, C only", "influence", 0., "outside", None, "lamarck", "mixed", "", "own", "A", "free"),
    ("stacked, forced", "influence", 0., "full", None, "lamarck", "mixed", "", "own", "A", "forced"),
    ("alone, free", "influence", 0., "full", None, "lamarck", "mixed", "", "own", "qwen", "free"),
    ("stacked, free, darwin", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),  # §13.10
]
def blind_field_write(arm):
    """COMPOSICION §14.6: its write does not see the energy field (only its move and pull do)."""
    return "blind-field-write" in arm[11:]


EXCHANGES = ("neighbours", "merit-local", "merit-global", "neighbours-occ", "merit-net-local", "merit-net-global")
CHECK_SPARSE = os.environ.get("PS1_CHECK_SPARSE") == "1"  # COMPOSICION §16.2: the sparse writes against the dense
MERIT_LAMBDA = .9  # COMPOSICION §15.1: half-life of about 7 ticks


def exchange_of(arm):
    """COMPOSICION §15: to whom what is given goes - the neighbours' occupants alike (§14), the neighbours' occupants
    by their merit, every living individual by merit, or the fixed conserving/net-merit variants."""
    return next((x for x in arm[11:] if x in EXCHANGES), "neighbours")


def scale_f_of(arm, default_f):
    """Optional per-arm write scale override, e.g. 'f=1.41' or 'f=2.0' (for norm-budget controls)."""
    for tag in arm[11:]:
        if isinstance(tag, str) and tag.startswith("f="):
            return float(tag[2:])
    return float(default_f)


def merit_exchange(give, wi, nd, merit, nbr, cw, Wn, NODES, local):
    """COMPOSICION §15.2: what each gives goes to whoever contributes. local: over the occupants of its neighbours'
    neurons, by the edge's conductance times their merit (never to itself); global: over the world's living, by their
    merit. What finds no one with merit goes back to the giver. Returns (got from the others, returned, arrived per
    neuron (Wn, NODES): the field's input)."""
    key = wi * NODES + nd
    Mn = torch.zeros(Wn * NODES, device=give.device, dtype=give.dtype).index_add_(0, key, merit)
    if local:
        tgt = wi[:, None] * NODES + nbr[nd]  # (n, KN)
        wk = cw[nd] * Mn[tgt]
        sw = wk.sum(1)
        has = sw > 0
        share = give[:, None] * wk / sw.clamp_min(1e-30)[:, None]
        arrived = torch.zeros_like(Mn).index_add_(0, tgt.reshape(-1), share.reshape(-1))
        got = arrived[key] * merit / Mn[key].clamp_min(1e-30)
        return got, torch.where(has, torch.zeros_like(give), give), arrived.view(Wn, NODES)
    Mw = torch.zeros(Wn, device=give.device, dtype=give.dtype).index_add_(0, wi, merit)
    pool = torch.zeros(Wn, device=give.device, dtype=give.dtype).index_add_(0, wi, give)
    has = Mw[wi] > 0
    got = torch.where(has, pool[wi] * merit / Mw[wi].clamp_min(1e-30), torch.zeros_like(give))
    return got, torch.where(has, torch.zeros_like(give), give), torch.zeros(Wn, NODES, device=give.device)


def neighbours_occ_exchange(give, wi, nd, nbr, cw, Wn, NODES):
    """Conserving neighbour exchange (fixes the ~80% empty-neuron leak in legacy `neighbours`): distributes `give` only
    across occupied neighbour neurons (weighted by conductance cw), returning `give` to the giver if no neighbour is
    occupied. Conserves sum(got) + sum(back) == sum(give) exactly."""
    key = wi * NODES + nd
    occ = torch.zeros(Wn * NODES, device=give.device, dtype=give.dtype).index_add_(0, key, torch.ones_like(give))
    tgt = wi[:, None] * NODES + nbr[nd]  # (n, KN)
    wk = cw[nd] * (occ[tgt] > 0).to(give.dtype)
    sw = wk.sum(1)
    has = sw > 0
    share = give[:, None] * wk / sw.clamp_min(1e-30)[:, None]
    arrived = torch.zeros_like(occ).index_add_(0, tgt.reshape(-1), share.reshape(-1))
    got = arrived[key] / occ[key].clamp_min(1)
    back = torch.where(has, torch.zeros_like(give), give)
    return got, back, arrived.view(Wn, NODES)


def merit_net_exchange(give, wi, nd, merit_net, nbr, cw, Wn, NODES, local):
    """Fixed merit exchange: uses signed net merit clamped to >= 0 (so high-variance destructive parasites get 0
    subsidy instead of high merit), and in local mode includes the giver's own merit in the denominator (m_self +
    sum_k cw_k Mn_k) so a single mediocre neighbour cannot drain 100% of a strong contributor's give. Conserves
    sum(got) + sum(back) == sum(give) exactly."""
    m = merit_net.clamp_min(0)
    if not local:
        return merit_exchange(give, wi, nd, m, nbr, cw, Wn, NODES, local=False)
    key = wi * NODES + nd
    Mn = torch.zeros(Wn * NODES, device=give.device, dtype=give.dtype).index_add_(0, key, m)
    tgt = wi[:, None] * NODES + nbr[nd]  # (n, KN)
    wk = cw[nd] * Mn[tgt]
    sw_nbr = wk.sum(1)
    denom = m + sw_nbr
    has = sw_nbr > 0
    share = torch.where(has[:, None], give[:, None] * wk / denom.clamp_min(1e-30)[:, None], torch.zeros_like(wk))
    sent = share.sum(1)
    back = give - sent
    arrived = torch.zeros_like(Mn).index_add_(0, tgt.reshape(-1), share.reshape(-1))
    got = arrived[key] * m / Mn[key].clamp_min(1e-30)
    return got, back, arrived.view(Wn, NODES)


def gini(x):
    x = torch.sort(x.double().clamp_min(0)).values
    n, t = len(x), float(x.sum())
    if n == 0 or t <= 0:
        return float("nan")
    return float((2 * torch.arange(1, n + 1, dtype=torch.double, device=x.device) - n - 1).mul(x).sum() / (n * t))


def field_off(arm):
    """COMPOSICION §15.10: the energy still flows, but no field is laid: none perceived, no pull when moving."""
    return "field-off" in arm[11:]


ARMS_S5 = [  # COMPOSICION §15.10: is the cost of the local exchange its neighbourhood or the field's pull?
    ("darwin, tau 0", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.5, neighbours, field off", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "field-off"),
    ("darwin, tau 0.5, merit local", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-local"),
    ("darwin, tau 0.5, merit local, field off", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-local", "field-off"),
    ("darwin, tau 0.5, merit global", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-global"),
]
ARMS_S4 = [  # COMPOSICION §15: the energy goes to whoever contributes
    ("darwin, tau 0", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.5, neighbours", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.5, merit local", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-local"),
    ("darwin, tau 0.5, merit global", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-global"),
]


ARMS_S3 = [  # COMPOSICION §14.6: is the harm of the exchange economic, or the field's noise in the write?
    ("darwin, tau 0", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.5", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.5, write blind to the field", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "blind-field-write"),
]
ARMS_S2 = [  # COMPOSICION §14: colonies and the exchange of energy - the stacked Darwin arm with tau 0, 0.2, 0.5
    ("darwin, tau 0", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.2", "influence", .2, "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, tau 0.5", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free"),
]
ARMS_S1B = [  # Norm-budget control for stacked vs alone: does stacked (+21) come from 2x budget or re-linearization?
    ("stacked, free, darwin", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),
    ("alone, free, darwin, f=1.0", "influence", 0., "full", None, "none", "mixed", "", "own", "qwen", "free", "f=1.0"),
    ("alone, free, darwin, f=1.41", "influence", 0., "full", None, "none", "mixed", "", "own", "qwen", "free", "f=1.41"),
    ("alone, free, darwin, f=2.0", "influence", 0., "full", None, "none", "mixed", "", "own", "qwen", "free", "f=2.0"),
]
ARMS_S6 = [  # Fixed energy exchange physics (0% empty-neuron leak, signed net merit, no local monopoly) in mixed & blocks
    ("darwin, mixed, tau 0", "influence", 0., "full", None, "none", "mixed", "", "own", "A", "free"),
    ("darwin, mixed, tau 0.5, neighbours-occ", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "neighbours-occ", "field-off"),
    ("darwin, mixed, tau 0.5, merit-net-local", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-net-local", "field-off"),
    ("darwin, mixed, tau 0.5, merit-net-global", "influence", .5, "full", None, "none", "mixed", "", "own", "A", "free",
     "merit-net-global", "field-off"),
    ("darwin, blocks, tau 0", "influence", 0., "full", None, "none", "blocks", "", "own", "A", "free"),
    ("darwin, blocks, tau 0.5, neighbours-occ", "influence", .5, "full", None, "none", "blocks", "", "own", "A", "free",
     "neighbours-occ", "field-off"),
    ("darwin, blocks, tau 0.5, merit-net-local", "influence", .5, "full", None, "none", "blocks", "", "own", "A", "free",
     "merit-net-local", "field-off"),
]
ARMS_P3 = [  # Modular composition on clean Qwen (free surrogate, 0 re-tracing): decoupled multiplicative PCA-8 gate
    ("lamarck, tables, pca-gate", "influence", 0., "niche", None, "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
    ("lamarck, competent, pca-gate", "influence", 0., "outside", None, "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
    ("lamarck, both, pca-gate", "influence", 0., "full", None, "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
    ("darwin, both, pca-gate", "influence", 0., "full", None, "none", "mixed", "", "pca-gate", "qwen", "free"),
]
ARMS_NIGHT = [  # SPEC-NOCHES-SUCESIVAS: a night's population, as §16.9's B (darwin, tau 0, own percept), on --night
    ("night", "influence", 0., "full", None, "none", "mixed", "", "own"),
]
ARMS_P3OWN = [  # COMPOSICION §16.6: P3's arms with the own neuron's percept instead of the gate (its reference)
    ("lamarck, tables, own", "influence", 0., "niche", None, "lamarck", "mixed", "", "own", "qwen", "free"),
    ("lamarck, competent, own", "influence", 0., "outside", None, "lamarck", "mixed", "", "own", "qwen", "free"),
    ("lamarck, both, own", "influence", 0., "full", None, "lamarck", "mixed", "", "own", "qwen", "free"),
    ("darwin, both, own", "influence", 0., "full", None, "none", "mixed", "", "own", "qwen", "free"),
]
ARMS_P4 = [  # F2 fusion of pca-gate populations on clean Qwen free surrogate (0 re-tracing)
    ("fused, pca-gate", "influence", 0., "full", "fused", "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
    ("tables alone, pca-gate", "influence", 0., "full", "tables alone", "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
    ("competent alone, pca-gate", "influence", 0., "full", "competent alone", "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
    ("both, pca-gate", "influence", 0., "full", "both", "lamarck", "mixed", "", "pca-gate", "qwen", "free"),
]


def host_of(arm):
    """COMPOSICION §13: the arm's host and margin: ("cache", "forced") - Qwen alone, the G cache - by default."""
    return (arm[9], arm[10]) if len(arm) > 10 else ("cache", "forced")


P_IN, P_OUT, K = 6, 3, 64  # percepts (without the question's), outputs, code length
S_MAX_DEFAULT = 4096  # species ids (rows of the maps)


def decide_parasites(nd, w_of, E_, age_, sp, cd, field, nbr, cw, W0, U, V, L, H, threshold, grad=False, xq=None,
                     blind_write=None, zq=None):
    """Per individual (its neuron nd, world w_of, energy, age, species, code): its write a, its chance to move, its pull
    towards the neighbours' field (the generated map W(s, c) = W0(s) + sum_k c_k u_k(s) v_k(s)^T on its percepts).
    grad: also da/dc (n, K) = (1 - a^2) U(s)_{k,0} (V(s)_k . p), the write's derivative in its own code
    (SPEC-PARASITOS-APRENDIZAJE §4).
    Maps with P_IN + 1 columns have a seventh percept, its own neuron's activation on the question (COMPOSICION §7-§8);
    the move and the pull see it as 0. xq (n, Q), that percept on each question (0 for a world that does not perceive):
    the write becomes (n, Q), a_q = tanh(alpha + beta x_q), the map being linear in its percepts; with grad, instead of
    da/dc the pieces (U0, vp, vx), each (n, K), with da_q/dc = (1 - a_q^2) U0 (vp + vx x_q).
    zq (n, Q, Kg): decoupled multiplicative context gate using unsupervised per-layer PCA-k residual features
    (requires P_OUT >= 4 and p_in >= P_IN + Kg): a_q = tanh(alpha) * sigmoid(gamma_0 + W_g . z_q), so saturating alpha
    never kills the task gate. With grad, returns ("pca-gate", amp, gate, U0, U3, vp, Vz).
    blind_write (n,) bool: for those, the write sees the energy field as 0 (its own and its neighbours'); the move
    and the pull still see it (COMPOSICION §14.6)."""
    fh = field[w_of, nd]
    fn = (field[w_of[:, None], nbr[nd]] * cw[nd]).sum(1)
    p = torch.stack([torch.ones_like(fh), E_ / threshold, age_ / 50., (nd // H).float() / L,
                     torch.tanh(fh), torch.tanh(fn)], 1)  # (n, P_IN)
    extra_in = V.shape[2] - P_IN
    if extra_in > 0:
        p = torch.cat([p, torch.zeros(len(fh), extra_in, device=fh.device, dtype=fh.dtype)], 1)
    vp = torch.einsum("nkp,np->nk", V[sp], p)  # (n, K)
    o = torch.einsum("nop,np->no", W0[sp], p) + torch.einsum("nko,nk->no", U[sp], cd * vp)
    if blind_write is not None and bool(blind_write.any()):  # the write's own percepts, without the field
        pw_ = p.clone()
        pw_[blind_write, 4:6] = 0.
        vp = torch.einsum("nkp,np->nk", V[sp], pw_)
        ow = torch.einsum("nop,np->no", W0[sp][:, :1], pw_) + torch.einsum("nko,nk->no", U[sp][:, :, :1], cd * vp)
        if o.shape[1] > 3:
            og = torch.einsum("nop,np->no", W0[sp][:, 3:], pw_) + torch.einsum("nko,nk->no", U[sp][:, :, 3:], cd * vp)
            o = torch.cat([ow, o[:, 1:3], og], 1)
        else:
            o = torch.cat([ow, o[:, 1:]], 1)
    a = torch.tanh(o[:, 0])
    res = (torch.sigmoid(o[:, 1] - 2.), o[:, 2])
    if zq is not None:
        Kg = zq.shape[2]
        assert W0.shape[1] >= 4 and V.shape[2] >= P_IN + Kg, "pca-gate needs P_OUT >= 4 and p_in >= P_IN + Kg"
        U0 = U[sp][:, :, 0]
        U3 = U[sp][:, :, 3]
        Vz = V[sp][:, :, P_IN:P_IN + Kg]  # (n, K, Kg)
        Wg = W0[sp][:, 3, P_IN:P_IN + Kg] + torch.einsum("nk,nkd->nd", U3 * cd, Vz)
        gate = torch.sigmoid(o[:, 3, None] + torch.einsum("nd,nqd->nq", Wg, zq))
        aq = a[:, None] * gate
        return (aq,) + res + (("pca-gate", a, gate, U0, U3, vp, Vz),) if grad else (aq,) + res
    if xq is None:
        return (a,) + res + ((1 - a ** 2)[:, None] * U[sp][:, :, 0] * vp,) if grad else (a,) + res
    U0 = U[sp][:, :, 0]
    sees = extra_in > 0
    vx = V[sp][:, :, P_IN] if sees else torch.zeros_like(vp)
    beta = (W0[sp][:, 0, P_IN] if sees else torch.zeros_like(fh)) + (U0 * cd * vx).sum(1)
    aq = torch.tanh(o[:, 0, None] + beta[:, None] * xq)
    return (aq,) + res + ((U0, vp, vx),) if grad else (aq,) + res


def influence_rate(v, s_pos, s_neg):
    """The influence credit's pay, linearized in each contribution c_i with the shares' sums S constant
    (APRENDIZAJE §4, corrected 03/12/2026 in COMPOSICION §11): a rescue pays kappa c_i / S+ to those with c_i > 0, a
    damage pays kappa c_i / S- (a charge: c_i < 0) to those with c_i < 0; both grow with c_i, so dJ/dc_i = kappa |v| / S.
    (The earlier v / S rewarded pushing a damage further down.) v, s_pos, s_neg: (n, Q)."""
    S = torch.where(v > 0, s_pos, torch.where(v < 0, s_neg, torch.zeros_like(v)))
    return torch.where(S > 0, v.abs() / S.clamp_min(1e-12), torch.zeros_like(v))


def perceives_mode(arm):
    """Question perception mode: '' (blind), 'own' (own neuron activation), or 'pca-gate' (per-layer PCA-k gate)."""
    return arm[8] if len(arm) > 8 and arm[8] in ("own", "pca-gate") else ""


def perceives(arm):
    """COMPOSICION §7-§8: True if the arm perceives the question (either 'own' or 'pca-gate')."""
    return perceives_mode(arm) != ""


def z_pca(emb, part, L, n_q):
    """Unsupervised per-layer PCA-k of the residual stream at the prompt's last token, standardized by the development
    set's PCA basis saved in embeddings.pt and clipped to +-3: (Q, L, k)."""
    R = emb["sets"][part]["last"].float()  # (Q, L, d)
    assert R.shape[0] == n_q and R.shape[1] == L, f"unexpected residual shape {tuple(R.shape)} for ({n_q}, {L})"
    cols = []
    for l in range(L):
        b = emb["bases"][f"last/{l}"]
        z = ((R[:, l] - b["mu"].float()) @ b["B"].float()) / b["sd"].float().clamp_min(1e-6)
        cols.append(z.clamp(-3, 3))
    return torch.stack(cols, dim=1)  # (Q, L, k)


def initial_world(seed, j, n0, species, NODES, dev, per_world_maps=True, p_in=P_IN, p_out=P_OUT):
    """World j's start (§15.5, SPEC-PARASITOS-APRENDIZAJE §3, R1b): n0 parasites on distinct neurons, their species
    and codes, and - with per_world_maps - its own species ids j * species .. j * species + species - 1 and their maps
    (W0, U, V rows), all from its own generator; the same j gives the same start in every arm. Without per_world_maps
    the ids are 0 .. species - 1 and the maps are left to the seed's (shared by every world: R1)."""
    gj = torch.Generator(device=dev).manual_seed(seed * 100003 + 7919 * (j + 1))
    init_node = torch.randperm(NODES, device=dev, generator=gj)[:n0]
    init_sp = torch.randint(0, species, (n0,), device=dev, generator=gj)
    init_code = torch.rand(n0, K, device=dev, generator=gj) * 2 - 1
    if not per_world_maps:
        return init_node, init_sp, init_code, None
    maps = (torch.randn(species, p_out, p_in, device=dev, generator=gj) / math.sqrt(p_in),
            torch.randn(species, K, p_out, device=dev, generator=gj) / math.sqrt(K),
            torch.randn(species, K, p_in, device=dev, generator=gj) / math.sqrt(p_in))
    return init_node, init_sp + j * species, init_code, maps


def world_writes(av, nd, wi, Wn, L, H, sqrtn, per_node=1, with_raw=False):
    """(Wn, L * H) the worlds' writes, each layer held to norm 1, and (Wn, L) each layer's scale of its parasites' a.
    sqrtn: 1 / sqrt(per_node * the parasites of its layer and world) times the projection's. With per_node = the
    neuron's capacity (--write-scale sqrtn-cap, §15.5), a layer reaches norm 1 only with every occupied neuron full
    and every parasite writing the same sign at full strength, so the projection never acts and the strength is the
    population's. with_raw: also (Wn, L) each layer's norm before the projection."""
    dev = av.device
    lw = wi * L + nd // H
    pre = torch.ones(Wn * L, device=dev)
    if sqrtn:
        cnt = torch.zeros(Wn * L, device=dev).index_add_(0, lw, torch.ones_like(av))
        pre = 1 / (per_node * cnt.clamp_min(1)).sqrt()
    wv = torch.zeros(Wn * L * H, device=dev).index_add_(0, wi * L * H + nd, av * pre[lw]).view(Wn, L, H)
    nrm = wv.norm(dim=2, keepdim=True)
    proj = torch.where(nrm > 1, 1 / nrm.clamp_min(1e-12), torch.ones_like(nrm)).view(Wn * L)
    res = (wv * proj.view(Wn, L, 1)).view(Wn, L * H), (pre * proj).view(Wn, L)
    return res + (nrm.view(Wn, L),) if with_raw else res


def learning_summary(st, code, code0, mask):
    """A learning arm's window (APRENDIZAJE §6, 2 and 6): updates, the median |delta c| of an update, the mean
    coherence (cosine of consecutive updates) - mixed tasks, the same family again, another family - and the median
    |c - c0| of the living."""
    def cat(k):
        return torch.cat(st[k]) if st[k] else torch.zeros(0)
    nan = float("nan")
    dcn, dcr, drift = cat("dc_norm"), cat("dc_raw"), (code[mask] - code0[mask]).norm(dim=1)
    return dict(updates=st["updates"], dc_median=float(dcn.median()) if len(dcn) else nan,
                dc_raw_median=float(dcr.median()) if len(dcr) else nan,
                clipped=float((dcr > dcn + 1e-6).float().mean()) if len(dcr) else nan,
                **{k: float(cat(k).mean()) if len(cat(k)) else nan for k in ("coh_mixed", "coh_same", "coh_diff")},
                drift_median=float(drift.median()) if len(drift) else nan)


def place(keys, occ, cap):
    """Requests for room (key = world * NODES + neuron), in the order given: each is accepted while its neuron's
    occupancy plus the requests accepted ahead of it stays below cap (§15.3). occ is updated with the accepted ones.
    Returns the accepted mask."""
    if len(keys) == 0:
        return torch.zeros(0, dtype=torch.bool, device=keys.device)
    order = torch.argsort(keys, stable=True)
    ks = keys[order]
    rank = torch.arange(len(ks), device=keys.device) - torch.searchsorted(ks, ks)
    ok = torch.empty(len(ks), dtype=torch.bool, device=keys.device)
    ok[order] = (occ[ks] + rank) < cap
    occ.index_add_(0, keys[ok], torch.ones(int(ok.sum()), device=keys.device, dtype=occ.dtype))
    return ok


def free_species(spc_alive, k, s_max):
    """k species ids that no living individual of any world carries (extinct or never used), lowest first; fewer if
    there are not enough (§15.3: the ids are recycled, so speciation never stops)."""
    used = torch.zeros(s_max, dtype=torch.bool, device=spc_alive.device)
    used[spc_alive] = True
    return (~used).nonzero().squeeze(1)[:k]


def local_mates(parents, node, wid, spc, ready, nbr, NODES, cap, gen):
    """For each parent, a mate: a ready individual of the same world and species on the parent's neuron or a
    neighbour's (as world.py's local crossing), chosen at random; the parent itself where there is none (cloning with
    mutation). The candidates are read from a table of each neuron's occupants (at most cap, §15.3)."""
    dev = parents.device
    live = ready.nonzero().squeeze(1)
    keys = wid[live] * NODES + node[live]
    order = torch.argsort(keys, stable=True)
    ks, lv = keys[order], live[order]
    rank = torch.arange(len(ks), device=dev) - torch.searchsorted(ks, ks)
    keep = rank < cap
    table = torch.full(((int(wid.max()) + 1) * NODES * cap,), -1, dtype=torch.long, device=dev)
    table[ks[keep] * cap + rank[keep]] = lv[keep]
    table = table.view(-1, cap)
    nb = torch.cat([node[parents][:, None], nbr[node[parents]]], 1)  # (n, 1 + K)
    cand = table[wid[parents][:, None] * NODES + nb].view(len(parents), -1)  # (n, (1 + K) * cap)
    safe = cand.clamp_min(0)
    ok = (cand >= 0) & (cand != parents[:, None]) & (spc[safe] == spc[parents][:, None]) & \
         (wid[safe] == wid[parents][:, None])
    score = torch.where(ok, torch.rand(cand.shape, device=dev, generator=gen), torch.full_like(cand, -1., dtype=torch.float))
    pick = cand.gather(1, score.argmax(1, keepdim=True)).squeeze(1)
    has = ok.any(1)
    return torch.where(has, pick, parents), has


def midranks_fast(x):
    """Ranks of x (1-D) with ties sharing their mean rank, by sorting (es.midranks, without its n x n memory)."""
    vals, inv, cnt = torch.unique(x, return_inverse=True, return_counts=True)
    below = torch.cumsum(cnt, 0) - cnt
    return (below + (cnt - 1) / 2.)[inv].float()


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


def aggregation(nd, sp, nbr, NODES, cap, gen):
    """COMPOSICION §14.2, one world: its living's neurons nd and species sp (1-D, on any device), the graph's
    neighbours nbr (NODES, K; a node's own index where it has none), the capacity cap. Returns the neighbourhood index
    (the mean share of an occupied neuron's neighbours that are occupied, over its expectation at random, (M - 1) /
    (NODES - 1)), the occupied subgraph's components (number, the largest's share, mean size) and the same for M
    neurons at random (gen, a CPU generator), the species assortment (pairs on the same neuron or on neighbours: the
    share of the same species, and its expectation sum p_s^2), and the occupied set (for the persistence)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nd, sp, nbr = nd.cpu(), sp.cpu(), nbr.cpu()
    occ_nodes = torch.unique(nd)
    M = len(occ_nodes)

    def structure(nodes):
        occ = torch.zeros(NODES, dtype=torch.bool)
        occ[nodes] = True
        nb = nbr[nodes]
        valid = nb != nodes[:, None]
        frac = ((occ[nb] & valid).sum(1).float() / valid.sum(1).clamp_min(1).float()).mean()
        pos = torch.full((NODES,), -1, dtype=torch.long)
        pos[nodes] = torch.arange(len(nodes))
        e = (occ[nb] & valid).nonzero()
        r, c = e[:, 0].numpy(), pos[nb[e[:, 0], e[:, 1]]].numpy()
        g = coo_matrix((torch.ones(len(r)).numpy(), (r, c)), shape=(len(nodes), len(nodes)))
        n_c, lab = connected_components(g, directed=True, connection="weak")
        sizes = torch.bincount(torch.tensor(lab))
        return float(frac), int(n_c), float(sizes.max()) / max(len(nodes), 1), float(sizes.float().mean())
    if M < 2:
        return None
    frac, n_c, big, mean_c = structure(occ_nodes)
    rnd = torch.randperm(NODES, generator=gen)[:M]
    frac0, n_c0, big0, mean_c0 = structure(rnd)
    expect = (M - 1) / (NODES - 1)
    # species on each neuron (at most cap), then the pairs on one neuron and on neighbouring ones
    order = torch.argsort(nd, stable=True)
    ks, ss = nd[order], sp[order]
    rank = torch.arange(len(ks)) - torch.searchsorted(ks, ks)
    keep = rank < cap
    table = torch.full((NODES, cap), -1, dtype=torch.long)
    table[ks[keep], rank[keep]] = ss[keep]
    t_occ = table[occ_nodes]  # (M, cap)
    same_n = ((t_occ[:, :, None] == t_occ[:, None, :]) & (t_occ[:, :, None] >= 0)).sum() - (t_occ >= 0).sum()
    all_n = ((t_occ[:, :, None] >= 0) & (t_occ[:, None, :] >= 0)).sum() - (t_occ >= 0).sum()
    nb = nbr[occ_nodes]
    t_nb = table[nb]  # (M, K, cap)
    valid = (nb != occ_nodes[:, None])[:, :, None, None]
    a_, b_ = t_occ[:, None, :, None], t_nb[:, :, None, :]
    pair = valid & (a_ >= 0) & (b_ >= 0)
    same = int(same_n) + int((pair & (a_ == b_)).sum())
    tot = int(all_n) + int(pair.sum())
    p_s = torch.bincount(sp) / len(sp)
    return dict(M=M, index=frac / expect, index_null=frac0 / expect, components=n_c, components_null=n_c0,
                largest=big, largest_null=big0, mean_component=mean_c, mean_component_null=mean_c0,
                assort=same / max(tot, 1), assort_expected=float((p_s ** 2).sum()), occupied=occ_nodes)


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = midranks_fast(torch.tensor(x)), midranks_fast(torch.tensor(y))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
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
    ap.add_argument("--tables-batch", type=int, default=-1,
                    help="tables among the batch's questions (default half; COMPOSICION §11: 0 for a competent-only batch)")
    ap.add_argument("--kappa", type=float, default=300., help="energy per rescue (and per damage) of a world")
    ap.add_argument("--basal", type=float, default=2400., help="a world's basal income per tick, shared by the living")
    ap.add_argument("--metabolism", type=float, default=1.)
    ap.add_argument("--threshold", type=float, default=6.)
    ap.add_argument("--mortality", type=float, default=.02)
    ap.add_argument("--sigma", type=float, default=.1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-scale", default="cap", choices=("cap", "sqrtn", "sqrtn-cap"))
    ap.add_argument("--verdict", default="surrogate", choices=("surrogate", "exact"))
    ap.add_argument("--resume", default="", help="a saved state.pt to start from (each arm from its source arm)")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--arm-set", default="",
                    choices=("", "ps", "x", "d", "r3", "l1", "l1f", "f1", "f2", "p1", "p2", "p3", "p3own", "p4",
                             "s1", "s1b", "s2", "s3", "s4", "s5", "s6", "night"),
                    help="ps: ARMS, x: ARMS_X, d: ARMS_D, r3: ARMS_R3 (default: x with --verdict exact, else ps)")
    ap.add_argument("--night", default="",
                    help="SPEC-NOCHES-SUCESIVAS: a day's night.pt (parasite_nights.py day): Qwen's free G for the questions "
                         "the day lived and the reserved ones, each world's real margin from the day, the percepts")
    ap.add_argument("--same-arm", action="store_true",
                    help="with --resume, each arm starts from the arm of its own name (a continuation)")
    ap.add_argument("--gcache-max", type=int, default=6000, help="divergence G kept (about 100 KB each)")
    ap.add_argument("--maps", default="per-world", choices=("per-world", "shared"),
                    help="the initial species' maps: each world its own (R1b) or the seed's for all (R1)")
    ap.add_argument("--episode", type=int, default=10, help="ticks per learning episode and per block (APRENDIZAJE §4)")
    ap.add_argument("--eta", type=float, default=1.0, help="the learning step on the episode's gradient")
    ap.add_argument("--step-clip", type=float, default=.5, help="the largest |delta c| per episode")
    ap.add_argument("--percept", default=os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt"),
                    help="the own neuron's activations per question (parasite_embed_diag.py), for the arms that perceive")
    ap.add_argument("--host-dir", default=os.path.join(root, "runs", "parasite-stack"),
                    help="COMPOSICION §13: parasite_free_margin.py's hosts (qwen/qwen.pt, hostA/world<j>.pt)")
    ap.add_argument("--host-world", type=int, default=-1,
                    help="if >= 0, all stacked worlds run on this single canonical world<j>.pt (8x faster iteration)")
    ap.add_argument("--host-cycle", type=int, default=0,
                    help="if > 0, world j of an arm runs on host j %% N: more worlds per arm than traced hosts "
                         "(e.g. 24 worlds on 8 hosts, as three seeds of B in one run)")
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
    b1_habitat = (lo, hi)
    night = torch.load(a.night, weights_only=False) if a.night else None
    if night is not None and "lo" in night:  # NOCHES §16: the night's habitat is its pool's
        lo, hi = night["lo"], night["lo"] + night["L"]
    L = hi - lo
    data = night["data"] if night is not None else torch.load(a.cache, weights_only=False)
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
    with torch.no_grad():  # an orthonormal basis of each layer's rows of W_down: what Qwen sees of a write (§15.1, 7)
        Qrow = torch.stack([torch.linalg.qr(model.model.layers[li].mlp.down_proj.weight.float().T)[0]
                            for li in range(lo, hi)])  # (L, H, d)
    need_exact = a.verdict == "exact" or a.arm_set == "l1f"
    if need_exact:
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
    if os.path.exists(mixed) and (lo, hi) == b1_habitat:
        refs["static mixed"] = directions(B64, torch.load(mixed, weights_only=True)["static"].to(dev)[None])[0]
    b3x = os.path.join(root, "runs", "colony-host-b3x", "population_s0_contingent.pt")
    if os.path.exists(b3x) and (lo, hi) == b1_habitat:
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
    pool = {"ps": ARMS, "x": ARMS_X, "d": ARMS_D, "r3": ARMS_R3, "l1": ARMS_L1, "l1f": ARMS_L1F, "f1": ARMS_F1, "f2": ARMS_F2,
            "p1": ARMS_P1, "p2": ARMS_P2, "p3": ARMS_P3, "p3own": ARMS_P3OWN, "p4": ARMS_P4,
            "s1": ARMS_S1, "s1b": ARMS_S1B, "s2": ARMS_S2, "s3": ARMS_S3, "s4": ARMS_S4, "s5": ARMS_S5, "s6": ARMS_S6,
            "night": ARMS_NIGHT}[
        a.arm_set or ("x" if a.verdict == "exact" else "ps")]
    assert a.verdict == "exact" or not any(x[1] == "divergence" for x in pool), "divergence needs --verdict exact"
    sel = [int(x) for x in a.arms.split(",")] if a.arms else list(range(len(pool)))
    arms = [pool[i] for i in sel]
    learns = [learn_of(x) != "none" for x in arms]
    assert all(x[1] == "influence" and x[3] in ("full", "niche", "outside") for x, l_ in zip(arms, learns) if l_), \
        "learning in life: influence credit, paid by its own verdict (APRENDIZAJE §5, COMPOSICION §3)"
    assert a.verdict == "surrogate" or all(tasks_of(x) == "mixed" for x in arms), "blocks: surrogate only for now"
    forms = [form_of(x) for x in arms]
    assert all(learn_of(x) != "none" and tasks_of(x) == "mixed" for x, f_ in zip(arms, forms) if f_), \
        "the form sample: learners on mixed tasks (APRENDIZAJE §13)"
    assert a.verdict == "surrogate" or not any(forms), "the form sample is for a surrogate life"
    pmodes = [perceives_mode(x) for x in arms]
    sees = [m != "" for m in pmodes]
    uses_pca = any(m == "pca-gate" for m in pmodes)
    uses_own = any(m == "own" for m in pmodes)
    assert not (uses_pca and uses_own), "mix of 'own' and 'pca-gate' in one run is not supported yet"
    assert not any(sees) or (a.verdict == "surrogate" and not any(forms)), \
        "the perception: a surrogate life for now (the judge is exact)"
    Wn = len(arms) * a.worlds_per_arm
    arm_of = torch.tensor([i for i in range(len(arms)) for _ in range(a.worlds_per_arm)], device=dev)
    f_w = torch.tensor([scale_f_of(arms[int(k)], a.f) for k in arm_of], device=dev)  # (Wn,)
    # COMPOSICION §13: each world's host and the surrogate's margin there; combo 0 is the G cache (Qwen, forced)
    LGh, Lm0h, RGh, Rm0h = [LG.half()], [Lm0], [RG.half()], [Rm0]
    combos = {("cache", "forced", None): 0}
    comb_w = torch.zeros(Wn, dtype=torch.long, device=dev)
    host_meta = {}
    host_j_of = [None] * Wn

    def host_file(kind, j):
        f_ = Path(a.host_dir) / ("qwen" if kind == "qwen" else "hostA") / ("qwen.pt" if kind == "qwen" else f"world{j}.pt")
        return torch.load(f_, weights_only=False)
    for w in range(Wn):
        kind, mg = host_of(arms[int(arm_of[w])])
        if kind == "cache":
            continue
        j = None if kind == "qwen" else (a.host_world if a.host_world >= 0 else
                                         (w % a.worlds_per_arm) % (a.host_cycle or a.worlds_per_arm))
        host_j_of[w] = j
        key = (kind, mg, j)
        if key not in combos:
            hf = host_file(kind, j)
            host_meta[j] = dict(base_run=hf["base_run"], base_arm=hf["base_arm"])
            life_ids = list(data["life tables"]["id"]) + list(data["life outside"]["id"])
            res_ids = list(data["reserved tables"]["id"]) + list(data["reserved outside"]["id"])
            for part, gl, ml, ids, fb_G, fb_m in (
                ("life", LGh, Lm0h, life_ids, None, None),
                ("reserved", RGh, Rm0h, res_ids, RG.half(), Rm0),
            ):
                if part not in hf:
                    assert fb_G is not None, f"host {key} is missing required partition '{part}'"
                    gl.append(fb_G)
                    ml.append(fb_m)
                    log(f"  host {key}: no '{part}' in host file (fast --sets life trace); diagnostic uses base cache")
                    continue
                x = hf[part]
                assert x["ids"] == ids, "the host's questions must be the cache's"
                G_ = x[f"G_{mg}"].view(len(ids), -1).to(dev)
                m_ = x[f"m_{mg}"].to(dev)
                if mg == "free":  # right in free: m >= 0 is its frailest step's gap; wrong: m <= 0; unreadable: inert
                    rt, ok = x["right"].to(dev), x["valid"].to(dev)
                    m_ = torch.where(rt, m_.clamp_min(1e-4), m_.clamp_max(-1e-4))
                    m_ = torch.where(ok, m_, (rt.float() * 2 - 1) * 1e-4)
                    G_ = G_ * ok[:, None].half()
                gl.append(G_.half())
                ml.append(m_.float())
            combos[key] = len(LGh) - 1
            log(f"  host {key}: right in free (life) {int(hf['life']['right'].sum())}/{len(Lm0)}, margin > 0 "
                f"{int((Lm0h[-1] > 0).sum())}")
        comb_w[w] = combos[key]
    LGh, Lm0h, RGh, Rm0h = torch.stack(LGh), torch.stack(Lm0h), torch.stack(RGh), torch.stack(Rm0h)
    lcomb_w = comb_w  # the row of each world's G on the lived questions (the night, relinearized: its own, from the day)
    mcomb_w = comb_w  # the row of each world's margin (the night: its own, from the day), G stays Qwen's (comb_w)
    if night is not None:  # SPEC-NOCHES-SUCESIVAS: G is Qwen's for every world; the margin is each world's real one
        assert all(host_of(x)[0] == "cache" for x in arms), "a night's worlds live on its file, not on host files"
        assert night["life_m"].shape == (Wn, len(Lm0)), f"the night is for {tuple(night['life_m'].shape)} worlds"
        Lm0h, Rm0h = night["life_m"].float().to(dev), night["reserved_m"].float().to(dev)
        mcomb_w = torch.arange(Wn, device=dev)
        if night.get("life_G") is not None:  # the day relinearized: each world's G at its real host
            LGh = night["life_G"].to(dev).view(Wn, len(Lm0), -1)
            lcomb_w = torch.arange(Wn, device=dev)
            log(f"  relinearized: each world's own G on the lived questions, {tuple(LGh.shape)}")
    seq_n = None
    if night is not None and night.get("life_seq") is not None:  # NOCHES §14: the whole answer's surrogate
        ls_ = night["life_seq"]
        seq_n = dict(idx=ls_["idx"].to(dev), G=ls_["G"].to(dev), m=ls_["m"].float().to(dev))
        assert seq_n["m"].shape[0] == Wn and seq_n["idx"].shape[0] == len(Lm0)
        log(f"  the whole answer: {seq_n['G'].shape[0]} forced steps on {len(Lm0)} questions (up to "
            f"{seq_n['idx'].shape[1]} each); verdict = every step wins")
    if night is not None:
        log(f"  the night {a.night}: {len(Lm0)} questions lived ({n_tab} of the day's group), {len(Rm0)} reserved; "
            f"right on the day {float((Lm0h > 0).float().sum(1).mean()):.1f} per world, Qwen {int((Lm0 > 0).sum())}")
    life_valid_w = night["life_valid"].to(dev) if (night is not None and "life_valid" in night) else None
    del LG, RG
    # a shuffled world pays its paired world's vector: the arm fully paid with the same credit and tau
    sh = next((x for x in arms if x[3] == "shuffled"), None)
    ref_arm = None if sh is None else next(
        (i for i, x in enumerate(arms) if x[3] == "full" and x[1] == sh[1] and x[2] == sh[2]), None)
    assert sh is None or ref_arm is not None, "a shuffled arm needs its fully paid twin"
    N = a.n_max
    T = Wn * N
    g0 = torch.Generator(device=dev).manual_seed(a.seed)
    # the species' generated maps: W0 (S, O, P), U (S, K, O), V (S, K, P); new species draw new rows
    S_MAX = S_MAX_DEFAULT
    Xl = Xr = Zl = Zr = None
    if any(sees) and night is not None:  # the day's percepts, normalized as every earlier population's
        assert uses_own, "a night's percept is the own neuron's"
        Xl, Xr = night["Xl"].float().to(dev), night["Xr"].float().to(dev)
        log(f"  the percept (own, the night's): {tuple(Xl.shape)} lived, {tuple(Xr.shape)} reserved")
    elif any(sees):  # question percepts from embeddings.pt (own neuron z-score or per-layer unsupervised PCA-k)
        emb = torch.load(a.percept, weights_only=False)
        assert emb["layers"] == b1["layers"], "the percept's layers must be the colony's"
        assert emb["sets"]["life"]["ids"] == list(data["life tables"]["id"]) + list(data["life outside"]["id"])
        assert emb["sets"]["reserved"]["ids"] == list(data["reserved tables"]["id"]) + list(
            data["reserved outside"]["id"])
        if uses_pca:
            Zl = z_pca(emb, "life", L, len(Lm0)).to(dev)  # (Ql, L, k)
            Zr = z_pca(emb, "reserved", L, len(Rm0)).to(dev)  # (Qr, L, k)
            log(f"  the percept (pca-gate): {a.percept}, {tuple(Zl.shape)} development, {tuple(Zr.shape)} reserved")
        else:
            Xl = emb["sets"]["life"]["neuron_last"].float().reshape(len(Lm0), -1)
            Xr = emb["sets"]["reserved"]["neuron_last"].float().reshape(len(Rm0), -1)
            mu_x, sd_x = Xl.mean(0), Xl.std(0).clamp_min(1e-6)
            Xl = ((Xl - mu_x) / sd_x).clamp(-3, 3).to(dev)
            Xr = ((Xr.to(dev) - mu_x.to(dev)) / sd_x.to(dev)).clamp(-3, 3)
            log(f"  the percept (own): {a.percept}, {tuple(Xl.shape)} development, {tuple(Xr.shape)} reserved")
        del emb
    p_in = (P_IN + Zl.shape[2]) if uses_pca else (P_IN + 1 if uses_own else P_IN)
    p_out = (P_OUT + 1) if uses_pca else P_OUT
    W0 = torch.randn(S_MAX, p_out, p_in, device=dev, generator=g0) / math.sqrt(p_in)
    U = torch.randn(S_MAX, K, p_out, device=dev, generator=g0) / math.sqrt(K)
    V = torch.randn(S_MAX, K, p_in, device=dev, generator=g0) / math.sqrt(p_in)
    perc_w = torch.tensor([perceives(arms[int(k)]) for k in arm_of], device=dev).float()  # (Wn,)
    bfw_w = torch.tensor([blind_field_write(arms[int(k)]) for k in arm_of], device=dev)  # (Wn,) §14.6
    foff_w = torch.tensor([field_off(arms[int(k)]) for k in arm_of], device=dev)  # (Wn,) §15.10
    xch_w = torch.tensor([EXCHANGES.index(exchange_of(arms[int(k)])) for k in arm_of], device=dev)  # (Wn,) §15
    # state
    alive = torch.zeros(T, dtype=torch.bool, device=dev)
    node = torch.zeros(T, dtype=torch.long, device=dev)
    spc = torch.zeros(T, dtype=torch.long, device=dev)
    code = torch.zeros(T, K, device=dev)
    E = torch.zeros(T, device=dev)
    age = torch.zeros(T, device=dev)
    kids = torch.zeros(T, device=dev)
    earned = torch.zeros(T, device=dev)  # what its credit paid it over its life (signed; §15.5)
    lived = torch.zeros(T, device=dev)  # ticks lived in this run
    merit = torch.zeros(T, device=dev)  # COMPOSICION §15.1: the moving average of its positive pay; born at 0
    merit_net = torch.zeros(T, device=dev)  # fixed signed net merit EMA (pay, including damages); inherited at birth
    got_acc = torch.zeros(T, device=dev)  # §15.5: what the exchange brought it since the last log
    wid = torch.arange(T, device=dev) // N
    # learning in life (APRENDIZAJE §4-§6): the code it was born with, the episode's gradient, whether it lived the
    # whole episode, its last update
    code0 = torch.zeros(T, K, device=dev)
    gacc = torch.zeros(T, K, device=dev)
    ep_full = torch.zeros(T, dtype=torch.bool, device=dev)
    prev_dc = torch.zeros(T, K, device=dev)
    learn_w = torch.tensor([{"none": 0, "baldwin": 1, "lamarck": 2}[learn_of(arms[int(k)])] for k in arm_of],
                           device=dev)
    block_w = torch.tensor([tasks_of(arms[int(k)]) == "blocks" for k in arm_of], device=dev)
    fam_life = ["tables"] * n_tab + list(data["life outside"]["family"])
    FAMS = ["tables"] + sorted(set(data["life outside"]["family"]))
    fam_q = {f: torch.tensor([i for i, x in enumerate(fam_life) if x == f], device=dev) for f in FAMS}
    fam_p = torch.tensor([.5] + [.5 / (len(FAMS) - 1)] * (len(FAMS) - 1)) if len(FAMS) > 1 else torch.ones(1)
    gb = torch.Generator().manual_seed(a.seed + 3)  # the blocks' order, the same for every (b) arm
    fam_now, fam_prev, fam_last_tick = None, None, {}
    lstats = {i: dict(updates=0, dc_norm=[], dc_raw=[], coh_same=[], coh_diff=[], coh_mixed=[])
              for i in range(len(arms))}
    retention = {}  # (arm, family, episodes since it was last served) -> [net sum, ticks]
    # world j of every arm starts from its own population (§15.5): n0 parasites on distinct neurons, `species`
    # species, random codes; the same j in every arm, so the arms stay paired world by world
    # R1b (SPEC-PARASITOS-APRENDIZAJE §3): with --maps per-world, its own initial species and their maps too
    per_world_maps = a.maps == "per-world"
    for j in range(a.worlds_per_arm):
        init_node, init_sp, init_code, maps = initial_world(a.seed, j, a.n0, a.species, NODES, dev, per_world_maps,
                                                            p_in, p_out)
        if maps is not None:
            ids_ = torch.arange(j * a.species, (j + 1) * a.species, device=dev)
            W0[ids_], U[ids_], V[ids_] = maps
        for k in range(len(arms)):
            s = slice((k * a.worlds_per_arm + j) * N, (k * a.worlds_per_arm + j) * N + a.n0)
            alive[s], node[s], spc[s], code[s], E[s] = True, init_node, init_sp, init_code, a.threshold / 2
    next_species = a.species * (a.worlds_per_arm if per_world_maps else 1)
    field = torch.zeros(Wn, NODES, device=dev)
    if a.resume:  # each arm's worlds from its source arm's worlds, one by one; the species' maps as they were
        st = torch.load(a.resume, weights_only=False)
        assert st["n_max"] == N and st["write_scale"] == a.write_scale, "the start must share n-max and write-scale"
        W0, U, V = st["W0"].to(dev), st["U"].to(dev), st["V"].to(dev)
        assert V.shape[2] == p_in or not any(sees), "the start's maps must have the percepts of this run's arms"
        p_in, p_out = V.shape[2], W0.shape[1]
        next_species = st["next_species"]
        for k, arm in enumerate(arms):
            sk = st["arms"].index(arm[0] if a.same_arm else arm[4])
            for j in range(a.worlds_per_arm):
                w, ws_ = k * a.worlds_per_arm + j, sk * st["worlds_per_arm"] + j % st["worlds_per_arm"]
                d_, s_ = slice(w * N, (w + 1) * N), slice(ws_ * N, (ws_ + 1) * N)
                for name_, x_ in (("alive", alive), ("node", node), ("spc", spc), ("code", code), ("E", E),
                                  ("age", age)):
                    x_[d_] = st[name_][s_].to(dev)
                code0[d_] = st["code0"][s_].to(dev) if "code0" in st else code[d_]
                field[w] = st["field"][ws_].to(dev)
        log(f"  started from {a.resume} (its tick {st.get('tick', '?')}): "
            + ", ".join(f"{arm[0]} <- {arm[0] if a.same_arm else arm[4]}" for arm in arms))
    if not a.resume:
        code0.copy_(code)
    ep_full.copy_(alive)  # the first episode starts now
    gcache, g_stats = {}, dict(new=0, used=0, no_divergence=0)
    hcache = {}  # R2: the host alone's (forced, free, tokens) per development question
    tally = torch.zeros(Wn, 5, device=dev)  # served: rescues, damages of the margin, damages of form, outside dmg
    records = {i: [] for i in range(len(arms))}  # tensors (lifetime contribution per tick, children) at death
    births = torch.zeros(len(arms), device=dev)
    new_species = 0
    history = []
    gq = torch.Generator().manual_seed(a.seed + 1)
    gr = torch.Generator(device=dev).manual_seed(a.seed + 2)
    if a.resume and "gq" in st:  # continue the questions and the chance where the start left them (§15.1, 8)
        gq.set_state(st["gq"])
        if a.same_arm and len(arms) == len(st["arms"]):
            gr.set_state(st["gr"])
    elif a.resume:  # an older state: at least do not repeat its sequence of questions
        gq.manual_seed(a.seed + 1 + 1000003 * int(st.get("tick", 0)))
        gr.manual_seed(a.seed + 2 + 1000003 * int(st.get("tick", 0)))
    tally_prev, tick_prev = tally.clone(), 0
    income = torch.zeros(Wn, 3, device=dev)  # §14.2, 5: per world since the last log: basal, pay (positive), got
    given = torch.zeros(Wn, 2, device=dev)  # §15.5: per world since the last log: given, returned to the giver
    prev_occ = {}  # per world, the occupied neurons at the last log (the persistence)
    g_agg = torch.Generator().manual_seed(a.seed + 5)
    per_node = a.node_cap if a.write_scale == "sqrtn-cap" else 1
    t0 = time.time()

    def world_write(av, nd, wi):
        """(Wn, NODES) the worlds' writes, each layer held to norm 1, and per individual its scale (with
        --write-scale sqrtn, 1 / sqrt(the parasites of its layer and world) times the projection's)."""
        return world_writes(av, nd, wi, Wn, L, H, a.write_scale != "cap", per_node)

    def reserved_writes(idx, keep=False, chunk=25):
        """On the reserved questions, chunk by chunk (each write may depend on the question): the shifts (Wn, Qr),
        the mean write (Wn, NODES), the mean per-layer norm and raw norm (Wn, L), the share of the write's energy that
        varies with the question (Wn,), the share of positive writes (Wn,); with keep, each individual's write on its
        neuron per question (n, Qr), a * scale, for the judge."""
        Qr = len(Rm0)
        nd_, wi_ = node[idx], wid[idx]
        shift_ = torch.zeros(Wn, Qr, device=dev)
        wsum, sq = torch.zeros(Wn, NODES, device=dev), torch.zeros(Wn, device=dev)
        nrm_, raw_, pos_ = torch.zeros(Wn, L, device=dev), torch.zeros(Wn, L, device=dev), torch.zeros(Wn, device=dev)
        A = torch.zeros(len(idx), Qr, dtype=torch.half, device=dev) if keep else None
        for c0 in range(0, Qr, chunk):
            qs = torch.arange(c0, min(c0 + chunk, Qr), device=dev)
            aq_ = decide_q(idx, Xr, qs, Z=Zr)[0]
            sc_, rw_, (uk, _, Sk) = scales_q(aq_, nd_, wi_)  # Sk (K, Qc): each occupied neuron's write
            Gi = RGh[comb_w[wi_][:, None], qs[None], nd_[:, None]].float()  # (n, Qc)
            shift_[:, qs] = torch.zeros(Wn, len(qs), device=dev).index_add_(0, wi_, f_w[wi_][:, None] * aq_ * sc_ * Gi)
            wk_ = uk // NODES
            wsum.view(-1).index_add_(0, uk, Sk.sum(1))
            sq.index_add_(0, wk_, Sk.pow(2).sum(1))
            ulw = wk_ * L + (uk % NODES) // H
            nrm_ += torch.zeros(Wn * L, len(qs), device=dev).index_add_(0, ulw, Sk * Sk).sqrt().sum(1).view(Wn, L)
            raw_ += rw_.sum(1).view(Wn, L)
            pos_.index_add_(0, wi_, (aq_ > 0).float().mean(1) * len(qs))
            if keep:
                A[:, qs] = (aq_ * sc_).half()
        wbar = wsum / Qr
        var_share = 1 - wbar.pow(2).sum(1) * Qr / sq.clamp_min(1e-12)
        return shift_, wbar, nrm_ / Qr, raw_ / Qr, var_share, pos_ / Qr, A

    def measure(tick):
        idx = alive.nonzero().squeeze(1)
        out_ = dict(tick=tick, arms={})
        if len(idx) == 0:
            return out_
        shift, wv, wnorm_l, raw, qvar, pos_w, _ = reserved_writes(idx)
        Rm0w = Rm0h[mcomb_w]  # (Wn, Qr) each world's host
        m = Rm0w + shift
        res = ((m > 0) & (Rm0w <= 0)).float()
        dam = ((m <= 0) & (Rm0w > 0)).float()
        pw = torch.einsum("wlh,lhd->wld", wv.view(Wn, L, H), Qrow)  # what Qwen sees of each write
        cos = {k: (torch.nn.functional.normalize(pw, dim=2)
                   * torch.nn.functional.normalize(torch.einsum("lh,lhd->ld", u, Qrow), dim=1)[None]).sum(2).mean(1)
               for k, u in refs.items()}
        null = 1 - pw.pow(2).sum(2).sum(1) / wv.view(Wn, L, H).pow(2).sum(2).sum(1).clamp_min(1e-12)
        occ_ = torch.zeros(Wn * NODES, device=dev).index_add_(0, wid[idx] * NODES + node[idx],
                                                               torch.ones(len(idx), device=dev)).view(Wn, NODES)
        assert int(occ_.max()) <= a.node_cap, f"a neuron holds {int(occ_.max())} > node_cap {a.node_cap}"
        occ_top = torch.zeros(Wn, device=dev).index_add_(0, wid[idx], top750[node[idx]].float())
        wnorm = wnorm_l.mean(1)
        n_w = torch.zeros(Wn, device=dev).index_add_(0, wid[idx], torch.ones(len(idx), device=dev))
        for i, arm in enumerate(arms):
            ws = (arm_of == i)
            out_["arms"][arm[0]] = dict(
                alive=float(n_w[ws].mean()),
                tables=[float(res[ws][:, r_tab].sum(1).mean()), float(dam[ws][:, r_tab].sum(1).mean())],
                net_per_world=(res[ws] - dam[ws]).sum(1).tolist(),  # §16.3: paired tests without the judge
                outside=[float(res[ws][:, ~r_tab].sum(1).mean()), float(dam[ws][:, ~r_tab].sum(1).mean())],
                cos={k: float(v[ws].mean()) for k, v in cos.items()},
                in_top750=float((occ_top[ws] / n_w[ws].clamp_min(1)).mean()),
                write_norm=float(wnorm[ws].mean()),
                raw_norm=float(raw[ws].mean()), null_share=float(null[ws].mean()),
                question_share=float(qvar[ws].mean()),
                positive_share=float((pos_w[ws] / n_w[ws].clamp_min(1)).mean()),
                max_occupancy=int(occ_[ws].max()),
                species_per_world=[len(torch.unique(spc[idx][wid[idx] == w])) for w in ws.nonzero().squeeze(1).tolist()],
                species=float(sum(len(torch.unique(spc[idx][wid[idx] == w])) for w in ws.nonzero().squeeze(1).tolist())
                              / max(int(ws.sum()), 1)))
        # §14.2: aggregation, persistence, the economy and the link of density with pay, per world
        occ_n = torch.zeros(Wn * NODES, device=dev).index_add_(0, wid[idx] * NODES + node[idx],
                                                                torch.ones(len(idx), device=dev)).view(Wn, NODES)
        dens = occ_n[wid[idx], node[idx]] + (occ_n[wid[idx][:, None], nbr[node[idx]]]
                                             * (nbr[node[idx]] != node[idx][:, None])).sum(1)
        rate = earned[idx] / lived[idx].clamp_min(1)
        per_w = []
        for w in range(Wn):
            m_ = wid[idx] == w
            ag = aggregation(node[idx][m_], spc[idx][m_], nbr, NODES, a.node_cap, g_agg)
            if ag is None:
                per_w.append(None)
                continue
            oc = ag.pop("occupied")
            if w in prev_occ:
                inter = len(set(oc.tolist()) & prev_occ[w])
                ag["persistence"] = inter / max(len(set(oc.tolist()) | prev_occ[w]), 1)
            prev_occ[w] = set(oc.tolist())
            inc = income[w]
            ag["transmitted_share"] = float(inc[2] / inc.sum().clamp_min(1e-12))
            sub = (m_ & (lived[idx] > 0)).nonzero().squeeze(1)
            sub = sub[torch.randperm(len(sub), device=dev, generator=gr)[:5000]]
            ag["rho_density_pay"] = spearman(dens[sub].tolist(), rate[sub].tolist())
            # §15.5: to whom the exchange goes, what went back, its concentration, the meritless near contributors
            iw = idx[m_]
            ga = got_acc[iw]
            use_net_m = int(xch_w[w]) in (4, 5)
            mw = merit_net[iw].clamp_min(0) if use_net_m else merit[iw]
            ag["to_above_median"] = float(ga[mw > mw.median()].sum() / ga.sum().clamp_min(1e-12))
            ag["returned_share"] = float(given[w, 1] / given[w, 0].clamp_min(1e-12))
            ag["gini_got"] = gini(ga)
            mn_ = torch.zeros(NODES, device=dev).index_add_(0, node[iw], (mw > 0).float())
            near = (mn_[node[iw]] - (mw > 0).float() > 0) | ((mn_[nbr[node[iw]]] > 0) & (cw[node[iw]] > 0)).any(1)  # others
            z_ = (mw == 0).float()
            ag["meritless_near"] = float(z_[near].mean()) if bool(near.any()) else float("nan")
            ag["meritless_far"] = float(z_[~near].mean()) if bool((~near).any()) else float("nan")
            per_w.append(ag)
        income.zero_()
        given.zero_()
        got_acc.zero_()
        for i, arm in enumerate(arms):
            ags = [per_w[w] for w in (arm_of == i).nonzero().squeeze(1).tolist() if per_w[w] is not None]
            if not ags:
                continue
            keys = [k for k in ags[0] if all(k in g_ for g_ in ags)]
            out_["arms"][arm[0]]["aggregation"] = {k: float(sum(g_[k] for g_ in ags) / len(ags)) for k in keys}
            out_["arms"][arm[0]]["aggregation_per_world"] = ags
        return out_

    def decide(idx, grad=False):
        """Per living individual: its write a, its chance to move, its pull towards the neighbours' field (and with
        grad, da/dc)."""
        return decide_parasites(node[idx], wid[idx], E[idx], age[idx], spc[idx], code[idx], field, nbr, cw, W0, U, V,
                                L, H, a.threshold, grad, blind_write=bfw_w[wid[idx]])

    def percept(idx, X, qs):
        """(n, Q) each individual's percept of its own neuron on the questions qs ((Wn, Q) per world, or (Q,) for
        all): X's z-score, 0 in the worlds that do not perceive."""
        wi_, nd_ = wid[idx], node[idx]
        if X is None:
            return torch.zeros(len(idx), qs.shape[-1], device=dev)
        q_ = qs[wi_] if qs.dim() == 2 else qs[None].expand(len(idx), -1)
        return X.view(-1)[q_ * NODES + nd_[:, None]] * perc_w[wi_][:, None]

    def percept_pca(idx, Z, qs):
        """(n, Q, k) each individual's layer PCA-k context on questions qs ((Wn, Q) or (Q,))."""
        wi_, nd_ = wid[idx], node[idx]
        q_ = qs[wi_] if qs.dim() == 2 else qs[None].expand(len(idx), -1)
        lay = layer_of[nd_][:, None]
        return Z[q_, lay] * perc_w[wi_][:, None, None]

    def decide_q(idx, X, qs, grad=False, Z=None):
        """decide with the question's percept: (n, Q) writes, the move, the pull (and with grad, pieces)."""
        if uses_pca:
            zq_ = percept_pca(idx, Z, qs)
            return decide_parasites(node[idx], wid[idx], E[idx], age[idx], spc[idx], code[idx], field, nbr, cw, W0, U,
                                    V, L, H, a.threshold, grad, zq=zq_, blind_write=bfw_w[wid[idx]])
        return decide_parasites(node[idx], wid[idx], E[idx], age[idx], spc[idx], code[idx], field, nbr, cw, W0, U, V,
                                L, H, a.threshold, grad, xq=percept(idx, X, qs), blind_write=bfw_w[wid[idx]])

    def scales_q(aq, nd_, wi_):
        """COMPOSICION §16.2: the scale of each individual's write per question (n, Q), and per (world, layer) the raw
        norm before the projection (Wn * L, Q), as writes_q's, from the per-(world, neuron) sums of the occupied
        neurons only: no dense (Wn, Q, NODES) write, so the worlds scale without filling the GPU."""
        n_, Q_ = aq.shape
        lw = wi_ * L + nd_ // H
        if a.write_scale != "cap":
            cnt = torch.zeros(Wn * L, device=dev).index_add_(0, lw, torch.ones(n_, device=dev))
            pre = 1 / (per_node * cnt.clamp_min(1)).sqrt()
        else:
            pre = torch.ones(Wn * L, device=dev)
        uk, inv = torch.unique(wi_ * NODES + nd_, return_inverse=True)
        S = torch.zeros(len(uk), Q_, device=dev).index_add_(0, inv, aq * pre[lw][:, None])
        ulw = (uk // NODES) * L + (uk % NODES) // H
        nrm = torch.zeros(Wn * L, Q_, device=dev).index_add_(0, ulw, S * S).sqrt()
        proj = torch.where(nrm > 1, 1 / nrm.clamp_min(1e-12), torch.ones_like(nrm))
        return pre[lw][:, None] * proj[lw], nrm, (uk, inv, S * proj[ulw])

    def writes_q(aq, nd_, wi_, with_raw=False):
        """Per question the worlds' writes: (Wn, Q, NODES) and per individual its scale (n, Q) (and the raw norms
        (Wn, Q, L)); each (world, question) a world of world_writes."""
        n_, Q_ = aq.shape
        qq = torch.arange(Q_, device=dev)[None].expand(n_, -1)
        r_ = world_writes(aq.reshape(-1), nd_[:, None].expand(-1, Q_).reshape(-1), (wi_[:, None] * Q_ + qq).reshape(-1),
                          Wn * Q_, L, H, a.write_scale != "cap", per_node, with_raw=with_raw)
        sc = r_[1].view(Wn, Q_, L)[wi_[:, None], qq, (nd_ // H)[:, None]]
        return (r_[0].view(Wn, Q_, NODES), sc) + ((r_[2].view(Wn, Q_, L),) if with_raw else ())

    def save_state(tick):
        """The whole state, for a later start (--resume): at every log and at the end, so a crash loses little."""
        torch.save(dict(alive=alive.cpu(), node=node.cpu(), spc=spc.cpu(), code=code.cpu(), code0=code0.cpu(),
                        E=E.cpu(), age=age.cpu(),
                        field=field.cpu(), W0=W0.cpu(), U=U.cpu(), V=V.cpu(), next_species=next_species,
                        arms=[x[0] for x in arms], worlds_per_arm=a.worlds_per_arm, n_max=N,
                        write_scale=a.write_scale, tick=tick, gq=gq.get_state(), gr=gr.get_state()),
                   out / "state.pt.tmp")
        os.replace(out / "state.pt.tmp", out / "state.pt")

    form_w = torch.tensor([form_of(arms[int(k)]) for k in arm_of], device=dev)
    fstats = torch.zeros(Wn, 5, device=dev)  # L1f, per world: samples, rescues, damages (margin), damages (form), G^d

    def form_sample(av, wi, nd, wv, scale):
        """L1f (APRENDIZAJE §13): the form worlds' exact free verdicts on this tick's questions against the host
        alone; each change credited by the divergence (its k*, the host alone's G^d, cached); per individual the
        derivative in its write of J^x = kappa sum_q v^x_q c^d_iq / S^d_q, S^d the world's positive c^d (constant)."""
        fw = form_w.nonzero().squeeze(1).tolist()
        Q = len(qi)
        vx = torch.zeros(Wn, Q, device=dev)
        Gd = torch.zeros(Wn, Q, NODES, device=dev)
        Dx = wv.view(Wn, L, H)[fw]
        Fx = torch.full((len(fw),), a.f, device=dev)
        need = {}
        for j, q in enumerate(qi.tolist()):
            if q not in hcache:
                hf, hv, ht = exact_one(model, tok, plain, writer, Pf, eos, tasks[q], torch.zeros(1, L, H, device=dev),
                                       torch.zeros(1, device=dev), a.max_new, tokens=True)
                hcache[q] = (float(hf[0]), bool(hv[0]), ht[0])
            h_f, h_v, h_t = hcache[q]
            f_, v_, t_ = exact_one(model, tok, plain, writer, Pf, eos, tasks[q], Dx, Fx, a.max_new, tokens=True)
            for i_, w in enumerate(fw):
                d_ = float(v_[i_]) - float(h_v)
                if d_ == 0:
                    continue
                vx[w, j] = d_
                fstats[w, 1 if d_ > 0 else (3 if float(f_[i_]) > 0 else 2)] += 1
                k = first_divergence(h_t, t_[i_], eos)
                if k is None or k >= len(h_t) or k >= len(t_[i_]):
                    g_stats["no_divergence"] += 1
                    vx[w, j] = 0.
                    continue
                need.setdefault((j, k), {}).setdefault((t_[i_][k], h_t[k]), []).append(w)
        fstats[fw, 0] += 1
        if len(gcache) > a.gcache_max:
            gcache.clear()
        for (j, k), pm in need.items():
            q = int(qi[j])
            miss = [p_ for p_ in pm if (q, k) + p_ not in gcache]
            if miss:
                pid = plain.encode(tasks[q]["prompt"])
                st_ = Pf if 0 < Pf < len(pid) and pid[:Pf] == plain.prefix() else 0
                ids = pid + list(hcache[q][2][:k])
                for c0 in range(0, len(miss), 8):
                    _, Gm = divergence_G(model, list(range(lo, hi)), beta, ids, st_, miss[c0:c0 + 8])
                    for p_, g_ in zip(miss[c0:c0 + 8], Gm):
                        gcache[(q, k) + p_] = g_.reshape(-1).half().cpu()
                g_stats["new"] += len(miss)
            for p_, ws in pm.items():
                g_ = gcache[(q, k) + p_].to(dev).float()
                g_stats["used"] += len(ws)
                for w in ws:
                    Gd[w, j] = g_
                    fstats[w, 4] += 1
        cd = a.f * (av * scale[wi, layer_of[nd]])[:, None] * Gd[wi, :, nd]  # (n, Q) contributions to d
        Sd = torch.zeros(Wn, Q, device=dev).index_add_(0, wi, cd.clamp_min(0))
        r_ = torch.where(Sd > 0, vx / Sd.clamp_min(1e-12), torch.zeros_like(vx))
        return a.kappa * a.f * scale[wi, layer_of[nd]] * (r_[wi] * Gd[wi, :, nd]).sum(1)

    fstats_prev = fstats.clone()
    for tick in range(a.ticks):
        idx = alive.nonzero().squeeze(1)
        n = len(idx)
        if n == 0:
            log("every world is extinct")
            break
        nb = a.batch // 2 if a.tables_batch < 0 else a.tables_batch
        qi = torch.cat([torch.randint(0, n_tab, (nb,), generator=gq)] + (
            [torch.randint(n_tab, len(Lm0), (a.batch - nb,), generator=gq)] if a.batch > nb else [])).to(dev)
        is_t = qi < n_tab
        # the (b) worlds (APRENDIZAJE §5): each episode one family, its questions drawn anew every tick
        qw = qi[None].expand(Wn, -1).clone()  # (Wn, Q) each world's questions
        if bool(block_w.any()):
            if tick % a.episode == 0:
                fam_prev, fam_now = fam_now, FAMS[int(torch.multinomial(fam_p, 1, generator=gb))]
                ep_i = tick // a.episode
                gap_now = ep_i - fam_last_tick[fam_now] if fam_now in fam_last_tick else -1
                fam_last_tick[fam_now] = ep_i
            fq = fam_q[fam_now]
            qw[block_w] = fq[torch.randint(0, len(fq), (a.batch,), generator=gb).to(dev)][None]
        is_tw = qw < n_tab  # (Wn, Q)
        # COMPOSICION §7-§8: each write may depend on the question (the own neuron's percept or per-layer PCA-k gate)
        aq, pmove, pull, gpieces = decide_q(idx, Xl, qw, grad=True, Z=Zl)
        wi, nd = wid[idx], node[idx]
        Gi = LGh[lcomb_w[wi][:, None], qw[wi], nd[:, None]].float()  # (n, Q): the host's G at its own neuron
        av, wv, scale = aq[:, 0], None, None
        if a.verdict == "exact" or any(forms):  # the exact paths use the dense first-question write (blind worlds)
            wvq, scq = writes_q(aq, nd, wi)  # (Wn, Q, NODES), (n, Q)
            wv = wvq[:, 0]
            _, scale = world_write(av, nd, wi)
            del wvq
        else:
            scq = scales_q(aq, nd, wi)[0]  # (n, Q) - COMPOSICION §16.2
        shift = torch.zeros(Wn, aq.shape[1], device=dev).index_add_(0, wi, f_w[wi][:, None] * aq * scq * Gi)  # (Wn, Q)
        if CHECK_SPARSE:
            wvq_, scq_ = writes_q(aq, nd, wi)
            shift_d = f_w[:, None] * (wvq_ * LGh[lcomb_w[:, None], qw].float()).sum(2)
            assert torch.allclose(scq, scq_, rtol=1e-4, atol=1e-6), float((scq - scq_).abs().max())
            assert torch.allclose(shift, shift_d, rtol=1e-3, atol=1e-4), float((shift - shift_d).abs().max())
            del wvq_
        m0w = Lm0h[mcomb_w[:, None], qw]  # (Wn, Q)
        if seq_n is not None:  # NOCHES §14 (fixed): right iff min_k (m_k + shift_k) > 0; credit by rescued/broken steps
            S_ = seq_n["idx"][qw]  # (Wn, Q, K)
            ok_ = S_ >= 0
            Sc_ = S_.clamp_min(0)
            Gk = seq_n["G"][Sc_[wi], nd[:, None, None]].float()  # (n, Q, K)
            shk = torch.zeros(Wn, Q_ := qw.shape[1], Sc_.shape[2], device=dev).index_add_(
                0, wi, (f_w[wi][:, None] * aq * scq)[:, :, None] * Gk)
            mk = seq_n["m"][torch.arange(Wn, device=dev)[:, None, None], Sc_]
            mk = torch.where(ok_, mk, torch.full_like(mk, 1e9))
            M_new, k_dam = torch.where(ok_, mk + shk, torch.full_like(mk, 1e9)).min(2)
            M_old = mk.min(2).values
            m0w, shift = M_old, M_new - M_old
            # Damage (M_old > 0 -> M_new <= 0): k_dam is the step that broke.
            # Rescue (M_old <= 0 -> M_new > 0): credit ALL steps that were failing (m_k <= 0) and crossed 0,
            # NOT k_dam (which could be an unrelated step that was already positive!).
            fail_m = (ok_ & (mk <= 0)).float()  # (Wn, Q, K)
            fail_w = fail_m / fail_m.sum(2, keepdim=True).clamp_min(1.0)
            Gi_dam = Gk.gather(2, k_dam[wi][:, :, None]).squeeze(2)
            Gi_res = (Gk * fail_w[wi]).sum(2)
            is_res_q = (M_old <= 0) & (M_new > 0)
            Gi = torch.where(is_res_q[wi], Gi_res, Gi_dam)
            del Gk, shk, mk, fail_m, fail_w, Gi_dam, Gi_res
        elif life_valid_w is not None:  # mask world-questions where 1-token m_real disagreed with exact verdict
            lv_ = life_valid_w[torch.arange(Wn, device=dev)[:, None], qw]
            shift = torch.where(lv_, shift, torch.zeros_like(shift))
            Gi = torch.where(lv_[wi], Gi, torch.zeros_like(Gi))
        if a.verdict == "exact":
            # R2: only the worlds paid by their own verdict are served; the host alone once per question
            served = [w for w in range(Wn) if arms[int(arm_of[w])][3] in ("full", "niche", "outside")]
            Dx = wv.view(Wn, L, H)[served]
            Fx = torch.full((len(served),), a.f, device=dev)
            fo = torch.zeros(Wn + 1, len(qi), device=dev)
            fr = torch.zeros(Wn + 1, len(qi), dtype=torch.bool, device=dev)
            tk = []
            for j, q in enumerate(qi.tolist()):
                if q not in hcache:
                    hf, hv, ht = exact_one(model, tok, plain, writer, Pf, eos, tasks[q], torch.zeros(1, L, H, device=dev),
                                           torch.zeros(1, device=dev), a.max_new, tokens=True)
                    hcache[q] = (float(hf[0]), bool(hv[0]), ht[0])
                h_f, h_v, h_t = hcache[q]
                f_, v_, t_ = exact_one(model, tok, plain, writer, Pf, eos, tasks[q], Dx, Fx, a.max_new, tokens=True)
                fo[:, j], fr[:, j] = h_f, h_v  # the unserved worlds read as the host: no change, no pay of their own
                fo[torch.tensor(served, device=dev) + 1, j] = f_.to(dev)
                fr[torch.tensor(served, device=dev) + 1, j] = v_.to(dev)
                row = [h_t] * (Wn + 1)
                for i_, w in enumerate(served):
                    row[w + 1] = t_[i_]
                tk.append(row)
            v = fr[1:].float() - fr[:1].float()
            form = (v < 0) & (fo[1:] > 0)  # the free answer turned wrong, the forced margin still right
            tally[:, 4] += 1  # ticks served
            tally[:, 0] += (v > 0).float().sum(1)
            tally[:, 1] += ((v < 0) & ~form).float().sum(1)
            tally[:, 2] += form.float().sum(1)
            tally[:, 3] += ((v < 0) & ~is_tw).float().sum(1)
            # the divergence margins' G, for the worlds paid by the divergence credit (§13.2)
            div_w = torch.tensor([arms[k][1] == "divergence" and arms[k][3] in ("full", "niche", "outside")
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
            v = ((m0w + shift) > 0).float() - (m0w > 0).float()  # (Wn, Q)
            form = torch.zeros_like(v, dtype=torch.bool)
            Gdiv = None
        # each individual's own contribution to each question's margin
        ci = f_w[wi][:, None] * aq * scq * Gi  # (n, Q)
        lived[idx] += 1
        pay = torch.zeros(n, device=dev)
        arm_i = arm_of[wi]
        credit = [arms[k][1] for k in range(len(arms))]
        paymode = [arms[k][3] for k in range(len(arms))]
        vq = v.clone()
        niche = torch.tensor([p_ == "niche" for p_ in paymode], device=dev)
        vq[niche[arm_of]] = vq[niche[arm_of]] * is_tw[niche[arm_of]].float()
        outs = torch.tensor([p_ == "outside" for p_ in paymode], device=dev)  # COMPOSICION §3: the competent only
        vq[outs[arm_of]] = vq[outs[arm_of]] * (~is_tw[outs[arm_of]]).float()
        vi = vq[wi]  # (n, Q)
        absa = aq.abs().mean(1)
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
        en = ((aq * scq) ** 2).mean(1)
        tot_en = torch.zeros(Wn, device=dev).index_add_(0, wi, en)
        wr_f = torch.where(form[wi], (en / tot_en[wi].clamp_min(1e-12))[:, None].expand_as(ci), wr)
        pay_if = a.kappa * (vi * wr_f).sum(1)
        # divergence: every change to whoever pushed its divergence margin up, in proportion
        if Gdiv is not None:
            cd = (a.f * aq * scq * Gdiv[wi, :, nd]).clamp_min(0)  # (n, Q)
            sd = torch.zeros(Wn, a.batch, device=dev).index_add_(0, wi, cd)
            pay_dv = a.kappa * (vi * cd / sd[wi].clamp_min(1e-12)).sum(1)
        else:
            pay_dv = torch.zeros_like(pay_in)
        # ablation by species (first order: the world's shift less that species' contributions)
        gid = wi * S_MAX + spc[idx]
        ug, inv = torch.unique(gid, return_inverse=True)
        cs = torch.zeros(len(ug), a.batch, device=dev).index_add_(0, inv, ci)
        gw = ug // S_MAX
        m_all = m0w[gw] + shift[gw]
        m_wo = m_all - cs
        v_s = ((m_all > 0).float() - (m_wo > 0).float())  # the species' counterfactual verdicts
        v_s = torch.where(niche[arm_of[gw]][:, None], v_s * is_tw[gw].float(), v_s)
        v_s = torch.where(outs[arm_of[gw]][:, None], v_s * (~is_tw[gw]).float(), v_s)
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
        earned[idx] += pay  # what its credit paid it, signed (§15.5)
        # learning in life (APRENDIZAJE §4): the gradient of each learner's linearized pay in its own code, summed
        # over the episode; the shares' sums S are constants, and a change no one pushed for teaches no one
        if any(learns):
            r_ = influence_rate(vi, sp_[wi], sn_[wi])
            dJda = a.kappa * f_w[wi][:, None] * scq * r_ * Gi  # (n, Q): the pay's derivative in each a_q
            if any(forms) and (tick + 1) % a.episode == 0:  # L1f: this tick, the form worlds learn from the exact
                dJx = form_sample(av, wi, nd, wv, scale)  # blind worlds: every a_q the same
                dJda = torch.where(form_w[wi][:, None], (dJx / dJda.shape[1])[:, None].expand_as(dJda), dJda)
            lm = learn_w[wi] > 0
            if isinstance(gpieces[0], str) and gpieces[0] == "pca-gate":
                _, amp_, gate_, U0, U3, vp_, Vz_ = gpieces
                zq_ = percept_pca(idx, Zl, qw)
                d_alpha = (dJda * (1 - amp_[:, None] ** 2) * gate_).sum(1, keepdim=True)
                d_gate = dJda * amp_[:, None] * gate_ * (1 - gate_)
                gz = torch.einsum("nq,nqd->nd", d_gate, zq_)
                grad_c = U0 * vp_ * d_alpha + U3 * (vp_ * d_gate.sum(1, keepdim=True) + torch.einsum("nkd,nd->nk", Vz_, gz))
                gacc[idx[lm]] += grad_c[lm]
            else:
                U0, vp_, vx_ = gpieces
                gq_ = dJda * (1 - aq ** 2)  # dJ/do_q
                xq_ = percept(idx, Xl, qw)
                gacc[idx[lm]] += (U0 * (vp_ * gq_.sum(1, keepdim=True) + vx_ * (gq_ * xq_).sum(1, keepdim=True)))[lm]
        # retention in the (b) worlds (APRENDIZAJE §6, 3): net per tick by the episodes since its family was served
        if bool(block_w.any()):
            netw = (v > 0).float().sum(1) - (v < 0).float().sum(1)
            kind = "tables" if fam_now == "tables" else "competent"
            first = tick % a.episode == 0
            for i, arm in enumerate(arms):
                if tasks_of(arm) != "blocks":
                    continue
                r_k = (arm[0], kind, min(gap_now, 8))
                x_ = retention.setdefault(r_k, [0., 0, 0., 0])
                nm = float(netw[arm_of == i].mean())
                x_[0] += nm
                x_[1] += 1
                if first:
                    x_[2] += nm
                    x_[3] += 1
        # transmission: tau of what was earned flows one step to neighbours (§14), by merit (§15), or via the fixed
        # conserving / signed-net-merit exchanges (neighbours-occ, merit-net-local, merit-net-global)
        merit[idx] = MERIT_LAMBDA * merit[idx] + (1 - MERIT_LAMBDA) * pay.clamp_min(0)
        merit_net[idx] = MERIT_LAMBDA * merit_net[idx] + (1 - MERIT_LAMBDA) * pay
        tau = torch.tensor([arm[2] for arm in arms], device=dev)[arm_i]
        give = tau * pay.clamp_min(0)
        pay = pay - give
        xi = xch_w[wi]
        g_nb = torch.where(xi == 0, give, torch.zeros_like(give))
        dep = torch.zeros(Wn * NODES, device=dev).index_add_(0, wi * NODES + nd, g_nb).view(Wn, NODES)
        flow = torch.zeros(Wn, NODES, device=dev)
        flow.index_add_(1, nbr.reshape(-1), (dep[:, :, None] * cw[None]).reshape(Wn, -1))
        occ = torch.zeros(Wn * NODES, device=dev).index_add_(0, wi * NODES + nd, torch.ones(n, device=dev))
        got = flow.view(-1)[wi * NODES + nd] / occ[wi * NODES + nd].clamp_min(1)
        back = torch.zeros_like(give)
        for k_, local_ in ((1, True), (2, False)):
            if bool((xi == k_).any()):
                g_k = torch.where(xi == k_, give, torch.zeros_like(give))
                got_k, back_k, arr_k = merit_exchange(g_k, wi, nd, merit[idx], nbr, cw, Wn, NODES, local_)
                got, back, flow = got + got_k, back + back_k, flow + arr_k
        if bool((xi == 3).any()):
            g_k = torch.where(xi == 3, give, torch.zeros_like(give))
            got_k, back_k, arr_k = neighbours_occ_exchange(g_k, wi, nd, nbr, cw, Wn, NODES)
            got, back, flow = got + got_k, back + back_k, flow + arr_k
        for k_, local_ in ((4, True), (5, False)):
            if bool((xi == k_).any()):
                g_k = torch.where(xi == k_, give, torch.zeros_like(give))
                got_k, back_k, arr_k = merit_net_exchange(g_k, wi, nd, merit_net[idx], nbr, cw, Wn, NODES, local_)
                got, back, flow = got + got_k, back + back_k, flow + arr_k
        given.index_add_(0, wi, torch.stack([give, back], 1))
        got_acc[idx] += got
        pay = pay + back  # what found no one with merit goes back to its giver (§15.2, 3)
        flow = torch.where(foff_w[:, None], torch.zeros_like(flow), flow)  # §15.10: no field laid
        field = 0.5 * field + flow  # the field the parasites perceive: what flowed (or arrived by merit) recently
        # energy
        n_w = torch.zeros(Wn, device=dev).index_add_(0, wi, torch.ones(n, device=dev))
        E[idx] += a.basal / n_w[wi] + pay + got - a.metabolism
        income[:, 0] += a.basal * (n_w > 0).float()
        income.index_add_(0, wi, torch.stack([torch.zeros_like(pay), pay.clamp_min(0), got], 1))
        age[idx] += 1
        dead = idx[(E[idx] <= 0) | (torch.rand(n, device=dev, generator=gr) < a.mortality)]
        if len(dead):
            rec_ = torch.stack([earned[dead] / lived[dead].clamp_min(1), kids[dead]], 1)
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
                go = tgt != node[mi]
                mi, tgt = mi[go], tgt[go]
                o_ = torch.randperm(len(mi), device=dev, generator=gr)  # who asks first, at random
                mi, tgt = mi[o_], tgt[o_]
                room = place(wid[mi] * NODES + tgt, occ, a.node_cap)  # against the occupancy as it fills
                occ.index_add_(0, wid[mi[room]] * NODES + node[mi[room]], -torch.ones(int(room.sum()), device=dev))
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
                # room: the parent's neuron, else its neighbours in a random order; no room, no birth (§15.3)
                occ = torch.zeros(Wn * NODES, device=dev).index_add_(0, wid[idx] * NODES + node[idx],
                                                                     torch.ones(len(idx), device=dev))
                o_ = torch.randperm(len(ready), device=dev, generator=gr)
                ready, rw, rank = ready[o_], rw[o_], rank[o_]
                cands = torch.cat([node[ready][:, None], nbr[node[ready]].gather(
                    1, torch.rand(len(ready), KN, device=dev, generator=gr).argsort(1))], 1)
                nd_new = torch.full((len(ready),), -1, dtype=torch.long, device=dev)
                for c_ in range(cands.shape[1]):
                    pend = (nd_new < 0).nonzero().squeeze(1)
                    if len(pend) == 0:
                        break
                    okp = place(rw[pend] * NODES + cands[pend, c_], occ, a.node_cap)
                    nd_new[pend[okp]] = cands[pend[okp], c_]
                placed = nd_new >= 0
                ready, rw, rank, nd_new = ready[placed], rw[placed], rank[placed], nd_new[placed]
                # the free slots of each world, taken in order by its placed births
                rw_o = torch.argsort(rw, stable=True)
                ready, rw, nd_new = ready[rw_o], rw[rw_o], nd_new[rw_o]
                rank = torch.arange(len(ready), device=dev) - torch.searchsorted(rw, rw)
                slots = free[first_free[rw] + rank]
                # a local mate of the same world and species, else a clone (§15.5)
                is_ready = torch.zeros(T, dtype=torch.bool, device=dev)
                is_ready[idx[E[idx] > a.threshold]] = True
                mate, _ = local_mates(ready, node, wid, spc, is_ready, nbr, NODES, a.node_cap, gr)
                # Baldwin's children inherit the codes their parents were born with; Darwin's and Lamarck's the
                # parents' codes as they are (for Darwin the same: it never learns)
                bald = (learn_w[wid[ready]] == 1)[:, None]
                cc = torch.where(bald, (code0[ready] + code0[mate]) / 2, (code[ready] + code[mate]) / 2)
                cc = (cc + a.sigma * torch.randn(cc.shape, device=dev, generator=gr)).clamp(-1, 1)
                sp_new = spc[ready].clone()
                newsp = torch.rand(len(ready), device=dev, generator=gr) < a.p_species
                k_new = int(newsp.sum())
                if k_new:  # new species take ids no living individual carries, with new maps
                    ids_ = free_species(spc[alive], k_new, S_MAX)
                    pick_ = newsp.nonzero().squeeze(1)[:len(ids_)]
                    sp_new[pick_] = ids_
                    cc[pick_] = torch.rand(len(pick_), K, device=dev, generator=gr) * 2 - 1
                    W0[ids_] = torch.randn(len(ids_), p_out, p_in, device=dev, generator=gr) / math.sqrt(p_in)
                    U[ids_] = torch.randn(len(ids_), K, p_out, device=dev, generator=gr) / math.sqrt(K)
                    V[ids_] = torch.randn(len(ids_), K, p_in, device=dev, generator=gr) / math.sqrt(p_in)
                    next_species = max(next_species, int(ids_.max()) + 1) if len(ids_) else next_species
                    new_species += len(ids_)
                E[ready] /= 2
                kids[ready] += 1
                alive[slots], node[slots], spc[slots], code[slots] = True, nd_new, sp_new, cc
                E[slots], age[slots], kids[slots], earned[slots], lived[slots] = E[ready], 0., 0., 0., 0.
                merit[slots], merit_net[slots], got_acc[slots] = 0., merit_net[ready], 0.
                code0[slots], gacc[slots], prev_dc[slots], ep_full[slots] = cc, 0., 0., False
                births.index_add_(0, arm_of[rw], torch.ones(len(ready), device=dev))
        # the episode's end (APRENDIZAJE §4): whoever lived all of it moves its code along its gradient
        if any(learns) and (tick + 1) % a.episode == 0:
            upd = (alive & ep_full & (learn_w[wid] > 0)).nonzero().squeeze(1)
            if len(upd):
                dc = a.eta * gacc[upd]
                nrm = dc.norm(dim=1, keepdim=True)
                dc = dc * (a.step_clip / nrm.clamp_min(1e-12)).clamp(max=1.)
                code[upd] = (code[upd] + dc).clamp(-1, 1)
                nz = nrm.squeeze(1) > 0
                pv = prev_dc[upd]
                coh = torch.nn.functional.cosine_similarity(pv, dc, dim=1)
                has_prev = (pv.norm(dim=1) > 0) & nz
                ar_ = arm_of[wid[upd]]
                for i, arm in enumerate(arms):
                    if not learns[i]:
                        continue
                    m_ = ar_ == i
                    lstats[i]["updates"] += int((m_ & nz).sum())
                    lstats[i]["dc_norm"].append(dc[m_ & nz].norm(dim=1).cpu())
                    lstats[i]["dc_raw"].append(nrm.squeeze(1)[m_ & nz].cpu())  # before the clip
                    key = "coh_mixed" if tasks_of(arm) == "mixed" else (
                        "coh_same" if fam_now == fam_prev else "coh_diff")
                    lstats[i][key].append(coh[m_ & has_prev].cpu())
                prev_dc.zero_()
                prev_dc[upd] = dc
            gacc.zero_()
            ep_full.copy_(alive)
        if tick % a.log_every == a.log_every - 1 or tick == a.ticks - 1:
            h = measure(tick + 1)
            history.append(h)
            save_state(tick + 1)
            log(f"  tick {tick + 1} ({time.time() - t0:.0f}s; GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB):" if torch.cuda.is_available() else f"  tick {tick + 1} ({time.time() - t0:.0f}s):")
            for name, x in h["arms"].items():
                log(f"     {name}: n {x['alive']:.0f}, sp {x['species']:.0f}; tables {x['tables'][0]:.1f}/"
                    f"{x['tables'][1]:.1f}, outside {x['outside'][0]:.1f}/{x['outside'][1]:.1f}; cos "
                    + " ".join(f"{k} {v:+.3f}" for k, v in x["cos"].items())
                    + f"; null {x['null_share']:.2f}; varies with q {x['question_share']:.3f}; in top750 {x['in_top750']:.2f}; |w| {x['write_norm']:.2f} "
                    f"(raw {x['raw_norm']:.2f}); a>0 {x['positive_share']:.2f}; max occ {x['max_occupancy']}; "
                    f"species {x['species_per_world']}")
            log(f"     new species so far {new_species}")
            for name, x in h["arms"].items():
                ag = x.get("aggregation")
                if ag:
                    log(f"     aggregation, {name}: index {ag['index']:.2f} (random {ag['index_null']:.2f}); components "
                        f"{ag['components']:.0f} (random {ag['components_null']:.0f}), largest {ag['largest']:.3f} "
                        f"(random {ag['largest_null']:.3f}); assortment {ag['assort']:.3f} (expected "
                        f"{ag['assort_expected']:.3f}); persistence {ag.get('persistence', float('nan')):.2f}; "
                        f"transmitted {ag['transmitted_share']:.3f}; rho(density, pay) {ag['rho_density_pay']:+.3f}")
                    if "returned_share" in ag:
                        log(f"     exchange, {name}: to merit above the median {ag['to_above_median']:.3f}; returned "
                            f"{ag['returned_share']:.3f}; gini of what it got {ag['gini_got']:.3f}; meritless near "
                            f"contributors {ag['meritless_near']:.3f} (elsewhere {ag['meritless_far']:.3f})")
            if any(forms):
                fwin = fstats - fstats_prev
                for i, arm in enumerate(arms):
                    if not forms[i]:
                        continue
                    t_ = fwin[arm_of == i].sum(0)
                    per = (t_[1:] / t_[0].clamp_min(1)).tolist()
                    h["arms"][arm[0]]["form_sample"] = dict(samples=float(t_[0]), per_sample=per)
                    log(f"     exact sample, {arm[0]}: {t_[0]:.0f} world-episodes; per world-episode rescued "
                        f"{per[0]:.2f}, damaged (margin) {per[1]:.2f}, (form) {per[2]:.2f}; G^d used {per[3]:.2f}")
                log(f"     divergence G: {g_stats['new']} computed, {g_stats['used']} used, "
                    f"{g_stats['no_divergence']} changes without a divergence; cache {len(gcache)}")
                fstats_prev = fstats.clone()
            for i, arm in enumerate(arms):
                if not learns[i]:
                    continue
                ls = learning_summary(lstats[i], code, code0, alive & (arm_of[wid] == i))
                h["arms"][arm[0]]["learning"] = ls
                log(f"     learning, {arm[0]}: updates {ls['updates']}, |dc| median {ls['dc_median']:.3f} (before the clip "
                    f"{ls['dc_raw_median']:.3f}, clipped {ls['clipped']:.2f}), "
                    f"coherence mixed {ls['coh_mixed']:+.2f} same {ls['coh_same']:+.2f} other {ls['coh_diff']:+.2f}; "
                    f"|c - c0| living median {ls['drift_median']:.3f}")
                for k_ in ("dc_norm", "dc_raw", "coh_same", "coh_diff", "coh_mixed"):
                    lstats[i][k_] = []
                lstats[i]["updates"] = 0
            if a.verdict == "exact":
                win = tally - tally_prev
                for i, arm in enumerate(arms):
                    if arm[3] not in ("full", "niche", "outside"):
                        continue
                    t_ = win[arm_of == i].mean(0) / max(tick + 1 - tick_prev, 1)
                    h["arms"][arm[0]]["exact_per_tick_window"] = t_[:4].tolist()
                    log(f"     exact, {arm[0]}, ticks {tick_prev + 1}-{tick + 1}: per tick rescued {t_[0]:.2f}, "
                        f"damaged (margin) {t_[1]:.2f}, (form) {t_[2]:.2f}; outside damaged {t_[3]:.2f}")
                tally_prev, tick_prev = tally.clone(), tick + 1
                if g_stats["used"]:
                    log(f"     divergence G: {g_stats['new']} computed, {g_stats['used']} used, "
                        f"{g_stats['no_divergence']} changes without a divergence; cache {len(gcache)}")
    # the end: persistence against contribution, and the final writes for the exact judge
    summary = {}
    idx = alive.nonzero().squeeze(1)  # the living at the end count too (§15.1, 6)
    rec_ = torch.stack([earned[idx] / lived[idx].clamp_min(1), kids[idx]], 1)
    for ar in range(len(arms)):
        records[ar].append(rec_[arm_of[wid[idx]] == ar].cpu())
    for i, arm in enumerate(arms):
        rec = torch.cat(records[i]) if records[i] else torch.zeros(0, 2)
        rec = rec[torch.randperm(len(rec), generator=torch.Generator().manual_seed(0))[:50000]]
        summary[arm[0]] = dict(final=history[-1]["arms"].get(arm[0]) if history else None,
                               births=float(births[i]),
                               rho_contribution_children=spearman(rec[:, 0].tolist(), rec[:, 1].tolist()))
        log(f"  {arm[0]}: births {float(births[i]):.0f}, rho(credit earned per tick, children) "
            f"{summary[arm[0]]['rho_contribution_children']:+.3f}")
    idx = alive.nonzero().squeeze(1)
    if len(idx):
        # the mean write over the reserved questions (for a blind world, its write); and with perceiving arms, each
        # individual's write on its neuron per reserved question, for the judge (COMPOSICION §8)
        _, wv, _, _, _, _, A = reserved_writes(idx, keep=any(sees))
        extra = dict(qwrites=dict(node=node[idx].cpu(), wid=wid[idx].cpu(), A=A.cpu())) if any(sees) else {}
        torch.save(dict(writes=wv.view(Wn, L, H).half().cpu(), arms=[x[0] for x in arms],
                        arm_of=arm_of.cpu(), f=a.f, f_of=f_w.cpu(), layers=f"{lo}:{hi}",
                        host_of=host_j_of, host_meta=host_meta, **extra), out / "writes.pt")
    save_state(a.ticks)
    if need_exact:
        writer.close()
        torch.save(dict(tally=tally.cpu(), arm_of=arm_of.cpu()), out / "tally.pt")
    ret = [dict(arm=k[0], kind=k[1], gap=k[2], net_per_tick=x[0] / max(x[1], 1), ticks=x[1],
                net_first_tick=x[2] / max(x[3], 1), episodes=x[3]) for k, x in sorted(retention.items())]
    for r_ in ret:
        log(f"  retention, {r_['arm']}, {r_['kind']}, gap {r_['gap']}: net per tick {r_['net_per_tick']:+.2f} "
            f"(first tick {r_['net_first_tick']:+.2f}, {r_['episodes']} episodes)")
    json.dump(dict(args=vars(a), arms=[x[0] for x in arms], history=history, summary=summary, retention=ret),
              open(out / "ps1.json", "w"), indent=1)
    log(f"written {out / 'ps1.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
