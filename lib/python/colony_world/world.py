"""colony@1: a world without its host, on the host's graph (SPEC-MUNDO-COLONIAS §4-§6).

The population of parasite_world - generated operators, keyed randomness, births, crossings and deaths with masks of
fixed size - lives here on a resource that enters through two alternating sources, is eaten into a bounded store and
can be given to a neighbouring node at a loss. Nothing rewards a shape. Every sum that feeds the dynamics is taken in
fixed point, so a life repeats itself bit for bit and copies of one world are the same lives (SPEC-ECOSISTEMA-PARASITOS
§17.15).
"""
import hashlib
import math
from dataclasses import dataclass, fields

import torch

from parasite_world.genome import CODE, Generator
from parasite_world.world import S_EPS, S_MOVE, S_WILL, Physics, World

# what an individual perceives and does (§5.2, §5.3)
PERCEPTS = ("one", "stock", "stock_change", "neighbour_stock", "signal0", "signal1", "energy", "age", "depth",
            "neighbour_energy", "crowd", "given", "received", "source_node", "mem0", "mem1", "mem2", "mem3",
            "read0", "read1", "read2", "read3", "presence",
            "others", "others_energy", "others_kin", "others_rise")
ACTIONS = ("move", "give", "emit0", "emit1", "reproduce", "cross", "to_stock", "to_energy", "to_signal",
           "mem0", "mem1", "mem2", "mem3", "move_stock", "move_signal0", "move_signal1",
           "publish", "say0", "say1", "say2", "say3", "move_others")
P_C, OUT_C = len(PERCEPTS), len(ACTIONS)
# the network as it was before the presence field (§17.8): its bases are drawn as they were, and the presence's inputs
# and output are drawn apart and appended, so that every earlier life rebuilds exactly
P_BASE, OUT_BASE = PERCEPTS.index("presence") + 1, ACTIONS.index("say3") + 1
OTHERS0 = PERCEPTS.index("others")  # the presence's four percepts
MOVE_OTHERS = ACTIONS.index("move_others")
PUBLISH = ACTIONS.index("publish")
# each world's channel (§14.5): its own shared state, publishing without reading, reading another world's, or none
CHANNELS = ("shared", "silent", "shuffled", "off", "local")
assert ACTIONS.index("reproduce") == 4 and ACTIONS.index("cross") == 5  # what World._reproduce reads
S_TRANSFER = 101
S_HAZARD = 102
S_ROLE = 103
# the reference roles of the network's calibration (SPEC-COLONIA-EN-RED §8, RN0), per individual and inherited by its
# children: an operator's instrument, as World.policy is; 0 the world's policy (or the network) decides
(ROLE_BASE, ROLE_RELAY, ROLE_RELAY_SIGNAL, ROLE_RELAY_ENERGY, ROLE_BASE_EMIT, ROLE_SHUTTLE, ROLE_MIGRANT,
 ROLE_DIFFUSE) = range(7, 15)
ROLES = {ROLE_BASE: "base", ROLE_RELAY: "relay (route)", ROLE_RELAY_SIGNAL: "relay (towards signal 0)",
         ROLE_RELAY_ENERGY: "relay (towards energy)", ROLE_BASE_EMIT: "base, emitting", ROLE_SHUTTLE: "shuttle",
         ROLE_MIGRANT: "migrant", ROLE_DIFFUSE: "diffusing on a network"}
# where energy came from (SPEC-COLONIA-EN-RED §5), per class: basal, initial reserves, bootstrap injections, and the
# peripheral one by where it is and how it got there - outside the basal region by its relay depth (0-3+: consecutive
# gifts by residents towards the base since it was eaten or carried), inside it by how it crossed (in a body, or by a
# gift at that relay depth)
O_BASAL, O_INIT, O_BOOT, O_OUT, O_BODY, O_GIFT = 0, 1, 2, 3, 7, 8
NCLS, DEPTHS = 12, 4
CATEGORIES = ("basal", "initial", "bootstrap", "peripheral")
FX = 2. ** 32


@dataclass
class ColonyPhysics(Physics):
    """The parasite world's physics with the colony world's own defaults and parameters."""
    capacity: int = 4096
    initial: int = 256
    minimum: int = 0
    node_cap: int = 4
    species: int = 4
    energy0: float = 1.0
    metabolism: float = 1e-3
    move_cost: float = 2e-3
    signal_cost: float = 1e-4
    publish_cost: float = 1e-4
    rep_threshold: float = 1.5
    cross_threshold: float = 1.2
    age_max: int = 100000
    trace_decay: float = 0.998
    repopulation: str = "none"
    # the sources (§4.3): each is on for `period` ticks while the other is off; `flux` enters per tick and world
    # through the one that is on, spread over its nodes
    period: int = 2000
    flux: float = 0.5
    source_layer: int = 2
    separation: int = 6
    source_radius: int = 1
    resource_decay: float = 1e-3
    # eating and storing (§5.2)
    uptake: float = 0.02
    uptake_efficiency: float = 0.9
    storage: float = 2.0
    # giving (§5.2): the fraction lost on the way
    transfer_loss: float = 0.1
    # learning in life: every learn_every ticks the code moves along its exploration, by the energy it gained (0: none)
    learn_every: int = 500
    # the spread of a random population's decisions (§14.6): each output of the generated network scaled so that, over
    # random genomes, its logits have this standard deviation - some never take a decision, some always, most in
    # between - whatever action it is (0: the generator as it comes)
    output_spread: float = 4.0
    # what decides an output (§16.2): "shared" - the world's base network plus the code's modulation (every genome of a
    # species shares the base's preferences: founders that avoid food); "code" - the code alone, the base's output
    # layer zero, so that over codes drawn around zero every output has mean zero, whatever the species or the input
    output_base: str = "shared"
    # the seasons' contrast (§14.6): the source that is on gets flux (1 + contrast) / 2 and the one that is off
    # flux (1 - contrast) / 2; the total supplied stays flux. 1: the off source gets nothing (§4.3)
    contrast: float = 1.0
    # what one put back by the bootstrap starts with, as a share of the store (§14.7): below the reproduction threshold,
    # so that it must eat before it reproduces (a full store would select reproducing on arrival, not eating)
    bootstrap_energy: float = 0.5
    # how the channel's credit travels (§14.8): it loses transfer_loss per hop from reader to writer, raised to this
    # power - 0 pays across the habitat without loss (§14.5), 1 loses what a gift passed hand to hand would; needs a
    # habitat (the hops between its nodes are one table)
    credit_loss: float = 0.0
    # the stock_change percept is the stock against its average over about this many ticks (§14.9): against the tick
    # before (1) a source switching off is a change of a few thousandths, invisible to the network
    stock_memory: float = 100.0
    # how one decides to move (§14.9): "gate" - whether to move (output move) apart from where (stock and signals of the
    # neighbours); "place" - one choice among its own node and the neighbours by the same features (the stock, the
    # signals there), its own node favoured by minus the output move, the neighbours by their share of conductance
    move_choice: str = "gate"
    # the habitat (§14.6): the sources and the corridor between them, the ways from one to the other at most
    # habitat_margin hops longer than the shortest; the rest of the graph is outside the world (-1: the whole graph)
    habitat_margin: int = 2
    # how far from the way between the sources the habitat reaches (§17.10): every node within this many moves of a
    # node of the way, with a way out to source A and back (-1: source_radius, as before)
    habitat_width: int = -1
    # what others nearby do to one (§17): the physics in which being near others has consequences. "Company" is how
    # many others live on one's node or on the nodes next to it (at most company_cap count). 0 turns each off.
    # - company_relief: metabolism divided by 1 + company_relief x company (shared warmth, less exposure)
    # - hazard: each tick a predator strikes each node's surroundings with this probability and takes one of those
    #   there: one's own risk is hazard / (1 + company) (dilution; nothing is paid, one is taken)
    # - coop_uptake: eating is handling - with k others on one's node one eats at (1 + coop_uptake k) / (1 +
    #   coop_uptake (node_cap - 1)) of uptake (a full node eats as before; alone, slower)
    company_relief: float = 0.0
    hazard: float = 0.0
    coop_uptake: float = 0.0
    company_cap: int = 6
    # drafting (§18.2): what a move costs is divided by 1 + draft x the others who make the same move (from the same
    # node along the same edge) in the same tick - travelling together is cheaper, as birds and fish in each other's
    # wake; waiting together is not. 0: none
    draft: float = 0.0
    # where the food is (§17.2): 0 - the two sources alternating (§4.3); P >= 2 - P patches along the way from A's seed
    # to B's, evenly spaced, both ends included (A and B are the first and the last), and each period the patch that is
    # on is drawn (keyed by the seed and the period, so a life repeats): where the food will be is unknown beforehand
    patches: int = 0
    # how the signals are sensed when choosing where to go (§17.3): 0 - as they are; f > 0 - their logarithm, log(field
    # + f) (Weber's law, as chemotaxis senses: ratios, not amounts). On a graph of fan-out 8 the field falls ~20x a hop
    # whatever its decay, so read as it is a signal is felt one hop away; read as a ratio, as far as it is above f
    signal_log: float = 0.0
    # sensory adaptation (§17.4): 0 - every percept enters the network as it is; a > 0 - each percept but the constant
    # one enters standardised by its world's running mean and spread over the living (an average over about 1 / a
    # ticks, faster at first), clipped to +-3 (Laughlin's infomax: a sense spends its range on what it actually
    # meets). Without it the signals (spread ~4, unbounded) saturate the hidden layer and the food (~0.05-0.3) is lost
    adapt: float = 0.0
    # what an adapted percept is multiplied by (§17.4): 1 - unit spread, clipped to +-3; 0.5 - the spread the outputs
    # were calibrated with (spread_outputs draws percepts uniform in [-1, 1], spread 0.58)
    adapt_gain: float = 1.0
    # the presence field (§17.8), physics: every living individual leaves, without deciding and without cost, a
    # footprint - (1, its energy / store, two values of kinship: a fixed projection of its genome) - that reaches every
    # node within presence_radius hops (either way) attenuated as exp(-hops / presence_range). One perceives the field
    # less its own footprint: how many others are around, their mean energy, how much they are like one, and how much
    # more of them there is towards one's best neighbour; and choosing where to go, log(others + 1e-3) at each place,
    # weighted by the output move_others. presence_range 0: no field; presence (per world) 0: the world does not
    # perceive it
    presence_range: float = 0.0
    presence_radius: int = 4
    presence: float = 0.0
    # how many of the presence's percepts enter the network (§17.9), per world: 4 - all; 1 - only `others`; 0 - none
    # (the field acts only through move_others, choosing where to go)
    presence_senses: float = 4.0
    # what move_others follows (§17.11), per world: log((1 - f) others + f their energy + 1e-3) at each place - with
    # f = 1 the others weighed by their energy over the store: who is filling up (has found food) pulls more than
    # who is emptying (stays where the food is gone)
    presence_fed: float = 0.0
    # how much the presence cue weighs in choosing where to go (§18.4), per world: 1 as always; 0 the cue is perceived
    # (presence_senses) but does not enter the choice - to tell the direction from the density
    presence_move: float = 1.0
    # the footprint's second value (§17.12): "energy" - one's energy over the store (a level: it stays high for hundreds
    # of ticks after the food is gone); "eating" - what one ate in the last tick over the most one can eat (news: it
    # falls to 0 the tick the food is gone and is full where it is found)
    presence_mark: str = "energy"
    # the local channel (§17.13, channel "local"): the shared state as physics - every living one leaves, without
    # deciding and without cost, its write keys (from its genome) times what it said last tick (its say outputs) on
    # its node; that reaches every node within local_radius hops attenuated as exp(-hops / local_range); each reads,
    # with its own read keys, what reaches its node less its own: its own projection of the shared state, occluded
    # beyond its reach (read0-3 and presence, the channel's percepts)
    local_range: float = 1.5
    local_radius: int = 3
    # the network looped (§17.14): the hidden layer passes `loops` times over itself, h <- tanh((z + L h) s), z what
    # the percepts and the code give and L a matrix of the world's (weights tied across passes: depth without more
    # genome); 1 - the network as always
    loops: int = 1
    # the base (SPEC-COLONIA-EN-RED §4.1), per world: patch 0 (one end of the way) always gets this fraction of the
    # flux, and the rest is shared as before (the draw among all the patches, the base included, unchanged). 0: the
    # patches as they were, exactly
    basal_flux: float = 0.0
    # the dissipation law (SPEC-COLONIA-EN-RED §16), per world. Energy is free (a node's stock), a body's reserve, or
    # embodied in its structure (`structure`, m0, the same for every body); every process degrades a share of what it
    # handles into heat, by its kind and never by who does it:
    # - keeping a body costs metabolism x (m0 + E) x [relief_floor + (1 - relief_floor) s] a tick, s = 1 / (1 +
    #   company_relief company) the share of its surface exposed: contact shelters the surface, not the inside;
    # - moving a hop costs transfer_loss x (m0 + E): the same share a gift loses a hop;
    # - a child is built at build_efficiency: of what its parents hand over, m0 / build_efficiency makes its
    #   structure (m0 of it stays in it, the rest is heat) and the rest is its reserve;
    # - a body that dies goes back to its node's stock, structure and reserve (a debt paid from the structure).
    # structure 0: none of it (the physics as it was). relief_floor alone: only the floor, on the physics as it was
    relief_floor: float = 0.0
    structure: float = 0.0
    build_efficiency: float = 0.9


COLONY = tuple(f.name for f in fields(ColonyPhysics) if f.name not in {g.name for g in fields(Physics)})
COLONY_PER_WORLD = ("flux", "resource_decay", "uptake", "uptake_efficiency", "storage", "transfer_loss", "contrast",
                    "credit_loss", "company_relief", "hazard", "coop_uptake", "signal_log", "adapt", "presence",
                    "presence_senses", "presence_fed", "draft", "presence_move", "basal_flux",
                    "relief_floor", "structure", "build_efficiency")
COLONY_STRUCTURAL = tuple(n for n in COLONY if n not in COLONY_PER_WORLD)


def loop_matrix(gen, seed):
    """The world's matrix of the looped network (§17.14), drawn apart from the bases: hidden by hidden, at the scale
    of a layer."""
    from parasite_world.genome import HIDDEN
    g = torch.Generator().manual_seed(seed + 0x100B)
    return (torch.randn(HIDDEN, HIDDEN, generator=g) / math.sqrt(HIDDEN)).to(gen.W1.device)


def looped_forward(gen, L, loops, x, species, code):
    """genome.Generator.forward with the hidden layer passed `loops` times over itself (§17.14)."""
    from parasite_world.genome import K1, HIDDEN, signed_scale
    x = x * signed_scale(species, 1, gen.p)
    z = x @ gen.W1.T + ((x @ gen.V1.T) * code[:, :K1]) @ gen.U1.T
    s2 = signed_scale(species, 2, HIDDEN)
    h = torch.tanh(z * s2)
    for _ in range(loops - 1):
        h = torch.tanh((z + h @ L.T) * s2)
    out = h @ gen.W2.T + ((h @ gen.V2.T) * code[:, K1:]) @ gen.U2.T
    return out * signed_scale(species, 3, gen.out)


def extend_generator(gen, seed, p, out):
    """Appends inputs and outputs to a generator drawn with fewer (§17.8): the new columns of W1 and V1 and rows of W2
    and U2 come from a stream of their own, at the same scale, so that the old ones stay as they were."""
    from parasite_world.genome import HIDDEN, K1, K2
    g = torch.Generator().manual_seed(seed + 0x5E5E)
    dev = gen.W1.device
    dp, do = p - gen.p, out - gen.out
    r = lambda *shape, fan: (torch.randn(*shape, generator=g) / math.sqrt(fan)).to(dev)
    if dp > 0:
        gen.W1 = torch.cat([gen.W1, r(HIDDEN, dp, fan=gen.p)], 1)
        gen.V1 = torch.cat([gen.V1, r(K1, dp, fan=gen.p)], 1)
    if do > 0:
        gen.W2 = torch.cat([gen.W2, r(do, HIDDEN, fan=HIDDEN)], 0)
        gen.U2 = torch.cat([gen.U2, r(do, K2, fan=K2)], 0)
    gen.p, gen.out = p, out


def spread_outputs(gen, target, seed, pool, code0, n=4096, constant_one=False, drawn=None, forward=None):
    """Scales each output of a generated network so that over random genomes (perceptions in [-1, 1], species from
    the pool, codes as the newcomers' are drawn) its logit has standard deviation `target` (§14.6). A random
    population then covers every decision's range, without preferring any direction."""
    g = torch.Generator().manual_seed(seed + 99)
    dev = gen.W2.device
    x = (torch.rand(n, drawn or gen.p, generator=g) * 2 - 1).to(dev)
    if x.shape[1] < gen.p:  # inputs added later (§17.8) are drawn as 0: the old outputs scale as they did
        x = torch.cat([x, torch.zeros(n, gen.p - x.shape[1], device=dev)], 1)
    if constant_one:  # the first perception is always 1 (PERCEPTS[0]): drawn as it is (§16.2)
        x[:, 0] = 1.
    species = pool[torch.randint(len(pool), (n,), generator=g).to(pool.device)]
    code = (torch.randn(n, CODE, generator=g) * code0).clamp(-1, 1).to(dev)
    k = target / (forward or gen.forward)(x, species, code).std(0).clamp_min(1e-6)
    gen.W2 *= k[:, None]
    gen.U2 *= k[:, None]


def distances(substrate, start):
    """Hops from `start` along the graph's edges (an individual's moves), -1 where it cannot reach."""
    G = substrate.nodes
    dist = torch.full((G,), -1, dtype=torch.long, device=substrate.nbr.device)
    dist[start] = 0
    frontier = torch.tensor([start], device=dist.device)
    d = 0
    while frontier.numel():
        d += 1
        nxt = substrate.nbr[frontier][substrate.valid[frontier]].unique()
        nxt = nxt[dist[nxt] < 0]
        dist[nxt] = d
        frontier = nxt
    return dist


def distances_to(substrate, target):
    """Hops from every node to `target` (a node, or a mask of nodes: to the nearest) along the graph's edges (the graph
    is directed), -1 where it cannot reach."""
    G = substrate.nodes
    dist = torch.full((G,), -1, dtype=torch.long, device=substrate.nbr.device)
    dist[target] = 0
    reached = dist >= 0
    d = 0
    while True:
        d += 1
        nxt = (substrate.valid & reached[substrate.nbr]).any(1) & (dist < 0)
        if not bool(nxt.any()):
            return dist
        dist[nxt] = d
        reached = dist >= 0


def corridor(substrate, geometry, margin):
    """(G,): the nodes on a way from one source's seed to the other's at most `margin` hops longer than the shortest,
    either way (the graph is directed)."""
    a, b = geometry["seed_a"], geometry["seed_b"]
    from_a, to_b = distances(substrate, a), distances_to(substrate, b)
    from_b, to_a = distances(substrate, b), distances_to(substrate, a)
    there = (from_a >= 0) & (to_b >= 0) & (from_a + to_b <= geometry["hops_a_to_b"] + margin)
    back = (from_b >= 0) & (to_a >= 0) & (from_b + to_a <= geometry["hops_b_to_a"] + margin)
    return there | back


def habitat_hops(substrate, habitat):
    """(H, H) hops from each habitat node to each other moving inside the habitat, -1 where it cannot reach; in the
    order of habitat.nonzero()."""
    nodes = habitat.nonzero().squeeze(1)
    H = nodes.numel()
    idx = torch.full((substrate.nodes,), -1, dtype=torch.long, device=nodes.device)
    idx[nodes] = torch.arange(H, device=nodes.device)
    nb = idx[substrate.nbr[nodes]]
    ok = substrate.valid[nodes] & (nb >= 0)
    adj = torch.zeros(H, H, dtype=torch.bool, device=nodes.device)
    adj[torch.arange(H, device=nodes.device)[:, None].expand_as(nb)[ok], nb[ok]] = True
    hops = torch.full((H, H), -1, dtype=torch.long, device=nodes.device)
    hops.fill_diagonal_(0)
    reached = hops >= 0
    d = 0
    while True:
        d += 1
        nxt = (reached.float() @ adj.float() > 0) & ~reached
        if not bool(nxt.any()):
            return hops
        hops[nxt] = d
        reached |= nxt


def exits(substrate, start, goal):
    """(G,): for each node of `start` (a mask), the nodes of one shortest way from it to the nearest node of `goal` (a
    mask) - so that from every node of a source there is a way to the other, and no more than one."""
    G = substrate.nodes
    out = torch.zeros(G, dtype=torch.bool, device=goal.device)
    for s in start.nonzero().squeeze(1).tolist():
        parent = torch.full((G,), -1, dtype=torch.long, device=goal.device)
        parent[s] = s
        frontier = torch.tensor([s], device=goal.device)
        end = s if bool(goal[s]) else -1
        while end < 0 and frontier.numel():
            nb = substrate.nbr[frontier]
            ok = substrate.valid[frontier] & (parent[nb] < 0)
            src, dst = frontier[:, None].expand_as(nb)[ok], nb[ok]
            order = torch.argsort(dst, stable=True)  # one parent per newly reached node, the first by order
            dst, src = dst[order], src[order]
            first = torch.cat([torch.ones(1, dtype=torch.bool, device=dst.device), dst[1:] != dst[:-1]])
            parent[dst[first]] = src[first]
            frontier = dst[first]
            hit = frontier[goal[frontier]]
            if hit.numel():
                end = int(hit.min())
        while end >= 0 and end != s:
            out[end] = True
            end = int(parent[end])
        out[s] = True
    return out


def ball(substrate, node, radius):
    """(G,): the nodes within `radius` moves of `node`."""
    d = distances(substrate, node)
    return (d >= 0) & (d <= radius)


def layout(substrate, physics, seed):
    """On the whole graph: the sources (regions), a shortest way from A's seed to B's, and the habitat (§14.6, §14.9) -
    the sources, the corridor between their seeds, and a way out of every node of every source to the other for each
    place B can stand along that way (without them most of a source's nodes are dead ends); all of it with
    habitat_margin < 0."""
    from .calibrate import shortest_path
    src_a, src_b, geometry = regions(substrate, physics, seed)
    path = shortest_path(substrate, geometry["seed_a"], geometry["seed_b"])
    if physics.habitat_margin < 0:
        return src_a, src_b, geometry, path, torch.ones_like(src_a)
    habitat = corridor(substrate, geometry, physics.habitat_margin) | src_a | src_b
    width = physics.source_radius if physics.habitat_width < 0 else physics.habitat_width
    for k, n in enumerate(path):
        around = ball(substrate, n, width)
        habitat |= around
        if k and not bool((around & src_a).any()):
            habitat |= exits(substrate, src_a, around) | exits(substrate, around, src_a)
    return src_a, src_b, geometry, path, habitat


def restrict(substrate, mask):
    """The graph of the nodes in `mask` alone (§14.10): local indices in the order of mask.nonzero(), an edge leaving
    the mask invalid (as the habitat made it), the conductances, layers and depths kept. Returns it and the local nodes'
    indices in the whole graph."""
    index = mask.nonzero().squeeze(1)
    H = index.numel()
    local = torch.full((substrate.nodes,), -1, dtype=torch.long, device=index.device)
    local[index] = torch.arange(H, device=index.device)
    nb = local[substrate.nbr[index]]
    valid = substrate.valid[index] & (nb >= 0)
    sub = type(substrate).__new__(type(substrate))
    sub.layers, sub.H, sub.L, sub.k = substrate.layers, substrate.H, substrate.L, substrate.k
    sub.nodes = H
    sub.valid = valid
    sub.nbr = torch.where(valid, nb, torch.arange(H, device=index.device)[:, None])
    sub.w = substrate.w[index] * valid
    sub.layer_of, sub.depth = substrate.layer_of[index], substrate.depth[index]
    digest = hashlib.sha256(substrate.hash.encode())
    digest.update(index.cpu().numpy().tobytes())
    sub.hash = digest.hexdigest()
    return sub, index


def regions(substrate, physics, seed):
    """The two sources (§4.1, §4.3): A around a node of `source_layer`, B around a node `separation` hops from it,
    each the nodes within `source_radius` hops of its seed. Chosen by the seed; returns (A, B, geometry)."""
    g = torch.Generator().manual_seed(seed + 77)
    H, layer = substrate.H, physics.source_layer
    if not 0 <= layer < substrate.L:
        raise ValueError("source_layer outside the substrate")
    a = layer * H + int(torch.randint(H, (1,), generator=g))
    from_a = distances(substrate, a)
    src_a = (from_a >= 0) & (from_a <= physics.source_radius)
    at = (from_a == physics.separation).nonzero().squeeze(1).cpu()
    # the graph is directed: B is `separation` hops from A, at least as many back, and the two sources are apart
    for c in at[torch.randperm(at.numel(), generator=g)][:200].tolist():
        from_b = distances(substrate, c)
        src_b = (from_b >= 0) & (from_b <= physics.source_radius)
        if int(from_b[a]) >= physics.separation and not bool((src_a & src_b).any()):
            b = c
            break
    else:
        raise ValueError(f"no node {physics.separation} hops from the source's seed, both ways, with apart sources")
    back = int(from_b[a])
    geometry = dict(seed_a=a, seed_b=b, nodes_a=int(src_a.sum()), nodes_b=int(src_b.sum()),
                    hops_a_to_b=physics.separation, hops_b_to_a=back, layer_a=a // H, layer_b=b // H)
    return src_a, src_b, geometry


class ColonyWorld(World):
    """B worlds of the colony physics on one substrate, without its host."""

    # what copy_worlds copies (§9's continuations are copies): what a colony world lives on
    SLOT_STATE = ("alive", "node", "age", "energy", "eta", "explore", "species", "code", "code_birth", "ztrace", "mem",
                  "read", "presence", "gate", "last_a", "elig", "base_r", "a", "uid", "parent", "lineage", "born",
                  "out", "eps", "given", "received", "e_mark", "repro_given", "qbuf", "wbuf", "wbuf_prev", "wuid",
                  "wuid_prev", "ate", "credited", "given_total", "role", "loaded", "anchor", "anchor_t", "orig",
                  "ate_total", "recv_total", "relay_t", "orig_S")
    WORLD_STATE = ("R", "R_prev", "shared_s", "shared_w", "p_mu", "p_m2", "p_k", "orig_R", "relay_tR", "conduct")
    # the host's buffers a world without host never uses: freed (they are ~9 MB a world)
    UNUSED = ("mu", "var", "norm", "prev", "raw", "delta", "applied", "delta_fx", "deposit_fx", "x_pre", "cov",
              "contrib", "price", "after", "price_fx", "w_read", "w_start", "twin_occupancy", "occupancy", "scale",
              "acc_s", "acc_w")

    def __init__(self, substrate, physics, seed, device, arms=None, worlds=None, kernels=None, channels="shared"):
        phs = list(physics) if isinstance(physics, (list, tuple)) else None
        B = len(phs) if phs else (len(arms) if arms else (worlds or 1))
        phs = phs or [physics] * B
        arms = arms or ["verdict"] * B
        for name in COLONY_STRUCTURAL:
            if any(getattr(p, name) != getattr(phs[0], name) for p in phs):
                raise ValueError(f"{name} is shared by every world of a batch")
        # the layout on the whole graph; the world lives on the habitat's own graph, in its local indices (§14.10)
        src_a, src_b, geometry, path, habitat = layout(substrate, phs[0], seed)
        self.full = substrate
        if phs[0].habitat_margin >= 0:
            substrate, self.full_index = restrict(substrate, habitat)
        else:
            self.full_index = torch.arange(substrate.nodes, device=substrate.nbr.device)
        self.local_of = torch.full((self.full.nodes,), -1, dtype=torch.long, device=self.full_index.device)
        self.local_of[self.full_index] = torch.arange(self.full_index.numel(), device=self.full_index.device)
        super().__init__(substrate, phs, arms, seed, device, fused=False, payoff="host", modes="delayed")
        ph = self.ph
        M, G = self.M, self.G
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, device=device, dtype=dtype)
        for name in self.UNUSED:
            setattr(self, name, torch.empty(0, device=device))
        self.gen = Generator(seed, device, p=P_BASE, out=OUT_BASE)
        extend_generator(self.gen, seed, P_C, OUT_C)
        self.loop_L = loop_matrix(self.gen, seed) if ph.loops > 1 else None
        if ph.output_base == "code":
            self.gen.W2.zero_()
        elif ph.output_base != "shared":
            raise ValueError("output_base: shared or code")
        if ph.output_spread > 0:
            spread_outputs(self.gen, ph.output_spread, seed, self.species_pool, ph.code0,
                           constant_one=ph.output_base == "code", drawn=P_BASE, forward=self.forward)
        self.bases = None
        self.out = z(M, OUT_C)
        self.cw = {n: torch.tensor([float(getattr(p, n)) for p in phs], device=device) for n in COLONY_PER_WORLD}
        self._colony_slot = {}
        fi = self.full_index
        self.src_a, self.src_b = src_a[fi].to(device), src_b[fi].to(device)
        self.source_node = self.src_a | self.src_b  # (G,): a node of either source
        # the seeds in local indices (and in the whole graph's); where B can stand, along a shortest way from A (§14.9)
        self.geometry = geometry | dict(seed_a=int(self.local_of[geometry["seed_a"]]),
                                        seed_b=int(self.local_of[geometry["seed_b"]]),
                                        seed_a_full=geometry["seed_a"], seed_b_full=geometry["seed_b"])
        self.path_full = path
        self.path_ab = [int(self.local_of[n]) for n in path]
        self.habitat = torch.ones(G, dtype=torch.bool, device=device)  # the world is its habitat
        self.geometry["habitat_nodes"] = G
        self.hnodes = self.habitat.nonzero().squeeze(1)
        H = self.hnodes.numel()
        self.hidx = torch.full((G,), -1, dtype=torch.long, device=device)
        self.hidx[self.hnodes] = torch.arange(H, device=device)
        # the credit's way (§14.8): hops between the habitat's nodes, moving inside it, and what arrives of a unit sent
        self.lossy_credit = any(p.credit_loss > 0 for p in phs)
        self.signal_log = any(p.signal_log > 0 for p in phs)
        self.adapting = any(p.adapt > 0 for p in phs)
        self.drafting = any(p.draft > 0 for p in phs)
        self.company_physics = any(p.company_relief > 0 or p.hazard > 0 or p.coop_uptake > 0 for p in phs)
        if self.lossy_credit:
            if ph.habitat_margin < 0:
                raise ValueError("a credit that loses by distance needs a habitat")
            hops = habitat_hops(substrate, self.habitat)
            keep = torch.tensor([(1 - p.transfer_loss) ** p.credit_loss for p in phs], device=device,
                                dtype=torch.float64)
            # the hops, and the log of what one hop keeps, per world (fused.carry and the reference)
            self.credit_hops = hops.to(torch.int32).contiguous()
            self.credit_keep = keep
            self.credit_logkeep = keep.log().float()
        self.inject_a = self.src_a.float() / self.src_a.sum()
        self.inject_b = self.src_b.float() / self.src_b.sum()
        self.patch_inject = None
        if ph.patches:
            self._patches(ph.patches, seed)
        self.R, self.R_prev = z(self.B, G), z(self.B, G)
        # sensory adaptation (§17.4): per world, the running mean and second moment of each percept, and how many
        # times they were taken
        self.p_mu, self.p_m2, self.p_k = z(self.B, 32), torch.ones(self.B, 32, device=device), z(self.B)
        self.emean = z(self.B * G)
        self.count = z(self.B * G, dtype=torch.long)  # the living at each node, as they perceive it
        self.source_i8 = self.source_node.to(torch.int8)
        self.learn_i8 = self.learn.to(torch.int8)
        # on CUDA, the tick's kernels (colony_world.fused and the parasite world's population kernels)
        if kernels is None:
            kernels = self.philox
        self.kernels = bool(kernels)
        # the operator's instrument for the calibration (§7): slots that act by fixed tables instead of their network
        self.scripted = z(M, dtype=torch.bool)
        self.script_moves, self.script_gives = z(M, dtype=torch.bool), z(M, dtype=torch.bool)
        self.script_give = z(M)
        self.script_depart = z(M, dtype=torch.long)
        self.script_move_to = torch.full((2, G), -1, device=device, dtype=torch.long)
        self.script_give_to = torch.full((2, G), -1, device=device, dtype=torch.long)
        # the shared state (§14.5): each world's channel, what each one attended and published, who published it
        channels = [channels] * self.B if isinstance(channels, str) else list(channels)
        if len(channels) != self.B or any(c not in CHANNELS for c in channels):
            raise ValueError(f"channels: one of {CHANNELS} per world")
        if "shuffled" in channels and self.B < 2:
            raise ValueError("a shuffled channel reads another world's state: at least two worlds")
        self.channels = channels
        self.source = torch.tensor([b if c == "shared" else (b + 1) % self.B if c == "shuffled" else -1
                                    for b, c in enumerate(channels)], device=device)
        self.writes = torch.tensor([c not in ("off", "local") for c in channels], device=device) & self.social
        self.local = torch.tensor([c == "local" for c in channels], device=device)
        self.local_i8 = self.local.to(torch.int8)
        self.local_on = bool(self.local.any())
        self.local_s, self.local_w = z(M, 32, 4), z(M, 32)
        if self.local_on:
            self.local_K, self.local_att = self._attenuation(ph.local_range, ph.local_radius)
        self.writes_i8 = self.writes.to(torch.int8)
        # an operator's intervention on the credit (CO4, §14.8), per world: 0 pays every writer, 1 none at the source
        # that is off, 2 none elsewhere (its control); the readers pay only for the writers that are paid
        self.credit_block = torch.zeros(self.B, dtype=torch.long, device=device)
        # the social control of CG3 (§9, §16.4), per world: at every tick the signals are moved among comparable nodes
        # - within source A, within source B, within the rest - by one of `SHUFFLES` permutations fixed beforehand,
        # chosen by the clock; the food and everything else as it was (shuffle_signals sets it up)
        self.signal_shuffle = torch.zeros(self.B, dtype=torch.bool, device=device)
        self.signal_perm = None
        # the blind control (§17.6), per world: what one perceives of others directly - how many live on its node
        # (crowd) and the energy of those next to it (neighbour_energy) - is replaced by its world's running mean (0
        # without adaptation); with constant signals, nothing tells one where the others are
        self.blind = torch.zeros(self.B, dtype=torch.bool, device=device)
        # the reference policy (§18.1), the operator's instrument as the calibration's tables are (§7), per world: 0 the
        # network decides; otherwise a rule sets the same outputs from the same percepts (POLICIES)
        self.policy = torch.zeros(self.B, dtype=torch.long, device=device)
        # the presence field (§17.8): per slot, the four percepts and log(others) at each place one could go (its
        # neighbours, then its own node)
        self.pres = z(M, 4)
        self.pres_cand = z(M, self.g.nbr.shape[1] + 1)
        self.presence_on = ph.presence_range > 0
        if self.presence_on:
            self._presence_kernel(seed)
        self.signal_constant = False
        self.qbuf, self.wbuf, self.wbuf_prev = z(M, 32), z(M, 32), z(M, 32)
        self.wuid, self.wuid_prev = z(M, dtype=torch.long), z(M, dtype=torch.long)
        self.ate, self.credited = z(M), z(M)
        # the observables of §8, summed on the device over a stretch the runner reads and resets (no host read in a
        # tick): energy given into each node; per world, energy given in all, arriving at the source that is off by
        # gifts and by movers, and given by those who died; each one's lifetime gifts
        self.inflow = z(self.B * G)
        self.obs = {k: torch.zeros(self.B, device=device, dtype=torch.float64)
                    for k in ("given", "gift_in_off", "carried_in_off", "given_by_dead", "credit_in_off")}
        self.given_total = z(M)
        # the bootstrap (CO3, principle 6): while True, a world below its minimum gets mutated children of its
        # survivors (parents by energy with repopulation "fitness"); the measure runs with it False
        self.repopulating = False
        for k in ("credit", "taken"):
            self.counts[k] = torch.zeros(self.B, device=device, dtype=torch.long)
        self.ledger["credit"] = torch.zeros(self.B, device=device, dtype=torch.float64)  # moved, not created
        self.given, self.received = z(M), z(M)
        self.e_mark = self.energy.clone()
        # what an individual handed to offspring and crossings in this learning window: not a loss for learning (§5.4)
        self.repro_given = z(M)
        for k in ("supplied", "dissipated"):
            self.ledger[k] = torch.zeros(self.B, device=device, dtype=torch.float64)
        if ph.learn_every < 0 or ph.period < 1:
            raise ValueError("learn_every >= 0 and period >= 1")
        # the base (SPEC-COLONIA-EN-RED §4.1): what patch 0 (or source A) gets of the flux in any period
        self.basal_on = any(p.basal_flux > 0 for p in phs)
        if any(not 0 <= p.basal_flux <= 1 for p in phs):
            raise ValueError("basal_flux: a fraction of the flux")
        self.basal_inject = (self.patch_inject[0] if self.patch_inject is not None else self.inject_a).clone()
        # the reference roles (SPEC-COLONIA-EN-RED §8): per individual, inherited; what a role forces this tick (-2: not
        # forced; -1: forced to stay, or to give nothing; else the node)
        self.role = z(M, dtype=torch.long)
        # who acts by a rule (a script, a role, a policy that is not the network's) and so neither publishes nor pays
        # for it: set before each tick's decisions, read by the decision (World._publish, fused.decide)
        self.quiet = z(M, dtype=torch.bool)
        self.loaded = z(M, dtype=torch.bool)
        self.roles_on = False
        self.diffuse_net = None
        # the acquired conductance (SPEC-COLONIA-HUESPED §3), per world, node and way (its neighbours, then itself): an
        # exponential average, over `conduct_tau` ticks, of the energy given along it per tick (enable_conduction)
        self.conducting = False
        self.conduct = z(self.B, G, self.g.nbr.shape[1] + 1)
        # what a captured tick bakes in: Python flags read while capturing. Every method that changes one counts a
        # new version, and colony_world.run.Ticker captures anew when the version it captured is not the world's
        self.graph_version = 0
        self.force_move_to = torch.full((M,), -2, device=device, dtype=torch.long)
        self.force_give_to = torch.full((M,), -2, device=device, dtype=torch.long)
        self.force_give = z(M)
        # the instruments of SPEC-COLONIA-EN-RED §5-§7 (enable_origin, block_edges): each one's energy and each node's
        # stock by class of origin, where each one settled and since when, what it ate and received in its life
        self.origin_on = False
        self.blocking = False
        self.orig = z(M, NCLS, dtype=torch.float64)
        self.orig_R = z(self.B, G, NCLS, dtype=torch.float64)
        self.anchor = z(M, dtype=torch.long)
        self.anchor_t = z(M, dtype=torch.long)
        self.ate_total, self.recv_total = z(M), z(M)
        # when each one, and each node's stock, last received relayed energy (depth >= 1): a depth older than
        # relay_window ticks lapses to 0 (§6, the chain's window)
        self.relay_t = z(M, dtype=torch.long)
        self.relay_tR = z(self.B, G, dtype=torch.long)
        self._birth_ctx = "reproduce"
        # the dissipation law (§16): which worlds have the floor, which the whole law; the structure's classes of origin
        self.floored = any(p.relief_floor > 0 for p in phs)
        self.lawful = any(p.structure > 0 for p in phs)
        for q in phs:
            if q.structure < 0 or not 0 <= q.relief_floor <= 1 or not 0 < q.build_efficiency <= 1:
                raise ValueError("structure >= 0, relief_floor in [0, 1], build_efficiency in (0, 1]")
            if q.structure > 0 and min(q.rep_threshold, q.cross_threshold) / 2 <= q.structure / q.build_efficiency:
                raise ValueError("a child's structure must be affordable by anyone who may reproduce")
        self.orig_S = z(M, NCLS, dtype=torch.float64)
        if self.lawful:  # the founders' structures were put in with them
            self.ledger["debt"] = torch.zeros(self.B, device=device, dtype=torch.float64)
            self.ledger["injected"] += (self.cw["structure"].double() * self.alive.view(self.B, self.N).sum(1))

    def forward(self, x, species, code):
        """The individuals' network: the generator's, looped if the physics says so (§17.14)."""
        if self.ph.loops > 1:
            return looped_forward(self.gen, self.loop_L, self.ph.loops, x, species, code)
        return self.gen.forward(x, species, code)

    @torch.inference_mode()
    def state(self):
        """As World.state, with the ledgers and gatherings of origin (SPEC-COLONIA-EN-RED §5) when they are kept."""
        st = super().state()
        if self.origin_on:
            st["origin"] = {d: {k: v.clone() for k, v in getattr(self, d).items()} for d in ("oled", "oobs")}
        return st

    def restore(self, st):
        """As World.restore; a state saved before the presence field (§17.8) has fewer outputs: they go first."""
        if "origin" in st and self.origin_on:
            with torch.inference_mode():
                for d, kv in st["origin"].items():
                    for k, v in kv.items():
                        getattr(self, d)[k].copy_(v)
        t = st["tensors"]
        if "out" in t and t["out"].shape[1] < OUT_C:
            t = dict(t)
            t["out"] = torch.cat([t["out"], torch.zeros(t["out"].shape[0], OUT_C - t["out"].shape[1])], 1)
            st = dict(st, tensors=t)
        return super().restore(st)

    # --- helpers ------------------------------------------------------------------------------------------
    def cq(self, name):
        """A per-world colony parameter, per slot."""
        if name not in self._colony_slot:
            self._colony_slot[name] = self.cw[name][self.wid]
        return self._colony_slot[name]

    def _scatter(self, index, values, size):
        """Sums of values into `size` bins, in fixed point: the same in any order (§17.15)."""
        acc = torch.zeros(size, device=self.dev, dtype=torch.long)
        acc.index_add_(0, index, (values * FX).round().long())
        return acc.float() / FX

    def total_energy(self):
        """What lives in each world: its individuals' energy and the resource in its nodes (and, under the dissipation
        law, the energy embodied in its living bodies)."""
        total = (self.energy * self.alive).double().view(self.B, self.N).sum(1) + self.R.double().sum(1)
        if self.lawful:
            total = total + self.cw["structure"].double() * self.alive.view(self.B, self.N).sum(1)
        return total

    def expected_energy(self):
        """The ledger since the world was made (P4 with sources and losses; under the law, a death's debt the
        structure could not pay is counted as made)."""
        lg = self.ledger
        out = lg["injected"] + lg["supplied"] - lg["costs"] - lg["lost"] - lg["dissipated"]
        return out + lg["debt"] if "debt" in lg else out

    @torch.inference_mode()
    def declare_energy(self):
        """The ledger restarted from what each world holds now: its whole energy, the structure of the living
        included, counted as put in (§16.3: a world copied from a checkpoint into the law declares its bodies)."""
        for k in self.ledger:
            if k != "credit":
                self.ledger[k].zero_()
        self.ledger["injected"].copy_(self.total_energy())

    def place(self, nodes, worlds=None):
        """Puts the living of the given worlds (all by default) on `nodes` (a founders' group, §6), filling each node
        up to its capacity in slot order."""
        nodes = torch.as_tensor(nodes, device=self.dev)
        B, N = self.B, self.N
        rank = self.alive.view(B, N).long().cumsum(1) - 1
        most = int(self.alive.view(B, N).sum(1).max())
        if most > nodes.numel() * self.ph.node_cap:
            raise ValueError("more founders than the nodes can hold")
        at = nodes[(rank.clamp_min(0).view(-1) // self.ph.node_cap) % nodes.numel()]
        chosen = torch.ones(B, dtype=torch.bool, device=self.dev) if worlds is None else \
            torch.zeros(B, dtype=torch.bool, device=self.dev).index_fill_(0, torch.as_tensor(worlds, device=self.dev), True)
        self.node.copy_(torch.where(self.alive & chosen[self.wid], at, self.node))
        self._recount()

    def off_region(self):
        """(G,): the nodes of the source that is off now."""
        return torch.where(self._phase() == 0, self.src_b, self.src_a)

    # --- one tick -------------------------------------------------------------------------------------------
    def perceive(self, phase=None):
        """The colony's perceptions (§5.3), in PERCEPTS order."""
        G, wid, node = self.G, self.wid, self.node
        gnode = wid * G + node
        R = self.R.view(-1)
        S = self.cq("storage")
        own = R[gnode]
        nbg = wid[:, None] * G + self.g.nbr[node]
        wn = self.g.w[node]
        count = self._neighbourhood()
        sig = self.field[gnode]
        x = torch.stack([
            torch.ones_like(own), torch.tanh(own / S), torch.tanh((own - self.R_prev.view(-1)[gnode]) / S),
            torch.tanh((R[nbg] * wn).sum(1) / S), sig[:, 0], sig[:, 1], self.energy / S,
            self.age.float() / self.q("age_max"), self.g.depth[node], torch.tanh((self.emean[nbg] * wn).sum(1) / S),
            count[gnode].float() / self.ph.node_cap, self.given, torch.tanh(self.received / S),
            self.source_node[node].float()], 1)
        x = torch.cat([x, self.mem, self.read, self.presence[:, None], self.pres], 1)
        blind = self.blind[wid]
        for j in self.OTHERS:
            x[:, j] = torch.where(blind, self.p_mu[wid, j], x[:, j])
        return x

    def _read(self, c):
        """Attention over the shared state (§14.5): each one's read keys over the slots in use, the mean of what was
        published to each, as the state was left by the tick before. Returns the write keys for publishing."""
        wid = self.wid
        wk, q = self.keys(self.species, c)
        src = self.source[wid]
        loc = self.local[wid]
        has = (((src >= 0) & self.running[src.clamp_min(0)]) | loc) & self.alive & self.running[wid]
        s, w = self.shared_s[src.clamp_min(0)], self.shared_w[src.clamp_min(0)]
        s = torch.where(loc[:, None, None], self.local_s, s)  # §17.13: one's own projection, within its reach
        w = torch.where(loc[:, None], self.local_w, w)
        mean = s / (w[:, :, None] + 1e-6)
        self.read.copy_(torch.where(has[:, None], (q[:, :, None] * mean).sum(1), 0.))
        self.presence.copy_(torch.where(has, torch.tanh(torch.log1p((q * w).sum(1)) / 4), 0.))
        self.qbuf.copy_(torch.where(has[:, None], q, 0.))
        return wk

    def _publish(self, wk):
        """What each one publishes this tick: its gate times its write keys over the slots, the content in four
        values; summed per world in fixed point, joining the state at the end of the tick."""
        wid = self.wid
        live = self.alive & self.running[wid]
        speaks = live & self.writes[wid] & ~self.mute & ~self.quiet
        weight = torch.sigmoid(self.out[:, PUBLISH])[:, None] * wk * speaks[:, None]
        content = torch.tanh(self.out[:, PUBLISH + 1:PUBLISH + 5])
        self.wbuf.copy_(weight)
        self.wuid.copy_(self.uid)
        self.gate.copy_(weight.sum(1))
        self.acc_s_fx.view(-1).index_add_(0, (wid[:, None] * 32 * 4 + torch.arange(32 * 4, device=self.dev)).view(-1),
                                          ((weight[:, :, None] * content[:, None, :]).reshape(-1, 32 * 4) * FX)
                                          .round().long().view(-1))
        self.acc_w_fx.view(-1).index_add_(0, (wid[:, None] * 32 + torch.arange(32, device=self.dev)).view(-1),
                                          (weight * FX).round().long().view(-1))

    def _neighbourhood(self):
        """Who lives at each node and their mean energy, as everyone perceives them this tick."""
        gnode = self.wid * self.G + self.node
        live = self.alive & self.running[self.wid]
        e_sum = self._scatter(gnode, self.energy * live, self.B * self.G)
        self.count.zero_()
        self.count.index_add_(0, gnode, live.long())
        self.emean.copy_(e_sum / self.count.clamp_min(1))
        return self.count

    def script(self, slots, move_to=None, give_to=None, give=0., depart=0):
        """The operator's instrument for the calibration (§7), never an evolved individual's: these slots act by
        tables over nodes, one per phase of the sources (0: A on, 1: B on), instead of their network. move_to[phase,
        node] is where to move (-1: stay), from tick `depart` on; give_to[phase, node] is where to give the fraction
        `give` of their energy each tick (-1: nowhere). They eat as anyone does, and neither emit, reproduce nor
        cross. The tables are shared by every scripted slot of the batch."""
        slots = torch.as_tensor(slots, device=self.dev)
        self.scripted[slots] = True
        if move_to is not None:
            self.script_move_to.copy_(torch.as_tensor(move_to, device=self.dev))
            self.script_moves[slots] = True
        if give_to is not None:
            self.script_give_to.copy_(torch.as_tensor(give_to, device=self.dev))
            self.script_gives[slots] = True
        self.script_give[slots] = float(give) if not torch.is_tensor(give) else give.to(self.dev).float()
        self.script_depart[slots] = int(depart) if not torch.is_tensor(depart) else depart.to(self.dev).long()

    def _phase(self):
        return (self.clock // self.ph.period) % 2

    ADAPT_CLIP = 3.
    # what one perceives of others directly: on its node and next to it, and the presence field
    OTHERS = (PERCEPTS.index("neighbour_energy"), PERCEPTS.index("crowd")) + tuple(range(OTHERS0, OTHERS0 + 4))

    def _adapt(self):
        """Sensory adaptation (§17.4): this tick's percepts of the living (read and presence as the tick before left
        them) join each world's running mean and second moment, summed in fixed point (the same in any order)."""
        B, wid = self.B, self.wid
        x = self.perceive().clamp(-1e3, 1e3)
        live = (self.alive & self.running[wid]).float()
        idx = (wid[:, None] * 32 + torch.arange(P_C, device=self.dev)).view(-1)
        sums = []
        for v in (x, x * x):
            acc = torch.zeros(B * 32, device=self.dev, dtype=torch.long)
            acc.index_add_(0, idx, (v * live[:, None] * 2. ** 16).round().long().view(-1))
            sums.append(acc.double().view(B, 32) / 2. ** 16)
        n = torch.zeros(B, device=self.dev, dtype=torch.long).index_add_(0, wid, live.long()).double()
        has = n > 0
        rate = torch.maximum(self.cw["adapt"], 1. / (self.p_k + 1.))
        rate = torch.where(has, rate, 0.)[:, None]
        mean, m2 = (sums[0] / n.clamp_min(1)[:, None]).float(), (sums[1] / n.clamp_min(1)[:, None]).float()
        self.p_mu.add_(rate * (mean - self.p_mu))
        self.p_m2.add_(rate * (m2 - self.p_m2))
        self.p_k.add_(has.float())

    def adapted_scale(self):
        """(B, 32) the inverse spread of each percept (0 for the constant one and for what nobody perceives)."""
        var = (self.p_m2 - self.p_mu * self.p_mu).clamp_min(1e-4)
        isd = var.rsqrt() * self.ph.adapt_gain
        isd[:, 0] = 0.
        isd[:, P_C:] = 0.
        isd[self.cw["adapt"] <= 0] = 0.  # a world without adaptation perceives as it is
        return isd

    def adapted(self, x):
        """Percepts as an adapted sense passes them on (the constant one as it is)."""
        isd = self.adapted_scale()[self.wid, :P_C]
        clip = self.ADAPT_CLIP * self.ph.adapt_gain
        z = ((x - self.p_mu[self.wid, :P_C]) * isd).clamp(-clip, clip)
        return torch.where(isd > 0, z, x)

    def begin(self):
        """Everyone perceives and decides (no host: every world decides before its physics). With kernels, one
        launch, which also keeps the exploration's trace (§5.4)."""
        if self.presence_on:
            self._presence()
        if self.local_on:
            self._local()
        if self.adapting:
            self._adapt()
        p = self.policy[self.wid]
        self.quiet.copy_(self.scripted | (self.role > 0) | ((p >= 1) & (p <= 5)))
        if self.kernels:
            from . import fused
            self._neighbourhood()
            fused.decide(self)
        else:
            self.eps.copy_(self._n(S_EPS, self.rkey, CODE) * self.explore[:, None])
            c = (self.code + self.eps).clamp(-1, 1)
            wk = self._read(c)
            x = self.perceive()
            if self.adapting:
                x = self.adapted(x)
            self.out.copy_(self.forward(x, self.species, c))
            self._publish(wk)
        # scripted slots neither emit, reproduce nor cross (their moves and gifts are taken in give() and move())
        cols = torch.arange(OUT_C, device=self.dev)[None, :]
        quiet = self.scripted[:, None] & (((cols >= 2) & (cols <= 5)) | (cols == PUBLISH))
        self.out.copy_(torch.where(quiet, -30., self.out))
        self._policy()

    # the reference policies (§18.1): what each sets, from what anyone perceives
    POLICIES = {1: "stays", 2: "explores", 3: "follows the presence cue", 4: "waits for the cue",
                5: "scouts and waiters", 6: "the network, without gifts or births"}
    CUE = 0.05  # how far above its floor (log 1e-3) the presence cue must be to count as one

    def _policy(self):
        """The reference policy (§18.1) of the worlds that have one, through the same outputs a genome sets: stays
        while there is food on its node (what it ate last tick covers its metabolism, or the node holds some), else leaves - for food a
        neighbour holds if any (the stock term), else, policy 3, along the presence cue (move_others; what the cue is,
        others or who eats, is the world's presence physics), else by chance. Never gives, emits, publishes,
        reproduces nor crosses: it measures whether those same individuals live."""
        p = self.policy[self.wid]
        if self.roles_on:  # a migrant (SPEC-COLONIA-EN-RED §8, (c)) follows who eats, as policy 3
            p = torch.where(self.role == ROLE_MIGRANT, 3, p)
        # policy 5: one slot in four scouts (explores), the rest wait for the cue
        scout = (torch.arange(self.M, device=self.dev) % self.N) % 4 == 0
        p = torch.where(p == 5, torch.where(scout, 2, 4), p)
        on = p > 0
        R = self.R.view(-1)[self.wid * self.G + self.node]
        # food here: what it ate last tick covers its metabolism, or the node still holds some
        food = (self.ate > self.q("metabolism")) | (R > self.q("metabolism"))
        # a cue: someone the presence physics counts (who eats, or others) within reach, towards some place
        cue = (self.pres_cand > math.log(1e-3) + self.CUE).any(1) if self.presence_on else torch.zeros_like(food)
        stay = (p == 1) | food | ((p == 4) & ~cue)
        o = self.out
        cols = torch.arange(OUT_C, device=self.dev)[None, :]
        rule = torch.full_like(o, -30.)  # no gift, signal, reproduction, crossing or publication
        rule[:, 0] = torch.where(stay, -30., 30.)  # in place mode staying scores minus this
        rule[:, 13] = 20.  # towards food a neighbour holds
        rule[:, 14:16] = 0.
        rule[:, MOVE_OTHERS] = torch.where((p == 3) | (p == 4), 5., 0.)
        rule[:, 9:13] = o[:, 9:13]  # memory as it was (unused)
        net = p == 6  # the genome decides, but gives, reproduces and crosses as the rules do: never
        rule = torch.where(net[:, None] & ~((cols == 1) | (cols == 4) | (cols == 5)), o, rule)
        o.copy_(torch.where(on[:, None], rule, o))
        if self.roles_on:
            self._roles()

    def _roles(self):
        """The reference roles of SPEC-COLONIA-EN-RED §8, through the outputs a genome sets and, where a role needs a
        place the outputs cannot name (a route's next node), through what it forces on give() and move(). Every role
        reproduces by one rule - whenever the physics lets it (energy above rep_threshold, room on its node) - and
        never crosses; its children have its role.
        - base (and base, emitting: it also emits signal 0): stays; if its node is full and it could reproduce, it moves
          to a node of the basal region next to it with room;
        - relay (route): stays and gives `relay_give` of its energy each tick to its route's next node towards the base;
        - relay (towards signal 0 / towards energy): stays and gives `relay_give` of its energy each tick where
          World.give sends it, its destination weighed by `role_gain` times the signal 0 / the others' mean energy there;
        - shuttle: loaded (energy >= shuttle_load, until <= shuttle_unload) it goes home along the route and, at the
          basal region's edge, gives `shuttle_give` of its energy each tick into it; unloaded it stays where there is
          food outside the region, else goes to a neighbour's food outside it, else out along the way to the far
          patch;
        - migrant: policy 3;
        - diffusing (§16.9): stays (and, in the basal region, spreads as the base does) and gives to the poorest
          occupied node it has an edge to within its world's network (`diffuse_net`, (B, G): the operator's mask, or
          every node - then all it uses is local: who is there, which the presence field shows, and their mean
          energy, which giving reads), when that node's mean energy is below its own, `diffusion` x the difference:
          transport down the gradient, either way the edges allow."""
        G, wid, node, ph = self.G, self.wid, self.node, self.ph
        r = self.role
        has = r > 0
        o = self.out
        rule = torch.full_like(o, -30.)
        rule[:, 9:13] = o[:, 9:13]
        mig = r == ROLE_MIGRANT
        rule = torch.where(mig[:, None], o, rule)
        rule[:, 4] = 30.  # reproduce whenever one can
        rule[:, 5] = -30.
        rule[:, 2] = torch.where(r == ROLE_BASE_EMIT, 30., torch.where(mig, rule[:, 2], -30.))
        local = (r == ROLE_RELAY_SIGNAL) | (r == ROLE_RELAY_ENERGY)
        rule[:, 1] = torch.where(local, math.atanh(self.relay_give), rule[:, 1])
        rule[:, 6] = torch.where(local, 0., rule[:, 6])
        rule[:, 7] = torch.where(r == ROLE_RELAY_ENERGY, self.role_gain, torch.where(local, 0., rule[:, 7]))
        rule[:, 8] = torch.where(r == ROLE_RELAY_SIGNAL, self.role_gain, torch.where(local, 0., rule[:, 8]))
        o.copy_(torch.where(has[:, None], rule, o))
        fm = torch.where(has & ~mig, -1, -2)  # every role but the migrant stays, unless below
        fg = torch.where(has & ~mig & ~local, -1, -2)  # and gives nothing, unless below (the local relays: give())
        fv = torch.zeros_like(self.force_give)
        # a base whose node is full moves, to reproduce, to a node of the region next to it with room
        gnode = wid * G + node
        count = self.count.view(-1)
        nb = self.g.nbr[node]
        nbok = self.g.valid[node] & self.habitat[nb]
        base = (r == ROLE_BASE) | (r == ROLE_BASE_EMIT) | ((r == ROLE_DIFFUSE) & self.basal_region[node])
        crowded = base & (count[gnode] >= ph.node_cap) & (self.energy > self.q("rep_threshold"))
        room = nbok & self.basal_region[nb] & (count[wid[:, None] * G + nb] < ph.node_cap) & (nb != node[:, None])
        u = self._u(S_ROLE, self.rkey, nb.shape[1])
        pick = nb.gather(1, torch.where(room, u, -1.).argmax(1, keepdim=True)).squeeze(1)
        fm = torch.where(crowded & room.any(1), pick, fm)
        # diffusing: to the poorest occupied neighbour within the network, by the difference
        dif = r == ROLE_DIFFUSE
        if self.diffuse_net is not None:
            em = self.emean.view(-1)[wid[:, None] * G + nb]
            ok = nbok & self.diffuse_net[wid[:, None], nb] & (count[wid[:, None] * G + nb] > 0) & (nb != node[:, None])
            low, at = torch.where(ok, em, float("inf")).min(1)
            E0 = self.energy.clamp_min(1e-12)
            down = dif & ok.any(1) & (low < self.energy)
            fg = torch.where(down, nb.gather(1, at[:, None]).squeeze(1), torch.where(dif, -1, fg))
            fv = torch.where(down, (self.diffusion * (self.energy - low) / E0).clamp(0, 1), fv)
        # a relay along its route
        relay = r == ROLE_RELAY
        fg = torch.where(relay, self.route_in[node], fg)
        fv = torch.where(relay, self.relay_give, fv)
        # the shuttle
        sh = r == ROLE_SHUTTLE
        E = self.energy
        self.loaded.copy_(sh & torch.where(E >= self.shuttle_load, True,
                                           torch.where(E <= self.shuttle_unload, False, self.loaded)))
        ld = sh & self.loaded
        home = self.route_in[node]
        inside = self.basal_region[node]
        edge = ~inside & (home >= 0) & self.basal_region[home.clamp_min(0)]
        deliver = ld & (edge | inside)
        fg = torch.where(deliver, torch.where(inside, node, home), fg)
        fv = torch.where(deliver, self.shuttle_give, fv)
        fm = torch.where(ld & ~edge & ~inside, home, fm)
        R = self.R.view(-1)
        metabolism = self.q("metabolism")
        food = ((self.ate > metabolism) | (R[gnode] > metabolism)) & ~inside  # a shuttle forages away from the base
        nbR = torch.where(nbok & ~self.basal_region[nb], R[wid[:, None] * G + nb], -1.)
        best, at = nbR.max(1)
        seek = sh & ~self.loaded & ~food
        fm = torch.where(seek, torch.where(best > metabolism, nb.gather(1, at[:, None]).squeeze(1),
                                           self.route_out[node]), fm)
        self.force_move_to.copy_(torch.where(has, fm, -2))
        self.force_give_to.copy_(torch.where(has, fg, -2))
        self.force_give.copy_(fv)

    # --- the instruments of SPEC-COLONIA-EN-RED (§5-§8) ----------------------------------------------------
    def _ofrac(self, X):
        """Each row's classes as shares of its total (0 where it holds nothing)."""
        t = X.sum(-1, keepdim=True)
        big = t.abs() > 1e-15
        return torch.where(big, X / torch.where(big, t, 1.), 0.)

    def _oledger(self, name, X):
        """Per world and category, the classes (M, NCLS) a ledger of origin adds."""
        self.oled[name] += X.view(self.B, self.N, NCLS).sum(1) @ self.ocat

    def _opay(self, name, amount):
        """What one pays (M,) leaves its energy in the shares of its classes."""
        out = amount.double()[:, None] * self._ofrac(self.orig)
        self.orig -= out
        self._oledger(name, out)

    def _relabel(self):
        """The class maps (NCLS, NCLS) of a gift or a move: one relay more, reset, crossing in (by a resident, by
        another), going out, in a body."""
        I = torch.eye(NCLS, dtype=torch.float64, device=self.dev)
        m = {k: I.clone() for k in ("shift", "reset", "cross_r", "cross_n", "exit", "body")}
        for d in range(DEPTHS):
            o = O_OUT + d
            for k in ("shift", "reset", "cross_r", "cross_n", "body"):
                m[k][o, o] = 0.
            m["shift"][o, O_OUT + min(d + 1, DEPTHS - 1)] = 1.
            m["reset"][o, O_OUT] = 1.
            m["cross_r"][o, O_GIFT + min(d + 1, DEPTHS - 1)] = 1.
            m["cross_n"][o, O_GIFT + d] = 1.
            m["body"][o, O_BODY] = 1.
        for c in range(O_BODY, NCLS):
            m["exit"][c, c] = 0.
            m["exit"][c, O_OUT] = 1.
        return m

    def _ogive(self, amount, target, way, loss, K):
        """A gift's classes (SPEC-COLONIA-EN-RED §5, §6): what leaves the donor, what the way loses, and what arrives,
        relabelled - outside the basal region one relay deeper if a resident gives it towards the base, its depth
        kept if another does, reset if it goes another way; crossing into the region, a gift at its depth (one more
        if a resident gives it); leaving it, back to depth 0. Returns what arrives (M, NCLS)."""
        B, N, wid, node = self.B, self.N, self.wid, self.node
        self._lapse(self.orig, self.relay_t)
        amt = amount.double()[:, None] * self._ofrac(self.orig)
        self.orig -= amt
        self._oledger("dissipated", loss.double()[:, None] * amt)
        carry = (1 - loss).double()[:, None] * amt
        reg = self.basal_region
        din, tin = reg[node], reg[target]
        along = target != node
        res = (self.clock - self.anchor_t) >= self.resident_ticks
        towards = along & (self.dist_base[target] < self.dist_base[node])
        m = self.relabels
        case = {"shift": ~din & ~tin & towards & res, "reset": ~din & ~tin & along & ~towards,
                "cross_r": ~din & tin & res, "cross_n": ~din & tin & ~res, "exit": din & ~tin}
        new = carry
        for k, mask in case.items():
            new = torch.where(mask[:, None], carry @ m[k], new)
        cross = case["cross_r"] | case["cross_n"]
        self.oobs["gift_in"] += (new[:, O_GIFT:] * cross[:, None]).view(B, N, DEPTHS).sum(1)
        self.oobs["gift_out"] += (carry[:, O_OUT:].sum(1) * case["exit"]).view(B, N).sum(1)
        flow = torch.stack([amount.double(), amt[:, O_OUT:].sum(1)], 1)
        self.oobs["edge_flow"].view(-1, 2).index_add_(0, (wid * self.G + node) * (K + 1) + way, flow)
        return new

    def _lapse(self, X, since):
        """A relay depth older than the chain's window lapses (§6): what X (rows) holds outside the region goes back to
        depth 0 where its holder received no relayed energy for more than relay_window ticks. Only the label lapses:
        the energy, and its return, are counted as ever."""
        stale = (self.clock - since) > self.relay_window
        X.copy_(torch.where(stale[:, None], X @ self.relabels["reset"], X))

    def _omove(self, moved, prev, target):
        """A move's classes: outside the region, carried energy is back at depth 0; into it, it came in a body; out of
        it, back to depth 0. And where each one settled: a move beyond a hop of its anchor settles it anew."""
        reg = self.basal_region
        a, b = reg[prev], reg[target]
        m = self.relabels
        X = self.orig
        oo, oi, io = moved & ~a & ~b, moved & ~a & b, moved & a & ~b
        self.oobs["body_in"] += (X[:, O_OUT:O_BODY].sum(1) * oi).view(self.B, self.N).sum(1)
        self.oobs["body_out"] += (X[:, O_BODY:].sum(1) * io).view(self.B, self.N).sum(1)
        new = torch.where(oo[:, None], X @ m["reset"], X)
        new = torch.where(oi[:, None], X @ m["body"], new)
        new = torch.where(io[:, None], X @ m["exit"], new)
        self.orig.copy_(new)
        an = self.anchor
        near = ((self.g.nbr[an] == target[:, None]) & self.g.valid[an]).any(1) | \
            ((self.g.nbr[target] == an[:, None]) & self.g.valid[target]).any(1)
        far = moved & (target != an) & ~near
        self.anchor.copy_(torch.where(far, target, an))
        self.anchor_t.copy_(torch.where(far, self.clock.expand(self.M), self.anchor_t))

    def _hops_from(self, mask):
        """(G,) hops from the nearest node of `mask` along the graph's edges, -1 where it cannot reach."""
        dist = torch.where(mask, 0, -1).long()
        frontier = mask.nonzero().squeeze(1)
        d = 0
        while frontier.numel():
            d += 1
            nxt = self.g.nbr[frontier][self.g.valid[frontier]].unique()
            nxt = nxt[dist[nxt] < 0]
            dist[nxt] = d
            frontier = nxt
        return dist

    def _far_patches(self):
        """(G,) the nodes of the patches other than the base's (source B without patches)."""
        return self.patch_masks[1:].any(0) if self.patch_inject is not None else self.src_b

    def set_base(self, radius=0):
        """The basal region (SPEC-COLONIA-EN-RED §5), fixed before a run: the nodes within `radius` hops (either way)
        of patch 0 (source A without patches); it may hold no node of another patch. And the routes of the references:
        route_in, each node's next towards the region (-1 inside it or where it cannot reach); route_out, its next
        towards the far patch (the last; source B)."""
        base = self.patch_masks[0] if self.patch_inject is not None else self.src_a
        far = self.patch_masks[-1] if self.patch_inject is not None else self.src_b
        to, fro = distances_to(self.g, base), self._hops_from(base)
        reg = ((to >= 0) & (to <= radius)) | ((fro >= 0) & (fro <= radius))
        if bool((reg & self._far_patches()).any()):
            raise ValueError(f"a basal region of radius {radius} holds another patch's nodes")
        self.basal_region = reg
        self.basal_radius = radius
        BIG = 1 << 20
        d = distances_to(self.g, reg)
        self.dist_base = torch.where(d >= 0, d, BIG)
        d = distances_to(self.g, far)
        dist_far = torch.where(d >= 0, d, BIG)

        def descend(dist):
            nb = self.g.nbr
            dn = torch.where(self.g.valid & self.habitat[nb], dist[nb], BIG)
            best, at = dn.min(1)
            return torch.where((best < dist) & (dist > 0) & (dist < BIG), nb.gather(1, at[:, None]).squeeze(1), -1)

        self.route_in, self.route_out = descend(self.dist_base), descend(dist_far)
        self.relabels = self._relabel()
        self.ocat = torch.zeros(NCLS, 4, dtype=torch.float64, device=self.dev)
        for c in range(NCLS):
            self.ocat[c, min(c, 3)] = 1.
        return reg

    def branch_nodes(self, start=None):
        """(G,) the nodes of the routes from `start` (a mask; every peripheral patch's node by default) to the basal
        region, outside it: where the references (b1) and (b2) place their relays."""
        start = self._far_patches() if start is None else torch.as_tensor(start, device=self.dev).bool()
        tree = start & ~self.basal_region & (self.route_in >= 0)
        frontier = tree.nonzero().squeeze(1)
        while frontier.numel():
            nxt = self.route_in[frontier]
            nxt = nxt[nxt >= 0]
            nxt = nxt[~self.basal_region[nxt] & ~tree[nxt]].unique()
            tree[nxt] = True
            frontier = nxt
        return tree

    def enable_origin(self, radius=0, resident_ticks=100, relay_window=100):
        """The accounting of origin (SPEC-COLONIA-EN-RED §5-§6) from now on: what lives and lies in the worlds now is
        'initial'; what enters, basal or peripheral by where it enters; a bootstrap's newcomer, 'bootstrap'. It changes
        no decision and no draw. A resident has stayed within a hop of where it settled for `resident_ticks`; a relay depth
        lapses when its holder has received no relayed energy for `relay_window` ticks."""
        if self.credit:
            raise ValueError("the accounting of origin does not follow the channel's credit")
        self.set_base(radius)
        self.resident_ticks = int(resident_ticks)
        self.relay_window = int(relay_window)
        self.relay_t.copy_(self.clock.expand(self.M))
        self.relay_tR.fill_(int(self.clock))
        self.orig.zero_()
        self.orig[:, O_INIT] = (self.energy * self.alive).double()
        self.orig_S.zero_()
        if self.lawful:
            self.orig_S[:, O_INIT] = (self.cq("structure") * self.alive).double()
        self.orig_R.zero_()
        self.orig_R[:, :, O_INIT] = self.R.double()
        z = lambda *s: torch.zeros(*s, device=self.dev, dtype=torch.float64)
        self.oled = {k: z(self.B, 4) for k in ("supplied", "costs", "dissipated", "lost")}
        self.o_initial = z(self.B, 4)
        self.o_initial[:, 1] = (self.orig + self.orig_S).view(self.B, self.N, NCLS)[:, :, O_INIT].sum(1) + \
            self.orig_R[:, :, O_INIT].sum(1)
        self.anchor.copy_(self.node)
        self.anchor_t.copy_(self.clock.expand(self.M))
        self.ate_total.zero_()
        self.recv_total.zero_()
        self.origin_on = True
        self.graph_version += 1
        self.origin_take()

    @torch.inference_mode()
    def origin_take(self):
        """What the instruments gathered since the last take (on the host), and a fresh start: per world, the energy
        that entered fixed and drawn; peripheral energy crossing into the basal region in a body and by gifts (by
        relay depth, 0-3+) and out of it; the births in the region and their energy by class; the births by the
        parent's role; what each role paid (metabolism, signals, moves); and per edge (world, node, way: its neighbours, then itself) the energy given and its
        peripheral part."""
        old = getattr(self, "oobs", None)
        z = lambda *s: torch.zeros(*s, device=self.dev, dtype=torch.float64)
        K = self.g.nbr.shape[1]
        fresh = dict(fixed=z(self.B), drawn_in=z(self.B), drawn_out=z(self.B), body_in=z(self.B),
                     body_out=z(self.B), gift_in=z(self.B, DEPTHS), gift_out=z(self.B), births_region=z(self.B),
                     births_region_c=z(self.B, NCLS), births_role=z(self.B, 16), costs_role=z(self.B, 16),
                     edge_flow=z(self.B, self.G, K + 1, 2))
        if old is None:
            self.oobs = fresh
            return None
        out = {k: v.cpu().clone() for k, v in old.items()}
        for k, v in old.items():  # in place: a captured tick keeps adding to the same buffers
            v.zero_()
        return out

    def origin_balance(self):
        """(held, expected) per world and category (basal, initial, bootstrap, peripheral): what lives and lies in each
        world by its origin, and what its ledger of origin says must."""
        held = ((self.orig + self.orig_S) * self.alive.double()[:, None]).view(self.B, self.N, NCLS).sum(1) @ \
            self.ocat + self.orig_R.sum(1) @ self.ocat
        lg = self.oled
        return held, self.o_initial + lg["supplied"] - lg["costs"] - lg["dissipated"] - lg["lost"]

    def assign_roles(self, slots, role, relay_give=.05, role_gain=30., shuttle_load=.6, shuttle_unload=.3,
                     shuttle_give=.2, diffusion=.1, network=None):
        """Gives the individuals in `slots` a reference role (SPEC-COLONIA-EN-RED §8); its parameters are the batch's.
        Needs the basal region and its routes (set_base, or enable_origin). `network` (G,): where a diffusing role
        may give."""
        if not hasattr(self, "basal_region"):
            raise ValueError("a role needs the basal region: set_base or enable_origin first")
        self.role[torch.as_tensor(slots, device=self.dev)] = int(role)
        self.relay_give, self.role_gain = float(relay_give), float(role_gain)
        self.diffusion = float(diffusion)
        self.shuttle_load, self.shuttle_unload, self.shuttle_give = float(shuttle_load), float(shuttle_unload), \
            float(shuttle_give)
        self.graph_version += 1
        if network is not None:  # (G,) for every world, or (B, G)
            net = torch.as_tensor(network, device=self.dev).bool()
            self.diffuse_net = net.expand(self.B, self.G).clone() if net.dim() == 1 else net.clone()
        self.roles_on = True

    def ring_nodes(self, start):
        """(G,) a ring for transport both ways on a directed graph (§16.9): the routes from `start` (a mask) into the
        basal region, and the way out of it along route_out from its node nearest the far patch."""
        ring = self.branch_nodes(start)
        BIG = 1 << 20
        far = self.patch_masks[-1] if self.patch_inject is not None else self.src_b
        d = distances_to(self.g, far)
        d = torch.where((d >= 0) & self.basal_region, d, BIG)
        n = int(d.argmin())
        while n >= 0 and not bool(far[n]):
            n = int(self.route_out[n])
            if n >= 0 and not bool(self.basal_region[n]):
                ring[n] = True
        return ring

    def enable_conduction(self, tau=200.):
        """The acquired conductance of every way from now on (SPEC-COLONIA-HUESPED §3): what a conduit conducts is
        the energy kept flowing along it, averaged over `tau` ticks; without flow it fades. An instrument for the
        host: it changes nothing in the colony."""
        self.conduct_tau = float(tau)
        self.conducting = True
        self.graph_version += 1

    def conduits(self, world):
        """(src, dst, k) of one world's ways between two different nodes with acquired conductance, from a node with
        someone living on it to a node with someone living on it, in local nodes (as now)."""
        K = self.g.nbr.shape[1]
        cand = torch.cat([self.g.nbr, torch.arange(self.G, device=self.dev)[:, None]], 1)
        valid = torch.cat([self.g.valid, torch.zeros(self.G, 1, dtype=torch.bool, device=self.dev)], 1)
        occ = torch.zeros(self.G, dtype=torch.bool, device=self.dev)
        al = self.alive.view(self.B, self.N)[world]
        occ[self.node.view(self.B, self.N)[world][al]] = True
        k = self.conduct[world]
        keep = valid & (k > 0) & (cand != torch.arange(self.G, device=self.dev)[:, None]) & occ[:, None] & occ[cand]
        src, way = keep.nonzero(as_tuple=True)
        return src, cand[src, way], k[src, way]

    def block_edges(self, block):
        """A cut (SPEC-COLONIA-EN-RED §7): block (B, G, K + 1) marks, per world, the ways (a node's neighbours, then
        itself) no gift can take; the donor keeps what it would have given. None lifts it."""
        self.graph_version += 1
        if block is None:
            self.blocking = False
            return
        K = self.g.nbr.shape[1]
        self.edge_block = torch.as_tensor(block, device=self.dev).bool().reshape(self.B, self.G, K + 1).clone()
        self.blocking = True

    SHUFFLES = 64

    def shuffle_signals(self, worlds, seed=0, constant=False):
        """The social control (§16.4) for the given worlds: from now on, before each tick's decisions, the signals of
        each node go to another node of its class (A, B, the rest), by a permutation drawn beforehand and chosen by the
        clock. The classes are taken as the sources stand now. With constant=True (§16.5) every node gets instead the
        mean of its class: no information and no noise."""
        self.signal_constant = constant
        G, dev = self.G, self.dev
        g = torch.Generator().manual_seed(seed)
        cls = torch.where(self.src_a, 0, torch.where(self.src_b, 1, 2)).cpu()
        if self.patch_inject is not None:  # with patches (§17.2): a patch's nodes, and the rest
            cls = torch.where(self.source_node, 0, 2).cpu()
        perms = torch.empty(self.SHUFFLES, G, dtype=torch.long)
        for k in range(self.SHUFFLES):
            p = torch.arange(G)
            for c in range(3):
                nodes = (cls == c).nonzero().squeeze(1)
                p[nodes] = nodes[torch.randperm(nodes.numel(), generator=g)]
            perms[k] = p
        self.signal_perm = perms.to(dev)
        self.signal_class = cls.to(dev)
        self.signal_shuffle.zero_()
        self.signal_shuffle[torch.as_tensor(worlds, device=dev)] = True
        self.graph_version = getattr(self, "graph_version", 0) + 1

    def _shuffle_field(self):
        f = self.field.view(self.B, self.G, 2)
        if getattr(self, "signal_constant", False):
            cls = self.signal_class
            sums = torch.zeros(self.B, 3, 2, device=self.dev).index_add_(1, cls, f)
            count = torch.zeros(3, device=self.dev).index_add_(0, cls, torch.ones_like(cls, dtype=torch.float32))
            moved = (sums / count.clamp_min(1)[None, :, None])[:, cls, :]
        else:
            perm = self.signal_perm.index_select(0, (self.clock % self.SHUFFLES).view(1)).view(-1)  # no host read
            moved = f[:, perm, :]
        f.copy_(torch.where(self.signal_shuffle[:, None, None], moved, f))

    def advance(self):
        """One tick: decisions, then physics. (Named so as not to hide World.tick, the clock.)"""
        if self.signal_perm is not None:
            self._shuffle_field()
        self.begin()
        self.step()

    def step(self):
        """The colony's physics after the decisions (§4.3, §5.2), in this order: the sources and eating, upkeep,
        giving, signals, moves, reproduction, ageing and deaths, the resource's decay, learning in life."""
        live = self.alive & self.running[self.wid]
        self.R_prev.add_((self.R - self.R_prev) / self.ph.stock_memory)  # the stock's recent average (R_prev)
        self.feed(live)
        if self.credit:
            self.credit_channel(live)
        emit = self.upkeep(live)
        self.give(live)
        self.signal(emit)
        self.move(live)
        self.reproduce(live)
        self.die(live)
        self.decay()
        self.learn_in_life(live)
        self.commit()
        self.clock += 1

    def feed(self, live):
        """The source that is on this period, then eating: up to `uptake` each, the node's stock shared among those
        with room; the inefficiency is lost."""
        ph, B, G = self.ph, self.B, self.G
        Rv = self.R.view(-1)
        if self.patch_inject is not None:  # §17.2: the patch drawn for this period, the rest shared by the others
            k = self.patch_on()
            on = self.patch_inject.index_select(0, k).view(-1)
            P = self.patch_inject.shape[0]
            off = (self.patch_inject.sum(0) - on) / (P - 1)
        else:
            on_a = (self.clock // ph.period) % 2 == 0
            on, off = torch.where(on_a, self.inject_a, self.inject_b), torch.where(on_a, self.inject_b, self.inject_a)
        hi, lo = (1 + self.cw["contrast"]) / 2, (1 - self.cw["contrast"]) / 2
        drawn = hi[:, None] * on[None, :] + lo[:, None] * off[None, :]
        if self.basal_on:  # SPEC-COLONIA-EN-RED §4.1: the base's share, always; the rest drawn as before
            bf = self.cw["basal_flux"][:, None]
            inj = self.cw["flux"][:, None] * ((1 - bf) * drawn + bf * self.basal_inject[None, :])
        else:
            inj = self.cw["flux"][:, None] * drawn
        self.R += inj
        self.ledger["supplied"] += self.cw["flux"].double()
        if self.origin_on:  # the origin by where it enters (§5), and apart what of it was fixed and what drawn
            reg = self.basal_region
            inj = inj.double()
            self.orig_R[:, :, O_BASAL] += inj * reg
            self.orig_R[:, :, O_OUT] += inj * ~reg
            self.oled["supplied"][:, 0] += (inj * reg).sum(1)
            self.oled["supplied"][:, 3] += (inj * ~reg).sum(1)
            fixed = (self.cw["flux"] * self.cw["basal_flux"]).double()
            self.oobs["fixed"] += fixed
            self.oobs["drawn_in"] += (inj * reg).sum(1) - fixed
            self.oobs["drawn_out"] += (inj * ~reg).sum(1)
        gnode = self.wid * G + self.node
        S, eff = self.cq("storage"), self.cq("uptake_efficiency")
        room = (S - self.energy).clamp_min(0)
        wants = live & (room > 0)
        eaters = torch.zeros(B * G, device=self.dev, dtype=torch.long).index_add_(0, gnode, wants.long())
        uptake = self.cq("uptake")
        if self.company_physics:
            here, _ = self.company()
            a = self.cq("coop_uptake")
            uptake = uptake * (1 + a * here.float()) / (1 + a * (ph.node_cap - 1))
        share = torch.minimum(uptake, Rv[gnode] / eaters[gnode].clamp_min(1))
        take = torch.where(wants, torch.minimum(share, room / eff), 0.)
        if self.origin_on:  # what is eaten carries its node's classes
            OR = self.orig_R.view(B * G, NCLS)
            self._lapse(OR, self.relay_tR.view(-1))
            fR = self._ofrac(OR)
            eaten = torch.zeros(B * G, device=self.dev, dtype=torch.float64).index_add_(0, gnode, take.double())
            OR.sub_(fR * eaten[:, None])
            got = take.double()[:, None] * fR[gnode]
            self.relay_t.copy_(torch.where(got[:, O_OUT + 1:O_BODY].sum(1) > 0, self.clock, self.relay_t))
            e = eff.double()[:, None] if torch.is_tensor(eff) else eff
            self.orig += e * got
            self._oledger("dissipated", (1 - e) * got)
            self.ate_total += eff * take
        Rv.sub_(self._scatter(gnode, take, B * G)).clamp_(min=0)
        gain = eff * take
        self.energy += gain
        self.ate.copy_(gain)
        self._add("dissipated", take - gain)

    def upkeep(self, live):
        """Metabolism and the cost of the signals emitted; returns what each emits."""
        emit = torch.sigmoid(self.out[:, 2:4]) * (self.social[self.wid] & live)[:, None]
        metabolism = self.q("metabolism")
        if self.company_physics:
            x = self.cq("company_relief") * self.company()[1].float()
            if self.floored:  # §16: contact shelters the exposed surface, not the inside
                b = self.cq("relief_floor")
                metabolism = torch.where(b > 0, metabolism * (b + (1 - b) / (1 + x)), metabolism / (1 + x))
            else:
                metabolism = metabolism / (1 + x)
        if self.lawful:  # §16: what keeping costs is in proportion to what is kept
            m0 = self.cq("structure")
            metabolism = torch.where(m0 > 0, metabolism * (m0 + self.energy.clamp_min(0)), metabolism)
        cost = (metabolism + self.q("signal_cost") * emit.sum(1) + self.q("publish_cost") * self.gate) * live
        self.energy -= cost
        self._add("costs", cost)
        if self.origin_on:
            self._opay("costs", cost)
            self.oobs["costs_role"].view(-1).index_add_(0, self.wid * 16 + self.role, cost.double())
        return emit

    def credit_channel(self, live):
        """The channel's credit (§14.5, after SPEC-ECOSISTEMA-PARASITOS §17.7): who read its own world's state gives
        a share `channel_credit` of what it ate this tick to whoever wrote what it read - in proportion to their weight
        in the slots it read - but only for the part written by someone still alive (and the same one). Conserved:
        energy moves from readers to writers; what goes above a writer's store returns to its node's stock."""
        B, G, wid = self.B, self.G, self.wid
        at_off = self.off_region()[self.node]
        block = self.credit_block[wid]
        paid = (block == 0) | ((block == 1) & ~at_off) | ((block == 2) & at_off)
        writer = self.alive & (self.uid == self.wuid_prev) & paid
        fresh = self._scatter_rows(self.wbuf_prev * writer[:, None])  # (B, 32): weight of last tick's live writers
        W = self.shared_w  # as everyone read it this tick
        inv = 1. / (W + 1e-6)
        reader = live & (self.source[wid] == wid) & ~self.scripted
        give = self.q("channel_credit") * self.ate * reader
        pay = give * (self.qbuf * (fresh * inv)[wid]).sum(1)
        if self.lossy_credit:
            receipt = self._lossy_receipt(give[:, None] * self.qbuf * inv[wid], writer)
            self._add("dissipated", pay - receipt)  # what the way lost
        else:
            price = self._scatter_rows(give[:, None] * self.qbuf * inv[wid])  # (B, 32): per unit of weight
            receipt = (self.wbuf_prev * writer[:, None] * price[wid]).sum(1)
        self.energy += receipt - pay
        self.credited.copy_(receipt)
        # the credit is paid wherever the writer is: what reaches the source that is off this way (§14.7)
        self.obs["credit_in_off"] += (receipt * at_off).double().view(B, self.N).sum(1)
        self.ledger["credit"] += pay.double().view(B, self.N).sum(1)
        self._count("credit", receipt > 0)
        over = (self.energy - self.cq("storage")).clamp_min(0) * self.alive
        self.energy -= over
        self.R.view(-1).add_(self._scatter(wid * G + self.node, over, B * G))


    SCHEDULE = 4096

    def _patches(self, P, seed):
        """P patches along the way from A to B (§17.2) and the draw of which is on in each period."""
        if P < 2:
            raise ValueError("patches: 0, or at least 2")
        L = len(self.path_full) - 1
        at = [round(k * L / (P - 1)) for k in range(P)]
        masks = [globals()["ball"](self.full, self.path_full[h], self.ph.source_radius)[self.full_index] for h in at]
        masks[0], masks[-1] = self.src_a.clone(), self.src_b.clone()
        inject = torch.stack([m.float() / m.sum() for m in masks])
        g = torch.Generator().manual_seed(int(hashlib.sha256(f"patches {seed}".encode()).hexdigest()[:8], 16))
        self.patch_masks = torch.stack(masks)
        self.patch_inject = inject
        self.patch_schedule = torch.randint(P, (self.SCHEDULE,), generator=g).to(self.dev)
        self.source_node = self.patch_masks.any(0)
        self.source_i8 = self.source_node.to(torch.int8)
        self.geometry["patches"] = [int(self.path_ab[h]) for h in at]

    def patch_on(self):
        """(1,): the patch that is on now (no host read)."""
        return self.patch_schedule.index_select(0, ((self.clock // self.ph.period) % self.SCHEDULE).view(1))

    def place_b(self, hops):
        """Puts source B around the node `hops` moves from A's seed along a shortest way to B's (§14.9), in place: the
        captured ticks read the new source. B's stock where it was stays and decays; nobody is moved."""
        if not 1 <= hops < len(self.path_ab):
            raise ValueError(f"B stands 1 to {len(self.path_ab) - 1} hops from A")
        ball = globals()["ball"](self.full, self.path_full[hops], self.ph.source_radius)[self.full_index]
        if bool((ball & self.src_a).any()):
            raise ValueError(f"at {hops} hops B's nodes would be A's")
        self.src_b.copy_(ball)
        self.source_node.copy_(self.src_a | self.src_b)
        self.inject_b.copy_(self.src_b.float() / self.src_b.sum())
        self.source_i8.copy_(self.source_node.to(torch.int8))
        self.geometry["b_hops"] = hops

    def _random_node(self, u):
        """Who is put back where its parent's node is full lands in the habitat, never outside the world (§14.6). The
        first population is drawn before the habitat exists: the founders' groups place it (life.founders_nodes)."""
        if not hasattr(self, "hnodes"):
            return super()._random_node(u)
        H = self.hnodes.numel()
        return self.hnodes[(u * H).long().clamp_max(H - 1)]

    def _lossy_receipt(self, rows, writer, chunk=8):
        """What each writer receives when the credit loses by distance: each reader's price per unit of weight,
        summed per world and node in fixed point, carried to every writer's node by what arrives of it, in exact
        integer sums (deterministic whatever the batch)."""
        B, wid = self.B, self.wid
        H = self.hnodes.numel()
        at = self.hidx[self.node].clamp_min(0)
        idx = ((wid * H + at)[:, None] * 32 + torch.arange(32, device=self.dev)).view(-1)
        acc = torch.zeros(B * H * 32, device=self.dev, dtype=torch.long)
        acc.index_add_(0, idx, (rows * FX).round().long().view(-1))
        if self.kernels:
            from . import fused
            price = (acc.double() / FX).float().view(B, H, 32)
            has = (acc.view(B, H, 32) != 0).any(2).to(torch.int8)
            arrive = fused.carry(price, has, self.credit_hops, self.credit_logkeep)
            return (self.wbuf_prev * writer[:, None] * arrive[wid, at]).sum(1)
        price = (acc.double() / FX).view(B, H, 32)  # per reader's node
        if not hasattr(self, "credit_reach"):  # (B, H, H): what is left from reader's node to writer's
            hops = self.credit_hops.long()
            self.credit_reach = torch.where(hops[None] >= 0, self.credit_keep[:, None, None] ** hops.clamp_min(0)[None],
                                            0.)
        out = torch.zeros(B, H, 32, device=self.dev, dtype=torch.long)
        for r in range(0, H, chunk):
            part = self.credit_reach[:, r:r + chunk, :, None] * price[:, r:r + chunk, None, :]
            out += (part * FX).round().long().sum(1)
        arrive = (out.double() / FX).float()  # (B, H, 32): at each writer's node, per unit of weight
        return (self.wbuf_prev * writer[:, None] * arrive[wid, at]).sum(1)

    def company(self):
        """(others on one's node, others on one's node and the nodes next to it, capped at company_cap) per slot, as
        the living were counted at this tick's decisions (§17)."""
        G, wid, node = self.G, self.wid, self.node
        count = self.count.view(self.B, G)
        here = (count[wid, node] - 1).clamp_min(0)
        nb = self.g.nbr[node]
        around = (count[wid[:, None], nb] * (self.g.valid[node] & (nb != node[:, None]))).sum(1)
        return here, (here + around).clamp_max(self.ph.company_cap)

    FP = 2. ** 16  # the presence field's fixed point: footprints and attenuations, each to 1 / 2^16

    def _attenuation(self, scale, radius):
        """The attenuation exp(-hops / scale) between every two habitat nodes within `radius` hops (either way), in
        fixed point, as a sparse matrix (exact sums: integers below 2^53 in float64), and what it is at 0 and 1 hop."""
        hops = habitat_hops(self.g, self.habitat)
        hops = torch.where(hops < 0, 1 << 30, hops)
        d = torch.minimum(hops, hops.T)
        del hops
        n, m = (d <= radius).nonzero(as_tuple=True)
        att = lambda h: torch.round(torch.exp(-h.double() / scale) * self.FP)
        K = torch.sparse_coo_tensor(torch.stack([n, m]), att(d[n, m]), (self.G, self.G)).coalesce().to_sparse_csr()
        return K, att(torch.arange(2, device=self.dev))

    def _spread(self, K, rows, cols):
        """(B * G, cols) per node of per-slot fixed-point rows (M, cols) summed at each one's node and spread by K."""
        B, G = self.B, self.G
        P = torch.zeros(B * G, cols, device=self.dev, dtype=torch.float64).index_add_(0, self.wid * G + self.node, rows)
        return (K @ P.view(B, G, cols).permute(1, 0, 2).reshape(G, B * cols)).view(G, B, cols).permute(1, 0, 2) \
            .reshape(B * G, cols)

    def _local(self):
        """The local channel (§17.13): what each one reads within its reach, its own footprint taken out."""
        S = self.ph.shared_slots
        wid = self.wid
        # who has not decided yet (born or put back this tick) has said nothing: its slot's outputs are a dead one's
        # (§18, the external review of 29/11)
        live = (self.alive & self.running[wid] & self.local[wid] & (self.age > 0)).double()
        wk, _ = self.keys(self.species, self.code.clamp(-1, 1))
        said = torch.tanh(self.out[:, PUBLISH + 1:PUBLISH + 5])
        w = torch.round(wk[:, :S].double() * self.FP) * live[:, None]
        sv = torch.round((wk[:, :S, None] * said[:, None, :]).double() * self.FP) * live[:, None, None]
        rows = torch.cat([w, sv.reshape(-1, S * 4)], 1)
        L = self._spread(self.local_K, rows, S * 5)
        here = (L[wid * self.G + self.node] - self.local_att[0] * rows) / (self.FP * self.FP)
        self.local_w.zero_()
        self.local_s.zero_()
        self.local_w[:, :S] = here[:, :S].float() * live[:, None].float()
        self.local_s[:, :S] = here[:, S:].reshape(-1, S, 4).float() * live[:, None, None].float()

    def _presence_kernel(self, seed):
        """The presence field's attenuation (presence_range, presence_radius) and the kinship projection."""
        ph = self.ph
        self.pres_K, self.pres_att = self._attenuation(ph.presence_range, ph.presence_radius)
        g = torch.Generator().manual_seed(seed + 0x6B1)
        self.pres_kin = (torch.randn(CODE, 2, generator=g) / (math.sqrt(CODE) * ph.code0)).to(self.dev)

    def footprint(self):
        """(M, 4) each one's footprint in fixed point (0 where nobody lives)."""
        live = (self.alive & self.running[self.wid]).double()
        kin = torch.tanh(self.code @ self.pres_kin)
        if self.ph.presence_mark == "eating":
            second = self.ate / (self.cq("uptake") * self.cq("uptake_efficiency"))
        elif self.ph.presence_mark == "energy":
            second = self.energy / self.cq("storage")
        else:
            raise ValueError("presence_mark: energy or eating")
        phi = torch.stack([torch.ones_like(self.energy), second.clamp(0, 1), kin[:, 0], kin[:, 1]], 1)
        return torch.round(phi.double() * self.FP) * live[:, None]

    def _presence(self):
        """The presence field this tick (§17.8) and what each one perceives of it, its own footprint taken out."""
        B, G, N, wid, node = self.B, self.G, self.N, self.wid, self.node
        phi = self.footprint()
        P = torch.zeros(B * G, 4, device=self.dev, dtype=torch.float64).index_add_(0, wid * G + node, phi)
        # field[b, n] = sum over m of K[n, m] P[b, m]: one sparse product for every world and value
        F = (self.pres_K @ P.view(B, G, 4).permute(1, 0, 2).reshape(G, B * 4)).view(G, B, 4).permute(1, 0, 2)
        F = F.reshape(B * G, 4)
        own = (wid * G + node)
        nb = self.g.nbr[node]
        cand = torch.cat([nb, node[:, None]], 1)
        valid = torch.cat([self.g.valid[node] & self.habitat[nb], torch.ones_like(node[:, None], dtype=torch.bool)], 1)
        selfw = torch.where(cand == node[:, None], self.pres_att[0], self.pres_att[1])  # one's own reach there
        mass = F[wid[:, None] * G + cand, 0] - phi[:, None, 0] * selfw  # others' mass at each place, exact
        fed = F[wid[:, None] * G + cand, 1] - phi[:, None, 1] * selfw  # their energy there, exact
        unit = self.FP * self.FP
        on = (self.cw["presence"][wid] > 0) & self.alive & ~self.blind[wid]  # a blind world perceives none of it
        f = self.cw["presence_fed"][wid].double()[:, None]
        cue = (1 - f) * mass.clamp_min(0) + f * fed.clamp_min(0)
        logm = torch.log(cue / unit + 1e-3).float()
        self.pres_cand.copy_(torch.where(on[:, None] & valid, logm, 0.))
        here = F[own] - phi * self.pres_att[0]  # others, at one's own node
        m = here[:, 0].clamp_min(0)
        others = torch.log1p(m / unit)
        energy = torch.where(m > 0, here[:, 1] / m.clamp_min(1), 0.)
        kin_others = torch.where(m[:, None] > 0, here[:, 2:] / m.clamp_min(1)[:, None], 0.)
        kin_self = phi[:, 2:] / self.FP
        kin = (kin_others * kin_self).sum(1)
        best = torch.where(valid[:, :-1], mass[:, :-1], 0.).max(1).values.clamp_min(0)
        rise = torch.log1p(best / unit) - others
        x = torch.stack([others, energy, kin, rise], 1).float()
        senses = self.cw["presence_senses"][wid][:, None]
        x = x * (torch.arange(4, device=self.dev)[None, :] < senses).float()
        self.pres.copy_(torch.where(on[:, None], x, 0.))

    def _scatter_rows(self, rows):
        """(M, 32) rows summed per world in fixed point: (B, 32)."""
        idx = (self.wid[:, None] * 32 + torch.arange(32, device=self.dev)).view(-1)
        acc = torch.zeros(self.B * 32, device=self.dev, dtype=torch.long)
        acc.index_add_(0, idx, (rows * FX).round().long().view(-1))
        return (acc.float() / FX).view(self.B, 32)

    def commit(self):
        """What was published this tick joins the shared state, over what the state keeps of the last (§17.5)."""
        keep = torch.where(self.running, self.pw["shared_decay"], 1.)
        self.shared_s.mul_(keep[:, None, None]).add_(self.acc_s_fx.float() / FX)
        self.shared_w.mul_(keep[:, None]).add_(self.acc_w_fx.float() / FX)
        self.acc_s_fx.zero_()
        self.acc_w_fx.zero_()
        self.wbuf_prev.copy_(self.wbuf)
        self.wuid_prev.copy_(self.wuid)

    def give(self, live):
        """A fraction of its energy to a neighbouring node (or its own), shared by who lives there, into the node's
        stock if nobody does; a fraction is lost on the way; what goes above a store returns to the node's stock."""
        B, G, wid, out = self.B, self.G, self.wid, self.out
        Rv = self.R.view(-1)
        S = self.cq("storage")
        node = self.node
        gnode = wid * G + node
        K = self.g.nbr.shape[1]
        scripted_to = self.script_give_to.view(-1)[self._phase() * G + node]  # no host read in a captured tick
        fixed = self.scripted & self.script_gives & (scripted_to >= 0)
        give = torch.where(self.scripted, torch.where(fixed, self.script_give, 0.), torch.relu(torch.tanh(out[:, 1])))
        give = give * live
        amount = give * self.energy.clamp_min(0)
        cand = torch.cat([self.g.nbr[node], node[:, None]], 1)
        valid = torch.cat([self.g.valid[node], torch.ones_like(node[:, None], dtype=torch.bool)], 1) & self.habitat[cand]
        prior = torch.cat([self.g.w[node].clamp_min(1e-9).log(),
                           torch.full_like(node[:, None], math.log(1. / K), dtype=torch.float32)], 1)
        cg = wid[:, None] * G + cand
        fv = self.field.view(-1, 2)
        score = (out[:, 6:7] * Rv[cg] + out[:, 7:8] * self.emean[cg] + out[:, 8:9] * fv[cg, 0] + prior
                 - 1e9 * (~valid).float())
        u = self._u(S_TRANSFER, self.rkey, K + 1).clamp(1e-9, 1 - 1e-7)
        target = cand.gather(1, (score - (-u.log()).log()).argmax(1, keepdim=True)).squeeze(1)
        # a scripted gift goes only along an edge (or to its own node): an impossible destination gives nothing
        legal = ((cand == scripted_to[:, None]) & valid).any(1)
        give = torch.where(fixed & ~legal, 0., give)
        target = torch.where(fixed, scripted_to, target)
        if self.roles_on:  # what a reference role forces (SPEC-COLONIA-EN-RED §8): only along an edge, or here
            fg = self.force_give_to
            forced = fg > -2
            flegal = ((cand == fg[:, None]) & valid).any(1)
            give = torch.where(forced, torch.where((fg >= 0) & flegal, self.force_give, 0.), give) * live
            target = torch.where(forced & (fg >= 0) & flegal, fg, target)
        way = ((cand == target[:, None]) & valid).float().argmax(1)  # which of one's K + 1 ways the gift takes
        if self.blocking:  # a cut (§7): the gift does not leave, and the donor keeps what it would have given
            give = torch.where(self.edge_block.view(-1)[gnode * (K + 1) + way], 0., give)
        amount = give * self.energy.clamp_min(0)
        if self.conducting:  # a conduit conducts as far as it is kept (SPEC-COLONIA-HUESPED §3)
            flow = torch.zeros(B * G * (K + 1), device=self.dev).index_add_(0, gnode * (K + 1) + way, amount)
            self.conduct.view(-1).mul_(1 - 1 / self.conduct_tau).add_(flow / self.conduct_tau)
        self.energy -= amount
        loss = self.cq("transfer_loss")
        self._add("dissipated", loss * amount)
        if self.origin_on:
            carry = self._ogive(amount, target, way, loss, K)
        arriving = self._scatter(wid * G + target, (1 - loss) * amount, B * G)
        self.inflow += arriving
        self.obs["given"] += amount.double().view(B, self.N).sum(1)
        self.obs["gift_in_off"] += (arriving.view(B, G) * self.off_region()[None, :]).double().sum(1)
        self.given_total += amount
        residents = torch.zeros(B * G, device=self.dev, dtype=torch.long).index_add_(0, gnode, live.long())
        received = torch.where(live, (arriving / residents.clamp_min(1))[gnode], 0.)
        self.energy += received
        Rv.add_(torch.where(residents == 0, arriving, 0.))
        over = (self.energy - S).clamp_min(0) * live
        if self.origin_on:  # what arrives carries its classes, shared as the energy is; what overflows, the receiver's
            at = torch.zeros(B * G, NCLS, device=self.dev, dtype=torch.float64).index_add_(0, wid * G + target, carry)
            self.orig += torch.where(live[:, None], at[gnode] / residents.clamp_min(1)[gnode, None], 0.)
            OR = self.orig_R.view(B * G, NCLS)
            OR.add_(torch.where((residents == 0)[:, None], at, 0.))
            relayed = at[:, O_OUT + 1:O_BODY].sum(1) > 0
            self.relay_t.copy_(torch.where(live & relayed[gnode], self.clock, self.relay_t))
            self.relay_tR.view(-1).copy_(torch.where((residents == 0) & relayed, self.clock, self.relay_tR.view(-1)))
            ov = over.double()[:, None] * self._ofrac(self.orig)
            self.orig -= ov
            OR.index_add_(0, gnode, ov)
            self.recv_total += received
        self.energy -= over
        Rv.add_(self._scatter(gnode, over, B * G))
        self.given.copy_(torch.where(live, give, self.given))
        self.received.copy_(torch.where(live, received, self.received))

    def signal(self, emit):
        """Signals: deposit, decay, diffusion (as in the parasite world, §5.4)."""
        B, G = self.B, self.G
        gnode = self.wid * G + self.node
        dep = torch.stack([self._scatter(gnode, emit[:, 0], B * G), self._scatter(gnode, emit[:, 1], B * G)], 1)
        if self.kernels:
            from parasite_world import fused as pfused
            pfused.diffuse(self, dep)
            return
        self.field += dep
        f = self.field.view(B, G, 2)
        spread = (f[:, self.g.nbr.view(-1)].view(B, G, -1, 2) * self.g.w[None, :, :, None]).sum(2)
        dec, dif = self.pw["signal_decay"][:, None, None], self.pw["signal_diffusion"][:, None, None]
        self.field.copy_(((1 - dec) * ((1 - dif) * f + dif * spread)).reshape(B * G, 2))

    def move(self, live):
        """Moves (§5.3): a Gumbel choice among the neighbours, by the stock and the signals there; then memory."""
        G, wid, out = self.G, self.wid, self.out
        Rv = self.R.view(-1)
        fv = self.field.view(-1, 2)
        node = self.node
        K = self.g.nbr.shape[1]
        self._recount()
        will = torch.sigmoid(out[:, 0]) > self._u(S_WILL, self.rkey)
        scripted_to = self.script_move_to.view(-1)[self._phase() * G + node]
        go = self.scripted & self.script_moves & (scripted_to >= 0) & (self.clock >= self.script_depart)
        will = torch.where(self.scripted, go, will)
        nbrs = self.g.nbr[node]
        ok = self.g.valid[node] & self.habitat[nbrs]
        if self.ph.move_choice == "place":
            cand = torch.cat([nbrs, node[:, None]], 1)
            ok = torch.cat([ok, torch.ones_like(ok[:, :1])], 1)
            w = self.g.w[node].clamp_min(1e-9) * ok[:, :K]
            edge = torch.cat([(w / w.sum(1, keepdim=True).clamp_min(1e-9)).clamp_min(1e-9).log(), -out[:, 0:1]], 1)
            K = K + 1
        else:
            cand = nbrs
            edge = self.g.w[node].clamp_min(1e-9).log()
        cg = wid[:, None] * G + cand
        sense = fv[cg]  # (M, K, 2): the signals where one could go
        if self.signal_log:
            floor = self.cq("signal_log")[:, None, None]
            sense = torch.where(floor > 0, (sense.clamp_min(0) + floor).log(), sense)
        score = (out[:, 13:14] * Rv[cg] + out[:, 14:15] * sense[:, :, 0] + out[:, 15:16] * sense[:, :, 1] + edge
                 - 1e9 * (~ok).float())
        if self.presence_on:  # §17.8: towards (or away from) the others, by the field less one's own footprint
            others = self.pres_cand if self.ph.move_choice == "place" else self.pres_cand[:, :-1]
            score = score + out[:, MOVE_OTHERS:MOVE_OTHERS + 1] * others * self.cq("presence_move")[:, None]
        u = self._u(S_MOVE, self.rkey, K).clamp(1e-9, 1 - 1e-7)
        target = cand.gather(1, (score - (-u.log()).log()).argmax(1, keepdim=True)).squeeze(1)
        if self.ph.move_choice == "place":
            will = torch.where(self.scripted, will, torch.ones_like(will))
        go = go & ((nbrs == scripted_to[:, None]) & ok[:, :nbrs.shape[1]]).any(1)  # a scripted move needs an edge
        will = torch.where(self.scripted, go, will)
        target = torch.where(go, scripted_to, target)
        if self.roles_on:  # a role's move (SPEC-COLONIA-EN-RED §8), along an edge
            fm = self.force_move_to
            forced = fm > -2
            fgo = forced & (fm >= 0) & ((nbrs == fm[:, None]) & ok[:, :nbrs.shape[1]]).any(1)
            will = torch.where(forced, fgo, will)
            target = torch.where(fgo, fm, target)
        moved = self._admit(will & live & (target != node) & self.habitat[target], wid * G + target)
        prev = node.clone() if self.origin_on else None  # `node` is self.node, which moves below
        self.occ.index_add_(0, wid * G + node, -moved.int())
        self.occ.index_add_(0, wid * G + target, moved.int())
        self.node.copy_(torch.where(moved, target, node))
        mc = self.q("move_cost") * moved
        if self.lawful:  # §16: moving a body loses what a gift loses a hop, on all the body moves
            m0 = self.cq("structure")
            mc = torch.where(m0 > 0, self.cq("transfer_loss") * (m0 + self.energy.clamp_min(0)), mc) * moved
        if self.drafting:  # §18.2: the others making the same move this tick
            Kc = cand.shape[1]
            way = (cand == target[:, None]).float().argmax(1)
            key = (wid * G + node) * Kc + way
            same = torch.zeros(self.B * G * Kc, device=self.dev, dtype=torch.long).index_add_(0, key, moved.long())
            mc = mc / (1 + self.cq("draft") * (same[key] - 1).clamp_min(0).float())
        self.energy -= mc
        if self.origin_on:
            self._opay("costs", mc)
            self.oobs["costs_role"].view(-1).index_add_(0, wid * 16 + self.role, mc.double())
            self._omove(moved, prev, target)
        into = moved & self.off_region()[target] & ~self.off_region()[node]
        self.obs["carried_in_off"] += (self.energy * into).double().view(self.B, self.N).sum(1)
        self._add("costs", mc)
        self._count("moves", moved)
        self.mem.copy_(torch.where(live[:, None], torch.tanh(out[:, 9:13]), self.mem))

    def _birth(self, ok, slot, node, energy, species, code, eta, explore, parent, lineage):
        """World._birth, and what the instruments of SPEC-COLONIA-EN-RED keep of a newborn: its energy's classes (its
        parents', in the share it got; the bootstrap's if it was put back), its parent's role, where it settled."""
        if not (getattr(self, "origin_on", False) or getattr(self, "roles_on", False)):
            return super()._birth(ok, slot, node, energy, species, code, eta, explore, parent, lineage)
        M = self.M
        src = torch.full((M + 1,), -1, device=self.dev, dtype=torch.long)
        src.scatter_(0, torch.where(ok, slot, M), torch.arange(M, device=self.dev))
        p = src[:M].clamp_min(0)
        spawn = self._birth_ctx == "spawn"
        crossing = isinstance(code, dict) and code.get("block") is not None
        if self.origin_on:
            okd = ok.double()[:, None]
            if spawn:  # a bootstrap's newcomer: injected
                child = torch.zeros(M, NCLS, device=self.dev, dtype=torch.float64)
                child[:, O_BOOT] = energy.double() * ok
                self.oled["supplied"][:, 2] += (energy.double() * ok).view(self.B, self.N).sum(1)
            elif crossing:  # a quarter of each parent's energy (World._reproduce)
                j = code["b"]
                child = (self.orig + self.orig[j]) / 4 * okd
                keep = 1 - .25 * (ok | self._mark(j, ok)).double()
                self.orig.mul_(keep[:, None])
            else:  # half the parent's
                child = self.orig / 2 * okd
                self.orig.mul_(1 - .5 * okd)
        role = self.role.clone()
        new = super()._birth(ok, slot, node, energy, species, code, eta, explore, parent, lineage)
        put = lambda t, v: t.copy_(torch.where(new.view(-1, *([1] * (t.dim() - 1))), v, t))
        put(self.role, torch.zeros_like(role) if spawn else role[p])
        put(self.loaded, torch.zeros_like(self.loaded))
        put(self.anchor, self.node)
        put(self.anchor_t, self.clock.expand(M))
        put(self.ate_total, torch.zeros_like(self.ate_total))
        put(self.relay_t, self.relay_t[p])
        put(self.recv_total, torch.zeros_like(self.recv_total))
        if self.origin_on:
            put(self.orig, child[p])
            if not spawn:
                inside = new & self.basal_region[self.node]
                self.oobs["births_region"] += inside.double().view(self.B, self.N).sum(1)
                self.oobs["births_region_c"] += (self.orig * inside.double()[:, None]).view(self.B, self.N, NCLS).sum(1)
                self.oobs["births_role"].view(-1).index_add_(0, self.wid * 16 + role[p], new.double())
        return new

    def reproduce(self, live):
        """Reproduction, as in the parasite world; what a parent hands over is recorded apart, and a newborn's mark
        for learning is its first energy."""
        before = self.energy.clone()
        self._reproduce(live)
        self.repro_given += torch.where(live, before - self.energy, 0.)
        newborn = self.alive & ~live & (self.age == 0)
        if self.lawful:  # §16: of what the parents handed over, m0 / build_efficiency is the child's structure
            m0 = self.cq("structure")
            build = torch.where(newborn & (m0 > 0), m0 / self.cq("build_efficiency"), 0.)
            if self.origin_on:
                share = (build.double() / self.energy.double().clamp_min(1e-12))[:, None]
                part = self.orig * share
                self.orig_S.copy_(torch.where((build > 0)[:, None], part * (m0.double() / build.double().clamp_min(
                    1e-12))[:, None], self.orig_S))
                self._oledger("dissipated", part - torch.where((build > 0)[:, None], self.orig_S, 0.))
                self.orig -= part
            self.energy -= build
            self._add("dissipated", torch.where(build > 0, build - m0, 0.))
        self.e_mark.copy_(torch.where(newborn, self.energy, self.e_mark))
        self.repro_given.copy_(torch.where(newborn, 0., self.repro_given))
        self.given_total.copy_(torch.where(newborn, 0., self.given_total))
        self.given.copy_(torch.where(newborn, 0., self.given))
        self.received.copy_(torch.where(newborn, 0., self.received))

    def die(self, live):
        """Ageing and deaths; no repopulation."""
        self.age += live.long()
        dead = live & ((self.energy <= 0) | (self.age >= self.q("age_max")))
        natural = dead
        if self.company_physics:  # the predator (§17): taken, with what it had (lost, as a death is)
            taken = live & ~dead & (self._u(S_HAZARD, self.rkey) < self.cq("hazard") / (1 + self.company()[1].float()))
            self._count("taken", taken)
            dead = dead | taken
        if self.lawful:  # §16: a body that dies goes back to its node, its debt paid from its structure
            m0 = self.cq("structure")
            law = (m0 > 0) & dead
            back = torch.where(law & natural, m0 + self.energy, 0.)
            self._add("debt", (-back).clamp_min(0))
            back = back.clamp_min(0)
            self.R.view(-1).add_(self._scatter(self.wid * self.G + self.node, back, self.B * self.G))
            self._add("lost", torch.where(law, torch.where(natural, 0., m0 + self.energy), self.energy) * dead)
            if self.origin_on:
                body = self.orig + self.orig_S
                ok = (law & natural & (m0 + self.energy > 0))[:, None]
                self.orig_R.view(-1, NCLS).index_add_(0, self.wid * self.G + self.node,
                                                       torch.where(ok, body, 0.))
                self._oledger("lost", torch.where(ok, 0., torch.where(law[:, None], body, self.orig)) *
                              dead.double()[:, None])
                self.orig.mul_((~dead).double()[:, None])
                self.orig_S.mul_((~dead).double()[:, None])
        else:
            self._add("lost", self.energy * dead)
            if self.origin_on:
                self._oledger("lost", self.orig * dead[:, None])
                self.orig.mul_((~dead).double()[:, None])
        self.obs["given_by_dead"] += (self.given_total * dead).double().view(self.B, self.N).sum(1)
        self.alive &= ~dead
        self.occ.index_add_(0, self.wid * self.G + self.node, -dead.int())
        self._count("deaths", dead)
        # a role, a script, are the individual's (SPEC-COLONIA-EN-RED §8): they go with it, not with its slot
        self.role.masked_fill_(dead, 0)
        self.scripted.masked_fill_(dead, False)
        self.script_moves.masked_fill_(dead, False)
        self.script_gives.masked_fill_(dead, False)
        if self.repopulating:
            alive = self.alive.view(self.B, self.N).long().sum(1)
            self._birth_ctx = "spawn"
            unspawned = self.alive.clone()
            self._spawn((self.pw["minimum"].long() - alive).clamp_min(0), self.ph.repopulation == "random")
            self._birth_ctx = "reproduce"
            fresh = self.alive & ~live & (self.age == 0)
            topup = (self.ph.bootstrap_energy * self.cq("storage") - self.energy) * fresh
            self.energy += topup
            self._add("injected", topup)
            if self.origin_on:
                self.orig[:, O_BOOT] += topup.double()
                self.oled["supplied"][:, 2] += topup.double().view(self.B, self.N).sum(1)
            if self.lawful:  # a newcomer's structure is put in with it (a child born this tick paid for its own)
                m0 = torch.where(self.alive & ~unspawned, self.cq("structure"), 0.)
                self._add("injected", m0)
                if self.origin_on:
                    self.orig_S[:, O_BOOT] += m0.double()
                    self.oled["supplied"][:, 2] += m0.double().view(self.B, self.N).sum(1)
            self.e_mark.copy_(torch.where(fresh, self.energy, self.e_mark))
            for t in (self.repro_given, self.given_total, self.given, self.received):
                t.copy_(torch.where(fresh, 0., t))

    def decay(self):
        """The resource decays where nobody eats it."""
        gone = self.R * self.cw["resource_decay"][:, None]
        self.R -= gone
        self.ledger["dissipated"] += gone.double().sum(1)
        if self.origin_on:
            lost = self.orig_R * self.cw["resource_decay"].double()[:, None, None]
            self.orig_R -= lost
            self.oled["dissipated"] += lost.sum(1) @ self.ocat

    def learn_in_life(self, live):
        """Along the exploration, by the private balance of the window (§5.4)."""
        ph, wid = self.ph, self.wid
        if self.kernels:  # the trace was kept by the decision's kernel; the update leaves at once outside its window
            if ph.learn_every:
                from . import fused
                fused.learn(self)
            return
        self.ztrace.copy_(torch.where(live[:, None], self.q("trace_decay")[:, None] * self.ztrace + self.eps,
                                      self.ztrace))
        if ph.learn_every:
            due = (self.clock + 1) % ph.learn_every == 0
            r = self.learning_signal()
            learn = (self.learn[wid] & self.alive & due)[:, None]
            dc = self.eta[:, None] * (r - self.base_r)[:, None] * self.ztrace
            self.code.copy_(torch.where(learn, (self.code + dc).clamp(-1, 1), self.code))
            rate = self.q("baseline_rate")
            self.base_r.copy_(torch.where(self.alive & due, (1 - rate) * self.base_r + rate * r, self.base_r))
            self.ztrace.copy_(torch.where(due, 0., self.ztrace))
            self.e_mark.copy_(torch.where(due, self.energy, self.e_mark))
            self.repro_given.copy_(torch.where(due, 0., self.repro_given))

    def learning_signal(self):
        """The private balance of each individual over its learning window (§5.4): its energy now against its mark,
        with what it handed to offspring and crossings given back (reproducing is not a loss)."""
        return self.energy - self.e_mark + self.repro_given

    # --- observables -----------------------------------------------------------------------------------------
    def regions_census(self):
        """Per world: the living and their energy in source A, source B and elsewhere; the resource in each."""
        B, N, G = self.B, self.N, self.G
        al = self.alive.view(B, N)
        node = self.node.view(B, N)
        e = torch.where(al, self.energy.view(B, N), 0.)
        out = {}
        for name, mask in (("a", self.src_a), ("b", self.src_b), ("between", ~self.source_node)):
            inside = al & mask[node]
            out[name] = dict(alive=inside.sum(1).tolist(), energy=(e * inside).sum(1).tolist(),
                             resource=(self.R * mask[None, :]).sum(1).tolist())
        return out
