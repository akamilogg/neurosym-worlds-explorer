"""parasite-world@1: populations living on a frozen host (SPEC-ECOSISTEMA-PARASITOS §5-§7, §17).

B worlds share one host batch and one task; each world has its own population in N slots of fixed
capacity. State is flat over B*N slots; `wid` gives each slot's world. Everything stays in tensors.

A tick (§17.11) never asks the device anything: every birth, crossing, move and death is computed with masks of
fixed size, and every random draw is a function of (seed, tick, who draws, what for), so a whole tick - the
decisions, the host's forward with its hooks and everything after it - is one CUDA Graph, and two copies of a
world draw the same randomness.
"""
from dataclasses import dataclass, asdict, fields

import torch

from .genome import CODE, MSG, P, SLOTS, Generator, mix32

BIG = 1 << 62
MUTED = 32  # species silenced at once at most (§17.6)


def _triton_available():
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class Physics:
    capacity: int = 16384
    initial: int = 8192
    minimum: int = 2048
    node_cap: int = 4
    species: int = 16
    energy0: float = 1.0
    # Costs per tick; a task is ~100 ticks, so a fresh individual lives ~500 tasks without income (§17.3).
    metabolism: float = 4e-6
    act_cost: float = 2e-6
    move_cost: float = 2e-5
    signal_cost: float = 2e-6
    publish_cost: float = 2e-6
    a_max: float = 2.0
    beta: float = 0.05
    rep_threshold: float = 2.0
    cross_threshold: float = 1.5
    age_max: int = 200000
    signal_decay: float = 0.1
    signal_diffusion: float = 0.2
    trace_decay: float = 0.95
    task_energy: float = 500.0
    baseline_rate: float = 0.1
    mutation: float = 0.02
    new_species: float = 0.001
    eta0: float = 0.05
    explore0: float = 0.05
    code0: float = 0.3
    climate_rate: float = 0.01
    # "offspring": below the minimum, mutated children of survivors chosen uniformly (random newcomers only if none
    # survive); "fitness": the same, parents chosen in proportion to their energy (§17.8); "random": newcomers with
    # random species and code, as before §17.3; "none": no repopulation (a world may die out: SPEC-MUNDO-COLONIAS).
    repopulation: str = "offspring"
    # The shared state of §17.5: slots in use (at most SLOTS) and how much of it a token keeps from the last.
    shared_slots: int = 8
    shared_decay: float = 0.0
    # §17.7: the share of each actor's contribution that flows back through the shared state to those who wrote
    # what it read, in proportion to their weight in the slots it read. 0 is the physics before §17.7.
    channel_credit: float = 0.5
    # §17.10: "cached", the prefix every task shares (the chat template's system message and the user turn's
    # opening) is read once by the host alone and its cache reused: the worlds do not live those tokens. "lived":
    # every token of every task is a tick, as before §17.10.
    system_prefix: str = "cached"

    def to_dict(self):
        return asdict(self)


# What every world of one batch shares (the shape of the state, the host's reading); every other parameter may be
# set per world (§17.11), so that conditions of one experiment live side by side in one batch.
STRUCTURAL = ("capacity", "node_cap", "species", "shared_slots", "repopulation", "system_prefix")
PER_WORLD = tuple(f.name for f in fields(Physics) if f.name not in STRUCTURAL)
# the parameters the kernels read, one row per world (fused.py reads them by these columns)
KERNEL_PARAMS = ("rep_threshold", "age_max", "a_max", "metabolism", "act_cost", "signal_cost", "publish_cost",
                 "trace_decay", "channel_credit", "mutation", "code0")


def describe(physics):
    """A batch's physics for a manifest: one value per parameter, or one per world where they differ."""
    phs = physics if isinstance(physics, (list, tuple)) else [physics]
    out = {}
    for f in fields(Physics):
        values = [getattr(p, f.name) for p in phs]
        out[f.name] = values[0] if all(v == values[0] for v in values) else values
    return out


# Each arm is a world's physics; the controls of §11 differ from "verdict" in one respect only.
# social: chemical signals and the shared state (C4 has neither).
ARMS = {
    "verdict": dict(shadow=False, noise=False, social=True, lamarck=True, learn=True),
    "c2": dict(shadow=True, noise=False, social=True, lamarck=True, learn=True),
    "c3": dict(shadow=False, noise=True, social=True, lamarck=True, learn=True),
    "c4": dict(shadow=False, noise=False, social=False, lamarck=True, learn=True),
    "c5": dict(shadow=False, noise=False, social=True, lamarck=False, learn=True),
    "c6": dict(shadow=False, noise=False, social=True, lamarck=True, learn=False),
    # selection without signals: the colony world's control where each one responds only to the food
    # (SPEC-MUNDO-COLONIAS §16.3)
    "c7": dict(shadow=False, noise=False, social=False, lamarck=True, learn=False),
}

# How a world decides within a tick (§17.5). delayed: before the host's forward, on last tick's climate, with
# no shared state. shared*: in the hook of its layer, on this token's activation, in one pass that reads the
# shared state and publishes to it. shared reads its own world's state; shared_silent publishes the same but
# reads nothing; shared_shuffled reads another world's state, live, in the same tick.
MODES = ("delayed", "shared", "shared_silent", "shared_shuffled")

# The streams of the keyed randomness: what a draw is for.
(S_EPS, S_NOISE, S_TWIN, S_WILL, S_MOVE, S_CROSS_BLOCK, S_CROSS_MUT, S_CROSS_ETA, S_CROSS_EXP, S_BIRTH_MUT,
 S_BIRTH_NEW, S_BIRTH_SP, S_BIRTH_CODE, S_BIRTH_ETA, S_BIRTH_EXP, S_REP_U, S_REP_NODE, S_REP_NODE2, S_REP_SP,
 S_REP_CODE, S_REP_MUT, S_REP_ETA, S_REP_EXP, S_SHADOW) = range(1, 25)


def pairs(cand, key):
    """Disjoint pairs of candidates sharing a key: (i, j) flat indices, each slot in at most one pair. (The tick
    uses World._pairs, the same pairing with masks of fixed size.)"""
    k = torch.where(cand, key, torch.full_like(key, BIG))
    sk, order = torch.sort(k, stable=True)
    n = sk.numel()
    if n < 2:
        e = order[:0]
        return e, e
    idx = torch.arange(n, device=key.device)
    start = torch.cat([torch.ones(1, dtype=torch.bool, device=key.device), sk[1:] != sk[:-1]])
    first = torch.where(start, idx, torch.zeros_like(idx)).cummax(0).values
    even = ((idx - first) % 2 == 0)[:-1]
    same = (sk[1:] == sk[:-1]) & (sk[:-1] < BIG)
    p = (even & same).nonzero().squeeze(1)
    return order[p], order[p + 1]


class World:
    def __init__(self, substrate, physics, arms, seed, device, fused=None, payoff="twin", modes="delayed"):
        self.g, self.dev = substrate, device
        self.arms = list(arms)
        unknown = [a for a in self.arms if a not in ARMS]
        if unknown or not self.arms:
            raise ValueError(f"Unknown arms {unknown}; known {sorted(ARMS)}")
        need_pair = any(ARMS[a]["shadow"] or ARMS[a]["noise"] for a in self.arms)
        if need_pair and "verdict" not in self.arms:
            raise ValueError("c2 and c3 shadow a verdict world: include one")
        self.paired = self.arms.index("verdict") if "verdict" in self.arms else 0
        B = len(self.arms)
        phs = list(physics) if isinstance(physics, (list, tuple)) else [physics] * B
        if len(phs) != B:
            raise ValueError("physics: one for all worlds or one per world")
        for name in STRUCTURAL:
            if any(getattr(p, name) != getattr(phs[0], name) for p in phs):
                raise ValueError(f"{name} is shared by every world of a batch")
        self.ph, self.physics = phs[0], phs
        physics = phs[0]
        N, G = physics.capacity, substrate.nodes
        self.B, self.N, self.G, self.L, self.H = B, N, G, substrate.L, substrate.H
        flag = lambda name: torch.tensor([ARMS[a][name] for a in self.arms], device=device)
        self.shadow, self.noise, self.social = flag("shadow"), flag("noise"), flag("social")
        self.lamarck, self.learn = flag("lamarck"), flag("learn")
        modes = [modes] * B if isinstance(modes, str) else list(modes)
        if len(modes) != B or any(m not in MODES for m in modes):
            raise ValueError(f"modes: one of {MODES} per world")
        if "shared_shuffled" in modes and B < 2:
            raise ValueError("shared_shuffled reads another world's state: at least two worlds")
        if physics.repopulation not in ("offspring", "fitness", "random", "none"):
            raise ValueError("repopulation is offspring, fitness, random or none")
        if not 1 <= physics.shared_slots <= SLOTS or any(not 0 <= p.shared_decay < 1 for p in phs):
            raise ValueError(f"shared_slots in 1..{SLOTS}, shared_decay in [0, 1)")
        if any(not 0 <= p.channel_credit <= 1 for p in phs):
            raise ValueError("channel_credit in [0, 1]")
        if physics.system_prefix not in ("cached", "lived"):
            raise ValueError("system_prefix is cached or lived")
        # every parameter that may differ per world, one value per world; per slot through q()
        self.pw = {name: torch.tensor([float(getattr(p, name)) for p in phs], device=device) for name in PER_WORLD}
        self._per_slot = {}
        self.credit = any(p.channel_credit > 0 for p in phs)
        self.modes = modes
        self.immediate = torch.tensor([m != "delayed" for m in modes], device=device)
        # whose shared state each world reads (-1: none), and whether it publishes to its own
        self.source = torch.tensor([b if m == "shared" else (b + 1) % B if m == "shared_shuffled" else -1
                                    for b, m in enumerate(modes)], device=device)
        self.writes = self.immediate & self.social
        self.source = torch.where(self.social, self.source, torch.full_like(self.source, -1))
        self.has_immediate = any(m != "delayed" for m in modes)
        self.gen = Generator(seed, device)
        self.seed, self.bases = seed, None
        if fused is None:
            fused = device.type == "cuda" and _triton_available()
        self.fused = fused
        # the population's kernels (pairs by the node's table, newborns): with the fused tick, or on their own in a
        # world whose tick is otherwise PyTorch (SPEC-MUNDO-COLONIAS)
        self.kernels = fused
        # the keyed draws on CUDA come from Philox (a Triton launch), whether or not the world's tick is fused, so a
        # reference world and a fused one on the same device are born and draw alike; elsewhere from a hash
        self.philox = device.type == "cuda" and _triton_available()
        pool = torch.Generator().manual_seed(seed + 2)
        self.species_pool = torch.randint(1, 2**31 - 1, (physics.species,), generator=pool).to(device)
        M = B * N
        self.M = M
        self.wid = torch.arange(M, device=device) // N
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, device=device, dtype=dtype)
        # The keyed randomness (§17.11): the tick's clock and each slot's key. A slot's key is its world's key times
        # N plus its place in the world, so a copy of a world given the same key draws exactly the same.
        self.seedkey = int(mix32(torch.tensor(seed * 2654435761 + 0x5BD1E995)))
        self.clock = z((), dtype=torch.long)
        self.seed_buf = z((), dtype=torch.long)
        self.wkey = torch.arange(B, device=device)
        self.rkey = z(M, dtype=torch.long)
        self.set_keys(self.wkey)
        self.alive = z(M, dtype=torch.bool)
        self.node, self.age = z(M, dtype=torch.long), z(M, dtype=torch.long)
        self.energy, self.eta, self.explore = z(M), z(M), z(M)
        self.species = z(M, dtype=torch.long)
        self.code, self.code_birth, self.ztrace = z(M, CODE), z(M, CODE), z(M, CODE)
        self.mem, self.read = z(M, 4), z(M, MSG)
        self.presence, self.gate = z(M), z(M)
        # silenced individuals (§17.6, the audit of the incentive): they read and act, but publish nothing and pay
        # nothing for publishing. The species silenced are kept on the device (-1: none) and their individuals,
        # newborns too, recomputed at every decision, so a captured tick sees what an audit sets.
        self.mute = z(M, dtype=torch.bool)
        self.muted = torch.full((MUTED,), -1, device=device, dtype=torch.long)
        self.last_a, self.elig, self.base_r, self.a = z(M), z(M), z(M), z(M)
        self.uid, self.parent, self.lineage = z(M, dtype=torch.long), z(M, dtype=torch.long), z(M, dtype=torch.long)
        self.born = z(M, dtype=torch.long)
        self.uid_next = torch.ones((), device=device, dtype=torch.long)
        self.field = z(B * G, 2)
        self.mu, self.var = z(B, G), torch.ones(B, G, device=device)
        self.norm, self.prev, self.raw = z(B, G), z(B, G), z(B, G)
        # Buffers the host's hooks read and write. They are only ever updated in place, so a CUDA Graph
        # captured over the host's forward keeps seeing them.
        self.delta = z(B, G)
        self.has_noise = any(ARMS[a]["noise"] for a in self.arms)
        self.noise_buf = z(B, G) if self.has_noise else None
        # The counterfactual of §7.2: against the host alone ("host") or against each world's noise twin
        # ("twin"), a row of its own that perturbs with a random direction at the same fraction of its own
        # bound as its world uses of its own, layer by layer and tick by tick.
        if payoff not in ("twin", "host"):
            raise ValueError("payoff is twin or host")
        self.payoff = payoff
        self.twins = payoff == "twin"
        self.twin_buf = z(B, G) if self.twins else None
        self.twin_running = torch.ones(B, dtype=torch.bool, device=device)
        self.twin_occupancy = z(B, self.L)
        self.scale, self.occupancy = torch.ones(B, self.L, device=device), z(B, self.L)
        self.running = torch.ones(B, dtype=torch.bool, device=device)
        self.out, self.eps = z(M, 18), z(M, CODE)
        # The shared state of §17.5, per world: SLOTS slots of MSG values, the weighted sum of what was published
        # (s) and the total weight (w); what this layer publishes accumulates apart and joins after the layer.
        self.shared_s, self.shared_w = z(B, SLOTS, MSG), z(B, SLOTS)
        self.acc_s, self.acc_w = z(B, SLOTS, MSG), z(B, SLOTS)
        # for the credit of §17.7: the slots' weight as each layer read them, and as the token started (what was
        # left of past tokens); and each slot's contribution to the eligibility of this tick
        self.w_read, self.w_start = z(B, self.L, SLOTS), z(B, SLOTS)
        self.contrib = z(M)
        # the same credit in the kernels: each reader's share of this token in what it read, each writer's weights,
        # each (world, layer, slot)'s price before the bound's scale, and what a writer at each layer is owed
        self.cov, self.wbuf = z(M), z(M, SLOTS)
        self.price, self.after = z(B, self.L, SLOTS), z(B, self.L, SLOTS)
        self.slot_mask = (torch.arange(SLOTS, device=device) < physics.shared_slots)
        # The perceptions before the hook, the residents of each (layer, world) sorted with their offsets, and
        # what each hook applied and read (published weight, read norm) over a task.
        self.x_pre = z(M, P)
        self.perm = torch.arange(M, device=device)
        self.offsets = torch.zeros(self.L * B + 2, device=device, dtype=torch.long)
        self.published, self.heard = z(B), z(B)
        self.phase, self.phase_buf = 0., z(1)
        self.applied = z(B, G)
        # the kernels' parameters, a row per world, and their buffers for the individual step
        self.ptab = torch.stack([self.pw[name] for name in KERNEL_PARAMS], 1).contiguous()
        self.deposit = torch.zeros_like(self.field)
        self.field_next = torch.zeros_like(self.field)
        # the sums that feed the dynamics, in 64-bit fixed point on CUDA (§17.15): the perturbation per node (2^-32),
        # this layer's publication (2^-32), the credit's price (2^-24), the signals' deposit (2^-32)
        self.delta_fx = z(B, G, dtype=torch.long)
        self.acc_s_fx, self.acc_w_fx = z(B, SLOTS, MSG, dtype=torch.long), z(B, SLOTS, dtype=torch.long)
        self.price_fx = z(B, self.L, SLOTS, dtype=torch.long)
        self.deposit_fx = z(B * G, 2, dtype=torch.long)
        self.published_fx, self.heard_fx = z(B, dtype=torch.long), z(B, dtype=torch.long)
        # how many live at each (world, node): counted at the start of each tick's population stage and kept up to date
        # through its moves, births and deaths (§17.11)
        self.occ = z(B * G, dtype=torch.int32)
        self.lamarck_i8 = self.lamarck.to(torch.int8)
        self.will_buf = z(M, dtype=torch.int8)
        self.target_buf = z(M, dtype=torch.long)
        self.ledger = {k: torch.zeros(B, device=device, dtype=torch.float64)
                       for k in ("injected", "paid_in", "paid_out", "costs", "lost", "forgiven")}
        self.counts = {k: torch.zeros(B, device=device, dtype=torch.long)
                       for k in ("births", "crossings", "deaths", "blocked", "injections", "moves")}
        self.inject(self.pw["initial"].long())

    # --- the clock, the keys, the randomness ---------------------------------------------------------
    @property
    def tick(self):
        return int(self.clock)

    @tick.setter
    def tick(self, value):
        self.clock.fill_(int(value))

    @property
    def next_uid(self):
        return int(self.uid_next)

    @next_uid.setter
    def next_uid(self, value):
        self.uid_next.fill_(int(value))

    @property
    def muted_species(self):
        kept = self.muted[self.muted >= 0]
        return kept if kept.numel() else None

    @muted_species.setter
    def muted_species(self, species):
        """The species silenced (§17.6), or None: written in place, never more than MUTED of them."""
        self.muted.fill_(-1)
        if species is not None:
            species = torch.as_tensor(species, device=self.dev).view(-1)
            if species.numel() > MUTED:
                raise ValueError(f"at most {MUTED} species silenced at once")
            self.muted[:species.numel()] = species

    def set_keys(self, wkey):
        """Each world's key (who it draws as); a copy of world b given b's key draws what b draws."""
        self.wkey.copy_(torch.as_tensor(wkey, device=self.dev))
        local = torch.arange(self.M, device=self.dev) % self.N
        self.rkey.copy_(self.wkey[self.wid] * self.N + local)

    def q(self, name):
        """A per-world parameter, per slot."""
        if name not in self._per_slot:
            self._per_slot[name] = self.pw[name][self.wid]
        return self._per_slot[name]

    def _u(self, stream, keys, cols=None):
        """Uniforms in (0, 1), a pure function of (seed, tick, key, stream, column): (n,) or (n, cols). On CUDA from
        Philox in one launch; elsewhere a hash (the two differ, each repeats itself)."""
        if self.philox:
            from . import fused
            return fused.draw(self, stream, keys, cols)
        base = mix32(self.clock * 0x9E3779B1 + (self.seedkey ^ (stream * 0x85EBCA6B)))
        h = mix32(base ^ mix32(keys))
        if cols is not None:
            idx = torch.arange(cols, device=self.dev, dtype=torch.long)
            h = mix32(h[:, None] ^ mix32(idx * 0x27D4EB2F + 0x165667B1))
        return ((h.double() + .5) / 4294967296.0).float()

    def _n(self, stream, keys, cols=None):
        """Standard normals by the same keys (Box-Muller; on CUDA, Philox's)."""
        if self.philox:
            from . import fused
            return fused.draw(self, stream, keys, cols, normal=True)
        u1 = self._u(stream, keys, cols).clamp_min(1e-12)
        u2 = self._u(stream + 1000, keys, cols)
        return (-2 * u1.log()).sqrt() * torch.cos(6.283185307179586 * u2)

    # --- bookkeeping -------------------------------------------------------------------------------
    def _add(self, name, values):
        """Adds to a ledger, per world, values per slot (zero where nothing happened); summed by rows, in a fixed
        order (§17.15)."""
        self.ledger[name] += values.double().view(self.B, self.N).sum(1)

    def _count(self, name, mask):
        self.counts[name].index_add_(0, self.wid, mask.long())

    def total_energy(self):
        return (self.energy * self.alive).double().view(self.B, self.N).sum(1)

    def expected_energy(self):
        """The ledger since the world was made: what must be alive in energy now (P4)."""
        lg = self.ledger
        return lg["injected"] + lg["paid_in"] - lg["paid_out"] - lg["costs"] - lg["lost"]

    # --- slots and births, with masks of fixed size --------------------------------------------------
    def _free_slots(self, req):
        """A free slot of its world for each request (M,), requests ranked in slot order within their world;
        -1 where there is none."""
        B, N = self.B, self.N
        rank = req.view(B, N).long().cumsum(1) - 1
        free = ~self.alive.view(B, N)
        fr = free.long().cumsum(1) - 1
        table = torch.full((B, N + 1), -1, device=self.dev, dtype=torch.long)
        local = torch.arange(N, device=self.dev).expand(B, N)
        table.scatter_(1, torch.where(free, fr, N), local)
        got = table.gather(1, rank.clamp(0, N - 1))
        ok = req.view(B, N) & (got >= 0)
        base = torch.arange(B, device=self.dev)[:, None] * N
        return torch.where(ok, base + got, -1).view(-1)

    def _occupancy(self):
        return torch.zeros(self.B * self.G, device=self.dev, dtype=torch.long).index_add_(
            0, self.wid * self.G + self.node, self.alive.long())

    def _recount(self):
        self.occ.zero_()
        self.occ.index_add_(0, self.wid * self.G + self.node, self.alive.int())

    def _admit(self, req, gnode):
        """All-or-nothing per node: requests arriving at a node that would exceed its capacity are refused."""
        arriving = torch.zeros(self.B * self.G, device=self.dev, dtype=torch.int32).index_add_(0, gnode, req.int())
        return req & (self.occ[gnode] + arriving[gnode] <= self.ph.node_cap)

    def _mark(self, idx, mask):
        """A mask of the slots idx names where mask holds."""
        out = torch.zeros(self.M + 1, device=self.dev, dtype=torch.long)
        out.index_add_(0, torch.where(mask, idx, self.M), mask.long())
        return out[:self.M] > 0

    def _child_code(self, recipe):
        """The children's codes per request (M, CODE): parent a's code (or its code at birth, without Lamarck),
        crossed by blocks of 8 with parent b's where the recipe has a block stream, mutated; drawn anew where the
        request is fresh. fused.newborn makes the same, only for the newborns."""
        a, b, key = recipe["a"], recipe["b"], self.rkey
        src = torch.where(self.lamarck[self.wid[a]][:, None], self.code[a], self.code_birth[a])
        if recipe["block"] is not None:
            other = torch.where(self.lamarck[self.wid[b]][:, None], self.code[b], self.code_birth[b])
            block = (self._u(recipe["block"], key, CODE // 8) < .5).repeat_interleave(8, 1)
            src = torch.where(block, src, other)
        child = (src + self.q("mutation")[:, None] * self._n(recipe["mut"], key, CODE)).clamp(-1, 1)
        if recipe["fresh_code"] is not None:
            drawn = (self._n(recipe["fresh_code"], key, CODE) * self.q("code0")[:, None]).clamp(-1, 1)
            child = torch.where(recipe["fresh"][:, None], drawn, child)
        return child

    def _birth(self, ok, slot, node, energy, species, code, eta, explore, parent, lineage):
        """Births requested per slot (M,): where ok, a child in `slot` with these values (each indexed by the
        request). Each newborn pulls its values from its request. code is the children's codes per request (M, CODE)
        or the recipe of _child_code. Returns the newborns' mask."""
        M = self.M
        src = torch.full((M + 1,), -1, device=self.dev, dtype=torch.long)
        src.scatter_(0, torch.where(ok, slot, M), torch.arange(M, device=self.dev))
        src = src[:M]
        new = src >= 0
        p = src.clamp_min(0)
        if isinstance(code, dict) and self.kernels:
            # every field of the newborns, and only theirs, in one launch (§17.13)
            from . import fused
            fused.newborn(self, src, new.long().cumsum(0) - 1, code, node, energy, species, eta, explore, parent,
                          lineage)
            self.uid_next += new.long().sum()
            return new
        put = lambda t, v: t.copy_(torch.where(new.view(-1, *([1] * (t.dim() - 1))), v, t))
        put(self.node, node[p])
        put(self.energy, energy[p])
        put(self.species, species[p])
        child = (self._child_code(code) if isinstance(code, dict) else code)[p]
        put(self.code, child)
        put(self.code_birth, child)
        for t in (self.mem, self.read, self.ztrace):
            put(t, torch.zeros_like(t))
        put(self.eta, eta[p])
        put(self.explore, explore[p])
        for t in (self.age, self.last_a, self.elig, self.base_r, self.a, self.presence, self.gate):
            put(t, torch.zeros_like(t))
        self.occ.index_add_(0, self.wid * self.G + self.node, new.int())
        uid = self.uid_next + new.long().cumsum(0) - 1
        put(self.uid, uid)
        put(self.parent, parent[p])
        lin = lineage[p]
        put(self.lineage, torch.where(lin > 0, lin, uid))
        put(self.born, self.clock.expand(M))
        self.alive |= new
        self.uid_next += new.long().sum()
        return new

    def _write(self, slot, node, energy, species, code, eta, explore, parent, lineage):
        """Births at given slots (indices), for setting up a world by hand."""
        n = slot.numel()
        if not n:
            return
        ok = self._mark(slot, torch.ones_like(slot, dtype=torch.bool))
        idx = torch.zeros(self.M, device=self.dev, dtype=torch.long)
        idx[slot] = torch.arange(n, device=self.dev)

        def spread(v):
            return v.to(self.dev)[idx]
        self._birth(ok, torch.arange(self.M, device=self.dev), spread(node), spread(energy), spread(species),
                    spread(code), spread(eta), spread(explore), spread(parent), spread(lineage))

    def _spawn(self, count, fresh_all):
        """Below the minimum (§5.11, §17.3) or at the start: count (B,) requests per world. A fresh request is a
        newcomer of random species and code at a random node; the others are mutated children of survivors at their
        parent's node (or a random one if it is full), with fresh energy counted as injected. A world with no
        survivor gets newcomers."""
        B, N, G, wid, ph = self.B, self.N, self.G, self.wid, self.ph
        key = self.rkey
        local = torch.arange(N, device=self.dev)
        req = (local[None, :] < count[:, None]).view(-1)
        alive = self.alive.view(B, N)
        n_alive = alive.long().sum(1)
        fresh = (n_alive == 0)[wid] | fresh_all
        u = self._u(S_REP_U, key).view(B, N)
        if ph.repopulation == "fitness":
            # a survivor per request, drawn in proportion to its energy (§17.8): the rich leave more children
            e = torch.where(alive, self.energy.view(B, N).clamp_min(0), 0.).double()
            e = torch.where(e.sum(1, keepdim=True) > 0, e, alive.double())
            cum = e.cumsum(1)
            pick = torch.searchsorted(cum, u.double() * cum[:, -1:], right=True)
        else:
            # a survivor per request: the k-th alive slot of its world, k uniform
            ranks = alive.long().cumsum(1)
            k = (u * n_alive[:, None].float()).long().clamp_max((n_alive - 1).clamp_min(0)[:, None]) + 1
            pick = torch.searchsorted(ranks, k)
        parent = (torch.arange(B, device=self.dev)[:, None] * N + pick.clamp_max(N - 1)).view(-1)
        slot = self._free_slots(req)
        has = req & (slot >= 0)
        node1 = torch.where(fresh, self._random_node(self._u(S_REP_NODE, key)), self.node[parent])
        ok1 = self._admit(has, wid * G + node1)
        # a child whose parent's node is full tries a random one; a newcomer has one try
        node2 = torch.where(ok1 | fresh, node1, self._random_node(self._u(S_REP_NODE2, key)))
        ok = self._admit(has & (ok1 | ~fresh), wid * G + node2)
        pool = self.species_pool
        sp_new = pool[(self._u(S_REP_SP, key) * len(pool)).long().clamp_max(len(pool) - 1)]
        code = dict(a=parent, b=parent, block=None, mut=S_REP_MUT, fresh=fresh, fresh_code=S_REP_CODE)
        eta = torch.where(fresh, self.q("eta0"),
                          (self.eta[parent] * (.1 * self._n(S_REP_ETA, key)).exp()).clamp(1e-4, 1))
        explore = torch.where(fresh, self.q("explore0"),
                              (self.explore[parent] * (.1 * self._n(S_REP_EXP, key)).exp()).clamp(1e-4, .5))
        zero = torch.zeros_like(parent)
        e0 = self.q("energy0")
        new = self._birth(ok, slot, node2, e0, torch.where(fresh, sp_new, self.species[parent]), code, eta, explore,
                          torch.where(fresh, zero, self.uid[parent]), torch.where(fresh, zero, self.lineage[parent]))
        self._add("injected", e0 * new)
        self._count("injections", new)

    def inject(self, count):
        """Initial population (§5.11): count (B,) newcomers per world, random species from the pool, random code."""
        self._recount()
        self._spawn(torch.as_tensor(count, device=self.dev).long(), True)

    def _random_node(self, u):
        """A node drawn uniformly by u in [0, 1): anywhere in the substrate (a world with a habitat narrows it)."""
        return (u * self.G).long().clamp_max(self.G - 1)

    def repopulate(self, count):
        """Below the minimum (§5.11, §17.3): count (B,) per world, children of survivors (or, with repopulation
        "random", newcomers)."""
        self._recount()
        self._spawn(torch.as_tensor(count, device=self.dev).long(), self.ph.repopulation == "random")

    # what a world is now, slot by slot and world by world (its configuration - arms, modes, keys - is the batch's)
    SLOT_STATE = ("alive", "node", "age", "energy", "eta", "explore", "species", "code", "code_birth", "ztrace", "mem",
                  "read", "presence", "gate", "last_a", "elig", "base_r", "a", "uid", "parent", "lineage", "born",
                  "out", "eps", "x_pre", "contrib", "cov", "wbuf")
    WORLD_STATE = ("mu", "var", "norm", "prev", "raw", "delta", "scale", "occupancy", "shared_s", "shared_w", "acc_s",
                   "acc_w", "w_read", "w_start", "price", "after", "published", "heard", "applied", "twin_occupancy")

    @torch.inference_mode()
    def copy_worlds(self, src, which):
        """Makes world d of this batch a copy of world which[d] of batch src: its population, climate, signals and
        shared state, its clock, and its key, so that it draws what the original would (§17.11). The two batches
        must share the substrate and the capacity."""
        if src.N != self.N or src.G != self.G or len(which) != self.B:
            raise ValueError("copies need the same substrate, the same capacity and one source per world")
        which = torch.as_tensor(which, device=self.dev)
        slots = (which[:, None] * self.N + torch.arange(self.N, device=self.dev)).view(-1)
        for name in self.SLOT_STATE:
            getattr(self, name).copy_(getattr(src, name)[slots])
        for name in self.WORLD_STATE:
            getattr(self, name).copy_(getattr(src, name)[which])
        self.field.view(self.B, self.G, 2).copy_(src.field.view(src.B, src.G, 2)[which])
        self.clock.copy_(src.clock)
        self.uid_next.copy_(src.uid_next)
        self.set_keys(src.wkey[which])
        self._recount()

    @torch.inference_mode()
    def state(self):
        """Everything a tick reads or writes, copied: tensors (the clock and the keys among them), ledger and
        counters."""
        tensors = {k: v.clone() for k, v in vars(self).items() if torch.is_tensor(v)}
        return dict(tensors=tensors, ledger={k: v.clone() for k, v in self.ledger.items()},
                    counts={k: v.clone() for k, v in self.counts.items()}, tick=self.tick, next_uid=self.next_uid)

    @torch.inference_mode()
    def restore(self, st):
        """Back to a saved state, in place: buffers a captured graph holds keep their identity. A buffer this world
        has not made yet (a fresh process resuming from disk) is made from the saved one. A state saved before the
        clock was a tensor (§17.11) gives its tick and next uid as numbers."""
        for k, v in st["tensors"].items():
            mine = getattr(self, k, None)
            if mine is None:
                setattr(self, k, v.to(self.dev).clone())
            elif torch.is_tensor(mine):
                mine.copy_(v)
        for k, v in st["ledger"].items():
            self.ledger[k].copy_(v)
        for k, v in st["counts"].items():
            self.counts[k].copy_(v)
        if "clock" not in st["tensors"]:
            self.tick = st["tick"]
        if "uid_next" not in st["tensors"]:
            self.next_uid = st["next_uid"]

    # --- one tick ----------------------------------------------------------------------------------
    def decide(self, phase):
        """Perceive the climate last seen and decide (§5.2, §6.6). Actions wait for the host's hooks."""
        self.phase = phase
        self.phase_buf.fill_(phase)
        self.begin()

    def begin(self):
        """The decision with the phase already in phase_buf: what a captured tick replays. On CUDA one Triton
        kernel does the network (fused.py); elsewhere the reference below."""
        G = self.G
        self.seed_buf.copy_(mix32(self.clock * 1000003 + self.seedkey) & 0x7FFFFFFF)
        gnode = self.wid * G + self.node
        delayed = ~self.immediate[self.wid]
        if self.fused:
            from . import fused
            fused.decide(self)
        else:
            x = self.perceive()
            self.x_pre.copy_(x)
            # every world explores alike; C6 differs only in that its code never takes the update (§6.4)
            self.eps.copy_(self._n(S_EPS, self.rkey, CODE) * self.explore[:, None])
            # the network before the forward only for delayed worlds: an immediate world decides in its hook
            out = self.gen.forward(x, self.species, (self.code + self.eps).clamp(-1, 1))
            self.out.copy_(torch.where(delayed[:, None], out, self.out))
            self.a.copy_(torch.where(delayed, self.q("a_max") * torch.tanh(out[:, 1]) * self.alive, self.a))
        std = self.var.view(-1).add(1e-6).sqrt()
        self.delta.zero_()
        # an immediate world's individuals act in the hook of their layer instead
        if self.fused:
            self.delta_fx.zero_()
            self.delta_fx.view(-1).index_add_(0, gnode, (self.a * std[gnode] * delayed * 2. ** 32).round().long())
        else:
            self.delta.view(-1).index_add_(0, gnode, self.a * std[gnode] * delayed)
        if self.has_immediate:
            L, B = self.L, self.B
            key = torch.where(self.alive & self.running[self.wid] & self.immediate[self.wid],
                              self.g.layer_of[self.node] * B + self.wid, torch.full_like(self.node, L * B))
            self.perm.copy_(torch.sort(key, stable=True).indices)
            counts = torch.zeros(L * B + 1, device=self.dev, dtype=torch.long).index_add_(0, key, torch.ones_like(key))
            self.offsets[1:].copy_(counts.cumsum(0))
            # a new token: what the shared state keeps from the last one (§17.5)
            keep = torch.where(self.running, self.pw["shared_decay"], 1.)
            self.shared_s.mul_(keep[:, None, None])
            self.shared_w.mul_(keep[:, None])
            self.w_start.copy_(self.shared_w)
            if self.fused and self.credit:
                self.cov.zero_()
                self.wbuf.zero_()
                self.price_fx.zero_()
        self.mute.copy_((self.species[:, None] == self.muted[None, :]).any(1))
        if self.has_noise or self.twins:
            nodes = (self.wkey[:, None] * G + torch.arange(G, device=self.dev)).view(-1)
            if self.has_noise:
                self.noise_buf.copy_(self._n(S_NOISE, nodes).view(self.B, G))
            if self.twins:
                self.twin_buf.copy_(self._n(S_TWIN, nodes).view(self.B, G))

    def perceive(self, phase=None):
        """The 21 perceptions of every slot, in the generator's input order (§6.6, §17.5)."""
        G = self.G
        wid, node = self.wid, self.node
        gnode = wid * G + node
        norm = self.norm.view(-1)
        own = norm[gnode]
        change = own - self.prev.view(-1)[gnode]
        nbg = wid[:, None] * G + self.g.nbr[node]
        nbmean = (norm[nbg] * self.g.w[node]).sum(1)
        sig = self.field[gnode]
        one = torch.ones_like(own)
        ph_ = self.phase_buf.expand_as(own) if phase is None else one * phase
        x = torch.cat([torch.stack([one, own, change, nbmean], 1), sig,
                       torch.stack([torch.tanh(self.energy / self.q("rep_threshold")),
                                    self.age.float() / self.q("age_max"), self.g.depth[node], ph_, self.presence,
                                    self.last_a / self.q("a_max"), self.gate], 1),
                       self.read, self.mem], 1)
        assert x.shape[1] == P
        return x

    def perturb(self, li, h):
        """Hook body for layer slot li: h holds the activations of the B eco rows, then of their B twins when
        the payoff is against twins (§5.5, §7.2). Returns the perturbation of every one of those rows."""
        H, B = self.H, self.B
        x_all = h.float()
        x = x_all[:B]
        if self.has_immediate:
            self.shared_round(li, x)
        self.raw[:, li * H:(li + 1) * H] = x
        if self.fused:
            self.delta[:, li * H:(li + 1) * H] = self.delta_fx[:, li * H:(li + 1) * H].float() * 2. ** -32
        d = self.delta[:, li * H:(li + 1) * H]
        beta = self.pw["beta"]
        lim = beta * x.norm(dim=1)
        n = d.norm(dim=1)
        scale = torch.where(n > lim, lim / n.clamp_min(1e-30), torch.ones_like(n))
        # A copy is only of what the reference really applied: its fraction is taken after the mask of the
        # worlds still answering (a world that has finished applies nothing, so its copies apply nothing).
        d = d * scale[:, None] * self.running[:, None]
        if self.has_noise:
            # C3: a random direction using the same fraction of its own bound as the paired world uses
            # of its own (§11) - never the paired world's absolute norm, which another bound may not hold
            z = self.noise_buf[:, li * H:(li + 1) * H]
            used = d.norm(dim=1) / lim.clamp_min(1e-30)
            z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-30) * (used[self.paired] * lim)[:, None]
            d = torch.where(self.noise[:, None], z, d) * self.running[:, None]
        used = d.norm(dim=1) / lim.clamp_min(1e-30)
        self.scale[:, li] = scale
        self.occupancy[:, li] = used
        self.applied[:, li * H:(li + 1) * H] = d
        if not self.twins:
            return d
        xt = x_all[B:]
        lt = beta * xt.norm(dim=1)
        z = self.twin_buf[:, li * H:(li + 1) * H]
        t = z / z.norm(dim=1, keepdim=True).clamp_min(1e-30) * (used * lt)[:, None]
        t = t * self.twin_running[:, None]
        self.twin_occupancy[:, li] = t.norm(dim=1) / lt.clamp_min(1e-30)
        return torch.cat([d, t])

    def hook(self, li, h):
        """perturb() on CUDA, in place on the host's batch h (rows, tokens, intermediate) at its last token: the
        immediate worlds' round on rows 1..B, then every world's bounded perturbation and its twin's added to their
        rows - two launches per layer (§17.11)."""
        from . import fused
        hv = h[:, -1]
        if self.has_immediate:
            fused.shared_layer(self, li, hv, row0=1)
        fused.bound(self, li, hv)

    def keys(self, species, c):
        """Write and read weights over the slots in use (§17.5): softmax of generated projections of the code."""
        w, q = self.gen.keys(species, c)
        off = torch.where(self.slot_mask, 0., float("-inf"))
        return torch.softmax(w + off, 1), torch.softmax(q + off, 1)

    def shared_round(self, li, x):
        """§17.5 for the immediate worlds' residents of layer li, on x (B, H), this token's activation: observe
        it, read the shared state as layers before this one left it, decide once, publish. What this layer
        publishes joins the state after the whole layer, so the result does not depend on any order."""
        H = self.H
        sl = slice(li * H, (li + 1) * H)
        self.delta[:, sl].mul_((~self.immediate)[:, None].float())
        self.w_read[:, li].copy_(self.shared_w)
        if self.fused:
            from . import fused
            fused.shared_layer(self, li, x)
            self.shared_s.add_(self.acc_s_fx.float() * 2. ** -32)
            self.shared_w.add_(self.acc_w_fx.float() * 2. ** -32)
            self.published.add_(self.published_fx.float() * 2. ** -32)
            self.heard.add_(self.heard_fx.float() * 2. ** -32)
            for t in (self.acc_s_fx, self.acc_w_fx, self.published_fx, self.heard_fx):
                t.zero_()
            return
        self._shared_layer(li, x)
        self.shared_s.add_(self.acc_s)
        self.shared_w.add_(self.acc_w)
        self.acc_s.zero_()
        self.acc_w.zero_()

    def _shared_layer(self, li, x):
        """Reference of fused.shared_layer: leaves this layer's actions in delta and its publications in acc."""
        G, H, wid, node = self.G, self.H, self.wid, self.node
        res = self.alive & self.running[wid] & self.immediate[wid] & (self.g.layer_of[node] == li)
        g = wid * G + node
        local = (node - li * H).clamp(0, H - 1)
        var = self.var.view(-1)[g].add(1e-6)
        fresh = ((x[wid, local] - self.mu.view(-1)[g]) / var.sqrt()).clamp(-5, 5)
        X = self.x_pre.clone()
        X[:, 1], X[:, 2] = fresh, fresh - self.norm.view(-1)[g]
        c = (self.code + self.eps).clamp(-1, 1)
        wk, qk = self.keys(self.species, c)
        src = self.source[wid]
        # a world that has finished this task publishes nothing more: its state is a past token's, not this one's
        # (external review, 27/11/2026), so it is read as nothing - content and presence zero
        has = (src >= 0) & self.running[src.clamp_min(0)]
        s, w = self.shared_s[src.clamp_min(0)], self.shared_w[src.clamp_min(0)]
        mean = s / (w[:, :, None] + 1e-6)
        r = torch.where(has[:, None], (qk[:, :, None] * mean).sum(1), 0.)
        presence = torch.where(has, torch.tanh(torch.log1p((qk * w).sum(1)) / 4), 0.)
        X[:, 10], X[:, 13:17] = presence, r
        out = self.gen.forward(X, self.species, c)
        a = self.q("a_max") * torch.tanh(out[:, 1])
        self.out.copy_(torch.where(res[:, None], out, self.out))
        self.a.copy_(torch.where(res, a, self.a))
        self.read.copy_(torch.where(res[:, None], r, self.read))
        self.presence.copy_(torch.where(res, presence, self.presence))
        self.delta.view(-1).index_add_(0, g, torch.where(res, a * var.sqrt(), 0.))
        pub = res & self.writes[wid] & ~self.mute
        weight = torch.sigmoid(out[:, 6])[:, None] * wk * pub[:, None]
        self.acc_s.index_add_(0, wid, weight[:, :, None] * torch.tanh(out[:, 7:11])[:, None, :])
        self.acc_w.index_add_(0, wid, weight)
        self.published.index_add_(0, wid, weight.sum(1))
        self.heard.index_add_(0, wid, torch.where(res, r.norm(dim=1), 0.))

    def channel_credit(self, live):
        """§17.7: each actor that read its own world's shared state gives up a share of its contribution |a_eff| to
        those who wrote, in this token, what it read - in proportion to their weight in the slots it read, as its
        layer read them. Conserved: an actor only gives up what came from this token's writers (decayed past weight
        is not theirs). Leaves in contrib what each one adds to its eligibility this tick."""
        B, L, wid, node = self.B, self.L, self.wid, self.node
        layer = self.g.layer_of[node]
        a_eff = (self.a * self.scale.view(-1)[wid * L + layer] * live).abs()
        c = (self.code + self.eps).clamp(-1, 1)
        wk, qk = self.keys(self.species, c)
        own = self.immediate[wid] & self.social[wid] & (self.source[wid] == wid)
        readers = live & own
        w_m = self.w_read[wid, layer]
        inv = 1. / (w_m + 1e-6)
        fresh = (w_m - self.w_start[wid]).clamp_min(0)
        give = self.q("channel_credit") * a_eff * readers
        covered = (qk * fresh * inv).sum(1)
        # the price of each slot at each layer: what its readers there give per unit of weight in it
        price = torch.zeros(B * L, SLOTS, device=self.dev).index_add_(
            0, wid * L + layer, give[:, None] * qk * inv).view(B, L, SLOTS)
        # a writer at layer l is read by the layers after it in this token: the sum over m > l, shifted rather than
        # subtracted (a layer that read nothing has an enormous price, and subtracting it would cancel badly)
        suffix = price.flip(1).cumsum(1).flip(1)
        after = torch.cat([suffix[:, 1:], torch.zeros_like(suffix[:, :1])], 1)
        writers = live & own & self.writes[wid] & ~self.mute
        weight = torch.sigmoid(self.out[:, 6])[:, None] * wk * writers[:, None]
        credit = (weight * after[wid, layer]).sum(1)
        self.contrib.copy_(a_eff - give * covered + credit)

    def _live(self, live, social):
        """Reference of fused.live. Reads the climate already updated and the signals before this tick's
        deposit; returns (will, target, deposit)."""
        G = self.G
        wid, node, out = self.wid, self.node, self.out
        sc = self.scale.view(-1)[wid * self.L + self.g.layer_of[node]]
        a_eff = self.a * sc * live
        emit = torch.sigmoid(out[:, 2:4]) * (social & live)[:, None]
        gate = torch.sigmoid(out[:, 6]) * (self.writes[wid] & live & ~self.mute)
        cost = (self.q("metabolism") + self.q("act_cost") * self.a.abs() + self.q("signal_cost") * emit.sum(1)
                + self.q("publish_cost") * gate) * live
        self.energy -= cost
        self._add("costs", cost)
        mag = self.contrib if self.credit else a_eff.abs()
        decay = self.q("trace_decay")
        self.elig.copy_(torch.where(live, decay * self.elig + mag, self.elig))
        self.ztrace.copy_(torch.where(live[:, None], decay[:, None] * self.ztrace + self.eps * mag[:, None],
                                      self.ztrace))
        self.last_a.copy_(torch.where(live, a_eff, self.last_a))
        self.gate.copy_(torch.where(live, gate, self.gate))
        self.mem.copy_(torch.where(live[:, None], torch.tanh(out[:, 11:15]), self.mem))
        deposit = torch.zeros_like(self.field).index_add_(0, wid * G + node, emit)
        will = torch.sigmoid(out[:, 0]) > self._u(S_WILL, self.rkey)
        nbrs = self.g.nbr[node]
        nbg = wid[:, None] * G + nbrs
        fv = self.field.view(-1, 2)
        score = (out[:, 15:16] * self.norm.view(-1)[nbg] + out[:, 16:17] * fv[nbg, 0] + out[:, 17:18] * fv[nbg, 1]
                 + self.g.w[node].clamp_min(1e-9).log() - 1e9 * (~self.g.valid[node]).float())
        u = self._u(S_MOVE, self.rkey, nbrs.shape[1]).clamp(1e-9, 1 - 1e-7)
        choice = (score - (-u.log()).log()).argmax(1)
        return will, nbrs.gather(1, choice[:, None]).squeeze(1), deposit

    def _pairs(self, cand, key):
        """pairs() with masks of fixed size: (first, partner), first marking one member of each pair and partner
        (M,) the other member's slot where first holds."""
        M = self.M
        k = torch.where(cand, key, torch.full_like(key, BIG))
        sk, order = torch.sort(k, stable=True)
        idx = torch.arange(M, device=self.dev)
        start = torch.cat([torch.ones(1, dtype=torch.bool, device=self.dev), sk[1:] != sk[:-1]])
        first = torch.where(start, idx, torch.zeros_like(idx)).cummax(0).values
        even = ((idx - first) % 2 == 0)[:-1]
        same = (sk[1:] == sk[:-1]) & (sk[:-1] < BIG)
        pf = even & same
        at = torch.where(pf, order[:-1], M)
        partner = torch.full((M + 1,), -1, device=self.dev, dtype=torch.long).scatter_(0, at, order[1:])[:M]
        return self._mark(order[:-1], pf), partner

    def after_forward(self):
        """Everything after the host's forward in the order of §5: costs, signals, moves, crossings, births,
        deaths, repopulation. Never asks the device anything (§17.11)."""
        G, B = self.G, self.B
        run = self.running
        if self.fused:
            from . import fused
            fused.climate(self)
        else:
            r = self.pw["climate_rate"][:, None]
            mu = torch.where(run[:, None], (1 - r) * self.mu + r * self.raw, self.mu)
            var = torch.where(run[:, None], (1 - r) * self.var + r * (self.raw - mu).square(), self.var)
            norm = ((self.raw - mu) / var.add(1e-6).sqrt()).clamp(-5, 5)
            self.prev.copy_(torch.where(run[:, None], self.norm, self.prev))
            self.norm.copy_(torch.where(run[:, None], norm, self.norm))
            self.mu.copy_(mu)
            self.var.copy_(var)

        live = self.alive & run[self.wid]
        wid, node, out = self.wid, self.node, self.out
        social = self.social[wid]
        if self.credit:
            if self.fused:
                # the price with each layer's scale of the bound, summed over the layers after each one (shifted,
                # not subtracted: a layer that read nothing has an enormous price); fused.live does the rest
                priced = self.price_fx.float() * 2. ** -24 * self.scale[:, :, None]
                suffix = priced.flip(1).cumsum(1).flip(1)
                self.after[:, :-1].copy_(suffix[:, 1:])
                self.after[:, -1].zero_()
            else:
                self.channel_credit(live)
        # Every individual's own step: costs, traces, memory, signal deposit and the move it wants. On CUDA one
        # Triton kernel (fused.live); elsewhere the reference above.
        if self.fused:
            from . import fused
            will, target, deposit = fused.live(self)
        else:
            will, target, deposit = self._live(live, social)

        # signals: deposit, decay, diffusion (§5.4)
        if self.fused:
            fused.diffuse(self, deposit)
        else:
            self.field += deposit
            f = self.field.view(B, G, 2)
            nb = self.g.nbr.view(-1)
            spread = (f[:, nb].view(B, G, -1, 2) * self.g.w[None, :, :, None]).sum(2)
            dec, dif = self.pw["signal_decay"][:, None, None], self.pw["signal_diffusion"][:, None, None]
            new = (1 - dec) * ((1 - dif) * f + dif * spread)
            self.field.copy_(torch.where(run[:, None, None], new, f).reshape(B * G, 2))

        # movement (§5.3)
        self._recount()
        want = will & live & (target != node)
        moved = self._admit(want, wid * G + target)
        self.occ.index_add_(0, wid * G + node, -moved.int())
        self.occ.index_add_(0, wid * G + target, moved.int())
        self.node.copy_(torch.where(moved, target, node))
        mc = self.q("move_cost") * moved
        self.energy -= mc
        self._add("costs", mc)
        self._count("moves", moved)
        self._reproduce(live)

        # age, deaths (§5.9), repopulation (§5.11)
        node = self.node
        self.age += live.long()
        dead = live & ((self.energy <= 0) | (self.age >= self.q("age_max")))
        self._add("lost", self.energy * dead)
        self.alive &= ~dead
        self.occ.index_add_(0, wid * G + node, -dead.int())
        self._count("deaths", dead)
        if self.ph.repopulation != "none":
            alive = torch.zeros(B, device=self.dev, dtype=torch.long).index_add_(0, wid, self.alive.long())
            short = torch.where(run, (self.pw["minimum"].long() - alive).clamp_min(0), torch.zeros_like(alive))
            self._spawn(short, self.ph.repopulation == "random")
        # a tick in which no world was answering changes nothing, not even the clock: the host may queue one after
        # the last answer before it sees that it was the last (§17.12)
        self.clock += run.any()

    def _reproduce(self, live):
        """Crossings, then births, of the living who want them and can afford them (§5.6, §5.7). Reads out[:, 4]
        (reproduce) and out[:, 5] (cross)."""
        G, wid, out = self.G, self.wid, self.out
        node = self.node
        key = self.rkey

        # crossings (§5.7) within a species at the same node: one child per pair, in a slot of its world, at the
        # node of the pair, a quarter of each parent's energy
        cand = live & (self.energy > self.q("cross_threshold")) & (torch.sigmoid(out[:, 5]) > .5)
        if self.kernels:
            from . import fused
            first, partner = fused.pairs(self, cand)
        else:
            first, partner = self._pairs(cand, wid * (1 << 48) + node * (1 << 31) + (self.species & 0x7FFFFFFF))
        slot = self._free_slots(first)
        has = first & (slot >= 0)
        ok = self._admit(has, wid * G + node)
        self._count("blocked", has & ~ok)
        j = partner.clamp_min(0)
        idx = torch.arange(self.M, device=self.dev)
        code = dict(a=idx, b=j, block=S_CROSS_BLOCK, mut=S_CROSS_MUT, fresh=None, fresh_code=None)
        gift_i = self.energy / 4 * ok
        gift_j = self.energy[j] / 4 * ok
        taken = torch.zeros_like(self.energy).index_add_(0, j, gift_j)
        eta = ((self.eta * self.eta[j]).sqrt() * (.1 * self._n(S_CROSS_ETA, key)).exp()).clamp(1e-4, 1)
        explore = ((self.explore * self.explore[j]).sqrt() * (.1 * self._n(S_CROSS_EXP, key)).exp()).clamp(1e-4, .5)
        self.energy -= gift_i + taken
        new = self._birth(ok, slot, node, gift_i + gift_j, self.species, code, eta, explore, self.uid, self.lineage)
        crossed = ok | self._mark(j, ok)
        self._count("crossings", new)

        # reproduction (§5.6): a child with half the parent's energy, rarely of a new species
        cand = live & ~crossed & (self.energy > self.q("rep_threshold")) & (torch.sigmoid(out[:, 4]) > .5)
        slot = self._free_slots(cand)
        has = cand & (slot >= 0)
        ok = self._admit(has, wid * G + node)
        self._count("blocked", has & ~ok)
        fresh = self._u(S_BIRTH_NEW, key) < self.q("new_species")
        species = torch.where(fresh, (self._u(S_BIRTH_SP, key) * (2**31 - 2)).long() + 1, self.species)
        code = dict(a=idx, b=idx, block=None, mut=S_BIRTH_MUT, fresh=fresh, fresh_code=S_BIRTH_CODE)
        gift = self.energy / 2 * ok
        self.energy -= gift
        eta = (self.eta * (.1 * self._n(S_BIRTH_ETA, key)).exp()).clamp(1e-4, 1)
        explore = (self.explore * (.1 * self._n(S_BIRTH_EXP, key)).exp()).clamp(1e-4, .5)
        new = self._birth(ok, slot, node, gift, species, code, eta, explore, self.uid,
                          torch.where(fresh, torch.zeros_like(self.lineage), self.lineage))
        self._count("births", new)

    # --- the verdict ---------------------------------------------------------------------------------
    def end_task(self, payoff):
        """Counterfactual payment and the code's update (§7.2, §7.3, §6.4). payoff: (B,) in {-1, 0, 1}."""
        wid = self.wid
        pay = torch.where(self.shadow, payoff[self.paired], payoff).float()
        live = self.alive
        weight = torch.where(self.shadow[wid], self._u(S_SHADOW, self.rkey), self.elig) * live
        total = weight.view(self.B, self.N).sum(1)  # by rows, in a fixed order (§17.15)
        share = weight / total[wid].clamp_min(1e-30)
        amount = pay[wid] * self.q("task_energy") * share
        applied = torch.where(amount < 0, torch.maximum(amount, -self.energy.clamp_min(0)), amount)
        self.energy += applied * live
        self._add("paid_in", (applied * live).clamp_min(0))
        self._add("paid_out", (-applied * live).clamp_min(0))
        self._add("forgiven", (applied - amount) * live)
        r = pay[wid] * (self.elig > 0)
        learn = (self.learn[wid] & live)[:, None]
        dc = self.eta[:, None] * (r - self.base_r)[:, None] * self.ztrace
        self.code.copy_(torch.where(learn, (self.code + dc).clamp(-1, 1), self.code))
        rate = self.q("baseline_rate")
        self.base_r.copy_(torch.where(live, (1 - rate) * self.base_r + rate * r, self.base_r))
        self.elig.zero_()
        self.ztrace.zero_()

    # --- observables ---------------------------------------------------------------------------------
    def census_tensors(self):
        """Who lives in each world, on the device and without asking it anything (§17.12): census_rows makes the
        record of it once it has reached the host."""
        B, L, wid, al = self.B, self.L, self.wid, self.alive
        alf = al.float()
        n = alf.view(B, self.N).sum(1)

        def total(x):  # by rows, in a fixed order (§17.15)
            return (x * alf).view(B, self.N).sum(1)

        def distinct(values):  # how many different values among the living of each world
            key = torch.where(al, wid * (1 << 40) + values, torch.full_like(values, BIG))
            sk = torch.sort(key).values
            new = torch.cat([torch.ones(1, dtype=torch.bool, device=self.dev), sk[1:] != sk[:-1]]) & (sk < BIG)
            return torch.zeros(B, device=self.dev).index_add_(0, (sk >> 40).clamp_max(B - 1), new.float())
        per = n.clamp_min(1)
        drift = (self.code - self.code_birth).norm(dim=1)
        layers = torch.zeros(B * L, device=self.dev).index_add_(0, wid * L + self.g.layer_of[self.node], alf)
        return dict(alive=n, species=distinct(self.species & 0xFFFFFFFFFF), lineages=distinct(self.lineage),
                    energy=total(self.energy), eta=total(self.eta) / per, explore=total(self.explore) / per,
                    code_drift=total(drift) / per, gate=total(self.gate) / per,
                    shared_weight=self.shared_w.sum(1), layers=layers.view(B, L), occupancy=self.occupancy.mean(1))

    @staticmethod
    def census_rows(c):
        """census_tensors, on the host, as one record per world."""
        c = {k: v.tolist() for k, v in c.items()}
        rows = []
        for b in range(len(c["alive"])):
            n = int(c["alive"][b])
            rows.append(dict(alive=n, species=int(c["species"][b]), lineages=int(c["lineages"][b]),
                             energy=c["energy"][b], eta=c["eta"][b], explore=c["explore"][b],
                             code_drift=c["code_drift"][b], gate=c["gate"][b], shared_weight=c["shared_weight"][b],
                             layers=[int(x) for x in c["layers"][b]], occupancy=c["occupancy"][b]))
        return rows

    def census(self):
        return self.census_rows({k: v.cpu() for k, v in self.census_tensors().items()})

    def ledger_tensors(self):
        """What a task's record keeps of the ledger, on the device: the counters, the debts forgiven, and the residual
        of the conservation of energy (P4)."""
        return dict(counts={k: v.clone() for k, v in self.counts.items()}, forgiven=self.ledger["forgiven"].clone(),
                    residual=self.total_energy() - self.expected_energy())

    def snapshot(self):
        keys = ("alive", "node", "age", "energy", "eta", "explore", "species", "code", "code_birth", "mem",
                "read", "presence", "gate", "base_r", "uid", "parent", "lineage", "born", "field", "mu", "var",
                "norm", "prev", "shared_s", "shared_w")
        return {k: getattr(self, k).detach().cpu() for k in keys} | dict(tick=self.tick, next_uid=self.next_uid)
