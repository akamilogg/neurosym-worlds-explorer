"""Next-generation full-host parasite network with own causal connections (SPEC-ARQUITECTURA-COLONIAS-V2).

Design principles:
1. Unrestricted full-host habitat (all L layers of the frozen LLM, e.g. 0..23 for Qwen2.5-0.5B) with NO hardcoded
   regions: every parasite freely evolves its role (sensor/emitter, nonlinear relay, actuator/writer, or hybrid).
2. Density-preserving global-aware norm budgeting (`budget_mode="global"`): removes the legacy `1 / sqrt(cnt_layer)`
   per-layer density cancellation that prevented populations from silencing unnecessary layers or concentrating
   budget where a task needs it. Enforces both per-layer safety caps and a global RMS cap across layers.
3. Own inter-parasite causal network (`ColonyBus`):
   - A private C-channel bus aggregated via strict causal prefix-sum (`cumsum`) over layers (O(W * Q * L * C),
     <0.05 ms on GPU): 1-hop arbitrary skip connections from ANY earlier layer l1 to ANY later layer l2 > l1,
     zero interference with Qwen's activations, and 100% compatible with single-pass live execution!
   - Optional 2-hop nonlinear relay inside the colony (multiplicative interaction between local Qwen perception and
     incoming bus signal) and temporal recurrence (`step_decay`) across answer steps.
   - Decoupled multiplicative write gate with open-gate initialization (`gate_bias = +1.5`), avoiding Darwin
     cold-start starvation while keeping context gating active under amplitude saturation.
4. Exact signed directional backward credit (`channel_credit`):
   - Actuator credit comes from the fixed whole-answer multi-step verdict (`min_k (m_k + shift_k) > 0`), crediting
     ALL previously failing steps `{k : m_k <= 0}` on rescues and the breaking step `argmin_k(m_k + shift_k)` on
     damages.
   - Upstream emitters receive signed directional credit via reverse `cumsum` over layers, conserving energy strictly
     and rewarding pure emitters even when their direct write into Qwen is 0.
   - All 4 falsifiable controls (`live`, `cut`, `shuffle`, `no_credit`) are native arm modes.
5. Fast zero-sync vectorized GPU sleep loop with prioritized frontier sampling and noisy-margin regularization.
"""
from dataclasses import dataclass, asdict
import math
import torch
import torch.nn.functional as F

from colony_world.triton_ops import HAS_TRITON, gather_xg_triton, sleep_backward_reduce_triton


@dataclass
class ColonyConfig:
    L: int = 24                     # full host layers (e.g. 24 for Qwen2.5-0.5B)
    H: int = 4864                   # MLP intermediate size
    W: int = 24                     # number of parallel worlds
    n_max: int = 4096               # max slots per world
    n0: int = 2048                  # initial living parasites per world
    node_cap: int = 4               # max parasites per neuron
    species: int = 16               # initial species per world
    s_max: int = 4096               # max species table size
    code_dim: int = 32              # evolvable per-parasite code dimension
    bus_dim: int = 8                # C: private colony bus channels
    pca_dim: int = 8                # unsupervised per-layer residual PCA dims (0 to disable)
    n_hops: int = 2                 # 1 = emit -> read; 2 = emit -> nonlinear relay -> read
    step_decay: float = 0.0         # temporal recurrence across multi-step answers (0..1)
    top_down: bool = True           # default ON (active when step_decay > 0): L0..L-1(t-1) -> L0..L-1(t) top-down loop!
    # Norm budget & physics
    budget_mode: str = "global"     # "global" (density-preserving) or "per_layer" (legacy ablation)
    layer_cap: float = 1.0          # max L2 norm per layer (safety ceiling)
    global_cap: float = 1.0         # max RMS-across-layers norm (prevents 24L from injecting 2x energy)
    f_scale: float = 1.0            # write scale multiplier (fraction of beta * ||h||)
    gate_bias: float = 1.5          # open-gate initial bias: sigmoid(1.5) ~ 0.82 (fixes Darwin cold-start)
    # Credit & economy
    channel_credit: float = 0.4     # lambda in [0, 1]: share of actuator credit flowing back to emitters
    channel_mode: str = "live"      # "live" | "cut" | "shuffle" | "no_credit"
    step_credit: float = 0.0        # >0 (e.g. 0.3): bounded partial-step shaping on still-failing multi-token qs
    prefix_credit: bool = False     # if True: causal prefix-gated partial credit (only up to 1st failing step k*)
    prefix_credit_legacy: bool = False  # rule of every run before ed874f2: credit up to the step BEFORE the 2nd failure
    margin_tau: float = 0.0         # >0 (e.g. 1.0): smooth sigmoid boundary shaping for scale-invariant ignition on large H!
    partial_mode: str = "sigmoid"   # "sigmoid" (legacy) | "tanh_fail" (non-vanishing progress on failing bifurcations)
    kappa: float = 120.0            # energy per rescue/damage
    damage_mult: float = 1.0        # >1.0 (e.g. 2.0): asymmetric penalty multiplier on whole-answer damages (M_old > 0 -> M_new <= 0)
    basal: float = 2400.0           # basal energy per world per tick
    metabolism: float = 1.0         # energy cost per parasite per tick
    threshold: float = 6.0          # reproduction energy threshold
    mortality: float = 0.02         # baseline random mortality per tick
    sigma: float = 0.10             # code mutation std at birth
    p_species: float = 0.002        # speciation probability at birth
    p_jump: float = 0.05            # probability of a long-range layer jump when moving (frees layer migration)
    # Sleep regularization & prioritization
    margin_noise: float = 0.0       # noisy-margin sleep sigma (Hoel / World Models regularization)
    prio_temp: float = 0.0          # >0: prioritize questions near |m|=0 with weight exp(-|m|/T) + prio_floor
    prio_floor: float = 0.15        # minimum sampling floor for far-from-margin questions
    # Learning (Darwin vs Lamarck)
    learn_mode: str = "none"        # "none" (Darwin) | "lamarck"
    episode: int = 10               # ticks per Lamarck episode
    eta: float = 0.5                # Lamarck step size
    step_clip: float = 0.5          # max |delta code| per episode
    # Optional diagnostic ablation only (None = fully unrestricted self-organization across all L layers!)
    diagnostic_split: int = -1      # if >= 0: layers < split only emit, layers >= split only act

    def to_dict(self):
        return asdict(self)


def compute_seq_verdict_and_credit_weights(mk, shk, ok):
    """Whole-answer multi-step verdict & fixed credit attribution over K answer steps.

    Args:
        mk:  (W, Q, K) base real/surrogate margins per step (padded entries ignored via ok)
        shk: (W, Q, K) margin shifts added by current population
        ok:  (W, Q, K) bool mask of valid answer steps

    Returns:
        v:          (W, Q) verdict change in {-1, 0, +1}
        step_w:     (W, Q, K) non-negative step weights summing to 1 on nonzero-verdict questions:
                    - Damage (M_old > 0 -> M_new <= 0): weight 1 on breaking step argmin_k (mk + shk)
                      (or uniform across all steps that dropped <= 0).
                    - Rescue (M_old <= 0 -> M_new > 0): uniform weight across ALL steps that were
                      failing before (mk <= 0) and crossed > 0 — NEVER an unrelated already-positive step!
        M_old:      (W, Q) min_k mk
        M_new:      (W, Q) min_k (mk + shk)
    """
    big = torch.full_like(mk, 1e9)
    mk_m = torch.where(ok, mk, big)
    mnew_m = torch.where(ok, mk + shk, big)
    M_old = mk_m.min(dim=2).values
    M_new = mnew_m.min(dim=2).values
    v = (M_new > 0).float() - (M_old > 0).float()

    # Failing steps before write (caused rescue when M_new > 0)
    was_fail = (ok & (mk <= 0)).float()
    res_w = was_fail / was_fail.sum(dim=2, keepdim=True).clamp_min(1.0)

    # Broken steps after write (caused damage when M_old > 0 and M_new <= 0)
    now_fail = (ok & ((mk + shk) <= 0)).float()
    dam_w = now_fail / now_fail.sum(dim=2, keepdim=True).clamp_min(1.0)

    step_w = torch.where((v > 0).unsqueeze(2), res_w,
                         torch.where((v < 0).unsqueeze(2), dam_w, torch.zeros_like(mk)))
    return v, step_w, M_old, M_new


def causal_bus_forward(emit_vec, emit_gate, wi, lay, W, B_s, L, mode="live", gen=None, return_end=False):
    """Aggregate per-parasite emissions into a strictly causal layer-prefix bus S_in (W, B_s, L, C).

    Every parasite at layer l reads ONLY emissions from strictly earlier layers l' < l (so layer 0 reads 0,
    layer l reads cumsum_{l'<l} emit / sqrt(cumsum_{l'<l} gate + 1)).
    1-hop skip connections across ANY layers l1 -> l2 (l1 < l2) in O(W * B_s * L * C) time!
    Computes scatter in native dtype (fp16 on CUDA for 2x bandwidth) and prefix-sum in fp32 for precision.
    When `return_end=True`, also returns `(S_end, denom_all)` representing the complete L0..L-1 bus summary
    at the end of each step (used by top-down cross-token recurrence `L_{0..L-1}(t-1) -> L_{0..L-1}(t)`).
    """
    dev = emit_vec.device
    C = emit_vec.shape[2]
    if mode == "cut":
        z_in = torch.zeros(W, B_s, L, C, device=dev, dtype=torch.float32)
        o_den = torch.ones(W, L, 1, device=dev, dtype=torch.float32)
        if return_end:
            return (z_in, o_den,
                    torch.zeros(W, B_s, C, device=dev, dtype=torch.float32),
                    torch.ones(W, 1, 1, device=dev, dtype=torch.float32))
        return z_in, o_den

    wl = wi * L + lay  # (n,)
    weighted = emit_vec * emit_gate.to(emit_vec.dtype)[:, None, None]  # (n, B_s, C)

    # Scatter sum into (W * L, B_s * C) in native dtype, then cast to fp32 for exact prefix-sum
    pub = torch.zeros(W * L, B_s * C, device=dev, dtype=emit_vec.dtype)
    pub.index_add_(0, wl, weighted.reshape(len(wl), B_s * C))
    pub = pub.float().view(W, L, B_s, C).permute(0, 2, 1, 3)  # (W, B_s, L, C)

    cnt = torch.zeros(W * L, device=dev, dtype=torch.float32)
    cnt.index_add_(0, wl, emit_gate.float())
    cnt = cnt.view(W, L)  # (W, L)

    # Exclusive prefix sum over layers: layer l sees sum_{l' < l}
    zero_c = torch.zeros(W, B_s, 1, C, device=dev, dtype=torch.float32)
    zero_n = torch.zeros(W, 1, device=dev, dtype=torch.float32)
    cum_pub = torch.cat([zero_c, pub[:, :, :-1, :].cumsum(dim=2)], dim=2)  # (W, B_s, L, C)
    cum_cnt = torch.cat([zero_n, cnt[:, :-1].cumsum(dim=1)], dim=1)        # (W, L)
    denom = (cum_cnt + 1.0).sqrt().unsqueeze(2)                            # (W, L, 1)
    S_in = cum_pub / denom.unsqueeze(1)                                    # (W, B_s, L, C)

    total_pub = cum_pub[:, :, -1, :] + pub[:, :, -1, :]                    # (W, B_s, C)
    denom_all = (cnt.sum(dim=1) + 1.0).sqrt().view(W, 1, 1)                # (W, 1, 1)
    S_end = total_pub / denom_all                                          # (W, B_s, C)

    if mode == "shuffle" and B_s > 1:
        perm = torch.randperm(B_s, device=dev, generator=gen)
        S_in = S_in[:, perm, :, :]
        S_end = S_end[:, perm, :]
    if return_end:
        return S_in, denom, S_end, denom_all
    return S_in, denom


def _build_td_matrix(step_q_idx, rho, device, dtype=torch.float32):
    """Build strictly lower-triangular within-question decay matrix M (B_s, B_s) with zero Python loops/CPU syncs.

    M[i, j] = rho ** (i - j) if j < i and i, j belong to the same contiguous question run, else 0.
    For top-down recurrence h_td(t) = rho * (h_td(t-1) + S_end(t-1)), `h_td = M @ S_end` is exact,
    and its reverse-time adjoint is `td_grad = (M.T @ g_td) / denom_all` in a single GPU matmul!
    """
    B_s = int(step_q_idx.shape[0])
    new_run = torch.zeros(B_s, dtype=torch.long, device=device)
    if B_s > 1:
        new_run[1:] = (step_q_idx[1:] != step_q_idx[:-1]).long()
    run_id = new_run.cumsum(dim=0)
    idx_t = torch.arange(B_s, device=device)
    diff = idx_t[:, None] - idx_t[None, :]
    mask = (run_id[:, None] == run_id[None, :]) & (diff > 0)
    return torch.where(mask, torch.pow(float(rho), diff.clamp_min(0).to(dtype)), torch.zeros(1, device=device, dtype=dtype))


def _build_td_matrix_from_same_q(same_q, rho, device, dtype=torch.float32):
    """Fallback builder from legacy `same_q` bool list (used by direct callers/tests)."""
    B_s = len(same_q) + 1
    sq = torch.tensor(same_q, dtype=torch.bool, device=device)
    new_run = torch.zeros(B_s, dtype=torch.long, device=device)
    if B_s > 1:
        new_run[1:] = (~sq).long()
    run_id = new_run.cumsum(dim=0)
    idx_t = torch.arange(B_s, device=device)
    diff = idx_t[:, None] - idx_t[None, :]
    mask = (run_id[:, None] == run_id[None, :]) & (diff > 0)
    return torch.where(mask, torch.pow(float(rho), diff.clamp_min(0).to(dtype)), torch.zeros(1, device=device, dtype=dtype))


def _apply_top_down_recurrence(S_in, S_end, same_q, rho, td_mat=None):
    """Add exact top-down cross-step bus state `h_td(t) = rho * (h_td(t-1) + S_end(t-1))` to all layers at step t."""
    if td_mat is None:
        td_mat = _build_td_matrix_from_same_q(same_q, rho, S_in.device, S_in.dtype)
    h_td = torch.matmul(td_mat.to(S_end.dtype), S_end)  # (W, B_s, C)
    return S_in + h_td.unsqueeze(2)


def causal_bus_backward_credit(delta_bus, denom, top_down_rho=0.0, denom_all=None, same_q=None, td_mat=None):
    """Exact reverse prefix-sum propagating signed bus credit from downstream layers l > l_i to upstream layer l_i.

    Given delta_bus (W, B_s, L, C) = d(objective) / d(S_in[:, :, l, :]),
    returns delta_emit (W, B_s, L, C) = d(objective) / d(pub[:, :, l_i, :]).

    When `top_down_rho > 0` with `denom_all` (W, 1, 1) and `td_mat` (or legacy `same_q`), also propagates
    EXACT cross-step top-down credit backward in time from ALL listening layers at step t (including L0!)
    to ALL emitting layers at step t-1 (including L_{L-1}!) in a single GPU matmul.
    """
    # S_in[:, :, l, :] = (1 / denom[:, l]) * sum_{l' < l} pub[:, :, l', :]
    # Therefore dJ/d(pub[l']) = sum_{l > l'} (delta_bus[l] / denom[l]).
    scaled = delta_bus / denom.unsqueeze(1)  # (W, B_s, L, C)
    # Reverse exclusive cumsum over dim=2 (layers)
    rev = scaled[:, :, 1:, :].flip(dims=[2]).cumsum(dim=2).flip(dims=[2])
    zero_last = torch.zeros_like(scaled[:, :, :1, :])
    delta_emit = torch.cat([rev, zero_last], dim=2)  # (W, B_s, L, C)

    if top_down_rho > 0.0 and denom_all is not None and (td_mat is not None or same_q is not None) and delta_bus.shape[1] > 1:
        # Exact reverse-time adjoint through h_td(t) = sum_{j<t} rho^(t-j) S_end(j):
        # dJ/d(pub[j, l']) += (1 / denom_all) * sum_{t>j} rho^(t-j) g_td(t) = (td_mat.T @ g_td) / denom_all
        g_td = delta_bus.sum(dim=2)  # (W, B_s, C)
        if td_mat is None:
            td_mat = _build_td_matrix_from_same_q(same_q, top_down_rho, g_td.device, g_td.dtype)
        td_grad = torch.matmul(td_mat.to(g_td.dtype).transpose(0, 1), g_td) / denom_all  # (W, B_s, C)
        delta_emit = delta_emit + td_grad.unsqueeze(2)

    return delta_emit  # (W, B_s, L, C)


def density_preserving_scales(aq, nd, wi, W, L, H, node_cap, budget_mode="global", layer_cap=1.0, global_cap=1.0):
    """Compute per-parasite write scale sc (n, B_s) and per-layer norms (W, L, B_s) without dense (W, B_s, L*H).

    In `budget_mode="global"`:
      Every parasite in world w shares the SAME base scale `pre = 1 / sqrt(node_cap * max(n_w / L, 1))`,
      so migrating parasites out of an unneeded layer lowers that layer's write norm smoothly toward 0,
      while concentrating parasites in a useful layer raises its norm up to `layer_cap` — subject also to a
      global RMS cap `sqrt(mean_l norm_l^2) <= global_cap` across all L layers!
    In `budget_mode="per_layer"` (legacy ablation):
      Base scale is `1 / sqrt(node_cap * cnt_layer)`, capped per layer at `layer_cap`.
    """
    dev = aq.device
    n, B_s = aq.shape
    lay = nd // H
    lw = wi * L + lay

    if budget_mode == "global":
        n_w = torch.zeros(W, device=dev).index_add_(0, wi, torch.ones(n, device=dev))
        per_l_avg = (n_w / float(L)).clamp_min(1.0)
        # Do not divide by sqrt(node_cap) (neurons start at ~1 occupant, not 4); keeps initial norm ~0.45 so
        # selection ignites on T/Q/L from tick 1 while preserving layer-density control + layer/global caps!
        pre_i = 1.0 / per_l_avg[wi].sqrt()  # (n,)
    else:
        cnt = torch.zeros(W * L, device=dev).index_add_(0, lw, torch.ones(n, device=dev))
        pre_i = 1.0 / cnt.clamp_min(1.0).sqrt()[lw]  # (n,)

    # Sparse sum on occupied (world, neuron) pairs
    uk, inv = torch.unique(wi * (L * H) + nd, return_inverse=True)
    S = torch.zeros(len(uk), B_s, device=dev).index_add_(0, inv, aq * pre_i[:, None])
    ulw = (uk // (L * H)) * L + (uk % (L * H)) // H
    nrm_wl = torch.zeros(W * L, B_s, device=dev).index_add_(0, ulw, S * S).sqrt()  # (W*L, B_s)

    # 1. Per-layer safety cap
    proj_l = torch.where(nrm_wl > layer_cap, layer_cap / nrm_wl.clamp_min(1e-12), torch.ones_like(nrm_wl))
    nrm_after_l = (nrm_wl * proj_l).view(W, L, B_s)

    # 2. Global RMS across layers cap (ensures 24L cannot inject 2.2x energy compared to 11L)
    if budget_mode == "global":
        rms = nrm_after_l.pow(2).mean(dim=1).sqrt()  # (W, B_s)
        proj_g = torch.where(rms > global_cap, global_cap / rms.clamp_min(1e-12), torch.ones_like(rms))  # (W, B_s)
        proj_wl = (proj_l.view(W, L, B_s) * proj_g.unsqueeze(1)).view(W * L, B_s)
        final_nrm = nrm_after_l * proj_g.unsqueeze(1)
    else:
        proj_wl = proj_l
        final_nrm = nrm_after_l

    sc_i = pre_i[:, None] * proj_wl[lw]  # (n, B_s)
    S_scaled = S * proj_wl[ulw]
    return sc_i, final_nrm, (uk, inv, S_scaled)


class ColonyNet:
    """Full-host multi-world parasite population with own causal inter-layer bus and fast GPU sleep loop."""

    def __init__(self, cfg: ColonyConfig, device, seed=0, nbr=None, cw=None):
        self.cfg = cfg
        self.dev = torch.device(device)
        self.L, self.H, self.W = cfg.L, cfg.H, cfg.W
        self.NODES = cfg.L * cfg.H
        self.N = cfg.n_max
        self.T = cfg.W * cfg.n_max
        self.C = cfg.bus_dim
        self.Kg = cfg.pca_dim
        self.K = cfg.code_dim

        # Input features per parasite (local): [1, E/thresh, age/50, layer/L, x_own, z_pca (Kg)]
        self.p_in = 5 + self.Kg
        # Outputs generated by species map W(s, c) from local perception:
        #   0: alpha (write amplitude logit, static part)
        #   1: gamma (write gate bias + local x modulation)
        #   2: p_emit logit (how strongly parasite publishes to the private colony bus)
        #   3: p_move logit
        #   4..4+C-1: u_read (actuator weights reading the C-channel bus)
        #   4+C..4+2C-1: emit_base (linear emission into the C-channel bus from local percept)
        #   4+2C..4+3C-1: relay_mod (hop-2 multiplicative modulation of bus by local percept)
        self.p_out = 4 + 3 * self.C

        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.cpu_gen = torch.Generator().manual_seed(seed + 17)

        # Substrate graph (if not provided, build lightweight synthetic/ring graph for tests)
        if nbr is not None and cw is not None:
            self.nbr = nbr.to(self.dev)
            self.cw = cw.to(self.dev)
        else:
            idx = torch.arange(self.NODES, device=self.dev)
            self.nbr = torch.stack([(idx - 1) % self.NODES, (idx + 1) % self.NODES,
                                    (idx + self.H) % self.NODES, (idx - self.H) % self.NODES], dim=1)
            self.cw = torch.full((self.NODES, 4), 0.25, device=self.dev)

        # Species low-rank generated maps: W0 (S, O, P), U (S, K, O), V (S, K, P)
        S = cfg.s_max
        self.W0 = torch.randn(S, self.p_out, self.p_in, device=self.dev, generator=self.gen) / math.sqrt(self.p_in)
        self.U = torch.randn(S, self.K, self.p_out, device=self.dev, generator=self.gen) / math.sqrt(self.K)
        self.V = torch.randn(S, self.K, self.p_in, device=self.dev, generator=self.gen) / math.sqrt(self.p_in)
        # Quiet bus-read initialization (u_read rows 4..4+C-1): avoids random initial bus noise in gate
        # while keeping non-zero gradients so evolution/Lamarck opens the bus where cross-layer synergy pays!
        self.W0[:, 4:4 + self.C, :] *= 0.05
        self.U[:, :, 4:4 + self.C] *= 0.25

        # Flat population tensors across W * N slots
        T = self.T
        self.alive = torch.zeros(T, dtype=torch.bool, device=self.dev)
        self.node = torch.zeros(T, dtype=torch.long, device=self.dev)
        self.spc = torch.zeros(T, dtype=torch.long, device=self.dev)
        self.code = torch.zeros(T, self.K, device=self.dev)
        self.E = torch.zeros(T, device=self.dev)
        self.age = torch.zeros(T, device=self.dev)
        self.kids = torch.zeros(T, device=self.dev)
        self.earned = torch.zeros(T, device=self.dev)
        self.earned_ch = torch.zeros(T, device=self.dev)  # energy earned specifically via backward bus credit
        self.lived = torch.zeros(T, device=self.dev)
        self.wid = torch.arange(T, device=self.dev) // self.N
        self.gacc = torch.zeros(T, self.K, device=self.dev)
        self.ep_full = torch.zeros(T, dtype=torch.bool, device=self.dev)

        # Initialize each world uniformly across ALL L layers (paired across worlds if needed)
        for w in range(self.W):
            gw = torch.Generator(device=self.dev).manual_seed(seed * 100003 + 7919 * (w + 1))
            s = slice(w * self.N, w * self.N + cfg.n0)
            self.alive[s] = True
            self.node[s] = torch.randperm(self.NODES, device=self.dev, generator=gw)[:cfg.n0]
            self.spc[s] = torch.randint(0, cfg.species, (cfg.n0,), device=self.dev, generator=gw) + w * cfg.species
            self.code[s] = torch.rand(cfg.n0, self.K, device=self.dev, generator=gw) * 2.0 - 1.0
            self.E[s] = cfg.threshold * 0.5
        self.ep_full.copy_(self.alive)
        self.tick = 0

    def _effective_weights(self, sp, cd):
        """Effective per-parasite map W_eff (n, p_out, p_in) via fast cuBLAS bmm (fp16 on CUDA -> fp32)."""
        if self.dev.type == "cuda":
            u_c = (self.U[sp] * cd.unsqueeze(2)).half().transpose(1, 2)  # (n, p_out, K)
            return self.W0[sp] + torch.bmm(u_c, self.V[sp].half()).float()
        u_c = (self.U[sp] * cd.unsqueeze(2)).transpose(1, 2)
        return self.W0[sp] + torch.bmm(u_c, self.V[sp])

    def forward_steps(self, idx, x_step, z_step=None, step_q_idx=None, mode=None, return_cache=False):
        """Evaluate all living parasites `idx` on a batch of B_s answer steps simultaneously.

        Uses mixed fp16 tensor-core bmm on CUDA for the large (n, B_s, C) bus intermediates while keeping
        all norm budgets, prefix sums, and verdict margins in fp32 (~6-8x faster on GPU!).
        """
        cfg = self.cfg
        mode = cfg.channel_mode if mode is None else mode
        n, B_s = x_step.shape
        dev = self.dev
        C = self.C
        use_fp16 = (dev.type == "cuda")
        ft = torch.float16 if use_fp16 else torch.float32

        wi = self.wid[idx]
        nd = self.node[idx]
        lay = nd // self.H
        wl = wi * self.L + lay
        sp = self.spc[idx]
        cd = self.code[idx]

        # Per-parasite effective weight matrix W_eff: (n, p_out, p_in)
        We = self._effective_weights(sp, cd)

        # Static internal features (n, 4): [1, E/thresh, age/50, lay/L]
        f_stat = torch.stack([
            torch.ones(n, device=dev),
            self.E[idx] / cfg.threshold,
            self.age[idx] / 50.0,
            lay.float() / float(self.L),
        ], dim=1)  # (n, 4)

        o_stat = torch.bmm(We[:, :, :4], f_stat.unsqueeze(2)).squeeze(2)  # (n, p_out)
        wx = We[:, :, 4]  # (n, p_out)

        x_f = x_step.to(ft)
        gamma_q = o_stat[:, 1:2] + cfg.gate_bias + wx[:, 1:2] * x_step  # (n, B_s) fp32

        # Compute (n, B_s, C) emissions in fp16 on CUDA via cuBLAS bmm (50x faster than fp32 einsum!)
        emit_lin = (o_stat[:, 4 + C:4 + 2 * C].to(ft).unsqueeze(1)
                    + wx[:, 4 + C:4 + 2 * C].to(ft).unsqueeze(1) * x_f.unsqueeze(2))
        if z_step is not None and self.Kg > 0:
            z_f = z_step.to(ft)
            wz = We[:, :, 5:5 + self.Kg].to(ft)  # (n, p_out, Kg)
            gamma_q = gamma_q + torch.bmm(z_f, wz[:, 1:2, :].transpose(1, 2)).squeeze(2).float()
            emit_lin = emit_lin + torch.bmm(z_f, wz[:, 4 + C:4 + 2 * C, :].transpose(1, 2))

        alpha = torch.tanh(o_stat[:, 0])          # (n,)
        p_emit = torch.sigmoid(o_stat[:, 2])      # (n,)
        pmove = torch.sigmoid(o_stat[:, 3] - 2.0) # (n,)
        u_read = o_stat[:, 4:4 + C]               # (n, C)
        relay_m = torch.tanh(o_stat[:, 4 + 2 * C:4 + 3 * C]).to(ft)  # (n, C)

        # Optional diagnostic-only layer split (never active by default: diagnostic_split == -1)
        if cfg.diagnostic_split >= 0:
            is_emit_l = (lay < cfg.diagnostic_split).float()
            is_act_l = (lay >= cfg.diagnostic_split).float()
            p_emit = p_emit * is_emit_l
            alpha = alpha * is_act_l

        # Precompute exact within-question Toeplitz decay matrix on GPU (0 Python loops, 0 CPU syncs!)
        td_mat = None
        if cfg.step_decay > 0.0 and step_q_idx is not None and B_s > 1 and mode != "cut":
            td_mat = _build_td_matrix(step_q_idx, cfg.step_decay, self.dev, torch.float32)

        # ---- Hop 1: Local Qwen perception -> Causal Colony Bus ----
        emit1 = torch.tanh(emit_lin)  # (n, B_s, C) in ft
        S_in1, denom1, S_end1, denom_all1 = causal_bus_forward(
            emit1, p_emit, wi, lay, self.W, B_s, self.L, mode=mode, gen=self.gen, return_end=True,
        )
        if cfg.top_down and td_mat is not None:
            S_in1 = _apply_top_down_recurrence(S_in1, S_end1, None, cfg.step_decay, td_mat=td_mat)

        # ---- Hop 2 (optional): Nonlinear relay combining local perception * incoming bus ----
        if cfg.n_hops >= 2 and mode != "cut":
            S_wl1 = S_in1.permute(0, 2, 1, 3).contiguous().view(self.W * self.L, B_s, C).to(ft)
            s_i1 = S_wl1[wl]  # (n, B_s, C) fast 1D row gather
            emit2 = torch.tanh(emit_lin + relay_m.unsqueeze(1) * (x_f.unsqueeze(2) * s_i1 + s_i1))
            S_in, denom, S_end, denom_all = causal_bus_forward(
                emit2, p_emit, wi, lay, self.W, B_s, self.L, mode=mode, gen=self.gen, return_end=True,
            )
            emit_final = emit2
        else:
            S_in, denom, S_end, denom_all, emit_final = S_in1, denom1, S_end1, denom_all1, emit1

        # Optional temporal recurrence across sequential answer steps of the same question:
        #   - `top_down=True`: true cross-token top-down loop `L_{0..L-1}(t-1) -> L_{0..L-1}(t)` (L0 hears L23!)
        #   - `top_down=False`: legacy per-layer recurrence `S_in(t, l) = rho * S_in(t-1, l) + S_in_local(t, l)`
        if td_mat is not None:
            if cfg.top_down:
                S_in = _apply_top_down_recurrence(S_in, S_end, None, cfg.step_decay, td_mat=td_mat)
            else:
                M_inc = td_mat + torch.eye(B_s, device=self.dev, dtype=S_in.dtype)
                S_in = torch.matmul(M_inc, S_in.reshape(self.W, B_s, self.L * C)).view(self.W, B_s, self.L, C)

        # ---- Actuator modulation (multiplicative open-gate) ----
        S_wl = S_in.permute(0, 2, 1, 3).contiguous().view(self.W * self.L, B_s, C).to(ft)
        s_read = S_wl[wl]  # (n, B_s, C) in ft
        bus_dot = torch.bmm(s_read, u_read.to(ft).unsqueeze(2)).squeeze(2).float()  # (n, B_s) fp32
        gate = torch.sigmoid(gamma_q + bus_dot)                                     # (n, B_s) fp32
        aq = alpha.unsqueeze(1) * gate                                              # (n, B_s) fp32

        if not return_cache:
            return aq, pmove

        cache = dict(
            wi=wi, nd=nd, lay=lay, wl=wl, sp=sp, cd=cd, f_stat=f_stat,
            alpha=alpha, p_emit=p_emit, u_read=u_read, gate=gate,
            gamma_q=gamma_q, bus_dot=bus_dot,
            emit_final=emit_final, S_in=S_in, denom=denom, denom_all=denom_all,
            td_mat=td_mat, s_read=s_read,
            x_step=x_step, z_step=z_step,
        )
        return aq, pmove, cache

    def population_writes_on_steps(self, world_j, X_steps, Z_steps=None, mode=None):
        """Compute exact frozen write tensor D (B_s, L, H) for a single world `world_j` on B_s steps."""
        s = slice(world_j * self.N, (world_j + 1) * self.N)
        al = self.alive[s]
        idx = torch.arange(world_j * self.N, (world_j + 1) * self.N, device=self.dev)[al]
        if len(idx) == 0:
            return torch.zeros(X_steps.shape[0], self.L, self.H, device=self.dev)
        nd = self.node[idx]
        lay = nd // self.H
        x_s = X_steps[:, nd].T  # (n, B_s)
        z_s = Z_steps[:, lay, :].transpose(0, 1) if (Z_steps is not None and self.Kg > 0) else None
        # Evaluate using a single-world view (map wi -> 0)
        old_wid = self.wid[idx].clone()
        self.wid[idx] = 0
        old_W = self.W
        self.W = 1
        try:
            aq, _ = self.forward_steps(idx, x_s, z_s, mode=mode, return_cache=False)
            sc, _, _ = density_preserving_scales(
                aq, nd, torch.zeros(len(idx), dtype=torch.long, device=self.dev),
                1, self.L, self.H, self.cfg.node_cap, self.cfg.budget_mode, self.cfg.layer_cap, self.cfg.global_cap
            )
            B_s = X_steps.shape[0]
            D = torch.zeros(self.NODES, B_s, device=self.dev)
            D.index_add_(0, nd, aq * sc)
            return D.T.view(B_s, self.L, self.H)
        finally:
            self.wid[idx] = old_wid
            self.W = old_W

    def sleep_tick(self, q_idx, seq_idx, seq_G, seq_m, X_step, Z_step=None, pay_mask=None,
                   step_credit_override=None, no_rescue_mask=None, return_stats=True):
        """Run ONE ultra-fast vectorized sleep tick over all W worlds on batch `q_idx` (Q,).

        Args:
            q_idx:    (Q,) question indices drawn for this tick
            seq_idx:  (Q_all, Kmax) step row index per question (-1 padded)
            seq_G:    (N_steps, L*H) half/float Qwen gradients per step
            seq_m:    (W, N_steps) current base margins per world and step (from Day or DualSurrogate)
            X_step:   (N_steps, L*H) or (Q_all, L*H) standardized own-neuron activations
            Z_step:   optional (N_steps, L, Kg) or (Q_all, L, Kg) residual PCA features
            pay_mask: optional (W, Q) float mask (1 = paid question, 0 = unpaid)

        Returns:
            metrics dict (rescues, damages, net, mean_norm, layer_norms, bus_credit_share)
        """
        cfg = self.cfg
        dev = self.dev
        idx = self.alive.nonzero().squeeze(1)
        n = len(idx)
        if n == 0:
            return dict(alive=0, rescues=0.0, damages=0.0, net=0.0)

        Q = len(q_idx)
        S_rows = seq_idx[q_idx]  # (Q, Kmax)
        ok = S_rows >= 0         # (Q, Kmax)
        Kmax = S_rows.shape[1]
        # Flatten valid steps for this batch -> B_s unique step rows!
        flat_mask = ok.reshape(-1)
        flat_steps = S_rows.reshape(-1)[flat_mask]  # (B_s,)
        B_s = len(flat_steps)
        step_q_local = torch.arange(Q, device=dev)[:, None].expand(Q, Kmax).reshape(-1)[flat_mask]
        step_k_local = torch.arange(Kmax, device=dev)[None, :].expand(Q, Kmax).reshape(-1)[flat_mask]

        wi = self.wid[idx]
        nd = self.node[idx]
        lay = nd // self.H

        # Gather local perception (and G together in one fused Triton launch on CUDA when aligned!)
        G_s = None
        if HAS_TRITON and dev.type == "cuda" and X_step.shape[0] == seq_G.shape[0]:
            x_s, G_s = gather_xg_triton(X_step, seq_G, flat_steps, nd)
        elif X_step.shape[0] == seq_G.shape[0]:
            x_s = X_step[flat_steps[:, None], nd[None, :]].float().T  # (n, B_s)
        else:
            q_for_step = q_idx[step_q_local]
            x_s = X_step[q_for_step[:, None], nd[None, :]].float().T  # (n, B_s)

        z_s = None
        if Z_step is not None and self.Kg > 0:
            if Z_step.shape[0] == seq_G.shape[0]:
                z_s = Z_step[flat_steps][:, lay, :].float().transpose(0, 1)  # (n, B_s, Kg)
            else:
                q_for_step = q_idx[step_q_local]
                z_s = Z_step[q_for_step][:, lay, :].float().transpose(0, 1)

        # 1. Forward through parasites + own causal colony bus
        aq, pmove, cache = self.forward_steps(idx, x_s, z_s, step_q_idx=step_q_local, return_cache=True)

        # 2. Density-preserving global-aware norm scaling (no dense (W, B_s, NODES) tensor!)
        sc, layer_nrm, _ = density_preserving_scales(
            aq, nd, wi, self.W, self.L, self.H, cfg.node_cap, cfg.budget_mode, cfg.layer_cap, cfg.global_cap
        )

        # 3. Sparse dot product with Qwen's G on the active steps -> shift (W, Q, Kmax)
        if G_s is None:
            G_s = seq_G[flat_steps[:, None], nd[None, :]].float().T  # (n, B_s)
        c_step = cfg.f_scale * aq * sc * G_s      # (n, B_s)
        shift_flat = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, c_step)  # (W, B_s)

        shk = torch.zeros(self.W, Q, Kmax, device=dev)
        shk[:, step_q_local, step_k_local] = shift_flat

        Sc = S_rows.clamp_min(0)
        mk = seq_m[:, Sc]  # (W, Q, Kmax)
        if cfg.margin_noise > 0.0:
            mk = mk + cfg.margin_noise * torch.randn(mk.shape, device=dev, generator=self.gen)
        ok_w = ok.unsqueeze(0).expand(self.W, -1, -1)

        # 4. Fixed whole-answer multi-step verdict & step attribution weights
        v, step_w, M_old, M_new = compute_seq_verdict_and_credit_weights(mk, shk, ok_w)  # (W, Q), (W, Q, Kmax)
        if pay_mask is not None:
            v = v * pay_mask
        nr_w = None
        if no_rescue_mask is not None:
            nr_w = no_rescue_mask.unsqueeze(0).expand(self.W, -1) if no_rescue_mask.dim() == 1 else no_rescue_mask
            # Penalty-only safeguard: keep 100% of damage penalties (v < 0), pay 0 positive reward for rescues!
            v = torch.where(nr_w & (v > 0), torch.zeros_like(v), v)

        # Map question verdicts & step weights back onto the B_s flattened steps: (W, B_s)
        # Signed effective weight per step = w_s * v_s (in [-1, +1]):
        #   - Whole-answer rescue (+1.0 split across rescued steps) and whole-answer damage (-1.0 on broken steps)
        #     are NEVER diluted (protects C against partial-step reward hacking!).
        #   - Optional bounded partial-step shaping (`cfg.step_credit > 0`) on still-failing questions
        #     (M_old <= 0 and M_new <= 0): adds +step_credit / K per flipped step k (and -step_credit / K per
        #     regressed step k), giving a smooth stepping-stone gradient on multi-token answers (sign -> d1 -> d2)
        #     at 0.0 ms runtime overhead!
        v_eff = torch.where(v < 0, v * float(cfg.damage_mult), v) if cfg.damage_mult != 1.0 else v
        eff_w = step_w * v_eff.unsqueeze(2)  # (W, Q, Kmax)
        sc_eff = cfg.step_credit if step_credit_override is None else float(step_credit_override)
        if sc_eff > 0.0:
            still_fail = (M_old <= 0) & (M_new <= 0)  # (W, Q)
            if cfg.partial_mode == "tanh_fail" and cfg.margin_tau > 0.0:
                active = ok_w
                if cfg.prefix_credit:
                    fail = ((mk <= 0) & ok_w).int()
                    previous_failures = fail.cumsum(dim=2) - fail
                    active = ok_w & (previous_failures == 0)
                neg_act = active & (mk <= 0)
                pos_act = active & (mk > 0)
                inv_t = 1.0 / cfg.margin_tau
                # Non-vanishing bounded progress on failing bifurcations (works on deep negative margins too!),
                # while only penalizing regression on already-passing steps (never rewards inflating +3 -> +4).
                v_neg = torch.tanh(shk * inv_t) * neg_act.float()
                v_pos = (torch.sigmoid((mk + shk) * inv_t) - torch.sigmoid(mk * inv_t)).clamp_max(0.0) * pos_act.float()
                n_neg = neg_act.float().sum(dim=2, keepdim=True).clamp_min(1.0)
                partial = (sc_eff / n_neg) * (v_neg + v_pos) * still_fail.unsqueeze(2).float()
            else:
                if cfg.margin_tau > 0.0:
                    inv_t = 1.0 / cfg.margin_tau
                    v_k = (torch.sigmoid((mk + shk) * inv_t) - torch.sigmoid(mk * inv_t)) * ok_w.float()
                else:
                    v_k = (((mk + shk) > 0).float() - (mk > 0).float()) * ok_w.float()  # (W, Q, Kmax) in {-1, 0, +1}
                n_steps_q = ok_w.float().sum(dim=2, keepdim=True).clamp_min(1.0)
                partial = (sc_eff / n_steps_q) * v_k * still_fail.unsqueeze(2).float()
                if cfg.prefix_credit:
                    # Causal prefix gate: on a still-failing sequence, only credit/penalize steps up to the
                    # FIRST originally failing step k* (repairs reasoning bifurcations in autoregressive order!).
                    fail = ((mk <= 0) & ok_w).int()
                    if cfg.prefix_credit_legacy:
                        partial = partial * (fail.cumsum(dim=2) <= 1).float()
                    else:
                        previous_failures = fail.cumsum(dim=2) - fail
                        partial = partial * (previous_failures == 0).float()
            if pay_mask is not None:
                partial = partial * pay_mask.unsqueeze(2)
            if nr_w is not None:
                partial = torch.where(nr_w.unsqueeze(2) & (partial > 0), torch.zeros_like(partial), partial)
            eff_w = eff_w + partial

        ew_s = eff_w[:, step_q_local, step_k_local]       # (W, B_s) signed weight per step
        v_s = ew_s.sign()                                 # (W, B_s) in {-1, 0, +1}
        w_s = ew_s.abs()                                  # (W, B_s) magnitude in [0, 1]

        # 5. Actuator directional influence credit
        pos = c_step.clamp_min(0.0)
        neg = (-c_step).clamp_min(0.0)
        sp_ = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, pos)
        sn_ = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, neg)

        vi_s = v_s[wi]  # (n, B_s)
        wi_s = w_s[wi]  # (n, B_s)
        share_act = torch.where(
            vi_s > 0, pos / sp_[wi].clamp_min(1e-12),
            torch.where(vi_s < 0, neg / sn_[wi].clamp_min(1e-12), torch.zeros_like(c_step))
        )
        pay_act_step = cfg.kappa * wi_s * vi_s * share_act  # (n, B_s)
        pay_act = pay_act_step.sum(dim=1)                   # (n,)

        # 6. Exact signed directional backward credit through the private colony bus (`channel_credit`)
        lam = cfg.channel_credit if cfg.channel_mode in ("live", "shuffle") else 0.0
        pay_emit = torch.zeros(n, device=dev)
        if lam > 0.0:
            # Directional derivative of linearized payoff w.r.t. actuator write aq (always signed toward RIGHT!)
            S_norm = torch.where(vi_s > 0, sp_[wi], torch.where(vi_s < 0, sn_[wi], torch.zeros_like(vi_s)))
            rate = torch.where(S_norm > 0, wi_s * vi_s.abs() / S_norm.clamp_min(1e-12), torch.zeros_like(vi_s))
            dJda = cfg.kappa * cfg.f_scale * sc * rate * G_s  # (n, B_s)

            # Sensitivity of aq = alpha * sigmoid(gamma + u . s_read) w.r.t. s_read (n, B_s, C)
            ft = torch.float16 if dev.type == "cuda" else torch.float32
            g_ = cache["gate"]
            d_gate = dJda * cache["alpha"].unsqueeze(1) * g_ * (1.0 - g_)  # (n, B_s) fp32
            d_sread = (d_gate.to(ft).unsqueeze(2) * cache["u_read"].to(ft).unsqueeze(1))  # (n, B_s, C)

            # Scatter into (W * L, B_s * C) and run reverse causal prefix-sum to upstream emitters!
            delta_bus = torch.zeros(self.W * self.L, B_s * self.C, device=dev, dtype=ft)
            delta_bus.index_add_(0, cache["wl"], d_sread.reshape(n, B_s * self.C))
            delta_bus = delta_bus.float().view(self.W, self.L, B_s, self.C).permute(0, 2, 1, 3)  # (W, B_s, L, C)
            delta_emit = causal_bus_backward_credit(
                delta_bus, cache["denom"],
                top_down_rho=(cfg.step_decay if cfg.top_down else 0.0),
                denom_all=cache.get("denom_all"),
                td_mat=cache.get("td_mat"),
            )  # (W, B_s, L, C)

            # Each emitter's signed directional alignment with downstream credit (+ fused Lamarck reductions on GPU!)
            de_wl = delta_emit.permute(0, 2, 1, 3).contiguous().view(self.W * self.L, B_s, self.C).to(ft)
            use_triton_bwd = (
                HAS_TRITON and dev.type == "cuda"
                and self.C in (4, 8, 16) and self.Kg in (0, 4, 8, 16)
            )
            if use_triton_bwd:
                score_e, d_uread_t, d_emit_s_t, d_emit_x_t, d_ez_t = sleep_backward_reduce_triton(
                    de_wl, cache["wl"], cache["emit_final"], cache["p_emit"], x_s,
                    d_gate, cache["s_read"], z_s, self.C, self.Kg,
                    do_lamarck=(cfg.learn_mode == "lamarck"),
                )
            else:
                de_i = de_wl[cache["wl"]]                                                            # (n, B_s, C)
                score_e = ((de_i * cache["emit_final"]).sum(dim=2).float() * cache["p_emit"][:, None])  # (n, B_s)

            # Contingent, strictly conserving energy transfer: each actuator only pays upstream emitters in
            # proportion to how much it actually USED the bus (`|bus_dot| / (|bus_dot| + |gamma_q| + 1)`).
            # Zero flat tax when local perception suffices (prevents live < cut penalty on T/L/Q!).
            bus_use = cache["bus_dot"].abs() / (cache["bus_dot"].abs() + cache["gamma_q"].abs() + 1.0)
            lam_eff = lam * bus_use  # (n, B_s) in [0, lam]
            pool_pos = lam_eff * pay_act_step.clamp_min(0.0)
            pool_neg = lam_eff * (-pay_act_step).clamp_min(0.0)
            W_pos = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, pool_pos)
            W_neg = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, pool_neg)

            e_pos = score_e.clamp_min(0.0)
            e_neg = (-score_e).clamp_min(0.0)
            Se_pos = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, e_pos)
            Se_neg = torch.zeros(self.W, B_s, device=dev).index_add_(0, wi, e_neg)

            got_pos = torch.where(Se_pos[wi] > 0, W_pos[wi] * e_pos / Se_pos[wi].clamp_min(1e-12), torch.zeros_like(e_pos))
            got_neg = torch.where(Se_neg[wi] > 0, W_neg[wi] * e_neg / Se_neg[wi].clamp_min(1e-12), torch.zeros_like(e_neg))
            pay_emit = (got_pos - got_neg).sum(dim=1)

            # Deduct only the energy actually redistributed (conserves total energy exactly!)
            has_ep = (Se_pos[wi] > 0).float()
            has_en = (Se_neg[wi] > 0).float()
            pay_act = (pay_act_step - has_ep * pool_pos + has_en * pool_neg).sum(dim=1)
            self.earned_ch[idx] += pay_emit

            # Optional Lamarckian code gradient accumulation (actuator + emitter + PCA-z pathways!)
            if cfg.learn_mode == "lamarck":
                d_alpha = (dJda * (1.0 - cache["alpha"].unsqueeze(1) ** 2) * g_).sum(dim=1)  # (n,)
                d_gamma_s = d_gate.sum(dim=1)                                                # (n,)
                d_gamma_x = (d_gate * x_s).sum(dim=1)                                        # (n,)
                if use_triton_bwd:
                    d_uread, d_emit_s, d_emit_x = d_uread_t, d_emit_s_t, d_emit_x_t
                else:
                    d_uread = (d_gate.to(ft).unsqueeze(2) * cache["s_read"]).sum(dim=1, dtype=torch.float32)  # (n, C)
                    ef = cache["emit_final"]
                    d_elin = de_i * cache["p_emit"].to(ft)[:, None, None] * (1.0 - ef * ef)  # (n, B_s, C) in ft
                    d_emit_s = d_elin.sum(dim=1, dtype=torch.float32)                         # (n, C)
                    d_emit_x = (d_elin * x_s.to(ft).unsqueeze(2)).sum(dim=1, dtype=torch.float32)  # (n, C)

                do_stat = torch.zeros(n, self.p_out, device=dev)
                do_x = torch.zeros(n, self.p_out, device=dev)
                do_stat[:, 0] = d_alpha
                do_stat[:, 1] = d_gamma_s
                do_x[:, 1] = d_gamma_x
                do_stat[:, 4:4 + self.C] = d_uread
                do_stat[:, 4 + self.C:4 + 2 * self.C] = d_emit_s
                do_x[:, 4 + self.C:4 + 2 * self.C] = d_emit_x

                sp = cache["sp"]
                vp_stat = torch.einsum("nkp,np->nk", self.V[sp, :, :4], cache["f_stat"])
                vp_x = self.V[sp, :, 4]
                gu_stat = torch.einsum("nko,no->nk", self.U[sp], do_stat)
                gu_x = torch.einsum("nko,no->nk", self.U[sp], do_x)
                grad_c = gu_stat * vp_stat + gu_x * vp_x
                if z_s is not None and self.Kg > 0:
                    Vz = self.V[sp, :, 5:5 + self.Kg]  # (n, K, Kg)
                    d_gz = torch.einsum("ns,nsd->nd", d_gate, z_s)  # (n, Kg)
                    grad_c = grad_c + self.U[sp, :, 1] * torch.einsum("nkd,nd->nk", Vz, d_gz)
                    d_ez = d_ez_t if use_triton_bwd else torch.bmm(d_elin.to(ft).transpose(1, 2), z_s.to(ft)).float()  # (n, C, Kg)
                    # sum_{c,d} U[sp, k, 4+C+c] * d_ez[n, c, d] * Vz[n, k, d]
                    Ue_d = torch.bmm(self.U[sp, :, 4 + self.C:4 + 2 * self.C], d_ez)  # (n, K, Kg)
                    grad_c = grad_c + (Ue_d * Vz).sum(dim=2)
                self.gacc[idx] += grad_c

        elif cfg.learn_mode == "lamarck":
            # Actuator-only Lamarck gradient when channel_credit == 0 or cut
            S_norm = torch.where(vi_s > 0, sp_[wi], torch.where(vi_s < 0, sn_[wi], torch.zeros_like(vi_s)))
            rate = torch.where(S_norm > 0, wi_s * vi_s.abs() / S_norm.clamp_min(1e-12), torch.zeros_like(vi_s))
            dJda = cfg.kappa * cfg.f_scale * sc * rate * G_s
            g_ = cache["gate"]
            d_gate = dJda * cache["alpha"].unsqueeze(1) * g_ * (1.0 - g_)
            do_stat = torch.zeros(n, self.p_out, device=dev)
            do_x = torch.zeros(n, self.p_out, device=dev)
            do_stat[:, 0] = (dJda * (1.0 - cache["alpha"].unsqueeze(1) ** 2) * g_).sum(dim=1)
            do_stat[:, 1] = d_gate.sum(dim=1)
            do_x[:, 1] = (d_gate * x_s).sum(dim=1)
            sp = cache["sp"]
            vp_stat = torch.einsum("nkp,np->nk", self.V[sp, :, :4], cache["f_stat"])
            vp_x = self.V[sp, :, 4]
            grad_c = (torch.einsum("nko,no->nk", self.U[sp], do_stat) * vp_stat
                      + torch.einsum("nko,no->nk", self.U[sp], do_x) * vp_x)
            if z_s is not None and self.Kg > 0:
                Vz = self.V[sp, :, 5:5 + self.Kg]
                d_gz = torch.einsum("ns,nsd->nd", d_gate, z_s)
                grad_c = grad_c + self.U[sp, :, 1] * torch.einsum("nkd,nd->nk", Vz, d_gz)
            self.gacc[idx] += grad_c

        pay = pay_act + pay_emit
        self.earned[idx] += pay
        self.lived[idx] += 1.0

        # 7. Energy update & mortality
        n_w = torch.zeros(self.W, device=dev).index_add_(0, wi, torch.ones(n, device=dev))
        self.E[idx] += cfg.basal / n_w[wi].clamp_min(1.0) + pay - cfg.metabolism
        self.age[idx] += 1.0
        dead_mask = (self.E[idx] <= 0.0) | (torch.rand(n, device=dev, generator=self.gen) < cfg.mortality)
        self.alive[idx[dead_mask]] = False

        # 8. Movement (substrate edges + occasional long-range layer jump so colonies freely explore all 24 layers)
        idx = self.alive.nonzero().squeeze(1)
        if len(idx) > 0:
            self._move_and_reproduce(idx)

        # 9. Lamarck episode update
        self.tick += 1
        if cfg.learn_mode == "lamarck" and (self.tick % cfg.episode == 0):
            upd = (self.alive & self.ep_full).nonzero().squeeze(1)
            if len(upd) > 0:
                dc = cfg.eta * self.gacc[upd]
                nrm = dc.norm(dim=1, keepdim=True)
                dc = dc * (cfg.step_clip / nrm.clamp_min(1e-12)).clamp(max=1.0)
                self.code[upd] = (self.code[upd] + dc).clamp(-1.0, 1.0)
            self.gacc.zero_()
            self.ep_full.copy_(self.alive)

        if not return_stats:
            return None
        rescues = float((v > 0).float().sum(1).mean())
        damages = float((v < 0).float().sum(1).mean())
        return dict(
            alive=int(self.alive.sum()) / float(self.W),
            rescues=rescues,
            damages=damages,
            net=rescues - damages,
            mean_layer_norm=float(layer_nrm.mean()),
            max_layer_norm=float(layer_nrm.max()),
            bus_credit_abs=float(pay_emit.abs().sum() / (pay_act.abs().sum() + pay_emit.abs().sum() + 1e-12)),
        )

    def _move_and_reproduce(self, idx):
        """Vectorized movement (substrate edges + long-range layer jumps) and local birth with node_cap."""
        cfg = self.cfg
        dev = self.dev
        # Quick move check from static p_move (recompute lightweight move prob)
        wi = self.wid[idx]
        nd = self.node[idx]
        lay = nd // self.H
        sp = self.spc[idx]
        f_stat = torch.stack([
            torch.ones(len(idx), device=dev),
            self.E[idx] / cfg.threshold,
            self.age[idx] / 50.0,
            lay.float() / float(self.L),
        ], dim=1)
        o_mv = (torch.einsum("np,np->n", self.W0[sp, 3, :4], f_stat)
                + (self.U[sp, :, 3] * self.code[idx] * torch.einsum("nkp,np->nk", self.V[sp, :, :4], f_stat)).sum(1))
        pmove = torch.sigmoid(o_mv - 2.0)
        mv = torch.rand(len(idx), device=dev, generator=self.gen) < pmove
        mi = idx[mv]
        if len(mi) > 0:
            kn = self.nbr.shape[1]
            choice = torch.randint(0, kn, (len(mi),), device=dev, generator=self.gen)
            tgt = self.nbr[self.node[mi], choice]
            if cfg.p_jump > 0.0:
                jmp = torch.rand(len(mi), device=dev, generator=self.gen) < cfg.p_jump
                tgt = torch.where(jmp, torch.randint(0, self.NODES, (len(mi),), device=dev, generator=self.gen), tgt)
            occ = torch.zeros(self.W * self.NODES, device=dev).index_add_(
                0, self.wid[idx] * self.NODES + self.node[idx], torch.ones(len(idx), device=dev)
            )
            go = tgt != self.node[mi]
            mi, tgt = mi[go], tgt[go]
            if len(mi) > 0:
                perm = torch.randperm(len(mi), device=dev, generator=self.gen)
                mi, tgt = mi[perm], tgt[perm]
                keys = self.wid[mi] * self.NODES + tgt
                ok = self._place(keys, occ, cfg.node_cap)
                self.node[mi[ok]] = tgt[ok]

        # Births
        ready = idx[self.E[idx] > cfg.threshold]
        if len(ready) == 0:
            return
        free = (~self.alive).nonzero().squeeze(1)
        if len(free) == 0:
            return
        fw = self.wid[free]
        fo = torch.argsort(fw)
        free, fw = free[fo], fw[fo]
        first_free = torch.searchsorted(fw, torch.arange(self.W, device=dev))
        n_free = torch.searchsorted(fw, torch.arange(self.W, device=dev), right=True) - first_free

        rw = self.wid[ready]
        ro = torch.argsort(rw)
        ready, rw = ready[ro], rw[ro]
        rank = torch.arange(len(ready), device=dev) - torch.searchsorted(rw, rw)
        okb = rank < n_free[rw]
        ready, rw = ready[okb], rw[okb]
        if len(ready) == 0:
            return

        # Place offspring on parent neuron, random neighbour, or occasional long-range jump
        occ = torch.zeros(self.W * self.NODES, device=dev).index_add_(
            0, self.wid[idx] * self.NODES + self.node[idx], torch.ones(len(idx), device=dev)
        )
        perm = torch.randperm(len(ready), device=dev, generator=self.gen)
        ready, rw = ready[perm], rw[perm]
        kn = self.nbr.shape[1]
        cands = torch.cat([
            self.node[ready][:, None],
            self.nbr[self.node[ready]].gather(1, torch.rand(len(ready), kn, device=dev, generator=self.gen).argsort(1))
        ], dim=1)
        nd_new = torch.full((len(ready),), -1, dtype=torch.long, device=dev)
        for c_ in range(cands.shape[1]):
            pend = (nd_new < 0).nonzero().squeeze(1)
            if len(pend) == 0:
                break
            okp = self._place(rw[pend] * self.NODES + cands[pend, c_], occ, cfg.node_cap)
            nd_new[pend[okp]] = cands[pend[okp], c_]
        placed = nd_new >= 0
        ready, rw, nd_new = ready[placed], rw[placed], nd_new[placed]
        if len(ready) == 0:
            return

        rwo = torch.argsort(rw, stable=True)
        ready, rw, nd_new = ready[rwo], rw[rwo], nd_new[rwo]
        rank = torch.arange(len(ready), device=dev) - torch.searchsorted(rw, rw)
        slots = free[first_free[rw] + rank]

        cc = (self.code[ready] + cfg.sigma * torch.randn(len(ready), self.K, device=dev, generator=self.gen)).clamp(-1.0, 1.0)
        sp_new = self.spc[ready].clone()
        newsp = torch.rand(len(ready), device=dev, generator=self.gen) < cfg.p_species
        k_new = int(newsp.sum())
        if k_new > 0:
            used = torch.zeros(cfg.s_max, dtype=torch.bool, device=dev)
            used[self.spc[self.alive]] = True
            ids_ = (~used).nonzero().squeeze(1)[:k_new]
            if len(ids_) > 0:
                pick = newsp.nonzero().squeeze(1)[:len(ids_)]
                sp_new[pick] = ids_
                cc[pick] = torch.rand(len(pick), self.K, device=dev, generator=self.gen) * 2.0 - 1.0
                self.W0[ids_] = torch.randn(len(ids_), self.p_out, self.p_in, device=dev, generator=self.gen) / math.sqrt(self.p_in)
                self.U[ids_] = torch.randn(len(ids_), self.K, self.p_out, device=dev, generator=self.gen) / math.sqrt(self.K)
                self.V[ids_] = torch.randn(len(ids_), self.K, self.p_in, device=dev, generator=self.gen) / math.sqrt(self.p_in)
                self.W0[ids_, 4:4 + self.C, :] *= 0.05
                self.U[ids_, :, 4:4 + self.C] *= 0.25

        self.E[ready] *= 0.5
        self.kids[ready] += 1.0
        self.alive[slots] = True
        self.node[slots] = nd_new
        self.spc[slots] = sp_new
        self.code[slots] = cc
        self.E[slots] = self.E[ready]
        self.age[slots] = 0.0
        self.kids[slots] = 0.0
        self.earned[slots] = 0.0
        self.earned_ch[slots] = 0.0
        self.lived[slots] = 0.0
        self.gacc[slots] = 0.0
        self.ep_full[slots] = False

    @staticmethod
    def _place(keys, occ, cap):
        if len(keys) == 0:
            return torch.zeros(0, dtype=torch.bool, device=keys.device)
        order = torch.argsort(keys, stable=True)
        ks = keys[order]
        rank = torch.arange(len(ks), device=keys.device) - torch.searchsorted(ks, ks)
        ok = torch.empty(len(ks), dtype=torch.bool, device=keys.device)
        ok[order] = (occ[ks] + rank) < cap
        occ.index_add_(0, keys, ok.to(occ.dtype))
        return ok

    def layer_profile(self):
        """Diagnostic: fraction of living parasites per layer (L,) to observe emergent regional specialization."""
        idx = self.alive.nonzero().squeeze(1)
        if len(idx) == 0:
            return [0.0] * self.L
        cnt = torch.bincount(self.node[idx] // self.H, minlength=self.L).float()
        return (cnt / cnt.sum().clamp_min(1.0)).cpu().tolist()

    def state_dict(self):
        return dict(
            cfg=self.cfg.to_dict(), tick=self.tick,
            alive=self.alive.cpu(), node=self.node.cpu(), spc=self.spc.cpu(),
            code=self.code.cpu(), E=self.E.cpu(), age=self.age.cpu(),
            W0=self.W0.cpu(), U=self.U.cpu(), V=self.V.cpu(),
        )

    @classmethod
    def from_state_dict(cls, sd, device, nbr=None, cw=None):
        cfg_d = dict(sd["cfg"])
        # Preserve exact behavior of legacy checkpoints saved before top_down existed
        cfg_d.setdefault("top_down", False)
        cfg = ColonyConfig(**cfg_d)
        obj = cls(cfg, device=device, nbr=nbr, cw=cw)
        obj.tick = int(sd.get("tick", 0))
        for k in ("alive", "node", "spc", "code", "E", "age", "W0", "U", "V"):
            getattr(obj, k).copy_(sd[k].to(obj.dev))
        return obj
