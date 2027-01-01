"""Dory2-Native LoopSeam + Sparse ReLU² Cross-Attempt Anti-Attractor (Tabu Search) Colony.

Implements a first-principles test-time causal exploration colony natively over Dory2's architectural primitives:
  1. `Dory2LoopSeam` (`Loop[0] -> Loop[1]` and `Loop[1] -> OutputBlock` via `on_loop_seam`):
     - Reads native recurrent state `(state_in, state_out, delta = state_out - state_in)` plus per-problem
       orthonormalized failed-attractor subspaces `(S_tabu, D_tabu)` and in-life EMA memory (`s_self_ema`,
       `life_scalars`, 8-dim Baldwin trace `life_h`).
     - Computes an evolved dynamic seam gate `g_seam` (silence-by-default on anchors when `has_tabu == 0`).
     - Applies exact Gram-Schmidt orthogonal anti-attractor repulsion (`-alpha_s * P_S(s_out) - alpha_d * P_D(delta)`)
       with norm-preservation mixing, PLUS an evolved low-rank orthogonal impulse (`D -> R -> D`, explicitly projected
       perpendicular to `S_tabu` and norm-capped) directly at `Loop[0] -> Loop[1]` so Dory2's own 24-layer `Loop[1]`
       block integrates the steering natively in-distribution!
  2. Recurrent Sparse `ReLU²` MLP Layers (dynamically discovered, e.g. 10 layers `[15..36]` on Dory2-4B):
     - ONE fused slotted Triton kernel (`_dory2_relu2_tabu_kernel`) per recurrent MLP layer executes IN-PLACE on
       `mixer.down_proj` input `x_flat` across ALL concurrent requests in the batch:
         * Updates per-neuron in-life EMA `u_ema`
         * Optionally harvests live normalized `u_attractor` for zero-prefill multi-attempt tabu accumulation
         * Shuts down neurons overlapping prior failed attractors (`u * u_tabu`, `u_ema * u_tabu`) or stuck in
           circular self-repetition (`u * u_ema`), modulated by live `g_seam` and evolved per-32-patch weights!

Zero extra prefill passes between sequential tabu attempts: failed trajectories' `(s_attractor, d_attractor,
u_attractor)` are harvested online during Loop 1 decode and pushed straight into the GPU `tabu_bank` via `<1 ms` RPC.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

from colony_world.triton_ops import HAS_TRITON, _sanitize_cc_once, tl, triton

from .bundle import BUNDLE_SCHEMA_VERSION, SERVING_MODE_CAPABILITY, _compute_host_signature
from .runtime import ColonyBatchMetadata, ColonyRuntimeOp, ColonyTokenGroup, register_arch

ARCH_DORY2_LOOP_TABU = "dory2_loop_tabu"
N_SENSORS = 14
LIFE_DIM = 8
DEFAULT_RANK = 16
PATCH_SIZE = 32


def extract_tabu_key(raw_req_id: str) -> str:
    """Resolve stable problem/tabu key from vLLM `request_id`.

    Handles:
      - `col|<cid>|<fs>|<st>|<tabu_key>__a<attempt>-<8hex>` -> `<tabu_key>`
      - `col|<cid>|<fs>|<st>|<tabu_key>-<8hex>` -> `<tabu_key>`
      - `<tabu_key>__a<attempt>-<8hex>` -> `<tabu_key>`
    """
    s = str(raw_req_id)
    if "|" in s:
        s = s.rsplit("|", 1)[-1]
    if "-" in s:
        s = s.rsplit("-", 1)[0]
    if "__" in s:
        s = s.split("__", 1)[0]
    return s


def make_random_dory2_genome(
    *,
    d_model: int = 3072,
    H: int = 12288,
    n_rec_mlp: int = 10,
    n_loops: int = 2,
    rank: int = DEFAULT_RANK,
    seed: int = 0,
    init_scale: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Create a well-conditioned initial genome for `Dory2LoopTabuColony` (CPU float32 tensors).

    Starts with mild, principled anti-attractor priors (repel `S_tabu` on Loop 0, mild `ReLU²` tabu shutdown,
    norm-preserving renorm, small orthogonal impulse) + seeded diversity so Gen 0 spans a rich search space.
    """
    g = torch.Generator().manual_seed(int(seed))
    n_patches = H // PATCH_SIZE

    # Seam gate (n_loops, N_SENSORS) + bias (n_loops,)
    # Sensors (14): [0:has_tabu, 1:attempt_frac, 2:was_trunc, 3:proj_s, 4:proj_d, 5:log_rd,
    #                6:cos_io, 7:self_cos, 8:ema_proj_s, 9:ema_rd1, 10:ema_self_cos, 11:step_frac,
    #                12:relu2_act_excess (AUROC 0.864!), 13:cos01_prev (AUROC 0.714!)]
    seam_gate_w = torch.randn(n_loops, N_SENSORS, generator=g) * init_scale
    seam_gate_w[:, 0] += 0.8   # positive prior on has_tabu
    seam_gate_w[:, 3] += 0.8   # fire stronger when proj_s_tabu is high
    seam_gate_w[:, 7] += 0.4   # fire stronger when self_cos indicates circular loop
    seam_gate_w[:, 8] += 0.5   # in-life EMA of tabu proximity
    seam_gate_w[:, 12] += 0.7  # fire stronger when ReLU² active_frac exceeds normal 17.8% (over-firing!)
    seam_gate_w[:, 13] += 0.4  # fire stronger when Loop0-Loop1 cos01 signals fixed-point stagnation!
    seam_gate_b = torch.tensor([-0.6, -1.0][:n_loops], dtype=torch.float32) + torch.randn(n_loops, generator=g) * 0.35

    # Gram-Schmidt repulsion raw logits -> mapped cleanly via sigmoid/tanh in forward
    # Surgical centered-manifold strengths (1-5% residual deflection -> zero brain damage!)
    alpha_s_raw = torch.tensor([-0.2, -1.5][:n_loops], dtype=torch.float32) + torch.randn(n_loops, generator=g) * 0.5
    alpha_d_raw = torch.tensor([-0.6, -1.8][:n_loops], dtype=torch.float32) + torch.randn(n_loops, generator=g) * 0.5
    alpha_exit_raw = torch.tensor([-1.0, -2.0][:n_loops], dtype=torch.float32) + torch.randn(n_loops, generator=g) * 0.5
    renorm_raw = torch.tensor([1.6, 2.0][:n_loops], dtype=torch.float32) + torch.randn(n_loops, generator=g) * 0.4

    # Low-rank orthogonal impulse: D -> R -> D (orthonormalized projections)
    U_in = torch.randn(n_loops, d_model, rank, generator=g) / math.sqrt(d_model)
    V_out = torch.randn(n_loops, rank, d_model, generator=g) / math.sqrt(d_model)
    V_out = F.normalize(V_out, dim=-1)
    W_cond = torch.randn(n_loops, N_SENSORS + LIFE_DIM, rank, generator=g) * (0.35 / math.sqrt(N_SENSORS + LIFE_DIM))
    impulse_raw = torch.tensor([-1.2, -2.2][:n_loops], dtype=torch.float32) + torch.randn(n_loops, generator=g) * 0.5

    # Baldwin in-life trace update matrix (N_SENSORS, LIFE_DIM)
    W_life = torch.randn(N_SENSORS, LIFE_DIM, generator=g) * (0.5 / math.sqrt(N_SENSORS))

    # 10-layer recurrent ReLU² tabu shutdown weights (operates on centered excess `u_ex = ReLU(u_q - mu_U)`!)
    # mlp_w: [0:u*ut, 1:e*ut, 2:ut, 3:u, 4:e, 5:e*u, 6:was_trunc, 7:bias]
    mlp_w = torch.randn(n_rec_mlp, 8, generator=g) * (0.18 * init_scale / 0.25)
    mlp_w[:, 0] += 0.85   # shut down neurons co-active with Attempt 1's EXCESS failed attractor!
    mlp_w[:, 1] += 0.50   # shut down neurons persistently overlapping Attempt 1's excess!
    mlp_w[:, 2] += 0.35   # direct excess-tabu neuron pressure
    mlp_w[:, 5] += 0.10   # mild self-loop dampening (e * u)
    mlp_w[:, 7] -= 1.35   # conservative sparsity bias (zero collateral damage to normal math neurons!)

    mlp_patch = torch.randn(n_rec_mlp, n_patches, generator=g) * 0.15
    mlp_gamma_raw = torch.full((n_loops, n_rec_mlp), -1.0, dtype=torch.float32) + torch.randn(n_loops, n_rec_mlp, generator=g) * 0.45
    mlp_gamma_raw[0] += 0.25
    mlp_gate_w = torch.randn(n_rec_mlp, 4, generator=g) * 0.25
    mlp_gate_w[:, 0] += 1.0

    return dict(
        seam_gate_w=seam_gate_w.contiguous(),
        seam_gate_b=seam_gate_b.contiguous(),
        alpha_s_raw=alpha_s_raw.contiguous(),
        alpha_d_raw=alpha_d_raw.contiguous(),
        alpha_exit_raw=alpha_exit_raw.contiguous(),
        renorm_raw=renorm_raw.contiguous(),
        U_in=U_in.contiguous(),
        V_out=V_out.contiguous(),
        W_cond=W_cond.contiguous(),
        impulse_raw=impulse_raw.contiguous(),
        W_life=W_life.contiguous(),
        mlp_w=mlp_w.contiguous(),
        mlp_patch=mlp_patch.contiguous(),
        mlp_gamma_raw=mlp_gamma_raw.contiguous(),
        mlp_gate_w=mlp_gate_w.contiguous(),
    )


def mutate_dory2_genome(
    parent_a: Dict[str, torch.Tensor],
    parent_b: Optional[Dict[str, torch.Tensor]] = None,
    *,
    sigma: float = 0.22,
    crossover_p: float = 0.35,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Evolutionary crossover + isotropic Gaussian mutation with structural normalization."""
    g = torch.Generator().manual_seed(int(seed))
    child: Dict[str, torch.Tensor] = {}
    for k, ta in parent_a.items():
        base = ta.detach().float().clone()
        if parent_b is not None and k in parent_b:
            tb = parent_b[k].detach().float()
            if base.ndim == 1:
                m = torch.rand(base.shape, generator=g) < crossover_p
                base = torch.where(m, tb, base)
            else:
                # Blend / row-wise crossover for matrices
                if torch.rand(1, generator=g).item() < 0.5:
                    alpha = float(torch.empty(1).uniform_(0.25, 0.75, generator=g).item())
                    base = alpha * base + (1.0 - alpha) * tb
                else:
                    m = (torch.rand(base.shape[0], generator=g) < crossover_p).view([-1] + [1] * (base.ndim - 1))
                    base = torch.where(m, tb, base)
        # Scale mutation nicely to parameter scale (smaller step on huge projection matrices U_in/V_out)
        if k in ("U_in", "V_out"):
            step = sigma * 0.15 / math.sqrt(float(base.shape[-1] if k == "V_out" else base.shape[-2]))
        elif k == "mlp_patch":
            step = sigma * 0.35
        else:
            step = sigma
        # Sparse/structured noise occasionally so evolution can tweak only seam OR only MLP
        noise = torch.randn(base.shape, generator=g) * step
        val = base + noise
        if k == "V_out":
            val = F.normalize(val, dim=-1)
        elif k in ("alpha_s_raw", "alpha_d_raw", "alpha_exit_raw", "renorm_raw", "impulse_raw", "mlp_gamma_raw"):
            val = val.clamp(-4.5, 3.5)
        elif k == "mlp_patch":
            val = val.clamp(-2.5, 2.5)
        child[k] = val.contiguous()
    return child


def export_dory2_tabu_bundle(
    out_dir: Path,
    colony_id: str,
    genome: Dict[str, torch.Tensor],
    *,
    L: int = 52,
    H: int = 12288,
    d_model: int = 3072,
    rec_mlp_layers: Sequence[int] = (15, 17, 20, 22, 24, 27, 29, 31, 34, 36),
    n_loops: int = 2,
    max_alpha_s: float = 0.35,
    max_alpha_d: float = 0.25,
    max_alpha_exit: float = 0.045,
    max_impulse_frac: float = 0.04,
    max_mlp_gamma: float = 0.55,
    max_seam_perturb: float = 0.075,
    gate_requires_tabu: bool = True,
    manifold_stats: Optional[Dict[str, torch.Tensor]] = None,
    base_model_id: str = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4",
    domain_tags: Optional[List[str]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a `Dory2LoopTabuColony` genome + centered manifold anchors (`mu_S, mu_D, mu_U, v_exit`) as a `.colony` bundle."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to(dtype=torch.float32, device="cpu").contiguous() for k, v in genome.items()}
    if manifold_stats:
        for mk in ("mu_S", "mu_D", "mu_U", "v_exit"):
            if mk in manifold_stats and manifold_stats[mk] is not None:
                tensors[mk] = manifold_stats[mk].detach().to(dtype=torch.float32, device="cpu").contiguous()
    weights_path = out_path / "weights.safetensors"
    st_save_file(tensors, str(weights_path))
    manifest: Dict[str, Any] = dict(
        schema_version=BUNDLE_SCHEMA_VERSION,
        colony_id=str(colony_id),
        arch=ARCH_DORY2_LOOP_TABU,
        serving_mode=SERVING_MODE_CAPABILITY,
        created_at=datetime.now(timezone.utc).isoformat(),
        host_signature=_compute_host_signature(L, H, d_model, base_model_id),
        L=int(L),
        H=int(H),
        d_model=int(d_model),
        rec_mlp_layers=[int(x) for x in rec_mlp_layers],
        n_loops=int(n_loops),
        rank=int(tensors["U_in"].shape[-1]),
        max_alpha_s=float(max_alpha_s),
        max_alpha_d=float(max_alpha_d),
        max_alpha_exit=float(max_alpha_exit),
        max_impulse_frac=float(max_impulse_frac),
        max_mlp_gamma=float(max_mlp_gamma),
        max_seam_perturb=float(max_seam_perturb),
        gate_requires_tabu=bool(gate_requires_tabu),
        default_f_scale=1.0,
        weights_bytes=int(weights_path.stat().st_size),
        domain_tags=list(domain_tags or []),
    )
    if extra_meta:
        manifest["extra_meta"] = extra_meta
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


# -------------------------------------------------------------------------------------------------
# Fused Slotted Triton Kernel for Recurrent Sparse ReLU² Tabu Neuron Shutdown + EMA + Live Harvest
# -------------------------------------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _dory2_relu2_tabu_kernel(
        X, x_stride,
        Rows, Slots, TabuSlots, ActiveGate, WasTrunc,
        Uema, TabuU, LiveU, ActFrac,
        MlpW, MlpPatch,
        l_pos, N_REC, HD, N_PATCH,
        UPDATE_EMA: tl.constexpr,
        HARVEST_U: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """One fused Triton launch per recurrent MLP layer across all M_dec active tokens!

        - Pass 1: computes row RMS + exact ReLU² active-neuron fraction (AUROC=0.864 failure sensor!) over H=12288.
        - Pass 2: updates in-life neuron EMA (`u_ema`), optionally accumulates `LiveU` for zero-prefill
          multi-attempt tabu harvesting, and applies in-place neuron-level tabu shutdown on `X[row, :]`!
        """
        b = tl.program_id(0).to(tl.int64)
        row = tl.load(Rows + b).to(tl.int64)
        sl = tl.load(Slots + b).to(tl.int64)
        tsl = tl.load(TabuSlots + b).to(tl.int64)
        ag = tl.load(ActiveGate + b).to(tl.float32)
        wtrunc = tl.load(WasTrunc + b).to(tl.float32)

        x_ptr = X + row * x_stride
        # Pass 1: exact row RMS + live ReLU² sparsity sensor (`u > 1e-4`)
        ss = 0.0
        nz = 0.0
        for off in range(0, HD, BLOCK):
            j = off + tl.arange(0, BLOCK)
            m = j < HD
            u = tl.load(x_ptr + j, mask=m, other=0.0).to(tl.float32)
            ss += tl.sum(u * u, 0)
            nz += tl.sum((u > 1e-4).to(tl.float32), 0)
        inv_rms = 1.0 / (tl.sqrt(ss / HD) + 1e-6)
        tl.store(ActFrac + b * N_REC + l_pos, nz / HD)

        # Load per-layer 8 scalar weights
        w_base = MlpW + l_pos * 8
        w0 = tl.load(w_base + 0)
        w1 = tl.load(w_base + 1)
        w2 = tl.load(w_base + 2)
        w3 = tl.load(w_base + 3)
        w4 = tl.load(w_base + 4)
        w5 = tl.load(w_base + 5)
        w6 = tl.load(w_base + 6)
        w7 = tl.load(w_base + 7)

        ema_base = Uema + (sl * N_REC + l_pos) * HD
        tab_base = TabuU + (tsl * N_REC + l_pos) * HD
        liv_base = LiveU + (sl * N_REC + l_pos) * HD
        pat_base = MlpPatch + l_pos * N_PATCH

        do_write = ag > 1e-6

        # Pass 2: EMA update, optional harvest, and in-place ReLU² tabu shutdown
        for off in range(0, HD, BLOCK):
            j = off + tl.arange(0, BLOCK)
            m = j < HD
            u = tl.load(x_ptr + j, mask=m, other=0.0).to(tl.float32)
            un = u * inv_rms
            e_old = tl.load(ema_base + j, mask=m, other=0.0).to(tl.float32)
            e_new = 0.85 * e_old + 0.15 * un
            if UPDATE_EMA:
                tl.store(ema_base + j, e_new.to(Uema.dtype.element_ty), mask=m)
            if HARVEST_U:
                lu = tl.load(liv_base + j, mask=m, other=0.0)
                tl.store(liv_base + j, lu + un, mask=m)
            if do_write:
                ut = tl.load(tab_base + j, mask=m, other=0.0).to(tl.float32)
                pj = j // 32
                pb = tl.load(pat_base + pj, mask=m & (pj < N_PATCH), other=0.0)
                z = (
                    w0 * (un * ut)
                    + w1 * (e_new * ut)
                    + w2 * ut
                    + w3 * un
                    + w4 * e_new
                    + w5 * (e_new * un)
                    + w6 * wtrunc
                    + w7
                    + pb
                )
                off_p = tl.sigmoid(4.0 * z) * ag
                u_new = u * (1.0 - off_p)
                tl.store(x_ptr + j, u_new.to(X.dtype.element_ty), mask=m)


@register_arch(ARCH_DORY2_LOOP_TABU)
class Dory2LoopTabuColonyOp(ColonyRuntimeOp):
    """Production vLLM + Triton runtime operator for `Dory2LoopTabuColony`."""
    arch = ARCH_DORY2_LOOP_TABU

    def __init__(
        self,
        manifest: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        tp_rank: int = 0,
        tp_size: int = 1,
        max_tabu_slots: int = 128,
        max_tabu_k: int = 8,
        init_req_cap: int = 48,
    ):
        super().__init__(manifest, tensors, device, tp_rank=tp_rank, tp_size=tp_size)
        if tp_size != 1:
            raise NotImplementedError("Dory2LoopTabuColonyOp currently supports tp_size=1.")
        if HAS_TRITON and self.device.type == "cuda":
            _sanitize_cc_once()
        self.use_triton = bool(HAS_TRITON and self.device.type == "cuda")

        self.rec_mlp_layers: List[int] = [int(x) for x in manifest["rec_mlp_layers"]]
        self.mlp_pos: Dict[int, int] = {li: i for i, li in enumerate(self.rec_mlp_layers)}
        self.n_rec = len(self.rec_mlp_layers)
        self.n_loops = int(manifest.get("n_loops", 2))
        self.rank = int(manifest.get("rank", DEFAULT_RANK))
        self.n_patches = self.H // PATCH_SIZE
        self.max_alpha_s = float(manifest.get("max_alpha_s", 0.35))
        self.max_alpha_d = float(manifest.get("max_alpha_d", 0.25))
        self.max_alpha_exit = float(manifest.get("max_alpha_exit", 0.045))
        self.max_impulse_frac = float(manifest.get("max_impulse_frac", 0.04))
        self.max_mlp_gamma = float(manifest.get("max_mlp_gamma", 0.55))
        self.max_seam_perturb = float(manifest.get("max_seam_perturb", 0.075))
        self.gate_requires_tabu = bool(manifest.get("gate_requires_tabu", True))

        # Centered manifold anchors (`mu_S`, `mu_D`, `mu_U`, `v_exit`): strip universal language cone (0.916 cos!)
        # so tabu repulsion operates STRICTLY in the isotropic problem-specific semantic subspace!
        self._mu_S: Optional[torch.Tensor] = None
        self._mu_S_unit: Optional[torch.Tensor] = None
        self._mu_D: Optional[torch.Tensor] = None
        self._mu_D_unit: Optional[torch.Tensor] = None
        self._mu_U: Optional[torch.Tensor] = None
        self._v_exit: Optional[torch.Tensor] = None
        self.set_manifold_stats(
            mu_S=tensors.get("mu_S"),
            mu_D=tensors.get("mu_D"),
            mu_U=tensors.get("mu_U"),
            v_exit=tensors.get("v_exit"),
        )

        # Runtime ablation / feature switches (hot-toggleable via RPC without touching weights!)
        self.enable_seam_repulsion: bool = True
        self.enable_seam_impulse: bool = True
        self.enable_seam_exit: bool = True
        self.enable_mlp_shutdown: bool = True
        self.force_zero_tabu: bool = False
        self.harvest_live_attractors: bool = False
        self.tabu_remap: Dict[str, str] = {}  # optional key remap for Shuffled-Tabu causal ablation!

        # Load genome tensors onto GPU
        self.genome: Dict[str, torch.Tensor] = {}
        self.load_genome_tensors(tensors)

        # Dynamic GPU per-request slot pool
        self._cap = 0
        self._free_slots: List[int] = []
        self._slot_of: Dict[str, int] = {}
        self._s_self_ema: Optional[torch.Tensor] = None       # (cap, D) f32
        self._life_scalars: Optional[torch.Tensor] = None     # (cap, 8) f32: [ema_ps, ema_pd, ema_rd0, ema_rd1, ema_sc, step_cnt, ema_act, ema_cos01]
        self._life_h: Optional[torch.Tensor] = None           # (cap, LIFE_DIM) f32
        self._prev_gate: Optional[torch.Tensor] = None        # (cap,) f32
        self._prev_ps: Optional[torch.Tensor] = None          # (cap,) f32
        self._prev_sc: Optional[torch.Tensor] = None          # (cap,) f32
        self._u_ema: Optional[torch.Tensor] = None            # (cap, n_rec, H) f16
        # Optional live attractor harvest buffers (allocated lazily only when `harvest_live_attractors=True`!)
        self._live_s_sum: Optional[torch.Tensor] = None       # (cap, D) f32
        self._live_d_sum: Optional[torch.Tensor] = None       # (cap, D) f32
        self._live_u_sum: Optional[torch.Tensor] = None       # (cap, n_rec, H) f32
        self._live_cnt: Optional[torch.Tensor] = None         # (cap,) int32
        self._harvest_cache: Dict[str, Dict[str, Any]] = {}   # finalized CPU harvest per rid when released
        self._grow_req_pool(max(16, int(init_req_cap)))

        # GPU Tabu Bank (slot 0 is ALWAYS reserved as all-zero empty slot!)
        self.max_tabu_slots = int(max_tabu_slots)
        self.max_tabu_k = int(max_tabu_k)
        self._tabu_key_to_slot: Dict[str, int] = {}
        self._tabu_next_slot: int = 1
        self._tabu_S = torch.zeros(self.max_tabu_slots, self.max_tabu_k, self.d_model, device=self.device, dtype=torch.float32)
        self._tabu_D = torch.zeros(self.max_tabu_slots, self.max_tabu_k, self.d_model, device=self.device, dtype=torch.float32)
        self._tabu_U = torch.zeros(self.max_tabu_slots, self.n_rec, self.H, device=self.device, dtype=torch.float16)
        self._tabu_K = torch.zeros(self.max_tabu_slots, device=self.device, dtype=torch.int32)
        self._tabu_was_trunc = torch.zeros(self.max_tabu_slots, device=self.device, dtype=torch.float32)
        self._tabu_u_count = torch.zeros(self.max_tabu_slots, device=self.device, dtype=torch.float32)

        # Telemetry stats accumulated asynchronously on GPU (ZERO `.item()` syncs during decode!)
        self._stat_gpu = torch.zeros(6, device=self.device, dtype=torch.float64)
        self.reset_stats()

    def set_manifold_stats(
        self,
        *,
        mu_S: Optional[torch.Tensor] = None,
        mu_D: Optional[torch.Tensor] = None,
        mu_U: Optional[torch.Tensor] = None,
        v_exit: Optional[torch.Tensor] = None,
    ) -> None:
        if mu_S is not None:
            self._mu_S = mu_S.detach().to(device=self.device, dtype=torch.float32).flatten()
            self._mu_S_unit = F.normalize(self._mu_S, dim=-1)
        if mu_D is not None:
            self._mu_D = mu_D.detach().to(device=self.device, dtype=torch.float32).flatten()
            self._mu_D_unit = F.normalize(self._mu_D, dim=-1)
        if mu_U is not None:
            self._mu_U = mu_U.detach().to(device=self.device, dtype=torch.float32).contiguous()
        if v_exit is not None:
            vx = v_exit.detach().to(device=self.device, dtype=torch.float32).flatten()
            if self._mu_S_unit is not None:
                vx = vx - torch.dot(vx, self._mu_S_unit) * self._mu_S_unit
            self._v_exit = F.normalize(vx, dim=-1)

    # ---- Hot-swap genome & stats ---------------------------------------------------------------
    def load_genome_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        req_keys = (
            "seam_gate_w", "seam_gate_b", "alpha_s_raw", "alpha_d_raw", "renorm_raw",
            "U_in", "V_out", "W_cond", "impulse_raw", "W_life",
            "mlp_w", "mlp_patch", "mlp_gamma_raw", "mlp_gate_w",
        )
        for k in req_keys:
            if k not in tensors:
                raise KeyError(f"Missing Dory2LoopTabuColony genome tensor '{k}'")
            self.genome[k] = tensors[k].detach().to(device=self.device, dtype=torch.float32).contiguous()
        if "alpha_exit_raw" in tensors:
            self.genome["alpha_exit_raw"] = tensors["alpha_exit_raw"].detach().to(device=self.device, dtype=torch.float32).contiguous()
        else:
            self.genome["alpha_exit_raw"] = torch.full((self.n_loops,), -2.0, device=self.device, dtype=torch.float32)
        # Precompute bounded positive/signed strengths
        self._alpha_s = torch.sigmoid(self.genome["alpha_s_raw"]) * self.max_alpha_s
        self._alpha_d = torch.tanh(self.genome["alpha_d_raw"]) * self.max_alpha_d
        self._alpha_exit = torch.tanh(self.genome["alpha_exit_raw"]) * self.max_alpha_exit
        self._renorm = torch.sigmoid(self.genome["renorm_raw"])
        self._imp_cap = torch.sigmoid(self.genome["impulse_raw"]) * self.max_impulse_frac
        self._mlp_gamma = torch.sigmoid(self.genome["mlp_gamma_raw"]) * self.max_mlp_gamma

    def reset_stats(self) -> None:
        self.stat_seam_tokens: int = 0
        self.stat_mlp_calls: int = 0
        self._stat_gpu.zero_()

    def get_stats(self) -> Dict[str, Any]:
        n = max(1, int(self.stat_seam_tokens))
        nm = max(1, int(self.stat_mlp_calls))
        vals = self._stat_gpu.tolist()
        return dict(
            seam_tokens=int(self.stat_seam_tokens),
            mean_g0=round(vals[0] / n, 4),
            mean_g1=round(vals[1] / n, 4),
            mean_proj_s_before=round(vals[2] / n, 4),
            mean_proj_s_after=round(vals[3] / n, 4),
            mean_rel_perturb0=round(vals[4] / n, 4),
            mean_mlp_active_gate=round(vals[5] / nm, 4),
            n_tabu_keys=len(self._tabu_key_to_slot),
        )

    # ---- GPU Tabu Bank API ---------------------------------------------------------------------
    def clear_tabu_bank(self) -> None:
        self._tabu_key_to_slot.clear()
        self._tabu_next_slot = 1
        self._tabu_S.zero_()
        self._tabu_D.zero_()
        self._tabu_U.zero_()
        self._tabu_K.zero_()
        self._tabu_was_trunc.zero_()
        self._tabu_u_count.zero_()
        self.tabu_remap.clear()

    def _gram_schmidt_append(self, bank: torch.Tensor, slot: int, cur_k: int, vec: torch.Tensor) -> int:
        """Append `vec` (D,) into orthonormal basis `bank[slot, :cur_k, :]` on GPU; returns new K."""
        v = vec.detach().to(device=self.device, dtype=torch.float32).flatten()
        n0 = float(v.norm().item())
        if n0 < 1e-6:
            return cur_k
        v = v / n0
        if cur_k > 0:
            basis = bank[slot, :cur_k]  # (cur_k, D)
            proj = (basis @ v) @ basis
            v = v - proj
            n1 = float(v.norm().item())
            if n1 < 1e-3:
                # Nearly collinear with existing basis — skip redundant vector
                return cur_k
            v = v / n1
        if cur_k < self.max_tabu_k:
            bank[slot, cur_k].copy_(v)
            return cur_k + 1
        # Rolling replacement of oldest vector if K >= max_tabu_k
        bank[slot, :-1].copy_(bank[slot, 1:].clone())
        bank[slot, -1].copy_(v)
        # Re-orthonormalize all K vectors cleanly
        Q, _ = torch.linalg.qr(bank[slot].T, mode="reduced")
        bank[slot].copy_(Q.T)
        return self.max_tabu_k

    def push_tabu_entry(
        self,
        tabu_key: str,
        s_vec: Optional[torch.Tensor],
        d_vec: Optional[torch.Tensor],
        u_mat: Optional[torch.Tensor],
        *,
        was_trunc: bool = False,
        replace: bool = False,
    ) -> int:
        """Insert or accumulate a failed trajectory's `(s_attractor, d_attractor, u_attractor)` into GPU bank."""
        key = str(tabu_key)
        sl = self._tabu_key_to_slot.get(key)
        if sl is None:
            if self._tabu_next_slot >= self.max_tabu_slots:
                raise RuntimeError(f"Tabu bank full (max_tabu_slots={self.max_tabu_slots}); clear unused keys.")
            sl = self._tabu_next_slot
            self._tabu_next_slot += 1
            self._tabu_key_to_slot[key] = sl
            replace = True
        if replace:
            self._tabu_S[sl].zero_()
            self._tabu_D[sl].zero_()
            self._tabu_U[sl].zero_()
            self._tabu_K[sl] = 0
            self._tabu_u_count[sl] = 0.0
            self._tabu_was_trunc[sl] = 0.0

        cur_k = int(self._tabu_K[sl].item())
        new_k = cur_k
        if s_vec is not None:
            sv = s_vec.detach().to(device=self.device, dtype=torch.float32).flatten()
            if self._mu_S is not None:
                # Center & project orthogonal to universal language cone `mu_S_unit`!
                sv = F.normalize(sv, dim=-1) - self._mu_S
                sv = sv - torch.dot(sv, self._mu_S_unit) * self._mu_S_unit
            new_k = self._gram_schmidt_append(self._tabu_S, sl, cur_k, sv)
        if d_vec is not None:
            dv = d_vec.detach().to(device=self.device, dtype=torch.float32).flatten()
            if self._mu_D is not None:
                dv = F.normalize(dv, dim=-1) - self._mu_D
                dv = dv - torch.dot(dv, self._mu_D_unit) * self._mu_D_unit
            self._gram_schmidt_append(self._tabu_D, sl, min(cur_k, self.max_tabu_k), dv)
        if s_vec is not None or d_vec is not None:
            self._tabu_K[sl] = max(new_k, min(cur_k + 1, self.max_tabu_k))
        if u_mat is not None:
            um = u_mat.detach().to(device=self.device, dtype=torch.float32)
            if self._mu_U is not None:
                # Isolate ONLY problem-specific EXCESS/OVER-FIRED neurons (`ReLU(u_q - mu_U)`)!
                um = (um - self._mu_U).clamp_min(0.0)
            cnt = float(self._tabu_u_count[sl].item())
            if cnt <= 0.0:
                self._tabu_U[sl].copy_(um.to(torch.float16))
            else:
                # Elementwise max-blend emphasizes ALL neurons hammered in ANY failed attempt!
                cur_u = self._tabu_U[sl].float()
                blended = 0.5 * torch.maximum(cur_u, um) + 0.5 * ((cur_u * cnt + um) / (cnt + 1.0))
                self._tabu_U[sl].copy_(blended.to(torch.float16))
            self._tabu_u_count[sl] = cnt + 1.0
        # Track rolling fraction of prior attempts that truncated in <think>
        prev_n = max(0.0, float(cur_k))
        prev_tr = float(self._tabu_was_trunc[sl].item())
        self._tabu_was_trunc[sl] = (prev_tr * prev_n + (1.0 if was_trunc else 0.0)) / (prev_n + 1.0)
        return sl

    def _resolve_tabu_slot(self, raw_req_id: str) -> int:
        if self.force_zero_tabu:
            return 0
        key = extract_tabu_key(raw_req_id)
        if self.tabu_remap:
            key = self.tabu_remap.get(key, key)
        return int(self._tabu_key_to_slot.get(key, 0))

    # ---- Per-request slot pool & zero-prefill live attractor harvesting ------------------------
    def _ensure_harvest_buffers(self) -> None:
        if self._live_s_sum is not None and self._live_s_sum.shape[0] == self._cap:
            return
        self._live_s_sum = torch.zeros(self._cap, self.d_model, device=self.device, dtype=torch.float32)
        self._live_d_sum = torch.zeros(self._cap, self.d_model, device=self.device, dtype=torch.float32)
        self._live_u_sum = torch.zeros(self._cap, self.n_rec, self.H, device=self.device, dtype=torch.float32)
        self._live_cnt = torch.zeros(self._cap, device=self.device, dtype=torch.int32)

    def _grow_req_pool(self, new_cap: int) -> None:
        old = self._cap
        if new_cap <= old:
            return
        def _grow(t: Optional[torch.Tensor], tail: Tuple[int, ...], dt: torch.dtype) -> torch.Tensor:
            out = torch.zeros((new_cap,) + tail, device=self.device, dtype=dt)
            if t is not None and old > 0:
                out[:old].copy_(t)
            return out
        self._s_self_ema = _grow(self._s_self_ema, (self.d_model,), torch.float32)
        self._life_scalars = _grow(self._life_scalars, (8,), torch.float32)
        self._life_h = _grow(self._life_h, (LIFE_DIM,), torch.float32)
        self._prev_gate = _grow(self._prev_gate, (), torch.float32)
        self._prev_ps = _grow(self._prev_ps, (), torch.float32)
        self._prev_sc = _grow(self._prev_sc, (), torch.float32)
        self._u_ema = _grow(self._u_ema, (self.n_rec, self.H), torch.float16)
        if self._live_s_sum is not None:
            self._live_s_sum = _grow(self._live_s_sum, (self.d_model,), torch.float32)
            self._live_d_sum = _grow(self._live_d_sum, (self.d_model,), torch.float32)
            self._live_u_sum = _grow(self._live_u_sum, (self.n_rec, self.H), torch.float32)
            self._live_cnt = _grow(self._live_cnt, (), torch.int32)
        self._free_slots.extend(range(new_cap - 1, old - 1, -1))
        self._cap = new_cap

    def _zero_slots(self, sl_t: torch.Tensor) -> None:
        self._s_self_ema.index_fill_(0, sl_t, 0.0)
        self._life_scalars.index_fill_(0, sl_t, 0.0)
        self._life_h.index_fill_(0, sl_t, 0.0)
        self._prev_gate.index_fill_(0, sl_t, 0.0)
        self._prev_ps.index_fill_(0, sl_t, 0.0)
        self._prev_sc.index_fill_(0, sl_t, 0.0)
        self._u_ema.index_fill_(0, sl_t, 0.0)
        if self._live_s_sum is not None:
            self._live_s_sum.index_fill_(0, sl_t, 0.0)
            self._live_d_sum.index_fill_(0, sl_t, 0.0)
            self._live_u_sum.index_fill_(0, sl_t, 0.0)
            self._live_cnt.index_fill_(0, sl_t, 0)

    def _finalize_harvest_slot(self, rid: str, sl: int) -> None:
        if not self.harvest_live_attractors or self._live_cnt is None:
            return
        cnt = int(self._live_cnt[sl].item())
        if cnt <= 0:
            return
        s_vec = F.normalize(self._live_s_sum[sl], dim=-1).to(torch.float16).cpu()
        d_vec = F.normalize(self._live_d_sum[sl], dim=-1).to(torch.float16).cpu()
        u_mat = (self._live_u_sum[sl] / float(cnt)).to(torch.float16).cpu()
        key = extract_tabu_key(rid)
        self._harvest_cache[key] = dict(s_attractor=s_vec, d_attractor=d_vec, u_attractor=u_mat, n_steps=cnt)

    def pop_harvested_attractors(self) -> Dict[str, Dict[str, Any]]:
        """Pop all harvested live `(s, d, u)` attractors (also flushing any still-active slots)."""
        for rid, sl in list(self._slot_of.items()):
            self._finalize_harvest_slot(rid, sl)
        out = dict(self._harvest_cache)
        self._harvest_cache.clear()
        return out

    def init_request_state(self) -> Dict[str, Any]:
        if not self._free_slots:
            self._grow_req_pool(max(16, self._cap * 2))
        return {"slot": self._free_slots.pop(), "needs_zero": True}

    def release_request_state(self, state: Dict[str, Any]) -> None:
        sl = state.pop("slot", None)
        rid = state.pop("rid", None)
        if sl is not None and rid is not None:
            self._finalize_harvest_slot(str(rid), int(sl))
        if rid is not None:
            self._slot_of.pop(rid, None)
        if sl is not None:
            self._free_slots.append(int(sl))

    # ---- Per-step `_fused` hooks called by `ColonyExecutionContext` / `ColonyDownProjWrapper` ---
    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        tok_cpu = group.tok_indices_cpu if group is not None else list(range(n_tokens))
        rids_all = meta.token_req_ids

        # Group flat tokens into contiguous per-request spans
        spans: List[List[Any]] = []
        for loc_i, g_tok in enumerate(tok_cpu):
            rid = rids_all[g_tok]
            if spans and spans[-1][0] == rid:
                spans[-1][1].append(g_tok)
            else:
                spans.append([rid, [g_tok]])

        dec_rows: List[int] = []
        dec_slots: List[int] = []
        dec_tslots: List[int] = []
        dec_on: List[float] = []
        dec_dose: List[float] = []
        to_zero: List[int] = []

        f_scales_cpu = meta.token_f_scales.tolist()
        act_cpu = None if meta.all_active else meta.token_active.tolist()

        for rid, g_toks in spans:
            if rid == "__pad__":
                continue
            rst = req_states.get(rid) if req_states is not None else None
            if rst is None:
                rst = self.init_request_state()
                if req_states is not None:
                    req_states[rid] = rst
            elif "slot" not in rst:
                rst.update(self.init_request_state())
            rst["rid"] = rid
            sl = int(rst["slot"])
            self._slot_of[rid] = sl
            if rst.get("needs_zero", False):
                to_zero.append(sl)
                rst["needs_zero"] = False

            # Act on decode tokens (len == 1) AND on the final token of prompt prefill (generates token 0!)
            if len(g_toks) == 1:
                g_t = g_toks[0]
            elif rid in meta.req_last_tok_idx and g_toks[-1] == meta.req_last_tok_idx[rid]:
                g_t = g_toks[-1]
            else:
                continue

            dose_v = float(f_scales_cpu[g_t])
            act_ok = (True if act_cpu is None else bool(act_cpu[g_t])) and (dose_v > 0.0)
            dec_rows.append(g_t)
            dec_slots.append(sl)
            dec_tslots.append(self._resolve_tabu_slot(rid))
            dec_on.append(1.0 if act_ok else 0.0)
            dec_dose.append(dose_v)

        if self.harvest_live_attractors:
            self._ensure_harvest_buffers()
        if to_zero:
            self._zero_slots(torch.tensor(to_zero, dtype=torch.long, device=self.device))

        M = len(dec_rows)
        any_on_raw = any(v > 0.0 for v in dec_on)
        any_tabu_raw = any(t > 0 for t in dec_tslots)
        any_eff = any_on_raw and (any_tabu_raw or not self.gate_requires_tabu)
        st: Dict[str, Any] = dict(_fused=self, M=M)
        if M > 0:
            rows_t = torch.tensor(dec_rows, dtype=torch.long, device=self.device)
            slots_t = torch.tensor(dec_slots, dtype=torch.long, device=self.device)
            tslots_t = torch.tensor(dec_tslots, dtype=torch.long, device=self.device)
            on_t = torch.tensor(dec_on, dtype=torch.float32, device=self.device)
            dose_t = torch.tensor(dec_dose, dtype=torch.float32, device=self.device)
            st.update(
                rows=rows_t,
                slots=slots_t,
                tslots=tslots_t,
                on=on_t,
                dose=dose_t,
                any_on=any_eff,
                was_trunc=self._tabu_was_trunc.index_select(0, tslots_t),
                # Live loop-0 -> loop-1 carried scalars (initialized from previous token's memory!)
                cur_g_seam=self._prev_gate.index_select(0, slots_t),
                cur_proj_s=self._prev_ps.index_select(0, slots_t),
                cur_self_cos=self._prev_sc.index_select(0, slots_t),
                cur_step_frac=(self._life_scalars.index_select(0, slots_t)[:, 5] / 1024.0).clamp_max(2.0),
                act_frac=torch.zeros(M, self.n_rec, device=self.device, dtype=torch.float32),
            )
        return st

    def layer_pre(self, layer_i: int, h_sub: torch.Tensor, st: Dict[str, Any]) -> None:
        # No extra per-layer pre-hook work needed — LoopSeam + ReLU² operate directly on native Dory2 states!
        return None

    # ---- Native Dory2 LoopSeam Hook (`Loop[0] -> Loop[1]` and `Loop[1] -> OutputBlock`) --------
    def on_loop_seam(
        self,
        loop_idx: int,
        state_in: Optional[torch.Tensor],
        state_out: Optional[torch.Tensor],
        input_h: Optional[torch.Tensor],
        loop_counts: Optional[torch.Tensor],
        ctx: Any,
        st: Optional[Dict[str, Any]],
    ) -> Optional[torch.Tensor]:
        if st is None or state_in is None or state_out is None:
            return None
        M = int(st.get("M", 0))
        if M <= 0 or loop_idx >= self.n_loops:
            return None

        rows = st["rows"]
        slots = st["slots"]
        tslots = st["tslots"]
        on_t = st["on"]
        dose_t = st["dose"]

        s_in = state_in.index_select(0, rows).float()    # (M, D)
        s_out = state_out.index_select(0, rows).float()  # (M, D)
        delta = s_out - s_in

        s_in_norm = s_in.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        s_out_norm = s_out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        s_in_n = s_in / s_in_norm
        s_out_n = s_out / s_out_norm
        d_n = delta / d_norm
        rel_delta = (d_norm / s_in_norm).squeeze(-1)     # (M,)
        cos_io = (s_in_n * s_out_n).sum(dim=-1)          # (M,)

        # Tabu subspace projections (exact orthonormal basis lookup, <0.03 ms!)
        t_k = self._tabu_K.index_select(0, tslots)       # (M,) int32
        has_tabu = (t_k > 0).float()                     # (M,)
        attempt_frac = (t_k.float() / 4.0).clamp_max(1.0)
        was_trunc = st["was_trunc"]

        S_basis = self._tabu_S.index_select(0, tslots)   # (M, K, D), strictly orthogonal to `mu_S_unit`!
        D_basis = self._tabu_D.index_select(0, tslots)   # (M, K, D), strictly orthogonal to `mu_D_unit`!
        # Center live state by removing universal language cone component before measuring tabu proximity!
        if self._mu_S_unit is not None:
            s_out_c = s_out - (s_out @ self._mu_S_unit).unsqueeze(-1) * self._mu_S_unit.unsqueeze(0)
            s_c_norm = s_out_c.norm(dim=-1).clamp_min(1e-6)
        else:
            s_out_c = s_out
            s_c_norm = s_out_norm.squeeze(-1)
        if self._mu_D_unit is not None:
            delta_c = delta - (delta @ self._mu_D_unit).unsqueeze(-1) * self._mu_D_unit.unsqueeze(0)
            d_c_norm = delta_c.norm(dim=-1).clamp_min(1e-6)
        else:
            delta_c = delta
            d_c_norm = d_norm.squeeze(-1)

        # Note: unused basis rows `k >= t_k` are exact zeros, so einsum cleanly sums only active `0..t_k-1`!
        c_s = torch.einsum("mkd,md->mk", S_basis, s_out_c)     # (M, K)
        proj_s_vec = torch.einsum("mk,mkd->md", c_s, S_basis)  # (M, D) strictly perpendicular to `mu_S_unit`!
        proj_s_norm = (proj_s_vec.norm(dim=-1) / s_c_norm).clamp(0.0, 1.0)

        c_d = torch.einsum("mkd,md->mk", D_basis, delta_c)     # (M, K)
        proj_d_vec = torch.einsum("mk,mkd->md", c_d, D_basis)  # (M, D)
        proj_d_norm = (proj_d_vec.norm(dim=-1) / d_c_norm).clamp(0.0, 1.0)

        # In-life memory readout + live ReLU² sparsity excess (AUROC=0.864) & inter-loop cos01 (AUROC=0.714)!
        ls = self._life_scalars.index_select(0, slots)   # (M, 8)
        s_self = self._s_self_ema.index_select(0, slots) # (M, D)
        s_self_n = s_self / s_self.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self_cos = (s_out_n * s_self_n).sum(dim=-1) * (ls[:, 5] > 0.5).float()
        step_frac = (ls[:, 5] / 1024.0).clamp_max(2.0)
        act_mean = st["act_frac"].mean(dim=-1)           # live mean ReLU² active frac across 10 layers (~0.178 solved vs 0.201 trunc)
        act_excess = (act_mean - 0.180) * 15.0           # centered & O(1) scaled!
        if loop_idx == 0:
            st["l0_out_n"] = s_out_n
            cos01_live = ls[:, 7]                        # previous token's EMA cos01
        else:
            l0n = st.get("l0_out_n")
            cos01_live = (l0n * s_out_n).sum(dim=-1) if (l0n is not None and l0n.shape == s_out_n.shape) else ls[:, 7]

        sensors = torch.stack([
            has_tabu,
            attempt_frac,
            was_trunc,
            proj_s_norm,
            proj_d_norm,
            torch.log1p(rel_delta) / 4.0,
            cos_io,
            self_cos,
            ls[:, 0],  # ema_proj_s
            ls[:, 3],  # ema_rd1
            ls[:, 4],  # ema_self_cos
            step_frac,
            act_excess,
            (cos01_live - 0.36) * 5.0,
        ], dim=-1)  # (M, 14)

        # Dynamic evolved seam gate (strict silence when `on == 0` or `dose == 0`, and optional `has_tabu` guard!)
        g_raw = torch.sigmoid(sensors @ self.genome["seam_gate_w"][loop_idx] + self.genome["seam_gate_b"][loop_idx])
        if self.gate_requires_tabu:
            g_raw = g_raw * has_tabu
        g_eff = g_raw * on_t * dose_t.clamp(0.0, 2.0)

        # Publish live loop-0 sensors for upcoming Loop[1] Triton ReLU² kernels!
        st["cur_g_seam"] = g_eff
        st["cur_proj_s"] = proj_s_norm
        st["cur_self_cos"] = self_cos
        st["cur_step_frac"] = step_frac

        any_eff = bool(st.get("any_on", False))
        s_new = s_out
        if any_eff:
            # 1) Exact Gram-Schmidt anti-attractor repulsion along `S_tabu` & `D_tabu`
            if self.enable_seam_repulsion:
                a_s = (self._alpha_s[loop_idx] * g_eff).unsqueeze(-1)
                a_d = (self._alpha_d[loop_idx] * g_eff).unsqueeze(-1)
                s_rep = s_out - a_s * proj_s_vec - a_d * proj_d_vec
                # Norm-preserving blend prevents residual collapse or explosion!
                rn = self._renorm[loop_idx]
                s_renorm = s_rep * (s_out_norm / s_rep.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                s_new = (1.0 - rn) * s_rep + rn * s_renorm

            # 2) Evolved low-rank orthogonal impulse (`D -> R -> D`), explicitly perpendicular to `mu_S` & `S_tabu`!
            if self.enable_seam_impulse:
                lh = self._life_h.index_select(0, slots)  # (M, LIFE_DIM)
                cond_in = torch.cat([sensors, lh], dim=-1)  # (M, 22)
                z_imp = torch.tanh(s_out_n @ self.genome["U_in"][loop_idx] + cond_in @ self.genome["W_cond"][loop_idx])
                raw_imp = z_imp @ self.genome["V_out"][loop_idx]  # (M, D)
                if self._mu_S_unit is not None:
                    raw_imp = raw_imp - (raw_imp @ self._mu_S_unit).unsqueeze(-1) * self._mu_S_unit.unsqueeze(0)
                # Project orthogonal to `S_tabu` so impulse NEVER pushes back into ANY failed attractor!
                imp_c = torch.einsum("mkd,md->mk", S_basis, raw_imp)
                imp_orth = raw_imp - torch.einsum("mk,mkd->md", imp_c, S_basis)
                imp_n = imp_orth.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                cap_n = self._imp_cap[loop_idx] * s_out_norm
                imp_scaled = imp_orth * (cap_n / imp_n).clamp_max(1.0) * g_eff.unsqueeze(-1)
                s_new = s_new + imp_scaled

            # 3) Optional evolved convergence-exit nudge (`v_exit`, strictly orthogonal to `mu_S` & `S_tabu`!)
            if self.enable_seam_exit and self._v_exit is not None:
                vx = self._v_exit.unsqueeze(0).expand(M, -1)
                vx_c = torch.einsum("mkd,md->mk", S_basis, vx)
                vx_orth = F.normalize(vx - torch.einsum("mk,mkd->md", vx_c, S_basis), dim=-1)
                # Modulate by `was_trunc` + `g_eff` so it specifically assists breaking circular <think> traps!
                exit_scale = self._alpha_exit[loop_idx] * g_eff * (0.35 + 0.65 * was_trunc)
                s_new = s_new + (exit_scale.unsqueeze(-1) * s_out_norm) * vx_orth

            # Final surgical safety norm clamp (hard cap `max_seam_perturb = 7.5%` of ||s_out|| -> zero collapse!)
            tot_diff = s_new - s_out
            td_n = tot_diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            max_diff = self.max_seam_perturb * s_out_norm
            s_new = s_out + tot_diff * (max_diff / td_n).clamp_max(1.0)

        # Async GPU telemetry & in-life state update (ZERO `.item()` GPU-CPU syncs!)
        if loop_idx == 0:
            self.stat_seam_tokens += M
            self._stat_gpu[0].add_(g_eff.sum().double())
            self._stat_gpu[2].add_(proj_s_norm.sum().double())
            if self._mu_S_unit is not None:
                s_new_c = s_new - (s_new @ self._mu_S_unit).unsqueeze(-1) * self._mu_S_unit.unsqueeze(0)
                s_new_cn = s_new_c.norm(dim=-1).clamp_min(1e-6)
            else:
                s_new_c = s_new
                s_new_cn = s_new.norm(dim=-1).clamp_min(1e-6)
            c_after = torch.einsum("mkd,md->mk", S_basis, s_new_c)
            ps_after = (torch.einsum("mk,mkd->md", c_after, S_basis).norm(dim=-1) / s_new_cn).clamp(0.0, 1.0)
            self._stat_gpu[3].add_(ps_after.sum().double())
            self._stat_gpu[4].add_(((s_new - s_out).norm(dim=-1) / s_out_norm.squeeze(-1)).sum().double())
            st["rd0_val"] = torch.log1p(rel_delta) / 4.0
        elif loop_idx == self.n_loops - 1:
            self._stat_gpu[1].add_(g_eff.sum().double())
            # Update in-life memory ONCE per token at final loop seam!
            new_s_ema = 0.92 * s_self + 0.08 * s_out_n
            self._s_self_ema.index_copy_(0, slots, new_s_ema)
            new_ls = ls.clone()
            new_ls[:, 0] = 0.88 * ls[:, 0] + 0.12 * proj_s_norm
            new_ls[:, 1] = 0.88 * ls[:, 1] + 0.12 * proj_d_norm
            new_ls[:, 2] = 0.88 * ls[:, 2] + 0.12 * st.get("rd0_val", torch.log1p(rel_delta) / 4.0)
            new_ls[:, 3] = 0.88 * ls[:, 3] + 0.12 * (torch.log1p(rel_delta) / 4.0)
            new_ls[:, 4] = 0.88 * ls[:, 4] + 0.12 * self_cos
            new_ls[:, 5] = ls[:, 5] + 1.0
            new_ls[:, 6] = 0.88 * ls[:, 6] + 0.12 * act_mean
            new_ls[:, 7] = 0.88 * ls[:, 7] + 0.12 * cos01_live
            self._life_scalars.index_copy_(0, slots, new_ls)
            # Baldwin in-life latent trace update
            lh_prev = self._life_h.index_select(0, slots)
            lh_new = 0.92 * lh_prev + 0.08 * torch.tanh(sensors @ self.genome["W_life"])
            self._life_h.index_copy_(0, slots, lh_new)
            # Carry gate into next token's Loop 0
            self._prev_gate.index_copy_(0, slots, g_eff)
            self._prev_ps.index_copy_(0, slots, proj_s_norm)
            self._prev_sc.index_copy_(0, slots, self_cos)
            # Zero-prefill live attractor harvest (records the actual generated trajectory!)
            if self.harvest_live_attractors and self._live_s_sum is not None:
                self._live_s_sum.index_add_(0, slots, F.normalize(s_new, dim=-1))
                self._live_d_sum.index_add_(0, slots, F.normalize(s_new - s_in, dim=-1))
                self._live_cnt.index_add_(0, slots, torch.ones(M, device=self.device, dtype=torch.int32))

        if not any_eff:
            return None
        # Write steered states cleanly into `state_out` (avoid mutating shared view if caller expects new tensor)
        out_mod = state_out.clone()
        out_mod.index_copy_(0, rows, s_new.to(state_out.dtype))
        return out_mod

    # ---- Recurrent Sparse ReLU² MLP Tabu Shutdown Hook (Fused Triton Kernel!) ------------------
    def apply(self, layer_i: int, x_flat: torch.Tensor, rows: Optional[torch.Tensor], st: Dict[str, Any]) -> None:
        from .vllm_plugin import get_active_colony_context

        l_pos = self.mlp_pos.get(int(layer_i))
        if l_pos is None:
            return
        M = int(st.get("M", 0))
        if M <= 0:
            return
        ctx = get_active_colony_context()
        loop_idx = int(getattr(ctx, "current_loop_idx", 0)) if ctx is not None else 0
        if loop_idx < 0 or loop_idx >= self.n_loops:
            return

        update_ema = (loop_idx == self.n_loops - 1)
        harvest_u = bool(self.harvest_live_attractors and update_ema and self._live_u_sum is not None)

        # Compute per-token layer-modulated active shutdown gate in `[0, max_mlp_gamma]`
        if self.enable_mlp_shutdown and st.get("any_on", False):
            gw = self.genome["mlp_gate_w"][l_pos]  # (4,)
            g_mod = torch.sigmoid(
                gw[0] * st["cur_g_seam"]
                + gw[1] * st["cur_proj_s"]
                + gw[2] * st["cur_self_cos"]
                + gw[3] * st["cur_step_frac"]
            )
            # Strict silence when seam gate / dose / on is zero!
            has_live = (st["cur_g_seam"] > 1e-6).float()
            active_gate = (
                self._mlp_gamma[loop_idx, l_pos]
                * g_mod
                * st["on"]
                * st["dose"].clamp(0.0, 2.0)
                * (has_live if self.gate_requires_tabu else 1.0)
            ).clamp(0.0, self.max_mlp_gamma).contiguous()
            self._stat_gpu[5].add_(active_gate.mean().double())
            self.stat_mlp_calls += 1
        else:
            if not update_ema and not harvest_u:
                return
            active_gate = torch.zeros(M, device=self.device, dtype=torch.float32)

        if self.use_triton:
            live_ptr = self._live_u_sum if harvest_u else self._u_ema
            _dory2_relu2_tabu_kernel[(M,)](
                x_flat, x_flat.stride(0),
                st["rows"], st["slots"], st["tslots"], active_gate, st["was_trunc"],
                self._u_ema, self._tabu_U, live_ptr, st["act_frac"],
                self.genome["mlp_w"], self.genome["mlp_patch"],
                l_pos, self.n_rec, self.H, self.n_patches,
                UPDATE_EMA=update_ema,
                HARVEST_U=harvest_u,
                BLOCK=1024,
            )
            return

        # Exact PyTorch fallback (for CPU unit tests)
        d_rows = st["rows"]
        d_slots = st["slots"]
        d_tslots = st["tslots"]
        u = x_flat.index_select(0, d_rows).float()
        st["act_frac"][:, l_pos] = (u > 1e-4).float().mean(dim=-1)
        rms = u.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        un = u / rms
        e_old = self._u_ema.index_select(0, d_slots)[:, l_pos, :].float()
        e_new = 0.85 * e_old + 0.15 * un
        if update_ema:
            self._u_ema[d_slots, l_pos, :] = e_new.to(torch.float16)
        if harvest_u:
            self._live_u_sum[d_slots, l_pos, :] += un
        if bool((active_gate > 1e-6).any().item()):
            ut = self._tabu_U.index_select(0, d_tslots)[:, l_pos, :].float()
            w = self.genome["mlp_w"][l_pos]
            pb = self.genome["mlp_patch"][l_pos].repeat_interleave(PATCH_SIZE)[None, :]
            wt = st["was_trunc"][:, None]
            z = w[0] * (un * ut) + w[1] * (e_new * ut) + w[2] * ut + w[3] * un + w[4] * e_new + w[5] * (e_new * un) + w[6] * wt + w[7] + pb
            off_p = torch.sigmoid(4.0 * z) * active_gate[:, None]
            x_flat.index_copy_(0, d_rows, (u * (1.0 - off_p)).to(x_flat.dtype))

    # Required abstract methods (unused because `_fused` fast path runs directly!)
    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        return None

    def on_mlp_down_proj_pre(self, layer_i, x_sub, tok_indices, meta, step_scratch, req_states):
        return None
