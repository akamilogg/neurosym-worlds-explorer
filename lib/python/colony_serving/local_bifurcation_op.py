"""Architecture-General Local Bifurcation Colony (`v4_local_bifurcation`).

Implements Vía B — Local Bifurcation Causal Exploration — over universal transformer primitives
(`hidden_states`, mid-depth `mlp.down_proj` neurons, token entropy `H_t`, and verifier pass/fail),
with ZERO model-specific hacks (works identically on Qwen, Llama, Mistral, Dory2, etc.):

  1. **Organ 1 — Causal Fork Selector (`score_forks_with_genome`):**
     Compact evolved 2-layer MLP `(10 -> 16 -> 1)` scoring every candidate fork `t*` in a failed trace from
     universal features `[H_t, is_bnd, pos_frac, log_pos, dist_to_loop, h_shift, h_novelty, h_drift16, h_drift48, rel_diff]`
     to pinpoint strategic mathematical bifurcations (rather than cosmetic wording forks!).

  2. **Organ 2 — Local Window Anti-Snap-Back Colony (`LocalBifurcationColonyOp`, active ONLY for `W = 48` tokens!):**
     Uses the exact **LOCAL differential branch contrast** right around fork `t*`:
         `Delta_h_branch = normalize(h_fail[t* : t*+W] - h_pre[t*-32 : t*])`
         `Delta_u_branch = ReLU(u_fail[t* : t*+W] - u_pre[t*-32 : t*])`
     Subtracting `pre` from `fail` on the exact same problem 32 tokens apart CANCELS OUT both the universal
     language cone and the problem's mathematical topic identically — isolating ONLY the differential circuit
     that led Attempt 1 down the failed branch!
     During the short divergence burst `tau in [0 .. W-1]` (with smooth cosine taper `cos(pi/2 * tau / W)`):
       - **One-sided Snap-Back Repulsion** at `mid_res_layer`: fires ONLY when the live branch drifts BACK
         along `+Delta_h_branch` (`max(0, <(h - h_pre), Delta_h_branch>)`), plus an evolved low-rank orthogonal
         exploration impulse strictly perpendicular to BOTH `h_pre` and `Delta_h_branch`.
       - **Fused Slotted Triton MLP Neuron Shutdown** (`_local_bifurcation_mlp_kernel`) across 8 dynamically
         discovered mid-depth MLP layers: surgically suppresses ONLY neurons co-active with `Delta_u_branch`!
     After `W = 48` tokens, the new branch is locked into the prefix and the remaining `~1,500` tokens run
     100% clean inside native vLLM `CUDA Graphs` (~580 tok/s) -> net wall-clock cost ratio `c ≈ 1.0x`!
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

ARCH_V4_LOCAL_BIFURCATION = "v4_local_bifurcation"
FORK_FEAT_DIM = 10
N_SNAP_SENSORS = 8
LIFE_DIM = 6
DEFAULT_RANK = 16
PATCH_SIZE = 32


def extract_fork_key(raw_req_id: str) -> str:
    """Resolve stable fork key from vLLM `request_id` (`col|...|q042_f0__tag-8hex` -> `q042_f0`)."""
    s = str(raw_req_id)
    if "|" in s:
        s = s.rsplit("|", 1)[-1]
    if "-" in s:
        s = s.rsplit("-", 1)[0]
    if "__" in s:
        s = s.split("__", 1)[0]
    return s


def fork_feature_vector(f: Dict[str, Any]) -> List[float]:
    """Build universal 10-dim feature vector for one candidate fork `f` (zero model-specific features!)."""
    hf = f.get("h_feats") or [0.0, 0.0, 0.0, 0.0, 0.0]
    t = int(f["t"])
    return [
        float(f["H"]) / 2.5,
        1.0 if f.get("is_bnd", False) else 0.0,
        float(f.get("pos_frac", 0.0)),
        math.log1p(max(0, t)) / 7.5,
        float(f.get("dist_to_loop", 0.0)),
        float(hf[0]) * 4.0,  # h_shift
        float(hf[1]) * 4.0,  # h_novelty
        float(hf[2]) * 4.0,  # h_drift16 (lasting downstream shift!)
        float(hf[3]) * 4.0,  # h_drift48
        float(hf[4]),        # rel_diff
    ]


def score_forks_with_genome(
    genome: Dict[str, torch.Tensor],
    forks: Sequence[Dict[str, Any]],
    *,
    k: int = 4,
    min_gap: int = 32,
) -> List[Tuple[int, float]]:
    """Score candidate forks with Organ 1 (`ColonyForkScorer` MLP) and return top-k spaced `(fork_idx, score)`."""
    if not forks:
        return []
    X = torch.tensor([fork_feature_vector(f) for f in forks], dtype=torch.float32)  # (N_f, 10)
    w1 = genome["fork_w1"].detach().float().cpu()
    b1 = genome["fork_b1"].detach().float().cpu()
    w2 = genome["fork_w2"].detach().float().cpu()
    b2 = genome["fork_b2"].detach().float().cpu()
    h = torch.tanh(X @ w1 + b1)
    scores = (h @ w2 + b2).squeeze(-1).tolist()

    order = sorted(range(len(forks)), key=lambda i: scores[i], reverse=True)
    chosen: List[Tuple[int, float]] = []
    for i in order:
        ti = int(forks[i]["t"])
        if all(abs(ti - int(forks[j]["t"])) >= min_gap for j, _ in chosen):
            chosen.append((i, float(scores[i])))
            if len(chosen) >= k:
                break
    if len(chosen) < k:
        for i in order:
            if all(i != j for j, _ in chosen):
                chosen.append((i, float(scores[i])))
                if len(chosen) >= k:
                    break
    return chosen


def make_random_local_bifurcation_genome(
    *,
    d_model: int = 3072,
    H: int = 12288,
    n_mlp: int = 8,
    rank: int = DEFAULT_RANK,
    seed: int = 0,
    init_scale: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Create a well-conditioned initial genome for `LocalBifurcationColony` (Organ 1 + Organ 2)."""
    g = torch.Generator().manual_seed(int(seed))
    n_patches = H // PATCH_SIZE

    # Organ 1: Causal Fork Scorer (10 -> 16 -> 1)
    fork_w1 = torch.randn(FORK_FEAT_DIM, 16, generator=g) * (0.35 / math.sqrt(FORK_FEAT_DIM))
    fork_b1 = torch.randn(16, generator=g) * 0.15
    fork_w2 = torch.randn(16, 1, generator=g) * 0.35
    fork_b2 = torch.zeros(1, dtype=torch.float32)
    # Mild principled initial prior: prefer high H_t, early/mid pos_frac, boundary, and real downstream drift!
    fork_w1[0, :4] += 0.6   # H_t
    fork_w1[1, :4] += 0.4   # is_bnd
    fork_w1[2, :4] -= 0.9   # earlier pos_frac (Phase 1 showed 67% of rescues in first 10%!)
    fork_w1[7, :4] += 0.5   # h_drift16 (true strategic bifurcation!)
    fork_w2[:4, 0] += 0.5

    # Organ 2A: Mid-Layer Residual Anti-Snap-Back Gate + Repulsion + Orthogonal Impulse
    # Sensors (8): [0:cos_snap, 1:proj_snap_pos, 2:ema_snap, 3:cos_pre, 4:tau_frac, 5:env, 6:h_vel, 7:has_fork]
    gate_w = torch.randn(N_SNAP_SENSORS, generator=g) * init_scale
    gate_w[0] += 1.0   # fire strongly when cos_snap > 0 (snapping back!)
    gate_w[1] += 1.2   # positive snap-back component
    gate_w[2] += 0.6   # in-life EMA of snap-back
    gate_w[7] += 0.6   # has_fork
    gate_b = torch.tensor([-0.3], dtype=torch.float32) + torch.randn(1, generator=g) * 0.3

    alpha_rep_raw = torch.tensor([0.2], dtype=torch.float32) + torch.randn(1, generator=g) * 0.45
    impulse_raw = torch.tensor([-1.1], dtype=torch.float32) + torch.randn(1, generator=g) * 0.5
    U_in = torch.randn(d_model, rank, generator=g) / math.sqrt(d_model)
    V_out = F.normalize(torch.randn(rank, d_model, generator=g), dim=-1)
    W_cond = torch.randn(N_SNAP_SENSORS + LIFE_DIM, rank, generator=g) * (0.35 / math.sqrt(N_SNAP_SENSORS + LIFE_DIM))
    W_life = torch.randn(N_SNAP_SENSORS, LIFE_DIM, generator=g) * (0.5 / math.sqrt(N_SNAP_SENSORS))

    # Organ 2B: Local Differential MLP Neuron Shutdown across 8 discovered mid-depth MLP layers
    # mlp_w: [0:u*du, 1:e*du, 2:du, 3:u, 4:e, 5:bias]
    mlp_w = torch.randn(n_mlp, 6, generator=g) * (0.20 * init_scale / 0.25)
    mlp_w[:, 0] += 1.00   # shut down neurons co-active with local failed branch `du = ReLU(u_fail - u_pre)`!
    mlp_w[:, 1] += 0.60   # shut down neurons persistently re-entering failed branch!
    mlp_w[:, 2] += 0.40   # direct differential failed-branch neuron pressure!
    mlp_w[:, 5] -= 1.25   # conservative bias: untouched if `du == 0`!

    mlp_patch = torch.randn(n_mlp, n_patches, generator=g) * 0.15
    mlp_gamma_raw = torch.full((n_mlp,), -0.6, dtype=torch.float32) + torch.randn(n_mlp, generator=g) * 0.4
    mlp_gate_w = torch.randn(n_mlp, 4, generator=g) * 0.25
    mlp_gate_w[:, 0] += 1.0  # follow live g_snap

    return dict(
        fork_w1=fork_w1.contiguous(),
        fork_b1=fork_b1.contiguous(),
        fork_w2=fork_w2.contiguous(),
        fork_b2=fork_b2.contiguous(),
        gate_w=gate_w.contiguous(),
        gate_b=gate_b.contiguous(),
        alpha_rep_raw=alpha_rep_raw.contiguous(),
        impulse_raw=impulse_raw.contiguous(),
        U_in=U_in.contiguous(),
        V_out=V_out.contiguous(),
        W_cond=W_cond.contiguous(),
        W_life=W_life.contiguous(),
        mlp_w=mlp_w.contiguous(),
        mlp_patch=mlp_patch.contiguous(),
        mlp_gamma_raw=mlp_gamma_raw.contiguous(),
        mlp_gate_w=mlp_gate_w.contiguous(),
    )


def mutate_local_bifurcation_genome(
    parent_a: Dict[str, torch.Tensor],
    parent_b: Optional[Dict[str, torch.Tensor]] = None,
    *,
    sigma: float = 0.22,
    crossover_p: float = 0.35,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed))
    child: Dict[str, torch.Tensor] = {}
    for k, ta in parent_a.items():
        base = ta.detach().float().clone()
        if parent_b is not None and k in parent_b:
            tb = parent_b[k].detach().float()
            if base.ndim <= 1:
                m = torch.rand(base.shape, generator=g) < crossover_p
                base = torch.where(m, tb, base)
            else:
                if torch.rand(1, generator=g).item() < 0.5:
                    alpha = float(torch.empty(1).uniform_(0.25, 0.75, generator=g).item())
                    base = alpha * base + (1.0 - alpha) * tb
                else:
                    m = (torch.rand(base.shape[0], generator=g) < crossover_p).view([-1] + [1] * (base.ndim - 1))
                    base = torch.where(m, tb, base)
        if k in ("U_in", "V_out"):
            step = sigma * 0.15 / math.sqrt(float(base.shape[-1] if k == "V_out" else base.shape[-2]))
        elif k == "mlp_patch":
            step = sigma * 0.35
        else:
            step = sigma
        val = base + torch.randn(base.shape, generator=g) * step
        if k == "V_out":
            val = F.normalize(val, dim=-1)
        elif k in ("alpha_rep_raw", "impulse_raw", "mlp_gamma_raw"):
            val = val.clamp(-4.5, 3.5)
        elif k == "mlp_patch":
            val = val.clamp(-2.5, 2.5)
        child[k] = val.contiguous()
    return child


def export_local_bifurcation_bundle(
    out_dir: Path,
    colony_id: str,
    genome: Dict[str, torch.Tensor],
    *,
    L: int = 52,
    H: int = 12288,
    d_model: int = 3072,
    sel_mlp_layers: Sequence[int] = (15, 17, 22, 24, 29, 31, 36, 38),
    mid_res_layer: int = 29,
    window_w: int = 48,
    max_alpha_rep: float = 0.85,
    max_impulse_frac: float = 0.045,
    max_mlp_gamma: float = 0.75,
    max_res_perturb: float = 0.085,
    base_model_id: str = "",
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to(dtype=torch.float32, device="cpu").contiguous() for k, v in genome.items()}
    weights_path = out_path / "weights.safetensors"
    st_save_file(tensors, str(weights_path))
    manifest: Dict[str, Any] = dict(
        schema_version=BUNDLE_SCHEMA_VERSION,
        colony_id=str(colony_id),
        arch=ARCH_V4_LOCAL_BIFURCATION,
        serving_mode=SERVING_MODE_CAPABILITY,
        created_at=datetime.now(timezone.utc).isoformat(),
        host_signature=_compute_host_signature(L, H, d_model, base_model_id),
        L=int(L),
        H=int(H),
        d_model=int(d_model),
        sel_mlp_layers=[int(x) for x in sel_mlp_layers],
        mid_res_layer=int(mid_res_layer),
        window_w=int(window_w),
        rank=int(tensors["U_in"].shape[-1]),
        max_alpha_rep=float(max_alpha_rep),
        max_impulse_frac=float(max_impulse_frac),
        max_mlp_gamma=float(max_mlp_gamma),
        max_res_perturb=float(max_res_perturb),
        default_f_scale=1.0,
        weights_bytes=int(weights_path.stat().st_size),
    )
    if extra_meta:
        manifest["extra_meta"] = extra_meta
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


# -------------------------------------------------------------------------------------------------
# Fused Slotted Triton Kernel for Local Differential MLP Neuron Shutdown (`Delta_u_branch`)
# -------------------------------------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _local_bifurcation_mlp_kernel(
        X, x_stride,
        Rows, Slots, ForkSlots, ActiveGate,
        Uema, ForkDu,
        MlpW, MlpPatch,
        l_pos, N_MLP, HD, N_PATCH,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        row = tl.load(Rows + b).to(tl.int64)
        sl = tl.load(Slots + b).to(tl.int64)
        fsl = tl.load(ForkSlots + b).to(tl.int64)
        ag = tl.load(ActiveGate + b).to(tl.float32)

        x_ptr = X + row * x_stride
        ss = 0.0
        for off in range(0, HD, BLOCK):
            j = off + tl.arange(0, BLOCK)
            m = j < HD
            u = tl.load(x_ptr + j, mask=m, other=0.0).to(tl.float32)
            ss += tl.sum(u * u, 0)
        inv_rms = 1.0 / (tl.sqrt(ss / HD) + 1e-6)

        w_base = MlpW + l_pos * 6
        w0 = tl.load(w_base + 0)
        w1 = tl.load(w_base + 1)
        w2 = tl.load(w_base + 2)
        w3 = tl.load(w_base + 3)
        w4 = tl.load(w_base + 4)
        w5 = tl.load(w_base + 5)

        ema_base = Uema + (sl * N_MLP + l_pos) * HD
        du_base = ForkDu + (fsl * N_MLP + l_pos) * HD
        pat_base = MlpPatch + l_pos * N_PATCH
        do_write = (ag > 1e-6) & (fsl > 0)

        for off in range(0, HD, BLOCK):
            j = off + tl.arange(0, BLOCK)
            m = j < HD
            u = tl.load(x_ptr + j, mask=m, other=0.0).to(tl.float32)
            un = u * inv_rms
            e_old = tl.load(ema_base + j, mask=m, other=0.0).to(tl.float32)
            e_new = 0.80 * e_old + 0.20 * un
            tl.store(ema_base + j, e_new.to(Uema.dtype.element_ty), mask=m)
            if do_write:
                du = tl.load(du_base + j, mask=m, other=0.0).to(tl.float32)
                # Strict surgical guard: ONLY touch neurons that actually turned ON in the failed branch (`du > 1e-3`)!
                # Zero collateral damage to prefix topic/arithmetic neurons where `du == 0`!
                has_du = (du > 1e-3).to(tl.float32)
                pj = j // 32
                pb = tl.load(pat_base + pj, mask=m & (pj < N_PATCH), other=0.0)
                z = w0 * (un * du) + w1 * (e_new * du) + w2 * du + w3 * un + w4 * e_new + w5 + pb
                off_p = tl.sigmoid(4.0 * z) * ag * has_du
                u_new = u * (1.0 - off_p)
                tl.store(x_ptr + j, u_new.to(X.dtype.element_ty), mask=m)


@register_arch(ARCH_V4_LOCAL_BIFURCATION)
class LocalBifurcationColonyOp(ColonyRuntimeOp):
    """Architecture-general vLLM + Triton runtime operator for `LocalBifurcationColony`."""
    arch = ARCH_V4_LOCAL_BIFURCATION

    def __init__(
        self,
        manifest: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        tp_rank: int = 0,
        tp_size: int = 1,
        max_fork_slots: int = 96,
        max_branch_k: int = 4,
        init_req_cap: int = 32,
    ):
        super().__init__(manifest, tensors, device, tp_rank=tp_rank, tp_size=tp_size)
        if tp_size != 1:
            raise NotImplementedError("LocalBifurcationColonyOp currently supports tp_size=1.")
        if HAS_TRITON and self.device.type == "cuda":
            _sanitize_cc_once()
        self.use_triton = bool(HAS_TRITON and self.device.type == "cuda")

        self.sel_mlp_layers: List[int] = [int(x) for x in manifest["sel_mlp_layers"]]
        self.mlp_pos: Dict[int, int] = {li: i for i, li in enumerate(self.sel_mlp_layers)}
        self.n_mlp = len(self.sel_mlp_layers)
        self.mid_res_layer = int(manifest["mid_res_layer"])
        self.window_w = int(manifest.get("window_w", 48))
        self.rank = int(manifest.get("rank", DEFAULT_RANK))
        self.n_patches = self.H // PATCH_SIZE
        self.max_alpha_rep = float(manifest.get("max_alpha_rep", 0.85))
        self.max_impulse_frac = float(manifest.get("max_impulse_frac", 0.045))
        self.max_mlp_gamma = float(manifest.get("max_mlp_gamma", 0.75))
        self.max_res_perturb = float(manifest.get("max_res_perturb", 0.085))

        # Runtime switches (for clean causal ablations without changing weights!)
        self.enable_res_repulsion: bool = True
        self.enable_res_impulse: bool = True
        self.enable_mlp_shutdown: bool = True
        self.force_zero_fork: bool = False
        self.fork_remap: Dict[str, str] = {}

        self.genome: Dict[str, torch.Tensor] = {}
        self.load_genome_tensors(tensors)

        # Dynamic GPU per-request slot pool
        self._cap = 0
        self._free_slots: List[int] = []
        self._slot_of: Dict[str, int] = {}
        self._h_prev: Optional[torch.Tensor] = None       # (cap, D) f32
        self._life_sc: Optional[torch.Tensor] = None      # (cap, 3) f32: [ema_snap, tau_step, prev_g_snap]
        self._life_h: Optional[torch.Tensor] = None       # (cap, LIFE_DIM) f32
        self._u_ema: Optional[torch.Tensor] = None        # (cap, n_mlp, H) f16
        self._grow_req_pool(max(16, int(init_req_cap)))

        # GPU Local Fork Bank (slot 0 = empty all-zero slot!)
        self.max_fork_slots = int(max_fork_slots)
        self.max_branch_k = int(max_branch_k)
        self._fork_key_to_slot: Dict[str, int] = {}
        self._fork_next_slot = 1
        self._fork_h_pre = torch.zeros(self.max_fork_slots, self.d_model, device=self.device, dtype=torch.float32)
        self._fork_dh = torch.zeros(self.max_fork_slots, self.max_branch_k, self.d_model, device=self.device, dtype=torch.float32)
        self._fork_K = torch.zeros(self.max_fork_slots, device=self.device, dtype=torch.int32)
        self._fork_du = torch.zeros(self.max_fork_slots, self.n_mlp, self.H, device=self.device, dtype=torch.float16)

        # Async GPU telemetry (ZERO `.item()` syncs during decode!)
        self._stat_gpu = torch.zeros(5, device=self.device, dtype=torch.float64)
        self.reset_stats()

    def load_genome_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        req = (
            "fork_w1", "fork_b1", "fork_w2", "fork_b2",
            "gate_w", "gate_b", "alpha_rep_raw", "impulse_raw",
            "U_in", "V_out", "W_cond", "W_life",
            "mlp_w", "mlp_patch", "mlp_gamma_raw", "mlp_gate_w",
        )
        for k in req:
            self.genome[k] = tensors[k].detach().to(device=self.device, dtype=torch.float32).contiguous()
        self._alpha_rep = torch.sigmoid(self.genome["alpha_rep_raw"][0]) * self.max_alpha_rep
        self._imp_cap = torch.sigmoid(self.genome["impulse_raw"][0]) * self.max_impulse_frac
        self._mlp_gamma = torch.sigmoid(self.genome["mlp_gamma_raw"]) * self.max_mlp_gamma

    def reset_stats(self) -> None:
        self.stat_res_tokens = 0
        self.stat_mlp_calls = 0
        self._stat_gpu.zero_()

    def get_stats(self) -> Dict[str, Any]:
        n = max(1, int(self.stat_res_tokens))
        nm = max(1, int(self.stat_mlp_calls))
        v = self._stat_gpu.tolist()
        return dict(
            res_tokens=int(self.stat_res_tokens),
            mean_g_snap=round(v[0] / n, 4),
            mean_cos_snap_before=round(v[1] / n, 4),
            mean_cos_snap_after=round(v[2] / n, 4),
            mean_rel_perturb=round(v[3] / n, 4),
            mean_mlp_gate=round(v[4] / nm, 4),
            n_forks_loaded=len(self._fork_key_to_slot),
        )

    # ---- GPU Local Fork Bank API ---------------------------------------------------------------
    def clear_fork_bank(self) -> None:
        self._fork_key_to_slot.clear()
        self._fork_next_slot = 1
        self._fork_h_pre.zero_()
        self._fork_dh.zero_()
        self._fork_K.zero_()
        self._fork_du.zero_()
        self.fork_remap.clear()

    def _grow_fork_bank(self, new_cap: int) -> None:
        old = self.max_fork_slots
        if new_cap <= old:
            return
        def _g(t: torch.Tensor, tail: Tuple[int, ...], dt: torch.dtype) -> torch.Tensor:
            out = torch.zeros((new_cap,) + tail, device=self.device, dtype=dt)
            out[:old].copy_(t)
            return out
        self._fork_h_pre = _g(self._fork_h_pre, (self.d_model,), torch.float32)
        self._fork_dh = _g(self._fork_dh, (self.max_branch_k, self.d_model), torch.float32)
        self._fork_K = _g(self._fork_K, (), torch.int32)
        self._fork_du = _g(self._fork_du, (self.n_mlp, self.H), torch.float16)
        self.max_fork_slots = new_cap

    def push_fork_entry(
        self,
        fork_key: str,
        h_pre: torch.Tensor,
        dh_branch: torch.Tensor,
        du_branch: torch.Tensor,
        *,
        replace: bool = True,
    ) -> int:
        key = str(fork_key)
        sl = self._fork_key_to_slot.get(key)
        if sl is None:
            if self._fork_next_slot >= self.max_fork_slots:
                self._grow_fork_bank(max(self.max_fork_slots * 2, self._fork_next_slot + 64))
            sl = self._fork_next_slot
            self._fork_next_slot += 1
            self._fork_key_to_slot[key] = sl
            replace = True
        if replace:
            self._fork_h_pre[sl].copy_(h_pre.detach().to(device=self.device, dtype=torch.float32).flatten())
            self._fork_dh[sl].zero_()
            self._fork_K[sl] = 0
            self._fork_du[sl].copy_(du_branch.detach().to(device=self.device, dtype=torch.float16))
        else:
            # Blend new failed branch's excess neurons into existing fork mask
            cur_u = self._fork_du[sl].float()
            new_u = du_branch.detach().to(device=self.device, dtype=torch.float32)
            self._fork_du[sl].copy_(torch.maximum(cur_u, new_u).to(torch.float16))

        # Gram-Schmidt orthonormalize `dh_branch` into `_fork_dh[sl, :K]`
        cur_k = int(self._fork_K[sl].item())
        v = F.normalize(dh_branch.detach().to(device=self.device, dtype=torch.float32).flatten(), dim=-1)
        if cur_k > 0:
            basis = self._fork_dh[sl, :cur_k]
            v = v - (basis @ v) @ basis
            n1 = float(v.norm().item())
            if n1 < 1e-3:
                return sl
            v = v / n1
        if cur_k < self.max_branch_k:
            self._fork_dh[sl, cur_k].copy_(v)
            self._fork_K[sl] = cur_k + 1
        return sl

    def _resolve_fork_slot(self, raw_req_id: str) -> int:
        if self.force_zero_fork:
            return 0
        key = extract_fork_key(raw_req_id)
        if self.fork_remap:
            key = self.fork_remap.get(key, key)
        return int(self._fork_key_to_slot.get(key, 0))

    # ---- Request Pool Management ---------------------------------------------------------------
    def _grow_req_pool(self, new_cap: int) -> None:
        old = self._cap
        if new_cap <= old:
            return
        def _grow(t: Optional[torch.Tensor], tail: Tuple[int, ...], dt: torch.dtype) -> torch.Tensor:
            out = torch.zeros((new_cap,) + tail, device=self.device, dtype=dt)
            if t is not None and old > 0:
                out[:old].copy_(t)
            return out
        self._h_prev = _grow(self._h_prev, (self.d_model,), torch.float32)
        self._life_sc = _grow(self._life_sc, (3,), torch.float32)
        self._life_h = _grow(self._life_h, (LIFE_DIM,), torch.float32)
        self._u_ema = _grow(self._u_ema, (self.n_mlp, self.H), torch.float16)
        self._free_slots.extend(range(new_cap - 1, old - 1, -1))
        self._cap = new_cap

    def _zero_slots(self, sl_t: torch.Tensor) -> None:
        self._h_prev.index_fill_(0, sl_t, 0.0)
        self._life_sc.index_fill_(0, sl_t, 0.0)
        self._life_h.index_fill_(0, sl_t, 0.0)
        self._u_ema.index_fill_(0, sl_t, 0.0)

    def init_request_state(self) -> Dict[str, Any]:
        if not self._free_slots:
            self._grow_req_pool(max(16, self._cap * 2))
        return {"slot": self._free_slots.pop(), "needs_zero": True}

    def release_request_state(self, state: Dict[str, Any]) -> None:
        sl = state.pop("slot", None)
        rid = state.pop("rid", None)
        if rid is not None:
            self._slot_of.pop(rid, None)
        if sl is not None:
            self._free_slots.append(int(sl))

    # ---- Per-step `_fused` Hooks ---------------------------------------------------------------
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
        spans: List[List[Any]] = []
        for g_tok in tok_cpu:
            rid = rids_all[g_tok]
            if spans and spans[-1][0] == rid:
                spans[-1][1].append(g_tok)
            else:
                spans.append([rid, [g_tok]])

        dec_rows: List[int] = []
        dec_slots: List[int] = []
        dec_fslots: List[int] = []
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

            # Act ONLY on decode tokens & final prompt token (immediately after rewound prefix!)
            if len(g_toks) == 1:
                g_t = g_toks[0]
            elif rid in meta.req_last_tok_idx and g_toks[-1] == meta.req_last_tok_idx[rid]:
                g_t = g_toks[-1]
            else:
                continue

            dose_v = float(f_scales_cpu[g_t])
            act_ok = (True if act_cpu is None else bool(act_cpu[g_t])) and (dose_v > 0.0)
            fsl = self._resolve_fork_slot(rid)
            dec_rows.append(g_t)
            dec_slots.append(sl)
            dec_fslots.append(fsl)
            dec_on.append(1.0 if (act_ok and fsl > 0) else 0.0)
            dec_dose.append(dose_v)

        if to_zero:
            self._zero_slots(torch.tensor(to_zero, dtype=torch.long, device=self.device))

        M = len(dec_rows)
        any_eff = any(v > 0.0 for v in dec_on)
        st: Dict[str, Any] = dict(_fused=self, M=M, any_on=any_eff, res_done=False)
        if M > 0:
            rows_t = torch.tensor(dec_rows, dtype=torch.long, device=self.device)
            slots_t = torch.tensor(dec_slots, dtype=torch.long, device=self.device)
            fslots_t = torch.tensor(dec_fslots, dtype=torch.long, device=self.device)
            on_t = torch.tensor(dec_on, dtype=torch.float32, device=self.device)
            dose_t = torch.tensor(dec_dose, dtype=torch.float32, device=self.device)
            lsc = self._life_sc.index_select(0, slots_t)
            tau_f = (lsc[:, 1] / float(max(1, self.window_w))).clamp(0.0, 1.0)
            env = torch.cos(0.5 * math.pi * tau_f).clamp_min(0.0)
            st.update(
                rows=rows_t,
                slots=slots_t,
                fslots=fslots_t,
                on=on_t,
                dose=dose_t,
                cur_g_snap=(lsc[:, 2] * env * on_t).clamp(0.0, 1.0),
                cur_cos_snap=lsc[:, 0],
                cur_tau_frac=tau_f,
                cur_env=env,
            )
        return st

    def layer_pre(self, layer_i: int, h_sub: torch.Tensor, st: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Mid-layer residual anti-snap-back controller (100% architecture-general — runs at `mid_res_layer`!)."""
        if int(layer_i) != self.mid_res_layer:
            return None
        M = int(st.get("M", 0))
        if M <= 0 or not st.get("any_on", False):
            return None

        rows = st["rows"]
        slots = st["slots"]
        fslots = st["fslots"]
        on_t = st["on"]
        dose_t = st["dose"]

        h = h_sub.index_select(0, rows).float()       # (M, D)
        h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        h_n = h / h_norm

        h_pre = self._fork_h_pre.index_select(0, fslots)  # (M, D)
        dh_basis = self._fork_dh.index_select(0, fslots)  # (M, K, D)
        fk = self._fork_K.index_select(0, fslots)
        has_fork = (fk > 0).float()

        # Local displacement relative to pre-fork context anchor `h_pre`!
        disp = h - h_pre
        disp_norm = disp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        disp_n = disp / disp_norm
        # Signed projection along each failed branch vector `dh_k`
        c_signed = torch.einsum("mkd,md->mk", dh_basis, disp)       # (M, K)
        c_cos = torch.einsum("mkd,md->mk", dh_basis, disp_n)        # (M, K)
        cos_snap = c_cos.max(dim=-1).values                         # (M,) in [-1, 1]
        proj_snap_pos = c_cos.clamp_min(0.0).norm(dim=-1).clamp(0.0, 1.0)
        cos_pre = (h_n * F.normalize(h_pre, dim=-1)).sum(dim=-1)

        lsc = self._life_sc.index_select(0, slots)  # [ema_snap, tau_step, prev_g_snap]
        h_prev = self._h_prev.index_select(0, slots)
        h_vel = (1.0 - (h_n * F.normalize(h_prev, dim=-1)).sum(dim=-1)) * (lsc[:, 1] > 0.5).float()
        tau_frac = (lsc[:, 1] / float(max(1, self.window_w))).clamp(0.0, 1.0)
        env = torch.cos(0.5 * math.pi * tau_frac).clamp_min(0.0)

        sensors = torch.stack([
            cos_snap,
            proj_snap_pos,
            lsc[:, 0],   # ema_snap
            cos_pre,
            tau_frac,
            env,
            h_vel,
            has_fork,
        ], dim=-1)  # (M, 8)

        g_snap = torch.sigmoid(sensors @ self.genome["gate_w"] + self.genome["gate_b"][0]) * env * on_t * dose_t.clamp(0.0, 2.0)

        # Publish live snap-back gate to subsequent mid-depth MLP Triton layers!
        st["cur_g_snap"] = g_snap
        st["cur_cos_snap"] = cos_snap
        st["cur_tau_frac"] = tau_frac
        st["cur_env"] = env

        h_new = h
        # 1) One-sided Snap-Back Repulsion (ONLY pushes when `c_signed > 0`, i.e., drifting back into failed branch!)
        if self.enable_res_repulsion:
            c_pos = c_signed.clamp_min(0.0)  # (M, K)
            rep_vec = torch.einsum("mk,mkd->md", c_pos, dh_basis)
            h_new = h_new - (self._alpha_rep * g_snap).unsqueeze(-1) * rep_vec

        # 2) Evolved Low-Rank Orthogonal Exploration Impulse (perpendicular to BOTH `h_pre` and `dh_branch`!)
        if self.enable_res_impulse:
            lh = self._life_h.index_select(0, slots)
            cond = torch.cat([sensors, lh], dim=-1)  # (M, 14)
            z_imp = torch.tanh(h_n @ self.genome["U_in"] + cond @ self.genome["W_cond"])
            raw_imp = z_imp @ self.genome["V_out"]
            # Project orthogonal to `h_pre` and `dh_basis`
            hp_u = F.normalize(h_pre, dim=-1)
            raw_imp = raw_imp - (raw_imp * hp_u).sum(dim=-1, keepdim=True) * hp_u
            imp_c = torch.einsum("mkd,md->mk", dh_basis, raw_imp)
            imp_orth = raw_imp - torch.einsum("mk,mkd->md", imp_c, dh_basis)
            imp_n = imp_orth.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cap_n = self._imp_cap * h_norm
            h_new = h_new + imp_orth * (cap_n / imp_n).clamp_max(1.0) * g_snap.unsqueeze(-1)

        # Hard norm-safety clamp (`<= 8.5%` of ||h|| -> zero gibberish!)
        diff = h_new - h
        dn = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        h_new = h + diff * ((self.max_res_perturb * h_norm) / dn).clamp_max(1.0)

        # Update in-life memory ONCE per token (even on looped models like Dory2 where mid_res_layer runs k times!)
        if not st.get("res_done", False):
            st["res_done"] = True
            self.stat_res_tokens += M
            disp_after = h_new - h_pre
            da_n = disp_after / disp_after.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cos_after = torch.einsum("mkd,md->mk", dh_basis, da_n).max(dim=-1).values
            self._stat_gpu[0].add_(g_snap.sum().double())
            self._stat_gpu[1].add_(cos_snap.sum().double())
            self._stat_gpu[2].add_(cos_after.sum().double())
            self._stat_gpu[3].add_(((h_new - h).norm(dim=-1) / h_norm.squeeze(-1)).sum().double())

            new_lsc = lsc.clone()
            new_lsc[:, 0] = 0.80 * lsc[:, 0] + 0.20 * cos_snap
            new_lsc[:, 1] = lsc[:, 1] + 1.0
            new_lsc[:, 2] = g_snap
            self._life_sc.index_copy_(0, slots, new_lsc)
            self._h_prev.index_copy_(0, slots, h_n)
            lh_new = 0.85 * self._life_h.index_select(0, slots) + 0.15 * torch.tanh(sensors @ self.genome["W_life"])
            self._life_h.index_copy_(0, slots, lh_new)

        out = h_sub.clone()
        out.index_copy_(0, rows, h_new.to(h_sub.dtype))
        return out

    def apply(self, layer_i: int, x_flat: torch.Tensor, rows: Optional[torch.Tensor], st: Dict[str, Any]) -> None:
        l_pos = self.mlp_pos.get(int(layer_i))
        if l_pos is None:
            return
        M = int(st.get("M", 0))
        if M <= 0 or not st.get("any_on", False) or not self.enable_mlp_shutdown:
            return

        gw = self.genome["mlp_gate_w"][l_pos]
        g_mod = torch.sigmoid(
            gw[0] * st["cur_g_snap"]
            + gw[1] * st["cur_cos_snap"]
            + gw[2] * st["cur_tau_frac"]
            + gw[3] * st["cur_env"]
        )
        active_gate = (
            self._mlp_gamma[l_pos] * g_mod * st["cur_env"] * st["on"] * st["dose"].clamp(0.0, 2.0)
        ).clamp(0.0, self.max_mlp_gamma).contiguous()
        self._stat_gpu[4].add_(active_gate.mean().double())
        self.stat_mlp_calls += 1

        if self.use_triton:
            _local_bifurcation_mlp_kernel[(M,)](
                x_flat, x_flat.stride(0),
                st["rows"], st["slots"], st["fslots"], active_gate,
                self._u_ema, self._fork_du,
                self.genome["mlp_w"], self.genome["mlp_patch"],
                l_pos, self.n_mlp, self.H, self.n_patches,
                BLOCK=1024,
            )
            return

        # PyTorch fallback
        d_rows, d_slots, d_fslots = st["rows"], st["slots"], st["fslots"]
        u = x_flat.index_select(0, d_rows).float()
        un = u / u.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        e_old = self._u_ema.index_select(0, d_slots)[:, l_pos, :].float()
        e_new = 0.80 * e_old + 0.20 * un
        self._u_ema[d_slots, l_pos, :] = e_new.to(torch.float16)
        du = self._fork_du.index_select(0, d_fslots)[:, l_pos, :].float()
        w = self.genome["mlp_w"][l_pos]
        pb = self.genome["mlp_patch"][l_pos].repeat_interleave(PATCH_SIZE)[None, :]
        z = w[0] * (un * du) + w[1] * (e_new * du) + w[2] * du + w[3] * un + w[4] * e_new + w[5] + pb
        off_p = torch.sigmoid(4.0 * z) * active_gate[:, None] * (du > 1e-3).float()
        x_flat.index_copy_(0, d_rows, (u * (1.0 - off_p)).to(x_flat.dtype))

    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> Optional[torch.Tensor]:
        return self.layer_pre(layer_i, h_in_sub, step_scratch)

    def on_mlp_down_proj_pre(self, layer_i, x_sub, tok_indices, meta, step_scratch, req_states):
        return None
