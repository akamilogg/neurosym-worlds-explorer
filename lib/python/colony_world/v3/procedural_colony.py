"""Procedural mobile colony acting on the real host graph (SPEC-ESPIRAL-SUENO-EN-GRAFO, first iteration).

Same genome as the V6 mobile explorer (`explorer_rem.SharedProceduralBasis`: species seed + 24-number code), but:
  * no individual ever owns a matrix: every operator is applied as `x@W0' + ((x@V') * code)@U'` with the shared basis;
  * bridges: an individual reads at `(layer_r, res_patch, mlp_patch)` and writes at `(layer_w >= layer_r, mlp_w)`. With
    `layer_w == layer_r` and `mlp_w == mlp_patch` it is the V6 individual;
  * switch-off gene: the gate that writes can also silence the host's own neurons at the written patch;
  * each species has its own write frame, and the code weighs more against the shared basis.

It acts inside the host's own forward pass, so an intervention crosses the real layers above it. The same code runs on
whole sequences (dream, with gradient to the codes only) and token by token (day). Differences with V6 serving: the
inter-token part of the message field only comes from layers at or below the reader, so both ways agree exactly.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from parasite_world.genome import signed_scale

from .explorer_rem import MobileExplorerConfig, SharedProceduralBasis

try:
    from . import procedural_kernels as kernels
except Exception:                                 # no Triton: the PyTorch path does everything
    kernels = None

RHOS = (0.0, 0.5, 0.85, 0.96)
COORDS = ("layer_r", "res_patch", "mlp_patch", "layer_w", "mlp_w")


def _toeplitz(rho: float, T: int, dev, dt) -> torch.Tensor:
    """(T, T) lower-triangular matrix of rho ** (t - s)."""
    d = torch.arange(T, device=dev)
    d = d[:, None] - d[None]
    return torch.where(d >= 0, torch.pow(torch.tensor(float(rho), device=dev), d.clamp_min(0).float()),
                       torch.zeros((), device=dev)).to(dt)


class ProceduralColony:
    def __init__(self, n: int, *, seed: int = 0, L: int = 28, D: int = 1536, H: int = 8960, last_layer: int = 25,
                 n_species: int = 0, bridge_frac: float = 0.5, beta: float = 0.06, rho_mod: float = 4.0,
                 basis_seed: int = 42, neuron_off: bool = False, blacklist: bool = False,
                 sensory_off: bool = False, active_write: bool = True, device: str = "cuda"):
        self.cfg = MobileExplorerConfig(n_agents=n, rho_mod=rho_mod, beta=beta)
        self.basis = SharedProceduralBasis(self.cfg, seed=basis_seed, device=device)
        self.n, self.L, self.D, self.H, self.last = n, L, D, H, last_layer
        self.nrp, self.nmp, self.beta, self.dev = D // self.cfg.P_r, H // self.cfg.P_m, beta, torch.device(device)
        self.bridge_frac = bridge_frac
        self.blacklist = bool(blacklist)
        self.sensory_off = bool(sensory_off)
        self.neuron_off = bool(neuron_off or self.blacklist or self.sensory_off)
        self.active_write = bool(active_write)
        g = torch.Generator().manual_seed(seed)
        ns = n_species or max(8, n // 16)
        ri = lambda hi, k=n: torch.randint(0, hi, (k,), generator=g)
        self.species = torch.randint(1, 2 ** 31 - 1, (ns,), generator=g)[torch.arange(n) % ns]
        self.birth = (torch.randn(n, self.cfg.code_dim, generator=g) * 0.25).clamp(-1, 1)
        if self.blacklist:
            # Stratified initial placement over all `(last_layer + 1) * nmp` patches so 100% of patches
            # have >= 1 agent at birth (when n >= n_patches) and no vital patch is permanently dead at step 0.
            n_lay = last_layer + 1
            n_tot = n_lay * self.nmp
            reps = (n + n_tot - 1) // n_tot
            flat = torch.arange(n_tot).repeat(reps)[torch.randperm(n_tot * reps, generator=g)[:n]]
            self.layer_w = flat // self.nmp
            self.mlp_w = flat % self.nmp
            self.layer_r = self.layer_w.clone()
            self.mlp_patch = self.mlp_w.clone()
            self.res_patch = ri(self.nrp)
            b = (torch.rand(n, generator=g) < bridge_frac) & (self.layer_w > 0)
            if b.any():
                self.layer_r[b] = (torch.rand(n, generator=g) * self.layer_w.float()).long()[b]
                self.mlp_patch[b] = ri(self.nmp)[b]
        else:
            self.layer_r, self.res_patch, self.mlp_patch = ri(last_layer + 1), ri(self.nrp), ri(self.nmp)
            self.layer_w, self.mlp_w = self.layer_r.clone(), self.mlp_patch.clone()
            b = torch.rand(n, generator=g) < bridge_frac
            self.layer_w[b] = (self.layer_r + 1 + (torch.rand(n, generator=g) * (last_layer - self.layer_r)).long())[b].clamp(max=last_layer)
            self.mlp_w[b] = ri(self.nmp)[b]
        go = torch.Generator().manual_seed(basis_seed + 1)
        self.u_off = F.normalize(torch.randn(self.cfg.code_dim, generator=go), dim=0).to(device)
        gv = torch.Generator().manual_seed(basis_seed + 2)
        self.V_off = F.normalize(torch.randn(self.cfg.code_dim, self.cfg.P_m, generator=gv), dim=0).to(device)
        # Host-agnostic, permutation-invariant sensory gating & in-life plasticity bases
        gsc = torch.Generator().manual_seed(basis_seed + 3)
        self.W_sens_code = F.normalize(torch.randn(self.cfg.code_dim, 6, generator=gsc), dim=0).to(device)
        gsx = torch.Generator().manual_seed(basis_seed + 4)
        self.W_sens_ctx = F.normalize(torch.randn(self.cfg.Dh + self.cfg.Dm, 6, generator=gsx), dim=0).to(device)
        ge = torch.Generator().manual_seed(basis_seed + 5)
        self.u_eta = F.normalize(torch.randn(self.cfg.code_dim, generator=ge), dim=0).to(device)
        self._sens_b0 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -0.85], device=device, dtype=torch.float32)
        for k in ("species", "birth") + COORDS:
            setattr(self, k, getattr(self, k).to(device))
        self.code = self.birth.clone()
        self.amp: Optional[torch.Tensor] = None   # per-individual multiplier (1): its gradient is the individual's credit
        self.enabled = True
        self.fast = True                          # Triton path for decoding; off = PyTorch reference
        self.refresh()

    # ------------------------------------------------------------------ genome bookkeeping
    def refresh(self) -> None:
        """Sort by reading layer and rebuild the species frames (hashes, nothing learned)."""
        o = torch.argsort(self.layer_r * 10 ** 6 + self.layer_w, stable=True)
        for k in ("species", "birth", "code") + COORDS:
            setattr(self, k, getattr(self, k)[o].detach().clone())
        c = self.cfg
        self.s_in = signed_scale(self.species, 1, c.P_r + c.P_m + 1)
        self.s_h, self.s_out = signed_scale(self.species, 2, c.Dh), signed_scale(self.species, 3, c.R + 1)
        self.s_wr = signed_scale(self.species, 4, c.P_m)
        self.s_off = signed_scale(self.species, 5, c.P_m)
        self.s_sens = signed_scale(self.species, 6, 6)
        cnt = torch.bincount(self.layer_r, minlength=self.L).tolist()
        e = [0]
        for x in cnt:
            e.append(e[-1] + x)
        self.span = [(e[i], e[i + 1]) for i in range(self.L)]
        lw = self.layer_w
        self.writers = [(lw == i).nonzero().flatten() for i in range(self.L)]
        self.pairs: List[List[Tuple[int, torch.Tensor]]] = []        # per writing layer: (reading layer, local indices)
        for i in range(self.L):
            row = []
            for r in range(i + 1):
                a, b = self.span[r]
                k = (lw[a:b] == i).nonzero().flatten()
                if len(k):
                    row.append((r, k))
            self.pairs.append(row)
        self.dt = torch.bfloat16 if self.dev.type == "cuda" else torch.float32
        self._cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._buf: Optional[Dict[str, torch.Tensor]] = None
        self.code, self.species = self.code.contiguous(), self.species.contiguous()
        if kernels is not None and kernels.supported(self):
            self.packed = kernels.pack(self)
        self._b = {k: (getattr(self.basis, k) if k.startswith("U") else getattr(self.basis, k).T).to(self.dt).contiguous()
                   for k in ("W0_sense", "V_sense", "W0_comm", "V_comm", "W0_act", "V_act")}
        self._b.update({k: getattr(self.basis, k).T.to(self.dt).contiguous() for k in ("U_sense", "U_comm", "U_act")})
        self._frac = [torch.tensor(i / (self.L - 1), device=self.dev, dtype=self.dt) for i in range(self.L)]
        off = torch.arange(c.P_m, device=self.dev)
        self.neurons = self.mlp_w[:, None] * c.P_m + off

    def state_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k).detach().cpu() for k in ("species", "birth", "code") + COORDS}
        return dict(d, n=self.n, beta=self.beta, rho_mod=self.cfg.rho_mod, basis_seed=self.basis.seed,
                    last=self.last, L=self.L, D=self.D, H=self.H, fast=self.fast,
                    neuron_off=self.neuron_off, blacklist=self.blacklist, sensory_off=self.sensory_off,
                    active_write=self.active_write)

    @classmethod
    def from_state(cls, s: Dict[str, Any], device: str = "cuda", active_write: Optional[bool] = None) -> "ProceduralColony":
        aw = bool(s.get("active_write", True)) if active_write is None else bool(active_write)
        o = cls(s["n"], beta=s["beta"], rho_mod=s["rho_mod"], basis_seed=s["basis_seed"], last_layer=s["last"],
                L=s.get("L",28), D=s.get("D",1536), H=s.get("H",8960),
                neuron_off=bool(s.get("neuron_off", False)), blacklist=bool(s.get("blacklist", False)),
                sensory_off=bool(s.get("sensory_off", False)), active_write=aw, device=device)
        o.fast = s.get("fast",True)
        for k in ("species", "birth", "code") + COORDS:
            setattr(o, k, s[k].to(device))
        o.refresh()
        return o

    def zones(self) -> int:
        return int(torch.unique(self.layer_w * self.nmp + self.mlp_w).numel())

    # ------------------------------------------------------------------ physics
    def begin(self, B: int, T: int, *, on: torch.Tensor, mask: torch.Tensor, state: Optional[Dict] = None,
              act_last: bool = False, observe_only: bool = False,
              F_init: Optional[torch.Tensor] = None, Z_init: Optional[torch.Tensor] = None) -> None:
        """`on` (B, T): where it may write. `mask` (B, T): real tokens. `state`: carried between decoding steps.
        `act_last`: only the last position writes (prompt pass). `observe_only`: update causal memory (`ema, A, Az, life, u_ema`)
        and accumulate `(F, Z)` across all layers with ZERO perturbation to `u` (`0.000000` bit-exact host pass).
        `F_init`/`Z_init`: optional top-down message field fed back from the previous latent loop iteration."""
        self.ctx = dict(B=B, T=T, on=on.to(self.dt), mask=mask.to(self.dt), st=state, last=act_last,
                        observe_only=bool(observe_only),
                        F=(0. if F_init is None else F_init.to(device=self.dev, dtype=self.dt)),
                        Z=(0. if Z_init is None else Z_init.to(device=self.dev, dtype=self.dt)),
                        du={}, off={}, g_stat={}, ratio=[])
        if T > 1:
            self.ctx["toe"] = [_toeplitz(r, T, self.dev, self.dt) * (1 - r) for r in RHOS]
            self.ctx["toe_c"] = _toeplitz(self.cfg.comm_decay, T, self.dev, self.dt)
            if self.sensory_off:
                self.ctx["toe_life"] = _toeplitz(0.90, T, self.dev, torch.float32) * 0.10
                self.ctx["toe_u"] = _toeplitz(0.85, T, self.dev, torch.float32) * 0.15
        if state is not None and "ema" not in state:
            c = self.cfg
            state["ema"] = torch.zeros(B, self.L, len(RHOS), self.D, device=self.dev, dtype=self.dt)
            state["A"] = torch.zeros(B, self.L, c.Dk, c.Dm, device=self.dev, dtype=self.dt)
            state["Az"] = torch.zeros(B, self.L, c.Dk, device=self.dev, dtype=self.dt)
            if self.sensory_off:
                state["life"] = torch.zeros(B, self.n, 6, device=self.dev, dtype=self.dt)
                state["u_ema"] = torch.zeros(B, self.L, self.H, device=self.dev, dtype=self.dt)

        x = self.ctx
        x["fast"] = (kernels is not None and self.fast and T == 1 and state is not None and not torch.is_grad_enabled() and self.amp is None
                     and kernels.supported(self))
        if x["fast"]:
            z = lambda *s, dt=torch.float32: torch.zeros(*s, device=self.dev, dtype=dt)
            if self._buf is None or self._buf["D"].shape[0] != B:
                if self.sensory_off:
                    self._buf = dict(
                        D=z(B, self.n, 32, dt=self.dt), O=z(B, self.n, 6, dt=torch.float32),
                        W=z(B, self.H), G=z(B, self.H), Un=z(B, self.H),
                        G_lay=z(B, self.L, self.H, dt=self.dt),
                    )
                elif self.neuron_off:
                    self._buf = dict(D=z(B, self.n, 32, dt=self.dt), O=z(B, self.n, 32, dt=self.dt), W=z(B, self.H), G=z(B, self.H))
                else:
                    self._buf = dict(D=z(B, self.n, 32, dt=self.dt), O=z(B, self.n, dt=self.dt), W=z(B, self.H), G=z(B, self.nmp))
            if self.sensory_off:
                self._buf["G_lay"].zero_()
            F0_f = z(B, 6, 8) if F_init is None else F_init.detach().to(device=self.dev, dtype=torch.float32).clone().contiguous()
            Z0_f = z(B, 6) if Z_init is None else Z_init.detach().to(device=self.dev, dtype=torch.float32).clone().contiguous()
            x.update(self._buf, F=F0_f, Z=Z0_f, mask32=mask.reshape(B).float(), on32=on.reshape(B).float().contiguous())
        elif self.sensory_off and not torch.is_grad_enabled():
            x["G_lay"] = torch.zeros(B, self.L, self.H, device=self.dev, dtype=self.dt)

    @staticmethod
    def clone_state(state: Dict) -> Dict:
        return {n: v.clone() for n, v in state.items()}

    @staticmethod
    def scatter_state(dst: Dict, idx: torch.Tensor, src: Dict) -> None:
        for n, v in src.items():
            dst[n][idx] = v

    @staticmethod
    def select(state: Dict, k: torch.Tensor) -> Dict:
        return {n: v[k] for n, v in state.items()}

    def pre_layer(self, l: int, h: torch.Tensor) -> None:
        a, b = self.span[l]
        if not self.enabled or a == b:
            return
        x = self.ctx
        if x["fast"]:
            x["h"] = h.contiguous()
            return
        with torch.no_grad():
            y = h.detach().float()
            y = (y / (y.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)).to(self.dt) * x["mask"][..., None]
            if x["T"] > 1:
                e = torch.stack([y if r == 0 else torch.einsum("ts,bsd->btd", t, y) for r, t in zip(RHOS, x["toe"])], 2)
                if x["st"] is not None:
                    x["st"]["ema"][:, l] = e[:, -1]
            else:
                rho = torch.tensor(RHOS, device=self.dev, dtype=self.dt)[None, :, None]
                e = (rho * x["st"]["ema"][:, l] + (1 - rho) * y)
                x["st"]["ema"][:, l] = e
                e = e[:, None]
            x["e"] = e                                                            # (B, T, 4, D)

    def _const(self, l: int, code: torch.Tensor) -> Dict[str, torch.Tensor]:
        """What the seed fixes for the individuals reading at layer l. Kept between tokens only when nobody is learning."""
        c, bs, (a, b) = self.cfg, self.basis, self.span[l]
        if not torch.is_grad_enabled() and l in self._cache:
            return self._cache[l]
        sc, dt = c.rho_mod / math.sqrt(c.code_dim), self.dt
        wr = bs.W0_write + sc * torch.einsum("rk,nk,kp->nrp", bs.U_write, code, bs.V_write)
        if self.sensory_off:
            p_code = (code.float() @ self.W_sens_code) * self.s_sens[a:b]
            eta = 0.40 * torch.sigmoid(4.0 * (code.float() @ self.u_eta) - 1.5)
            k = dict(code=(sc * code).to(dt), wr=(F.normalize(wr, dim=-1) * self.s_wr[a:b, None]).to(dt),
                     p_code=p_code, eta=eta, off=p_code.to(dt),
                     w=torch.softmax(bs.W0_ssm + sc * code.detach() @ bs.U_ssm.T, -1).to(dt))
            if not torch.is_grad_enabled():
                self._cache[l] = k
            return k
        if self.neuron_off:
            bias_i = 4.0 * (code.float() @ self.u_off) - 3.5
            off_val = torch.sigmoid(8.0 * ((code.float() @ self.V_off) * self.s_off[a:b]) + bias_i[:, None]).to(dt)
        else:
            off_val = torch.sigmoid(12 * (code @ self.u_off) - 5).to(dt)
        k = dict(code=(sc * code).to(dt), wr=(F.normalize(wr, dim=-1) * self.s_wr[a:b, None]).to(dt),
                 off=off_val, w=torch.softmax(bs.W0_ssm + sc * code.detach() @ bs.U_ssm.T, -1).to(dt))
        if not torch.is_grad_enabled():
            self._cache[l] = k
        return k

    def _think(self, l, z0, zv, code, amp, F0, Z0, A0, Az0, L0=None):
        """One layer of individuals: sense, publish, read the field, decide. Pure function, so it can be rebuilt on the way back."""
        c, x, (a, b), dt, B = self.cfg, self.ctx, self.span[l], self.dt, self._b
        ap = lambda y, W0, U, V: y @ W0 + ((y @ V) * k["code"]) @ U
        k = self._const(l, code)
        s = torch.tanh(z0 + (zv * k["code"]) @ B["U_sense"])
        cr = ap(s * self.s_h[a:b].to(dt), B["W0_comm"], B["U_comm"], B["V_comm"])
        q = F.normalize(F.elu(cr[..., c.Dk:2 * c.Dk]) + 1.0001, dim=-1)
        ek = (torch.sigmoid(cr[..., -1:]) * x["mask"][..., None, None]) * F.normalize(F.elu(cr[..., :c.Dk]) + 1.0001, dim=-1)
        G, Zl = torch.einsum("btnk,btnm->btkm", ek, torch.tanh(cr[..., 2 * c.Dk:2 * c.Dk + c.Dm])), ek.sum(2)
        if x["T"] > 1:
            A, Az = torch.einsum("ts,bskm->btkm", x["toe_c"], G), torch.einsum("ts,bsk->btk", x["toe_c"], Zl)
        else:
            A, Az = c.comm_decay * A0 + G, c.comm_decay * Az0 + Zl
        ts = slice(-1, None) if x["last"] else slice(None)
        if self.sensory_off:
            # Compute online in-life plasticity memory `h_life` across ALL tokens `0..T-1` so prefill & decode agree 100%!
            Fi_all, Zi_all = (F0 + A - G), (Z0 + Az - Zl)
            r_all = torch.einsum("btnk,btkm->btnm", q, Fi_all) / (torch.einsum("btnk,btk->btn", q, Zi_all).clamp_min(0) + 1)[..., None]
            sr_all = torch.cat([s, r_all], -1)
            ar_all = ap(sr_all, B["W0_act"], B["U_act"], B["V_act"]) * self.s_out[a:b].to(dt)
            act_g_all = torch.sigmoid(ar_all[..., c.R].float() + c.gate_bias) * x["mask"].float()[..., None]
            ctx_sig_all = torch.tanh(sr_all.float() @ self.W_sens_ctx)  # (B, T, n_l, 6)
            upd = ctx_sig_all * act_g_all[..., None]
            if x["T"] > 1:
                h_life_all = torch.einsum("ts,bsnk->btnk", x["toe_life"], upd)
            else:
                h_life_all = 0.90 * L0.float() + 0.10 * upd
            ar = ar_all[:, ts]
            gate = torch.sigmoid(ar[..., c.R] + c.gate_bias) * x["on"][:, ts, None]
            if amp is not None:
                gate = gate * amp.to(dt)
            p_eff = (
                k["p_code"][None, None, :, :]
                + 0.35 * ctx_sig_all[:, ts]
                + k["eta"][None, None, :, None] * h_life_all[:, ts]
                + self._sens_b0[None, None, None, :]
            )
            du = gate[..., None] * torch.einsum("btnr,nrp->btnp", torch.tanh(ar[..., :c.R]), k["wr"])
            return du, p_eff, A, Az, h_life_all[:, -1].to(dt)

        q, s, Fi, Zi = q[:, ts], s[:, ts], (F0 + A - G)[:, ts], (Z0 + Az - Zl)[:, ts]
        r = torch.einsum("btnk,btkm->btnm", q, Fi) / (torch.einsum("btnk,btk->btn", q, Zi).clamp_min(0) + 1)[..., None]
        ar = ap(torch.cat([s, r], -1), B["W0_act"], B["U_act"], B["V_act"]) * self.s_out[a:b].to(dt)
        gate = torch.sigmoid(ar[..., c.R] + c.gate_bias) * x["on"][:, ts, None]
        if amp is not None:
            gate = gate * amp.to(dt)
        if self.neuron_off:
            off_mult = x["on"][:, ts, None, None]
            if amp is not None:
                off_mult = off_mult * amp.to(dt)[None, None, :, None]
            off_out = off_mult * k["off"][None, None, :, :]
        else:
            off_out = gate * k["off"]
        return gate[..., None] * torch.einsum("btnr,nrp->btnp", torch.tanh(ar[..., :c.R]), k["wr"]), off_out, A, Az, None

    def pre_down(self, l: int, u: torch.Tensor) -> torch.Tensor:
        """Input of `mlp.down_proj` at layer l: sense, talk, and write what was addressed to this layer."""
        if not self.enabled or l > self.last:
            return u
        c, x, (a, b), dt, grad = self.cfg, self.ctx, self.span[l], self.dt, torch.is_grad_enabled()
        T_ = 1 if x["last"] else x["T"]
        if x["fast"]:
            v = u.contiguous()
            if b > a:
                kernels.think(self, l, x["h"], v, x)
            if x.get("observe_only", False):
                if len(self.writers[l]):
                    kernels.observe_u_ema(self, l, v, x)
                return u
            if len(self.writers[l]):
                return kernels.write(self, l, v, x)
            if self.blacklist:
                return (v.float() * (1.0 - x["on"][..., None].float())).to(v.dtype)
            return u
        if b > a:
            code, amp = self.code[a:b], None if self.amp is None else self.amp[a:b]
            with torch.no_grad():
                w = self._const(l, code)["w"]
                un, Z0, ZV = u.detach(), [], []
                step = max(1, 6000 // max(1, x["T"] * max(1, (b - a) // 160)))  # scale chunking with layer agent count
                for i in range(0, x["B"], step):
                    ui = un[i:i + step]
                    e = x["e"][i:i + step].view(len(ui), x["T"], len(RHOS), self.nrp, c.P_r).index_select(3, self.res_patch[a:b])
                    hf = torch.einsum("nm,btmnp->btnp", w, e)
                    xm = ui.view(len(ui), x["T"], self.nmp, c.P_m).index_select(2, self.mlp_patch[a:b])
                    xm = xm / (ui.float().pow(2).mean(-1).sqrt() + 1e-6).to(ui.dtype)[..., None, None]
                    xi = torch.cat([hf, xm.to(dt), self._frac[l].expand(*hf.shape[:-1], 1)], -1) * self.s_in[a:b].to(dt)
                    Z0.append(xi @ self._b["W0_sense"]), ZV.append(xi @ self._b["V_sense"])
                    del e, hf, xm, xi
                z0, zv = (Z0[0], ZV[0]) if len(Z0) == 1 else (torch.cat(Z0), torch.cat(ZV))
            st = x["st"]
            A0, Az0 = (st["A"][:, l][:, None], st["Az"][:, l][:, None]) if x["T"] == 1 and st is not None else (None, None)
            L0 = st["life"][:, a:b][:, None] if (self.sensory_off and x["T"] == 1 and st is not None) else None
            args = (l, z0, zv, code, amp, x["F"], x["Z"], A0, Az0, L0)
            du, off, A, Az, L_end = checkpoint(self._think, *args, use_reentrant=False) if grad else self._think(*args)
            if st is not None:
                st["A"][:, l], st["Az"][:, l] = A[:, -1], Az[:, -1]
                if self.sensory_off and L_end is not None:
                    st["life"][:, a:b] = L_end
            x["F"], x["Z"] = x["F"] + A, x["Z"] + Az
            if grad:
                x["du"][l], x["off"][l] = du, off
            else:                                    # one buffer for everybody: a layer picks its writers in one read
                if "D" not in x:
                    x["D"] = torch.empty(x["B"], T_, self.n, c.P_m, device=self.dev, dtype=dt)
                    if self.sensory_off:
                        x["O"] = torch.empty(x["B"], T_, self.n, 6, device=self.dev, dtype=torch.float32)
                    elif self.neuron_off:
                        x["O"] = torch.empty(x["B"], T_, self.n, c.P_m, device=self.dev, dtype=dt)
                    else:
                        x["O"] = torch.empty(x["B"], T_, self.n, device=self.dev, dtype=dt)
                x["D"][:, :, a:b], x["O"][:, :, a:b] = du, off
        if x.get("observe_only", False):
            # Update `u_ema` causally in PyTorch reference path too, then return `u` 100% untouched!
            if self.sensory_off and self.pairs[l]:
                with torch.no_grad():
                    u_f = u.detach().float()
                    u_rms = u_f.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6
                    u_norm_all = (u_f / u_rms) * x["mask"].float()[..., None]
                    st = x["st"]
                    if x["T"] > 1:
                        u_ema_all = torch.einsum("ts,bsh->bth", x["toe_u"], u_norm_all.abs())
                        if st is not None:
                            st["u_ema"][:, l] = u_ema_all[:, -1].to(dt)
                    elif st is not None:
                        st["u_ema"][:, l] = (0.85 * st["u_ema"][:, l].float() + 0.15 * u_norm_all[:, 0].abs()).to(dt)
            return u
        if not self.pairs[l]:
            if not self.blacklist:
                return u
            ua = u[:, -1:] if x["last"] else u
            onm = (x["on"][:, -1:] if x["last"] else x["on"]).float()[..., None]
            y = (ua.float() * (1.0 - onm)).to(ua.dtype)
            return torch.cat([u[:, :-1], y], 1) if x["last"] and u.shape[1] > 1 else y
        if grad:
            v = torch.cat([x["du"][r][:, :, k] for r, k in self.pairs[l]], 2)
            o = torch.cat([x["off"][r][:, :, k] for r, k in self.pairs[l]], 2)
            ids = torch.cat([self.span[r][0] + k for r, k in self.pairs[l]])
        else:
            ids = self.writers[l]
            v, o = x["D"].index_select(2, ids), x["O"].index_select(2, ids)
        ua = u[:, -1:] if x["last"] else u
        onm = x["on"][:, -1:] if x["last"] else x["on"]
        if self.sensory_off:
            # Causal per-neuron sensory features (`u_norm`, `u_ema`) at writing layer `l` (100% permutation-invariant!)
            with torch.no_grad():
                u_f = u.detach().float()
                u_rms = u_f.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6
                u_norm_all = (u_f / u_rms) * x["mask"].float()[..., None]
                st = x["st"]
                if x["T"] > 1:
                    u_ema_all = torch.einsum("ts,bsh->bth", x["toe_u"], u_norm_all.abs())
                    if st is not None:
                        st["u_ema"][:, l] = u_ema_all[:, -1].to(dt)
                else:
                    u_ema_all = 0.85 * st["u_ema"][:, l].float() + 0.15 * u_norm_all[:, 0].abs()
                    st["u_ema"][:, l] = u_ema_all.to(dt)
                    u_ema_all = u_ema_all[:, None]
                un_a = u_norm_all[:, -1:] if x["last"] else u_norm_all
                ue_a = u_ema_all[:, -1:] if x["last"] else u_ema_all
            amp_w = None if self.amp is None else self.amp[ids]
            frac_l = float(l) / float(max(1, self.L - 1))
            if grad:
                # Checkpoint `_write_sensory` and retain ONLY the two scalar layer stats (saves >3 GB VRAM!)
                def _ws_ckpt(ua_, v_, o_, un_, ue_, onm_, aw_):
                    y_, g_ = self._write_sensory(ua_, v_, o_, ids, onm_, un_, ue_, frac_l, aw_)
                    g_eff = (1.0 - g_) if self.blacklist else g_
                    on_f = onm_.float()
                    on_s = on_f.sum().clamp_min(1.0)
                    gm = (g_eff.mean(dim=-1) * on_f).sum() / on_s
                    gr = ((g_eff * (1.0 - g_eff)).mean(dim=-1) * on_f).sum() / on_s
                    return y_, gm, gr
                y, gm_l, gr_l = checkpoint(_ws_ckpt, ua, v, o, un_a, ue_a, onm, amp_w, use_reentrant=False)
                x["g_stat"][l] = (gm_l, gr_l)
            else:
                y, g_l = self._write_sensory(ua, v, o, ids, onm, un_a, ue_a, frac_l, amp_w)
                if "G_lay" in x:
                    x["G_lay"][:, l] = g_l[:, -1].to(dt)
                if x.get("log") is not None:
                    with torch.no_grad():
                        x["log"].append(torch.stack([(((y - ua).float().norm(dim=-1) / ua.float().norm(dim=-1)) * onm).sum(), (g_l.mean(-1) * onm).sum(), onm.sum().float()]))
            return torch.cat([u[:, :-1], y], 1) if x["last"] and u.shape[1] > 1 else y
        y = checkpoint(self._write, ua, v, o, ids, onm, use_reentrant=False) if grad and v.requires_grad else self._write(ua, v, o, ids, onm)
        if x.get("log") is not None:
            with torch.no_grad():
                if self.neuron_off:
                    z = torch.zeros(x["B"], T_, self.H, device=self.dev)
                    g = z.index_add(2, self.neurons[ids].flatten(), o.flatten(2).float()).clamp(max=1.)
                    if self.blacklist:
                        g = 1.0 - g
                else:
                    z = torch.zeros(x["B"], T_, self.nmp, device=self.dev)
                    g = z.index_add(2, self.mlp_w[ids], o.float()).clamp(max=1.)
                x["log"].append(torch.stack([(((y - ua).float().norm(dim=-1) / ua.float().norm(dim=-1)) * onm).sum(), (g.mean(-1) * onm).sum(), onm.sum().float()]))
        return torch.cat([u[:, :-1], y], 1) if x["last"] and u.shape[1] > 1 else y

    def _write_sensory(self, ua, v, p_eff, ids, onm, un_a, ue_a, frac_l: float, amp_w=None):
        """Permutation-invariant per-neuron sensory gating using live `(u_norm, |u_norm|, u_ema, spike, depth)`."""
        B, T_ = ua.shape[:2]
        W = torch.zeros(B, T_, self.H, device=self.dev, dtype=torch.float32).index_add(2, self.neurons[ids].flatten(), v.flatten(2).float())
        if self.active_write:
            W = W * (ua.detach().abs() > 1e-5).to(W.dtype)
        cap = (self.cfg.layer_cap / (W.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()).clamp(max=1.)
        nrm = ua.detach().float().norm(dim=-1, keepdim=True)

        mw = self.mlp_w[ids]
        un_w = un_a.view(B, T_, self.nmp, self.cfg.P_m).index_select(2, mw)  # (B, T_, n_w, 32)
        ue_w = ue_a.view(B, T_, self.nmp, self.cfg.P_m).index_select(2, mw)
        ua_w = un_w.abs()
        pf = p_eff.float()
        logit = (
            pf[..., 0:1] * un_w
            + pf[..., 1:2] * ua_w
            + pf[..., 2:3] * ue_w
            + pf[..., 3:4] * (ua_w - ue_w)
            + pf[..., 4:5] * float(frac_l)
            + pf[..., 5:6]
        )
        off_w = torch.sigmoid(6.0 * logit) * onm.float()[..., None, None]
        if amp_w is not None:
            off_w = off_w * amp_w.float()[None, None, :, None]
        g = torch.zeros(B, T_, self.H, device=self.dev, dtype=torch.float32).index_add(
            2, self.neurons[ids].flatten(), off_w.flatten(2)
        ).clamp(max=1.0)
        mult = ((1.0 - onm.float()[..., None]) + onm.float()[..., None] * g) if self.blacklist else (1.0 - g)
        return (ua.float() * mult + W * cap * self.beta * nrm).to(ua.dtype), g

    def _write(self, ua, v, o, ids, onm=None):
        B, T_ = ua.shape[:2]
        W = torch.zeros(B, T_, self.H, device=self.dev, dtype=torch.float32).index_add(2, self.neurons[ids].flatten(), v.flatten(2).float())
        if self.active_write:
            W = W * (ua.detach().abs() > 1e-5).to(W.dtype)
        cap = (self.cfg.layer_cap / (W.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()).clamp(max=1.)
        nrm = ua.detach().float().norm(dim=-1, keepdim=True)
        if self.neuron_off:
            g = torch.zeros(B, T_, self.H, device=self.dev, dtype=torch.float32).index_add(2, self.neurons[ids].flatten(), o.flatten(2).float()).clamp(max=1.)
            if self.blacklist:
                # Blacklist mode: `g` is the learned activation mask `a in [0, 1]^H` on `on=1` tokens;
                # `on=0` prompt positions stay intact (`1.0`) so Triton decode & PyTorch prefill agree 100%.
                onf = onm.float()[..., None] if onm is not None else 1.0
                mult = (1.0 - onf) + onf * g
            else:
                mult = 1.0 - g
            return (ua.float() * mult + W * cap * self.beta * nrm).to(ua.dtype)
        g = torch.zeros(B, T_, self.nmp, device=self.dev, dtype=torch.float32).index_add(2, self.mlp_w[ids], o.float()).clamp(max=1.)
        return (ua.float() * (1 - g).repeat_interleave(self.cfg.P_m, -1) + W * cap * self.beta * nrm).to(ua.dtype)

    # ------------------------------------------------------------------ evolution (V6 rules, plus the bridge coordinates)
    @torch.no_grad()
    def reproduce(self, credit: torch.Tensor, g: torch.Generator, *, mlp_layers: Optional[Sequence[int]] = None) -> Dict[str, int]:
        """The worst quarter dies; the best quarter leaves offspring with half of what was learned in life."""
        c, n, dev = self.cfg, self.n, self.dev
        k = max(1, int(round(c.replace_frac * n)))
        order = torch.argsort(credit.to(dev))
        dst, src = order[:k], order[-k:].flip(0)
        herit = ((1 - c.inherit_alpha) * self.birth + c.inherit_alpha * self.code).clamp(-1, 1)
        rnd = lambda *s: torch.rand(*s, generator=g).to(dev)
        child = herit[src].clone()
        mate = src[torch.randint(0, k, (k,), generator=g).to(dev)]
        cross = (rnd(k) < c.crossover_prob) & (self.species[mate] == self.species[src])
        child = torch.where((cross[:, None] & (rnd(k, c.code_dim) < .5)), herit[mate], child)
        child = (child + torch.randn(k, c.code_dim, generator=g).to(dev) * c.mut_std).clamp(-1, 1)
        spec = rnd(k) < c.p_speciate
        sp = torch.where(spec, torch.randint(1, 2 ** 31 - 1, (k,), generator=g).to(dev), self.species[src])
        self.birth = herit
        self.birth[dst] = child
        self.species[dst] = sp
        co = {a: getattr(self, a)[src].clone() for a in COORDS}
        mlp_t = None
        if mlp_layers is not None and len(mlp_layers) > 0:
            mlp_t = torch.tensor(sorted(int(x) for x in mlp_layers), dtype=torch.long, device=dev)
            # Map physical layer IDs -> dense MLP-index space [0..M-1] before local migration
            for lk in ("layer_r", "layer_w"):
                idx_m = torch.searchsorted(mlp_t, co[lk]).clamp(0, len(mlp_t) - 1)
                co[lk] = idx_m
        mig, jump = rnd(k) < c.migrate_prob, rnd(k) < .2
        ri = lambda hi: torch.randint(0, hi, (k,), generator=g).to(dev)
        n_lay_space = len(mlp_t) if mlp_t is not None else (self.last + 1)
        lim = dict(layer_r=n_lay_space, res_patch=self.nrp, mlp_patch=self.nmp, layer_w=n_lay_space, mlp_w=self.nmp)
        pick = ri(len(COORDS))
        same = (co["layer_w"] == co["layer_r"]) & (co["mlp_w"] == co["mlp_patch"])
        for i, a in enumerate(COORDS):
            step = torch.where(rnd(k) < .5, 1, -1)
            near = (co[a] + step).clamp(0, lim[a] - 1)
            co[a] = torch.where(mig & jump, ri(lim[a]), torch.where(mig & ~jump & (pick == i), near, co[a]))
        keep = same & ~(rnd(k) < .1)                                      # a local individual stays local, 1 in 10 opens a bridge
        co["layer_w"] = torch.where(keep, co["layer_r"], torch.maximum(co["layer_w"], co["layer_r"]))
        co["mlp_w"] = torch.where(keep, co["mlp_patch"], co["mlp_w"])
        if mlp_t is not None:
            co["layer_r"] = mlp_t[co["layer_r"]]
            co["layer_w"] = mlp_t[co["layer_w"]]
        for a in COORDS:
            getattr(self, a)[dst] = co[a]
        self.code = self.birth.clone()
        self.refresh()
        return dict(replaced=k, crossed=int(cross.sum()), new_species=int(spec.sum()), bridges=int((self.layer_w > self.layer_r).sum()))

    @classmethod
    @torch.no_grad()
    def transplant(
        cls,
        src: "ProceduralColony",
        *,
        L: int,
        D: int,
        H: int,
        last_layer: Optional[int] = None,
        n_agents: Optional[int] = None,
        seed: int = 0,
        mut_std: float = 0.0,
        from_germline: bool = False,
        target_mlp_layers: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
    ) -> "ProceduralColony":
        """Transplant an evolved colony genome (`species`, `birth`, `code`, `basis_seed`, `beta`,
        `neuron_off`, `blacklist`, `sensory_off`, and relative bridge topology) onto a new host `(L, D, H)`.

        When `from_germline=True`, initializes `ch.code` from `src.birth` (the Baldwin-assimilated
        germline) rather than `src.code` (the previous host's adult phenotype).
        When `target_mlp_layers` is given (e.g. dynamically discovered MLP layers on a hybrid architecture),
        relative depth `(layer_r / (L_src - 1), layer_w / (L_src - 1))` maps onto those MLP layers preserving
        local vs cross-layer bridge topology."""
        dev = str(src.dev) if device is None else str(device)
        mlp_list = sorted(int(x) for x in target_mlp_layers) if target_mlp_layers is not None else None
        last = (max(mlp_list) if mlp_list else (L - 1)) if last_layer is None else int(last_layer)
        n_tgt = int(src.n if n_agents is None else n_agents)
        ch = cls(
            n_tgt, seed=seed, L=L, D=D, H=H, last_layer=last,
            beta=src.beta, rho_mod=src.cfg.rho_mod, basis_seed=src.basis.seed,
            neuron_off=src.neuron_off, blacklist=src.blacklist,
            sensory_off=src.sensory_off, active_write=src.active_write, device=dev,
        )
        ch.fast = src.fast
        g = torch.Generator().manual_seed(int(seed))
        tdev = ch.dev

        # Evenly tile evolved individuals from `src` so every lineage is preserved proportionally
        reps = (n_tgt + src.n - 1) // src.n
        src_idx = torch.arange(src.n, device=src.dev).repeat(reps)[:n_tgt]
        clone_k = (torch.arange(n_tgt, device=tdev) // src.n).long()

        ch.species = src.species[src_idx].to(tdev).clone()
        ch.birth = src.birth[src_idx].to(tdev).clone()
        ch.code = (src.birth if from_germline else src.code)[src_idx].to(tdev).clone()
        if float(mut_std) > 0.0:
            noise = torch.randn(ch.birth.shape, generator=g).to(tdev) * float(mut_std)
            # Keep first copy exact when mutating extra clones, or jitter all if seed > 0
            ch.birth = (ch.birth + noise).clamp(-1.0, 1.0)
            ch.code = ch.birth.clone()

        # Map relative layer depth preserving local vs bridge topology
        lr_s = src.layer_r[src_idx].to(tdev)
        lw_s = src.layer_w[src_idx].to(tdev)
        mp_s = src.mlp_patch[src_idx].to(tdev)
        mw_s = src.mlp_w[src_idx].to(tdev)
        rp_s = src.res_patch[src_idx].to(tdev)

        denom = float(max(1, src.L - 1))
        is_local = (lw_s == lr_s) & (mw_s == mp_s)
        is_bridge = lw_s > lr_s
        if mlp_list:
            mlp_t = torch.tensor(mlp_list, dtype=torch.long, device=tdev)
            m_last = len(mlp_list) - 1
            kr = torch.round(lr_s.float() / denom * float(m_last)).long().clamp(0, m_last)
            kw = torch.round(lw_s.float() / denom * float(m_last)).long().clamp(0, m_last)
            kw = torch.where(is_local, kr, torch.where(is_bridge, torch.maximum(kw, (kr + 1).clamp(max=m_last)), torch.maximum(kw, kr)))
            lr_n = mlp_t[kr]
            lw_n = mlp_t[kw]
        else:
            lr_n = torch.round(lr_s.float() / denom * float(last)).long().clamp(0, last)
            lw_n = torch.round(lw_s.float() / denom * float(last)).long().clamp(0, last)
            lw_n = torch.where(is_local, lr_n, torch.where(is_bridge, torch.maximum(lw_n, (lr_n + 1).clamp(max=last)), torch.maximum(lw_n, lr_n)))

        # Spread clones across target patch buckets without stacking all copies on the same patch
        def _map_patch(p_src: torch.Tensor, n_src: int, n_dst: int, salt: int) -> torch.Tensor:
            if n_src == n_dst:
                return p_src.clone()
            # Bucket width in target patches; offset each clone `clone_k` deterministically across bucket
            scale = float(n_dst) / float(max(1, n_src))
            lo = torch.floor(p_src.float() * scale).long()
            hi = torch.floor((p_src.float() + 1.0) * scale).long().clamp_min(lo + 1)
            width = (hi - lo).clamp_min(1)
            gs = torch.Generator().manual_seed(int(seed) + salt)
            jitter = torch.randint(0, max(1, n_dst), (n_tgt,), generator=gs).to(tdev)
            return (lo + (clone_k + jitter) % width).clamp(0, n_dst - 1)

        rp_n = _map_patch(rp_s, src.nrp, ch.nrp, salt=17)
        mw_n = _map_patch(mw_s, src.nmp, ch.nmp, salt=31)
        mp_n = _map_patch(mp_s, src.nmp, ch.nmp, salt=53)
        mp_n = torch.where(is_local, mw_n, mp_n)

        ch.layer_r, ch.res_patch, ch.mlp_patch, ch.layer_w, ch.mlp_w = lr_n, rp_n, mp_n, lw_n, mw_n
        ch.refresh()
        return ch

    @classmethod
    @torch.no_grad()
    def recombine(cls, parents: Sequence[Tuple["ProceduralColony", torch.Tensor]], seed: int) -> "ProceduralColony":
        """Half of the child immigrates as is from the parents' elites; half crosses codes between two worlds."""
        a = parents[0][0]
        ch = cls(a.n, seed=seed, beta=a.beta, rho_mod=a.cfg.rho_mod, basis_seed=a.basis.seed, last_layer=a.last,
                 L=a.L, D=a.D, H=a.H, neuron_off=a.neuron_off, blacklist=a.blacklist,
                 sensory_off=a.sensory_off, active_write=a.active_write, device=str(a.dev))
        g = torch.Generator().manual_seed(seed)
        rk = [(p, torch.argsort(cr.to(a.dev), descending=True)) for p, cr in parents]
        for i in range(ch.n):
            pa, oa = rk[i % len(rk)]
            s = oa[i // len(rk)] if i < ch.n // 2 else oa[int(torch.randint(0, max(1, ch.n // 4), (1,), generator=g))]
            for k in ("species",) + COORDS:
                getattr(ch, k)[i] = getattr(pa, k)[s]
            ch.birth[i] = pa.birth[s]
            if i >= ch.n // 2:
                pb, ob = rk[(i + 1) % len(rk)]
                o = ob[int(torch.randint(0, max(1, ch.n // 4), (1,), generator=g))]
                m = (torch.rand(ch.cfg.code_dim, generator=g) < .5).to(a.dev)
                ch.birth[i] = (torch.where(m, pa.birth[s], pb.birth[o]) + torch.randn(ch.cfg.code_dim, generator=g).to(a.dev) * .04).clamp(-1, 1)
        ch.code = ch.birth.clone()
        ch.refresh()
        return ch


# ---------------------------------------------------------------------------------------------------------------------
class ColonyHost:
    """The frozen host with an optional colony inside. `concepts` reads whole sequences; `generate` writes answers."""

    def __init__(self, model, concept_layer: int = 26):
        self.m, self.CL, self.colony = model, concept_layer, None
        self.layers = model.model.layers
        c = model.config
        self.nh, self.nk = c.num_attention_heads, c.num_key_value_heads
        self.hd = c.hidden_size // self.nh
        self.dev, self.dt = next(model.parameters()).device, next(model.parameters()).dtype
        th = (getattr(c, "rope_parameters", None) or {}).get("rope_theta") or getattr(c, "rope_theta", 1e6)
        self.inv = 1.0 / (th ** (torch.arange(0, self.hd, 2, device=self.dev).float() / self.hd))
        for i, l in enumerate(self.layers):
            l.mlp.down_proj.register_forward_pre_hook(lambda _m, a, i=i: None if self.colony is None else (self.colony.pre_down(i, a[0]),))

    @staticmethod
    def _rms(x, w):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

    def _rope(self, x, pos):
        a = pos[..., None].float() * self.inv
        co, si = [torch.cat([v, v], -1).to(x.dtype)[:, None] for v in (a.cos(), a.sin())]
        h = self.hd // 2
        return x * co + torch.cat([-x[..., h:], x[..., :h]], -1) * si

    def _layer(self, l, x, pos, mask, kv=None, a=0):
        B, T, _ = x.shape
        lay, at = self.layers[l], self.layers[l].self_attn
        if self.colony is not None:
            self.colony.pre_layer(l, x)
        y = self._rms(x, lay.input_layernorm.weight)
        q = self._rope(at.q_proj(y).view(B, T, self.nh, self.hd).transpose(1, 2), pos)
        k = self._rope(at.k_proj(y).view(B, T, self.nk, self.hd).transpose(1, 2), pos)
        v = at.v_proj(y).view(B, T, self.nk, self.hd).transpose(1, 2)
        g = self.nh // self.nk
        if kv is not None:
            kv[0][l][:, :, a:a + T], kv[1][l][:, :, a:a + T] = k, v
            k, v = kv[0][l][:, :, :a + T], kv[1][l][:, :, :a + T]
        if T == 1:
            o = F.scaled_dot_product_attention(q.reshape(B, self.nk, g, self.hd), k, v, attn_mask=mask).reshape(B, 1, -1)
        else:
            o = F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), attn_mask=mask).transpose(1, 2).reshape(B, T, -1)
        x = x + at.o_proj(o)
        return x + lay.mlp(self._rms(x, lay.post_attention_layernorm.weight))

    def concepts(self, rows: Sequence[Sequence[int]], plen: Sequence[int], log: Optional[list] = None, upto: Optional[int] = None) -> torch.Tensor:
        """Residual stream entering the concept layer, (B, T, D), sequences padded on the right."""
        B, T = len(rows), max(map(len, rows))
        ids = torch.zeros(B, T, dtype=torch.long)
        mk, on = torch.zeros(B, T), torch.zeros(B, T)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            mk[i, :len(r)] = 1
            on[i, plen[i] - 1:len(r)] = 1
        ids, mk, on = ids.to(self.dev), mk.to(self.dev), on.to(self.dev)
        if self.colony is not None:
            self.colony.begin(B, T, on=on, mask=mk)
            self.colony.ctx["log"] = log
        x = F.embedding(ids, self.m.model.embed_tokens.weight)
        pos = torch.arange(T, device=self.dev)[None].expand(B, T)
        cau = torch.tril(torch.ones(T, T, dtype=torch.bool, device=self.dev))[None, None]
        for l in range(self.CL if upto is None else upto):
            x = self._layer(l, x, pos, cau)
        return x

    @torch.no_grad()
    def generate(self, prompts: Sequence[Sequence[int]], max_new: int, eos: int, tau: float = 0., top_p: float = 1.,
                 gen: Optional[torch.Generator] = None, log: Optional[list] = None,
                 row_seeds: Optional[Sequence[int]] = None) -> torch.Tensor:
        B, L = len(prompts), max(map(len, prompts))
        uniforms = None
        if row_seeds is not None:
            if len(row_seeds) != B or gen is not None:
                raise ValueError("use one seed per prompt or a shared generator")
            uniforms = torch.stack([torch.rand(max_new, generator=torch.Generator().manual_seed(int(s)))
                                    for s in row_seeds]).to(self.dev)
        ids = torch.full((B, L), eos)
        att = torch.zeros(B, L + max_new, dtype=torch.bool)
        for i, p in enumerate(prompts):
            ids[i, L - len(p):] = torch.tensor(p)
            att[i, L - len(p):] = True
        ids, att = ids.to(self.dev), att.to(self.dev)
        pos = (att.long().cumsum(-1) - 1).clamp_min(0)
        kv = [[torch.zeros(B, self.nk, L + max_new, self.hd, device=self.dev, dtype=self.dt) for _ in self.layers] for _ in range(2)]
        st: Dict = {}
        tri = torch.tril(torch.ones(L, L, dtype=torch.bool, device=self.dev))
        mask = (tri[None] & att[:, None, :L])[:, None] | torch.eye(L, dtype=torch.bool, device=self.dev)

        def fwd(tok, p, a, mk, first):
            if self.colony is not None:
                on = torch.zeros(tok.shape, device=self.dev)
                on[:, -1] = 1
                self.colony.begin(*tok.shape, on=on, mask=att[:, a:a + tok.shape[1]], state=st, act_last=first and tok.shape[1] > 1)
                self.colony.ctx["log"] = log
            x = F.embedding(tok, self.m.model.embed_tokens.weight)
            for l in range(len(self.layers)):
                x = self._layer(l, x, p, mk, kv, a)
            return self._rms(x[:, -1], self.m.model.norm.weight) @ self.m.lm_head.weight.T

        def pick(lg, step):
            if tau == 0:
                return lg.argmax(-1)
            p, ix = torch.softmax(lg.float() / tau, -1).topk(min(256,lg.shape[-1]))
            p = p * ((p.cumsum(-1) - p) < top_p)
            if uniforms is not None:
                cdf = p.cumsum(-1)
                u = uniforms[live,step,None] * cdf[:,-1:]
                j = (cdf <= u).sum(-1,keepdim=True).clamp_max(p.size(1)-1)
                return ix.gather(1,j)[:,0]
            return ix.gather(1, torch.multinomial(p, 1, generator=gen))[:, 0]

        live = torch.arange(B, device=self.dev)
        x = pick(fwd(ids, pos[:, :L], 0, mask, True), 0)
        out = torch.full((B, max_new), eos, device=self.dev)
        out[:, 0] = x
        for c in range(L, L + max_new - 1):
            if (c - L) % 16 == 0:
                k = x != eos
                r = int(k.sum())
                if r == 0:
                    break
                if r < .8 * len(live):
                    live, x, att, pos = live[k], x[k], att[k], pos[k]
                    kv = [[z[k] for z in Z] for Z in kv]
                    if st:
                        st = ProceduralColony.select(st, k)
            y = pick(fwd(x[:, None], pos[:, c:c + 1], c, att[:, None, None, :c + 1], False), c-L+1)
            x = torch.where(x == eos, x, y)
            out[live, c - L + 1] = x
        return out.cpu()

    @torch.no_grad()
    def generate_gated(
        self,
        prompts: Sequence[Sequence[int]],
        max_new: int,
        eos: int,
        *,
        entropy_thresh: float = 0.35,
        latent_loops: int = 1,
        top_down_feedback: bool = True,
        top_down_decay: float = 0.5,
        active_prompt_mask: Optional[Sequence[bool]] = None,
        tau: float = 0.0,
        top_p: float = 1.0,
        gen: Optional[torch.Generator] = None,
        row_seeds: Optional[Sequence[int]] = None,
        return_step_H: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Silence-by-Default Entropy-Gated Generation with Adaptive Top-Down Latent Loops!

        For every decode step `t`:
          1. Runs pure untouched host (`observe_only=True`, `0.000000` perturbation to `u`) while the colony
             passively updates its causal memories `(ema, A, Az, life, u_ema)` and collects full-depth `(F, Z)`.
          2. Computes exact Shannon entropy `H_t^(0)` from the clean host logits.
          3. Rows with `H_t^(0) < entropy_thresh` (or silenced by `active_prompt_mask`, e.g. Ley 18 `C`)
             emit the untouched host token directly (ZERO damage on confident tokens!).
          4. ONLY rows with `H_t^(0) >= entropy_thresh` wake the colony (`on=1`) and re-evaluate ONLY that
             `T=1` step on the same KV-cache slot `c`, up to `latent_loops` iterations (early-stopping once
             `H_t < entropy_thresh`). When `top_down_feedback=True`, feeds Iteration `r-1`'s Layer-`L-1`
             message field `(F, Z)` back into Layer 0 of Iteration `r` (true in-distribution top-down latent loop!).
        """
        B, L = len(prompts), max(map(len, prompts))
        uniforms = None
        if row_seeds is not None:
            if len(row_seeds) != B or gen is not None:
                raise ValueError("use one seed per prompt or a shared generator")
            uniforms = torch.stack([torch.rand(max_new, generator=torch.Generator().manual_seed(int(s)))
                                    for s in row_seeds]).to(self.dev)
        ids = torch.full((B, L), eos)
        att = torch.zeros(B, L + max_new, dtype=torch.bool)
        for i, p in enumerate(prompts):
            ids[i, L - len(p):] = torch.tensor(p)
            att[i, L - len(p):] = True
        ids, att = ids.to(self.dev), att.to(self.dev)
        pos = (att.long().cumsum(-1) - 1).clamp_min(0)
        kv = [[torch.zeros(B, self.nk, L + max_new, self.hd, device=self.dev, dtype=self.dt) for _ in self.layers] for _ in range(2)]
        st: Dict = {}
        tri = torch.tril(torch.ones(L, L, dtype=torch.bool, device=self.dev))
        mask = (tri[None] & att[:, None, :L])[:, None] | torch.eye(L, dtype=torch.bool, device=self.dev)

        can_fire_all = torch.ones(B, dtype=torch.bool, device=self.dev)
        if active_prompt_mask is not None:
            can_fire_all = torch.tensor([bool(v) for v in active_prompt_mask], dtype=torch.bool, device=self.dev)

        def _ent(lg: torch.Tensor) -> torch.Tensor:
            lp = F.log_softmax(lg.float(), dim=-1)
            return (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0)

        def _fwd_subset(tok, p, a, mk, kv_sub, st_sub, first, observe_only, F_in=None, Z_in=None):
            if self.colony is not None:
                on = torch.zeros(tok.shape, device=self.dev) if observe_only else torch.ones(tok.shape, device=self.dev)
                if first and tok.shape[1] > 1:
                    on = torch.zeros(tok.shape, device=self.dev)
                    if not observe_only:
                        on[:, -1] = 1
                self.colony.begin(
                    *tok.shape, on=on, mask=mk_tok_att, state=st_sub,
                    act_last=(first and tok.shape[1] > 1), observe_only=observe_only,
                    F_init=F_in, Z_init=Z_in,
                )
            x_h = F.embedding(tok, self.m.model.embed_tokens.weight)
            for l_i in range(len(self.layers)):
                x_h = self._layer(l_i, x_h, p, mk, kv_sub, a)
            lg = self._rms(x_h[:, -1], self.m.model.norm.weight) @ self.m.lm_head.weight.T
            F_top = self.colony.ctx["F"] if (self.colony is not None and isinstance(self.colony.ctx.get("F"), torch.Tensor)) else None
            Z_top = self.colony.ctx["Z"] if (self.colony is not None and isinstance(self.colony.ctx.get("Z"), torch.Tensor)) else None
            if F_top is not None and F_top.ndim == 4:
                F_top = F_top[:, -1]
            if Z_top is not None and Z_top.ndim == 3:
                Z_top = Z_top[:, -1]
            return lg, F_top, Z_top

        # Telemetry accumulators across all B prompts
        tot_tokens = 0
        fired_tokens = 0
        total_loops_on_fired = 0
        flipped_tokens = 0
        sum_H_before = 0.0
        sum_H_after = 0.0
        per_p_H_sum = torch.zeros(B, dtype=torch.float32, device=self.dev)
        per_p_H_max = torch.zeros(B, dtype=torch.float32, device=self.dev)
        per_p_toks = torch.zeros(B, dtype=torch.float32, device=self.dev)
        per_p_fired = torch.zeros(B, dtype=torch.float32, device=self.dev)
        per_p_flips = torch.zeros(B, dtype=torch.float32, device=self.dev)
        step_H0 = torch.full((B, max_new), -1.0, dtype=torch.float16, device=self.dev) if return_step_H else None
        step_H_final = torch.full((B, max_new), -1.0, dtype=torch.float16, device=self.dev) if return_step_H else None

        def _step_gated(tok, p, a, mk, att_tok, first, live_idx, alive_mask, step_idx):
            nonlocal tot_tokens, fired_tokens, total_loops_on_fired, flipped_tokens, sum_H_before, sum_H_after
            nonlocal mk_tok_att
            st_pre = ProceduralColony.clone_state(st) if (self.colony is not None and bool(st)) else None
            mk_tok_att = att_tok
            lg0, F0_top, Z0_top = _fwd_subset(tok, p, a, mk, kv, st, first, observe_only=True)
            H0 = _ent(lg0)

            am = alive_mask
            n_al = int(am.sum().item())
            tot_tokens += n_al
            if n_al > 0:
                li_al = live_idx[am]
                h_al = H0[am]
                per_p_H_sum[li_al] += h_al
                per_p_H_max[li_al] = torch.maximum(per_p_H_max[li_al], h_al)
                per_p_toks[li_al] += 1.0
                if step_H0 is not None:
                    h_al16 = h_al.to(torch.float16)
                    step_H0[li_al, step_idx] = h_al16
                    step_H_final[li_al, step_idx] = h_al16

            if self.colony is None or int(latent_loops) <= 0:
                return lg0

            fire_m = am & can_fire_all[live_idx] & (H0 >= float(entropy_thresh))
            if not bool(fire_m.any().item()):
                return lg0

            idx_f = fire_m.nonzero(as_tuple=False).flatten()
            # Prefill prompt step (`first=True`) only fires at the last prompt token position `L-1` (T=1 re-eval on last tok!)
            if first and tok.shape[1] > 1:
                tok_f = tok[idx_f, -1:]
                p_f = p[idx_f, -1:]
                a_f = L - 1
                mk_f = att[idx_f, None, None, :L]
                att_f = att[idx_f, L - 1:L]
            else:
                tok_f = tok[idx_f]
                p_f = p[idx_f]
                a_f = a
                mk_f = mk[idx_f]
                att_f = att_tok[idx_f]

            # Base pre-step state for triggered rows (if `first=True`, `st` was just populated on prompt tokens `0..L-1`,
            # so keeping `st[idx_f]` gives the exact prefill context without overwriting prompt history!)
            st_base = ProceduralColony.select(st_pre if (st_pre is not None and not first) else st, idx_f)
            F_cur = (F0_top[idx_f].float() * float(top_down_decay)) if (top_down_feedback and F0_top is not None) else None
            Z_cur = (Z0_top[idx_f].float() * float(top_down_decay)) if (top_down_feedback and Z0_top is not None) else None

            arg0_f = lg0[idx_f].argmax(dim=-1)
            H0_f = H0[idx_f]
            lg_final_f = lg0[idx_f].clone()
            H_final_f = H0_f.clone()
            st_final_f = ProceduralColony.clone_state(st_base)

            # Adaptive loop: only column `a_f` of KV changes during T=1 re-eval; history `0..a_f-1` is read-only!
            B_live = len(live_idx)
            still_m = torch.ones(len(idx_f), dtype=torch.bool, device=self.dev)
            loops_used = torch.zeros(len(idx_f), dtype=torch.long, device=self.dev)
            for _lp in range(int(latent_loops)):
                act_sub = still_m.nonzero(as_tuple=False).flatten()
                if len(act_sub) == 0:
                    break
                act_rows = idx_f[act_sub]
                st_in = ProceduralColony.select(st_base, act_sub)
                full_batch = (len(act_rows) == B_live)
                kv_in = kv if full_batch else [[z[act_rows, :, :a_f + 1] for z in Z] for Z in kv]
                F_in = None if F_cur is None else F_cur[act_sub]
                Z_in = None if Z_cur is None else Z_cur[act_sub]
                mk_tok_att = att_f[act_sub]
                lg_r, F_r, Z_r = _fwd_subset(
                    tok_f[act_sub], p_f[act_sub], a_f, mk_f[act_sub], kv_in, st_in,
                    first=False, observe_only=False, F_in=F_in, Z_in=Z_in,
                )
                H_r = _ent(lg_r)
                lg_final_f[act_sub] = lg_r
                H_final_f[act_sub] = H_r
                ProceduralColony.scatter_state(st_final_f, act_sub, st_in)
                if not full_batch:
                    for zi in range(2):
                        for li_k in range(len(self.layers)):
                            kv[zi][li_k][act_rows, :, a_f:a_f + 1] = kv_in[zi][li_k][:, :, a_f:a_f + 1]
                loops_used[act_sub] += 1
                if top_down_feedback and F_r is not None and Z_r is not None:
                    if F_cur is None:
                        F_cur = torch.zeros((len(idx_f),) + tuple(F_r.shape[1:]), device=self.dev, dtype=torch.float32)
                        Z_cur = torch.zeros((len(idx_f),) + tuple(Z_r.shape[1:]), device=self.dev, dtype=torch.float32)
                    F_cur[act_sub] = F_r.float() * float(top_down_decay)
                    Z_cur[act_sub] = Z_r.float() * float(top_down_decay)
                still_m[act_sub] = (H_r >= float(entropy_thresh))

            # Commit triggered colony state back into main `st` (KV column `a_f` is already committed above!)
            ProceduralColony.scatter_state(st, idx_f, st_final_f)

            lg_out = lg0.clone()
            lg_out[idx_f] = lg_final_f
            flips_f = (lg_final_f.argmax(dim=-1) != arg0_f)
            fired_tokens += len(idx_f)
            total_loops_on_fired += int(loops_used.sum().item())
            flipped_tokens += int(flips_f.sum().item())
            sum_H_before += float(H0_f.sum().item())
            sum_H_after += float(H_final_f.sum().item())
            li_f = live_idx[idx_f]
            per_p_fired[li_f] += 1.0
            per_p_flips[li_f] += flips_f.float()
            if step_H_final is not None:
                step_H_final[li_f, step_idx] = H_final_f.to(torch.float16)
            return lg_out

        def pick(lg, step):
            if tau == 0:
                return lg.argmax(-1)
            p_v, ix = torch.softmax(lg.float() / tau, -1).topk(min(256, lg.shape[-1]))
            p_v = p_v * ((p_v.cumsum(-1) - p_v) < top_p)
            if uniforms is not None:
                cdf = p_v.cumsum(-1)
                u_r = uniforms[live, step, None] * cdf[:, -1:]
                j = (cdf <= u_r).sum(-1, keepdim=True).clamp_max(p_v.size(1) - 1)
                return ix.gather(1, j)[:, 0]
            return ix.gather(1, torch.multinomial(p_v, 1, generator=gen))[:, 0]

        mk_tok_att = att[:, :L]
        live = torch.arange(B, device=self.dev)
        alive_0 = torch.ones(B, dtype=torch.bool, device=self.dev)
        x = pick(_step_gated(ids, pos[:, :L], 0, mask, att[:, :L], True, live, alive_0, 0), 0)
        out = torch.full((B, max_new), eos, device=self.dev)
        out[:, 0] = x
        for c in range(L, L + max_new - 1):
            if (c - L) % 16 == 0:
                k = x != eos
                r = int(k.sum())
                if r == 0:
                    break
                if r < .8 * len(live):
                    live, x, att, pos = live[k], x[k], att[k], pos[k]
                    kv = [[z[k] for z in Z] for Z in kv]
                    if st:
                        st = ProceduralColony.select(st, k)
            alive_c = (x != eos)
            if not bool(alive_c.any().item()):
                break
            y = pick(_step_gated(x[:, None], pos[:, c:c + 1], c, att[:, None, None, :c + 1], att[:, c:c + 1], False, live, alive_c, c - L + 1), c - L + 1)
            x = torch.where(x == eos, x, y)
            out[live, c - L + 1] = x

        telem = dict(
            tot_tokens=int(tot_tokens),
            fired_tokens=int(fired_tokens),
            fire_rate=round(fired_tokens / float(max(1, tot_tokens)), 4),
            mean_loops_on_fired=round(total_loops_on_fired / float(max(1, fired_tokens)), 3),
            argmax_flip_rate=round(flipped_tokens / float(max(1, fired_tokens)), 4),
            flipped_tokens=int(flipped_tokens),
            mean_H_fired_before=round(sum_H_before / float(max(1, fired_tokens)), 4),
            mean_H_fired_after=round(sum_H_after / float(max(1, fired_tokens)), 4),
            per_prompt_mean_H=(per_p_H_sum / per_p_toks.clamp_min(1.0)).cpu().tolist(),
            per_prompt_max_H=per_p_H_max.cpu().tolist(),
            per_prompt_fire_rate=(per_p_fired / per_p_toks.clamp_min(1.0)).cpu().tolist(),
            per_prompt_flips=per_p_flips.cpu().tolist(),
        )
        if step_H0 is not None:
            telem["step_H0"] = step_H0.cpu()
            telem["step_H_final"] = step_H_final.cpu()
        return out.cpu(), telem
