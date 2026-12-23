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
                 basis_seed: int = 42, device: str = "cuda"):
        self.cfg = MobileExplorerConfig(n_agents=n, rho_mod=rho_mod, beta=beta)
        self.basis = SharedProceduralBasis(self.cfg, seed=basis_seed, device=device)
        self.n, self.L, self.D, self.H, self.last = n, L, D, H, last_layer
        self.nrp, self.nmp, self.beta, self.dev = D // self.cfg.P_r, H // self.cfg.P_m, beta, torch.device(device)
        self.bridge_frac = bridge_frac
        g = torch.Generator().manual_seed(seed)
        ns = n_species or max(8, n // 16)
        ri = lambda hi, k=n: torch.randint(0, hi, (k,), generator=g)
        self.species = torch.randint(1, 2 ** 31 - 1, (ns,), generator=g)[torch.arange(n) % ns]
        self.birth = (torch.randn(n, self.cfg.code_dim, generator=g) * 0.25).clamp(-1, 1)
        self.layer_r, self.res_patch, self.mlp_patch = ri(last_layer + 1), ri(self.nrp), ri(self.nmp)
        self.layer_w, self.mlp_w = self.layer_r.clone(), self.mlp_patch.clone()
        b = torch.rand(n, generator=g) < bridge_frac
        self.layer_w[b] = (self.layer_r + 1 + (torch.rand(n, generator=g) * (last_layer - self.layer_r)).long())[b].clamp(max=last_layer)
        self.mlp_w[b] = ri(self.nmp)[b]
        go = torch.Generator().manual_seed(basis_seed + 1)
        self.u_off = F.normalize(torch.randn(self.cfg.code_dim, generator=go), dim=0).to(device)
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
                    last=self.last, L=self.L, D=self.D, H=self.H, fast=self.fast)

    @classmethod
    def from_state(cls, s: Dict[str, Any], device: str = "cuda") -> "ProceduralColony":
        o = cls(s["n"], beta=s["beta"], rho_mod=s["rho_mod"], basis_seed=s["basis_seed"], last_layer=s["last"],
                L=s.get("L",28), D=s.get("D",1536), H=s.get("H",8960), device=device)
        o.fast = s.get("fast",True)
        for k in ("species", "birth", "code") + COORDS:
            setattr(o, k, s[k].to(device))
        o.refresh()
        return o

    def zones(self) -> int:
        return int(torch.unique(self.layer_w * self.nmp + self.mlp_w).numel())

    # ------------------------------------------------------------------ physics
    def begin(self, B: int, T: int, *, on: torch.Tensor, mask: torch.Tensor, state: Optional[Dict] = None,
              act_last: bool = False) -> None:
        """`on` (B, T): where it may write. `mask` (B, T): real tokens. `state`: carried between decoding steps.
        `act_last`: only the last position writes (prompt pass)."""
        self.ctx = dict(B=B, T=T, on=on.to(self.dt), mask=mask.to(self.dt), st=state, last=act_last, F=0., Z=0., du={}, off={},
                        ratio=[])
        if T > 1:
            self.ctx["toe"] = [_toeplitz(r, T, self.dev, self.dt) * (1 - r) for r in RHOS]
            self.ctx["toe_c"] = _toeplitz(self.cfg.comm_decay, T, self.dev, self.dt)
        if state is not None and "ema" not in state:
            c = self.cfg
            state["ema"] = torch.zeros(B, self.L, len(RHOS), self.D, device=self.dev, dtype=self.dt)
            state["A"] = torch.zeros(B, self.L, c.Dk, c.Dm, device=self.dev, dtype=self.dt)
            state["Az"] = torch.zeros(B, self.L, c.Dk, device=self.dev, dtype=self.dt)

        x = self.ctx
        x["fast"] = (kernels is not None and self.fast and T == 1 and state is not None and not torch.is_grad_enabled() and self.amp is None
                     and kernels.supported(self))
        if x["fast"]:
            z = lambda *s, dt=torch.float32: torch.zeros(*s, device=self.dev, dtype=dt)
            if self._buf is None or self._buf["D"].shape[0] != B:
                self._buf = dict(D=z(B, self.n, 32, dt=self.dt), O=z(B, self.n, dt=self.dt), W=z(B, self.H), G=z(B, self.nmp))
            x.update(self._buf, F=z(B, 6, 8), Z=z(B, 6), mask32=mask.reshape(B).float())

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
        k = dict(code=(sc * code).to(dt), wr=(F.normalize(wr, dim=-1) * self.s_wr[a:b, None]).to(dt),
                 off=torch.sigmoid(12 * (code @ self.u_off) - 5).to(dt), w=torch.softmax(bs.W0_ssm + sc * code.detach() @ bs.U_ssm.T, -1).to(dt))
        if not torch.is_grad_enabled():
            self._cache[l] = k
        return k

    def _think(self, l, z0, zv, code, amp, F0, Z0, A0, Az0):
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
        q, s, Fi, Zi = q[:, ts], s[:, ts], (F0 + A - G)[:, ts], (Z0 + Az - Zl)[:, ts]
        r = torch.einsum("btnk,btkm->btnm", q, Fi) / (torch.einsum("btnk,btk->btn", q, Zi).clamp_min(0) + 1)[..., None]
        ar = ap(torch.cat([s, r], -1), B["W0_act"], B["U_act"], B["V_act"]) * self.s_out[a:b].to(dt)
        gate = torch.sigmoid(ar[..., c.R] + c.gate_bias) * x["on"][:, ts, None]
        if amp is not None:
            gate = gate * amp.to(dt)
        return gate[..., None] * torch.einsum("btnr,nrp->btnp", torch.tanh(ar[..., :c.R]), k["wr"]), gate * k["off"], A, Az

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
            return kernels.write(self, l, v, x) if len(self.writers[l]) else u
        if b > a:
            code, amp = self.code[a:b], None if self.amp is None else self.amp[a:b]
            with torch.no_grad():
                w = self._const(l, code)["w"]
                un, Z0, ZV = u.detach(), [], []
                step = max(1, 6000 // x["T"])                      # long prompts: a few rows at a time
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
            args = (l, z0, zv, code, amp, x["F"], x["Z"], A0, Az0)
            du, off, A, Az = checkpoint(self._think, *args, use_reentrant=False) if grad else self._think(*args)
            if st is not None:
                st["A"][:, l], st["Az"][:, l] = A[:, -1], Az[:, -1]
            x["F"], x["Z"] = x["F"] + A, x["Z"] + Az
            if grad:
                x["du"][l], x["off"][l] = du, off
            else:                                    # one buffer for everybody: a layer picks its writers in one read
                if "D" not in x:
                    x["D"] = torch.empty(x["B"], T_, self.n, c.P_m, device=self.dev, dtype=dt)
                    x["O"] = torch.empty(x["B"], T_, self.n, device=self.dev, dtype=dt)
                x["D"][:, :, a:b], x["O"][:, :, a:b] = du, off
        if not self.pairs[l]:
            return u
        if grad:
            v = torch.cat([x["du"][r][:, :, k] for r, k in self.pairs[l]], 2)
            o = torch.cat([x["off"][r][:, :, k] for r, k in self.pairs[l]], 2)
            ids = torch.cat([self.span[r][0] + k for r, k in self.pairs[l]])
        else:
            ids = self.writers[l]
            v, o = x["D"].index_select(2, ids), x["O"].index_select(2, ids)
        ua = u[:, -1:] if x["last"] else u
        y = checkpoint(self._write, ua, v, o, ids, use_reentrant=False) if grad and v.requires_grad else self._write(ua, v, o, ids)
        if x.get("log") is not None:
            with torch.no_grad():
                onm, z = x["on"][:, -1:] if x["last"] else x["on"], torch.zeros(x["B"], T_, self.nmp, device=self.dev)
                g = z.index_add(2, self.mlp_w[ids], o.float()).clamp(max=1.)
                x["log"].append(torch.stack([(((y - ua).float().norm(dim=-1) / ua.float().norm(dim=-1)) * onm).sum(), (g.mean(-1) * onm).sum(), onm.sum().float()]))
        return torch.cat([u[:, :-1], y], 1) if x["last"] and u.shape[1] > 1 else y

    def _write(self, ua, v, o, ids):
        B, T_ = ua.shape[:2]
        W = torch.zeros(B, T_, self.H, device=self.dev, dtype=torch.float32).index_add(2, self.neurons[ids].flatten(), v.flatten(2).float())
        cap = (self.cfg.layer_cap / (W.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()).clamp(max=1.)
        g = torch.zeros(B, T_, self.nmp, device=self.dev, dtype=torch.float32).index_add(2, self.mlp_w[ids], o.float()).clamp(max=1.)
        nrm = ua.detach().float().norm(dim=-1, keepdim=True)
        return (ua.float() * (1 - g).repeat_interleave(self.cfg.P_m, -1) + W * cap * self.beta * nrm).to(ua.dtype)

    # ------------------------------------------------------------------ evolution (V6 rules, plus the bridge coordinates)
    @torch.no_grad()
    def reproduce(self, credit: torch.Tensor, g: torch.Generator) -> Dict[str, int]:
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
        mig, jump = rnd(k) < c.migrate_prob, rnd(k) < .2
        ri = lambda hi: torch.randint(0, hi, (k,), generator=g).to(dev)
        lim = dict(layer_r=self.last + 1, res_patch=self.nrp, mlp_patch=self.nmp, layer_w=self.last + 1, mlp_w=self.nmp)
        pick = ri(len(COORDS))
        same = (co["layer_w"] == co["layer_r"]) & (co["mlp_w"] == co["mlp_patch"])
        for i, a in enumerate(COORDS):
            step = torch.where(rnd(k) < .5, 1, -1)
            near = (co[a] + step).clamp(0, lim[a] - 1)
            co[a] = torch.where(mig & jump, ri(lim[a]), torch.where(mig & ~jump & (pick == i), near, co[a]))
        keep = same & ~(rnd(k) < .1)                                      # a local individual stays local, 1 in 10 opens a bridge
        co["layer_w"] = torch.where(keep, co["layer_r"], torch.maximum(co["layer_w"], co["layer_r"]))
        co["mlp_w"] = torch.where(keep, co["mlp_patch"], co["mlp_w"])
        for a in COORDS:
            getattr(self, a)[dst] = co[a]
        self.code = self.birth.clone()
        self.refresh()
        return dict(replaced=k, crossed=int(cross.sum()), new_species=int(spec.sum()), bridges=int((self.layer_w > self.layer_r).sum()))

    @classmethod
    @torch.no_grad()
    def recombine(cls, parents: Sequence[Tuple["ProceduralColony", torch.Tensor]], seed: int) -> "ProceduralColony":
        """Half of the child immigrates as is from the parents' elites; half crosses codes between two worlds."""
        a = parents[0][0]
        ch = cls(a.n, seed=seed, beta=a.beta, rho_mod=a.cfg.rho_mod, basis_seed=a.basis.seed, last_layer=a.last,
                 L=a.L, D=a.D, H=a.H, device=str(a.dev))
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
