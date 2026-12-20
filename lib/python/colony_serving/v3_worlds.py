"""Many V3 worlds in ONE operator: the waking side of an evolution that ran on the surrogate.

`V3SSMGraphOp` serves one colony per operator, so a batch that mixes W worlds pays W times the Python hooks and kernel
launches of every layer. Worlds grown by the same `EvoDevoDeveloper` share the body plan (layer, residual patch and MLP
patch of every individual) and differ only in weights: here each request carries its world index and the weights are
gathered per row, so W worlds cost the same launches as one.

Same physics as `V3SSMGraphOp` (tests/test_v3_worlds.py checks parity), computed differently:
  - SSM state: closed form over each request's span, instead of one Python iteration per prompt token and layer;
  - only the residual patches that some individual reads are kept, instead of all `d_model` channels;
  - the colony writes on the last token of each span only. The eager operator also writes on earlier tokens when
    `start` precedes the end of the prompt, so requests must use `start = len(prompt) - 1` (checked in `generate_worlds`).

The world travels in the request uid (`...|w<j>n<i>`); nothing in the plugin or the registry changes.
"""
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .runtime import ColonyRuntimeOp

ARCH = "v3_ssm_graph_worlds"
_WORLD_RE = re.compile(r"\|w(\d+)n")


class V3WorldsOp(ColonyRuntimeOp):
    arch = ARCH

    def __init__(self, manifest: Dict[str, Any], tensors: Dict[str, torch.Tensor], device, tp_rank: int = 0, tp_size: int = 1):
        super().__init__(manifest, tensors, device=device, tp_rank=tp_rank, tp_size=tp_size)
        if tp_size != 1:
            raise NotImplementedError("V3WorldsOp: single GPU only")
        self.rhos = torch.tensor(manifest["ssm_rhos"], dtype=torch.float32)
        self.M, self.P_r, self.P_m = len(self.rhos), int(manifest["res_patch_size"]), int(manifest["mlp_patch_size"])
        self.Dk, self.Dm, self.R = int(manifest["key_dim"]), int(manifest["msg_dim"]), int(manifest["write_rank"])
        self.comm_decay, self.gate_bias = float(manifest["comm_decay"]), float(manifest["gate_bias"])
        self.beta, self.layer_cap = float(manifest["beta"]), float(manifest.get("layer_cap", 1.0))
        self.n_worlds = int(tensors["w_sense"].shape[0])
        dev = self.device
        lay = tensors["layer"].cpu()
        T = {k: tensors[k].to(dev, torch.float32) for k in ("w_ssm", "w_sense", "b_sense", "w_comm", "b_comm", "w_act", "b_act", "write_dict")}
        T["w_ssm"], T["write_dict"] = torch.softmax(T["w_ssm"], -1), F.normalize(T["write_dict"], dim=-1)
        self.by_layer: List[Optional[Dict[str, Any]]] = []
        for li in range(self.L):
            ix = (lay == li).nonzero().flatten()
            if not len(ix):
                self.by_layer.append(None)
                continue
            exp = lambda p, P: (p[ix].to(dev)[:, None] * P + torch.arange(P, device=dev)[None]).reshape(-1)
            neu = exp(tensors["mlp_patch"], self.P_m)
            u_neu, inv = torch.unique(neu, sorted=True, return_inverse=True)
            self.by_layer.append(dict(n=len(ix), res=exp(tensors["res_patch"], self.P_r), neu=neu, u_neu=u_neu, inv=inv,
                                      same=bool(len(u_neu) == len(neu) and torch.equal(u_neu, neu)), lf=float(li) / max(self.L - 1, 1),
                                      **{k: v[:, ix.to(dev)].contiguous() for k, v in T.items()}))
        self._cap = 0
        self._free: List[int] = []
        self._S: List[Optional[torch.Tensor]] = [None] * self.L
        self._F = torch.zeros(0, self.Dk, self.Dm, device=dev)
        self._Z = torch.zeros(0, self.Dk, device=dev)
        self._grow(256)

    def _grow(self, cap: int) -> None:
        ext = lambda t, shape: torch.cat([t, torch.zeros(cap - self._cap, *shape, device=self.device)]) if t is not None else \
            torch.zeros(cap, *shape, device=self.device)
        with torch.inference_mode(False), torch.no_grad():
            for li, sp in enumerate(self.by_layer):
                if sp is not None:
                    self._S[li] = ext(self._S[li], (self.M, sp["n"] * self.P_r))
            self._F, self._Z = ext(self._F, (self.Dk, self.Dm)), ext(self._Z, (self.Dk,))
        self._free.extend(range(cap - 1, self._cap - 1, -1))
        self._cap = cap

    def init_request_state(self) -> Dict[str, Any]:
        if not self._free:
            self._grow(self._cap * 2)
        return dict(slot=self._free.pop(), fresh=True, world=None)

    def free_request_state(self, st: Dict[str, Any]) -> None:
        sl = st.pop("slot", None)
        if sl is not None:
            self._free.append(int(sl))

    def begin_step(self, n_tokens, *, group=None, meta=None, req_states=None) -> Dict[str, Any]:
        idx = group.tok_indices_cpu if group is not None else range(n_tokens)
        rids = meta.token_req_ids
        spans: List[List[Any]] = []  # [rid, first, last]
        for loc, i in enumerate(idx):
            if spans and spans[-1][0] == rids[i]:
                spans[-1][2] = loc
            else:
                spans.append([rids[i], loc, loc])
        slot, world, fresh = [], [], []
        for rid, _, _ in spans:
            st = req_states[rid]
            if st.get("slot") is None:
                st.update(self.init_request_state())
            if st["world"] is None:
                m = _WORLD_RE.search(rid)
                st["world"] = int(m.group(1)) if m else 0
                if st["world"] >= self.n_worlds:
                    raise ValueError(f"request {rid!r}: world {st['world']} of {self.n_worlds}")
            slot.append(st["slot"]); world.append(st["world"]); fresh.append(st["fresh"])
            st["fresh"] = False
        S, dev = len(spans), self.device
        a, b = torch.tensor([s[1] for s in spans]), torch.tensor([s[2] for s in spans])
        ln, fr = b - a + 1, torch.tensor(fresh)
        span_of = torch.repeat_interleave(torch.arange(S), ln)
        age = (b[span_of] - torch.arange(n_tokens)).float()
        pw = self.rhos[None] ** age[:, None]                                   # (tokens, M); 0 ** 0 = 1
        w = (1 - self.rhos)[None] * pw
        first = a[fr]
        w[first] = pw[first]                                                   # S(0) = h(0) on a fresh request
        keep = (self.rhos[None] ** ln[:, None].float()) * (~fr)[:, None]
        single = bool((ln == 1).all())
        last = b.to(dev)
        sl = torch.tensor(slot, device=dev)
        one = (ln == 1).float().to(dev)                                        # eager op: the field enters on a span's first token
        ti = group.tok_indices if group is not None and not group.is_full_batch else None
        fs, act = (meta.token_f_scales, meta.token_active) if ti is None else (meta.token_f_scales[ti], meta.token_active[ti])
        scale = (fs * act.float())[last] * self.beta
        return dict(n=n_tokens, single=single, last=last, slot=sl, world=torch.tensor(world, device=dev), span_of=span_of.to(dev),
                    w=w.to(dev), keep=keep.to(dev)[:, :, None], scale=scale[:, None],
                    F=self._F[sl] * one[:, None, None], Z=self._Z[sl] * one[:, None], h=None)

    def on_layer_pre(self, layer_i: int, h: torch.Tensor, s: Dict[str, Any]) -> None:
        sp = self.by_layer[layer_i]
        if sp is None:
            return
        rms = (torch.linalg.vector_norm(h, dim=-1, keepdim=True, dtype=torch.float32) / h.shape[-1] ** 0.5).clamp_min(1e-6)
        x = s["w"][:, :, None] * (h.index_select(1, sp["res"]).float() / rms)[:, None]
        st = self._S[layer_i].index_select(0, s["slot"]) * s["keep"]
        st = st + x if s["single"] else st.index_add(0, s["span_of"], x)
        self._S[layer_i].index_copy_(0, s["slot"], st)
        s["h"] = st

    def on_mlp_down_proj_pre(self, layer_i, x_sub, tok_indices, meta, s, req_states) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        sp = self.by_layer[layer_i]
        out = None
        if sp is not None and x_sub.shape[0]:
            g, n = s["world"], sp["n"]
            x = x_sub if s["single"] else x_sub.index_select(0, s["last"])
            B = x.shape[0]
            nrm = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32)
            x_loc = (x.index_select(1, sp["neu"]).float() / (nrm / self.H ** 0.5).clamp_min(1e-6)).view(B, n, self.P_m)
            h = torch.einsum("bnm,bmnp->bnp", sp["w_ssm"][g], s["h"].view(B, self.M, n, self.P_r))
            xi = torch.cat([h, x_loc, x_loc.new_full((B, n, 1), sp["lf"])], -1)
            z = torch.tanh(torch.einsum("bndi,bni->bnd", sp["w_sense"][g], xi) + sp["b_sense"][g])
            c = torch.einsum("bncd,bnd->bnc", sp["w_comm"][g], z) + sp["b_comm"][g]
            kq = F.normalize((F.elu(c[..., :2 * self.Dk]) + 1.0 + 1e-4).view(B, n, 2, self.Dk), dim=-1)
            k, q = kq[:, :, 0], kq[:, :, 1]
            ek = torch.sigmoid(c[..., -1:]) * k
            kv = ek[..., None] * torch.tanh(c[..., 2 * self.Dk:2 * self.Dk + self.Dm])[:, :, None]
            s["F"] = s["F"] + kv.sum(1)
            s["Z"] = s["Z"] + ek.sum(1)
            num = torch.einsum("bnk,bnkm->bnm", q, s["F"][:, None] - kv)
            den = (q * (s["Z"][:, None] - ek)).sum(-1, keepdim=True).clamp_min(0.0) + 1.0
            a = torch.einsum("bnoi,bni->bno", sp["w_act"][g], torch.cat([z, num / den], -1)) + sp["b_act"][g]
            du = torch.sigmoid(a[..., self.R:] + self.gate_bias) * torch.einsum("bnr,bnrp->bnp", torch.tanh(a[..., :self.R]), sp["write_dict"][g])
            d = du.reshape(B, -1)
            if not sp["same"]:
                d = d.new_zeros(B, len(sp["u_neu"])).index_add_(1, sp["inv"], d)
            cap = (self.layer_cap / torch.linalg.vector_norm(d, dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1.0)
            d = (d * (cap * nrm * s["scale"])).to(x_sub.dtype)
            if not s["single"]:
                d = d.new_zeros(x_sub.shape[0], d.shape[1]).index_copy_(0, s["last"], d)
            out = (sp["u_neu"], d)
        if layer_i == self.L - 1 and self.comm_decay > 0:
            self._F.index_copy_(0, s["slot"], s["F"] * self.comm_decay)
            self._Z.index_copy_(0, s["slot"], s["Z"] * self.comm_decay)
        return out


def worlds_payload(dev_map, thetas: torch.Tensor, *, comm_decay: float, gate_bias: float, beta: float) -> Dict[str, Any]:
    """Phenotypes `(W, N, ...)` of W genomes plus the manifest, ready for `register_worlds`."""
    c = dev_map.cfg
    t = {k: v.detach().cpu() for k, v in dev_map.develop_batch(thetas.float()).items()}
    t.update(layer=dev_map.layer.cpu(), res_patch=dev_map.res_patch.cpu(), mlp_patch=dev_map.mlp_patch.cpu())
    m = dict(arch=ARCH, colony_id="worlds", L=c.L, H=c.H, d_model=c.D, ssm_rhos=[0.0, 0.5, 0.85, 0.96], res_patch_size=c.P_r, mlp_patch_size=c.P_m,
             key_dim=c.Dk, msg_dim=c.Dm, write_rank=c.R, comm_decay=comm_decay, gate_bias=gate_bias, beta=beta, layer_cap=1.0)
    return dict(manifest=m, tensors=t)


def _rpc_register_worlds(worker, cid: str, path: str) -> int:
    from .registry import _RegisteredColony
    from .vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    if reg is None:
        raise RuntimeError("colony_serving registry not initialised in the vLLM worker")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    man = dict(payload["manifest"], colony_id=cid)
    with torch.inference_mode(False), torch.no_grad():
        op = V3WorldsOp(man, payload["tensors"], device=reg.device)
    with reg._lock:
        reg._registered[cid] = _RegisteredColony(colony_id=cid, bundle_dir=Path("."), manifest=man, cpu_tensors={})
        reg._gpu_lru[cid] = op
    return op.n_worlds


def register_worlds(eng, payload: Dict[str, Any], cid: str = "worlds") -> int:
    """Register (or replace) the population in a running `ColonyVLLMEngine`; no request may be in flight."""
    eng.acquire()
    path = Path(eng._tmp.name) / f"{cid}.pt"  # through a file: the RPC encoder does not keep nested tensors
    torch.save(payload, path)
    return eng.llm.collective_rpc(_rpc_register_worlds, args=(cid, str(path)))[0]


def generate_worlds(eng, prompts: Sequence[Sequence[int]], worlds: Sequence[Optional[int]], *, temperature: float = 0.0, top_p: float = 1.0,
                    max_tokens=512, seed: int = 0, eos_id: Optional[int] = None, dose: float = 1.0, cid: str = "worlds"):
    """One sample per prompt, each from its own world (`None` = clean host). Returns `[(token_ids, finished, text)]`."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .vllm_plugin import encode_colony_request_id
    mt = list(max_tokens) if isinstance(max_tokens, (list, tuple)) else [int(max_tokens)] * len(prompts)
    core, greedy = eng.llm.llm_engine, temperature == 0.0
    eng._n += 1
    pos, res = {}, [None] * len(prompts)
    for i, (ids, w) in enumerate(zip(prompts, worlds)):
        rid = encode_colony_request_id(None if w is None else cid, 0.0 if w is None else dose, len(ids) - 1, f"w{0 if w is None else int(w)}n{eng._n}_{i}")
        pos[rid] = i
        core.add_request(rid, {"prompt_token_ids": list(ids)}, SamplingParams(
            temperature=float(temperature), top_p=1.0 if greedy else float(top_p), top_k=-1 if greedy else eng.top_k, max_tokens=int(mt[i]),
            stop_token_ids=None if eos_id is None else [int(eos_id)], seed=None if greedy else int(seed) * 1000003 + i,
            output_kind=RequestOutputKind.FINAL_ONLY))
    while core.has_unfinished_requests():
        for o in core.step():
            if o.finished:
                c = o.outputs[0]
                t, hit = list(c.token_ids), c.finish_reason == "stop"
                if eos_id is not None:
                    t = t[:t.index(eos_id) + 1] if eos_id in t else t + [int(eos_id)] if hit else t
                eng.stats["tokens"] += len(t)
                res[pos[o.request_id]] = (t, hit, eng.tok.decode(t, skip_special_tokens=True))
    return res
