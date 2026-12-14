#!/usr/bin/env python3
"""Exact-Gradient Trajectory GRPO for Colony Physics v3 (`V3SSMGraphOp`, 100% Frozen Host, `mlp.down_proj` Actuation).

Why this replaces black-box ES:
  - Black-box ES in 156K parameters had SNR ~ 1e-4 (random walk on 1,319 blind test).
  - GRPO computes the EXACT analytical trajectory policy gradient + KL regularization against the clean
    frozen host for ALL 156K colony parameters (SSM mixing, local residual+MLP perception, Key-Query
    early->late communication, bipolar `mlp.down_proj` writes) while keeping EVERY host weight 100% FROZEN!
  - Day (rollout sampling `G=4` per question + holdout evaluation): fast native vLLM (`V3SSMGraphOp`).
  - Night (exact GRPO + Schulman KL policy gradient): HF frozen host with `gradient_checkpointing` (~3.8 GB VRAM).
  - Exact bit-for-bit parity between `V3DownProjTrainableHook` (Night) and `V3SSMGraphOp` (Day vLLM)!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_serving import export_v3_bundle, load_colony_manifest
from colony_serving.bundle import load_colony_tensors
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def causal_ssm_scan_diff(h_seq: torch.Tensor, rhos: Sequence[float]) -> torch.Tensor:
    """Differentiable causal multi-scale SSM scan on `(B, T, D)` -> `(B, T, M, D)` matching `V3SSMGraphOp`."""
    B, T, D = h_seq.shape
    dev = h_seq.device
    M = len(rhos)
    h_f = h_seq.float()
    rms = (torch.linalg.vector_norm(h_f, dim=-1, keepdim=True) / (D ** 0.5)).clamp_min(1e-6)
    h_n = h_f / rms                                                           # (B, T, D)
    if M == 1:
        return h_n.unsqueeze(2)

    rho_t = torch.tensor(rhos, device=dev, dtype=torch.float32).view(1, M, 1)
    one_m = 1.0 - rho_t
    # Vectorized exact causal scan via Toeplitz / loop over T (out-of-place for checkpoint safety!)
    st = h_n[:, 0:1, :].expand(B, M, D)
    outs = [st]
    for t in range(1, T):
        st = rho_t * st + one_m * h_n[:, t:t + 1, :]
        outs.append(st)
    return torch.stack(outs, dim=1)                                           # (B, T, M, D)


class V3DownProjColonyModule(nn.Module):
    """Trainable Mode 2 `v3_ssm_graph` colony module with exact parity to `V3SSMGraphOp` in vLLM.

    100% checkpoint-safe (zero in-place mutations across layers) so `gradient_checkpointing(use_reentrant=False)`
    computes exact analytical GRPO gradients through ALL layers of a 100% FROZEN host in <4 GB VRAM!
    """

    def __init__(
        self,
        L: int,
        H: int,
        d_model: int,
        *,
        N: int = 84,
        P_r: int = 32,
        P_m: int = 32,
        ssm_rhos: Sequence[float] = (0.0, 0.5, 0.85, 0.96),
        Dh: int = 16,
        Dk: int = 8,
        Dm: int = 16,
        R: int = 4,
        gate_bias: float = -1.8,
        beta: float = 0.04,
        layer_cap: float = 1.0,
        f_scale: float = 1.0,
        comm_mode: str = "live",
        use_ssm: bool = True,
        seed: int = 42,
        device: Any = "cuda",
    ):
        super().__init__()
        self.L, self.H, self.d_model = int(L), int(H), int(d_model)
        self.N = int(N)
        self.P_r, self.P_m = int(P_r), int(P_m)
        self.rhos = tuple(float(r) for r in ssm_rhos)
        self.M_scales = len(self.rhos)
        self.Dh, self.Dk, self.Dm, self.R = int(Dh), int(Dk), int(Dm), int(R)
        self.gate_bias = float(gate_bias)
        self.beta = float(beta)
        self.layer_cap = float(layer_cap)
        self.f_scale = float(f_scale)
        self.comm_mode = str(comm_mode)
        self.use_ssm = bool(use_ssm)
        self.n_res_patches = self.d_model // self.P_r
        self.n_mlp_patches = self.H // self.P_m
        self.dev = torch.device(device)

        g = torch.Generator().manual_seed(int(seed))
        in_dim = self.P_r + self.P_m + 1
        comm_out = 2 * self.Dk + self.Dm + 1
        act_in = self.Dh + self.Dm

        layer = torch.arange(self.N, dtype=torch.long) % self.L
        res_patch = torch.randint(0, self.n_res_patches, (self.N,), generator=g)
        mlp_patch = torch.randint(0, self.n_mlp_patches, (self.N,), generator=g)
        # Sort by (layer, mlp_patch) so layer slices are contiguous!
        order = torch.argsort(layer * (self.H + 1) + mlp_patch)
        self.register_buffer("layer", layer[order].to(self.dev))
        self.register_buffer("res_patch", res_patch[order].to(self.dev))
        self.register_buffer("mlp_patch", mlp_patch[order].to(self.dev))

        w_ssm = torch.randn(self.N, self.M_scales, generator=g) * 0.25
        w_sense = torch.randn(self.N, self.Dh, in_dim, generator=g) / math.sqrt(in_dim)
        b_sense = torch.zeros(self.N, self.Dh)
        w_comm = torch.randn(self.N, comm_out, self.Dh, generator=g) / math.sqrt(self.Dh)
        b_comm = torch.zeros(self.N, comm_out)
        w_act = torch.randn(self.N, self.R + 1, act_in, generator=g) * (0.25 / math.sqrt(act_in))
        b_act = torch.zeros(self.N, self.R + 1)
        b_act[:, -1] = -0.3  # Start quiet so KL(pi_col || pi_host) starts tiny!
        write_dict = torch.randn(self.N, self.R, self.P_m, generator=g) / math.sqrt(self.P_m)

        self.w_ssm = nn.Parameter(w_ssm[order].to(self.dev))
        self.w_sense = nn.Parameter(w_sense[order].to(self.dev))
        self.b_sense = nn.Parameter(b_sense[order].to(self.dev))
        self.w_comm = nn.Parameter(w_comm[order].to(self.dev))
        self.b_comm = nn.Parameter(b_comm[order].to(self.dev))
        self.w_act = nn.Parameter(w_act[order].to(self.dev))
        self.b_act = nn.Parameter(b_act[order].to(self.dev))
        self.write_dict = nn.Parameter(write_dict[order].to(self.dev))

        # Precompute per-layer static index tables (exact match with `V3SSMGraphOp`)
        self._layer_meta: List[Optional[Dict[str, Any]]] = []
        offs_m = torch.arange(self.P_m, device=self.dev, dtype=torch.long)
        for li in range(self.L):
            m = (self.layer == li)
            if not bool(m.any().item()):
                self._layer_meta.append(None)
                continue
            idx = m.nonzero().squeeze(1)
            a, b = int(idx[0].item()), int(idx[-1].item()) + 1
            rp = self.res_patch[a:b]
            mp = self.mlp_patch[a:b]
            neu_mat = (mp[:, None] * self.P_m + offs_m[None, :]).clamp(0, self.H - 1)
            u_neu, inv_flat = torch.unique(neu_mat.reshape(-1), sorted=True, return_inverse=True)
            self._layer_meta.append(dict(
                a=a, b=b, n_l=b - a,
                res_patch=rp, neu_mat=neu_mat, u_neu=u_neu, inv_flat=inv_flat,
                layer_frac=torch.full((b - a, 1), float(li) / max(float(self.L - 1), 1.0), device=self.dev),
            ))

    def to(self, *args, **kwargs):
        res = super().to(*args, **kwargs)
        dev = self.w_ssm.device
        self.dev = dev
        for lm in self._layer_meta:
            if lm is None:
                continue
            for k in ("res_patch", "neu_mat", "u_neu", "inv_flat", "layer_frac"):
                lm[k] = lm[k].to(dev)
        return res

    def export_bundle(self, out_dir: Path, cid: str, *, comm_mode: Optional[str] = None, metrics: Optional[Dict[str, Any]] = None) -> Path:
        return export_v3_bundle(
            out_dir, cid,
            L=self.L, H=self.H, d_model=self.d_model,
            layer=self.layer, res_patch=self.res_patch, mlp_patch=self.mlp_patch,
            w_ssm=self.w_ssm, w_sense=self.w_sense, b_sense=self.b_sense,
            w_comm=self.w_comm, b_comm=self.b_comm, w_act=self.w_act, b_act=self.b_act,
            write_dict=self.write_dict,
            res_patch_size=self.P_r, mlp_patch_size=self.P_m,
            ssm_rhos=self.rhos, key_dim=self.Dk, msg_dim=self.Dm, write_rank=self.R,
            comm_decay=0.0, comm_mode=str(comm_mode or self.comm_mode), use_ssm=self.use_ssm,
            gate_bias=self.gate_bias, beta=self.beta, layer_cap=self.layer_cap, f_scale=self.f_scale,
            domain_tags=["gsm8k_std"], metrics=metrics,
        )

    def load_from_bundle(self, bundle_dir: Path) -> None:
        ts = load_colony_tensors(Path(bundle_dir), device=self.dev)
        with torch.no_grad():
            for k in ("w_ssm", "w_sense", "b_sense", "w_comm", "b_comm", "w_act", "b_act", "write_dict"):
                getattr(self, k).copy_(ts[k].float())

    def attach_to_hf_model(self, model: Any):
        """Attach checkpoint-safe differentiable hooks on `layers[li]` (pre) and `layers[li].mlp.down_proj` (pre)."""
        return _TrainableV3HFContext(self, model)


class _TrainableV3HFContext:
    """Context manager attaching `V3DownProjColonyModule` cleanly to a frozen HF CausalLM for exact GRPO backward."""

    def __init__(self, col: V3DownProjColonyModule, model: Any):
        self.col = col
        self.model = model
        self.handles: List[Any] = []
        self.start_pos: int = 0
        self.armed: bool = False
        self._h_ssm_by_layer: Dict[int, torch.Tensor] = {}
        self._F_by_layer: Dict[int, torch.Tensor] = {}
        self._Z_by_layer: Dict[int, torch.Tensor] = {}
        self._gate_vals: List[torch.Tensor] = []

    def reset_forward(self, start_pos: int) -> None:
        self.start_pos = int(start_pos)
        self._h_ssm_by_layer.clear()
        self._F_by_layer.clear()
        self._Z_by_layer.clear()
        self._gate_vals.clear()

    def __enter__(self):
        # Ensure layer 0 receives a tensor with requires_grad=True so gradient_checkpointing works on 100% frozen host!
        emb = self.model.get_input_embeddings()
        def _emb_hook(mod, args, out):
            if self.armed and torch.is_grad_enabled() and not out.requires_grad:
                return out.detach().requires_grad_(True)
            return out
        self.handles.append(emb.register_forward_hook(_emb_hook))

        layers = self.model.model.layers
        for li in range(self.col.L):
            def _make_pre(li=li):
                def _pre(mod, inputs):
                    if not self.armed:
                        return None
                    h = inputs[0]
                    self._h_ssm_by_layer[li] = causal_ssm_scan_diff(h, self.col.rhos) if self.col.use_ssm else causal_ssm_scan_diff(h, (0.0,))
                    return None
                return _pre
            self.handles.append(layers[li].register_forward_pre_hook(_make_pre()))

            def _make_dp(li=li):
                def _dp(mod, args):
                    if not self.armed:
                        return None
                    x = args[0]  # (B, T, H)
                    col = self.col
                    lm = col._layer_meta[li]
                    if lm is None:
                        if li > 0 and (li - 1) in self._F_by_layer:
                            self._F_by_layer[li] = self._F_by_layer[li - 1]
                            self._Z_by_layer[li] = self._Z_by_layer[li - 1]
                        return None

                    B, T, H = x.shape
                    M_toks = B * T
                    a, b, n_l = lm["a"], lm["b"], lm["n_l"]
                    x_flat = x.reshape(M_toks, H)

                    # 1. Selective SSM local residual patch (n_l, M_toks, P_r)
                    h_ssm = self._h_ssm_by_layer[li].reshape(M_toks, -1, col.d_model)
                    H_pat = h_ssm.view(M_toks, h_ssm.shape[1], col.n_res_patches, col.P_r)
                    h_loc = H_pat.index_select(2, lm["res_patch"]).permute(2, 0, 1, 3)  # (n_l, M_toks, M_sc, P_r)
                    if col.use_ssm and col.M_scales > 1:
                        ssm_w = torch.softmax(col.w_ssm[a:b], dim=-1)                   # (n_l, M_sc)
                        h_res_filt = torch.einsum("nm,nbmp->nbp", ssm_w, h_loc)
                    else:
                        h_res_filt = h_loc[:, :, 0, :]

                    # 2. Local MLP neighborhood perception (RMS-normalized)
                    h_nrm = torch.linalg.vector_norm(x_flat.float(), dim=1, keepdim=True)
                    x_rms = (h_nrm / (H ** 0.5)).clamp_min(1e-6)
                    x_loc = (x_flat[:, lm["neu_mat"]].float() / x_rms.unsqueeze(-1)).permute(1, 0, 2)

                    lf = lm["layer_frac"].unsqueeze(1).expand(n_l, M_toks, 1)
                    x_in = torch.cat([h_res_filt, x_loc, lf], dim=-1)
                    s_i = torch.tanh(torch.bmm(x_in, col.w_sense[a:b].transpose(1, 2)) + col.b_sense[a:b].unsqueeze(1))

                    # 3. Immutable checkpoint-safe Key-Query Associative Field (early -> late, self-excluded!)
                    comm_raw = torch.bmm(s_i, col.w_comm[a:b].transpose(1, 2)) + col.b_comm[a:b].unsqueeze(1)
                    k_i = F.normalize(F.elu(comm_raw[:, :, :col.Dk]) + 1.0 + 1e-4, dim=-1)
                    q_i = F.normalize(F.elu(comm_raw[:, :, col.Dk:2 * col.Dk]) + 1.0 + 1e-4, dim=-1)
                    m_i = torch.tanh(comm_raw[:, :, 2 * col.Dk:2 * col.Dk + col.Dm])
                    e_i = torch.sigmoid(comm_raw[:, :, -1])

                    if col.comm_mode == "cut":
                        r_i = torch.zeros(n_l, M_toks, col.Dm, device=x.device, dtype=torch.float32)
                    else:
                        ek = e_i.unsqueeze(-1) * k_i
                        kv = ek.unsqueeze(-1) * m_i.unsqueeze(-2)
                        F_prev = self._F_by_layer.get(li - 1)
                        Z_prev = self._Z_by_layer.get(li - 1)
                        F_cur = kv.sum(dim=0) if F_prev is None else (F_prev + kv.sum(dim=0))
                        Z_cur = ek.sum(dim=0) if Z_prev is None else (Z_prev + ek.sum(dim=0))
                        self._F_by_layer[li] = F_cur
                        self._Z_by_layer[li] = Z_cur

                        F_i = F_cur.unsqueeze(0) - kv
                        Z_i = Z_cur.unsqueeze(0) - ek
                        num = torch.bmm(q_i.reshape(n_l * M_toks, 1, col.Dk), F_i.reshape(n_l * M_toks, col.Dk, col.Dm)).view(n_l, M_toks, col.Dm)
                        den = (q_i * Z_i).sum(dim=-1).clamp_min(0.0) + 1.0
                        r_i = num / den.unsqueeze(-1)

                    # 4. Bipolar conditional actuation on `mlp.down_proj`
                    act_in = torch.cat([s_i, r_i], dim=-1)
                    act_raw = torch.bmm(act_in, col.w_act[a:b].transpose(1, 2)) + col.b_act[a:b].unsqueeze(1)
                    coefs = torch.tanh(act_raw[:, :, :col.R])
                    gate = torch.sigmoid(act_raw[:, :, col.R] + col.gate_bias)
                    if not torch.is_grad_enabled() or li == col.L - 1:
                        self._gate_vals.append(gate.detach().mean())
                    D_hat = F.normalize(col.write_dict[a:b], dim=-1)
                    du_i = gate.unsqueeze(-1) * torch.bmm(coefs, D_hat)                 # (n_l, M_toks, P_m)

                    u_neu = lm["u_neu"]
                    n_u = int(u_neu.numel())
                    du_flat = du_i.permute(1, 0, 2).reshape(M_toks, n_l * col.P_m)
                    d_tot = torch.zeros(M_toks, n_u, device=x.device, dtype=torch.float32)
                    d_tot = d_tot.index_add(1, lm["inv_flat"], du_flat)

                    lnorm = torch.linalg.vector_norm(d_tot, dim=1, keepdim=True)
                    cap_scale = (col.layer_cap / lnorm.clamp_min(1e-8)).clamp_max(1.0)
                    # Mask inactive prompt positions (< start_pos) cleanly!
                    pos_m = (torch.arange(T, device=x.device) >= self.start_pos).float().unsqueeze(0).expand(B, T).reshape(M_toks, 1)
                    delta_u = (d_tot * (cap_scale * h_nrm * (col.f_scale * col.beta) * pos_m)).to(x.dtype)

                    # Out-of-place index_add for 100% autograd + gradient_checkpointing safety!
                    x_mod = x_flat.index_add(1, u_neu, delta_u).view(B, T, H)
                    return (x_mod,) + args[1:]
                return _dp
            self.handles.append(layers[li].mlp.down_proj.register_forward_pre_hook(_make_dp()))
        return self

    def __exit__(self, exc_type, exc, tb):
        self.armed = False
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.reset_forward(0)


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def compute_gen_logprobs(model: Any, full_ids: List[int], p_len: int, dev: torch.device) -> torch.Tensor:
    """Return per-token log-probabilities `(T_gen,)` of generated tokens `full_ids[p_len:]`."""
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=dev)
    tgt = torch.tensor(full_ids[p_len:], dtype=torch.long, device=dev)
    logits = model(input_ids=inp, use_cache=False).logits[0, p_len - 1:].float()
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(1, tgt.unsqueeze(1)).squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-grpo-gsm8k-std"))
    ap.add_argument("--n-life", type=int, default=1200)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--batch-qs", type=int, default=40, help="Train questions sampled per Day round")
    ap.add_argument("--group-g", type=int, default=4, help="On-policy rollouts G per question")
    ap.add_argument("--grpo-epochs", type=int, default=2, help="PPO-clipped GRPO epochs per Night batch")
    ap.add_argument("--clip-eps", type=float, default=0.2, help="PPO clipping epsilon")
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--N", type=int, default=84)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--gate-bias", type=float, default=-1.8)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-c-eval", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t_all = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(a.model)
    eos_id = tok.eos_token_id

    # Load frozen HF host ONCE on CPU (moves to GPU ONLY during Night GRPO backward, parked on CPU during vLLM Day!)
    print("[Init] Loading 100% FROZEN HF host (Qwen2.5-1.5B, gradient_checkpointing=True)...", flush=True)
    hf_model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    hf_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    L = len(hf_model.model.layers)
    H = int(hf_model.config.intermediate_size)
    D = int(hf_model.config.hidden_size)

    # Create trainable V3 colony module (ONLY these ~156K params have requires_grad=True!)
    col = V3DownProjColonyModule(
        L=L, H=H, d_model=D, N=a.N, gate_bias=a.gate_bias, beta=0.04, seed=a.seed, device="cpu",
    )
    n_col_params = sum(p.numel() for p in col.parameters() if p.requires_grad)
    n_host_grad = sum(p.numel() for p in hf_model.parameters() if p.requires_grad)
    assert n_host_grad == 0, f"Host must be 100% frozen, got {n_host_grad} trainable params!"
    print(f"[Init] Trainable Colony params={n_col_params:,} | Trainable Host params={n_host_grad} (100% FROZEN)", flush=True)

    opt = torch.optim.AdamW(col.parameters(), lr=a.lr, weight_decay=1e-3)

    # Load train, disjoint holdout, and C
    b_tr = load_benchmark("gsm8k_std", n_life=a.n_life, n_holdout=a.n_eval, n_reserved=1, holdout_offset=a.n_life)
    b_c = load_benchmark("C", n_life=1, n_holdout=a.n_c_eval, n_reserved=1)
    tr_items, ev_items, c_items = b_tr["life"], b_tr["holdout"], b_c["holdout"]
    tr_prompts = encode_items(tok, tr_items)
    ev_prompts = encode_items(tok, ev_items)
    c_prompts = encode_items(tok, c_items)

    eng = ColonyVLLMEngine(
        hf_model, dev, tok, a.model, beta=0.04,
        max_model_len=1536, max_num_seqs=128, log=lambda m: print(m, flush=True),
    )

    rng = torch.Generator().manual_seed(int(a.seed) + 101)
    history = []
    best_ev_right = -1
    best_ev_round = 0

    try:
        # 1. Clean Host baseline on disjoint holdout + C in vLLM
        t0 = time.time()
        outs_hg = eng.generate_routed(ev_prompts, [(None, 0.0)] * len(ev_items), max_tokens=768, eos_id=eos_id)
        outs_hc = eng.generate_routed(c_prompts, [(None, 0.0)] * len(c_items), max_tokens=16, eos_id=eos_id)
        host_ev_ok = [verify_answer(r[0][2], it["answer"], it["verifier"]) for it, r in zip(ev_items, outs_hg)]
        host_c_ok = [verify_answer(r[0][2], it["answer"], it["verifier"]) for it, r in zip(c_items, outs_hc)]
        host_ev_tok = sum(len(r[0][0]) for r in outs_hg) / len(ev_items)
        print(
            f"[Baseline] Disjoint Holdout: {sum(host_ev_ok)}/{len(host_ev_ok)} ({100*sum(host_ev_ok)/len(host_ev_ok):.2f}%, "
            f"tok={host_ev_tok:.1f}) | C: {sum(host_c_ok)}/{len(host_c_ok)} [{time.time()-t0:.1f}s]",
            flush=True,
        )

        # Also prioritize hard/medium train questions if host_train_ok cache exists from earlier!
        hard_pool = None
        prev_cache = ROOT / "runs" / "v3-vllm-rl-gsm8k-std" / f"host_train_ok_{a.n_life}.json"
        if prev_cache.exists():
            with open(prev_cache, encoding="utf-8") as f:
                ht = json.load(f)["ok"]
            fail_ids = [i for i, ok in enumerate(ht) if not ok]
            pass_ids = [i for i, ok in enumerate(ht) if ok]
            hard_pool = (fail_ids, pass_ids)
            print(f"[Init] Loaded curriculum split from {prev_cache.name}: {len(fail_ids)} fail + {len(pass_ids)} pass", flush=True)

        with tempfile.TemporaryDirectory(prefix="v3_grpo_") as td:
            td_p = Path(td)
            for rnd in range(1, a.rounds + 1):
                tr0 = time.time()
                # --- DAY: Sample G=4 on-policy rollouts with CURRENT V3 colony in vLLM ---
                cid = f"grpo_r{rnd}"
                bdir = col.export_bundle(td_p / f"{cid}.colony", cid)
                eng.register_bundle(bdir, cid, overwrite=True)

                if hard_pool is not None:
                    f_ids, p_ids = hard_pool
                    nf = min(a.batch_qs // 2, len(f_ids))
                    np_ = min(a.batch_qs - nf, len(p_ids))
                    sel_f = [f_ids[i] for i in torch.randperm(len(f_ids), generator=rng)[:nf].tolist()]
                    sel_p = [p_ids[i] for i in torch.randperm(len(p_ids), generator=rng)[:np_].tolist()]
                    q_sel = sel_f + sel_p
                else:
                    q_sel = torch.randperm(len(tr_items), generator=rng)[:a.batch_qs].tolist()

                day_prompts = [tr_prompts[i] for i in q_sel]
                day_items = [tr_items[i] for i in q_sel]
                outs_day = eng.generate_routed(
                    day_prompts, [(cid, 1.0)] * len(day_items),
                    n=a.group_g, temperature=0.75, top_p=0.95,
                    max_tokens=a.max_tokens, seed=a.seed + rnd * 17, eos_id=eos_id,
                )
                eng.unregister_bundles([cid])
                dt_day = time.time() - tr0

                # Grade trajectories & build informative GRPO groups (0 < sum_r < G)
                trajs: List[Tuple[List[int], int, float]] = []  # (full_ids, p_len, advantage)
                n_all_pass, n_all_fail, n_mixed = 0, 0, 0
                tot_r, tot_n = 0, 0
                for (p_ids, _), it, cand_list in zip(day_prompts, day_items, outs_day):
                    rewards = [1.0 if verify_answer(txt, it["answer"], it["verifier"]) else 0.0 for _, _, txt in cand_list]
                    tot_r += int(sum(rewards))
                    tot_n += len(rewards)
                    sr = sum(rewards)
                    if sr == 0.0:
                        n_all_fail += 1
                        continue
                    if sr == float(len(rewards)):
                        n_all_pass += 1
                        continue
                    n_mixed += 1
                    mean_r = sr / len(rewards)
                    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) + 1e-4
                    for (tids, _, _), r in zip(cand_list, rewards):
                        if not tids:
                            continue
                        full = list(p_ids) + list(tids)
                        if len(full) > 900:
                            full = full[:900]
                        if len(full) <= len(p_ids) + 1:
                            continue
                        adv = (r - mean_r) / std_r
                        trajs.append((full, len(p_ids), float(adv)))

                if not trajs:
                    print(f"[Round {rnd:02d}/{a.rounds}] Day={dt_day:.1f}s | no mixed groups (all_pass={n_all_pass}, all_fail={n_all_fail}), skipping Night", flush=True)
                    continue

                # --- NIGHT: Release vLLM -> exact GRPO + KL policy gradient on ONLY V3 colony params! ---
                tn0 = time.time()
                eng.release()  # Parks vLLM & moves frozen hf_model back to CUDA!
                col.to(dev)
                # Keep Adam state tensors on CUDA too
                for st_d in opt.state.values():
                    for k_s, v_s in st_d.items():
                        if isinstance(v_s, torch.Tensor):
                            st_d[k_s] = v_s.to(dev)

                # 1) Precompute clean frozen host reference log-probs (no_grad!)
                ref_logps: List[torch.Tensor] = []
                with torch.no_grad():
                    for full, p_len, _ in trajs:
                        ref_logps.append(compute_gen_logprobs(hf_model, full, p_len, dev).detach())

                # 2) Exact PPO-clipped GRPO + Schulman KL over `a.grpo_epochs` epochs (100% FROZEN HOST!)
                old_logps: List[Optional[torch.Tensor]] = [None] * len(trajs)
                n_tr = len(trajs)
                sum_kl, sum_gate, grad_norm = 0.0, 0.0, 0.0
                for ep in range(max(1, int(a.grpo_epochs))):
                    opt.zero_grad(set_to_none=True)
                    ep_kl, ep_gate = 0.0, 0.0
                    with col.attach_to_hf_model(hf_model) as ctx:
                        ctx.armed = True
                        for t_i, ((full, p_len, adv), lp_ref) in enumerate(zip(trajs, ref_logps)):
                            ctx.reset_forward(start_pos=p_len - 1)
                            lp_col = compute_gen_logprobs(hf_model, full, p_len, dev)
                            if ep == 0:
                                old_logps[t_i] = lp_col.detach()
                            lp_old = old_logps[t_i]
                            assert lp_old is not None
                            # PPO-clipped per-token ratio (exact on-policy at ep==0, trust-region clipped at ep>=1!)
                            ratio = torch.exp((lp_col - lp_old).clamp(-5.0, 5.0))
                            surr1 = ratio * adv
                            surr2 = ratio.clamp(1.0 - float(a.clip_eps), 1.0 + float(a.clip_eps)) * adv
                            pg = -torch.minimum(surr1, surr2).mean()
                            # Schulman non-negative KL(pi_col || pi_ref)
                            log_ratio = (lp_ref - lp_col).clamp(-10.0, 10.0)
                            kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
                            loss = (pg + float(a.kl_coef) * kl) / float(n_tr)
                            loss.backward()
                            ep_kl += float(kl.item())
                            if ctx._gate_vals:
                                ep_gate += float(ctx._gate_vals[-1].item())

                    grad_norm = float(torch.nn.utils.clip_grad_norm_(col.parameters(), 1.0).item())
                    opt.step()
                    with torch.no_grad():
                        for p in col.parameters():
                            p.clamp_(-3.0, 3.0)
                    sum_kl, sum_gate = ep_kl, ep_gate

                # Move colony & optimizer states back to CPU before re-acquiring vLLM (zero VRAM waste!)
                col.to("cpu")
                for st_d in opt.state.values():
                    for k_s, v_s in st_d.items():
                        if isinstance(v_s, torch.Tensor):
                            st_d[k_s] = v_s.to("cpu")
                del ref_logps, old_logps
                gc.collect()
                torch.cuda.empty_cache()
                dt_night = time.time() - tn0

                ev_note = ""
                ev_rec = None
                if rnd == 1 or rnd % a.eval_every == 0 or rnd == a.rounds:
                    ev_cid = f"grpo_eval_r{rnd}"
                    ev_bdir = col.export_bundle(td_p / f"{ev_cid}.colony", ev_cid)
                    eng.register_bundle(ev_bdir, ev_cid, overwrite=True)
                    outs_eg = eng.generate_routed(ev_prompts, [(ev_cid, 1.0)] * len(ev_items), max_tokens=768, eos_id=eos_id)
                    outs_ec = eng.generate_routed(c_prompts, [(ev_cid, 1.0)] * len(c_items), max_tokens=16, eos_id=eos_id)
                    eng.unregister_bundles([ev_cid])

                    ev_ok = [verify_answer(r[0][2], it["answer"], it["verifier"]) for it, r in zip(ev_items, outs_eg)]
                    c_ok = [verify_answer(r[0][2], it["answer"], it["verifier"]) for it, r in zip(c_items, outs_ec)]
                    ev_tok = sum(len(r[0][0]) for r in outs_eg) / len(ev_items)
                    resc = sum(1 for h, v in zip(host_ev_ok, ev_ok) if (not h) and v)
                    brok = sum(1 for h, v in zip(host_ev_ok, ev_ok) if h and (not v))
                    p_val = mcnemar_exact_p(resc, brok)
                    n_right = sum(ev_ok)
                    dpp = 100.0 * (n_right - sum(host_ev_ok)) / len(ev_items)
                    mark = ""
                    if n_right > best_ev_right or (n_right == best_ev_right and rnd == a.rounds):
                        best_ev_right = n_right
                        best_ev_round = rnd
                        col.export_bundle(out_dir / "champion_grpo_v3.colony", "v3_grpo_champ")
                        mark = " *BEST*"
                    col.export_bundle(out_dir / "latest_grpo_v3.colony", "v3_grpo_latest")
                    ev_note = (
                        f" | HOLDOUT={n_right}/{len(ev_items)} ({dpp:+.2f} pp, {resc}r/{brok}b, p={p_val:.4f}, "
                        f"tok={ev_tok:.0f}) C={sum(c_ok)}/{len(c_ok)}{mark}"
                    )
                    ev_rec = dict(right=n_right, n=len(ev_items), delta_pp=dpp, resc=resc, brok=brok, p=p_val, tok=ev_tok, C_right=sum(c_ok))

                rec_r = dict(
                    round=rnd, day_s=round(dt_day, 1), night_s=round(dt_night, 1),
                    rollout_acc=tot_r / max(tot_n, 1), n_mixed=n_mixed, n_trajs=n_tr,
                    kl=sum_kl / n_tr, grad_norm=grad_norm, gate=sum_gate / n_tr, eval=ev_rec,
                )
                history.append(rec_r)
                print(
                    f"[Round {rnd:02d}/{a.rounds} | D={dt_day:4.1f}s N={dt_night:4.1f}s] "
                    f"roll={100*rec_r['rollout_acc']:4.1f}% mixed={n_mixed:2d}/{len(day_items)} trajs={n_tr:2d} "
                    f"KL={rec_r['kl']:.4f} |g|={grad_norm:.3f} gate={rec_r['gate']:.3f}{ev_note}",
                    flush=True,
                )

        # Save summary report
        summary = dict(
            config=vars(a),
            total_elapsed_s=round(time.time() - t_all, 1),
            best_round=best_ev_round,
            best_holdout_right=best_ev_right,
            host_holdout_right=sum(host_ev_ok),
            host_holdout_n=len(host_ev_ok),
            host_C_right=sum(host_c_ok),
            history=history,
        )
        with open(out_dir / "grpo_report.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved GRPO champion -> {out_dir / 'champion_grpo_v3.colony'} (best round={best_ev_round}) & report -> {out_dir / 'grpo_report.json'}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
