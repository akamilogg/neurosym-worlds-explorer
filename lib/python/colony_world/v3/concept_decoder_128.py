"""Concept-block decoder that reads exactly what the dream surrogate writes (128-d concepts by default).

Same two-layer body as `ConceptBlockMTPDecoder` (frozen host `embed_tokens` and `lm_head`, 8-token blocks, causal and
parallel modes). Differences, see SPEC-SUENO-GENERATIVO-CONCEPTOS.md sections 3.2 and 12:
  - the concept input size is a parameter (128 for the dream interface, 1536 only as a ceiling);
  - before the first block the "previous concept" is the question summary p;
  - optional memory: the last `ctx_len` written tokens instead of only the last one;
  - reduced output vocabulary (rows of the frozen `lm_head`);
  - all paths of a question share one prompt memory, and decoding is fully batched.
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .concept_mtp_decoder import ConceptBlockMTPDecoder, ConceptMTPConfig, _RMSNorm

K = 8


class ConceptDecoder128(ConceptBlockMTPDecoder):
    def __init__(self, vocab_ids: torch.Tensor, *, d_concept: int = 128, d_prompt_summary: int = 128, ctx_len: int = 1,
                 eos_id: int = 151645, cfg: Optional[ConceptMTPConfig] = None):
        super().__init__(cfg)
        dd = self.cfg.d_dec
        self.d_concept, self.ctx_len, self.eos_id = d_concept, ctx_len, eos_id
        self.concept_proj = nn.Sequential(_RMSNorm(d_concept), nn.Linear(d_concept, dd))
        self.summary_proj = nn.Sequential(_RMSNorm(d_prompt_summary), nn.Linear(d_prompt_summary, dd))
        if ctx_len > 1:
            self.pos_ctx = nn.Parameter(torch.randn(1, ctx_len - 1, dd) * 0.02)
        self.register_buffer("vocab_ids", vocab_ids.long())
        self.embed: Optional[torch.Tensor] = None       # full frozen embed_tokens (tied to lm_head in the host)
        self.head: Optional[torch.Tensor] = None        # rows of the frozen lm_head for `vocab_ids`

    def attach_host(self, embed: torch.Tensor, lm_head: torch.Tensor) -> "ConceptDecoder128":
        dev = self.out_norm.weight.device
        self.embed = embed.to(dev, torch.bfloat16)
        self.head = lm_head[self.vocab_ids.to(lm_head.device)].to(dev, torch.bfloat16)
        return self

    # ------------------------------------------------------------------ body
    def _body(self, x: torch.Tensor, mem: torch.Tensor, mem_pad: torch.Tensor, causal: bool,
              pad: Optional[torch.Tensor]) -> torch.Tensor:
        """x (Q*R, S, d) with R rows per question; mem (Q, P, d). Cross-attention runs once per question."""
        N, S, d = x.shape
        Q = mem.shape[0]
        mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), 1) if causal else None
        for blk in self.blocks:
            q = blk.n1(x)
            x = x + blk.self_attn(q, q, q, attn_mask=mask, key_padding_mask=pad, need_weights=False)[0]
            q = blk.n2(x).reshape(Q, -1, d)
            x = x + blk.cross_attn(q, mem, mem, key_padding_mask=mem_pad, need_weights=False)[0].reshape(N, S, d)
            x = x + blk.ff(blk.n3(x))
        return x

    def _head_in(self, c_prev: torch.Tensor, c_cur: torch.Tensor, ctx: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Projected [c_prev, c_cur, older context tokens]. `c_prev` is already projected. ctx (N, ctx_len), -1 = none."""
        parts = [c_prev[:, None] + self.role_c_prev + self.pos_causal[:, :1],
                 (self.concept_proj(c_cur)[:, None] + self.role_c_cur) + self.pos_causal[:, 1:2]]
        pad = None
        if self.ctx_len > 1:
            old = ctx[:, :-1]
            parts.append(self.tok_proj(F.embedding(old.clamp_min(0), self.embed).float()) + self.pos_ctx)
            pad = torch.cat([torch.zeros(len(old), 2, dtype=torch.bool, device=old.device), old < 0], 1)
        return torch.cat(parts, 1), pad

    def causal(self, mem, mem_pad, c_prev, c_cur, ctx, toks_in) -> torch.Tensor:
        """toks_in (N, S): last written token followed by the block's tokens so far -> hidden for the next S tokens."""
        S = toks_in.shape[1]
        x, pad = self._head_in(c_prev, c_cur, ctx)
        n0 = x.shape[1]
        te = self.tok_proj(F.embedding(toks_in, self.embed).float()) + self.pos_causal[:, 2:2 + S]
        if pad is not None:
            pad = F.pad(pad, (0, S), value=False)
        x = self._body(torch.cat([x, te], 1), mem, mem_pad, True, pad)
        return self.to_host(self.out_norm(x[:, n0:]))

    def parallel(self, mem, mem_pad, c_prev, c_cur, ctx) -> torch.Tensor:
        x, pad = self._head_in(c_prev, c_cur, ctx)
        pe = self.tok_proj(F.embedding(ctx[:, -1:], self.embed).float()) + self.pos_causal[:, 2:3]
        n0 = x.shape[1] + 1
        if pad is not None:
            pad = F.pad(pad, (0, 1 + K), value=False)
        x = self._body(torch.cat([x, pe, self.mtp_slot_queries.expand(len(x), -1, -1)], 1), mem, mem_pad, False, pad)
        return self.to_host(self.out_norm(x[:, n0:]))

    def memory(self, h_prompts: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.out_norm.weight.device
        n = max(len(h) for h in h_prompts)
        hp = torch.zeros(len(h_prompts), n, self.cfg.d_host, device=dev)
        pad = torch.ones(len(h_prompts), n, dtype=torch.bool, device=dev)
        for i, h in enumerate(h_prompts):
            hp[i, :len(h)] = h.to(dev).float()
            pad[i, :len(h)] = False
        return self.encode_prompt(hp), pad

    # ------------------------------------------------------------------ writing
    @torch.no_grad()
    def decode(self, h_prompts: Sequence[torch.Tensor], z: torch.Tensor, p: torch.Tensor, prompt_last: Sequence[int],
               *, mode: str = "causal", n_blocks: Optional[torch.Tensor] = None) -> torch.Tensor:
        """z (Q, R, T, d_concept), p (Q, 128) -> tokens (Q, R, T*8). Greedy; everything after eos is eos.

        `n_blocks` (Q,): only for transcription tests, where the concept sequence of each question has its own length.
        A row whose concepts run out without an eos is left unfinished (see `ended`).
        """
        self.eval()
        Q, R, T, _ = z.shape
        N, dev = Q * R, z.device
        out = torch.full((N, T * K), self.eos_id, dtype=torch.long, device=dev)
        done = torch.zeros(N, dtype=torch.bool, device=dev)
        limit = None if n_blocks is None else n_blocks.to(dev).repeat_interleave(R)
        self.ended = torch.zeros(N, dtype=torch.bool, device=dev)
        ctx = torch.full((N, self.ctx_len), -1, dtype=torch.long, device=dev)
        ctx[:, -1] = torch.tensor(list(prompt_last), device=dev).repeat_interleave(R)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):      # plain FP32 on CPU
            mem, mem_pad = self.memory(h_prompts)
            prev = self.summary_proj(p).repeat_interleave(R, 0)
            for t in range(T):
                if limit is not None:
                    done = done | (t >= limit)
                if bool(done.all()):
                    break
                c = z[:, :, t].reshape(N, -1)
                if mode == "parallel":
                    blk = self.vocab_ids[F.linear(self.parallel(mem, mem_pad, prev, c, ctx).to(self.head.dtype), self.head).argmax(-1)]
                else:
                    seq = ctx[:, -1:]
                    for _ in range(K):
                        h = self.causal(mem, mem_pad, prev, c, ctx, seq)[:, -1]
                        seq = torch.cat([seq, self.vocab_ids[F.linear(h.to(self.head.dtype), self.head).argmax(-1)][:, None]], 1)
                    blk = seq[:, 1:]
                is_eos = blk == self.eos_id
                after = is_eos.cumsum(1) > 0
                blk = torch.where(after | done[:, None], self.eos_id, blk)
                out[:, t * K:(t + 1) * K] = blk
                self.ended |= is_eos.any(1) & ~done
                done = done | is_eos.any(1)
                ctx = torch.cat([ctx, blk], 1)[:, -self.ctx_len:]
                prev = self.concept_proj(c)
        self.ended = self.ended.reshape(Q, R)
        return out.reshape(Q, R, T * K)

    # ------------------------------------------------------------------ persistence
    def save(self, path, *, metrics: Optional[Dict[str, Any]] = None) -> Path:
        torch.save(dict(cfg=self.cfg.__dict__, d_concept=self.d_concept, ctx_len=self.ctx_len, eos_id=self.eos_id,
                        state={k: v.cpu() for k, v in self.state_dict().items()}, metrics=metrics or {}), path)
        return Path(path)

    @classmethod
    def load(cls, path, device: str = "cuda") -> "ConceptDecoder128":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(ck["state"]["vocab_ids"], d_concept=ck["d_concept"], ctx_len=ck["ctx_len"], eos_id=ck["eos_id"],
                  cfg=ConceptMTPConfig(**ck["cfg"]))
        obj.load_state_dict(ck["state"])
        obj.metrics = ck["metrics"]
        return obj.to(device).eval()


# ---------------------------------------------------------------- training
def _collate(dec: ConceptDecoder128, batch: Sequence[Dict[str, Any]], prompts: Dict[str, Dict[str, torch.Tensor]], dev):
    """Traces -> rows (one per block), R rows per trace. Missing blocks are masked out of the loss."""
    B, T = len(batch), max(len(r["z"]) for r in batch)
    c = torch.zeros(B, T, dec.d_concept)
    n = max(len(r["resp"]) for r in batch)
    seq = torch.full((B, dec.ctx_len + T * K), -1, dtype=torch.long)      # context, then the answer
    for i, r in enumerate(batch):
        c[i, :len(r["z"])] = r["z"].float()
        seq[i, dec.ctx_len - 1] = r["prompt_last"]
        seq[i, dec.ctx_len:dec.ctx_len + len(r["resp"])] = r["resp"]
    seq, c = seq.to(dev), c.to(dev)
    C = dec.ctx_len
    starts = torch.arange(T, device=dev) * K
    ctx = seq[:, (starts[:, None] + torch.arange(C, device=dev))]                       # (B, T, C)
    tin = seq[:, (starts[:, None] + C - 1 + torch.arange(K, device=dev))]               # (B, T, K)
    tgt = seq[:, (starts[:, None] + C + torch.arange(K, device=dev))]
    mem, pad = dec.memory([prompts[r["qid"]]["h"] for r in batch])
    p = torch.stack([prompts[r["qid"]]["p"] for r in batch]).to(dev)
    return mem, pad, p, c, ctx.reshape(B * T, C), tin.reshape(B * T, K), tgt.reshape(B * T, K)


def _losses(dec, batch, prompts, remap, dev, *, noise: float = 0.0, train: bool = True):
    mem, pad, p, c, ctx, tin, tgt = _collate(dec, batch, prompts, dev)
    B, T, D = c.shape
    if noise:
        c = c + torch.randn_like(c) * noise * c.norm(dim=-1, keepdim=True) / math.sqrt(D)
    cp = dec.concept_proj(c)
    prev = torch.cat([dec.summary_proj(p)[:, None], cp[:, :-1]], 1).reshape(B * T, -1)
    c = c.reshape(B * T, D)
    y = torch.where(tgt >= 0, remap[tgt.clamp_min(0)], -100)
    keep = y >= 0

    def ce(h, t):
        return F.cross_entropy(F.linear(h.to(dec.head.dtype), dec.head).float(), t, reduction="sum")

    ctx = torch.where((ctx[:, -1:] < 0) & (torch.arange(ctx.shape[1], device=dev) == ctx.shape[1] - 1), dec.eos_id, ctx)
    res = []
    for h in (dec.causal(mem, pad, prev, c, ctx, tin.clamp_min(0)), dec.parallel(mem, pad, prev, c, ctx)):
        h, t = h[keep], y[keep]
        if train:
            res.append(sum(checkpoint(ce, h[i:i + 2048], t[i:i + 2048], use_reentrant=False) for i in range(0, len(t), 2048)) / len(t))
        else:
            res.append(int(sum((F.linear(h[i:i + 2048].to(dec.head.dtype), dec.head).argmax(-1) == t[i:i + 2048]).sum() for i in range(0, len(t), 2048))))
    return res, int(keep.sum()), int((tgt >= 0).sum())


def train_decoder(dec: ConceptDecoder128, train: Sequence[Dict[str, Any]], val: Sequence[Dict[str, Any]],
                  prompts: Dict[str, Dict[str, torch.Tensor]], *, epochs: int, lr: float = 8e-4, tokens_per_batch: int = 6144,
                  seed: int = 42, log=print) -> Dict[str, Any]:
    """Teacher-forced transcription. Traces: dict(qid, z, resp, prompt_last). Keeps the epoch with the best `val` accuracy."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = dec.out_norm.weight.device
    remap = torch.full((dec.embed.shape[0],), -100, dtype=torch.long, device=dev)
    remap[dec.vocab_ids] = torch.arange(len(dec.vocab_ids), device=dev)

    def batches(rows, shuffle):
        rows = sorted(rows, key=lambda r: len(r["z"]) + (rng.random() * 8 if shuffle else 0))
        out, cur = [], []
        for r in rows:
            if cur and (len(cur) + 1) * max(len(r["z"]), len(cur[0]["z"])) * K > tokens_per_batch:
                out.append(cur)
                cur = []
            cur.append(r)
        out.append(cur)
        if shuffle:
            rng.shuffle(out)
        return out

    @torch.no_grad()
    def accuracy(rows):
        dec.eval()
        hit, tot, allt = [0, 0], 0, 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for b in batches(rows, False):
                h, n, n_all = _losses(dec, b, prompts, remap, dev, train=False)
                hit = [hit[0] + h[0], hit[1] + h[1]]
                tot += n
                allt += n_all
        return hit[0] / allt, hit[1] / allt, tot / allt

    steps = epochs * len(batches(train, False))
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=0.01, fused=True)
    t0, step, best, hist = time.time(), 0, None, []
    for ep in range(epochs):
        dec.train()
        s = [0.0, 0.0, 0]
        for b in batches(train, True):
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, step / max(1, 0.05 * steps)) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (lc, lp), n, _ = _losses(dec, b, prompts, remap, dev, noise=dec.cfg.concept_noise_std)
            (lc + 0.5 * lp).backward()
            nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            s = [s[0] + float(lc) * n, s[1] + float(lp) * n, s[2] + n]
        ac, ap, cov = accuracy(val)
        hist.append(dict(epoch=ep + 1, nll_causal=s[0] / s[2], nll_parallel=s[1] / s[2], val_acc_causal=ac,
                         val_acc_parallel=ap, val_vocab_coverage=cov, seconds=time.time() - t0))
        log(f"  [decoder] epoch {ep + 1}/{epochs} nll {s[0] / s[2]:.3f}/{s[1] / s[2]:.3f} | val token acc causal {ac:.4f} "
            f"parallel {ap:.4f} | vocab coverage {cov:.4f} | {time.time() - t0:.0f}s")
        if best is None or ac > best[0]:
            best = (ac, ep + 1, {k: v.detach().cpu().clone() for k, v in dec.state_dict().items()})
    dec.load_state_dict(best[2])
    dec.eval()
    return dict(best_epoch=best[1], best_val_acc=best[0], history=hist, steps=steps, seconds=time.time() - t0,
                n_train=len(train), n_val=len(val), n_params=sum(p.numel() for p in dec.parameters()))
