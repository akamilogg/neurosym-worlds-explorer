"""ConceptBlockMTPDecoder: Fast Concept-Conditioned MTP Block Decoder over the Linear Dream Surrogate.

Closes the user's core neurosymbolic loop:
  Linear Concept Surrogate (`W_dream`, 128d beats) + Mobile Colonies
    -> un-center back to host `L-2` concept space: `c_full = mu_q + (c_dream * s_c) @ U_c.T`
    -> `ConceptBlockMTPDecoder` (~9.8M params, 2-layer micro-transformer with prompt `H_prompt`
       cross-attention + frozen host `embed_tokens` & `lm_head`, ~500 MB VRAM total!)
    -> decodes dreamed concept trajectories directly into real verifiable token sequences in BOTH:
         1. `parallel_mtp`: 1 forward pass emits all `K=8` tokens of a concept beat simultaneously!
         2. `causal_beat`: coherent within-beat autoregressive refinement (~25-40x faster than 28L host!)
    -> deterministic `verify_answer` reward & direct verified dream rescues right inside Multi-World ES!
"""
from __future__ import annotations

import gc
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dream_surrogate import _chunk_spans


@dataclass
class ConceptMTPConfig:
    d_host: int = 1536
    d_dec: int = 512
    n_heads: int = 8
    n_layers: int = 2
    chunk_size: int = 8
    ff_mult: int = 3
    dropout: float = 0.05
    max_prompt_tokens: int = 256
    concept_noise_std: float = 0.05


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (n * self.weight.float()).to(x.dtype)


class _ConceptMTPBlock(nn.Module):
    """Lightweight micro-decoder layer: Self-Attn + Prompt Cross-Attn + GELU FFN."""

    def __init__(self, d_dec: int, n_heads: int, ff_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        self.n1 = _RMSNorm(d_dec)
        self.self_attn = nn.MultiheadAttention(d_dec, n_heads, dropout=dropout, batch_first=True)
        self.n2 = _RMSNorm(d_dec)
        self.cross_attn = nn.MultiheadAttention(d_dec, n_heads, dropout=dropout, batch_first=True)
        self.n3 = _RMSNorm(d_dec)
        d_ff = int(d_dec * ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(d_dec, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_dec),
        )

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        *,
        is_causal: bool,
        mem_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.n1(x)
        S = q.shape[1]
        if is_causal:
            attn_mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
            sa, _ = self.self_attn(q, q, q, attn_mask=attn_mask, need_weights=False)
        else:
            sa, _ = self.self_attn(q, q, q, need_weights=False)
        x = x + sa
        q2 = self.n2(x)
        ca, _ = self.cross_attn(q2, mem, mem, key_padding_mask=mem_key_padding_mask, need_weights=False)
        x = x + ca
        x = x + self.ff(self.n3(x))
        return x


class ConceptBlockMTPDecoder(nn.Module):
    """Dual-mode Concept-Block MTP Decoder reusing frozen host `embed_tokens` + `lm_head`."""

    def __init__(self, cfg: Optional[ConceptMTPConfig] = None):
        super().__init__()
        self.cfg = cfg or ConceptMTPConfig()
        dh, dd, K = self.cfg.d_host, self.cfg.d_dec, self.cfg.chunk_size

        self.prompt_proj = nn.Sequential(_RMSNorm(dh), nn.Linear(dh, dd))
        self.concept_proj = nn.Sequential(_RMSNorm(dh), nn.Linear(dh, dd))
        self.tok_proj = nn.Sequential(_RMSNorm(dh), nn.Linear(dh, dd))

        # Learned role/position embeddings for beat context + K parallel MTP slot queries
        self.role_c_prev = nn.Parameter(torch.randn(1, 1, dd) * 0.02)
        self.role_c_cur = nn.Parameter(torch.randn(1, 1, dd) * 0.02)
        self.pos_causal = nn.Parameter(torch.randn(1, K + 2, dd) * 0.02)
        self.mtp_slot_queries = nn.Parameter(torch.randn(1, K, dd) * 0.02)

        self.blocks = nn.ModuleList([
            _ConceptMTPBlock(dd, self.cfg.n_heads, self.cfg.ff_mult, self.cfg.dropout)
            for _ in range(self.cfg.n_layers)
        ])
        self.out_norm = _RMSNorm(dd)
        self.to_host = nn.Linear(dd, dh)

    def encode_prompt(self, h_prompt: torch.Tensor) -> torch.Tensor:
        return self.prompt_proj(h_prompt.float())

    def forward_causal_beats(
        self,
        mem: torch.Tensor,
        c_prev: torch.Tensor,
        c_cur: torch.Tensor,
        tok_embs_in: torch.Tensor,
        *,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Causal beat pass: `[c_prev, c_cur, prev_last_tok, tok_0..tok_{S-2}]` -> host-dim hidden `(B, S, d_host)`.

        Args:
            mem: `(B, P, d_dec)` projected prompt memory
            c_prev, c_cur: `(B, d_host)` concept vectors for beat `b-1` and `b`
            tok_embs_in: `(B, S, d_host)` where `S <= K`, `tok_embs_in[:, 0]` is previous beat's last token
        Returns:
            `(B, S, d_host)` hidden states aligned to predict `[tok_0, ..., tok_{S-1}]` via frozen `lm_head`!
        """
        B, S, _ = tok_embs_in.shape
        cp = self.concept_proj(c_prev.float()).unsqueeze(1) + self.role_c_prev
        cc = self.concept_proj(c_cur.float()).unsqueeze(1) + self.role_c_cur
        te = self.tok_proj(tok_embs_in.float())
        x = torch.cat([cp, cc, te], dim=1)  # (B, S + 2, d_dec)
        x = x + self.pos_causal[:, : S + 2, :]
        for blk in self.blocks:
            x = blk(x, mem, is_causal=True, mem_key_padding_mask=mem_pad_mask)
        h_out = self.to_host(self.out_norm(x[:, 2:, :]))  # (B, S, d_host)
        return h_out

    def forward_parallel_mtp(
        self,
        mem: torch.Tensor,
        c_prev: torch.Tensor,
        c_cur: torch.Tensor,
        prev_last_emb: torch.Tensor,
        *,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """1-shot Parallel MTP-K pass: emits all `K` token hidden states `(B, K, d_host)` simultaneously!"""
        B = c_cur.shape[0]
        cp = self.concept_proj(c_prev.float()).unsqueeze(1) + self.role_c_prev
        cc = self.concept_proj(c_cur.float()).unsqueeze(1) + self.role_c_cur
        pe = self.tok_proj(prev_last_emb.float()).unsqueeze(1)
        sq = self.mtp_slot_queries.expand(B, -1, -1)
        x = torch.cat([cp, cc, pe, sq], dim=1)  # (B, K + 3, d_dec)
        for blk in self.blocks:
            x = blk(x, mem, is_causal=False, mem_key_padding_mask=mem_pad_mask)
        return self.to_host(self.out_norm(x[:, 3:, :]))  # (B, K, d_host)

    @torch.no_grad()
    def decode_batch(
        self,
        h_prompts: Sequence[torch.Tensor],
        c_seq_full: torch.Tensor,
        beat_mask: torch.Tensor,
        prompt_last_ids: Sequence[int],
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        eos_id: int,
        mode: str = "causal_beat",
        temperature: float = 0.0,
        max_beats: Optional[int] = None,
    ) -> List[List[int]]:
        """Decode a batch of `Q` dreamed concept trajectories `(Q, T, d_host)` into token ID sequences!

        Supports:
          - `mode="parallel_mtp"`: 1 forward pass per beat (`K` tokens in parallel!)
          - `mode="causal_beat"`: coherent causal micro-decoding within each `K`-token beat!
        """
        dev = next(self.parameters()).device
        was_training = self.training
        self.eval()
        Q, T, _ = c_seq_full.shape
        T_eff = min(T, int(max_beats)) if max_beats is not None else T
        K = self.cfg.chunk_size
        max_p = self.cfg.max_prompt_tokens

        try:
            # Pad & project prompt memories ONCE for the whole trajectory!
            p_lens = [min(max_p, int(hp.shape[0])) for hp in h_prompts]
            P_max = max(1, max(p_lens))
            hp_pad = torch.zeros(Q, P_max, self.cfg.d_host, device=dev, dtype=torch.float32)
            pad_mask = torch.ones(Q, P_max, device=dev, dtype=torch.bool)
            for i, hp in enumerate(h_prompts):
                pl = p_lens[i]
                if pl > 0:
                    hp_pad[i, :pl] = hp[-pl:].to(device=dev, dtype=torch.float32)
                    pad_mask[i, :pl] = False
            mem = self.encode_prompt(hp_pad)  # (Q, P_max, d_dec)

            c_all = c_seq_full.to(device=dev, dtype=torch.float32)
            bm = beat_mask.to(device=dev)
            ew = embed_weight.to(device=dev)
            lw = lm_head_weight.to(device=dev)

            prev_ids = torch.tensor([int(x) for x in prompt_last_ids], device=dev, dtype=torch.long)
            finished = torch.zeros(Q, device=dev, dtype=torch.bool)
            gen_rows: List[List[int]] = [[] for _ in range(Q)]

            def _sample(logits: torch.Tensor) -> torch.Tensor:
                if temperature <= 1e-5:
                    return logits.argmax(dim=-1)
                probs = F.softmax(logits.float() / float(temperature), dim=-1)
                return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(logits.shape[:-1])

            for b in range(T_eff):
                active = bm[:, b] & (~finished)
                if not active.any():
                    break
                c_cur = c_all[:, b]
                c_prev = c_all[:, b - 1] if b > 0 else c_cur

                if mode == "parallel_mtp":
                    pe = F.embedding(prev_ids, ew).float()
                    h_k = self.forward_parallel_mtp(mem, c_prev, c_cur, pe, mem_pad_mask=pad_mask)  # (Q, K, d_host)
                    logits = F.linear(h_k.to(lw.dtype), lw)  # (Q, K, V)
                    toks_k = _sample(logits)  # (Q, K)
                    prev_ids = toks_k[:, -1]
                    for i in range(Q):
                        if not bool(active[i].item()):
                            continue
                        for tok in toks_k[i].tolist():
                            gen_rows[i].append(int(tok))
                            if int(tok) == int(eos_id):
                                finished[i] = True
                                break
                else:
                    # Coherent within-beat causal decoding (K micro-steps on tiny 2-layer decoder!)
                    beat_in_ids = prev_ids.unsqueeze(1)  # (Q, 1)
                    beat_emitted = torch.full((Q, K), int(eos_id), device=dev, dtype=torch.long)
                    for s in range(K):
                        te = F.embedding(beat_in_ids, ew).float()
                        h_s = self.forward_causal_beats(mem, c_prev, c_cur, te, mem_pad_mask=pad_mask)
                        logits_last = F.linear(h_s[:, -1, :].to(lw.dtype), lw)  # (Q, V)
                        nxt = _sample(logits_last)  # (Q,)
                        beat_emitted[:, s] = nxt
                        if s < K - 1:
                            beat_in_ids = torch.cat([beat_in_ids, nxt.unsqueeze(1)], dim=1)
                    prev_ids = beat_emitted[:, -1]
                    for i in range(Q):
                        if not bool(active[i].item()):
                            continue
                        for tok in beat_emitted[i].tolist():
                            gen_rows[i].append(int(tok))
                            if int(tok) == int(eos_id):
                                finished[i] = True
                                break

            return gen_rows
        finally:
            self.train(was_training)

    def save(self, path: Path | str, *, metrics: Optional[Dict[str, Any]] = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(cfg=self.cfg.__dict__, state_dict=self.state_dict(), metrics=metrics or {}), p)
        return p

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu") -> "ConceptBlockMTPDecoder":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(ConceptMTPConfig(**ck["cfg"]))
        obj.load_state_dict(ck["state_dict"])
        obj.eval()
        return obj.to(device)


# ---------------------------------------------------------------------------
# Fast Training + Held-Out GATE_VAL Sanity Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_mtp_training_records(
    hf_model,
    traces: Sequence[Dict[str, Any]],
    *,
    concept_layer: int,
    chunk_size: int = 8,
    max_prompt_tokens: int = 256,
    max_seq_len: int = 896,
    max_beats: int = 32,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Extract `(H_prompt_fp16, c_beats_fp16, beat_tokens, prompt_last_id)` from frozen HF host."""
    dev = torch.device(device)
    layers = hf_model.model.layers
    buf: Dict[str, torch.Tensor] = {}

    def _hook(_m, inputs):
        buf["h"] = inputs[0][0].detach()

    hdl = layers[int(concept_layer)].register_forward_pre_hook(_hook)
    records: List[Dict[str, Any]] = []
    try:
        for tr in traces:
            p_ids = list(tr["prompt_ids"])
            r_ids = list(tr["resp_ids"])
            if not p_ids or len(r_ids) < 4:
                continue
            full = (p_ids + r_ids)[:max_seq_len]
            p_len = min(len(p_ids), len(full))
            t_gen = len(full) - p_len
            if t_gen < 4:
                continue
            buf.clear()
            inp = torch.tensor([full], device=dev, dtype=torch.long)
            hf_model(input_ids=inp, use_cache=False)
            h_all = buf["h"]
            hp = h_all[max(0, p_len - max_prompt_tokens):p_len].to(torch.float16).cpu()
            hg = h_all[p_len:len(full)].float()
            spans = _chunk_spans(t_gen, chunk_size)[:max_beats]
            if not spans:
                continue
            c_beats = torch.stack([hg[a:b].mean(0) for a, b in spans], dim=0).to(torch.float16).cpu()
            resp_trunc = full[p_len:len(full)]
            beat_toks = [resp_trunc[a:b] for a, b in spans]
            records.append(dict(
                qid=tr.get("qid"), domain=tr.get("domain", "?"),
                answer=tr.get("answer"), verifier=tr.get("verifier"),
                h_prompt=hp, c_beats=c_beats, beat_toks=beat_toks,
                prompt_last_id=int(p_ids[-1]), resp_ids=resp_trunc,
            ))
    finally:
        hdl.remove()
        buf.clear()
    return records


def train_concept_mtp_decoder(
    evo_records: Sequence[Dict[str, Any]],
    gate_records: Sequence[Dict[str, Any]],
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    tokenizer: Any,
    *,
    eos_id: int,
    cfg: Optional[ConceptMTPConfig] = None,
    epochs: int = 6,
    lr: float = 8e-4,
    lam_mtp: float = 0.5,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[ConceptBlockMTPDecoder, Dict[str, Any]]:
    """Train `ConceptBlockMTPDecoder` strictly on `EVO_TRAIN` and measure held-out `GATE_VAL` metrics!"""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    mc = cfg or ConceptMTPConfig(d_host=int(embed_weight.shape[1]))
    dec = ConceptBlockMTPDecoder(mc).to(dev)
    ew = embed_weight.detach().to(device=dev)
    lw = lm_head_weight.detach().to(device=dev)
    K = mc.chunk_size

    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * len(evo_records))
    step = 0
    ep_logs = []

    for ep in range(epochs):
        order = list(range(len(evo_records)))
        rng.shuffle(order)
        dec.train()
        s_cau = s_mtp = 0.0
        n_ok = 0
        for idx in order:
            rec = evo_records[idx]
            B_b = len(rec["beat_toks"])
            if B_b == 0:
                continue
            hp = rec["h_prompt"].to(device=dev, dtype=torch.float32).unsqueeze(0)  # (1, P, D)
            mem1 = dec.encode_prompt(hp)                                           # (1, P, d_dec)
            mem = mem1.expand(B_b, -1, -1)

            c_cur = rec["c_beats"].to(device=dev, dtype=torch.float32)             # (B_b, D)
            if mc.concept_noise_std > 0.0:
                c_std = c_cur.norm(dim=-1, keepdim=True) / math.sqrt(float(mc.d_host))
                c_cur = c_cur + torch.randn_like(c_cur) * (float(mc.concept_noise_std) * c_std)
            c_prev = torch.cat([c_cur[:1], c_cur[:-1]], dim=0)

            # Build per-beat input & target IDs (padded to K with -100 ignore_index)
            in_ids = torch.zeros(B_b, K, device=dev, dtype=torch.long)
            tgt_ids = torch.full((B_b, K), -100, device=dev, dtype=torch.long)
            prev_last = torch.zeros(B_b, device=dev, dtype=torch.long)
            cur_prev = int(rec["prompt_last_id"])
            for b, toks in enumerate(rec["beat_toks"]):
                L_b = min(K, len(toks))
                prev_last[b] = cur_prev
                in_ids[b, 0] = cur_prev
                if L_b > 1:
                    in_ids[b, 1:L_b] = torch.tensor(toks[:L_b - 1], device=dev, dtype=torch.long)
                tgt_ids[b, :L_b] = torch.tensor(toks[:L_b], device=dev, dtype=torch.long)
                cur_prev = int(toks[L_b - 1])

            te_in = F.embedding(in_ids, ew).float()
            h_cau = dec.forward_causal_beats(mem, c_prev, c_cur, te_in)  # (B_b, K, D)
            pe_last = F.embedding(prev_last, ew).float()
            h_mtp = dec.forward_parallel_mtp(mem, c_prev, c_cur, pe_last)  # (B_b, K, D)

            # Chunked frozen lm_head CE (keeps peak VRAM tiny!)
            flat_t = tgt_ids.reshape(-1)
            valid = flat_t != -100
            if not valid.any():
                continue
            hc_v = h_cau.reshape(-1, mc.d_host)[valid]
            hm_v = h_mtp.reshape(-1, mc.d_host)[valid]
            tv = flat_t[valid]
            l_cau = torch.zeros((), device=dev, dtype=torch.float32)
            l_mtp = torch.zeros((), device=dev, dtype=torch.float32)
            n_v = int(tv.numel())
            for s in range(0, n_v, 128):
                e = min(n_v, s + 128)
                l_cau = l_cau + F.cross_entropy(F.linear(hc_v[s:e].to(lw.dtype), lw).float(), tv[s:e], reduction="sum")
                l_mtp = l_mtp + F.cross_entropy(F.linear(hm_v[s:e].to(lw.dtype), lw).float(), tv[s:e], reduction="sum")
            l_cau = l_cau / float(n_v)
            l_mtp = l_mtp / float(n_v)
            loss = l_cau + float(lam_mtp) * l_mtp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            step += 1
            warm = max(1, int(0.08 * total_steps))
            sc_lr = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
            opt.param_groups[0]["lr"] = lr * max(0.05, sc_lr)
            opt.step()

            s_cau += float(l_cau.item()); s_mtp += float(l_mtp.item()); n_ok += 1

        ep_logs.append(dict(ep=ep + 1, loss_causal=round(s_cau / max(1, n_ok), 4), loss_mtp=round(s_mtp / max(1, n_ok), 4)))
        print(f"    [MTP-Dec ep{ep+1}/{epochs}] causal_nll={ep_logs[-1]['loss_causal']:.4f} parallel_mtp_nll={ep_logs[-1]['loss_mtp']:.4f}", flush=True)

    # Held-out GATE_VAL sanity check: token acc + `verify_answer` preservation + decoding speed!
    from colony_world.benchmarks import verify_answer

    dec.eval()
    tot_tok = hit_cau = hit_mtp = 0
    ver_n = ver_cau = ver_mtp = 0
    t_dec0 = time.time()
    n_dec_toks = 0
    with torch.no_grad():
        for rec in gate_records:
            B_b = len(rec["beat_toks"])
            if B_b == 0:
                continue
            hp = rec["h_prompt"].to(device=dev, dtype=torch.float32).unsqueeze(0)
            mem = dec.encode_prompt(hp).expand(B_b, -1, -1)
            c_cur = rec["c_beats"].to(device=dev, dtype=torch.float32)
            c_prev = torch.cat([c_cur[:1], c_cur[:-1]], dim=0)
            in_ids = torch.zeros(B_b, K, device=dev, dtype=torch.long)
            tgt_ids = torch.full((B_b, K), -100, device=dev, dtype=torch.long)
            prev_last = torch.zeros(B_b, device=dev, dtype=torch.long)
            cur_prev = int(rec["prompt_last_id"])
            for b, toks in enumerate(rec["beat_toks"]):
                L_b = min(K, len(toks))
                prev_last[b] = cur_prev
                in_ids[b, 0] = cur_prev
                if L_b > 1:
                    in_ids[b, 1:L_b] = torch.tensor(toks[:L_b - 1], device=dev, dtype=torch.long)
                tgt_ids[b, :L_b] = torch.tensor(toks[:L_b], device=dev, dtype=torch.long)
                cur_prev = int(toks[L_b - 1])
            hc = dec.forward_causal_beats(mem, c_prev, c_cur, F.embedding(in_ids, ew).float())
            hm = dec.forward_parallel_mtp(mem, c_prev, c_cur, F.embedding(prev_last, ew).float())
            flat_t = tgt_ids.reshape(-1)
            val = flat_t != -100
            tv = flat_t[val]
            pc = F.linear(hc.reshape(-1, mc.d_host)[val].to(lw.dtype), lw).argmax(dim=-1)
            pm = F.linear(hm.reshape(-1, mc.d_host)[val].to(lw.dtype), lw).argmax(dim=-1)
            tot_tok += int(tv.numel())
            hit_cau += int((pc == tv).sum().item())
            hit_mtp += int((pm == tv).sum().item())

        # Free-running answer preservation on up to 64 GATE_VAL winning trajectories!
        ver_sub = [r for r in gate_records if r.get("answer") is not None and r.get("verifier")][:64]
        if ver_sub:
            T_max = max(int(r["c_beats"].shape[0]) for r in ver_sub)
            c_pad = torch.zeros(len(ver_sub), T_max, mc.d_host, dtype=torch.float32)
            bm = torch.zeros(len(ver_sub), T_max, dtype=torch.bool)
            for i, r in enumerate(ver_sub):
                Kb = int(r["c_beats"].shape[0])
                c_pad[i, :Kb] = r["c_beats"].float()
                bm[i, :Kb] = True
            t_dec0 = time.time()
            ids_cau = dec.decode_batch(
                [r["h_prompt"] for r in ver_sub], c_pad, bm, [r["prompt_last_id"] for r in ver_sub],
                ew, lw, eos_id=eos_id, mode="causal_beat",
            )
            dt_cau = max(1e-4, time.time() - t_dec0)
            n_dec_toks = sum(len(x) for x in ids_cau)
            t_par0 = time.time()
            ids_mtp = dec.decode_batch(
                [r["h_prompt"] for r in ver_sub], c_pad, bm, [r["prompt_last_id"] for r in ver_sub],
                ew, lw, eos_id=eos_id, mode="parallel_mtp",
            )
            dt_mtp = max(1e-4, time.time() - t_par0)
            for i, r in enumerate(ver_sub):
                ver_n += 1
                if verify_answer(tokenizer.decode(ids_cau[i], skip_special_tokens=True), r["answer"], r["verifier"]):
                    ver_cau += 1
                if verify_answer(tokenizer.decode(ids_mtp[i], skip_special_tokens=True), r["answer"], r["verifier"]):
                    ver_mtp += 1
        else:
            dt_cau = dt_mtp = 1.0

    metrics = dict(
        n_params_m=round(sum(p.numel() for p in dec.parameters()) / 1e6, 2),
        n_evo_records=len(evo_records),
        n_gate_records=len(gate_records),
        gate_tok_acc_causal=round(hit_cau / max(1, tot_tok), 4),
        gate_tok_acc_parallel_mtp=round(hit_mtp / max(1, tot_tok), 4),
        gate_verify_n=ver_n,
        gate_verify_causal=ver_cau,
        gate_verify_parallel_mtp=ver_mtp,
        gate_verify_rate_causal=round(ver_cau / max(1, ver_n), 4),
        gate_verify_rate_parallel=round(ver_mtp / max(1, ver_n), 4),
        causal_tok_per_s=round(n_dec_toks / dt_cau, 1),
        parallel_tok_per_s=round(sum(len(x) for x in ids_mtp) / dt_mtp, 1) if ver_sub else 0.0,
        epochs=ep_logs,
        seconds=round(time.time() - t0, 1),
    )
    return dec, metrics
