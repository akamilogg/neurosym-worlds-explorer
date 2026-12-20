"""Unit tests for GPU & Async-CPU optimizations (ConceptTap GPU PCA, vectorized proprio, BF16 MoLE, B=2 pair DPO)."""
from __future__ import annotations

import io
import math
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from colony_serving.runtime import ColonyBatchMetadata
from colony_serving.vllm_plugin import ConceptTap
from colony_world.tools.v3_e3_scaled_consolidation import (
    _pair_suffix_logprob_and_nll,
    _seq_suffix_logprob_and_nll,
)
from colony_world.v3.concept_mole import MoLELinearWrapper, active_mole_gates
from colony_world.v3.mobile_colony import compress_concept_seq
from colony_world.vllm_colony_engine import _extract_proprio_fast


def _ref_proprio_python(lps, raw_tids) -> torch.Tensor:
    n_steps = min(len(lps), len(raw_tids))
    if n_steps <= 0:
        return torch.zeros(1, 3, dtype=torch.float16)
    arr = torch.zeros(n_steps, 3, dtype=torch.float32)
    for ti in range(n_steps):
        d_lp = lps[ti]
        if not d_lp:
            continue
        vals = sorted((float(v.logprob) for v in d_lp.values()), reverse=True)
        l1 = vals[0]
        l2 = vals[1] if len(vals) >= 2 else (l1 - 10.0)
        gap = max(0.0, l1 - l2)
        c_obj = d_lp.get(raw_tids[ti])
        surp = max(0.0, -(float(c_obj.logprob) if c_obj is not None else l1))
        ps = [math.exp(min(0.0, v)) for v in vals]
        s_p = sum(ps)
        ent = -sum(p * math.log(max(p, 1e-12)) for p in ps if p > 1e-12)
        p_tail = max(0.0, 1.0 - s_p)
        if p_tail > 1e-9:
            ent -= p_tail * math.log(p_tail)
        arr[ti, 0] = ent
        arr[ti, 1] = gap
        arr[ti, 2] = surp
    return arr.to(torch.float16)


class TestGPUOptimizations(unittest.TestCase):
    def test_01_concept_tap_gpu_compressor_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(7)
        D, P, cs = 32, 8, 6
        mu = torch.randn(D)
        U, _ = torch.linalg.qr(torch.randn(D, P))
        comp = {14: dict(mu=mu, U=U), 27: dict(mu=mu * 0.5, U=U)}

        tap_raw = ConceptTap([14, 27], chunk_size=cs, capture_prompt_end=True, compressor=None)
        tap_gpu = ConceptTap([14, 27], chunk_size=cs, capture_prompt_end=True, compressor=comp)

        # r_short: 7 decode tokens (1 full chunk of 6 + 1 merged tail < min_tail=2)
        # r_long:  9 decode tokens (1 full chunk of 6 + 3 appended tail >= min_tail=2)
        # r_zero:  0 decode tokens (beat0 only)
        meta_pf = ColonyBatchMetadata(
            token_colony_ids=[None] * 6,
            token_req_ids=["r_short", "r_short", "r_long", "r_long", "r_zero", "r_zero"],
            token_active=torch.ones(6, dtype=torch.bool, device=dev),
            token_f_scales=torch.zeros(6, device=dev),
            req_is_decode={"r_short": False, "r_long": False, "r_zero": False},
            req_last_tok_idx={"r_short": 1, "r_long": 3, "r_zero": 5},
            all_active=True,
        )
        h_pf14 = torch.randn(6, D, device=dev, dtype=torch.float16)
        h_pf27 = torch.randn(6, D, device=dev, dtype=torch.float16)
        for t in (tap_raw, tap_gpu):
            t.record(meta_pf, h_pf14, layer_i=14)
            t.record(meta_pf, h_pf27, layer_i=27)

        for step in range(9):
            rids = []
            if step < 7:
                rids.append("r_short")
            rids.append("r_long")
            meta_dec = ColonyBatchMetadata(
                token_colony_ids=[None] * len(rids),
                token_req_ids=rids,
                token_active=torch.ones(len(rids), dtype=torch.bool, device=dev),
                token_f_scales=torch.zeros(len(rids), device=dev),
                req_is_decode={r: True for r in rids},
                req_last_tok_idx={r: i for i, r in enumerate(rids)},
                all_active=True,
            )
            hd14 = torch.randn(len(rids), D, device=dev, dtype=torch.float16)
            hd27 = torch.randn(len(rids), D, device=dev, dtype=torch.float16)
            for t in (tap_raw, tap_gpu):
                t.record(meta_dec, hd14, layer_i=14)
                t.record(meta_dec, hd27, layer_i=27)

        if dev.type == "cuda":
            # Verify GPU-compressed tap kept buffered chunks strictly on CUDA during decode!
            self.assertTrue(tap_gpu._pools[14]["chunks"]["r_long"][0][0].is_cuda)
            self.assertTrue(tap_gpu._pools[14]["beat0"]["r_zero"][0].is_cuda)

        pop_raw = tap_raw.pop(["r_short", "r_long", "r_zero", "r_missing"])
        pop_gpu = tap_gpu.pop(["r_short", "r_long", "r_zero", "r_missing"])

        self.assertIsNone(pop_raw["r_missing"][14])
        self.assertIsNone(pop_gpu["r_missing"][14])

        for rid, exp_k in [("r_short", 2), ("r_long", 3), ("r_zero", 1)]:
            for li in (14, 27):
                ref_z, ref_n = compress_concept_seq(pop_raw[rid][li], comp[li])
                got_z, got_n = pop_gpu[rid][li]
                self.assertEqual(got_z.device.type, "cpu")
                self.assertEqual(got_n.device.type, "cpu")
                self.assertEqual(tuple(got_z.shape), (exp_k, P))
                self.assertEqual(tuple(ref_z.shape), (exp_k, P))
                self.assertLess(float((got_z.float() - ref_z.float()).abs().max().item()), 1e-2)
                self.assertLess(float((got_n.float() - ref_n.float()).abs().max().item()), 1e-2)

    def test_02_extract_proprio_fast_parity(self) -> None:
        torch.manual_seed(11)
        lps = []
        tids = []
        for i in range(60):
            if i == 5:
                lps.append({})
                tids.append(0)
                continue
            k = 1 if i == 10 else (3 if i == 20 else 5)
            log_p = torch.log_softmax(torch.randn(10), dim=0)[:k].tolist()
            d = {j: SimpleNamespace(logprob=log_p[j]) for j in range(k)}
            lps.append(d)
            tids.append(99 if i == 15 else (i % k))

        ref = _ref_proprio_python(lps, tids)
        got = _extract_proprio_fast(lps, tids)
        self.assertEqual(got.dtype, torch.float16)
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertLess(float((got.float() - ref.float()).abs().max().item()), 1e-4)
        self.assertEqual(tuple(_extract_proprio_fast([], []).shape), (1, 3))

    def test_03_mole_wrapper_bf16_compute_fp32_master(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type != "cuda":
            self.skipTest("CUDA required for BF16 Tensor Core LoRA test")
        torch.manual_seed(13)
        base = nn.Linear(64, 96, bias=False, device=dev, dtype=torch.bfloat16)
        wrap = MoLELinearWrapper(base, num_experts=4, lora_r=8, lora_alpha=16, lora_dropout=0.0, init_b_std=0.02)
        for k in range(4):
            self.assertEqual(wrap.lora_A[k].dtype, torch.float32)
            self.assertEqual(wrap.lora_B[k].dtype, torch.float32)

        x = torch.randn(2, 12, 64, device=dev, dtype=torch.bfloat16)
        g = torch.tensor([0.1, 0.7, 0.1, 0.1], device=dev, dtype=torch.float32, requires_grad=True)
        with active_mole_gates(g):
            y_bf = wrap(x)
            (y_bf.float() ** 2).mean().backward()

        self.assertEqual(y_bf.dtype, torch.bfloat16)
        self.assertIsNotNone(g.grad)
        self.assertGreater(float(g.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(wrap.lora_B[1].grad.abs().sum().item()), 0.0)
        # Compare forward output against pure FP32 reference
        with torch.no_grad():
            y_ref = base(x).float()
            A_all = torch.stack(list(wrap.lora_A), dim=0)
            B_all = torch.stack(list(wrap.lora_B), dim=0)
            h = torch.einsum("...i,eri->...er", x.float(), A_all) * g.view(1, 1, 4, 1)
            y_ref = y_ref + torch.einsum("...er,eor->...o", h, B_all) * wrap.scaling
        self.assertLess(float((y_bf.float() - y_ref).abs().max().item()), 1e-2)

    def test_04_pair_suffix_logprob_b2_parity(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(23)

        class _TinyBackbone(nn.Module):
            def __init__(self, V: int, D: int):
                super().__init__()
                self.emb = nn.Embedding(V, D)
                self.layer = nn.TransformerEncoderLayer(D, nhead=4, dim_feedforward=D * 2, dropout=0.0, batch_first=True)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                T = input_ids.shape[1]
                x = self.emb(input_ids)
                causal = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
                kpm = (attention_mask == 0) if attention_mask is not None else None
                h = self.layer(x, src_mask=causal, src_key_padding_mask=kpm)
                return SimpleNamespace(last_hidden_state=h)

        class _TinyCausalLM(nn.Module):
            def __init__(self, V: int = 128, D: int = 32):
                super().__init__()
                self.model = _TinyBackbone(V, D)
                self.lm_head = nn.Linear(D, V, bias=False)

        m = _TinyCausalLM().to(dev).eval()
        prompt = [1, 4, 7, 9, 12]
        chosen = [20, 21, 22, 23, 24, 25, 26]
        rejected = [20, 21, 30, 31, 32]
        lp_c1, nll_c1, ec1 = _seq_suffix_logprob_and_nll(m, prompt, chosen, dev, skip_resp_prefix=2, chunk_size=3)
        lp_r1, nll_r1, er1 = _seq_suffix_logprob_and_nll(m, prompt, rejected, dev, skip_resp_prefix=2, chunk_size=3)
        lp_c2, nll_c2, ec2, lp_r2, nll_r2, er2 = _pair_suffix_logprob_and_nll(
            m, prompt, chosen, rejected, dev, skip_resp_prefix=2, chunk_size=3,
        )
        self.assertEqual(ec1, ec2)
        self.assertEqual(er1, er2)
        self.assertLess(float((lp_c1 - lp_c2).abs().item()), 1e-3)
        self.assertLess(float((nll_c1 - nll_c2).abs().item()), 1e-3)
        self.assertLess(float((lp_r1 - lp_r2).abs().item()), 1e-3)
        self.assertLess(float((nll_r1 - nll_r2).abs().item()), 1e-3)

    def test_05_concept_tap_bytes_ipc_roundtrip(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(29)
        D, P, cs = 32, 8, 6
        mu14, mu27 = torch.randn(D), torch.randn(D)
        U14, _ = torch.linalg.qr(torch.randn(D, P))
        U27, _ = torch.linalg.qr(torch.randn(D, P))
        comp = {14: dict(mu=mu14, U=U14), 27: dict(mu=mu27, U=U27)}

        buf_in = io.BytesIO()
        torch.save(
            {
                li: dict(
                    mu=e["mu"].detach().to(dtype=torch.float32, device="cpu").contiguous(),
                    U=e["U"].detach().to(dtype=torch.float32, device="cpu").contiguous(),
                )
                for li, e in comp.items()
            },
            buf_in,
        )
        comp_bytes = buf_in.getvalue()

        tap_raw = ConceptTap([14, 27], chunk_size=cs, capture_prompt_end=True, compressor=None)
        tap_ipc = ConceptTap([14, 27], chunk_size=cs, capture_prompt_end=True, compressor=comp_bytes)

        meta_pf = ColonyBatchMetadata(
            token_colony_ids=[None] * 2,
            token_req_ids=["r_ipc", "r_ipc"],
            token_active=torch.ones(2, dtype=torch.bool, device=dev),
            token_f_scales=torch.zeros(2, device=dev),
            req_is_decode={"r_ipc": False},
            req_last_tok_idx={"r_ipc": 1},
            all_active=True,
        )
        h_pf14 = torch.randn(2, D, device=dev, dtype=torch.float16)
        h_pf27 = torch.randn(2, D, device=dev, dtype=torch.float16)
        for t in (tap_raw, tap_ipc):
            t.record(meta_pf, h_pf14, layer_i=14)
            t.record(meta_pf, h_pf27, layer_i=27)

        meta_dec = ColonyBatchMetadata(
            token_colony_ids=[None],
            token_req_ids=["r_ipc"],
            token_active=torch.ones(1, dtype=torch.bool, device=dev),
            token_f_scales=torch.zeros(1, device=dev),
            req_is_decode={"r_ipc": True},
            req_last_tok_idx={"r_ipc": 0},
            all_active=True,
        )
        for _ in range(7):
            hd14 = torch.randn(1, D, device=dev, dtype=torch.float16)
            hd27 = torch.randn(1, D, device=dev, dtype=torch.float16)
            for t in (tap_raw, tap_ipc):
                t.record(meta_dec, hd14, layer_i=14)
                t.record(meta_dec, hd27, layer_i=27)

        pop_raw = tap_raw.pop(["r_ipc"])
        pop_ipc = tap_ipc.pop(["r_ipc"])

        buf_out = io.BytesIO()
        torch.save(pop_ipc, buf_out)
        pop_decoded = torch.load(io.BytesIO(buf_out.getvalue()), map_location="cpu", weights_only=True)

        for li in (14, 27):
            ref_z, ref_n = compress_concept_seq(pop_raw["r_ipc"][li], comp[li])
            got_z, got_n = pop_decoded["r_ipc"][li]
            self.assertEqual(got_z.device.type, "cpu")
            self.assertEqual(got_n.device.type, "cpu")
            self.assertEqual(tuple(got_z.shape), tuple(ref_z.shape))
            self.assertEqual(tuple(got_n.shape), tuple(ref_n.shape))
            self.assertLess(float((got_z.float() - ref_z.float()).abs().max().item()), 1e-2)
            self.assertLess(float((got_n.float() - ref_n.float()).abs().max().item()), 1e-2)


if __name__ == "__main__":
    unittest.main()
