"""Unit tests for Hybrid Mamba-2 + MoE generalization (vLLM plugin taps & relative layers)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_serving.runtime import ColonyBatchMetadata  # noqa: E402
from colony_serving.vllm_plugin import (  # noqa: E402
    GLOBAL_VLLM_BRIDGE,
    MambaStateTap,
    MoERouterTap,
    infer_host_dimensions,
    patch_model_for_colonies,
    unpatch_model_for_colonies,
)
from colony_world.v3.selector_v2 import LAYERS_7, relative_layers_7  # noqa: E402


class _FakeSharedMLP(nn.Module):
    def __init__(self, d_model: int, h_shared: int):
        super().__init__()
        self.input_linear = nn.Linear(d_model, 2 * h_shared, bias=False)
        self.output_linear = nn.Linear(h_shared, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.input_linear(x).chunk(2, dim=-1)
        return self.output_linear(torch.nn.functional.silu(a) * b)


class _FakeMoE(nn.Module):
    def __init__(self, d_model: int, n_experts: int):
        super().__init__()
        self.gate = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.gate(x)
        return x


class _FakeMamba(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 8, d_state: int = 16):
        super().__init__()
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_cache = (torch.zeros(4, 3, d_model), torch.zeros(4, n_heads, d_head, d_state))
        self.prefix = "mamba_0"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(x)


class _FakeHybridLayer(nn.Module):
    def __init__(self, d_model: int, h_shared: int, n_experts: int, is_mamba: bool):
        super().__init__()
        if is_mamba:
            self.mamba = _FakeMamba(d_model)
        else:
            self.self_attn = nn.Linear(d_model, d_model, bias=False)
        self.block_sparse_moe = _FakeMoE(d_model, n_experts)
        self.shared_mlp = _FakeSharedMLP(d_model, h_shared)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mamba(x) if hasattr(self, "mamba") else self.self_attn(x)
        return h + self.block_sparse_moe(h) + self.shared_mlp(h)


class _FakeHybridModel(nn.Module):
    def __init__(self, n_layers: int = 8, d_model: int = 32, h_shared: int = 16, n_experts: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            _FakeHybridLayer(d_model, h_shared, n_experts, is_mamba=(i % 2 == 0))
            for i in range(n_layers)
        ])


class TestHybridMambaMoeTaps(unittest.TestCase):
    def test_01_infer_and_patch_unpatch_hybrid_model(self):
        m = _FakeHybridModel(n_layers=8, d_model=32, h_shared=16, n_experts=8)
        L, H, d = infer_host_dimensions(m)
        self.assertEqual((L, H, d), (8, 16, 32))
        handles = patch_model_for_colonies(m)
        self.assertTrue(getattr(m, "_colony_patched", False))
        self.assertGreater(len(handles), 8)
        # Idempotent re-patch
        handles2 = patch_model_for_colonies(m)
        self.assertEqual(len(handles2), len(handles))
        # Forward passes cleanly with no active taps
        x = torch.randn(2, 3, 32)
        for layer in m.model.layers:
            x = layer(x)
        self.assertTrue(bool(torch.isfinite(x).all().item()))
        # Clean unpatch removes all hooks
        unpatch_model_for_colonies(m)
        self.assertFalse(getattr(m, "_colony_patched", False))
        self.assertEqual(len(getattr(m, "_colony_pre_handles", [])), 0)

    def test_02_mamba_state_tap_prefill_decode_and_pop(self):
        tap = MambaStateTap([0, 2], chunk_size=2)
        ssm_state = torch.zeros(4, 4, 8, 16)
        torch.manual_seed(7)

        # Prefill 2 requests (r1 len=3, r2 len=2) at slots [1, 2]
        ssm_state[1] = torch.randn(4, 8, 16)
        ssm_state[2] = torch.randn(4, 8, 16) * 2.0
        meta_pf = ColonyBatchMetadata(
            token_colony_ids=[None] * 5,
            token_req_ids=["r1", "r1", "r1", "r2", "r2"],
            token_active=torch.zeros(5, dtype=torch.bool),
            token_f_scales=torch.zeros(5),
            req_is_decode={"r1": False, "r2": False},
            req_last_tok_idx={"r1": 2, "r2": 4},
            all_active=False,
        )
        tap.record_step(meta_pf, ssm_state, torch.tensor([1, 2]), num_decodes=0, num_prefills=2, layer_i=0)

        # 3 decode steps with state evolution
        for step in range(3):
            ssm_state[1] = ssm_state[1] + 0.5 * torch.randn(4, 8, 16)
            ssm_state[2] = ssm_state[2] + 0.5 * torch.randn(4, 8, 16)
            meta_dec = ColonyBatchMetadata(
                token_colony_ids=[None, None],
                token_req_ids=["r1", "r2"],
                token_active=torch.zeros(2, dtype=torch.bool),
                token_f_scales=torch.zeros(2),
                req_is_decode={"r1": True, "r2": True},
                req_last_tok_idx={"r1": 0, "r2": 1},
                all_active=False,
            )
            tap.record_step(meta_dec, ssm_state, torch.tensor([1, 2]), num_decodes=2, num_prefills=0, layer_i=0)

        out = tap.pop(["r1", "r2"])
        self.assertIn("r1", out)
        self.assertIsNotNone(out["r1"][0])
        self.assertIsNone(out["r1"][2])
        e = out["r1"][0]
        self.assertIsNotNone(e["prompt_end"])
        self.assertIsNotNone(e["final"])
        self.assertEqual(e["beat_head_norms"].shape, (2, 4))
        self.assertEqual(e["beat_state_chan"].shape, (2, 16))
        self.assertEqual(e["beat_state_hdim"].shape, (2, 8))
        self.assertEqual(e["beat_dyn"].shape, (2, 6))
        self.assertTrue(bool(torch.isfinite(e["beat_dyn"].float()).all().item()))
        # State drifted on decode steps -> delta_head_rel > 0
        self.assertGreater(float(e["final"][3][3].item()), 0.0)
        # Re-pop is empty
        out2 = tap.pop(["r1", "r2"])
        self.assertIsNone(out2["r1"][0])

    def test_03_moe_router_tap_entropy_drift_and_pop(self):
        tap = MoERouterTap([1, 3], chunk_size=2, top_k=3)
        torch.manual_seed(11)
        meta_pf = ColonyBatchMetadata(
            token_colony_ids=[None] * 4,
            token_req_ids=["a", "a", "b", "b"],
            token_active=torch.zeros(4, dtype=torch.bool),
            token_f_scales=torch.zeros(4),
            req_is_decode={"a": False, "b": False},
            req_last_tok_idx={"a": 1, "b": 3},
            all_active=False,
        )
        tap.record(meta_pf, torch.randn(4, 8), layer_i=1)
        for s in range(3):
            logits = torch.randn(2, 8)
            logits[0, s] += 6.0  # sharply shift winning expert for request 'a'
            meta_d = ColonyBatchMetadata(
                token_colony_ids=[None, None],
                token_req_ids=["a", "b"],
                token_active=torch.zeros(2, dtype=torch.bool),
                token_f_scales=torch.zeros(2),
                req_is_decode={"a": True, "b": True},
                req_last_tok_idx={"a": 0, "b": 1},
                all_active=False,
            )
            tap.record(meta_d, logits, layer_i=1)

        out = tap.pop(["a", "b"])
        ea = out["a"][1]
        self.assertIsNotNone(ea)
        self.assertEqual(ea["prompt_end_probs"].shape, (8,))
        self.assertEqual(ea["mean_probs"].shape, (8,))
        self.assertEqual(ea["beat_probs"].shape, (2, 8))
        self.assertEqual(ea["beat_dyn"].shape, (2, 4))
        self.assertAlmostEqual(float(ea["mean_probs"].float().sum().item()), 1.0, places=2)
        self.assertGreater(float(ea["beat_dyn"][:, 3].mean().item()), 0.0)
        self.assertIsNone(out["a"][3])
        self.assertIsNone(GLOBAL_VLLM_BRIDGE.mamba_tap)
        self.assertIsNone(GLOBAL_VLLM_BRIDGE.moe_tap)

    def test_04_relative_layers_7(self):
        self.assertEqual(relative_layers_7(28), LAYERS_7)
        l40 = relative_layers_7(40)
        self.assertEqual(len(l40), 7)
        self.assertTrue(all(0 <= x < 40 for x in l40))
        self.assertTrue(all(l40[i] < l40[i + 1] for i in range(6)))
        self.assertEqual(l40[-1], 39)
        self.assertEqual(relative_layers_7(5), [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
