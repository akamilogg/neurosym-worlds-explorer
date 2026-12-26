"""Unit tests verifying exact `ΔW = 0.000000` on frozen MLP neurons in `concept_mole.py`."""
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from colony_world.tools.qwen_masked_consolidation import verify_exact_zero_delta_on_frozen
from colony_world.v3.concept_mole import (
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
)


class _DummyMLP(nn.Module):
    def __init__(self, d: int = 16, h: int = 32):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)


class _DummyLayer(nn.Module):
    def __init__(self, d: int = 16, h: int = 32):
        super().__init__()
        self.mlp = _DummyMLP(d, h)


class _DummyModel(nn.Module):
    def __init__(self, L: int = 2, d: int = 16, h: int = 32):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyLayer(d, h) for _ in range(L)])


class TestMaskedConceptMole(unittest.TestCase):
    def test_exact_zero_delta_forward_backward_and_peft_export(self):
        torch.manual_seed(0)
        m = _DummyModel(L=2, d=16, h=32)
        mask = torch.zeros(2, 32)
        mask[0, ::2] = 1.0  # even trainable, odd frozen
        mask[1, 1::2] = 1.0  # odd trainable, even frozen

        wrappers, targets = attach_concept_mole(
            m, num_experts=1, lora_r=4, lora_alpha=8,
            target_modules=["gate_proj", "up_proj", "down_proj"],
            init_b_std=0.1, neuron_mask=mask,
        )
        g = torch.ones(1)
        x = torch.randn(2, 5, 16)
        with active_mole_gates(g):
            # Frozen rows of gate_proj and up_proj produce exact 0 delta
            yg0 = m.model.layers[0].mlp.gate_proj(x) - m.model.layers[0].mlp.gate_proj.base(x)
            yu0 = m.model.layers[0].mlp.up_proj(x) - m.model.layers[0].mlp.up_proj.base(x)
            self.assertEqual(yg0[:, :, 1::2].abs().max().item(), 0.0)
            self.assertEqual(yu0[:, :, 1::2].abs().max().item(), 0.0)
            self.assertGreater(yg0[:, :, ::2].abs().max().item(), 1e-4)

            # Input activated ONLY on frozen columns of down_proj produces exact 0 delta
            u_frozen = torch.zeros(2, 5, 32)
            u_frozen[:, :, 1::2] = 1.0
            yd0 = m.model.layers[0].mlp.down_proj(u_frozen) - m.model.layers[0].mlp.down_proj.base(u_frozen)
            self.assertEqual(yd0.abs().max().item(), 0.0)

            # Backward gradient on frozen columns/rows must be identically 0.0
            loss = (
                m.model.layers[0].mlp.gate_proj(x).pow(2).sum()
                + m.model.layers[0].mlp.down_proj(torch.randn(2, 5, 32)).pow(2).sum()
            )
            loss.backward()
        self.assertEqual(m.model.layers[0].mlp.gate_proj.lora_B[0].grad[1::2, :].abs().max().item(), 0.0)
        self.assertEqual(m.model.layers[0].mlp.down_proj.lora_A[0].grad[:, 1::2].abs().max().item(), 0.0)

        # Exported PEFT safetensor has exact 0.0 on all frozen neurons
        with tempfile.TemporaryDirectory() as td:
            ed = export_lossless_mole_adapters(
                wrappers, "dummy", Path(td), target_modules=targets,
                num_experts=1, lora_r=4, lora_alpha=8,
            )[0]
            chk = verify_exact_zero_delta_on_frozen(ed, mask)
            self.assertEqual(chk["max_frozen_abs"], 0.0)
            self.assertEqual(chk["checked_layers"], 6)


if __name__ == "__main__":
    unittest.main()
