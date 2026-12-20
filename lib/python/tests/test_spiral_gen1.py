"""Unit tests for Step 4 Spiral Gen 0 -> Gen 1 (weighted RFT, exact chunked KL, alpha scaling, lossless merge)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from colony_world.tools.v4_spiral_gen1 import (
    _export_scaled_lora,
    _merge_lora_to_host_dir,
    _seq_chunked_kl_to_ref,
    _seq_weighted_nll,
)
from colony_world.v3.concept_mole import (
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict(dict(
                attn_proj=nn.Linear(d_model, d_model, bias=False),
                mlp_proj=nn.Linear(d_model, d_model, bias=False),
                norm=nn.LayerNorm(d_model),
            ))
            for _ in range(n_layers)
        ])

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.embed(input_ids)
        for blk in self.layers:
            x = blk["norm"](x + torch.tanh(blk["attn_proj"](x)) + blk["mlp_proj"](x))
        return SimpleNamespace(last_hidden_state=x)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, n_layers: int = 2):
        super().__init__()
        self.model = _TinyBackbone(vocab_size, d_model, n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, use_cache=False):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))

    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(out_dir) / "model.pt")


class _DummyTok:
    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tokenizer.json").write_text("{}", encoding="utf-8")


class TestSpiralGen1(unittest.TestCase):
    def _build(self, init_b_std: float = 0.0):
        torch.manual_seed(17)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = _TinyCausalLM().to(dev)
        wrappers, targets = attach_concept_mole(
            m, num_experts=1, lora_r=4, lora_alpha=8, lora_dropout=0.0, init_b_std=init_b_std,
        )
        return m, wrappers, targets, dev

    def test_01_weighted_nll_exact_parity(self) -> None:
        m, wrappers, _, dev = self._build(init_b_std=0.05)
        prompt = [2, 5, 9, 11]
        resp = [20, 21, 22, 23, 24, 25, 26]
        g = torch.ones(1, device=dev, dtype=torch.float32)

        with active_mole_gates(g):
            got, n_tok = _seq_weighted_nll(
                m, prompt, resp, dev, lcp=3, w_prefix=0.5, w_suffix=1.5, chunk_size=2,
            )
            full = torch.tensor([prompt + resp], device=dev, dtype=torch.long)
            logits = m(full).logits[0, len(prompt) - 1:len(prompt) + len(resp) - 1, :].float()
            targets = full[0, len(prompt):]
            per_tok = F.cross_entropy(logits, targets, reduction="none")
            w = torch.tensor([0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5], device=dev, dtype=torch.float32)
            ref = (per_tok * w).sum() / w.sum()
            got.backward()

        self.assertEqual(n_tok, len(resp))
        self.assertLess(float((got - ref).abs().item()), 1e-5)
        grad_sum = sum(float(p.grad.abs().sum().item()) for wr in wrappers.values() for p in wr.expert_parameters(0) if p.grad is not None)
        self.assertGreater(grad_sum, 0.0)

    def test_02_chunked_kl_to_ref_exact(self) -> None:
        prompt = [1, 4, 8, 12]
        resp = [30, 31, 32, 33, 34, 35]

        # 1. Exact zero-init identity: KL == 0
        m0, _, _, dev = self._build(init_b_std=0.0)
        g = torch.ones(1, device=dev, dtype=torch.float32)
        kl0, n0 = _seq_chunked_kl_to_ref(m0, prompt, resp, dev, g_active=g, chunk_size=2)
        self.assertEqual(n0, len(resp))
        self.assertLess(float(kl0.abs().item()), 1e-6)

        # 2. Perturbed lora_B: exact match to unchunked full-vocab KL + non-zero grads
        m1, wrappers, _, dev = self._build(init_b_std=0.08)
        full = torch.tensor([prompt + resp], device=dev, dtype=torch.long)
        with torch.no_grad(), active_mole_gates(None):
            lg_ref = m1(full).logits[0, len(prompt) - 1:len(prompt) + len(resp) - 1, :].float()
            p_ref = F.softmax(lg_ref, dim=-1)
        with active_mole_gates(g):
            lg_new = m1(full).logits[0, len(prompt) - 1:len(prompt) + len(resp) - 1, :].float()
            kl_ref = F.kl_div(F.log_softmax(lg_new, dim=-1), p_ref, reduction="sum") / float(len(resp))

        kl_got, _ = _seq_chunked_kl_to_ref(m1, prompt, resp, dev, g_active=g, chunk_size=2)
        kl_got.backward()
        self.assertLess(float((kl_got - kl_ref).abs().item()), 1e-4)
        self.assertGreater(float(kl_got.item()), 1e-5)
        grad_sum = sum(float(p.grad.abs().sum().item()) for wr in wrappers.values() for p in wr.expert_parameters(0) if p.grad is not None)
        self.assertGreater(grad_sum, 0.0)

    def test_03_export_scaled_lora(self) -> None:
        _, wrappers, targets, _ = self._build(init_b_std=0.05)
        with tempfile.TemporaryDirectory() as td:
            src = export_lossless_mole_adapters(
                wrappers, "tiny", Path(td) / "ep1",
                target_modules=targets, num_experts=1, lora_r=4, lora_alpha=8,
            )[0]
            dst = _export_scaled_lora(src, Path(td) / "ep1_a050", 0.50)
            sd_s = load_file(str(src / "adapter_model.safetensors"))
            sd_d = load_file(str(dst / "adapter_model.safetensors"))
            self.assertEqual(set(sd_s.keys()), set(sd_d.keys()))
            for k in sd_s:
                if "lora_B" in k:
                    self.assertLess(float((sd_d[k] - sd_s[k] * 0.5).abs().max().item()), 1e-6)
                else:
                    self.assertLess(float((sd_d[k] - sd_s[k]).abs().max().item()), 1e-7)
            self.assertEqual(
                json.loads((src / "adapter_config.json").read_text(encoding="utf-8")),
                json.loads((dst / "adapter_config.json").read_text(encoding="utf-8")),
            )

    def test_04_merge_lora_exact_parity(self) -> None:
        torch.manual_seed(31)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_wrapped = _TinyCausalLM().to(dev)
        base_clean = _TinyCausalLM().to(dev)
        base_clean.load_state_dict(base_wrapped.state_dict())
        wrappers, targets = attach_concept_mole(
            base_wrapped, num_experts=1, lora_r=4, lora_alpha=8, lora_dropout=0.0, init_b_std=0.08,
        )
        with tempfile.TemporaryDirectory() as td:
            adir = export_lossless_mole_adapters(
                wrappers, "tiny", Path(td) / "ep1",
                target_modules=targets, num_experts=1, lora_r=4, lora_alpha=8,
            )[0]
            out_dir = Path(td) / "merged"
            meta = _merge_lora_to_host_dir(
                "tiny", adir, out_dir, alpha_scale=0.5, dtype=torch.float32,
                base_model_obj=base_clean, tokenizer_obj=_DummyTok(),
            )
            self.assertEqual(meta["n_merged_layers"], len(wrappers))
            self.assertLess(meta["parity_max_abs_diff"], 1e-4)
            self.assertTrue((out_dir / "merge_meta.json").exists())


if __name__ == "__main__":
    unittest.main()
