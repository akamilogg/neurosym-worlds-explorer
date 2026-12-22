"""Unit tests for v5 Granite-4.0-H-Tiny W4A16 trainer, Mamba-2+MoE Retina, and CascadeV5."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from colony_world.v3.granite_w4a16_trainer import (
    GraniteSurgicalLoRA,
    W4A16ParallelExperts,
    active_granite_lora,
    attach_granite_surgical_lora,
    dequant_w4_sym_g32,
    fast_einsum_mamba_forward,
    granite_exact_kl_and_router_kl,
    granite_weighted_nll,
    load_surgical_lora,
    merge_granite_lora_to_vllm_dir,
    pack_w4_sym_g32,
    save_surgical_lora,
)
from colony_world.v3.mamba_moe_retina import (
    CascadeV5,
    MambaLey18Guard,
    MambaMoEOrgan1A,
    SelectorV5,
    StackedMambaMoEOrgan1A,
    extract_selector_v5_features,
    extract_stage1_bundle,
)


class TestGraniteW4A16Trainer(unittest.TestCase):
    def test_w4_pack_dequant_and_autograd_backward(self) -> None:
        torch.manual_seed(0)
        E, O, I = 3, 64, 128
        w_dense = torch.randn(E, O, I) * 0.2
        exp_mod = W4A16ParallelExperts(E, O, I)
        w_deq = []
        for e in range(E):
            pk, sc = pack_w4_sym_g32(w_dense[e])
            exp_mod.w_packed[e].copy_(pk)
            exp_mod.w_scale[e].copy_(sc.to(exp_mod.w_scale.dtype))
            w_deq.append(dequant_w4_sym_g32(exp_mod.w_packed[e], exp_mod.w_scale[e], torch.float32))
        w_deq_t = torch.stack(w_deq, dim=0)

        x = torch.randn(5, I, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        sizes = [2, 0, 3]
        y = exp_mod(x, sizes)
        y_ref = torch.cat([F.linear(x_ref[:2], w_deq_t[0]), F.linear(x_ref[2:], w_deq_t[2])], dim=0)
        self.assertLess((y - y_ref).abs().max().item(), 1e-5)

        loss = (y * torch.linspace(0.5, 1.5, O)).sum()
        loss.backward()
        loss_ref = (y_ref * torch.linspace(0.5, 1.5, O)).sum()
        loss_ref.backward()
        self.assertLess((x.grad - x_ref.grad).abs().max().item(), 1e-5)

    def test_fast_einsum_mamba_matches_hf_torch_forward(self) -> None:
        from transformers.models.granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
        from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridMambaLayer

        torch.manual_seed(1)
        cfg = GraniteMoeHybridConfig(
            hidden_size=64, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
            num_experts_per_tok=2, shared_intermediate_size=64,
            mamba_n_heads=4, mamba_d_head=16, mamba_n_groups=1, mamba_d_state=16,
            mamba_d_conv=4, mamba_chunk_size=128, mamba_expand=1,
            layer_types=["mamba", "attention"],
        )
        lay = GraniteMoeHybridMambaLayer(cfg, layer_idx=0).float()
        x = torch.randn(1, 73, 64, requires_grad=True)
        y_ref = lay.torch_forward(x.detach().clone())
        y_fast = fast_einsum_mamba_forward(lay, x)
        self.assertLess((y_ref - y_fast).abs().max().item(), 1e-4)
        y_fast.pow(2).mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_surgical_lora_kl_router_kl_and_merge_parity(self) -> None:
        from safetensors.torch import save_file
        from transformers.models.granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
        from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridForCausalLM

        torch.manual_seed(2)
        cfg = GraniteMoeHybridConfig(
            vocab_size=128, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, num_local_experts=4,
            num_experts_per_tok=2, shared_intermediate_size=32,
            mamba_n_heads=2, mamba_d_head=16, mamba_n_groups=1, mamba_d_state=16,
            mamba_d_conv=4, mamba_chunk_size=32, mamba_expand=1, logits_scaling=6.0,
            layer_types=["mamba", "attention"],
        )
        model = GraniteMoeHybridForCausalLM(cfg).float()
        inp_ids = torch.randint(0, 128, (1, 16))
        with torch.no_grad():
            l_base = model(input_ids=inp_ids, use_cache=False).logits

        wrappers = attach_granite_surgical_lora(model, r_mlp=4, alpha_mlp=8.0, r_mamba=4, alpha_mamba=8.0, r_router=2, alpha_router=4.0)
        self.assertEqual(len(wrappers), 8)  # 2*(in,out shared) + 1 mamba + 1 attn + 2 router

        # Zero-init B => exact identity AND exact zero KL / router KL!
        with torch.no_grad():
            l_z = model(input_ids=inp_ids, use_cache=False).logits
        self.assertLess((l_base - l_z).abs().max().item(), 1e-6)
        tkl0, rkl0, _ = granite_exact_kl_and_router_kl(model, inp_ids[0, :6].tolist(), inp_ids[0, 6:].tolist(), torch.device("cpu"))
        self.assertLess(abs(float(tkl0)), 1e-5)
        self.assertLess(abs(float(rkl0)), 1e-5)

        # NLL + KL + Router KL backward moves weights & produces positive KL after perturbation
        loss, _ = granite_weighted_nll(model, inp_ids[0, :6].tolist(), inp_ids[0, 6:].tolist(), torch.device("cpu"))
        loss.backward()
        with torch.no_grad():
            for w in wrappers.values():
                w.lora_B.add_(torch.randn_like(w.lora_B) * 0.05)
        tkl1, rkl1, _ = granite_exact_kl_and_router_kl(model, inp_ids[0, :6].tolist(), inp_ids[0, 6:].tolist(), torch.device("cpu"))
        self.assertGreater(float(tkl1), 0.0)
        self.assertGreater(float(rkl1), 0.0)

        # Check active_granite_lora(False) restores exact base logits
        with torch.no_grad(), active_granite_lora(False):
            l_off = model(input_ids=inp_ids, use_cache=False).logits
        self.assertLess((l_base - l_off).abs().max().item(), 1e-6)

        # Save/load & shard-merge parity
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src"
            lora_dir = Path(td) / "lora"
            out_dir = Path(td) / "out"
            src_dir.mkdir()
            base_sd = {}
            for k, v in model.state_dict().items():
                if ".lora_" in k:
                    continue
                nk = k.replace(".base.weight", ".weight").replace(".base.bias", ".bias")
                base_sd[nk] = v.detach().cpu().float().contiguous()
            save_file(base_sd, str(src_dir / "model-00001-of-00001.safetensors"))
            (src_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in base_sd}}), encoding="utf-8"
            )
            save_surgical_lora(wrappers, lora_dir)
            meta = merge_granite_lora_to_vllm_dir(src_dir, lora_dir, out_dir, alpha_scale=0.5)
            self.assertEqual(meta["n_merged_tensors"], 8)
            self.assertGreater(meta["max_delta_norm"], 0.0)

            # Verify merged weights match scaled delta directly
            from safetensors.torch import load_file
            merged_sd = load_file(str(out_dir / "model-00001-of-00001.safetensors"))
            for key, w in wrappers.items():
                dw = (w.lora_B @ w.lora_A) * (w.scaling * 0.5)
                expected = w.base.weight.detach().float() + dw.detach().float()
                self.assertLess((merged_sd[f"{key}.weight"] - expected).abs().max().item(), 1e-5)

            # Verify Hybrid-Night ES component_scales + mamba_dt_bias_delta merge parity
            out_es = Path(td) / "out_es"
            comp_sc = dict(mlp_early=0.25, mlp_late=0.75, mamba_early=0.4, mamba_late=0.6, attn=0.9, router=0.1)
            dt_sh = dict(early=0.05, late=-0.03)
            meta_es = merge_granite_lora_to_vllm_dir(
                src_dir, lora_dir, out_es, component_scales=comp_sc, mamba_dt_bias_delta=dt_sh, num_layers=2,
            )
            self.assertEqual(meta_es["n_merged_tensors"], 8)
            self.assertEqual(meta_es["n_dt_shifted"], 1)  # layer 0 is mamba, layer 1 is attention
            es_sd = load_file(str(out_es / "model-00001-of-00001.safetensors"))
            dt_base = base_sd["model.layers.0.mamba.dt_bias"]
            self.assertLess((es_sd["model.layers.0.mamba.dt_bias"] - (dt_base + 0.05)).abs().max().item(), 1e-5)
            for key, w in wrappers.items():
                if ".router." in key:
                    sc = 0.1
                elif ".self_attn." in key:
                    sc = 0.9
                elif ".mamba." in key:
                    sc = 0.4
                elif "layers.0.shared_mlp." in key:
                    sc = 0.25
                else:
                    sc = 0.75
                dw = (w.lora_B @ w.lora_A) * (w.scaling * sc)
                expected = w.base.weight.detach().float() + dw.detach().float()
                self.assertLess((es_sd[f"{key}.weight"] - expected).abs().max().item(), 1e-5)

            # Roundtrip load_surgical_lora
            load_surgical_lora(wrappers, lora_dir)


class TestMambaConceptDreamAndSteerer(unittest.TestCase):
    def test_dream_surrogate_coherence_es_colony_and_backward_weights(self) -> None:
        from colony_world.v3.mamba_concept_dream import (
            ESConceptColony,
            MambaConceptDreamSurrogate,
            compute_backward_discovery_weights,
            evolve_colony_in_surrogate,
        )

        torch.manual_seed(11)
        D_h, D_m, D_r = 32, 24, 16
        # Synthetic coherent linear-Markov concept trajectories with gentle transition rotation
        A_h = torch.eye(D_h) * 0.90 + 0.05 * torch.randn(D_h, D_h) / (D_h ** 0.5)
        rows = []
        for i in range(30):
            K = 8
            h = torch.randn(D_h)
            m = torch.randn(D_m)
            r = F.softmax(torch.randn(D_r), dim=-1)
            hs, ms, rs = [], [], []
            for _ in range(K):
                hs.append(h)
                ms.append(m)
                rs.append(r)
                h = h @ A_h + 0.05 * torch.randn(D_h)
                m = 0.92 * m + 0.08 * h[:D_m]
                r = F.softmax(torch.log(r.clamp_min(1e-4)) + 0.05 * torch.randn(D_r), dim=-1)
            rows.append(dict(
                cands=[dict(
                    concepts={26: torch.stack(hs)},
                    mamba={30: dict(beat_hn=torch.stack(ms)[:, :8], beat_sc=torch.stack(ms)[:, 8:16], beat_sh=torch.stack(ms)[:, 16:24])},
                    moe={30: dict(beat_probs=torch.stack(rs))},
                )]
            ))

        sur = MambaConceptDreamSurrogate.fit_from_rows(
            rows, concept_layer=26, mamba_layer=30, moe_layer=30, d_c=16, d_s=8, d_r=8, ridge_lam=5.0,
        )
        self.assertGreater(sur.coherence_metrics["cos_mamba_moe_aug"], 0.80)

        # Build synthetic fail pairs (neg vs shifted pos), ok trajs, and C trajs
        fail_pairs = []
        for i in range(6):
            zn = sur.encode_cand(rows[i]["cands"][0])
            zp = zn.clone()
            zp[:, :16] = zp[:, :16] + 0.6
            fail_pairs.append((zn, zp))
        ok_trajs = [sur.encode_cand(rows[i]["cands"][0]) for i in range(6, 12)]
        c_trajs = [sur.encode_cand(rows[i]["cands"][0]) * 2.0 for i in range(12, 16)]

        col = evolve_colony_in_surrogate(
            sur, fail_pairs, ok_trajs, c_trajs,
            d_hid=16, max_step=0.35, n_pop=24, n_gens=15, horizon=4, sigma=0.08, lr=0.08, seed=3,
        )
        self.assertGreater(col.meta["final_fit"], col.meta["init_fit"])
        payload = col.to_steerer_payload()
        col2 = ESConceptColony.from_payload(payload)
        self.assertEqual(col2.d_z, sur.d_z)

        # Backward discovery weights peak at a high-entropy + high-Mamba-jump pivot beat
        proprio = torch.ones(36, 3) * 0.2
        proprio[18:24, 0] = 3.5  # high entropy pivot beat #3
        m_dyn = torch.zeros(6, 6)
        m_dyn[3, 3] = 2.5  # strong Mamba jump at beat #3
        m_dyn[:, 4] = 0.95
        m_dyn[3, 4] = 0.1
        w = compute_backward_discovery_weights(36, lcp=6, proprio=proprio, mamba_beat_dyn=m_dyn, chunk_size=6)
        self.assertEqual(len(w), 36)
        self.assertAlmostEqual(sum(w) / len(w), 1.0, places=2)
        self.assertGreater(w[20], w[2])  # pivot beat weighted higher than early prefix

    def test_concept_block_steerer_zero_beta_identity_and_perturbation(self) -> None:
        from types import SimpleNamespace
        from colony_serving.vllm_plugin import ConceptBlockSteerer

        torch.manual_seed(5)
        d_h, d_c, d_z, d_hid = 16, 8, 12, 8
        n_p = d_z * d_hid + d_hid + d_hid * d_c + d_c + d_hid + 1
        th = torch.randn(n_p) * 0.3
        th[-1] = 1.0  # active gate
        payload = dict(
            d_z=d_z, d_c=d_c, d_hid=d_hid, max_step=0.35, theta=th,
            surrogate_proj=dict(mu_c=torch.zeros(d_h), U_c=torch.eye(d_h, d_c), scale_c=1.0),
        )
        meta = SimpleNamespace(token_colony_ids=["es_c0", "es_c0"], token_req_ids=["r1", "r2"], req_is_decode={"r1": True, "r2": False})
        h = torch.randn(2, d_h)

        # beta=0.0 => strictly None (bit-identical host!)
        st0 = ConceptBlockSteerer({"es_c0": payload}, layer_idx=2, chunk_size=6, beta=0.0)
        self.assertIsNone(st0.maybe_steer(meta, h))

        # beta=0.08 => steers decode token r1, leaves prefill token r2 untouched!
        st = ConceptBlockSteerer({"es_c0": payload}, layer_idx=2, chunk_size=6, beta=0.08)
        h_out = st.maybe_steer(meta, h)
        self.assertIsNotNone(h_out)
        self.assertGreater((h_out[0] - h[0]).abs().max().item(), 1e-4)
        self.assertEqual((h_out[1] - h[1]).abs().max().item(), 0.0)
        self.assertEqual(st.n_blocks_steered, 1)
        # Next decode step reuses cached block delta (no extra block count!)
        _ = st.maybe_steer(meta, h)
        self.assertEqual(st.n_blocks_steered, 1)
        st.release_request("r1")


class TestMambaMoERetina(unittest.TestCase):
    def _fake_cand(self, ok: bool, shift: float, *, c_style: bool = False) -> dict:
        d = 16
        base_h = torch.zeros(d); base_h[0] = 1.0 if c_style else 0.0; base_h[1] = 0.0 if c_style else 1.0
        base_m = torch.zeros(16); base_m[0] = 1.0 if c_style else 0.0; base_m[1] = 0.0 if c_style else 1.0
        concepts = {l: (base_h.unsqueeze(0) + 0.05 * torch.randn(4, d) + shift * 0.1) for l in (6, 12, 17, 20, 26, 32, 39)}
        mamba = {
            l: {
                "prompt_end": (torch.ones(8) + shift, base_m + 0.02 * torch.randn(16), torch.ones(8), torch.zeros(6)),
                "final": (torch.ones(8) + shift, base_m + 0.02 * torch.randn(16), torch.ones(8), torch.tensor([1.0 + shift, 2.0, 0.1, 0.05 + shift, 0.9, 0.9])),
                "beat_dyn": torch.tensor([[1.0 + shift, 2.0, 0.1, 0.05 + shift, 0.9, 0.9]] * 4),
            }
            for l in (10, 20, 30, 39)
        }
        moe = {
            l: {
                "prompt_end_probs": F.softmax(torch.randn(16), dim=-1),
                "mean_probs": F.softmax(torch.randn(16), dim=-1),
                "beat_dyn": torch.tensor([[3.5 + shift, 0.1, 0.4, 0.2 + shift]] * 4),
            }
            for l in (10, 20, 30, 39)
        }
        return dict(
            ok=ok,
            proprio=torch.tensor([[0.1 + 0.2 * shift, 0.2, 0.3, 0.4, 0.5, 0.6]] * 6),
            concepts=concepts,
            mamba=mamba,
            moe=moe,
            tail_ids=[10, 20, 30, 40, 50, 60] if ok else [1, 2, 3, 4, 5, 6],
        )

    def test_guard_fail_closed_and_cascade_roundtrip(self) -> None:
        torch.manual_seed(7)
        c_rows = [dict(max_tok=64, cands=[self._fake_cand(True, 0.0, c_style=True)]) for _ in range(20)]
        guard = MambaLey18Guard.fit_from_rows(c_rows, h_layers=(20, 26), m_layers=(20, 30), margin=0.02)

        # Fail-closed checks
        self.assertTrue(guard.is_silenced(None, None, None)[0])
        self.assertTrue(guard.is_silenced({}, {}, torch.zeros(1, 6))[0])
        bad_c = {20: torch.zeros(2, 16), 26: torch.zeros(2, 16)}
        self.assertTrue(guard.is_silenced(bad_c, c_rows[0]["cands"][0]["mamba"], torch.zeros(1, 6))[0])
        # C row silenced; reasoning row clear
        self.assertTrue(guard.is_silenced(c_rows[0]["cands"][0]["concepts"], c_rows[0]["cands"][0]["mamba"], c_rows[0]["cands"][0]["proprio"])[0])
        r0 = self._fake_cand(False, 0.8, c_style=False)
        self.assertFalse(guard.is_silenced(r0["concepts"], r0["mamba"], r0["proprio"])[0])

        # Fit Organ 1A, SelectorV5, CascadeV5 and roundtrip save/load
        cl, ml, rl = [6, 12, 17, 20, 26, 32, 39], [10, 20, 30, 39], [10, 20, 30, 39]
        pool_rows = []
        for i in range(40):
            dok = (i % 2 == 0)
            sh = 0.0 if dok else 1.2
            cands = [self._fake_cand(dok, sh)] + [self._fake_cand(True if (not dok and i % 4 == 1) else dok, sh * 0.5) for _ in range(4)]
            pool_rows.append(dict(max_tok=128, cands=cands))

        X_s1 = torch.stack([extract_stage1_bundle(r["cands"][0], 128, cl, ml, rl)["full_mamba_moe"] for r in pool_rows])
        y_fail = torch.tensor([not r["cands"][0]["ok"] for r in pool_rows], dtype=torch.bool)
        y_resc = torch.tensor([(not r["cands"][0]["ok"]) and any(c["ok"] for c in r["cands"][1:]) for r in pool_rows], dtype=torch.bool)
        organ, oof_1a = MambaMoEOrgan1A.fit_with_oof(X_s1, y_fail, y_resc, mode="full_mamba_moe")
        self.assertGreater(organ.oof_metrics["oof_fail_auroc"], 0.80)

        X_sel = torch.stack([extract_selector_v5_features(r["cands"], 128, cl) for r in pool_rows])
        Y_ok = torch.tensor([[c["ok"] for c in r["cands"]] for r in pool_rows], dtype=torch.bool)
        sel, oof_sel = SelectorV5.fit_with_oof(X_sel, Y_ok)
        cas = CascadeV5(guard=guard, organ1a=organ, selector=sel, concept_layers=cl, mamba_layers=ml, moe_layers=rl)
        st = cas.calibrate_oof(pool_rows, oof_1a, oof_sel, max_mean_gens=3.0, c_rows=c_rows)
        self.assertEqual(st["c_alarms"], 0)
        self.assertLessEqual(st["mean_gens"], 3.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cas.pt"
            cas.save(p)
            cas2 = CascadeV5.load(p)
            dec, _, hit = cas2.stage1_decision(c_rows[0]["cands"][0], 64)
            self.assertEqual(dec, "GREEN")
            self.assertTrue(hit)

        # Verify block-wise late-fusion StackedMambaMoEOrgan1A roundtrip
        bundles = [extract_stage1_bundle(r["cands"][0], 128, cl, ml, rl) for r in pool_rows]
        st_org, oof_st = StackedMambaMoEOrgan1A.fit_with_oof(bundles, y_fail, y_resc)
        self.assertEqual(oof_st.shape[0], len(pool_rows))
        self.assertGreater(st_org.oof_metrics["oof_fail_auroc"], 0.80)
        cas_st = CascadeV5(guard=guard, organ1a=st_org, selector=sel, concept_layers=cl, mamba_layers=ml, moe_layers=rl)
        cas_st.calibrate_oof(pool_rows, oof_st, oof_sel, max_mean_gens=3.0, c_rows=c_rows)
        with tempfile.TemporaryDirectory() as td:
            p2 = Path(td) / "cas_st.pt"
            cas_st.save(p2)
            cas_st2 = CascadeV5.load(p2)
            self.assertIsInstance(cas_st2.organ1a, StackedMambaMoEOrgan1A)
            dec2, _, hit2 = cas_st2.stage1_decision(c_rows[0]["cands"][0], 64)
            self.assertEqual(dec2, "GREEN")
            self.assertTrue(hit2)


if __name__ == "__main__":
    unittest.main()
