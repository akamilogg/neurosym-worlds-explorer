"""Unit tests for v6 Unified Spiral:
  1. Multi-colony routing fix in `ConceptBlockSteerer._resolve_key`
  2. Backward high-entropy pivot detection, validation features & compaction prompts (`entropy_pivots.py`)
  3. Unified mobile seed-code explorer over 100% host patches (`SharedProceduralBasis`,
     `MobileSeedCodeExplorerOrgan`, epigenetic inheritance, 3D layer migration, `recombine_worlds`,
     multi-world stacked REM + `.colony` export & manifest check)
  4. Retrocompatible `SeedCodeSymbiontColony` with extended `d_glob_single=34, d_glob_commit=43`
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_serving import load_colony_manifest
from colony_serving.vllm_plugin import ConceptBlockSteerer, encode_colony_request_id
from colony_world.v3 import (
    ConceptBlockMTPDecoder,
    ConceptMTPConfig,
    D_ENT_VAL,
    MobileExplorerConfig,
    MobileSeedCodeExplorerOrgan,
    MultiWorldREMConfig,
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    SharedProceduralBasis,
    build_compaction_prompt,
    compute_token_entropy_from_logits,
    compute_token_entropy_from_topk,
    evolve_multiworld_mobile_explorers_rem,
    extract_backward_high_entropy_pivots,
    extract_entropy_validation_features,
    extract_pivot_snippets,
    recombine_worlds,
)
from colony_world.v3.cascade_retina_v2 import (
    CASCADE_GREEN,
    CASCADE_RED,
    CASCADE_YELLOW_COMMIT,
    CASCADE_YELLOW_TO_RED,
)
from colony_world.v3.concept_mole import (
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
)
from colony_world.v3.v6_cascade import decide_cascade_state, tail_agreement_score


def _make_synthetic_full_pool(L: int, n_res_p: int, n_mlp_p: int, domains: list[str], *, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    P_r, P_m, M_sc, D_c = 16, 16, 4, 16
    Q, T = len(domains), 3
    h_ssm = (torch.randn(Q, T, L, M_sc, n_res_p, P_r, generator=g) * 0.3).to(torch.bfloat16)
    x_mlp = (torch.randn(Q, T, L, n_mlp_p, P_m, generator=g) * 0.3).to(torch.bfloat16)
    h_nrm = torch.full((Q, T, L), 1.5)
    c_host = F.normalize(torch.randn(Q, T, D_c, generator=g), dim=-1)
    beat_mask = torch.ones(Q, T, dtype=torch.bool)
    W_dream = torch.eye(D_c) * 0.8 + 0.05 * torch.randn(D_c, D_c, generator=g)
    P_full = (torch.randn(L, n_mlp_p, P_m, D_c, generator=g) * 0.15).to(torch.bfloat16)
    fail_refs = []
    for qi, dom in enumerate(domains):
        ep = F.normalize(torch.randn(T, D_c, generator=g), dim=-1)
        en = F.normalize(c_host[qi] + 0.1 * torch.randn(T, D_c, generator=g), dim=-1)
        base_cb = float((ep @ c_host[qi].T).max(dim=-1).values.mean().item() - (en @ c_host[qi].T).max(dim=-1).values.mean().item())
        fail_refs.append((qi, dom, ep, en, base_cb))
    return dict(
        h_ssm=h_ssm, x_mlp=x_mlp, h_nrm=h_nrm, c_host=c_host, beat_mask=beat_mask,
        domains=domains, fail_refs=fail_refs, W_dream=W_dream, P_full=P_full,
        L=L, M_sc=M_sc, n_res_p=n_res_p, n_mlp_p=n_mlp_p, P_r=P_r, P_m=P_m,
        meta=dict(Q=Q, T_max=T, concept_dim=D_c, cos_persist=0.5, cos_dream=0.7, mem_gb=0.01),
    )


class TestV6UnifiedSpiral(unittest.TestCase):
    def test_concept_block_steerer_multi_colony_routing(self):
        steerer = ConceptBlockSteerer(
            {"es_c0": {"dummy": 1}, "es_c1": {"dummy": 2}, "es_c2": {"dummy": 3}},
            layer_idx=18, chunk_size=6, beta=0.05, default_colony_key="es_c0",
        )
        meta = SimpleNamespace(token_colony_ids=[None, None, None])
        self.assertEqual(steerer._resolve_key(meta, encode_colony_request_id("es_c0", 1.0, 10, "r0"), 0), "es_c0")
        self.assertEqual(steerer._resolve_key(meta, encode_colony_request_id("es_c2", 1.0, 10, "r2"), 1), "es_c2")
        self.assertEqual(steerer._resolve_key(meta, encode_colony_request_id(None, 0.0, 10, "cl"), 2), "es_c0")

    def test_entropy_computation_and_backward_pivots(self):
        lp_dict = [{0: math.log(0.5), 1: math.log(0.5)}, {0: 0.0}]
        h_topk = compute_token_entropy_from_topk(lp_dict)
        self.assertAlmostEqual(float(h_topk[0].item()), math.log(2.0), places=4)
        self.assertAlmostEqual(float(h_topk[1].item()), 0.0, places=4)

        h_log = compute_token_entropy_from_logits(torch.tensor([[0.0, 0.0], [100.0, 0.0]]))
        self.assertAlmostEqual(float(h_log[0].item()), math.log(2.0), places=4)
        self.assertAlmostEqual(float(h_log[1].item()), 0.0, places=4)

        ent = torch.cat([torch.full((8,), 0.2), torch.full((8,), 2.4), torch.full((16,), 0.1)])
        concepts = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.99, 0.05], [0.0, 0.98, 0.08]])
        piv = extract_backward_high_entropy_pivots(list(range(32)), ent, concepts, lcp=4, chunk_size=8, top_m=1)
        self.assertEqual(piv["pivot_beat_indices"], [1])
        self.assertAlmostEqual(float(piv["token_weights"].mean().item()), 1.0, places=4)
        self.assertGreater(float(piv["token_weights"][8:16].mean().item()), float(piv["token_weights"][16:32].mean().item()))

    def test_entropy_validation_features_and_compaction_prompt(self):
        f_empty = extract_entropy_validation_features(torch.zeros(0))
        self.assertEqual(f_empty.shape, (D_ENT_VAL,))
        self.assertTrue(torch.isfinite(f_empty).all())

        fc = extract_entropy_validation_features(torch.cat([torch.full((8,), 0.3), torch.full((8,), 2.5), torch.full((16,), 0.15)]), chunk_size=8)
        ff = extract_entropy_validation_features(torch.full((32,), 1.5), chunk_size=8)
        self.assertGreater(float(fc[6].item()), float(ff[6].item()))
        self.assertLess(float(fc[7].item()), float(ff[7].item()))

        fake_tok = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(str(x) for x in ids))
        prompt = build_compaction_prompt("What is 2+2?", extract_pivot_snippets(fake_tok, list(range(20)), [(4, 8)]))
        self.assertIn("Key reasoning pivots", prompt)

    def test_mobile_explorer_migration_recombination_and_multiworld_rem(self):
        L, n_rp, n_mp = 6, 4, 8
        mcfg = MobileExplorerConfig(
            n_agents=16, code_dim=12, n_init_species=4, P_r=16, P_m=16,
            Dh=4, Dk=4, Dm=4, R=2, life_steps=2, migrate_prob=0.9,
        )
        basis = SharedProceduralBasis(mcfg, seed=13, device="cpu")
        evo_pool = _make_synthetic_full_pool(L, n_rp, n_mp, ["math", "math", "code", "code"], seed=1)
        gate_pool = _make_synthetic_full_pool(L, n_rp, n_mp, ["math", "code"], seed=2)

        # 1. Lifetime learning + epigenetic inheritance + 3D migration across ALL layers & patches
        w0 = MobileSeedCodeExplorerOrgan(basis, L=L, n_res_patches=n_rp, n_mlp_patches=n_mp, seed=1, device="cpu")
        w1 = MobileSeedCodeExplorerOrgan(basis, L=L, n_res_patches=n_rp, n_mlp_patches=n_mp, seed=2, device="cpu")
        init_lays = w0.layer_idx.clone()
        init_birth = w0.code_birth.clone()
        with torch.no_grad():
            w0.code.copy_((w0.code_birth + 0.3).clamp(-1.0, 1.0))
        ev0 = w0.evaluate(evo_pool, need_credit=True)
        self.assertEqual(ev0["credit"].shape, (16,))
        stats = w0.replicate_generation(ev0["credit"], rng=torch.Generator().manual_seed(99))
        self.assertGreater(stats["migrated"], 0)
        self.assertFalse(torch.equal(w0.code_birth, init_birth))
        # At least one coordinate moved across agents/layers or patches
        self.assertTrue(
            (not torch.equal(w0.layer_idx, init_lays)) or stats["migrated"] > 0
        )

        # 2. Cross-world recombination in shared seed space
        child = recombine_worlds([(w0, ev0["credit"]), (w1, torch.ones(16))], basis, seed=55, device="cpu")
        self.assertEqual(child.basis, basis)
        self.assertEqual(child.N, 16)
        self.assertEqual(child.code_birth.shape, (16, 12))

        # 3. Full multi-world Round 1 -> Top-2 -> Round 2 recombined -> export valid `.colony` bundles
        rc = MultiWorldREMConfig(
            n_worlds_r1=4, top_k_winners=2, n_mosaics_r2=1,
            gens_per_epoch_r1=1, gens_per_epoch_r2=1,
            schedule_r1=("joint", "single", "joint"),
            schedule_r2=("joint", "single"),
            explorer=mcfg,
        )
        with tempfile.TemporaryDirectory() as td:
            res = evolve_multiworld_mobile_explorers_rem(evo_pool, gate_pool, out_dir=Path(td), cfg=rc, device="cpu")
            self.assertEqual(len(res["champions"]), 2)
            self.assertTrue((Path(td) / "phase1_world_pool.pt").exists())
            for ch in res["champions"]:
                self.assertTrue(math.isfinite(ch["gate_score"]), f"Non-finite gate_score in {ch}")
                self.assertTrue(math.isfinite(ch["gate_cb_gain"]), f"Non-finite gate_cb_gain in {ch}")
                bp = Path(ch["bundle_path"])
                self.assertTrue(bp.exists())
                mf = load_colony_manifest(bp)
                self.assertEqual(mf["arch"], "v3_ssm_graph")
                self.assertEqual(mf["n_alive"], 16)

    def test_seed_code_day_colony_extended_dglob(self):
        layers = [4, 12, 18, 27]
        col = SeedCodeSymbiontColony(
            layers,
            cfg=SeedCodeColonyConfig(
                inheritance="epigenetic_0.5", n_agents=16, code_dim=8, n_init_species=4,
                n_generations=2, life_steps=2, d_glob_single=34, d_glob_commit=43,
            ),
        )
        Q, M = 12, 3
        Xs = torch.randn(Q, len(layers) * 4, 16)
        Xg = torch.randn(Q, 34)
        yf = torch.tensor([i % 2 == 0 for i in range(Q)], dtype=torch.bool)
        Xsc = torch.randn(Q, M, len(layers) * 4, 16)
        Xgc = torch.randn(Q, M, 43)
        yo = torch.zeros(Q, M, dtype=torch.bool)
        yo[:, 1] = True
        col.evolve_generations(Xs, Xg, yf, Xsc, Xgc, yo, device="cpu")
        col.prune_top_k_layers(2, 2)
        with tempfile.TemporaryDirectory() as td:
            p = col.save(Path(td) / "day_ext.pt")
            reloaded = SeedCodeSymbiontColony.load(p)
            self.assertEqual(reloaded.d_glob_single, 34)
            self.assertEqual(reloaded.d_glob_commit, 43)
            sc, _ = reloaded.score_trigger(Xs, Xg, use_birth_seed=True, device="cpu")
            _, pick = reloaded.select_candidate(Xsc, Xgc, use_birth_seed=True, device="cpu")
            self.assertEqual(sc.shape, (Q,))
            self.assertEqual(pick.shape, (Q,))

    def test_cascade_states_and_concept_mole_export_cpu(self):
        # 1. Pure 3-state Green/Yellow/Red cascade + Ley 18 silence override
        self.assertEqual(decide_cascade_state(True, 99.0, 0.2, 0.8), CASCADE_GREEN)
        self.assertEqual(decide_cascade_state(False, 0.1, 0.2, 0.8), CASCADE_GREEN)
        self.assertEqual(decide_cascade_state(False, 0.5, 0.2, 0.8, yellow_consensus=0.7, tau_y_commit=0.45), CASCADE_YELLOW_COMMIT)
        self.assertEqual(decide_cascade_state(False, 0.5, 0.2, 0.8, yellow_consensus=0.2, tau_y_commit=0.45), CASCADE_YELLOW_TO_RED)
        self.assertEqual(decide_cascade_state(False, 0.9, 0.2, 0.8), CASCADE_RED)
        self.assertGreater(tail_agreement_score([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]), 0.9)
        self.assertLess(tail_agreement_score([1, 2, 3, 4, 5], [10, 11, 12, 13, 14]), 0.1)

        # 2. Mini CPU transformer block with Concept-MoLE wrappers + lossless adapter export
        class _MiniLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = torch.nn.Module()
                self.mlp.down_proj = torch.nn.Linear(16, 16, bias=False)
            def forward(self, x):
                return self.mlp.down_proj(x)

        class _MiniModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([_MiniLayer(), _MiniLayer()])
            def forward(self, x):
                for l in self.model.layers:
                    x = l(x)
                return x

        m = _MiniModel()
        wrappers, targets = attach_concept_mole(m, num_experts=4, lora_r=4, lora_alpha=8)
        self.assertEqual(targets, ["down_proj"])
        self.assertEqual(len(wrappers), 2)
        x = torch.randn(2, 16)
        with active_mole_gates(None):
            y0 = m(x)
        g = torch.tensor([1.0, 0.0, 0.0, 0.0])
        with active_mole_gates(g):
            y1 = m(x)
        self.assertEqual(y0.shape, y1.shape)
        with tempfile.TemporaryDirectory() as td:
            exp_dirs = export_lossless_mole_adapters(
                wrappers, "mini_base", Path(td) / "adapters",
                target_modules=targets, num_experts=4, lora_r=4, lora_alpha=8,
            )
            self.assertEqual(len(exp_dirs), 4)
            for k in range(4):
                self.assertTrue((exp_dirs[k] / "adapter_model.safetensors").exists())
                self.assertTrue((exp_dirs[k] / "adapter_config.json").exists())

    def test_concept_block_mtp_decoder_and_es_integration(self):
        D_host, V, K, T = 32, 64, 4, 3
        mc = ConceptMTPConfig(d_host=D_host, d_dec=32, n_heads=4, n_layers=1, chunk_size=K)
        dec = ConceptBlockMTPDecoder(mc)
        ew = torch.randn(V, D_host) * 0.1
        lw = torch.randn(V, D_host) * 0.1
        hp = [torch.randn(6, D_host), torch.randn(4, D_host)]
        c_seq = torch.randn(2, T, D_host)
        bm = torch.ones(2, T, dtype=torch.bool)
        ids_cau = dec.decode_batch(hp, c_seq, bm, [1, 2], ew, lw, eos_id=0, mode="causal_beat")
        ids_par = dec.decode_batch(hp, c_seq, bm, [1, 2], ew, lw, eos_id=0, mode="parallel_mtp")
        self.assertEqual(len(ids_cau), 2)
        self.assertEqual(len(ids_par), 2)
        self.assertGreater(len(ids_cau[0]), 0)
        self.assertGreater(len(ids_par[0]), 0)

        with tempfile.TemporaryDirectory() as td:
            sp = dec.save(Path(td) / "mtp.pt", metrics=dict(acc=0.5))
            dec2 = ConceptBlockMTPDecoder.load(sp)
            ids_cau2 = dec2.decode_batch(hp, c_seq, bm, [1, 2], ew, lw, eos_id=0, mode="causal_beat")
            self.assertEqual(ids_cau, ids_cau2)

            # End-to-end ES multi-world integration with verifiable MTP dream reward + exact c_raw lift!
            L, n_rp, n_mp = 4, 2, 4
            evo_p = _make_synthetic_full_pool(L, n_rp, n_mp, ["math", "code"], seed=1)
            gate_p = _make_synthetic_full_pool(L, n_rp, n_mp, ["math", "code"], seed=2)
            for pl in (evo_p, gate_p):
                pl["U_c"] = torch.linalg.qr(torch.randn(D_host, 16), mode="reduced")[0]
                pl["c_raw"] = torch.randn(2, pl["c_host"].shape[1], D_host, dtype=torch.float16)
                pl["s_proj"] = torch.ones(2, pl["c_host"].shape[1], 1, dtype=torch.float32)
                pl["mu_q"] = torch.zeros(2, D_host)
                pl["s_c"] = 1.0
                pl["h_prompts"] = hp
                pl["prompt_last_ids"] = [1, 2]
                pl["qids"] = ["q0", "q1"]
                pl["answers"] = ["ok", "ok"]
                pl["verifiers"] = ["dummy", "dummy"]
                pl["had_pos_ref"] = [True, False]
                pl["prompt_ids_list"] = [[1, 2], [3, 4]]

            mtp_ctx = dict(
                decoder=dec, embed_weight=ew, lm_head_weight=lw,
                tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "ok"),
                eos_id=0, verify_fn=lambda txt, ans, ver: txt == ans, mode="causal_beat", w_verify=1.0,
            )
            ecfg = MobileExplorerConfig(n_agents=8, code_dim=8, n_init_species=2, P_r=16, P_m=16, Dh=4, Dk=4, Dm=4, R=2, life_steps=1)
            rc = MultiWorldREMConfig(n_worlds_r1=2, top_k_winners=2, n_mosaics_r2=0, gens_per_epoch_r1=1, gens_per_epoch_r2=1,
                                     schedule_r1=("joint",), schedule_r2=("joint",), explorer=ecfg)
            res = evolve_multiworld_mobile_explorers_rem(evo_p, gate_p, out_dir=Path(td), cfg=rc, mtp_ctx=mtp_ctx, device="cpu")
            self.assertEqual(len(res["dream_mtp_rescues_evo"]), 2)
            self.assertEqual(len(res["dream_mtp_rescues_gate"]), 2)


if __name__ == "__main__":
    unittest.main()
