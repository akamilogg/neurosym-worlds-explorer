"""Black-box acceptance & unit tests for Selector v2 (M2, SPEC.md §6.2)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_world.v3.selector_v2 import (  # noqa: E402
    DEFAULT_EMB_LAYERS,
    LAYERS_7,
    CrossAttnSelectorV2,
    SelectorV2Bundle,
    apply_draft_margin,
    extract_selector_v2_features,
    feature_dim_for_layers,
    fit_evo_passing_manifold,
    fit_proprio_type_stats,
    load_selector_v2,
    save_selector_v2,
    strip_eos_tail,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_synthetic_harvest(
    *,
    seed: int = 17,
    q_per_dom: int = 10,
    d_comp: int = 96,
    k_beats: int = 5,
):
    g = torch.Generator().manual_seed(seed)
    doms = ("gsm8k_std", "mmlu_pro")
    s1_by_dom, s2_by_dom = {}, {}
    for d in doms:
        comp_s1 = {li: [] for li in LAYERS_7}
        prop_s1, ok_s1 = [], []
        s2_d = {}
        for i in range(q_per_dom):
            ok_s1.append(i % 2 == 0)
            prop_s1.append(torch.rand(k_beats, 3, generator=g) + 0.1)
            for li in LAYERS_7:
                z = torch.randn(k_beats, d_comp, generator=g)
                norms = torch.linalg.vector_norm(z, dim=-1) + 0.5
                comp_s1[li].append((z.half(), norms.half()))
            cand_props = [torch.rand(k_beats + (m % 3), 3, generator=g) + 0.05 * (m + 1) for m in range(7)]
            cand_comp = {}
            for li in LAYERS_7:
                lst = []
                for m in range(7):
                    z = torch.randn(k_beats + (m % 2), d_comp, generator=g)
                    norms = torch.linalg.vector_norm(z, dim=-1) + 0.5
                    lst.append((z.half(), norms.half()))
                cand_comp[li] = lst
            s2_d[i] = dict(
                ok=[((i + m) % 3 == 0) for m in range(7)],
                proprio=cand_props,
                comp_by_l=cand_comp,
            )
        s1_by_dom[d] = dict(max_tok=256, ok=ok_s1, proprio=prop_s1, comp_by_l=comp_s1)
        s2_by_dom[d] = s2_d
    return s1_by_dom, s2_by_dom


def _make_query_inputs(seed: int = 23, m_cands: int = 8, d_comp: int = 96):
    g = torch.Generator().manual_seed(seed)
    proprios = [torch.rand(4 + (m % 3), 3, generator=g) + 0.05 * m for m in range(m_cands)]
    ntoks = [12 + 5 * m for m in range(m_cands)]
    comp_by_l = {}
    for li in LAYERS_7:
        lst = []
        for m in range(m_cands):
            z = torch.randn(3 + (m % 4), d_comp, generator=g)
            norms = torch.linalg.vector_norm(z, dim=-1) + 0.5
            lst.append((z.half(), norms.half()))
        comp_by_l[li] = lst
    return proprios, comp_by_l, ntoks


def _build_synthetic_bundle(seed: int = 19) -> SelectorV2Bundle:
    s1, s2 = _make_synthetic_harvest(seed=seed)
    evo_idx = {d: list(range(6)) for d in s1}
    man = fit_evo_passing_manifold(s1, s2, evo_idx, layers=LAYERS_7, concept_dim=64, include_s2_passing=True)
    pts = fit_proprio_type_stats(s1, s2, evo_idx)
    torch.manual_seed(seed)
    model = CrossAttnSelectorV2(feature_dim_for_layers(len(LAYERS_7)), len(DEFAULT_EMB_LAYERS), d_model=64, n_heads=4, n_blocks=2)
    extra = CrossAttnSelectorV2(feature_dim_for_layers(len(LAYERS_7)), len(DEFAULT_EMB_LAYERS), d_model=64, n_heads=4, n_blocks=2)
    model.set_norm_stats(torch.randn(260) * 0.1, torch.rand(260) + 0.5)
    extra.set_norm_stats(torch.randn(260) * 0.1, torch.rand(260) + 0.5)
    model.eval()
    extra.eval()
    return SelectorV2Bundle(
        model=model,
        manifold=man,
        proprio_type_stats=pts,
        layers=list(LAYERS_7),
        emb_layers=list(DEFAULT_EMB_LAYERS),
        delta_m8=0.35,
        delta_m3=0.15,
        metadata={"source": "unit_test"},
        extra_models=(extra,),
    )


class TestSelectorV2(unittest.TestCase):
    def test_01_feature_shape_contracts_m8_and_m3(self):
        """Verify exact tensor shapes, dtypes, and validation for M=8 and non-contiguous M=3 subsets."""
        bundle = _build_synthetic_bundle(seed=101)
        self.assertEqual(feature_dim_for_layers(len(LAYERS_7)), 260)

        for cand_ids in ([0, 1, 2, 3, 4, 5, 6, 7], [0, 4, 2], [0, 2, 4]):
            M = len(cand_ids)
            props, comp_by_l, ntoks = _make_query_inputs(seed=31 + M, m_cands=M)
            feats = extract_selector_v2_features(
                props, comp_by_l, LAYERS_7, bundle.manifold, cand_ids,
                ntoks=ntoks, max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
            )
            self.assertEqual(tuple(feats["cand_feats"].shape), (M, 260))
            self.assertEqual(tuple(feats["emb_last"].shape), (M, 4, 96))
            self.assertEqual(tuple(feats["emb_mean"].shape), (M, 4, 96))
            self.assertEqual(tuple(feats["pair_sims"].shape), (M, M, 8))
            self.assertEqual(tuple(feats["cand_ids"].shape), (M,))
            self.assertEqual(tuple(feats["valid_mask"].shape), (M,))
            self.assertEqual(feats["cand_feats"].dtype, torch.float32)
            self.assertEqual(feats["cand_ids"].dtype, torch.int64)
            self.assertEqual(feats["valid_mask"].dtype, torch.bool)
            self.assertTrue(bool(feats["valid_mask"].all().item()))
            for k in ("cand_feats", "emb_last", "emb_mean", "pair_sims"):
                self.assertTrue(bool(torch.isfinite(feats[k]).all().item()), f"Non-finite in {k}")

        with self.assertRaises(ValueError):
            extract_selector_v2_features([], {}, LAYERS_7, bundle.manifold, [])
        with self.assertRaises(ValueError):
            extract_selector_v2_features([None], {}, LAYERS_7, bundle.manifold, [0, 1])
        with self.assertRaises(ValueError):
            extract_selector_v2_features([None, None], {}, LAYERS_7, bundle.manifold, [0, 8])

    def test_02_canonical_cand_ids_and_subset_margin(self):
        """Verify `[0, 3, 1]` vs `[0, 1, 2]` differentiates expert identities and `delta_m3`/`delta_m8` target `cand_id == 0`."""
        bundle = _build_synthetic_bundle(seed=102)
        props, comp_by_l, ntoks = _make_query_inputs(seed=44, m_cands=3)

        f_12 = extract_selector_v2_features(
            props, comp_by_l, LAYERS_7, bundle.manifold, [0, 1, 2],
            ntoks=ntoks, max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
        )
        f_31 = extract_selector_v2_features(
            props, comp_by_l, LAYERS_7, bundle.manifold, [0, 3, 1],
            ntoks=ntoks, max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
        )
        # Identity one-hot slots [22:30] and type-normed proprio [34:42] must distinguish [0, 1, 2] vs [0, 3, 1].
        self.assertEqual(f_12["cand_feats"][1, 22:30].argmax().item(), 1)
        self.assertEqual(f_31["cand_feats"][1, 22:30].argmax().item(), 3)
        self.assertGreater(float((f_12["cand_feats"][1:] - f_31["cand_feats"][1:]).abs().max().item()), 1e-3)

        _, cid_a, adj_a, raw_a = bundle.predict(props, comp_by_l, [0, 3, 1], ntoks=ntoks, max_tokens=256)
        _, cid_b, adj_b, raw_b = bundle.predict(props, comp_by_l, [0, 1, 2], ntoks=ntoks, max_tokens=256)
        self.assertGreater(float((raw_a - raw_b).abs().max().item()), 1e-4)

        # Permuting `[0, 3, 1]` -> `[3, 0, 1]` shifts draft margin `delta_m3` to position 1 (where cand_id == 0).
        perm = [1, 0, 2]
        props_p = [props[i] for i in perm]
        comp_p = {li: [comp_by_l[li][i] for i in perm] for li in LAYERS_7}
        ntoks_p = [ntoks[i] for i in perm]
        _, cid_p, adj_p, raw_p = bundle.predict(props_p, comp_p, [3, 0, 1], ntoks=ntoks_p, max_tokens=256)
        self.assertEqual(cid_p, cid_a)
        self.assertLess(float((raw_p - raw_a[perm]).abs().max().item()), 1e-5)
        self.assertLess(float((adj_p - adj_a[perm]).abs().max().item()), 1e-5)
        self.assertAlmostEqual(float((adj_p[1] - raw_p[1]).item()), bundle.delta_m3, places=5)
        self.assertAlmostEqual(float((adj_p[0] - raw_p[0]).item()), 0.0, places=5)

        # Verify `apply_draft_margin` picks `delta_m8` for M>4 and `delta_m3` for M<=4 regardless of draft column.
        lg8 = torch.zeros(8)
        adj8 = apply_draft_margin(lg8, torch.tensor([2, 3, 0, 1, 4, 5, 6, 7]), delta_m8=0.7, delta_m3=0.2)
        self.assertAlmostEqual(float(adj8[2].item()), 0.7, places=6)
        self.assertAlmostEqual(float(adj8[0].item()), 0.0, places=6)

    def test_03_permutation_equivariance_m8_and_m3(self):
        """Verify strict permutation equivariance across candidate order for both M=8 and M=3."""
        bundle = _build_synthetic_bundle(seed=103)
        cases = [
            ([0, 1, 2, 3, 4, 5, 6, 7], [5, 2, 7, 0, 4, 1, 6, 3]),
            ([0, 4, 2], [2, 0, 1]),
        ]
        for cand_ids, perm in cases:
            M = len(cand_ids)
            props, comp_by_l, ntoks = _make_query_inputs(seed=55 + M, m_cands=M)
            f0 = extract_selector_v2_features(
                props, comp_by_l, LAYERS_7, bundle.manifold, cand_ids,
                ntoks=ntoks, max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
            )
            props_p = [props[i] for i in perm]
            comp_p = {li: [comp_by_l[li][i] for i in perm] for li in LAYERS_7}
            ntoks_p = [ntoks[i] for i in perm]
            cids_p = [cand_ids[i] for i in perm]
            fp = extract_selector_v2_features(
                props_p, comp_p, LAYERS_7, bundle.manifold, cids_p,
                ntoks=ntoks_p, max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
            )
            self.assertLess(float((fp["cand_feats"] - f0["cand_feats"][perm]).abs().max().item()), 1e-5)
            self.assertLess(float((fp["emb_last"] - f0["emb_last"][perm]).abs().max().item()), 1e-5)
            self.assertLess(float((fp["emb_mean"] - f0["emb_mean"][perm]).abs().max().item()), 1e-5)
            self.assertLess(float((fp["pair_sims"] - f0["pair_sims"][perm][:, perm]).abs().max().item()), 1e-5)

            pos0, cid0, adj0, raw0 = bundle.predict(props, comp_by_l, cand_ids, ntoks=ntoks, max_tokens=256)
            posp, cidp, adjp, rawp = bundle.predict(props_p, comp_p, cids_p, ntoks=ntoks_p, max_tokens=256)
            self.assertLess(float((rawp - raw0[perm]).abs().max().item()), 1e-5)
            self.assertLess(float((adjp - adj0[perm]).abs().max().item()), 1e-5)
            self.assertEqual(cidp, cid0)
            self.assertEqual(cids_p[posp], cand_ids[pos0])

    def test_04_empty_and_missing_beats_k0_none_finite(self):
        """Verify K==0, empty proprio, None trajectories, and K==1 produce finite outputs with zero NaN/Inf."""
        bundle = _build_synthetic_bundle(seed=104)
        empty_seq = (torch.zeros(0, 96, dtype=torch.float16), torch.zeros(0, dtype=torch.float16))
        one_beat = (torch.randn(1, 96).half(), torch.tensor([1.0], dtype=torch.float16))

        # Case A: All empty / None (M=3)
        props_all_empty = [None, torch.zeros(0, 3), None]
        comp_all_empty = {li: [None, empty_seq, empty_seq] for li in LAYERS_7}
        f_empty = extract_selector_v2_features(
            props_all_empty, comp_all_empty, LAYERS_7, bundle.manifold, [0, 2, 4],
            ntoks=[0, 0, 0], max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
        )
        self.assertFalse(bool(f_empty["valid_mask"].any().item()))
        for k in ("cand_feats", "emb_last", "emb_mean", "pair_sims"):
            self.assertTrue(bool(torch.isfinite(f_empty[k]).all().item()))

        # Case B: Mixed empty/None, K==1, and multi-beat valid candidate (M=4)
        props_mix = [None, torch.zeros(0, 3), torch.rand(1, 3), torch.rand(4, 3)]
        comp_mix = {li: [empty_seq, None, one_beat, (torch.randn(4, 96).half(), torch.ones(4).half())] for li in LAYERS_7}
        f_mix = extract_selector_v2_features(
            props_mix, comp_mix, LAYERS_7, bundle.manifold, [0, 1, 3, 6],
            ntoks=[0, 0, 1, 10], max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
        )
        self.assertEqual(f_mix["valid_mask"].tolist(), [False, False, True, True])
        for k in ("cand_feats", "emb_last", "emb_mean", "pair_sims"):
            self.assertTrue(bool(torch.isfinite(f_mix[k]).all().item()))

        pos, cid, adj, raw = bundle.predict(props_mix, comp_mix, [0, 1, 3, 6], ntoks=[0, 0, 1, 10], max_tokens=256)
        self.assertTrue(bool(torch.isfinite(raw).all().item()))
        self.assertTrue(bool(torch.isfinite(adj).all().item()))
        self.assertIn(cid, (3, 6))
        self.assertIn(pos, (2, 3))

    def test_05_zero_leakage_evo_fitting_and_checkpoint_roundtrip(self):
        """Verify non-evo indices are ignored during fitting and save/load roundtrip (plus live artifact if present)."""
        s1, s2 = _make_synthetic_harvest(seed=105, q_per_dom=10)
        evo_idx = {d: [0, 1, 2, 3, 4, 5] for d in s1}
        man_clean = fit_evo_passing_manifold(s1, s2, evo_idx, layers=LAYERS_7, concept_dim=64, include_s2_passing=True)
        pts_clean = fit_proprio_type_stats(s1, s2, evo_idx)

        # Poison all non-evo (`6..9`) entries massively; evo-only fitting must stay bit-exact!
        for d in s1:
            for i in range(6, 10):
                s1[d]["ok"][i] = True
                s1[d]["proprio"][i] = torch.full((5, 3), 1e4)
                for li in LAYERS_7:
                    s1[d]["comp_by_l"][li][i] = (torch.full((5, 96), 1e3).half(), torch.full((5,), 1e3).half())
                s2[d][i]["ok"] = [True] * 7
                s2[d][i]["proprio"] = [torch.full((5, 3), -1e4) for _ in range(7)]
                for li in LAYERS_7:
                    s2[d][i]["comp_by_l"][li] = [(torch.full((5, 96), -1e3).half(), torch.full((5,), 1e3).half()) for _ in range(7)]

        man_poison = fit_evo_passing_manifold(s1, s2, evo_idx, layers=LAYERS_7, concept_dim=64, include_s2_passing=True)
        pts_poison = fit_proprio_type_stats(s1, s2, evo_idx)
        for li in LAYERS_7:
            for k in ("mu", "U", "W_dream"):
                self.assertEqual(float((man_clean[li][k] - man_poison[li][k]).abs().max().item()), 0.0)
            self.assertEqual(man_clean[li]["med_pass_surp"], man_poison[li]["med_pass_surp"])
        for k in ("mu", "sd", "indices"):
            self.assertEqual(float((pts_clean[k] - pts_poison[k]).abs().max().item()), 0.0)

        # Synthetic save/load roundtrip parity on predict() & predict_batch()
        bundle = _build_synthetic_bundle(seed=106)
        props8, comp8, ntoks8 = _make_query_inputs(seed=71, m_cands=8)
        props3, comp3, ntoks3 = _make_query_inputs(seed=72, m_cands=3)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "selector_v2.pt"
            save_selector_v2(
                ckpt,
                bundle.model,
                manifold=bundle.manifold,
                proprio_type_stats=bundle.proprio_type_stats,
                layers=bundle.layers,
                emb_layers=bundle.emb_layers,
                delta_m8=bundle.delta_m8,
                delta_m3=bundle.delta_m3,
                metadata=bundle.metadata,
                extra_models=bundle.extra_models,
            )
            loaded = load_selector_v2(ckpt, device="cpu")
            self.assertEqual(loaded.layers, bundle.layers)
            self.assertEqual(loaded.emb_layers, bundle.emb_layers)
            self.assertAlmostEqual(loaded.delta_m8, bundle.delta_m8)
            self.assertAlmostEqual(loaded.delta_m3, bundle.delta_m3)
            self.assertEqual(loaded.metadata, bundle.metadata)
            self.assertEqual(len(loaded.extra_models), 1)

            for props, comp, ntoks, cids in ((props8, comp8, ntoks8, list(range(8))), (props3, comp3, ntoks3, [0, 3, 1])):
                p0, c0, a0, r0 = bundle.predict(props, comp, cids, ntoks=ntoks, max_tokens=256)
                p1, c1, a1, r1 = loaded.predict(props, comp, cids, ntoks=ntoks, max_tokens=256)
                self.assertEqual((p0, c0), (p1, c1))
                self.assertLess(float((a0 - a1).abs().max().item()), 1e-6)
                self.assertLess(float((r0 - r1).abs().max().item()), 1e-6)

            f8 = extract_selector_v2_features(
                props8, comp8, bundle.layers, bundle.manifold, list(range(8)),
                ntoks=ntoks8, max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
            )
            bp0, ba0, br0 = bundle.predict_batch(
                f8["cand_feats"].unsqueeze(0), f8["emb_last"].unsqueeze(0), f8["emb_mean"].unsqueeze(0),
                f8["cand_ids"].unsqueeze(0), f8["valid_mask"].unsqueeze(0), f8["pair_sims"].unsqueeze(0),
            )
            bp1, ba1, br1 = loaded.predict_batch(
                f8["cand_feats"].unsqueeze(0), f8["emb_last"].unsqueeze(0), f8["emb_mean"].unsqueeze(0),
                f8["cand_ids"].unsqueeze(0), f8["valid_mask"].unsqueeze(0), f8["pair_sims"].unsqueeze(0),
            )
            self.assertEqual(int(bp0.item()), int(bp1.item()))
            self.assertLess(float((ba0 - ba1).abs().max().item()), 1e-6)
            self.assertLess(float((br0 - br1).abs().max().item()), 1e-6)

        # Verify live artifact `runs/v3-mole-select-v2/selector_v2.pt` if present
        live_ckpt = REPO_ROOT / "runs" / "v3-mole-select-v2" / "selector_v2.pt"
        if live_ckpt.exists():
            live = load_selector_v2(live_ckpt, device="cpu")
            self.assertEqual(live.layers, LAYERS_7)
            self.assertEqual(live.model.feat_dim, 260)
            p0, c0, a0, r0 = live.predict(props3, comp3, [0, 4, 2], ntoks=ntoks3, max_tokens=256)
            perm = [2, 0, 1]
            pp, cp, ap, rp = live.predict(
                [props3[i] for i in perm],
                {li: [comp3[li][i] for i in perm] for li in LAYERS_7},
                [2, 0, 4],
                ntoks=[ntoks3[i] for i in perm],
                max_tokens=256,
            )
            self.assertEqual(cp, c0)
            self.assertLess(float((rp - r0[perm]).abs().max().item()), 1e-5)
            self.assertLess(float((ap - a0[perm]).abs().max().item()), 1e-5)
            self.assertTrue(bool(torch.isfinite(ap).all().item()))

    def test_06_nonfinite_candidate_isolation_and_masking(self):
        """Non-finite (NaN/Inf) beats/proprio in one candidate must be masked invalid and never poison healthy candidates."""
        bundle = _build_synthetic_bundle(seed=107)
        props, comp_by_l, ntoks = _make_query_inputs(seed=88, m_cands=3)

        # Reference where candidate 1 is missing (None)
        props_miss = [props[0], None, props[2]]
        comp_miss = {li: [comp_by_l[li][0], None, comp_by_l[li][2]] for li in LAYERS_7}
        f_miss = extract_selector_v2_features(
            props_miss, comp_miss, LAYERS_7, bundle.manifold, [0, 1, 2],
            ntoks=[ntoks[0], 0, ntoks[2]], max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
        )
        self.assertEqual(f_miss["valid_mask"].tolist(), [True, False, True])

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            props_bad = [props[0], torch.full((4, 3), bad_val), props[2]]
            comp_bad = {
                li: [
                    comp_by_l[li][0],
                    (torch.full((4, 96), bad_val), torch.full((4,), bad_val)),
                    comp_by_l[li][2],
                ]
                for li in LAYERS_7
            }
            f_bad = extract_selector_v2_features(
                props_bad, comp_bad, LAYERS_7, bundle.manifold, [0, 1, 2],
                ntoks=[ntoks[0], 0, ntoks[2]], max_tokens=256, proprio_type_stats=bundle.proprio_type_stats,
            )
            self.assertEqual(
                f_bad["valid_mask"].tolist(), [True, False, True],
                f"Corrupted candidate with {bad_val} must be marked invalid",
            )
            for key in ("cand_feats", "emb_last", "emb_mean", "pair_sims"):
                self.assertTrue(bool(torch.isfinite(f_bad[key]).all().item()))
            self.assertLess(
                float((f_bad["emb_last"][0] - f_miss["emb_last"][0]).abs().max().item()),
                1e-5,
                f"Healthy candidate 0 emb_last poisoned by {bad_val} in candidate 1",
            )
            self.assertLess(
                float((f_bad["cand_feats"][0] - f_miss["cand_feats"][0]).abs().max().item()),
                1e-5,
                f"Healthy candidate 0 features poisoned by {bad_val} in candidate 1",
            )

            _, cid, adj, raw = bundle.predict(
                props_bad, comp_bad, [0, 1, 2], ntoks=[ntoks[0], 0, ntoks[2]], max_tokens=256,
            )
            self.assertTrue(bool(torch.isfinite(adj).all().item()))
            self.assertTrue(bool(torch.isfinite(raw).all().item()))
            self.assertIn(cid, (0, 2), f"Corrupted candidate 1 ({bad_val}) must never be selected")

    def test_07_tail_token_consensus_equivariance_idf_and_compat(self):
        """Verify Selector v2.1 IDF tail-token consensus: equivariance, boilerplate rejection, edge cases, roundtrip."""
        s1, s2 = _make_synthetic_harvest(seed=131)
        evo_idx = {d: list(range(6)) for d in s1}
        man = fit_evo_passing_manifold(s1, s2, evo_idx, layers=LAYERS_7, concept_dim=64, include_s2_passing=True)
        pts = fit_proprio_type_stats(s1, s2, evo_idx)
        props, comp_by_l, ntoks = _make_query_inputs(seed=132, m_cands=8)
        cand_ids = list(range(8))

        # Strip EOS trailing helper
        self.assertEqual(strip_eos_tail([1, 2, 3, 99, 99], eos_id=99, max_len=32), [1, 2, 3])
        self.assertEqual(strip_eos_tail(list(range(50)), eos_id=99, max_len=8), list(range(42, 50)))

        # 1. Within-question IDF boilerplate rejection: 5 candidates [10,20,30,42] vs 3 candidates [10,20,30,99]
        tail_maj = [[10, 20, 30, 42]] * 5 + [[10, 20, 30, 99]] * 3
        f0 = extract_selector_v2_features(
            props, comp_by_l, LAYERS_7, man, cand_ids,
            ntoks=ntoks, max_tokens=256, proprio_type_stats=pts, tail_ids=tail_maj,
        )
        self.assertEqual(f0["cand_feats"].shape, (8, feature_dim_for_layers(len(LAYERS_7), use_tail_consensus=True)))
        self.assertEqual(f0["cand_feats"].shape[-1], 284)
        self.assertEqual(f0["pair_sims"].shape, (8, 8, 12))

        S_idf6 = f0["pair_sims"][:, :, 8]
        self.assertGreater(float(S_idf6[0, 1].item()), 0.99)
        self.assertGreater(float(S_idf6[5, 6].item()), 0.99)
        self.assertLess(float(S_idf6[0, 5].item()), 0.05)
        # Majority cluster gets strictly higher z_mean_sim (tail_feat col 3 -> cand_feat col 260 + 3 = 263)
        self.assertGreater(float(f0["cand_feats"][0, 263].item()), float(f0["cand_feats"][5, 263].item()))

        # 2. Permutation equivariance with pair_sim_dim=12
        torch.manual_seed(133)
        model = CrossAttnSelectorV2(284, len(DEFAULT_EMB_LAYERS), d_model=64, n_heads=4, n_blocks=2, pair_sim_dim=12)
        model.set_norm_stats(torch.zeros(284), torch.ones(284))
        model.eval()
        bundle = SelectorV2Bundle(
            model=model, manifold=man, proprio_type_stats=pts,
            layers=list(LAYERS_7), emb_layers=list(DEFAULT_EMB_LAYERS),
            delta_m8=0.1, delta_m3=0.2, metadata=dict(v="2.1"), use_tail_consensus=True,
        )
        perm = [6, 2, 7, 0, 4, 1, 5, 3]
        props_p = [props[i] for i in perm]
        comp_p = {li: [comp_by_l[li][i] for i in perm] for li in LAYERS_7}
        ntoks_p = [ntoks[i] for i in perm]
        cids_p = [cand_ids[i] for i in perm]
        tail_p = [tail_maj[i] for i in perm]
        fp = extract_selector_v2_features(
            props_p, comp_p, LAYERS_7, man, cids_p,
            ntoks=ntoks_p, max_tokens=256, proprio_type_stats=pts, tail_ids=tail_p,
        )
        self.assertLess(float((fp["cand_feats"] - f0["cand_feats"][perm]).abs().max().item()), 1e-5)
        self.assertLess(float((fp["pair_sims"] - f0["pair_sims"][perm][:, perm]).abs().max().item()), 1e-5)
        pos0, cid0, adj0, raw0 = bundle.predict(props, comp_by_l, cand_ids, ntoks=ntoks, max_tokens=256, tail_ids=tail_maj)
        posp, cidp, adjp, rawp = bundle.predict(props_p, comp_p, cids_p, ntoks=ntoks_p, max_tokens=256, tail_ids=tail_p)
        self.assertLess(float((rawp - raw0[perm]).abs().max().item()), 1e-5)
        self.assertLess(float((adjp - adj0[perm]).abs().max().item()), 1e-5)
        self.assertEqual(cidp, cid0)
        self.assertEqual(cids_p[posp], cand_ids[pos0])

        # 3. Unanimous agreement (8/8 identical) & None/empty tail_ids -> finite, S_idf6 == 1.0
        tail_unan = [[5, 6, 7, 8]] * 8
        fu = extract_selector_v2_features(
            props, comp_by_l, LAYERS_7, man, cand_ids,
            ntoks=ntoks, max_tokens=256, proprio_type_stats=pts, tail_ids=tail_unan,
        )
        self.assertTrue(bool(torch.isfinite(fu["cand_feats"]).all().item()))
        self.assertTrue(bool(torch.isfinite(fu["pair_sims"]).all().item()))
        self.assertAlmostEqual(float(fu["pair_sims"][:, :, 8].min().item()), 1.0, places=5)

        tail_empty = [None, [], [1, 2], None, [], [], [1, 2, 3], []]
        fe_ = extract_selector_v2_features(
            props, comp_by_l, LAYERS_7, man, cand_ids,
            ntoks=ntoks, max_tokens=256, proprio_type_stats=pts, tail_ids=tail_empty,
        )
        self.assertTrue(bool(torch.isfinite(fe_["cand_feats"]).all().item()))
        self.assertTrue(bool(torch.isfinite(fe_["pair_sims"]).all().item()))

        # 4. Save/load roundtrip with use_tail_consensus=True AND legacy load without new keys
        with tempfile.TemporaryDirectory() as td:
            p_v21 = Path(td) / "sel_v21.pt"
            save_selector_v2(
                p_v21, model, manifold=man, proprio_type_stats=pts,
                layers=LAYERS_7, emb_layers=DEFAULT_EMB_LAYERS,
                delta_m8=0.1, delta_m3=0.2, metadata=dict(v="2.1"),
                use_tail_consensus=True,
            )
            ld = load_selector_v2(p_v21, device="cpu")
            self.assertTrue(ld.use_tail_consensus)
            self.assertEqual(ld.model.pair_sim_dim, 12)
            p0, c0, a0, r0 = bundle.predict(props, comp_by_l, cand_ids, ntoks=ntoks, max_tokens=256, tail_ids=tail_maj)
            p1, c1, a1, r1 = ld.predict(props, comp_by_l, cand_ids, ntoks=ntoks, max_tokens=256, tail_ids=tail_maj)
            self.assertEqual((p0, c0), (p1, c1))
            self.assertLess(float((a0 - a1).abs().max().item()), 1e-6)
            self.assertLess(float((r0 - r1).abs().max().item()), 1e-6)

            # Simulate legacy checkpoint missing use_tail_consensus and pair_sim_dim
            b_leg = _build_synthetic_bundle(seed=134)
            p_leg = Path(td) / "sel_legacy.pt"
            save_selector_v2(
                p_leg, b_leg.model, manifold=b_leg.manifold, proprio_type_stats=b_leg.proprio_type_stats,
                layers=b_leg.layers, emb_layers=b_leg.emb_layers, delta_m8=0.0, delta_m3=0.0,
            )
            ck = torch.load(p_leg, map_location="cpu", weights_only=False)
            ck.pop("use_tail_consensus", None)
            ck["model_cfg"].pop("pair_sim_dim", None)
            torch.save(ck, p_leg)
            ld_leg = load_selector_v2(p_leg, device="cpu")
            self.assertFalse(ld_leg.use_tail_consensus)
            self.assertEqual(ld_leg.model.pair_sim_dim, 8)
            _, _, al, rl = ld_leg.predict(props, comp_by_l, cand_ids, ntoks=ntoks, max_tokens=256)
            self.assertTrue(bool(torch.isfinite(al).all().item()))
            self.assertTrue(bool(torch.isfinite(rl).all().item()))


if __name__ == "__main__":
    unittest.main()
