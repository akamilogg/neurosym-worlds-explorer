"""Black-box acceptance & unit tests for Cascade Retina v2, Ley 18 Guard, and GuardedMoERouter (M3, SPEC.md §6.3)."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_serving import NullExpertMoEBundle  # noqa: E402
from colony_world.tools import v3_cascade_eval_v2 as ceval  # noqa: E402
from colony_world.v3.cascade_retina_v2 import (  # noqa: E402
    CASCADE_GREEN,
    CASCADE_RED,
    CASCADE_YELLOW_COMMIT,
    CASCADE_YELLOW_TO_RED,
    D_DRAFT_ALARM,
    CascadeRetinaV2,
    GuardedMoERouter,
    Ley18SilenceGuard,
    Organ1ARescuableMLP,
    extract_stage1_alarm_features,
)
from colony_world.v3.concept_mole import ConceptGatedRouter  # noqa: E402
from colony_world.v3.selector_v2 import (  # noqa: E402
    DEFAULT_EMB_LAYERS,
    LAYERS_7,
    CrossAttnSelectorV2,
    SelectorV2Bundle,
    feature_dim_for_layers,
    fit_evo_passing_manifold,
    fit_proprio_type_stats,
    save_selector_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_identity_compressor(d_comp: int = 96) -> dict:
    eye = torch.eye(d_comp, dtype=torch.float32)
    z0 = torch.zeros(d_comp, dtype=torch.float32)
    return {int(li): {"mu": z0.clone(), "U": eye.clone()} for li in LAYERS_7}


def _make_synthetic_manifold_and_stats(seed: int = 21, d_comp: int = 96):
    g = torch.Generator().manual_seed(seed)
    s1_d = {li: [] for li in LAYERS_7}
    props = []
    ok_l = []
    cand_props = []
    cand_comp = {li: [] for li in LAYERS_7}
    for i in range(8):
        ok_l.append(i % 2 == 0)
        props.append(torch.rand(4, 3, generator=g) + 0.1)
        for li in LAYERS_7:
            z = torch.randn(4, d_comp, generator=g)
            s1_d[li].append((z.half(), torch.linalg.vector_norm(z, dim=-1).half()))
        cand_props.append([torch.rand(4, 3, generator=g) + 0.1 for _ in range(7)])
    s1 = {"dom": {"max_tok": 256, "ok": ok_l, "proprio": props, "comp_by_l": s1_d}}
    s2 = {
        "dom": {
            i: {
                "ok": [False] * 7,
                "proprio": cand_props[i],
                "comp_by_l": {
                    li: [
                        (torch.randn(4, d_comp, generator=g).half(), torch.ones(4).half())
                        for _ in range(7)
                    ]
                    for li in LAYERS_7
                },
            }
            for i in range(8)
        }
    }
    evo_idx = {"dom": list(range(8))}
    man = fit_evo_passing_manifold(s1, s2, evo_idx, layers=LAYERS_7, concept_dim=64)
    pts = fit_proprio_type_stats(s1, s2, evo_idx)
    return man, pts


def _make_deterministic_selector_v2(man: dict, pts: dict, *, target_entropy_low: bool = True) -> SelectorV2Bundle:
    """SelectorV2 picking lowest-entropy candidate via linear skip on `cand_feats[:, 2]`."""
    feat_dim = feature_dim_for_layers(len(LAYERS_7))
    model = CrossAttnSelectorV2(feat_dim, len(DEFAULT_EMB_LAYERS), d_model=32, n_heads=4, n_blocks=1, dropout=0.0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Output is head(h) + 0.25 * lin_skip(xn); set lin_skip weight on feat[2] (mean entropy)
        model.lin_skip.weight[0, 2] = -20.0 if target_entropy_low else 20.0
    model.eval()
    return SelectorV2Bundle(
        model=model,
        manifold=man,
        proprio_type_stats=pts,
        layers=list(LAYERS_7),
        emb_layers=list(DEFAULT_EMB_LAYERS),
        delta_m8=0.1,
        delta_m3=0.1,
        metadata={"test": True},
    )


def _make_deterministic_cascade(
    man: dict,
    pts: dict,
    guard: Ley18SilenceGuard,
    *,
    tau_green: float = 0.35,
    tau_red: float = 0.70,
    tau_agree: float = 0.90,
) -> CascadeRetinaV2:
    """CascadeRetinaV2 whose risk_score monotonically tracks `feats[2]` (mean entropy)."""
    m = Organ1ARescuableMLP(feat_dim=D_DRAFT_ALARM, hidden_dim=16, dropout=0.0)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        # Constant dim 1 breaks LayerNorm scale invariance so ent=0 / 2 / 5 map to ~0.006 / ~0.45 / ~0.9999
        m.net[0].weight[0, 2] = 1.0
        m.net[0].bias[0] = -1.5
        m.net[0].bias[1] = 1.5
        m.net[1].weight.fill_(1.0)
        m.net[1].bias.zero_()
        m.net[4].weight[0, 0] = 4.0
        m.net[4].bias[0] = -3.0
    m.eval()
    return CascadeRetinaV2(
        models=[m],
        ley18_guard=guard,
        manifold=man,
        proprio_type_stats=pts,
        layers=LAYERS_7,
        tau_green=tau_green,
        tau_red=tau_red,
        tau_agree=tau_agree,
    )


def _export_synthetic_moe_bundle(
    bdir: Path,
    *,
    d_model: int,
    tap_layers: tuple[int, ...] = (14, 18, 22),
    c_vec_14: torch.Tensor | None = None,
) -> NullExpertMoEBundle:
    """Export a real NullExpertMoEBundle whose router routes ALL prompts except optional high-null bias."""
    router = ConceptGatedRouter(d_model=d_model, num_experts=4, n_layers=len(tap_layers), d_hidden=16)
    with torch.no_grad():
        for p in router.parameters():
            p.zero_()
        # Default: route strongly to expert 1 (`k_star = 1`, `p_null << 0.5`) unless silenced externally
        router.head.bias[0] = -4.0
        router.head.bias[1] = 1.0
        router.head.bias[2] = 4.0
        router.head.bias[3] = 2.0
        router.head.bias[4] = 0.0
        if c_vec_14 is not None:
            # Make router strongly prefer expert 2 even on C (mimicking unguarded head_s44!)
            router.head.bias[0] = -3.0
    exp_dirs = {}
    for k in range(4):
        ed = bdir.parent / f"_exp_src_{k}"
        ed.mkdir(parents=True, exist_ok=True)
        (ed / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}), encoding="utf-8")
        (ed / "adapter_model.safetensors").write_bytes(b"")
        exp_dirs[k] = ed
    NullExpertMoEBundle.export(
        bdir,
        bundle_id="test_head_s44",
        base_model="tiny/qwen",
        router_dict=router.export_state(),
        expert_adapter_dirs=exp_dirs,
        tap_layers=list(tap_layers),
        cluster_layer=tap_layers[1],
        chunk_size=6,
        router_mode="mtp2",
        lora_r=4,
        d_model=d_model,
    )
    return NullExpertMoEBundle.load(bdir)


class TestCascadeRetinaV2(unittest.TestCase):
    def test_01_ley18_silence_guard_96d_1536d_and_fail_closed(self):
        """Verify Ley 18 96d/1536d C-hypersphere triggering, orthogonal non-triggering, fail-closed edge cases, and live artifacts."""
        with self.assertRaises(ValueError):
            Ley18SilenceGuard.fit_from_vectors(margin=0.005)

        torch.manual_seed(10)
        c14_96 = F.normalize(torch.eye(96)[0].unsqueeze(0) + 0.01 * torch.randn(12, 96), dim=-1)
        c18_96 = F.normalize(torch.eye(96)[1].unsqueeze(0) + 0.01 * torch.randn(12, 96), dim=-1)
        c14_1536 = F.normalize(torch.eye(1536)[0].unsqueeze(0) + 0.01 * torch.randn(12, 1536), dim=-1)
        c18_1536 = F.normalize(torch.eye(1536)[1].unsqueeze(0) + 0.01 * torch.randn(12, 1536), dim=-1)

        guard = Ley18SilenceGuard.fit_from_vectors(
            vecs_96_l14=c14_96, vecs_96_l18=c18_96,
            vecs_1536_l14=c14_1536, vecs_1536_l18=c18_1536,
            margin=0.015,
        )
        prop_ok = torch.ones(4, 3)

        # C-like Beat-0 triggers in 96d and 1536d
        comp_c = {14: (c14_96[:2], torch.ones(2)), 18: (c18_96[:2], torch.ones(2))}
        hit_c, info_c = guard.check_compressed(comp_c, prop_ok)
        self.assertTrue(hit_c)
        self.assertFalse(info_c["fail_closed"])

        raw_c = {14: c14_1536[:2], 18: c18_1536[:2]}
        hit_cr, info_cr = guard.check_raw_concepts(raw_c)
        self.assertTrue(hit_cr)
        self.assertFalse(info_cr["fail_closed"])

        # Orthogonal real Beat-0 does NOT trigger
        real14_96 = F.normalize(torch.eye(96)[50].unsqueeze(0).expand(3, -1), dim=-1)
        real18_96 = F.normalize(torch.eye(96)[51].unsqueeze(0).expand(3, -1), dim=-1)
        hit_r, info_r = guard.check_compressed({14: (real14_96, torch.ones(3)), 18: (real18_96, torch.ones(3))}, prop_ok)
        self.assertFalse(hit_r)
        self.assertEqual(info_r["reason"], "clear")

        real14_1536 = F.normalize(torch.eye(1536)[500].unsqueeze(0).expand(3, -1), dim=-1)
        real18_1536 = F.normalize(torch.eye(1536)[501].unsqueeze(0).expand(3, -1), dim=-1)
        hit_rr, info_rr = guard.check_raw_concepts({14: real14_1536, 18: real18_1536})
        self.assertFalse(hit_rr)
        self.assertEqual(info_rr["reason"], "clear")

        # Strict fail-closed on missing / K==0 / zero-norm / NaN / missing proprio
        empty_96 = (torch.zeros(0, 96), torch.zeros(0))
        zero_96 = (torch.zeros(2, 96) + 1e-8, torch.zeros(2))
        nan_96 = (torch.full((2, 96), float("nan")), torch.ones(2))
        for bad_comp, bad_prop in (
            (None, prop_ok),
            ({14: (real14_96, torch.ones(3))}, prop_ok),
            ({14: empty_96, 18: (real18_96, torch.ones(3))}, prop_ok),
            ({14: zero_96, 18: (real18_96, torch.ones(3))}, prop_ok),
            ({14: nan_96, 18: (real18_96, torch.ones(3))}, prop_ok),
            ({14: (real14_96, torch.ones(3)), 18: (real18_96, torch.ones(3))}, None),
            ({14: (real14_96, torch.ones(3)), 18: (real18_96, torch.ones(3))}, torch.zeros(0, 3)),
        ):
            sil, dbg = guard.check_compressed(bad_comp, bad_prop, require_proprio=True)
            self.assertTrue(sil)
            self.assertTrue(dbg["fail_closed"])

        for bad_raw in (
            None,
            {14: real14_1536},
            {14: torch.zeros(0, 1536), 18: real18_1536},
            {14: torch.zeros(2, 1536) + 1e-8, 18: real18_1536},
            {14: torch.full((2, 1536), float("inf")), 18: real18_1536},
        ):
            sil, dbg = guard.check_raw_concepts(bad_raw)
            self.assertTrue(sil)
            self.assertTrue(dbg["fail_closed"])

        # Vectorized MTP-2 check: C-like row, real row, zero-norm row, NaN row
        X_mtp = torch.zeros(4, 3 * 5 * 1536 + 2)
        X_mtp[0, 0:1536] = c14_1536[0]; X_mtp[0, 5 * 1536 : 6 * 1536] = c18_1536[0]      # C -> silenced
        X_mtp[1, 0:1536] = real14_1536[0]; X_mtp[1, 5 * 1536 : 6 * 1536] = real18_1536[0] # real -> clear
        X_mtp[2, 0:1536] = 1e-9; X_mtp[2, 5 * 1536 : 6 * 1536] = real18_1536[0]           # zero norm -> fail-closed
        X_mtp[3, 0:1536] = float("nan"); X_mtp[3, 5 * 1536 : 6 * 1536] = real18_1536[0]   # NaN -> fail-closed
        sil_v, info_v = guard.check_mtp2(X_mtp)
        self.assertEqual(sil_v.tolist(), [True, False, True, True])
        self.assertEqual(info_v["fail_closed"].tolist(), [False, False, True, True])
        # Missing L14 in tap_layers fails closed
        sil_missing, _ = guard.check_mtp2(X_mtp[:2], tap_layers=(4, 18, 22))
        self.assertEqual(sil_missing.tolist(), [True, True])

        # Save / load round-trip
        with tempfile.TemporaryDirectory() as td:
            gp = guard.save(Path(td) / "guard.pt")
            guard2 = Ley18SilenceGuard.load(gp)
            self.assertEqual(guard2.check_compressed(comp_c, prop_ok)[0], True)
            self.assertEqual(guard2.check_compressed({14: (real14_96, torch.ones(3)), 18: (real18_96, torch.ones(3))}, prop_ok)[0], False)

        # Verify live artifacts load cleanly on CPU if present
        live_guard = REPO_ROOT / "runs" / "v3-router-probe" / "head_s44_guarded" / "ley18_guard.pt"
        if live_guard.exists():
            lg = Ley18SilenceGuard.load(live_guard)
            self.assertIsNotNone(lg.c_L14_1536)
            self.assertIsNotNone(lg.c_L18_1536)
            self.assertLess(lg.tau_c14, 1.0)
            self.assertLess(lg.tau_c18, 1.0)
        live_casc = REPO_ROOT / "runs" / "v3-mole-select-v2" / "cascade_v2.pt"
        if live_casc.exists():
            lc = CascadeRetinaV2.load(live_casc, device="cpu")
            self.assertLessEqual(lc.tau_green, lc.tau_red)
            self.assertGreater(lc.tau_agree, 0.0)
            self.assertEqual(lc.layers, LAYERS_7)

    def test_02_guarded_moe_router_external_wrapping(self):
        """Verify GuardedMoERouter wraps NullExpertMoEBundle externally without altering unguarded bundle behavior."""
        torch.manual_seed(11)
        D = 32
        c14 = F.normalize(torch.eye(D)[0].unsqueeze(0) + 0.01 * torch.randn(8, D), dim=-1)
        c18 = F.normalize(torch.eye(D)[1].unsqueeze(0) + 0.01 * torch.randn(8, D), dim=-1)
        guard = Ley18SilenceGuard.fit_from_vectors(vecs_1536_l14=c14, vecs_1536_l18=c18, margin=0.015)

        real14 = F.normalize(torch.eye(D)[10].unsqueeze(0).expand(3, -1), dim=-1)
        real18 = F.normalize(torch.eye(D)[11].unsqueeze(0).expand(3, -1), dim=-1)
        real22 = F.normalize(torch.eye(D)[12].unsqueeze(0).expand(3, -1), dim=-1)

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "syn.moe_colony"
            b_unguarded = _export_synthetic_moe_bundle(bdir, d_model=D, c_vec_14=c14[0])
            b_wrapped = NullExpertMoEBundle.load(bdir)
            GuardedMoERouter.wrap_bundle(b_wrapped, guard)

            concepts = [
                {14: c14[:3], 18: c18[:3], 22: real22},          # C-like -> must be silenced
                {14: real14, 18: real18, 22: real22},          # real -> must pass through unchanged
                {14: torch.zeros(0, D), 18: real18, 22: real22},  # K==0 -> must fail closed
            ]
            lens = [4, 24, 24]
            eos = [True, False, False]

            k_u, r_u, s_u = b_unguarded.route_batch(concepts, lens, eos)
            k_g, r_g, s_g = b_wrapped.route_batch(concepts, lens, eos)

            # Unguarded bundle routes all 3 (simulating head_s44 C leak)
            self.assertEqual(r_u, [True, True, True])
            # Guarded bundle silences C and K==0 while leaving real prompt identical!
            self.assertEqual(r_g, [False, True, False])
            self.assertEqual(float(s_g[0].item()), 0.0)
            self.assertEqual(float(s_g[2].item()), 0.0)
            self.assertEqual(k_g[1], k_u[1])
            self.assertAlmostEqual(float(s_g[1].item()), float(s_u[1].item()), places=6)

            # Also verify route_from_mtp2
            X = torch.zeros(3, 3 * 5 * D + 2)
            X[0, 0:D] = c14[0]; X[0, 5 * D : 6 * D] = c18[0]
            X[1, 0:D] = real14[0]; X[1, 5 * D : 6 * D] = real18[0]
            X[2, 0:D] = 0.0; X[2, 5 * D : 6 * D] = real18[0]
            _, rm, sm, _ = b_wrapped._ley18_guard.route_from_mtp2(X)
            self.assertEqual(rm, [False, True, False])
            self.assertEqual(float(sm[0].item()), 0.0)
            self.assertEqual(float(sm[2].item()), 0.0)
            self.assertGreater(float(sm[1].item()), 0.5)

        # If real head_s44 + ley18_guard.pt exist, verify GuardedMoERouter silences C-centroid on real head_s44
        real_head = REPO_ROOT / "runs" / "v3-router-probe" / "head_s44" / "concept_mole.moe_colony"
        real_guard = REPO_ROOT / "runs" / "v3-router-probe" / "head_s44_guarded" / "ley18_guard.pt"
        if real_head.exists() and real_guard.exists():
            bh = GuardedMoERouter.wrap_bundle(NullExpertMoEBundle.load(real_head), real_guard)
            lg = bh._ley18_guard.guard
            rc_c = {14: lg.c_L14_1536.unsqueeze(0), 18: lg.c_L18_1536.unsqueeze(0), 22: torch.zeros(1, 1536)}
            _, r_real, s_real = bh.route_batch([rc_c], [4], [True])
            self.assertEqual(r_real, [False])
            self.assertEqual(float(s_real[0].item()), 0.0)

    def test_03_three_state_cascade_routing_invariants(self):
        """Verify GREEN(1), YELLOW_COMMIT(3, top-2 greedy), YELLOW->RED(8, canonical 0..7), RED(8), and Hybrid GREEN(2)."""
        torch.manual_seed(33)
        man, pts = _make_synthetic_manifold_and_stats(seed=33, d_comp=96)
        c14_96 = F.normalize(torch.eye(96)[0].unsqueeze(0).expand(6, -1), dim=-1)
        c18_96 = F.normalize(torch.eye(96)[1].unsqueeze(0).expand(6, -1), dim=-1)
        guard = Ley18SilenceGuard.fit_from_vectors(
            vecs_96_l14=c14_96, vecs_96_l18=c18_96,
            vecs_1536_l14=c14_96, vecs_1536_l18=c18_96,
            margin=0.015,
        )
        cascade = _make_deterministic_cascade(man, pts, guard, tau_green=0.35, tau_red=0.70, tau_agree=0.90)
        sel_bundle = _make_deterministic_selector_v2(man, pts)
        comp_7l = _make_identity_compressor(96)

        # Verify unit L27 agreement helper
        mu27 = cascade.mu_27
        v_a = mu27 + F.normalize(torch.eye(96)[5], dim=-1) * 2.0
        v_b = mu27 + F.normalize(torch.eye(96)[5], dim=-1) * 3.0
        v_c = mu27 + F.normalize(torch.eye(96)[6], dim=-1) * 2.0
        self.assertEqual(cascade.compute_l27_agreement((v_a.unsqueeze(0), torch.ones(1)), (v_b.unsqueeze(0), torch.ones(1)))[0], True)
        self.assertEqual(cascade.compute_l27_agreement((v_a.unsqueeze(0), torch.ones(1)), (v_c.unsqueeze(0), torch.ones(1)))[0], False)
        self.assertEqual(cascade.compute_l27_agreement(None, (v_b.unsqueeze(0), torch.ones(1))), (False, 0.0))

        # Verify C-like input with high entropy is still forced GREEN + silenced_by_ley18=True
        dec_c = cascade.decide_stage1(
            torch.full((4, 3), 5.0),
            {li: (c14_96[:2] if li == 14 else c18_96[:2], torch.ones(2)) for li in LAYERS_7},
            ntok=4, max_tokens=64, p_exp=torch.tensor([0.1, 0.4, 0.1, 0.4]), routed_h44=True,
        )
        self.assertEqual(dec_c.state, CASCADE_GREEN)
        self.assertFalse(dec_c.triggered)
        self.assertTrue(dec_c.silenced_by_ley18)
        self.assertFalse(dec_c.route_h44_green)

        # Run `_run_cascade_or_hybrid_arm` on 4 real prompts:
        #   q0: GREEN (ent=0.0 -> risk < 0.35)
        #   q1: YELLOW_COMMIT (ent=2.0 -> 0.35 <= risk < 0.70, k1=1, k2=3 agree on L27)
        #   q2: YELLOW_TO_RED (ent=2.0 -> 0.35 <= risk < 0.70, k1=1, k2=3 DISAGREE on L27)
        #   q3: RED (ent=5.0 -> risk >= 0.70)
        with tempfile.TemporaryDirectory() as td:
            head_bundle = _export_synthetic_moe_bundle(Path(td) / "head.moe_colony", d_model=96)
            # Router picks top-2 = (1, 3) (`bias[1..4] = [1, 4, 2, 0]` -> top2 indices 1, 2? Set [0, 4, 1, 3] -> top2 = (1, 3))
            Rh = ConceptGatedRouter.from_export_state(head_bundle.router).eval()
            with torch.no_grad():
                Rh.head.bias[0] = -4.0
                Rh.head.bias[1] = 0.0   # e0
                Rh.head.bias[2] = 4.0   # e1 (k1=1)
                Rh.head.bias[3] = 1.0   # e2
                Rh.head.bias[4] = 3.0   # e3 (k2=3)

            lreq = {k: SimpleNamespace(name=f"exp_{k}", lora_int_id=k + 1) for k in range(4)}
            call_log = []

            class _FakeCascadeEng:
                def enable_concept_tap(self, *a, **kw):
                    pass

                def generate_routed(self, prompts, routes, n=1, temperature=0.0, lora_requests=None, **kw):
                    call_log.append((len(prompts), float(temperature), [lr.name for lr in lora_requests] if lora_requests else None))
                    outs, cs, prs = [], [], []
                    if lora_requests is None and float(temperature) == 0.0:
                        # Stage 1: 4 prompts
                        ents = [0.0, 2.0, 2.0, 5.0]
                        anss = ["\\boxed{42}", "\\boxed{99}", "\\boxed{99}", "\\boxed{99}"]
                        for i, (ent, ans) in enumerate(zip(ents, anss)):
                            rc = {li: torch.eye(96)[20 + li].unsqueeze(0).expand(3, -1).clone() for li in LAYERS_7}
                            pr = torch.zeros(3, 5); pr[:, 0] = ent
                            outs.append([([1, 2, 3], True, ans)])
                            cs.append(rc)
                            prs.append([pr])
                        return outs, cs, prs

                    if lora_requests is not None:
                        # Distinguish Stage 2A vs Stage 2C by prompt tag `enc[qi][0][0]`
                        for p, lr in zip(prompts, lora_requests):
                            qi = p[0][0]
                            k = int(lr.name.split("_")[1])
                            rc = {li: torch.eye(96)[20 + li].unsqueeze(0).expand(3, -1).clone() for li in LAYERS_7}
                            if qi == 1:
                                # q1 (YELLOW_COMMIT): k=1 and k=3 share L27 direction -> cos >= 0.90; k=1 has lowest entropy
                                rc[27] = (mu27 + F.normalize(torch.eye(96)[70], dim=-1) * 3.0).unsqueeze(0).expand(3, -1)
                                ent = 0.0 if k == 1 else 3.0
                                ans = "\\boxed{42}" if k == 1 else "\\boxed{99}"
                            elif qi == 2:
                                # q2 (YELLOW_TO_RED): k=1 and k=3 orthogonal at L27 -> disagree; k=0 (in Stage 2C!) rescues with ent=0
                                vec = torch.eye(96)[70 + k]
                                rc[27] = (mu27 + F.normalize(vec, dim=-1) * 3.0).unsqueeze(0).expand(3, -1)
                                ent = 0.0 if k == 0 else 4.0
                                ans = "\\boxed{42}" if k == 0 else "\\boxed{99}"
                            else:
                                # q3 (RED): k=2 rescues with ent=0
                                ent = 0.0 if k == 2 else 4.0
                                ans = "\\boxed{42}" if k == 2 else "\\boxed{99}"
                            pr = torch.zeros(3, 5); pr[:, 0] = ent
                            outs.append([([1, 2, 3, 4], True, ans)])
                            cs.append(rc)
                            prs.append([pr])
                        return outs, cs, prs

                    # Stochastic host samples (temperature > 0): high entropy
                    for _ in prompts:
                        rc = {li: torch.eye(96)[30 + li].unsqueeze(0).expand(3, -1).clone() for li in LAYERS_7}
                        pr = torch.zeros(3, 5); pr[:, 0] = 6.0
                        outs.append([([1, 2, 3, 4, 5], True, "\\boxed{99}")])
                        cs.append(rc)
                        prs.append([pr])
                    return outs, cs, prs

            enc = [([qi, 10], 1) for qi in range(4)]
            out_casc = ceval._run_cascade_or_hybrid_arm(
                "cascade_v2",
                is_hybrid=False,
                prompts=["p0", "p1", "p2", "p3"],
                enc=enc,
                mts=[64, 64, 64, 64],
                golds=["42", "42", "42", "42"],
                ver="boxed",
                im_end=999,
                eval_seed=42,
                eng=_FakeCascadeEng(),
                comp_7l=comp_7l,
                sel_bundle=sel_bundle,
                cascade=cascade,
                head_bundle=head_bundle,
                Rh=Rh,
                lreq=lreq,
                merge_stage2=False,
            )

            self.assertEqual(out_casc["cascade_state"], [CASCADE_GREEN, CASCADE_YELLOW_COMMIT, CASCADE_YELLOW_TO_RED, CASCADE_RED])
            self.assertEqual(out_casc["extra_gens"], [0, 2, 7, 7])
            self.assertEqual(out_casc["total_gens"], [1, 3, 8, 8])
            self.assertEqual(out_casc["triggered"], [False, True, True, True])
            self.assertEqual(out_casc["draft_ok"], [True, False, False, False])
            self.assertEqual(out_casc["ok"], [True, True, True, True])
            # Chosen candidates: q0=-1, q1=1+1=2 (e1), q2=1+0=1 (e0, canonical!), q3=1+2=3 (e2)
            self.assertEqual(out_casc["choice"], [-1, 2, 1, 3])
            # Verify Stage 2A ran only top2 (1,3) for q1 & q2 + all 4 for q3; Stage 2C ran remaining (0,2) for q2 + 3 samples!
            self.assertEqual(call_log[1][2], ["exp_1", "exp_3", "exp_1", "exp_3", "exp_0", "exp_1", "exp_2", "exp_3"])
            self.assertEqual(call_log[2], (3, ceval.TEMP, None))           # q3 samples
            self.assertEqual(call_log[3][2], ["exp_0", "exp_2"])           # q2 expansion remaining experts
            self.assertEqual(call_log[4], (3, ceval.TEMP, None))           # q2 expansion samples

            # Hybrid mode on q0 (GREEN + routed_h44=True -> M=2 extra_gens=1, total_gens=2)
            call_log.clear()
            out_hyb = ceval._run_cascade_or_hybrid_arm(
                "hybrid_v2",
                is_hybrid=True,
                prompts=["p0"],
                enc=[([0, 10], 1)],
                mts=[64],
                golds=["42"],
                ver="boxed",
                im_end=999,
                eval_seed=42,
                eng=_FakeCascadeEng(),
                comp_7l=comp_7l,
                sel_bundle=sel_bundle,
                cascade=cascade,
                head_bundle=head_bundle,
                Rh=Rh,
                lreq=lreq,
                merge_stage2=False,
            )
            self.assertEqual(out_hyb["cascade_state"], [CASCADE_GREEN])
            self.assertEqual(out_hyb["extra_gens"], [1])
            self.assertEqual(out_hyb["total_gens"], [2])
            self.assertEqual(out_hyb["triggered"], [True])
            self.assertEqual(call_log[1][2], ["exp_1"])  # k_star = 1

    def test_04_train_serve_feature_parity_and_phase_eval_smoke(self):
        """Verify Stage-1 feature parity (offline vs live + K==0 finite) and mocked `phase_eval` ConceptTap re-arming & schema."""
        man, pts = _make_synthetic_manifold_and_stats(seed=41, d_comp=96)
        comp_7l = _make_identity_compressor(96)
        prop = torch.rand(4, 3) + 0.2
        cl = {int(li): (torch.randn(4, 96).half(), torch.ones(4).half()) for li in LAYERS_7}

        f_live = extract_stage1_alarm_features(prop, cl, LAYERS_7, man, pts, ntok=16, max_tokens=256)
        h_all = {"dom": {"s1": {"max_tok": 256, "ok": [True], "ntok": [16], "proprio": [prop], "comp_by_l": {li: [cl[li]] for li in LAYERS_7}}}}
        X_off, _, _ = ceval._extract_stage1_matrix(h_all, ["dom"], {"dom": [0]}, man, pts)
        self.assertEqual(tuple(f_live.shape), (D_DRAFT_ALARM,))
        self.assertEqual(float((f_live - X_off[0]).abs().max().item()), 0.0)

        # K == 0 / None Stage-1 features must be finite
        f_empty = extract_stage1_alarm_features(None, None, LAYERS_7, man, pts, ntok=0, max_tokens=256)
        self.assertEqual(tuple(f_empty.shape), (D_DRAFT_ALARM,))
        self.assertTrue(bool(torch.isfinite(f_empty).all().item()))

        # Mocked `phase_eval` smoke across host_a, head_s44_guarded, cascade_v2, hybrid_v2, host_b
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            out = runs / "v3-mole-select-v2"
            (runs / "v3-mole-select").mkdir(parents=True, exist_ok=True)
            out.mkdir(parents=True, exist_ok=True)
            torch.save(comp_7l, runs / "v3-mole-select" / "compressor_7L.pt")

            c14_96 = F.normalize(torch.eye(96)[0].unsqueeze(0).expand(6, -1), dim=-1)
            c18_96 = F.normalize(torch.eye(96)[1].unsqueeze(0).expand(6, -1), dim=-1)
            guard = Ley18SilenceGuard.fit_from_vectors(
                vecs_96_l14=c14_96, vecs_96_l18=c18_96,
                vecs_1536_l14=c14_96, vecs_1536_l18=c18_96,
                margin=0.015,
            )
            guard.save(runs / "v3-router-probe" / "head_s44_guarded" / "ley18_guard.pt")
            _export_synthetic_moe_bundle(runs / "v3-router-probe" / "head_s44" / "concept_mole.moe_colony", d_model=96, c_vec_14=c14_96[0])
            sel = _make_deterministic_selector_v2(man, pts)
            save_selector_v2(
                out / "selector_v2.pt", sel.model,
                manifold=man, proprio_type_stats=pts, layers=LAYERS_7, emb_layers=DEFAULT_EMB_LAYERS,
                delta_m8=0.1, delta_m3=0.1,
            )
            casc = _make_deterministic_cascade(man, pts, guard)
            casc.save(out / "cascade_v2.pt")

            fresh = {
                "gsm8k_std": [{"id": "g0", "prompt": "Q0", "answer": "42", "verifier": "boxed", "max_new_tokens": 64}],
                "C": [{"id": "c0", "prompt": "C0", "answer": "YES", "verifier": "exact", "max_new_tokens": 32}],
            }

            class _FakeTok:
                def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                    return msgs[-1]["content"]

                def encode(self, txt, add_special_tokens=False):
                    return [ord(c) for c in txt]

                def convert_tokens_to_ids(self, tok_str):
                    return 999

            class _FakeLoRARequest:
                def __init__(self, name, lora_int_id, path):
                    self.name = name
                    self.lora_int_id = lora_int_id
                    self.path = path

            tap_events = []

            class _FakeVLLM:
                def __init__(self, *a, **kw):
                    self.tok = kw.get("tok") or a[2]
                    self.max_model_len = int(kw.get("max_model_len", 2048))

                def acquire(self):
                    pass

                def release(self):
                    pass

                def enable_concept_tap(self, layers, chunk_size=6, capture_prompt_end=True, compressor=None):
                    tap_events.append(("enable", list(layers), chunk_size, capture_prompt_end, compressor is not None))

                def disable_concept_tap(self):
                    tap_events.append(("disable",))

                def generate_routed(
                    self,
                    prompts,
                    routes,
                    n=1,
                    temperature=0.0,
                    lora_requests=None,
                    return_concepts=False,
                    return_proprio=False,
                    **kw,
                ):
                    is_c = bool(prompts and prompts[0][0][0] == ord("C"))
                    lrs = lora_requests if lora_requests is not None else [None] * len(prompts)
                    outs, cs, prs = [], [], []
                    for _, lr_i in zip(prompts, lrs):
                        if is_c:
                            rc = {14: c14_96[0].unsqueeze(0).expand(3, -1).clone(),
                                  18: c18_96[0].unsqueeze(0).expand(3, -1).clone(),
                                  22: torch.eye(96)[3].unsqueeze(0).expand(3, -1).clone()}
                            for li in LAYERS_7:
                                rc.setdefault(li, torch.eye(96)[li].unsqueeze(0).expand(3, -1).clone())
                            pr = torch.zeros(3, 5); pr[:, 0] = 5.0
                            outs.append([([1, 2, 3], True, "YES")])
                        else:
                            rc = {li: torch.eye(96)[20 + li].unsqueeze(0).expand(3, -1).clone() for li in LAYERS_7}
                            pr = torch.zeros(3, 5); pr[:, 0] = 0.0 if lr_i is not None else 5.0
                            ans = "\\boxed{42}" if lr_i is not None else "\\boxed{99}"
                            outs.append([([1, 2, 3, 4], True, ans)])
                        cs.append(rc)
                        prs.append([pr])
                    if return_concepts and return_proprio:
                        return outs, cs, prs
                    if return_concepts:
                        return outs, cs
                    if return_proprio:
                        return outs, prs
                    return outs

            with (
                mock.patch("vllm.lora.request.LoRARequest", _FakeLoRARequest),
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()),
                mock.patch("colony_world.tools.v3_fresh_eval.build_fresh", return_value=fresh),
                mock.patch("colony_world.vllm_colony_engine.ColonyVLLMEngine", _FakeVLLM),
            ):
                args = SimpleNamespace(
                    runs_dir=str(runs),
                    out_dir=str(out),
                    limit=1,
                    rep=0,
                    seed=42,
                    arms=["host_a", "head_s44_guarded", "cascade_v2", "hybrid_v2", "host_b"],
                    selector_v2=None,
                    cascade_v2=None,
                    ley18_guard=None,
                    head_s44_dir=None,
                    select_s44_dir=None,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    ceval.phase_eval(args, out)

            # Verify ConceptTap was re-armed for head_s44_guarded ([14,18,22]) AND cascade_v2/hybrid_v2 (LAYERS_7)
            enabled_layers = [ev[1] for ev in tap_events if ev[0] == "enable"]
            self.assertIn([14, 18, 22], enabled_layers)
            self.assertGreaterEqual(enabled_layers.count(LAYERS_7), 2)

            rec_g = json.loads((out / "records_smoke" / "gsm8k_std.json").read_text(encoding="utf-8"))
            rec_c = json.loads((out / "records_smoke" / "C.json").read_text(encoding="utf-8"))

            for a in ("host_a", "host_b"):
                self.assertNotIn("draft_ok", rec_g["arms"][a])
                self.assertNotIn("cascade_state", rec_g["arms"][a])
            for a in ("cascade_v2", "hybrid_v2"):
                arm_g = rec_g["arms"][a]
                for key in ("ok", "n", "draft_ok", "draft_n", "triggered", "overrides", "choice", "cascade_state", "extra_gens", "total_gens"):
                    self.assertIn(key, arm_g)
                self.assertEqual(arm_g["draft_ok"], [False])
                self.assertEqual(arm_g["ok"], [True])
                self.assertEqual(arm_g["cascade_state"], [CASCADE_RED])
                self.assertEqual(arm_g["extra_gens"], [7])
                self.assertEqual(arm_g["total_gens"], [8])

            # Control C invariants: 0 alarms and 0 damages across all guarded/v2 arms
            for a in ("head_s44_guarded", "cascade_v2", "hybrid_v2"):
                arm_c = rec_c["arms"][a]
                self.assertEqual(arm_c["triggered"], [False])
                self.assertEqual(arm_c["ok"], [True])
                self.assertEqual(arm_c["total_gens"], [1])


if __name__ == "__main__":
    unittest.main()
