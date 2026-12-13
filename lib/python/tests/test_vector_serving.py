"""Unit tests for V2SparseVectorOp, export_vector_bundle, per-layer doses, and System 1 per-colony dose routing."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_serving import (  # noqa: E402
    ARCH_V2_SPARSE_VECTOR,
    ColonyBatchMetadata,
    ColonyRegistry,
    ColonyRouter,
    V2SparseVectorOp,
    export_vector_bundle,
    load_colony_manifest,
    strip_format_instructions,
)
from colony_serving.fused import get_fused  # noqa: E402


class _TinyDummyEncoder:
    target_layer = 2

    def encode(self, text: str) -> torch.Tensor:
        low = strip_format_instructions(text).lower()
        if any(w in low for w in ("apples", "dollars", "train", "total", "hours")):
            return F.normalize(torch.tensor([1.0, 0.1, 0.0, 0.0]), dim=0)
        return F.normalize(torch.tensor([0.0, 0.0, 1.0, 0.1]), dim=0)


class TestVectorServingAndDoseRouting(unittest.TestCase):
    def test_vector_bundle_exact_math_and_layer_doses(self):
        L, H = 4, 16
        union = [
            torch.tensor([2, 7, 11]),
            None,
            torch.tensor([0, 5]),
            torch.tensor([3, 8, 12, 15]),
        ]
        constant = [
            torch.tensor([0.5, -0.25, 0.75]),
            None,
            torch.tensor([1.0, -0.5]),
            torch.tensor([0.2, 0.4, -0.6, 0.8]),
        ]
        layer_doses = [1.0, 1.0, 0.0, 2.5]  # layer 2 silenced, layer 3 amplified 2.5x

        with tempfile.TemporaryDirectory() as td:
            bdir = export_vector_bundle(
                Path(td) / "math_soup.colony",
                "math_soup",
                union=union,
                constant=constant,
                L=L,
                H=H,
                beta=0.04,
                f_scale=2.0,
                layer_doses=layer_doses,
                dtype=torch.float32,
            )
            m = load_colony_manifest(bdir)
            self.assertEqual(m["arch"], ARCH_V2_SPARSE_VECTOR)
            self.assertAlmostEqual(m["default_f_scale"], 2.0)
            self.assertTrue(m["has_layer_doses"])

            reg = ColonyRegistry(device="cpu", host_L=L, host_H=H)
            reg.register(bdir)
            op = reg.get_op("math_soup")
            self.assertIsInstance(op, V2SparseVectorOp)
            self.assertIsNone(get_fused(op))
            self.assertEqual(op.init_request_state(), {})

            # Mixed batch: req0 routed to math_soup (f_scale=2.0, start=1), req1 clean host (None)
            B, T = 2, 3
            meta = ColonyBatchMetadata.from_dense_batch(
                B, T, ["math_soup", None], ["r0", "r1"], [2.0, 0.0], [1, 0], device=torch.device("cpu")
            )
            groups = meta.build_token_groups(torch.device("cpu"))
            self.assertEqual(list(groups.keys()), ["math_soup"])
            grp = groups["math_soup"]
            scratch = op.begin_step(len(grp.tok_indices_cpu), group=grp, meta=meta, req_states={})

            x = torch.randn(B * T, H)
            x_sub = x.index_select(0, grp.tok_indices)
            # Layer 0: active on tokens 1, 2 (token 0 has active=False because start=1)
            res0 = op.on_mlp_down_proj_pre(0, x_sub, grp.tok_indices, meta, scratch, {})
            self.assertIsNotNone(res0)
            u0, du0 = res0
            self.assertTrue(torch.equal(u0, union[0]))
            self.assertTrue(torch.allclose(du0[0], torch.zeros_like(du0[0])))
            expected1 = 2.0 * 0.04 * 1.0 * x_sub[1].norm() * constant[0]
            self.assertTrue(torch.allclose(du0[1], expected1, atol=1e-5))

            # Layer 1 (empty) and Layer 2 (layer_dose=0.0) both return None
            self.assertIsNone(op.on_mlp_down_proj_pre(1, x_sub, grp.tok_indices, meta, scratch, {}))
            self.assertIsNone(op.on_mlp_down_proj_pre(2, x_sub, grp.tok_indices, meta, scratch, {}))

            # Layer 3: layer_dose=2.5 applied on top of f_scale=2.0
            res3 = op.on_mlp_down_proj_pre(3, x_sub, grp.tok_indices, meta, scratch, {})
            self.assertIsNotNone(res3)
            _, du3 = res3
            expected3 = 2.0 * 0.04 * 2.5 * x_sub[2].norm() * constant[3]
            self.assertTrue(torch.allclose(du3[2], expected3, atol=1e-5))

    def test_router_auto_syncs_per_colony_dose_and_abstains_ood(self):
        L, H = 4, 8
        sig = dict(
            encoder="host_mid_layer",
            layer=2,
            proto=F.normalize(torch.tensor([1.0, 0.1, 0.0, 0.0]), dim=0),
            sim_mean=0.95,
            sim_p10=0.80,
            neu_p95=0.25,
            ood_floor=0.40,
        )
        with tempfile.TemporaryDirectory() as td:
            bdir = export_vector_bundle(
                Path(td) / "math_soup.colony",
                "math_soup",
                union=[torch.tensor([0, 1])] * L,
                constant=[torch.tensor([0.5, -0.5])] * L,
                L=L,
                H=H,
                f_scale=2.25,
                routing_signature=sig,
            )
            reg = ColonyRegistry(device="cpu", host_L=L, host_H=H)
            router = ColonyRouter(encoder=_TinyDummyEncoder())
            reg.bind_router(router)
            reg.register(bdir)

            d_math = router.route("Problem: Ana bought 5 apples and 3 more. Show your calculations. End with 'Answer: <number>'.", registry=reg)
            self.assertEqual(d_math.colony_id, "math_soup")
            self.assertAlmostEqual(d_math.f_scale, 2.25)

            d_sci = router.route("Question: Which planet is closest to the Sun?\nA) Mercury\nB) Venus", registry=reg)
            self.assertIsNone(d_sci.colony_id)
            self.assertEqual(d_sci.f_scale, 0.0)

    def test_strip_format_instructions_calc_and_std(self):
        s1 = strip_format_instructions("Problem: What is 2+2?\nShow your calculations. Be concise (2-4 short lines). End with 'Answer: <number>'.")
        s2 = strip_format_instructions("What is 2+2?\nPlease reason step by step, and put your final answer within \\boxed{}.")
        self.assertEqual(s1, "What is 2+2?")
        self.assertEqual(s2, "What is 2+2?")


if __name__ == "__main__":
    unittest.main()
