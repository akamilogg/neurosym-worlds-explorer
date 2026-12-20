"""Parity of `V3WorldsOp` (all worlds in one operator) with `V3SSMGraphOp` (one operator per colony)."""
import tempfile
import unittest
from pathlib import Path

import torch

from colony_serving.bundle import load_colony_manifest, load_colony_tensors
from colony_serving.runtime import ColonyBatchMetadata, build_runtime_op
from colony_serving.v3_worlds import V3WorldsOp, worlds_payload
from colony_world.v3 import EvoDevoConfig, EvoDevoDeveloper

L, H, D, W = 6, 256, 128, 3
OP = dict(comm_decay=0.70, gate_bias=-1.2, beta=0.06)


def step(op, rids, spans, starts, h, x):
    """One forward over `spans` = [(request, n_tokens, position of its first token)]; returns dense writes per layer."""
    tr, act, dec = [], [], {}
    for r, n, p0 in spans:
        tr += [rids[r]] * n
        act += [p0 + t >= starts[r] for t in range(n)]
        dec[rids[r]] = p0 > 0
    meta = ColonyBatchMetadata(token_colony_ids=["c"] * len(tr), token_req_ids=tr, token_active=torch.tensor(act),
                               token_f_scales=torch.ones(len(tr)), req_is_decode=dec)
    s = op.begin_step(len(tr), meta=meta, req_states=op._st)
    out = []
    for li in range(L):
        op.on_layer_pre(li, h[li], s)
        r = op.on_mlp_down_proj_pre(li, x[li], slice(None), meta, s, op._st)
        y = torch.zeros(len(tr), H)
        out.append(y if r is None else y.index_add(1, r[0], r[1].float()))
    return torch.stack(out)


class TestV3Worlds(unittest.TestCase):
    def test_matches_one_operator_per_colony(self):
        g = torch.Generator().manual_seed(0)
        dev = EvoDevoDeveloper(EvoDevoConfig(L=L, H=H, D=D, N=40), device="cpu")  # 40 on 8 MLP patches: some overlap
        th = torch.stack([dev.init_dna(seed=i, init_gate_bias=0.0) + 0.3 * torch.randn(dev.dna_dim, generator=g) for i in range(W)])
        pay = worlds_payload(dev, th, **OP)
        pay["tensors"] = {k: v.half().float() if v.is_floating_point() else v for k, v in pay["tensors"].items()}  # bundles store fp16
        many = V3WorldsOp(dict(pay["manifest"]), pay["tensors"], device="cpu")
        req_w = [2, 0, 1, 0]
        rids = [f"col|worlds|1|0|w{w}n1_{i}" for i, w in enumerate(req_w)]
        many._st = {r: many.init_request_state() for r in rids}
        one = []
        with tempfile.TemporaryDirectory() as tmp:
            for w in range(W):
                p = dev.export_bundle(th[w], Path(tmp) / f"{w}.colony", f"c{w}", **OP)
                one.append(build_runtime_op(load_colony_manifest(p), load_colony_tensors(p, device="cpu"), device=torch.device("cpu")))
        for op in one:
            op._st = {r: op.init_request_state() for r in rids}
        lens = [9, 5, 7, 4]
        starts = [n - 1 for n in lens]
        # two prefills; a prefill mixed with decodes; a chunked prefill; pure decodes
        plan = [[(0, 9, 0), (1, 5, 0)], [(0, 1, 9), (2, 7, 0), (1, 1, 5)], [(3, 3, 0), (0, 1, 10)], [(3, 1, 3), (1, 1, 6), (2, 1, 7)],
                [(0, 1, 11), (1, 1, 7), (2, 1, 8), (3, 1, 4)], [(3, 1, 5), (2, 1, 9), (1, 1, 8), (0, 1, 12)]]
        wrote = 0.0
        for spans in plan:
            M = sum(n for _, n, _ in spans)
            h, x = torch.randn(L, M, D, generator=g) * 3, torch.randn(L, M, H, generator=g) * 2
            got = step(many, rids, spans, starts, h, x)
            a = 0
            for r, n, p0 in spans:
                ref = step(one[req_w[r]], rids, [(r, n, p0)], starts, h[:, a:a + n], x[:, a:a + n])
                self.assertLess(float((got[:, a:a + n] - ref).abs().max()), 1e-5, f"request {r}, {n} tokens at {p0}, per layer {(got[:, a:a + n] - ref).abs().amax((1, 2)).tolist()}")
                wrote = max(wrote, float(ref.abs().max()))
                a += n
        self.assertGreater(wrote, 1e-2)

    def test_slots_are_reused(self):
        dev = EvoDevoDeveloper(EvoDevoConfig(L=L, H=H, D=D, N=12), device="cpu")
        pay = worlds_payload(dev, dev.init_dna(seed=0)[None], **OP)
        op = V3WorldsOp(dict(pay["manifest"]), pay["tensors"], device="cpu")
        st = [op.init_request_state() for _ in range(300)]  # grows past the first 256
        self.assertEqual(len({s["slot"] for s in st}), 300)
        n = len(op._free)
        for s in st:
            op.free_request_state(s)
        self.assertEqual(len(op._free), n + 300)


if __name__ == "__main__":
    unittest.main()
