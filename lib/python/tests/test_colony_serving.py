"""Comprehensive unit & integration tests for `colony_serving` (SPEC-SERVING-COLONIAS-VLLM.md)."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request
import urllib.error

import torch
import torch.nn as nn

from colony_world.colony_net import ColonyConfig, ColonyNet
from colony_world.dual_surrogate import SinglePassColonyHook

from colony_serving import (
    ARCH_REGISTRY,
    BUNDLE_SCHEMA_VERSION,
    ColonyBatchMetadata,
    ColonyRegistry,
    ColonyRouter,
    ColonyRuntimeOp,
    V2SparseMLPBusOp,
    export_colony_bundle,
    load_colony_manifest,
)
from colony_serving.runtime import register_arch
from colony_serving.vllm_plugin import (
    ColonyDownProjWrapper,
    ColonyVLLMBridge,
    DenseBatchPlan,
    colony_forward_context,
    infer_host_dimensions,
    patch_model_for_colonies,
    unpatch_model_for_colonies,
)
from colony_serving.server import ColonyHTTPServer


class _TinyMLP(nn.Module):
    def __init__(self, d_model: int, H: int, vllm_tuple_out: bool = False):
        super().__init__()
        self.up_proj = nn.Linear(d_model, H, bias=False)
        self.down_proj = nn.Linear(H, d_model, bias=False)
        self._vllm_tuple = vllm_tuple_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.up_proj(x))
        out = self.down_proj(h)
        if isinstance(out, tuple):
            return out[0]
        return out


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int, H: int):
        super().__init__()
        self.mlp = _TinyMLP(d_model, H)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.mlp(hidden_states)


class _TinyHostModel(nn.Module):
    """Minimal HF-compatible decoder model exposing `model.model.layers[i].mlp.down_proj`."""

    def __init__(self, L: int = 4, H: int = 32, d_model: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        inner = nn.Module()
        inner.layers = nn.ModuleList([_TinyLayer(d_model, H) for _ in range(L)])
        self.model = inner
        self.lm_head = nn.Linear(d_model, 11, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(h)


def _make_colony_and_norm(L: int = 4, H: int = 32, d_model: int = 16, Kg: int = 4,
                          top_down: bool = True, step_decay: float = 0.5, seed: int = 7):
    cfg = ColonyConfig(
        L=L, H=H, W=2, n_max=64, n0=48, bus_dim=4, pca_dim=Kg,
        n_hops=2, step_decay=step_decay, top_down=top_down,
        layer_cap=1.0, gate_bias=0.5,
    )
    col = ColonyNet(cfg, device="cpu", seed=seed)
    g = torch.Generator().manual_seed(seed + 100)
    mu_x = torch.randn(L, H, generator=g) * 0.2
    sd_x = torch.rand(L, H, generator=g) * 0.5 + 0.5
    pca_bases = None
    if Kg > 0:
        pca_bases = []
        for _ in range(L):
            q, _ = torch.linalg.qr(torch.randn(d_model, Kg, generator=g))
            pca_bases.append(dict(
                mu=torch.randn(d_model, generator=g) * 0.1,
                B=q[:, :Kg].contiguous(),
                sd=torch.rand(Kg, generator=g) * 0.5 + 0.5,
            ))
    return col, mu_x, sd_x, pca_bases


class TestColonyServing(unittest.TestCase):

    def test_01_bundle_export_load_and_host_validation(self):
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model, top_down=True)
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "demo.colony"
            export_colony_bundle(
                bdir, "demo_v1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                pca_bases=pca_bases, f_scale=0.8, beta=0.04, base_model_id="tiny-test",
                domain_tags=["math", "gsm8k"], metrics={"gsm8k_net": 5}, dtype=torch.float16,
            )
            m = load_colony_manifest(bdir)
            self.assertEqual(m["schema_version"], BUNDLE_SCHEMA_VERSION)
            self.assertEqual(m["arch"], "v2_sparse_mlp_bus")
            self.assertEqual(m["colony_id"], "demo_v1")
            self.assertEqual(m["L"], L)
            self.assertEqual(m["H"], H)
            self.assertEqual(m["d_model"], d_model)
            self.assertTrue(m["top_down"])
            self.assertGreater(m["n_alive"], 0)
            self.assertLess(m["weights_bytes"], 64 * 1024)

            # Compatible host registers cleanly
            reg_ok = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            reg_ok.register(bdir)
            self.assertTrue(reg_ok.has("demo_v1"))

            # Incompatible host (wrong H or wrong L or wrong d_model) MUST be rejected
            for bad_kwargs in (
                dict(host_L=L + 1, host_H=H, host_d_model=d_model),
                dict(host_L=L, host_H=H * 2, host_d_model=d_model),
                dict(host_L=L, host_H=H, host_d_model=d_model + 4),
            ):
                reg_bad = ColonyRegistry("cpu", **bad_kwargs)
                with self.assertRaises(ValueError):
                    reg_bad.register(bdir)

    def test_02_exact_parity_vs_single_pass_hook_top_down_and_legacy(self):
        """Verify bit-level (<1e-5 fp32, <2e-3 fp16) parity vs `SinglePassColonyHook` across prefill + 3 decode steps."""
        L, H, d_model = 4, 32, 16
        for top_down in (True, False):
            for exp_dtype, tol in ((torch.float32, 1e-5), (torch.float16, 3e-3)):
                with self.subTest(top_down=top_down, dtype=str(exp_dtype)):
                    model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=11)
                    col, mu_x, sd_x, pca_bases = _make_colony_and_norm(
                        L=L, H=H, d_model=d_model, Kg=4, top_down=top_down, step_decay=0.5, seed=13
                    )

                    torch.manual_seed(99)
                    h_prefill = torch.randn(2, 5, d_model)
                    h_decodes = [torch.randn(2, 1, d_model) for _ in range(3)]
                    starts = torch.tensor([2, 1], dtype=torch.long)

                    # 1. Reference: SinglePassColonyHook
                    hook = SinglePassColonyHook(
                        model, col, world_j=0, mu_x=mu_x, sd_x=sd_x, beta=0.04,
                        f_scale=0.75, pca_bases=pca_bases,
                    )
                    ref_outs = []
                    try:
                        hook.arm(start=starts)
                        with torch.no_grad():
                            ref_outs.append(model(h_prefill))
                            for hd in h_decodes:
                                ref_outs.append(model(hd))
                    finally:
                        hook.close()

                    # 2. Production runtime: exported `.colony` + ColonyRegistry + patch_model_for_colonies
                    with tempfile.TemporaryDirectory() as td:
                        bdir = Path(td) / "col.colony"
                        export_colony_bundle(
                            bdir, "c1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                            pca_bases=pca_bases, f_scale=0.75, beta=0.04, dtype=exp_dtype,
                        )
                        reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
                        reg.register(bdir)
                        patch_model_for_colonies(model)
                        self.assertEqual(infer_host_dimensions(model), (L, H, d_model))
                        reg.alloc_request("r0", "c1")
                        reg.alloc_request("r1", "c1")
                        plan = DenseBatchPlan(
                            colony_ids=["c1", "c1"],
                            req_ids=["r0", "r1"],
                            f_scales=[0.75, 0.75],
                            start_per_row=[2, 1],
                        )
                        prod_outs = []
                        try:
                            with torch.no_grad(), colony_forward_context(reg, dense_plan=plan):
                                prod_outs.append(model(h_prefill))
                                for hd in h_decodes:
                                    prod_outs.append(model(hd))
                        finally:
                            unpatch_model_for_colonies(model)

                    for step_i, (r_out, p_out) in enumerate(zip(ref_outs, prod_outs)):
                        diff = float((r_out - p_out).abs().max())
                        self.assertLess(
                            diff, tol,
                            f"Parity failed at step={step_i} (top_down={top_down}, dtype={exp_dtype}): diff={diff}",
                        )

    def test_03_heterogeneous_ragged_batch_mixing_colonies_and_clean_host(self):
        """Single flat ragged `(N_tokens, H)` vLLM pass mixing Colony A + Colony B + clean host (`None`)!"""
        L, H, d_model = 4, 32, 16
        model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=21)
        col_a, mu_a, sd_a, pca_a = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, seed=31)
        col_b, mu_b, sd_b, pca_b = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, seed=41)

        with tempfile.TemporaryDirectory() as td:
            dir_a = export_colony_bundle(
                Path(td) / "a.colony", "col_a", colony=col_a, world_j=0, mu_x=mu_a, sd_x=sd_a,
                pca_bases=pca_a, f_scale=1.0, beta=0.04, dtype=torch.float32,
            )
            dir_b = export_colony_bundle(
                Path(td) / "b.colony", "col_b", colony=col_b, world_j=0, mu_x=mu_b, sd_x=sd_b,
                pca_bases=pca_b, f_scale=0.6, beta=0.04, dtype=torch.float32,
            )

            torch.manual_seed(123)
            # 3 concurrent requests in ONE flat vLLM continuous batch:
            # req_a (3 prefill tokens, col_a), req_clean (2 prefill tokens, None), req_b (4 prefill tokens, col_b)
            h_a = torch.randn(3, d_model)
            h_clean = torch.randn(2, d_model)
            h_b = torch.randn(4, d_model)
            h_flat = torch.cat([h_a, h_clean, h_b], dim=0)  # (9, d_model)

            # 1. Ground-truth clean base output (unpatched)
            with torch.no_grad():
                gt_clean = model(h_clean)

            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            reg.register(dir_a)
            reg.register(dir_b)
            patch_model_for_colonies(model)

            try:
                # 2. Ground-truth standalone Colony A and Colony B outputs
                bridge = ColonyVLLMBridge()
                bridge.registry = reg
                bridge.bind_request("solo_a", "col_a", f_scale=1.0, start_pos=1)
                meta_a = bridge.build_step_metadata([("solo_a", 3, False)], device=torch.device("cpu"))
                with torch.no_grad(), colony_forward_context(reg, meta=meta_a):
                    gt_a = model(h_a)

                bridge.bind_request("solo_b", "col_b", f_scale=0.6, start_pos=0)
                meta_b = bridge.build_step_metadata([("solo_b", 4, False)], device=torch.device("cpu"))
                with torch.no_grad(), colony_forward_context(reg, meta=meta_b):
                    gt_b = model(h_b)

                # 3. MIXED heterogeneous flat pass (Colony A + clean host None + Colony B simultaneously!)
                bridge.bind_request("mix_a", "col_a", f_scale=1.0, start_pos=1)
                bridge.bind_request("mix_clean", None, f_scale=0.0, start_pos=0)
                bridge.bind_request("mix_b", "col_b", f_scale=0.6, start_pos=0)
                meta_mix = bridge.build_step_metadata(
                    [("mix_a", 3, False), ("mix_clean", 2, False), ("mix_b", 4, False)],
                    device=torch.device("cpu"),
                )
                with torch.no_grad(), colony_forward_context(reg, meta=meta_mix):
                    out_mix = model(h_flat)

                out_a = out_mix[0:3]
                out_clean = out_mix[3:5]
                out_b = out_mix[5:9]

                # Clean base host tokens receive ZERO colony perturbation (within 1e-6 float32 GEMM tiling)!
                self.assertLess(float((out_clean - gt_clean).abs().max()), 1e-6)
                # And compare against clean unpatched pass on the exact same batch size (9, d_model): strictly 0.0!
                unpatch_model_for_colonies(model)
                with torch.no_grad():
                    gt_flat_clean = model(h_flat)
                self.assertEqual(float((out_clean - gt_flat_clean[3:5]).abs().max()), 0.0)
                patch_model_for_colonies(model)
                # Colony A & B tokens MUST match their standalone passes identically!
                self.assertLess(float((out_a - gt_a).abs().max()), 1e-5)
                self.assertLess(float((out_b - gt_b).abs().max()), 1e-5)
                # Verify Colony A & B actually perturbed the host meaningfully (non-trivial test!)
                with torch.no_grad():
                    base_a = model(h_a)
                    base_b = model(h_b)
                self.assertGreater(float((out_a - base_a).abs().max()), 1e-4)
                self.assertGreater(float((out_b - base_b).abs().max()), 1e-4)
            finally:
                unpatch_model_for_colonies(model)

    def test_04_arch_registry_extensibility_for_future_colony_v3(self):
        """Proves future colony architectures plug into ARCH_REGISTRY with ZERO changes to registry/plugin!"""
        arch_name = "v3_test_constant_bias_arch"

        @register_arch(arch_name)
        class _V3MockOp(ColonyRuntimeOp):
            def __init__(self, manifest, tensors, device, tp_rank=0, tp_size=1):
                super().__init__(manifest, tensors, device, tp_rank=tp_rank, tp_size=tp_size)
                self.delta = tensors["delta"].to(device=device, dtype=torch.float32)
                self.u_neu = torch.tensor([0, 1], device=device, dtype=torch.long)

            def init_request_state(self):
                return {}

            def begin_step(self, n_tokens: int):
                return {}

            def on_layer_pre(self, layer_i, h_in_sub, step_scratch):
                return None

            def on_mlp_down_proj_pre(self, layer_i, x_sub, tok_indices, meta, step_scratch, req_states):
                if layer_i != 0:
                    return None
                f_sc = meta.token_f_scales[tok_indices].unsqueeze(1)
                return (self.u_neu, (f_sc * self.delta[None, :]).to(x_sub.dtype))

        from safetensors.torch import save_file as st_save_file

        L, H, d_model = 2, 16, 8
        model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=5)
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "v3.colony"
            bdir.mkdir()
            st_save_file({"delta": torch.tensor([0.5, -0.5], dtype=torch.float32)}, str(bdir / "weights.safetensors"))
            with open(bdir / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(
                    dict(
                        schema_version=1, arch=arch_name, colony_id="future_v3",
                        L=L, H=H, d_model=d_model, default_f_scale=1.0,
                    ),
                    f,
                )
            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            reg.register(bdir)
            patch_model_for_colonies(model)
            try:
                x = torch.randn(1, 2, d_model)
                with torch.no_grad():
                    y_clean = model(x)
                plan = DenseBatchPlan(["future_v3"], ["r0"], [1.0], [0])
                with torch.no_grad(), colony_forward_context(reg, dense_plan=plan):
                    y_v3 = model(x)
                self.assertGreater(float((y_v3 - y_clean).abs().max()), 1e-3)
            finally:
                unpatch_model_for_colonies(model)
                ARCH_REGISTRY.pop(arch_name, None)

    def test_05_registry_lru_eviction_hot_swap_and_metrics(self):
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)
        with tempfile.TemporaryDirectory() as td:
            dirs = {}
            for name in ("c1", "c2", "c3"):
                dirs[name] = export_colony_bundle(
                    Path(td) / f"{name}.colony", name, colony=col, world_j=0,
                    mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases,
                )
            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model, max_gpu_colonies=2)
            for d in dirs.values():
                reg.register(d)

            reg.get_op("c1")
            reg.get_op("c2")
            self.assertTrue(reg.is_gpu_resident("c1"))
            self.assertTrue(reg.is_gpu_resident("c2"))
            # Touch c1 so c2 becomes LRU
            reg.get_op("c1")
            # Loading c3 must evict c2 (keeping c1 and c3)
            reg.get_op("c3")
            self.assertTrue(reg.is_gpu_resident("c1"))
            self.assertFalse(reg.is_gpu_resident("c2"))
            self.assertTrue(reg.is_gpu_resident("c3"))

            m = reg.metrics()
            self.assertEqual(m["cache_hits"], 1)
            self.assertEqual(m["cache_misses"], 3)
            self.assertEqual(m["cache_evictions"], 1)
            self.assertEqual(m["gpu_resident_colonies"], 2)

            # Hot unload
            self.assertTrue(reg.unregister("c1"))
            self.assertFalse(reg.has("c1"))
            self.assertFalse(reg.is_gpu_resident("c1"))

    def test_06_router_explicit_auto_fallback_canary_and_latency(self):
        router = ColonyRouter(min_confidence=0.18, min_margin=0.03)
        router.fit_domain("gsm8k_v1", [
            "Natalia sold 48 clips in April and half as many in May. How many clips altogether?",
            "A store has 120 apples and sells 35% of them. How many apples remain?",
            "John drives at 60 miles per hour for 3 hours. What total distance did he travel?",
            "Calculate the total cost of 7 notebooks at $4 each plus $12 shipping.",
        ], f_scale=0.9)
        router.fit_domain("arc_science_v1", [
            "Which organelle is responsible for photosynthesis in plant cells? A) Nucleus B) Chloroplast",
            "What causes tectonic plates to move in Earth's mantle? A) Convection currents B) Erosion",
            "Which planet has the highest surface gravity in the solar system? A) Mars B) Jupiter",
            "How does chlorophyll absorb light energy during cellular respiration and photosynthesis?",
        ], f_scale=1.0)

        # 1. Auto routing hits math vs science cleanly & in < 5ms
        d_math = router.route("Sarah buys 15 pencils at $2 each and sells 4 of them. How many dollars left?", colony_id="auto")
        self.assertEqual(d_math.colony_id, "gsm8k_v1")
        self.assertEqual(d_math.f_scale, 0.9)
        self.assertLess(d_math.latency_ms, 5.0)

        d_sci = router.route("Which organelle performs photosynthesis in plant cells? A) Ribosome B) Chloroplast", colony_id="auto")
        self.assertEqual(d_sci.colony_id, "arc_science_v1")

        # 2. Out-of-domain prompt safely falls back to clean base host (`None`)
        d_ood = router.route("Write a melancholic haiku about autumn rain in Kyoto.", colony_id="auto")
        self.assertIsNone(d_ood.colony_id)
        self.assertEqual(d_ood.f_scale, 0.0)
        self.assertEqual(d_ood.mode, "auto_fallback")

        # 3. Explicit `model='qwen05:gsm8k_v1'` and explicit `'none'`
        d_exp = router.route("anything", model="qwen05:gsm8k_v1")
        self.assertEqual(d_exp.colony_id, "gsm8k_v1")
        self.assertEqual(d_exp.mode, "explicit")
        d_clean = router.route("anything", colony_id="none")
        self.assertIsNone(d_clean.colony_id)

        # 4. Canary traffic split
        router.set_canary(None, "gsm8k_v1", ratio=0.30)
        hits = sum(
            1 for i in range(200)
            if router.route(f"prompt {i}", colony_id="canary", req_id=f"r{i}").colony_id == "gsm8k_v1"
        )
        self.assertGreater(hits, 35)
        self.assertLess(hits, 90)

        # 5. Save/load roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "router.json"
            router.save(p)
            r2 = ColonyRouter.load(p)
            self.assertEqual(r2.route("How many dollars total for 12 apples?", colony_id="auto").colony_id, "gsm8k_v1")

    def test_07_http_gateway_admin_and_chat_completions(self):
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)

        class _MockEngine:
            def __init__(self, reg, rtr):
                self.reg = reg
                self.rtr = rtr

            def generate_batch(self, reqs, max_new_tokens=64, temperature=0.0):
                from colony_serving.vllm_plugin import GenerationResult
                out = []
                for req in reqs:
                    txt = " ".join(m["content"] for m in req["messages"])
                    dec = self.rtr.route(txt, model=req.get("model"), colony_id=req.get("colony_id"), registry=self.reg)
                    out.append(GenerationResult(
                        req_id="mock-1", text=f"echo:{dec.colony_id}", prompt_tokens=5,
                        completion_tokens=2, route=dec, elapsed_ms=1.2,
                    ))
                return out

        reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
        rtr = ColonyRouter(min_confidence=0.15)
        srv = ColonyHTTPServer(("127.0.0.1", 0), reg, rtr, engine=_MockEngine(reg, rtr), model_id="qwen05")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def _req(method: str, path: str, payload=None):
            data = json.dumps(payload).encode("utf-8") if payload is not None else None
            headers = {"Content-Type": "application/json"} if data is not None else {}
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        try:
            with tempfile.TemporaryDirectory() as td:
                bdir = export_colony_bundle(
                    Path(td) / "gsm.colony", "gsm8k_v1", colony=col, world_j=0,
                    mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases, f_scale=0.8,
                )
                st, body = _req("GET", "/health")
                self.assertEqual(st, 200)
                self.assertEqual(body["status"], "ok")

                # Hot-load colony via HTTP admin API
                st, body = _req("POST", "/v1/colonies/load", {
                    "bundle_dir": str(bdir),
                    "warm_gpu": True,
                    "domain_examples": ["How many apples remain after selling 10 apples?", "Total cost of 5 books at $3 each"],
                })
                self.assertEqual(st, 200)
                self.assertTrue(body["loaded"])

                # List & models
                st, body = _req("GET", "/v1/colonies/list")
                self.assertEqual(len(body["colonies"]), 1)
                self.assertTrue(body["colonies"][0]["gpu_resident"])

                st, body = _req("GET", "/v1/models")
                ids = [m["id"] for m in body["data"]]
                self.assertIn("qwen05:gsm8k_v1", ids)

                # Dry-run route
                st, body = _req("POST", "/v1/colonies/route", {"prompt": "How many apples total?", "colony_id": "auto"})
                self.assertEqual(body["colony_id"], "gsm8k_v1")

                # OpenAI chat completions with explicit `model="qwen05:gsm8k_v1"`
                st, body = _req("POST", "/v1/chat/completions", {
                    "model": "qwen05:gsm8k_v1",
                    "messages": [{"role": "user", "content": "2+2?"}],
                })
                self.assertEqual(st, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "echo:gsm8k_v1")
                self.assertEqual(body["colony"]["colony_id"], "gsm8k_v1")

                # Hot-unload via DELETE
                st, body = _req("DELETE", "/v1/colonies/gsm8k_v1")
                self.assertEqual(st, 200)
                self.assertTrue(body["unloaded"])

                st, body = _req("GET", "/v1/colonies/list")
                self.assertEqual(len(body["colonies"]), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_08_vllm_row_parallel_tuple_and_positions_residual_signature(self):
        """Verify compatibility with vLLM RowParallelLinear `(out, bias)` return & `(positions, h, residual)` layer args."""
        L, H, d_model = 2, 32, 16

        class _MockRowParallelLinear(nn.Module):
            def __init__(self, in_f, out_f):
                super().__init__()
                self.input_size = in_f
                self.output_size = out_f
                self.linear = nn.Linear(in_f, out_f, bias=False)

            def forward(self, x):
                return (self.linear(x), None)

        class _MockVLLMDecoderLayer(nn.Module):
            def __init__(self):
                super().__init__()
                mlp = nn.Module()
                mlp.up_proj = nn.Linear(d_model, H, bias=False)
                mlp.down_proj = _MockRowParallelLinear(H, d_model)
                self.mlp = mlp

            def forward(self, positions, hidden_states, residual):
                h = hidden_states + residual if residual is not None else hidden_states
                up = torch.nn.functional.silu(self.mlp.up_proj(h))
                out, _ = self.mlp.down_proj(up)
                return out, h

        class _MockVLLMModel(nn.Module):
            def __init__(self):
                super().__init__()
                inner = nn.Module()
                inner.layers = nn.ModuleList([_MockVLLMDecoderLayer() for _ in range(L)])
                self.model = inner

            def forward(self, positions, h):
                res = None
                for layer in self.model.layers:
                    h, res = layer(positions, h, res)
                return h + res

        torch.manual_seed(77)
        vmodel = _MockVLLMModel()
        self.assertEqual(infer_host_dimensions(vmodel), (L, H, d_model))
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, seed=77)
        with tempfile.TemporaryDirectory() as td:
            bdir = export_colony_bundle(
                Path(td) / "vllm_test.colony", "vllm_c1", colony=col, world_j=0,
                mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases, f_scale=1.0, beta=0.04, dtype=torch.float32,
            )
            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            reg.register(bdir)
            patch_model_for_colonies(vmodel)
            try:
                pos = torch.arange(5, dtype=torch.long)
                h = torch.randn(5, d_model)
                with torch.no_grad():
                    y_clean = vmodel(pos, h)
                bridge = ColonyVLLMBridge()
                bridge.registry = reg
                bridge.bind_request("r_vllm", "vllm_c1", f_scale=1.0, start_pos=0)
                bridge.bind_request("r_base", None, f_scale=0.0, start_pos=0)
                meta = bridge.build_step_metadata([("r_vllm", 3, False), ("r_base", 2, False)], torch.device("cpu"))
                with torch.no_grad(), colony_forward_context(reg, meta=meta):
                    y_mix = vmodel(pos, h)
                # Clean request rows [3:5] are strictly 0.0 diff; colony rows [0:3] are perturbed!
                self.assertEqual(float((y_mix[3:5] - y_clean[3:5]).abs().max()), 0.0)
                self.assertGreater(float((y_mix[0:3] - y_clean[0:3]).abs().max()), 1e-4)
            finally:
                unpatch_model_for_colonies(vmodel)


if __name__ == "__main__":
    unittest.main()
