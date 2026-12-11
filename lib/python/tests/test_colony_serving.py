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
from colony_world.dual_surrogate import MultiColonySinglePassHook, SinglePassColonyHook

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
    VLLMHTTPProxyEngine,
    colony_forward_context,
    encode_colony_request_id,
    infer_host_dimensions,
    parse_colony_request_id,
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

    def test_09_stacked_colony_exact_parity_vs_multi_colony_hook(self):
        """Verify <1e-5 parity between `MultiColonySinglePassHook` and `StackedColonyOp` across prefill + 3 decode steps."""
        L, H, d_model = 4, 32, 16
        for top_down in (True, False):
            with self.subTest(top_down=top_down):
                model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=51)
                c1, mu1, sd1, pca1 = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=top_down, seed=61)
                c2, mu2, sd2, pca2 = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=top_down, seed=71)

                torch.manual_seed(2026)
                h_pre = torch.randn(2, 4, d_model)
                h_decs = [torch.randn(2, 1, d_model) for _ in range(3)]
                starts = torch.tensor([1, 2], dtype=torch.long)

                # 1. Ground truth: MultiColonySinglePassHook
                hook = MultiColonySinglePassHook(
                    model,
                    [
                        dict(colony=c1, world_j=0, f_scale=0.8, mu_x=mu1, sd_x=sd1, pca_bases=pca1),
                        dict(colony=c2, world_j=0, f_scale=0.6, mu_x=mu2, sd_x=sd2, pca_bases=pca2),
                    ],
                    beta=0.04,
                )
                ref_outs = []
                try:
                    hook.arm(start=starts)
                    with torch.no_grad():
                        ref_outs.append(model(h_pre))
                        for hd in h_decs:
                            ref_outs.append(model(hd))
                finally:
                    hook.close()

                # 2. Production runtime: inline stack `"c1@0.8+c2@0.6"` in ColonyRegistry!
                with tempfile.TemporaryDirectory() as td:
                    d1 = export_colony_bundle(
                        Path(td) / "c1.colony", "c1", colony=c1, world_j=0, mu_x=mu1, sd_x=sd1,
                        pca_bases=pca1, f_scale=0.8, beta=0.04, dtype=torch.float32,
                    )
                    d2 = export_colony_bundle(
                        Path(td) / "c2.colony", "c2", colony=c2, world_j=0, mu_x=mu2, sd_x=sd2,
                        pca_bases=pca2, f_scale=0.6, beta=0.04, dtype=torch.float32,
                    )
                    reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
                    reg.register(d1)
                    reg.register(d2)
                    self.assertTrue(reg.has("c1@0.8+c2@0.6"))
                    patch_model_for_colonies(model)
                    reg.alloc_request("r0", "c1@0.8+c2@0.6")
                    reg.alloc_request("r1", "c1@0.8+c2@0.6")
                    plan = DenseBatchPlan(
                        colony_ids=["c1@0.8+c2@0.6", "c1@0.8+c2@0.6"],
                        req_ids=["r0", "r1"],
                        f_scales=[1.0, 1.0],
                        start_per_row=[1, 2],
                    )
                    prod_outs = []
                    try:
                        with torch.no_grad(), colony_forward_context(reg, dense_plan=plan):
                            prod_outs.append(model(h_pre))
                            for hd in h_decs:
                                prod_outs.append(model(hd))
                    finally:
                        unpatch_model_for_colonies(model)

                for step_i, (r_out, p_out) in enumerate(zip(ref_outs, prod_outs)):
                    diff = float((r_out - p_out).abs().max())
                    self.assertLess(diff, 1e-5, f"Stack parity failed at step={step_i} (top_down={top_down}): diff={diff}")

    def test_10_dynamic_microbatcher_coalesces_concurrent_http_requests(self):
        """6 concurrent HTTP requests coalesce into heterogeneous batches in `DynamicMicroBatcher`."""
        from concurrent.futures import ThreadPoolExecutor
        import time as _time

        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)
        batch_sizes_seen = []

        class _SlowMockEngine:
            def __init__(self, reg, rtr):
                self.reg = reg
                self.rtr = rtr

            def generate_batch(self, reqs, max_new_tokens=64, temperature=0.0):
                from colony_serving.vllm_plugin import GenerationResult
                batch_sizes_seen.append(len(reqs))
                _time.sleep(0.03)  # Simulate GPU batch time so concurrent arrivals queue up
                out = []
                for req in reqs:
                    txt = " ".join(m["content"] for m in req["messages"])
                    dec = self.rtr.route(txt, model=req.get("model"), colony_id=req.get("colony_id"), registry=self.reg)
                    out.append(GenerationResult(
                        req_id="mb", text=f"ok:{dec.colony_id}:{txt}", prompt_tokens=4,
                        completion_tokens=3, route=dec, elapsed_ms=30.0,
                    ))
                return out

        reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
        rtr = ColonyRouter()
        srv = ColonyHTTPServer(
            ("127.0.0.1", 0), reg, rtr, engine=_SlowMockEngine(reg, rtr), model_id="qwen05",
            max_batch_size=8, batch_wait_ms=25.0,
        )
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def _post(path: str, payload: dict):
            r = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            with tempfile.TemporaryDirectory() as td:
                b1 = export_colony_bundle(Path(td) / "c1.colony", "c1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases)
                _post("/v1/colonies/load", {"bundle_dir": str(b1)})

                def _fire(i: int):
                    cid = "c1" if (i % 2 == 0) else "none"
                    return _post("/v1/chat/completions", {
                        "model": "qwen05",
                        "colony_id": cid,
                        "messages": [{"role": "user", "content": f"q{i}"}],
                    })

                with ThreadPoolExecutor(max_workers=6) as ex:
                    resps = list(ex.map(_fire, range(6)))

                for i, body in enumerate(resps):
                    exp_cid = "c1" if (i % 2 == 0) else None
                    self.assertEqual(body["colony"]["colony_id"], exp_cid)
                    self.assertEqual(body["choices"][0]["message"]["content"], f"ok:{exp_cid}:q{i}")

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/colonies/metrics", timeout=5) as resp:
                    metrics = json.loads(resp.read().decode("utf-8"))
                bm = metrics["batcher"]
                self.assertEqual(bm["total_requests"], 6)
                self.assertGreaterEqual(bm["max_batch_seen"], 2)
                self.assertLess(bm["batches_executed"], 6)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_11_openai_sse_streaming_and_stack_admin_endpoint(self):
        """Verify `POST /v1/colonies/stack` and OpenAI-compatible SSE `stream=true` token chunks."""
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)

        class _StreamMockEngine:
            def __init__(self, reg, rtr):
                self.reg = reg
                self.rtr = rtr

            def generate_stream(self, req, max_new_tokens=64, temperature=0.0):
                txt = " ".join(m["content"] for m in req["messages"])
                dec = self.rtr.route(txt, model=req.get("model"), colony_id=req.get("colony_id"), registry=self.reg)
                for step, piece in enumerate(["Hello", " ", "world", "!"]):
                    yield dict(req_id="s1", delta=piece, token_id=step, step=step, route=dec, done=False)
                yield dict(
                    req_id="s1", delta="", done=True, finish_reason="stop",
                    prompt_tokens=3, completion_tokens=4, route=dec, elapsed_ms=2.5,
                )

        reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
        rtr = ColonyRouter()
        srv = ColonyHTTPServer(("127.0.0.1", 0), reg, rtr, engine=_StreamMockEngine(reg, rtr), model_id="qwen05")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        try:
            with tempfile.TemporaryDirectory() as td:
                d1 = export_colony_bundle(Path(td) / "c1.colony", "arc_q05", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases)
                d2 = export_colony_bundle(Path(td) / "c2.colony", "gsm_q05", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases)
                for d in (d1, d2):
                    r = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/colonies/load",
                        data=json.dumps({"bundle_dir": str(d)}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)

                # Register named stack via admin API
                r_st = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/colonies/stack",
                    data=json.dumps({
                        "stack_id": "arc_gsm",
                        "members": [["arc_q05", 0.8], ["gsm_q05", 0.6]],
                        "warm_gpu": True,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(r_st, timeout=5) as resp:
                    st_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(st_body["stacked"])
                self.assertEqual(st_body["manifest"]["arch"], "v2_stacked_colony")

                # Stream SSE response against the named stack
                r_sse = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "qwen05:arc_gsm",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(r_sse, timeout=5) as resp:
                    self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                    raw = resp.read().decode("utf-8")

                lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
                self.assertEqual(lines[-1], "data: [DONE]")
                chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
                text_out = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                self.assertEqual(text_out, "Hello world!")
                self.assertEqual(chunks[0]["colony"]["colony_id"], "arc_gsm")
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_12_system1_semantic_encoder_certainty_and_background_abstention(self):
        """Verify System 1 calibrated certainty, zero-lexical-overlap semantic generalization, and OOD abstention."""
        # Synthetic semantic encoder with 3 orthogonal semantic axes + isotropic baseline shift (like real LLM embeds!)
        base_bias = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.5])

        def _sem_enc(text: str) -> torch.Tensor:
            t = text.lower()
            v = base_bias.clone()
            if any(w in t for w in ("math", "clips", "dollars", "sum", "algebra", "budget", "apples")):
                v += torch.tensor([2.5, -0.3, -0.3, 0.0, 0.2, 0.0])
            if any(w in t for w in ("cell", "plant", "planet", "gravity", "biology", "mitochondria", "chloroplast")):
                v += torch.tensor([-0.3, 2.5, -0.3, 0.0, 0.0, 0.2])
            if any(w in t for w in ("poem", "haiku", "weather", "hello", "greeting", "dinner")):
                v += torch.tensor([-0.3, -0.3, 2.5, 0.0, 0.0, 0.0])
            if "ambiguous_mix" in t:
                v += torch.tensor([1.1, 1.1, 0.0, 0.0, 0.0, 0.0])
            return v

        router = ColonyRouter(min_certainty=0.50, min_ood_sim=0.15, semantic_weight=0.70, encoder=_sem_enc)
        router.fit_domain("gsm8k_v1", [
            "Natalia sold 48 clips in April. How many clips?",
            "Calculate the total dollars for 5 apples.",
            "Solve this math sum problem.",
        ], f_scale=0.9)
        router.fit_domain("arc_v1", [
            "Which cell organelle is in a plant? Chloroplast.",
            "Which planet has strongest gravity?",
            "Explain plant cell chloroplast structure.",
        ], f_scale=1.0)
        router.fit_background([
            "Hello there, nice greeting today.",
            "Write a short poem about weather.",
            "What should I cook for dinner tonight?",
        ])

        # 1. Zero lexical overlap with training prompts ("algebra budget" vs "clips/apples"), caught semantically!
        d_math = router.route("Compute my algebra budget", colony_id="auto")
        self.assertEqual(d_math.colony_id, "gsm8k_v1")
        self.assertGreater(d_math.certainty, 0.55)
        self.assertLess(d_math.entropy_norm, 0.5)
        self.assertEqual(d_math.decision_reason, "high_certainty")

        # 2. Zero lexical overlap biology prompt -> arc_v1
        d_bio = router.route("Function of mitochondria in biology", colony_id="auto")
        self.assertEqual(d_bio.colony_id, "arc_v1")
        self.assertGreater(d_bio.certainty, 0.55)

        # 3. Background / clean-host prompt -> abstains cleanly to None (0 damage!)
        d_bg = router.route("Compose a haiku about rainy weather", colony_id="auto")
        self.assertIsNone(d_bg.colony_id)
        self.assertEqual(d_bg.f_scale, 0.0)
        self.assertEqual(d_bg.mode, "auto_fallback")

        # 4. Ambiguous prompt sitting right between gsm8k and arc -> higher entropy & lower certainty!
        d_amb = router.route("ambiguous_mix", colony_id="auto")
        self.assertGreater(d_amb.entropy_norm, d_math.entropy_norm)
        self.assertLess(d_amb.certainty, d_math.certainty)

    def test_13_multiturn_context_shift_and_short_followup_carry(self):
        """Verify multi-turn `route_messages` carries short follow-ups and immediately switches on topic shift."""
        router = ColonyRouter(min_confidence=0.18, min_margin=0.03, short_followup_words=6)
        router.fit_domain("gsm8k_v1", [
            "Natalia sold 48 clips in April and half as many in May. How many clips altogether?",
            "A store has 120 apples and sells 35% of them. How many apples remain?",
            "Calculate the total cost of 7 notebooks at $4 each plus $12 shipping.",
        ], f_scale=0.9)
        router.fit_domain("arc_v1", [
            "Which organelle performs photosynthesis in plant cells? A) Nucleus B) Chloroplast",
            "What causes tectonic plates to move in Earth's mantle? A) Convection B) Erosion",
            "How does chlorophyll absorb light energy during photosynthesis in plants?",
        ], f_scale=1.0)

        # Turn 1: Science -> arc_v1
        m1 = [{"role": "user", "content": "Which organelle performs photosynthesis in plant cells? A) Nucleus B) Chloroplast"}]
        d1 = router.route_messages(m1, colony_id="auto")
        self.assertEqual(d1.colony_id, "arc_v1")
        self.assertFalse(d1.context_shift)

        # Turn 2: Short anaphoric follow-up -> carries arc_v1 without flickering!
        m2 = m1 + [
            {"role": "assistant", "content": "Answer: B"},
            {"role": "user", "content": "Why not A?"},
        ]
        d2 = router.route_messages(m2, colony_id="auto", prev_colony_id=d1.colony_id)
        self.assertEqual(d2.colony_id, "arc_v1")
        self.assertEqual(d2.mode, "auto_context_carry")
        self.assertFalse(d2.context_shift)

        # Turn 3: Sudden topic shift to math word problem -> switches immediately to gsm8k_v1!
        m3 = m2 + [
            {"role": "assistant", "content": "Nucleus stores DNA."},
            {"role": "user", "content": "Now calculate the total cost of 9 notebooks at $4 each plus $12 shipping. How many dollars?"},
        ]
        d3 = router.route_messages(m3, colony_id="auto", prev_colony_id=d2.colony_id)
        self.assertEqual(d3.colony_id, "gsm8k_v1")
        self.assertTrue(d3.context_shift)

        # Turn 4: Substantive shift to general creative writing -> falls back cleanly to base host (None)!
        m4 = m3 + [
            {"role": "assistant", "content": "Answer: 48"},
            {"role": "user", "content": "Thanks! Now write a melancholic autumn poem about rain falling gently over Kyoto gardens."},
        ]
        d4 = router.route_messages(m4, colony_id="auto", prev_colony_id=d3.colony_id)
        self.assertIsNone(d4.colony_id)
        self.assertTrue(d4.context_shift)
        self.assertEqual(d4.f_scale, 0.0)

    def test_14_http_route_messages_and_background_endpoint(self):
        """Verify `POST /v1/colonies/background` and multi-turn `POST /v1/colonies/route` diagnostics."""
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)
        reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
        rtr = ColonyRouter(min_confidence=0.15)
        srv = ColonyHTTPServer(("127.0.0.1", 0), reg, rtr, engine=None, model_id="qwen05")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        def _post(path: str, payload: dict):
            r = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            with tempfile.TemporaryDirectory() as td:
                b1 = export_colony_bundle(Path(td) / "m.colony", "math_v1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases)
                _post("/v1/colonies/load", {
                    "bundle_dir": str(b1),
                    "domain_examples": ["How many apples remain after selling 10 apples?", "Total cost of 5 books at $3 each"],
                })
                bg = _post("/v1/colonies/background", {
                    "examples": ["Write a short poem about the ocean waves", "Hello how are you doing today?"],
                })
                self.assertEqual(bg["background_count"], 2)

                r_mt = _post("/v1/colonies/route", {
                    "colony_id": "auto",
                    "prev_colony_id": "math_v1",
                    "messages": [
                        {"role": "user", "content": "Total cost of 8 books at $3 each?"},
                        {"role": "assistant", "content": "24"},
                        {"role": "user", "content": "Write a short poem about the ocean waves under moonlight."},
                    ],
                })
                self.assertIsNone(r_mt["colony_id"])
                self.assertTrue(r_mt["context_shift"])
                self.assertIn("certainty", r_mt)
                self.assertIn("entropy_norm", r_mt)
                self.assertIn("decision_reason", r_mt)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_15_zero_friction_embedded_bundle_signature_routing(self):
        """Hot-loading `.colony` bundles with embedded `routing_proto` auto-routes with ZERO `fit_domain` calls!"""
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)

        proto_math = torch.zeros(d_model)
        proto_math[0] = 1.0
        proto_sci = torch.zeros(d_model)
        proto_sci[1] = 1.0

        def _mock_mid_enc(text: str) -> torch.Tensor:
            t = text.lower()
            v = torch.zeros(d_model)
            if "ecuacion" in t or "croissants" in t:
                v[0] = 0.95
                v[2] = 0.31
            elif "fotosintesis" in t or "chloroplast" in t:
                v[1] = 0.95
                v[2] = 0.31
            else:
                v[3] = 1.0  # Orthogonal OOD direction!
            return v

        with tempfile.TemporaryDirectory() as td:
            d_m = export_colony_bundle(
                Path(td) / "math.colony", "math_v1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                pca_bases=pca_bases, f_scale=0.8,
                routing_signature=dict(proto=proto_math, layer=2, sim_mean=0.90, sim_p10=0.70, neu_p95=0.25, ood_floor=0.35),
            )
            d_s = export_colony_bundle(
                Path(td) / "sci.colony", "sci_v1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                pca_bases=pca_bases, f_scale=0.9,
                routing_signature=dict(proto=proto_sci, layer=2, sim_mean=0.90, sim_p10=0.70, neu_p95=0.25, ood_floor=0.35),
            )

            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            rtr = ColonyRouter(min_certainty=0.45, encoder=_mock_mid_enc)
            reg.bind_router(rtr)

            # ZERO fit_domain / ZERO training examples — just register the `.colony` bundles!
            reg.register(d_m)
            reg.register(d_s)

            dm = rtr.route("Una panaderia hornea croissants, ecuacion", colony_id="auto", registry=reg)
            self.assertEqual(dm.colony_id, "math_v1")
            self.assertEqual(dm.mode, "auto_signature")
            self.assertGreater(dm.certainty, 0.85)
            self.assertEqual(dm.f_scale, 0.8)

            ds = rtr.route("Como funciona la fotosintesis?", colony_id="auto", registry=reg)
            self.assertEqual(ds.colony_id, "sci_v1")
            self.assertEqual(ds.mode, "auto_signature")

            dood = rtr.route("Escribe un poema sobre el atardecer en Valencia", colony_id="auto", registry=reg)
            self.assertIsNone(dood.colony_id)
            self.assertEqual(dood.decision_reason, "ood_fallback")
            self.assertEqual(dood.f_scale, 0.0)

            # Hot-unload `math_v1` -> automatically disappears from router!
            reg.unregister("math_v1")
            dm_after = rtr.route("croissants", colony_id="auto", registry=reg)
            self.assertIsNone(dm_after.colony_id)

    def test_16_multiprocess_request_id_protocol_and_lazy_hot_load(self):
        """Verify `X-Request-Id` roundtrip (with vLLM `chatcmpl-` prefix) and lazy hot-load in worker bridge."""
        rid_single = encode_colony_request_id("gsm8k_q15", f_scale=0.8, start_pos=12, req_uid="abc123")
        self.assertEqual(parse_colony_request_id(rid_single), ("gsm8k_q15", 0.8, 12))
        self.assertEqual(parse_colony_request_id(f"chatcmpl-{rid_single}"), ("gsm8k_q15", 0.8, 12))

        rid_stack = encode_colony_request_id("arc_q05+gsm8k_q05", f_scale=1.0, start_pos=0, req_uid="stk99")
        self.assertEqual(parse_colony_request_id(f"cmpl-{rid_stack}"), ("arc_q05+gsm8k_q05", 1.0, 0))

        rid_clean = encode_colony_request_id(None, f_scale=0.0, start_pos=0, req_uid="cln00")
        self.assertEqual(parse_colony_request_id(f"chatcmpl-{rid_clean}"), (None, 0.0, 0))
        self.assertIsNone(parse_colony_request_id("chatcmpl-normal-uuid-without-colony"))

        # Test lazy hot-load from VLLM_COLONY_DIR when a brand-new `.colony` arrives via X-Request-Id
        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            export_colony_bundle(root / "fresh_v1.colony", "fresh_v1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases)
            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            bridge = ColonyVLLMBridge()
            bridge.registry = reg
            bridge.colony_root_dir = root
            self.assertFalse(reg.has("fresh_v1"))

            vllm_rid = f"chatcmpl-{encode_colony_request_id('fresh_v1', 0.75, 4, 'z1')}"
            cid, fs, st = bridge.resolve_request_route(vllm_rid)
            self.assertEqual((cid, fs, st), ("fresh_v1", 0.75, 4))
            self.assertTrue(reg.has("fresh_v1"))

    def test_17_vllm_v1_chunked_prefill_apc_and_decode_exact_state(self):
        """Verify chunked prefill (2 chunks) + APC `start_pos` + decode latch in `ColonyVLLMBridge`."""
        from types import SimpleNamespace

        L, H, d_model = 4, 32, 16
        model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=91)
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, step_decay=0.5, seed=92)
        with tempfile.TemporaryDirectory() as td:
            bdir = export_colony_bundle(
                Path(td) / "c1.colony", "c1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                pca_bases=pca_bases, f_scale=1.0, beta=0.04, dtype=torch.float32,
            )
            reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
            reg.register(bdir)
            bridge = ColonyVLLMBridge()
            bridge.registry = reg
            patch_model_for_colonies(model)

            rid = f"chatcmpl-{encode_colony_request_id('c1', 1.0, 2, 'chk1')}"
            runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=[rid]))

            try:
                # Step 1: Prefill chunk 1 (tokens 0..2 of a 6-token prompt, start_pos=2 -> active=[F, F, T], NO latch!)
                sched1 = SimpleNamespace(
                    scheduled_new_reqs=[SimpleNamespace(req_id=rid, prompt_token_ids=[1, 2, 3, 4, 5, 6], num_computed_tokens=0)],
                    scheduled_cached_reqs=None,
                    num_scheduled_tokens={rid: 3},
                    finished_req_ids=[],
                )
                spans1 = bridge.extract_v1_step_spans(runner, sched1)
                self.assertEqual(spans1, [(rid, 3, 0, 6, False)])
                meta1 = bridge.build_step_metadata(spans1, torch.device("cpu"))
                self.assertEqual(meta1.token_active.tolist(), [False, False, True])
                self.assertFalse(meta1.req_is_decode[rid])
                self.assertNotIn(rid, meta1.req_last_tok_idx)  # Intermediate chunk MUST NOT latch td_state!
                with torch.no_grad(), colony_forward_context(reg, meta=meta1):
                    _ = model(torch.randn(3, d_model))
                self.assertIsNone(reg.get_request_state(rid)["td_state"])

                # Step 2: Prefill chunk 2 (tokens 3..5 -> active=[T, T, T], final chunk -> MUST latch td_state!)
                sched2 = SimpleNamespace(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[rid], num_computed_tokens=[3]),
                    num_scheduled_tokens={rid: 3},
                    finished_req_ids=[],
                )
                spans2 = bridge.extract_v1_step_spans(runner, sched2)
                self.assertEqual(spans2, [(rid, 3, 3, 6, False)])
                meta2 = bridge.build_step_metadata(spans2, torch.device("cpu"))
                self.assertEqual(meta2.token_active.tolist(), [True, True, True])
                self.assertEqual(meta2.req_last_tok_idx[rid], 2)
                with torch.no_grad(), colony_forward_context(reg, meta=meta2):
                    _ = model(torch.randn(3, d_model))
                td_after_prefill = reg.get_request_state(rid)["td_state"]
                self.assertIsNotNone(td_after_prefill)

                # Step 3: Decode token (pos 6 >= prompt_len 6 -> is_decode=True, updates td_state!)
                sched3 = SimpleNamespace(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[rid], num_computed_tokens=[6]),
                    num_scheduled_tokens={rid: 1},
                    finished_req_ids=[],
                )
                spans3 = bridge.extract_v1_step_spans(runner, sched3)
                self.assertEqual(spans3, [(rid, 1, 6, 6, True)])
                meta3 = bridge.build_step_metadata(spans3, torch.device("cpu"))
                self.assertTrue(meta3.req_is_decode[rid])
                with torch.no_grad(), colony_forward_context(reg, meta=meta3):
                    _ = model(torch.randn(1, d_model))
                td_after_dec = reg.get_request_state(rid)["td_state"]
                self.assertGreater(float((td_after_dec - td_after_prefill).abs().max()), 1e-6)

                # Step 4: Finished request cleanup
                sched4 = SimpleNamespace(scheduled_new_reqs=[], scheduled_cached_reqs=None, num_scheduled_tokens={}, finished_req_ids=[rid])
                bridge.extract_v1_step_spans(runner, sched4)
                self.assertIsNone(reg.get_request_state(rid))
            finally:
                unpatch_model_for_colonies(model)

    def test_18_vllm_http_proxy_engine_and_sse_passthrough(self):
        """End-to-end test: ColonyHTTPServer -> VLLMHTTPProxyEngine -> mock `vllm serve` (normal + SSE stream)."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        captured_headers = []
        captured_payloads = []

        class _MockVLLMHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                xrid = self.headers.get("X-Request-Id", "")
                captured_headers.append(xrid)
                captured_payloads.append(body)
                parsed = parse_colony_request_id(f"chatcmpl-{xrid}")
                cid_seen = parsed[0] if parsed else "MISSING"

                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for piece in ("vllm:", str(cid_seen)):
                        ev = {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    resp = {
                        "id": f"chatcmpl-{xrid}",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": f"vllm:{cid_seen}"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        mock_vllm = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
        vllm_port = mock_vllm.server_address[1]
        threading.Thread(target=mock_vllm.serve_forever, daemon=True).start()

        L, H, d_model = 4, 32, 16
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model)
        reg = ColonyRegistry("cpu", host_L=L, host_H=H, host_d_model=d_model)
        rtr = ColonyRouter(min_confidence=0.15)
        proxy = VLLMHTTPProxyEngine(f"http://127.0.0.1:{vllm_port}", reg, rtr, vllm_model="qwen05")
        gw = ColonyHTTPServer(("127.0.0.1", 0), reg, rtr, engine=proxy, model_id="qwen05", max_batch_size=1, batch_wait_ms=0.0)
        gw_port = gw.server_address[1]
        threading.Thread(target=gw.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as td:
                bdir = export_colony_bundle(Path(td) / "gsm.colony", "gsm8k_v1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases, f_scale=0.8)
                reg.register(bdir)

                # 1. Non-streaming proxied call with explicit colony
                r1 = urllib.request.Request(
                    f"http://127.0.0.1:{gw_port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "qwen05:gsm8k_v1",
                        "messages": [{"role": "user", "content": "2+2?"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(r1, timeout=5) as resp:
                    b1 = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(b1["choices"][0]["message"]["content"], "vllm:gsm8k_v1")
                self.assertEqual(captured_payloads[0]["repetition_penalty"], 1.0)
                self.assertEqual(parse_colony_request_id(captured_headers[0])[:2], ("gsm8k_v1", 0.8))

                # 2. Streaming SSE passthrough with clean host (`none`)
                r2 = urllib.request.Request(
                    f"http://127.0.0.1:{gw_port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "qwen05",
                        "colony_id": "none",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(r2, timeout=5) as resp:
                    raw_sse = resp.read().decode("utf-8")
                lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")]
                self.assertEqual(lines[-1], "data: [DONE]")
                txt = "".join(json.loads(ln[6:])["choices"][0]["delta"].get("content", "") for ln in lines[:-1])
                self.assertEqual(txt, "vllm:None")
                self.assertIsNone(parse_colony_request_id(captured_headers[1])[0])
        finally:
            gw.shutdown()
            gw.server_close()
            mock_vllm.shutdown()
            mock_vllm.server_close()

    def test_19_vllm_v2_runner_hooks_follow_input_batch_layout(self):
        """V2 runner (vLLM 0.34): colony applied only to its request's rows, in the runner's own token order,
        with padding rows and clean-host rows untouched; dummy runs stay clean; finished requests are freed."""
        import os
        from types import SimpleNamespace
        from unittest import mock

        import numpy as np

        from colony_serving.vllm_plugin import get_active_colony_context, install_v2_runner_hooks

        L, H, d_model = 4, 32, 16
        model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=191)
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, seed=192)

        class _FakeV2Runner:
            """Mimics `vllm.v1.worker.gpu.model_runner.GPUModelRunner`: execute_model -> prepare_inputs -> forward."""

            def __init__(self, host):
                self._host = host
                self.model = None

            def load_model(self, *args, **kwargs):
                self.model = self._host

            def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
                return batch_req_state

            def execute_model(self, scheduler_output, input_batch=None, x=None, dummy_run=False):
                if not dummy_run:
                    input_batch = self.prepare_inputs(scheduler_output, input_batch, None, 0)
                with torch.no_grad():
                    return self.model(x)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            export_colony_bundle(
                root / "c1.colony", "c1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                pca_bases=pca_bases, f_scale=1.0, beta=0.04, dtype=torch.float32,
            )
            bridge = ColonyVLLMBridge()
            self.assertTrue(install_v2_runner_hooks(_FakeV2Runner, bridge))
            self.assertTrue(install_v2_runner_hooks(_FakeV2Runner, bridge))  # idempotent
            self.assertEqual(len(bridge.hooked_runners), 1)
            try:
                runner = _FakeV2Runner(model)
                with mock.patch.dict(os.environ, {"VLLM_COLONY_DIR": str(root)}):
                    runner.load_model()
                self.assertIsNotNone(bridge.registry)
                self.assertTrue(bridge.registry.has("c1"))
                self.assertIsInstance(model.model.layers[0].mlp.down_proj, ColonyDownProjWrapper)

                rid_a = f"cmpl-{encode_colony_request_id('c1', 1.0, 0, 'v2a')}-0"
                rid_b = "cmpl-plain-request-0"  # no colony protocol -> clean host
                # Runner order puts the clean request FIRST (2 tokens), then the colony request (3), then 1 pad row.
                ib = SimpleNamespace(
                    req_ids=[rid_b, rid_a], num_reqs=2,
                    num_scheduled_tokens=np.array([2, 3], dtype=np.int32),
                    num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
                    prefill_len_np=np.array([2, 3], dtype=np.int32),
                    is_prefilling_np=np.array([True, True]),
                    num_tokens=5, num_tokens_after_padding=6,
                )
                spans, n_rows = bridge.spans_from_input_batch(ib)
                self.assertEqual(spans, [(rid_b, 2, 0, 2, False), (rid_a, 3, 0, 3, False)])
                self.assertEqual(n_rows, 6)

                torch.manual_seed(5)
                x = torch.randn(6, d_model)
                with torch.no_grad():
                    y_clean = model(x)
                sched = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=None)
                y = runner.execute_model(sched, ib, x)
                self.assertIsNone(get_active_colony_context())

                torch.testing.assert_close(y[0:2], y_clean[0:2], rtol=0, atol=0)  # clean request
                torch.testing.assert_close(y[5:6], y_clean[5:6], rtol=0, atol=0)  # padding row
                self.assertGreater(float((y[2:5] - y_clean[2:5]).abs().max()), 1e-6)  # colony request changed

                # Reference: same 3 tokens of request A alone as a dense HF batch through the same registry.
                ref_rid = "dense-ref-a"
                bridge.registry.alloc_request(ref_rid, "c1")
                plan = DenseBatchPlan(colony_ids=["c1"], req_ids=[ref_rid], f_scales=[1.0], start_per_row=[0])
                with torch.no_grad(), colony_forward_context(bridge.registry, dense_plan=plan):
                    y_ref = model(x[2:5].unsqueeze(0))[0]
                bridge.registry.free_request(ref_rid)
                torch.testing.assert_close(y[2:5], y_ref, rtol=1e-5, atol=1e-5)
                self.assertIsNotNone(bridge.registry.get_request_state(rid_a))

                # Dummy/profile run: prepare_inputs is skipped -> clean host output.
                y_dummy = runner.execute_model(sched, None, x, dummy_run=True)
                torch.testing.assert_close(y_dummy, y_clean, rtol=0, atol=0)

                # Finished request is released at the start of the next step.
                runner.execute_model(SimpleNamespace(finished_req_ids={rid_a}, preempted_req_ids=set()), None, x, dummy_run=True)
                self.assertIsNone(bridge.registry.get_request_state(rid_a))
                self.assertNotIn(rid_a, bridge.req_routes)
            finally:
                unpatch_model_for_colonies(model)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the fused Triton path")
    def test_21_fused_triton_stack_matches_eager_runtime(self):
        """The fused per-layer Triton kernel reproduces the eager runtime (single, stack, mixed batch; td bank)."""
        import os
        from unittest import mock
        from colony_serving.fused import HAS_TRITON, get_fused
        if not HAS_TRITON:
            self.skipTest("Triton not available")
        L, H, d_model, B = 4, 32, 16, 3
        dev = torch.device("cuda")
        cols = [_make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, seed=s) for s in (61, 71)]
        cases = {
            "stack": (["c1@0.8+c2@0.6"] * B, torch.float32, 2e-5),
            "single": (["c1"] * B, torch.float32, 2e-5),
            "mixed": (["c1@0.8+c2@0.6", None, "c2"], torch.float32, 2e-5),
            "stack_bf16": (["c1@0.8+c2@0.6"] * B, torch.bfloat16, 0.0),
        }
        with tempfile.TemporaryDirectory() as td:
            dirs = [
                export_colony_bundle(
                    Path(td) / f"c{i + 1}.colony", f"c{i + 1}", colony=c, world_j=0, mu_x=mu, sd_x=sd,
                    pca_bases=pca, f_scale=0.8, beta=0.04, dtype=torch.float32,
                )
                for i, (c, mu, sd, pca) in enumerate(cols)
            ]
            for name, (cids, dt, tol) in cases.items():
                with self.subTest(case=name):
                    torch.manual_seed(2026)
                    h_pre = torch.randn(B, 5, d_model, device=dev, dtype=dt)
                    h_decs = [torch.randn(B, 1, d_model, device=dev, dtype=dt) for _ in range(3)]
                    rids = [f"r{b}" for b in range(B)]
                    outs, regs = {}, {}
                    for fused in ("0", "1"):
                        with mock.patch.dict(os.environ, {"COLONY_FUSED": fused}):
                            model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=51).to(device=dev, dtype=dt)
                            if fused == "0":
                                with torch.no_grad():
                                    host = [model(h_pre)] + [model(hd) for hd in h_decs]
                            reg = ColonyRegistry(dev, host_L=L, host_H=H, host_d_model=d_model)
                            for d in dirs:
                                reg.register(d)
                            for r, c in zip(rids, cids):
                                reg.alloc_request(r, c)
                            plan = DenseBatchPlan(colony_ids=cids, req_ids=rids, f_scales=[1.0, 0.7, 1.0],
                                                  start_per_row=[1, 2, 0])
                            patch_model_for_colonies(model)
                            try:
                                with torch.no_grad(), colony_forward_context(reg, dense_plan=plan):
                                    outs[fused] = [model(h_pre)] + [model(hd) for hd in h_decs]
                            finally:
                                unpatch_model_for_colonies(model)
                            used = [get_fused(reg.get_op(c)) is not None for c in sorted({c for c in cids if c})]
                            self.assertTrue(all(used) if fused == "1" else not any(used), f"fused={fused}: {used}")
                            regs[fused] = reg
                    for step, (a, b, h0) in enumerate(zip(outs["0"], outs["1"], host)):
                        effect = float((a.float() - h0.float()).abs().max())
                        self.assertGreater(effect, 1e-4, f"{name} step {step}: colony has no effect")
                        diff = float((a.float() - b.float()).abs().max())
                        # bf16: same rounding of the write as index_add; tolerate a few last-place flips
                        bound = tol if tol > 0 else 0.05 * effect
                        self.assertLessEqual(diff, bound, f"{name} step {step}: |eager - fused| = {diff}")
                    # top-down bank == eager per-request state after the 3 decode steps
                    for r, c in zip(rids, cids):
                        if c is None:
                            continue
                        fz = get_fused(regs["1"].get_op(c))
                        st = regs["0"].get_request_state(r)
                        ref = ([m["td_state"] for m in st["member_states"]] if "member_states" in st
                               else [st["td_state"]])
                        got = fz.td_state(r)
                        self.assertIsNotNone(got)
                        tdiff = float((torch.stack(ref).float() - got).abs().max())
                        self.assertLess(tdiff, 1e-4 if dt == torch.float32 else 5e-2, f"{name} {r} td diff {tdiff}")
                    # releasing a request frees its slot
                    c0 = next(c for c in cids if c)
                    fz = get_fused(regs["1"].get_op(c0))
                    n_free = len(fz._free)
                    regs["1"].free_request(rids[0])
                    self.assertEqual(len(fz._free), n_free + 1)
                    self.assertIsNone(fz.td_state(rids[0]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the fused Triton path")
    def test_22_fused_stack_hook_matches_multi_colony_hook(self):
        """FusedStackHook (Day sampling through the fused serving kernel) == MultiColonySinglePassHook."""
        from colony_world.tools.fused_stack_hook import FusedStackHook
        L, H, d_model = 4, 32, 16
        dev = torch.device("cuda")
        cols = [_make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True, seed=s) for s in (61, 71)]
        members = [
            dict(colony=ColonyNet.from_state_dict(c.state_dict(), device=dev), world_j=0, f_scale=fs, mu_x=mu, sd_x=sd,
                 pca_bases=pca)
            for (c, mu, sd, pca), fs in zip(cols, (0.8, 0.6))
        ]
        torch.manual_seed(2026)
        h_pre = torch.randn(2, 5, d_model, device=dev)
        h_decs = [torch.randn(2, 1, d_model, device=dev) for _ in range(3)]
        starts = torch.tensor([1, 3], dtype=torch.long, device=dev)
        for budget in ("shared", "sqrt"):
            with self.subTest(budget=budget):
                outs = {}
                for kind in ("hook", "fused"):
                    model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=51).to(dev)
                    if kind == "hook":
                        hk = MultiColonySinglePassHook(model, members, beta=0.04, stack_budget=budget, stack_cap_max=2.5)
                    else:
                        hk = FusedStackHook(model, members, 0.04, None, budget, 2.5)
                        self.assertTrue(hk.fused and hk.has_recurrence)
                    try:
                        hk.arm(start=starts)
                        with torch.no_grad():
                            outs[kind] = [model(h_pre)] + [model(hd) for hd in h_decs]
                        hk.disarm()
                    finally:
                        hk.close()
                    with torch.no_grad():
                        host = model(h_pre)
                for step, (a, b) in enumerate(zip(outs["hook"], outs["fused"])):
                    diff = float((a - b).abs().max())
                    self.assertLess(diff, 2e-5, f"{budget} step {step}: |hook - fused| = {diff}")
                self.assertGreater(float((outs["hook"][0] - host).abs().max()), 1e-4)
                # after close() the model is unpatched and clean
                self.assertFalse(getattr(model, "_colony_patched", False))

    def test_23_vllm_v1_runner_reads_layout_after_update_states(self):
        """V1 runner (vLLM <= 0.25): the colony layout is read in `_prepare_inputs`, after `_update_states` has put
        this step's requests in the persistent batch. Prefill with the runner order != scheduler order, then a
        decode step after the batch is condensed/reordered: the colony request matches a dense HF reference in both
        steps (first decode token active, top-down latched) and the clean request is untouched."""
        import os
        from types import SimpleNamespace
        from unittest import mock

        import numpy as np

        from colony_serving.vllm_plugin import get_active_colony_context, install_v1_runner_hooks

        L, H, d_model = 4, 32, 16
        model = _TinyHostModel(L=L, H=H, d_model=d_model, seed=231)
        col, mu_x, sd_x, pca_bases = _make_colony_and_norm(L=L, H=H, d_model=d_model, Kg=4, top_down=True,
                                                           step_decay=0.5, seed=232)

        class _FakeV1Runner:
            """Mimics `vllm.v1.worker.gpu_model_runner.GPUModelRunner.execute_model`:
            `_update_states` (persistent batch for THIS step) -> `_prepare_inputs` -> forward."""

            def __init__(self, host):
                self._host = host
                self.model = None
                self.input_batch = SimpleNamespace(req_ids=[], req_id_to_index={},
                                                   num_prompt_tokens=np.zeros(0, dtype=np.int32),
                                                   num_computed_tokens_cpu=np.zeros(0, dtype=np.int32))

            def load_model(self, *args, **kwargs):
                self.model = self._host

            def _update_states(self, scheduler_output):
                self.input_batch = scheduler_output.batch_after_update

            def _prepare_inputs(self, scheduler_output, *args, **kwargs):
                return None

            def execute_model(self, scheduler_output, x=None):
                self._update_states(scheduler_output)
                self._prepare_inputs(scheduler_output)
                with torch.no_grad():
                    return self.model(x)

        def _batch(order, plen, comp):
            return SimpleNamespace(req_ids=list(order), req_id_to_index={r: i for i, r in enumerate(order)},
                                   num_prompt_tokens=np.array([plen[r] for r in order], dtype=np.int32),
                                   num_computed_tokens_cpu=np.array([comp[r] for r in order], dtype=np.int32))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            export_colony_bundle(
                root / "c1.colony", "c1", colony=col, world_j=0, mu_x=mu_x, sd_x=sd_x,
                pca_bases=pca_bases, f_scale=1.0, beta=0.04, dtype=torch.float32,
            )
            bridge = ColonyVLLMBridge()
            self.assertTrue(install_v1_runner_hooks(_FakeV1Runner, bridge))
            self.assertTrue(install_v1_runner_hooks(_FakeV1Runner, bridge))  # idempotent
            try:
                runner = _FakeV1Runner(model)
                with mock.patch.dict(os.environ, {"VLLM_COLONY_DIR": str(root)}):
                    runner.load_model()
                rid_a = encode_colony_request_id("c1", 1.0, 2, "v1a")  # colony from prompt position 2
                rid_b = "plain-request-b"
                plen = {rid_a: 4, rid_b: 3}
                torch.manual_seed(23)
                x1, x2 = torch.randn(7, d_model), torch.randn(2, d_model)
                with torch.no_grad():
                    c1, c2 = model(x1), model(x2)

                # Step 1: both prefill. Scheduler dict order (A, B) but the runner lays out B first.
                so1 = SimpleNamespace(
                    scheduled_new_reqs=[SimpleNamespace(req_id=rid_a, prompt_token_ids=[0] * 4, num_computed_tokens=0),
                                        SimpleNamespace(req_id=rid_b, prompt_token_ids=[0] * 3, num_computed_tokens=0)],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                    num_scheduled_tokens={rid_a: 4, rid_b: 3}, finished_req_ids=set(), preempted_req_ids=None,
                    batch_after_update=_batch([rid_b, rid_a], plen, {rid_a: 0, rid_b: 0}),
                )
                y1 = runner.execute_model(so1, x1)
                self.assertIsNone(get_active_colony_context())
                # Step 2: both decode; the condensed batch now has A first.
                so2 = SimpleNamespace(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[rid_a, rid_b], num_computed_tokens=[4, 3]),
                    num_scheduled_tokens={rid_a: 1, rid_b: 1}, finished_req_ids=set(), preempted_req_ids=None,
                    batch_after_update=_batch([rid_a, rid_b], plen, {rid_a: 4, rid_b: 3}),
                )
                y2 = runner.execute_model(so2, x2)

                torch.testing.assert_close(y1[0:3], c1[0:3], rtol=0, atol=0)  # clean request B (prefill)
                torch.testing.assert_close(y2[1:2], c2[1:2], rtol=0, atol=0)  # clean request B (decode)
                self.assertGreater(float((y2[0:1] - c2[0:1]).abs().max()), 1e-6)  # first decode token has colony

                ref_rid = "dense-ref-v1a"
                bridge.registry.alloc_request(ref_rid, "c1")
                plan = DenseBatchPlan(colony_ids=["c1"], req_ids=[ref_rid], f_scales=[1.0], start_per_row=[2])
                with torch.no_grad(), colony_forward_context(bridge.registry, dense_plan=plan):
                    r1 = model(x1[3:7].unsqueeze(0))[0]
                    r2 = model(x2[0:1].unsqueeze(0))[0]
                bridge.registry.free_request(ref_rid)
                torch.testing.assert_close(y1[3:7], r1, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(y2[0:1], r2, rtol=1e-5, atol=1e-5)

                # Finished request is released at the start of the next step.
                so3 = SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={},
                                      scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                                      finished_req_ids={rid_a}, preempted_req_ids=None,
                                      batch_after_update=_batch([], plen, {}))
                runner.execute_model(so3, torch.randn(1, d_model))
                self.assertIsNone(bridge.registry.get_request_state(rid_a))
            finally:
                unpatch_model_for_colonies(model)

    def test_24_prefix_cache_salted_per_colony_route(self):
        """Colony requests get a prefix-cache salt from their route (colony, f_scale, start); clean requests none."""
        from types import SimpleNamespace

        from colony_serving.vllm_plugin import colony_cache_salt, install_cache_salt_hook

        class _FakeProcessor:
            def process_inputs(self, request_id, prompt, params, **kw):
                return SimpleNamespace(request_id=request_id, cache_salt=prompt.get("cache_salt"))

        self.assertTrue(install_cache_salt_hook(_FakeProcessor))
        self.assertTrue(install_cache_salt_hook(_FakeProcessor))  # idempotent
        p = _FakeProcessor()
        r_a = p.process_inputs(encode_colony_request_id("s12n", 1.0, 24, "a"), {}, None)
        r_a2 = p.process_inputs(encode_colony_request_id("s12n", 1.0, 24, "a2"), {}, None)
        r_b = p.process_inputs(encode_colony_request_id("s12n", 1.0, 30, "b"), {}, None)
        r_f = p.process_inputs(encode_colony_request_id("s12n", 0.8, 24, "f"), {}, None)
        r_n = p.process_inputs(encode_colony_request_id(None, 1.0, 24, "n"), {}, None)
        r_p = p.process_inputs("plain-request", {}, None)
        r_c = p.process_inputs(encode_colony_request_id("s12n", 1.0, 24, "c"), {"cache_salt": "tenant7"}, None)
        self.assertEqual(r_a.cache_salt, r_a2.cache_salt)  # same route -> blocks shared
        self.assertEqual(len({r_a.cache_salt, r_b.cache_salt, r_f.cache_salt}), 3)
        self.assertIsNone(r_n.cache_salt)
        self.assertIsNone(r_p.cache_salt)
        self.assertEqual(r_c.cache_salt, f"tenant7|{colony_cache_salt(r_a.request_id)}")

    def test_20_plugin_hooks_installed_vllm_runner(self):
        """With real vLLM installed, the plugin MUST hook a GPU model runner (guards against silent no-op)."""
        try:
            import vllm  # noqa: F401
        except Exception:
            self.skipTest("vllm not installed")
        from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, register_vllm_colony_plugin

        self.assertTrue(register_vllm_colony_plugin(), "colony_serving could not hook any vLLM GPU model runner")
        self.assertTrue(GLOBAL_VLLM_BRIDGE.hooked_runners)


if __name__ == "__main__":
    unittest.main()
