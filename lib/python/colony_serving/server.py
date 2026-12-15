"""OpenAI-compatible HTTP gateway with dynamic heterogeneous micro-batching, SSE streaming, and hot-swap admin API.

Endpoints:
  GET    /health
  GET    /v1/models
  POST   /v1/chat/completions  (supports `model="host:colony_id"`, `colony_id="c1+c2"|"auto"|"canary"|"none"`,
                                `colony_ids=[...]`, `f_scale`, `stream=true` OpenAI SSE, and dynamic micro-batching!)
  POST   /v1/colonies/load     (hot-load `.colony` bundle directory at runtime + optional domain prompts)
  POST   /v1/colonies/stack    (register a named multi-colony stack with combined post-H1 cap)
  DELETE /v1/colonies/<id>     (hot-unload colony or stack from GPU LRU & registry)
  GET    /v1/colonies/list
  GET    /v1/colonies/metrics  (registry LRU metrics + dynamic micro-batcher metrics)
  POST   /v1/colonies/route    (dry-run router inspection)
  POST   /v1/colonies/canary   (configure or clear canary traffic split)
"""
import argparse
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional

import torch

from .registry import ColonyRegistry
from .router import ColonyRouter
from .vllm_plugin import ColonyHFEngine, VLLMHTTPProxyEngine, infer_host_dimensions


@dataclass
class _PendingBatchItem:
    request: Dict[str, Any]
    max_new_tokens: int
    temperature: float
    future: Future


class DynamicMicroBatcher:
    """Coalesces concurrent HTTP requests into a single heterogeneous GPU batch (`engine.generate_batch`).

    Mixes requests targeting different colonies, stacks, and clean base host (`None`) in ONE forward pass!
    """

    def __init__(self, engine: Any, *, max_batch_size: int = 16, max_wait_ms: float = 8.0):
        self.engine = engine
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)

        self._cond = threading.Condition()
        self._queue: List[_PendingBatchItem] = []
        self._stopped = False

        # Observability metrics
        self._batches_executed = 0
        self._total_requests = 0
        self._max_batch_seen = 0

        self._worker = threading.Thread(target=self._loop, name="colony-microbatcher", daemon=True)
        self._worker.start()

    def submit(self, request: Dict[str, Any], *, max_new_tokens: int, temperature: float):
        fut: Future = Future()
        item = _PendingBatchItem(
            request=request,
            max_new_tokens=int(max_new_tokens),
            temperature=round(float(temperature), 4),
            future=fut,
        )
        with self._cond:
            if self._stopped:
                raise RuntimeError("Micro-batcher is stopped")
            self._queue.append(item)
            self._cond.notify()
        return fut.result()

    def _pop_compatible_batch(self) -> List[_PendingBatchItem]:
        with self._cond:
            while not self._queue and not self._stopped:
                self._cond.wait(timeout=0.5)
            if not self._queue:
                return []

            # Wait up to max_wait_s for additional concurrent arrivals until max_batch_size is reached
            if self.max_wait_s > 0.0 and len(self._queue) < self.max_batch_size:
                deadline = time.perf_counter() + self.max_wait_s
                while len(self._queue) < self.max_batch_size and not self._stopped:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    self._cond.wait(timeout=rem)

            # Group by temperature compatibility so greedy & sampled requests never mix decoding modes
            first = self._queue.pop(0)
            batch = [first]
            rest: List[_PendingBatchItem] = []
            for it in self._queue:
                if len(batch) < self.max_batch_size and it.temperature == first.temperature:
                    batch.append(it)
                else:
                    rest.append(it)
            self._queue = rest
            return batch

    def _loop(self) -> None:
        while True:
            batch = self._pop_compatible_batch()
            if not batch:
                with self._cond:
                    if self._stopped:
                        return
                continue
            reqs = [b.request for b in batch]
            max_tok = max(b.max_new_tokens for b in batch)
            temp = batch[0].temperature
            try:
                results = self.engine.generate_batch(reqs, max_new_tokens=max_tok, temperature=temp)
                with self._cond:
                    self._batches_executed += 1
                    self._total_requests += len(batch)
                    if len(batch) > self._max_batch_seen:
                        self._max_batch_seen = len(batch)
                for it, res in zip(batch, results):
                    if not it.future.done():
                        it.future.set_result(res)
            except Exception as e:
                for it in batch:
                    if not it.future.done():
                        it.future.set_exception(e)

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._worker.join(timeout=2.0)

    def metrics(self) -> Dict[str, Any]:
        with self._cond:
            return dict(
                enabled=True,
                max_batch_size=self.max_batch_size,
                max_wait_ms=round(self.max_wait_s * 1000.0, 2),
                batches_executed=self._batches_executed,
                total_requests=self._total_requests,
                avg_batch_size=round(self._total_requests / max(self._batches_executed, 1), 2),
                max_batch_seen=self._max_batch_seen,
                queue_depth=len(self._queue),
            )


class ColonyHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address,
        registry: ColonyRegistry,
        router: ColonyRouter,
        engine: Optional[Any] = None,
        model_id: str = "host",
        *,
        adaptive_engine: Optional[Any] = None,
        max_batch_size: int = 16,
        batch_wait_ms: float = 8.0,
    ):
        super().__init__(server_address, ColonyRequestHandler)
        self.registry = registry
        self.router = router
        self.registry.bind_router(self.router)
        self.engine = engine
        self.adaptive_engine = adaptive_engine
        self._adaptive_lock = threading.Lock()
        self.model_id = str(model_id)
        self.batcher = (
            DynamicMicroBatcher(engine, max_batch_size=max_batch_size, max_wait_ms=batch_wait_ms)
            if engine is not None
            else None
        )

    def server_close(self):
        if self.batcher is not None:
            self.batcher.stop()
        super().server_close()


class ColonyRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # Quiet by default for clean tests & server logs

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path.rstrip("/") or "/"
        srv: ColonyHTTPServer = self.server  # type: ignore[assignment]

        if path == "/health":
            return self._send_json(200, {"status": "ok", "model": srv.model_id})

        if path == "/v1/models":
            models = [{"id": srv.model_id, "object": "model", "owned_by": "colony_serving"}]
            for c in srv.registry.list_colonies():
                models.append({
                    "id": f"{srv.model_id}:{c['colony_id']}",
                    "object": "model",
                    "owned_by": "colony_serving",
                    "colony": c,
                })
            return self._send_json(200, {"object": "list", "data": models})

        if path == "/v1/colonies/list":
            return self._send_json(200, {"colonies": srv.registry.list_colonies()})

        if path == "/v1/colonies/metrics":
            m = srv.registry.metrics()
            m["batcher"] = srv.batcher.metrics() if srv.batcher is not None else {"enabled": False}
            return self._send_json(200, m)

        return self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})

    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        srv: ColonyHTTPServer = self.server  # type: ignore[assignment]

        prefix = "/v1/colonies/"
        if path.startswith(prefix):
            cid = urllib.parse.unquote(path[len(prefix):])
            existed = srv.registry.unregister(cid)
            srv.router.remove_domain(cid)
            return self._send_json(200 if existed else 404, {"unloaded": existed, "colony_id": cid})

        return self._send_json(404, {"error": f"Unknown DELETE endpoint: {path}"})

    def _handle_sse_stream(self, srv: ColonyHTTPServer, req_dict: Dict[str, Any], body: Dict[str, Any]):
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_name = body.get("model", srv.model_id)
        max_tokens = int(body.get("max_tokens", 256))
        temp = float(body.get("temperature", 0.0))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def _emit(obj: Dict[str, Any]):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            if hasattr(srv.engine, "generate_stream"):
                stream_it = srv.engine.generate_stream(req_dict, max_new_tokens=max_tokens, temperature=temp)
                first = True
                for ev in stream_it:
                    route = ev["route"]
                    col_meta = {
                        "colony_id": route.colony_id,
                        "mode": route.mode,
                        "serving_mode": route.serving_mode,
                        "confidence": route.confidence,
                        "certainty": route.certainty,
                        "decision_reason": route.decision_reason,
                        "context_shift": route.context_shift,
                        "f_scale": route.f_scale,
                    }
                    if not ev.get("done"):
                        delta_obj: Dict[str, Any] = {"content": ev["delta"]}
                        if first:
                            delta_obj["role"] = "assistant"
                        chunk = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                        }
                        if first:
                            chunk["colony"] = col_meta
                            first = False
                        _emit(chunk)
                    else:
                        col_meta["elapsed_ms"] = round(float(ev.get("elapsed_ms", 0.0)), 2)
                        _emit({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                            "usage": {
                                "prompt_tokens": ev.get("prompt_tokens", 0),
                                "completion_tokens": ev.get("completion_tokens", 0),
                                "total_tokens": ev.get("prompt_tokens", 0) + ev.get("completion_tokens", 0),
                            },
                            "colony": col_meta,
                        })
            else:
                # Fallback for engines that only implement `generate_batch`
                res = srv.engine.generate_batch([req_dict], max_new_tokens=max_tokens, temperature=temp)[0]
                col_meta = {
                    "colony_id": res.route.colony_id,
                    "mode": res.route.mode,
                    "confidence": res.route.confidence,
                    "f_scale": res.route.f_scale,
                    "elapsed_ms": round(res.elapsed_ms, 2),
                }
                _emit({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": res.text}, "finish_reason": None}],
                    "colony": col_meta,
                })
                _emit({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "colony": col_meta,
                })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:
            _emit({"error": str(e)})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        srv: ColonyHTTPServer = self.server  # type: ignore[assignment]

        try:
            body = self._read_json()
        except Exception as e:
            return self._send_json(400, {"error": f"Invalid JSON body: {e}"})

        if path == "/v1/colonies/load":
            bdir = body.get("bundle_dir") or body.get("path")
            if not bdir:
                return self._send_json(400, {"error": "Missing required field 'bundle_dir'"})
            try:
                manifest = srv.registry.register(
                    Path(bdir),
                    colony_id=body.get("colony_id"),
                    warm_gpu=bool(body.get("warm_gpu", False)),
                )
                cid = manifest["colony_id"]
                if body.get("domain_examples"):
                    srv.router.fit_domain(
                        cid,
                        body["domain_examples"],
                        f_scale=body.get("f_scale", manifest.get("default_f_scale")),
                    )
                elif body.get("f_scale") is not None:
                    srv.router.set_colony_f_scale(cid, float(body["f_scale"]))
                return self._send_json(200, {"loaded": True, "manifest": manifest})
            except Exception as e:
                return self._send_json(400, {"error": str(e)})

        if path == "/v1/colonies/stack":
            stack_id = body.get("stack_id")
            members = body.get("members")
            if not stack_id or not members or not isinstance(members, list):
                return self._send_json(400, {"error": "Missing required fields 'stack_id' and list 'members'"})
            try:
                parsed_members = [
                    (m["colony_id"], m.get("f_scale")) if isinstance(m, dict)
                    else ((m[0], m[1]) if isinstance(m, (list, tuple)) else str(m))
                    for m in members
                ]
                manifest = srv.registry.register_stack(
                    str(stack_id),
                    parsed_members,
                    domain_tags=body.get("domain_tags"),
                    warm_gpu=bool(body.get("warm_gpu", False)),
                )
                if body.get("domain_examples"):
                    srv.router.fit_domain(str(stack_id), body["domain_examples"], f_scale=1.0)
                return self._send_json(200, {"stacked": True, "manifest": manifest})
            except Exception as e:
                return self._send_json(400, {"error": str(e)})

        if path == "/v1/colonies/background":
            examples = body.get("examples") or body.get("prompts")
            if not examples or not isinstance(examples, list):
                return self._send_json(400, {"error": "Missing required list field 'examples'"})
            srv.router.fit_background(examples)
            return self._send_json(200, {"background_count": len(examples)})

        if path == "/v1/colonies/route":
            try:
                if body.get("messages") and isinstance(body["messages"], list):
                    dec = srv.router.route_messages(
                        body["messages"],
                        model=body.get("model"),
                        colony_id=body.get("colony_id"),
                        f_scale=body.get("f_scale"),
                        req_id=body.get("req_id"),
                        prev_colony_id=body.get("prev_colony_id"),
                        serving_mode=body.get("serving_mode"),
                        registry=srv.registry,
                    )
                else:
                    prompt = str(body.get("prompt", ""))
                    dec = srv.router.route(
                        prompt,
                        model=body.get("model"),
                        colony_id=body.get("colony_id"),
                        f_scale=body.get("f_scale"),
                        req_id=body.get("req_id"),
                        serving_mode=body.get("serving_mode"),
                        registry=srv.registry,
                    )
                return self._send_json(200, {
                    "colony_id": dec.colony_id,
                    "f_scale": dec.f_scale,
                    "mode": dec.mode,
                    "serving_mode": dec.serving_mode,
                    "confidence": dec.confidence,
                    "certainty": dec.certainty,
                    "prob_top1": dec.prob_top1,
                    "entropy_norm": dec.entropy_norm,
                    "ood_sim": dec.ood_sim,
                    "probs": dec.probs,
                    "decision_reason": dec.decision_reason,
                    "context_shift": dec.context_shift,
                    "scores": dec.scores,
                    "latency_ms": round(dec.latency_ms, 3),
                })
            except KeyError as e:
                return self._send_json(404, {"error": str(e)})

        if path == "/v1/colonies/canary":
            if body.get("clear"):
                srv.router.clear_canary()
                return self._send_json(200, {"canary": None})
            srv.router.set_canary(
                body.get("base_colony_id"),
                body.get("canary_colony_id"),
                float(body.get("ratio", 0.1)),
            )
            return self._send_json(200, {
                "canary": {
                    "base_colony_id": body.get("base_colony_id"),
                    "canary_colony_id": body.get("canary_colony_id"),
                    "ratio": float(body.get("ratio", 0.1)),
                }
            })

        if path == "/v1/chat/completions":
            messages = body.get("messages")
            if not messages or not isinstance(messages, list):
                return self._send_json(400, {"error": "Missing required list field 'messages'"})

            # Mode 2 (`capability`) Epigenetic Mobile Symbiont dispatch when attached & requested!
            req_mode = str(body.get("serving_mode") or "").strip().lower()
            use_adaptive = (
                srv.adaptive_engine is not None
                and (
                    req_mode == "capability"
                    or (srv.engine is None and req_mode != "efficiency")
                )
            )
            if use_adaptive:
                try:
                    t0 = time.perf_counter()
                    max_tokens = int(body.get("max_tokens", 512))
                    with srv._adaptive_lock:
                        outs, tel = srv.adaptive_engine.generate_chat_adaptive(
                            [messages],
                            max_tokens=max_tokens,
                            tau_override=body.get("tau_override"),
                            use_deliberation=bool(body.get("use_deliberation", True)),
                        )
                    tok_ids, _, txt = outs[0]
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    return self._send_json(200, {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": body.get("model", srv.model_id),
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": txt},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": 0,
                            "completion_tokens": len(tok_ids),
                            "total_tokens": len(tok_ids),
                        },
                        "colony": {
                            "colony_id": srv.adaptive_engine.bundle.manifest.get("colony_id"),
                            "serving_mode": "capability",
                            "mode": tel["per_prompt_mode"][0],
                            "triggered": bool(tel["triggered"][0].item()),
                            "risk": round(float(tel["risk"][0].item()), 4),
                            "override": bool(tel["overrides"] > 0),
                            "deliberative": bool(tel["deliberative_triggered"] > 0),
                            "active_tap_layers": tel["active_tap_layers"],
                            "compute_mult": round(float(tel["compute_mult"]), 3),
                            "elapsed_ms": round(dt_ms, 2),
                        },
                    })
                except Exception as e:
                    return self._send_json(500, {"error": str(e)})

            if srv.engine is None:
                return self._send_json(503, {"error": "No inference engine attached (admin-only mode)"})

            req_dict = {
                "messages": messages,
                "model": body.get("model", srv.model_id),
                "colony_id": body.get("colony_id"),
                "colony_ids": body.get("colony_ids"),
                "f_scale": body.get("f_scale"),
                "req_id": body.get("req_id"),
                "prev_colony_id": body.get("prev_colony_id"),
                "serving_mode": body.get("serving_mode"),
            }
            if body.get("stream"):
                return self._handle_sse_stream(srv, req_dict, body)

            try:
                max_tokens = int(body.get("max_tokens", 256))
                temp = float(body.get("temperature", 0.0))
                if srv.batcher is not None:
                    res = srv.batcher.submit(req_dict, max_new_tokens=max_tokens, temperature=temp)
                else:
                    res = srv.engine.generate_batch([req_dict], max_new_tokens=max_tokens, temperature=temp)[0]
                return self._send_json(200, {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model", srv.model_id),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": res.text},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                    },
                    "colony": {
                        "colony_id": res.route.colony_id,
                        "mode": res.route.mode,
                        "serving_mode": res.route.serving_mode,
                        "confidence": res.route.confidence,
                        "certainty": res.route.certainty,
                        "decision_reason": res.route.decision_reason,
                        "context_shift": res.route.context_shift,
                        "f_scale": res.route.f_scale,
                        "route_ms": round(res.route.latency_ms, 3),
                        "elapsed_ms": round(res.elapsed_ms, 2),
                    },
                })
            except KeyError as e:
                return self._send_json(404, {"error": str(e)})
            except Exception as e:
                return self._send_json(500, {"error": str(e)})

        return self._send_json(404, {"error": f"Unknown POST endpoint: {path}"})


def main():
    ap = argparse.ArgumentParser(description="Colony Serving OpenAI-compatible HTTP gateway")
    ap.add_argument("--model", required=True, help="HF model path or repo id (e.g. ../../runs/.models/qwen05)")
    ap.add_argument("--vllm-url", default="", help="Optional upstream `vllm serve` base URL (e.g. http://127.0.0.1:8001)")
    ap.add_argument("--vllm-model", default="", help="Served model name expected by upstream vLLM (defaults to --model)")
    ap.add_argument("--colonies-dir", default="", help="Optional directory containing `.colony` bundle folders")
    ap.add_argument("--symbiont-bundle", default="", help="Optional Mode 2 (`v3_two_organ_symbiont`) bundle dir for live vLLM adaptive serving")
    ap.add_argument("--router", default="", help="Optional saved router.json path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-gpu-colonies", type=int, default=16)
    ap.add_argument("--max-batch-size", type=int, default=16)
    ap.add_argument("--batch-wait-ms", type=float, default=8.0)
    ap.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16", "float16"))
    a = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    router = ColonyRouter.load(Path(a.router)) if a.router else ColonyRouter()
    model_id = Path(a.model).name

    if a.symbiont_bundle:
        # Live vLLM Mode 2 (`capability`) Epigenetic Mobile Symbiont server!
        from .two_organ import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
        from colony_world.vllm_colony_engine import ColonyVLLMEngine

        class _DummyHost:
            def to(self, *args, **kwargs):
                return self

        bundle = TwoOrganSymbiontBundle.load(Path(a.symbiont_bundle))
        tok = AutoTokenizer.from_pretrained(a.model)
        vllm_eng = ColonyVLLMEngine(
            _DummyHost(), "cuda", tok, a.model, beta=0.05,
            max_model_len=2048, max_num_seqs=64, top_k=20,
        )
        adapt_eng = TwoOrganAdaptiveEngine(vllm_eng, bundle)
        adapt_eng.prepare()
        registry = ColonyRegistry(
            device="cpu", host_L=int(bundle.manifest["L"]),
            host_H=int(bundle.manifest["H"]), host_d_model=int(bundle.manifest["d_model"]),
            preload_cpu=False,
        )
        srv = ColonyHTTPServer(
            (a.host, a.port), registry, router, engine=None, adaptive_engine=adapt_eng,
            model_id=model_id, max_batch_size=1, batch_wait_ms=0.0,
        )
        print(
            f"[colony_serving] Live vLLM Mode-2 Epigenetic Symbiont `{bundle.manifest['colony_id']}` "
            f"(tap_layers={bundle.tap_layers}, Beat0={bundle.capture_prompt_end}, delib<={bundle.delib_short_max_tokens}tok) "
            f"listening on http://{a.host}:{a.port}",
            flush=True,
        )
    elif a.vllm_url:
        # Multiprocess vLLM proxy mode: vLLM owns GPU inference; gateway owns System 1 Router & X-Request-Id dispatch!
        cfg = AutoConfig.from_pretrained(a.model)
        L = int(getattr(cfg, "num_hidden_layers"))
        H = int(getattr(cfg, "intermediate_size"))
        d_model = int(getattr(cfg, "hidden_size"))
        tok = AutoTokenizer.from_pretrained(a.model)
        registry = ColonyRegistry(
            device="cpu", host_L=L, host_H=H, host_d_model=d_model,
            max_gpu_colonies=a.max_gpu_colonies, preload_cpu=False,
        )
        registry.bind_router(router)
        if a.colonies_dir:
            root = Path(a.colonies_dir)
            if (root / "manifest.json").exists():
                m = registry.register(root)
                print(f"  indexed colony {m['colony_id']} ({m['weights_bytes'] / 1024:.1f} KB)", flush=True)
            elif root.is_dir():
                for sub in sorted(root.iterdir()):
                    if sub.is_dir() and (sub / "manifest.json").exists():
                        m = registry.register(sub)
                        print(f"  indexed colony {m['colony_id']} ({m['weights_bytes'] / 1024:.1f} KB)", flush=True)
        # If any colony embeds a mid-layer routing signature, load a lightweight CPU copy for mid-layer encoding only if needed
        mid_layers = [int(s["layer"]) for s in router._bundle_sigs.values() if s.get("layer", 0) > 0]
        if mid_layers and router._encoder is None:
            print(f"[colony_serving] Loading lightweight CPU encoder ({a.model}) for mid-layer System 1 routing...", flush=True)
            enc_model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
            router.attach_mid_layer_encoder(enc_model, tok, target_layer=mid_layers[0])
        vllm_model = a.vllm_model or a.model
        engine = VLLMHTTPProxyEngine(a.vllm_url, registry, router, vllm_model=vllm_model, tokenizer=tok)
        # vLLM itself runs continuous batching -> disable local micro-batch wait (batch_wait_ms=0)
        srv = ColonyHTTPServer(
            (a.host, a.port), registry, router, engine=engine, model_id=model_id,
            max_batch_size=1, batch_wait_ms=0.0,
        )
        print(
            f"[colony_serving] vLLM Proxy Gateway for {vllm_model} -> {a.vllm_url} "
            f"(L={L}, H={H}, d={d_model}) listening on http://{a.host}:{a.port}",
            flush=True,
        )
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
        load_dt = dt_map[a.dtype] if a.dtype in dt_map else (torch.bfloat16 if dev.type == "cuda" else torch.float32)

        print(f"[colony_serving] Loading host {a.model} on {dev} ({load_dt})...", flush=True)
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=load_dt).to(dev).eval()
        L, H, d_model = infer_host_dimensions(model)

        registry = ColonyRegistry(
            device=dev, host_L=L, host_H=H, host_d_model=d_model, max_gpu_colonies=a.max_gpu_colonies
        )
        if a.colonies_dir:
            root = Path(a.colonies_dir)
            if (root / "manifest.json").exists():
                m = registry.register(root)
                print(f"  loaded colony {m['colony_id']} ({m['weights_bytes'] / 1024:.1f} KB)", flush=True)
            elif root.is_dir():
                for sub in sorted(root.iterdir()):
                    if sub.is_dir() and (sub / "manifest.json").exists():
                        m = registry.register(sub)
                        print(f"  loaded colony {m['colony_id']} ({m['weights_bytes'] / 1024:.1f} KB)", flush=True)

        engine = ColonyHFEngine(model, tok, registry, router, model_id=model_id, device=dev)
        srv = ColonyHTTPServer(
            (a.host, a.port),
            registry,
            router,
            engine=engine,
            model_id=model_id,
            max_batch_size=a.max_batch_size,
            batch_wait_ms=a.batch_wait_ms,
        )
        print(
            f"[colony_serving] Serving {model_id} (L={L}, H={H}, d={d_model}) on http://{a.host}:{a.port} "
            f"(microbatch max={a.max_batch_size}, wait={a.batch_wait_ms}ms)",
            flush=True,
        )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
