"""OpenAI-compatible HTTP gateway + hot-swap colony admin API (zero external web framework deps).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (supports `model="host:colony_id"`, `colony_id="auto"|"canary"|"none"`, `f_scale`)
  POST /v1/colonies/load      (hot-load `.colony` bundle directory at runtime + optional domain prompts)
  DELETE /v1/colonies/<id>    (hot-unload from GPU LRU & registry)
  GET  /v1/colonies/list
  GET  /v1/colonies/metrics
  POST /v1/colonies/route     (dry-run router inspection)
  POST /v1/colonies/canary    (configure or clear canary traffic split)
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
import urllib.parse
import uuid
from typing import Any, Dict, Optional

import torch

from .registry import ColonyRegistry
from .router import ColonyRouter
from .vllm_plugin import ColonyHFEngine, infer_host_dimensions


class ColonyHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, registry: ColonyRegistry, router: ColonyRouter,
                 engine: Optional[Any] = None, model_id: str = "host"):
        super().__init__(server_address, ColonyRequestHandler)
        self.registry = registry
        self.router = router
        self.engine = engine
        self.model_id = str(model_id)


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
            return self._send_json(200, srv.registry.metrics())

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

        if path == "/v1/colonies/route":
            prompt = str(body.get("prompt", ""))
            try:
                dec = srv.router.route(
                    prompt,
                    model=body.get("model"),
                    colony_id=body.get("colony_id"),
                    f_scale=body.get("f_scale"),
                    req_id=body.get("req_id"),
                    registry=srv.registry,
                )
                return self._send_json(200, {
                    "colony_id": dec.colony_id,
                    "f_scale": dec.f_scale,
                    "mode": dec.mode,
                    "confidence": dec.confidence,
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
            if srv.engine is None:
                return self._send_json(503, {"error": "No inference engine attached (admin-only mode)"})
            messages = body.get("messages")
            if not messages or not isinstance(messages, list):
                return self._send_json(400, {"error": "Missing required list field 'messages'"})
            try:
                res = srv.engine.generate_batch(
                    [{
                        "messages": messages,
                        "model": body.get("model", srv.model_id),
                        "colony_id": body.get("colony_id"),
                        "f_scale": body.get("f_scale"),
                        "req_id": body.get("req_id"),
                    }],
                    max_new_tokens=int(body.get("max_tokens", 256)),
                    temperature=float(body.get("temperature", 0.0)),
                )[0]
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
                        "confidence": res.route.confidence,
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
    ap.add_argument("--colonies-dir", default="", help="Optional directory containing `.colony` bundle folders")
    ap.add_argument("--router", default="", help="Optional saved router.json path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-gpu-colonies", type=int, default=16)
    ap.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16", "float16"))
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    router = ColonyRouter.load(Path(a.router)) if a.router else ColonyRouter()
    model_id = Path(a.model).name
    engine = ColonyHFEngine(model, tok, registry, router, model_id=model_id, device=dev)
    srv = ColonyHTTPServer((a.host, a.port), registry, router, engine=engine, model_id=model_id)
    print(f"[colony_serving] Serving {model_id} (L={L}, H={H}, d={d_model}) on http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
