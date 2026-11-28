"""The live theatre: python -m theatre.live <checkpoint> [--experiment runs/<probe> --world 0] [--port 8766].

Serves the viewer and a small API over one Session:
  GET  /api/meta            sizes, layout, physics, families
  GET  /api/nodes.bin       the map
  GET  /api/frame?n=K       frame K (binary), its header in X-Head; waits up to 15 s; 204 if not yet, 410 if gone
  GET  /api/state           controls, queue, current task, history
  POST /api/task            {"family": "archived4"} or {"prompt": "...", "answer": "..."?}
  POST /api/control         {"paused": bool, "step": n, "speed": ticks per second (0: as fast as it goes), "learn": bool}
  POST /api/save            the population now, into the session's directory
"""
import argparse
import http.server
import json
import time
import urllib.parse
from pathlib import Path

import torch

from .serve import STATIC
from .session import Session


def handler_for(session):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(STATIC), **kw)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass

        def reply(self, code, body=b"", kind="application/json", headers=None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, code=200):
            self.reply(code, json.dumps(data).encode())

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(url.query)
            if url.path == "/api/meta":
                return self.json(dict(session.meta, species=sorted(session.frames_enc.palette.items(), key=lambda kv: kv[1])))
            if url.path == "/api/nodes.bin":
                return self.reply(200, session.nodes.tobytes(), "application/octet-stream")
            if url.path == "/api/state":
                return self.json(session.state())
            if url.path == "/api/frame":
                n = int(q.get("n", ["0"])[0])
                got = session.frame(n)
                if got is None:
                    return self.reply(204)
                if got == "gone":
                    return self.reply(410, headers={"X-First": str(session.first)})
                data, head = got
                return self.reply(200, data, "application/octet-stream",
                                  {"X-Head": urllib.parse.quote(json.dumps(head)), "X-Frame": str(n)})
            if url.path.startswith("/api/"):
                return self.reply(404)
            return super().do_GET()

        def do_POST(self):
            url = urllib.parse.urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
                if url.path == "/api/task":
                    return self.json(session.submit(body))
                if url.path == "/api/control":
                    session.control(**{k: body[k] for k in ("paused", "step", "speed", "learn") if k in body})
                    return self.json(session.state())
                if url.path == "/api/save":
                    return self.json(dict(path=session.save()))
            except (ValueError, TypeError, KeyError) as e:
                return self.json(dict(error=str(e)), 400)
            return self.reply(404)
    return Handler


def main():
    from parasite_world.__main__ import layer_range, physics_from
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(prog="theatre.live")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--experiment", type=Path, help="a probe's directory: its manifest and evolved population")
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--out", type=Path, help="the session's directory (default runs/theatre-sessions/<time>)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", default="shared", help="without --experiment")
    ap.add_argument("--layers", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--set", action="append", help="physics override without --experiment, key=value")
    a = ap.parse_args()
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=dtype, local_files_only=True,
                                                 attn_implementation="eager").to(a.device).eval()
    out = a.out or Path("runs/theatre-sessions") / time.strftime("%Y%m%d-%H%M%S")
    session = Session(model, tok, out, experiment=a.experiment, world_index=a.world,
                      physics=None if a.experiment else physics_from(a.set), seed=a.seed,
                      layers=None if a.experiment else layer_range(a.layers, model.config.num_hidden_layers),
                      mode=a.mode)
    session.start()
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler_for(session)) as httpd:
        print(f"theatre live: http://127.0.0.1:{a.port}/   session {out}", flush=True)
        try:
            httpd.serve_forever()
        finally:
            session.stop()


if __name__ == "__main__":
    main()
