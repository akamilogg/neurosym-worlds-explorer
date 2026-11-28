"""Serve the viewer and one recording: python -m theatre.serve <recording> [--port 8765], then open the address."""
import argparse
import functools
import http.server
from pathlib import Path

STATIC = Path(__file__).parent / "static"


class Handler(http.server.SimpleHTTPRequestHandler):
    """The viewer's files at /, the recording's at /data/."""

    def __init__(self, *args, recording, **kw):
        self.recording = recording
        super().__init__(*args, directory=str(STATIC), **kw)

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            target = (self.recording / clean[len("/data/"):]).resolve()
            if self.recording.resolve() in target.parents:
                return str(target)
            return str(self.recording / "missing")
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # a new recording or viewer is seen at once
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(prog="theatre.serve")
    ap.add_argument("recording", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if not (a.recording / "meta.json").exists():
        raise SystemExit(f"{a.recording} is not a recording (no meta.json)")
    handler = functools.partial(Handler, recording=a.recording)
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler) as httpd:
        print(f"theatre: http://127.0.0.1:{a.port}/  ({a.recording})", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
