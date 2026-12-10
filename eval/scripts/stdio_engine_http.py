"""HTTP shim for offline eval (`lmk-eval --server http://127.0.0.1:PORT`): serves
/api/health, /api/languages, /api/predict, /api/rank and /api/emoji from `stdio_ime`,
one request at a time. Standard library only.

    python3 eval/scripts/stdio_engine_http.py PORT <binary> <model_spec> <shared_dir> [threads] [-- extra...]
"""

import json
import select
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

POST_ROUTES = {
    "/api/predict": "predict",
    "/api/rank": "rank",
    "/api/emoji": "emoji",
}


def _infer_model_id(model: str) -> str:
    if model in ("toy", "lexicon", "none"):
        return model
    if model.startswith("tiny-family:"):
        return model
    raw = model[len("qwen3:") :] if model.startswith("qwen3:") else model
    manifest = Path(raw) / "manifest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data.get("model_id"), str) and data["model_id"]:
            return data["model_id"]
    except OSError:
        pass
    return Path(raw).name or "qwen3-asr-0.6b"


def _build_child_argv(argv: list[str]) -> list[str]:
    binary, model, shared = argv[2], argv[3], argv[4]
    rest = argv[5:]
    if not rest:
        return [binary, model, shared, "8"]
    if "--" in rest:
        idx = rest.index("--")
        before, after = rest[:idx], rest[idx + 1 :]
        return [binary, model, shared, *before, *after]
    return [binary, model, shared, *rest]


def main() -> None:
    port = int(sys.argv[1])
    model, shared = sys.argv[3], sys.argv[4]
    cmd = _build_child_argv(sys.argv)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    meta = json.load(open(f"{shared}/languages.json", encoding="utf-8"))
    model_id = [_infer_model_id(model)]
    lock = threading.Lock()

    def _drain_ready_nonblocking() -> None:
        if proc.stdout is None:
            return
        while True:
            try:
                ready, _, _ = select.select([proc.stdout], [], [], 0.0)
            except (ValueError, OSError):
                break
            if not ready:
                break
            line = proc.stdout.readline()
            if not line:
                break
            try:
                msg = json.loads(line)
            except ValueError:
                break
            if isinstance(msg, dict) and msg.get("ready") is True:
                if isinstance(msg.get("model"), str) and msg["model"]:
                    model_id[0] = msg["model"]
            else:
                break

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: ANN002
            pass

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/health":
                with lock:
                    _drain_ready_nonblocking()
                    rc = proc.poll()
                if rc is not None:
                    self._send(503, {"ok": False, "error": f"stdio engine exited with code {rc}"})
                    return
                self._send(200, {"ok": True, "model": f"{model_id[0]} (device engine, stdio)", "warm": True})
            elif path == "/api/languages":
                self._send(200, {"languages": meta["languages"], "default": meta.get("default", ["en"])})
            else:
                self._send(404, {"type": "error", "message": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            msg_type = POST_ROUTES.get(path)
            if msg_type is None:
                self._send(404, {"type": "error", "message": "not found"})
                return
            n = int(self.headers.get("content-length", "0"))
            try:
                body = json.loads(self.rfile.read(n))
            except ValueError as e:
                self._send(400, {"type": "error", "message": str(e)})
                return
            if not isinstance(body, dict):
                self._send(400, {"type": "error", "message": "request must be a JSON object"})
                return
            body["type"] = msg_type
            with lock:
                if proc.poll() is not None or proc.stdin is None or proc.stdout is None:
                    self._send(503, {"type": "error", "message": "stdio engine process is not running"})
                    return
                try:
                    proc.stdin.write(json.dumps(body, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    reply = None
                    while True:
                        line = proc.stdout.readline()
                        if not line:
                            self._send(502, {"type": "error", "message": "stdio engine closed stdout"})
                            return
                        parsed = json.loads(line)
                        if isinstance(parsed, dict) and parsed.get("ready") is True:
                            if isinstance(parsed.get("model"), str) and parsed["model"]:
                                model_id[0] = parsed["model"]
                            continue
                        reply = parsed
                        break
                except (BrokenPipeError, OSError, ValueError) as e:
                    self._send(502, {"type": "error", "message": str(e)})
                    return
            if isinstance(reply, dict) and reply.get("type") == "error":
                self._send(400, reply)
            else:
                self._send(200, reply)

    server = HTTPServer(("127.0.0.1", port), H)

    def _handle_sig(_signum, _frame) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
