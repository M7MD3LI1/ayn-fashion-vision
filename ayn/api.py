"""Tiny stdlib HTTP API: POST /predict {"pixels": [784 numbers]}."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .predict import load_model, predict_pixels

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            result = predict_pixels(payload["pixels"], model=_model())
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self._send_json(200, result)

    def log_message(self, *args):  # keep the console quiet
        pass


def serve(host="127.0.0.1", port=8000):
    server = HTTPServer((host, port), Handler)
    print(f"listening on http://{host}:{port}  (POST /predict, GET /health)")
    server.serve_forever()
