"""A local stand-in for the SageMaker inference container: GET /ping and POST /invocations on one port.

SageMaker hosting only needs those two routes on port 8080. Run `python src/serve_local.py --port 8080` and try:
  curl -s localhost:8080/ping
  curl -s -H 'Content-Type: text/csv' --data-binary '4.1,1,350,1,6,1,0,0,0,0' localhost:8080/invocations
"""
import argparse
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from common import MODEL_DIR

sys.path.insert(0, "src")
import inference  # noqa: E402


def make_server(port: int = 0) -> ThreadingHTTPServer:
    model = inference.model_fn(str(MODEL_DIR))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status, body, ctype="application/json"):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/ping":
                self._send(200, "{\"status\": \"healthy\"}")
            else:
                self._send(404, "{\"error\": \"not found\"}")

        def do_POST(self):  # noqa: N802
            if self.path != "/invocations":
                return self._send(404, "{\"error\": \"not found\"}")
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            accept = self.headers.get("Accept", "application/json")
            status, response = inference.handle(body, self.headers.get("Content-Type", ""), accept, model)
            self._send(status, response, "text/csv" if accept.startswith("text/csv") and status == 200 else "application/json")

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def start_background(port: int = 0) -> ThreadingHTTPServer:
    server = make_server(port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    srv = make_server(ap.parse_args().port)
    print(f"serving on http://127.0.0.1:{srv.server_port} (/ping, /invocations) - Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
