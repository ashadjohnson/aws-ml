"""A minimal stand-in for the serving container: GET /ping, POST /invocations on port 8080.

Run manually:  python src/serve.py --port 8080
Then:          curl -s localhost:8080/ping
               curl -s -X POST -H 'Content-Type: text/csv' --data-binary @output/sample.csv localhost:8080/invocations
"""
import argparse
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "src")
import inference  # noqa: E402

MODEL = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ping":
            self._send(200 if MODEL is not None else 503, '{"status": "healthy"}')
        else:
            self._send(404, '{"error": "not found"}')

    def do_POST(self):
        if self.path != "/invocations":
            return self._send(404, '{"error": "not found"}')
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            data = inference.input_fn(body, self.headers.get("Content-Type"))
            accept = self.headers.get("Accept", "application/json")
            out = inference.output_fn(inference.predict_fn(data, MODEL), accept)
            self._send(200, out, inference.response_content_type(accept))
        except inference.UnsupportedMediaType as e:
            self._send(e.status, f'{{"error": "{e}"}}')
        except Exception as e:  # model errors -> 500, like ModelError from InvokeEndpoint
            self._send(500, f'{{"error": "{type(e).__name__}: {e}"}}')

    def log_message(self, fmt, *args):
        print("  [server] " + fmt % args)


def make_server(port: int, model_dir: str = "output/model") -> ThreadingHTTPServer:
    global MODEL
    MODEL = inference.model_fn(model_dir)
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    srv = make_server(a.port)
    print(f"serving on http://127.0.0.1:{a.port} (Ctrl+C to stop)")
    srv.serve_forever()
