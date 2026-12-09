"""Minimal scoring server for an MLflow model (same /invocations JSON as `mlflow models serve`).

    python src/serve.py --model-uri runs:/<RUN_ID>/model --port 5000
Used because `mlflow models serve` clashes with the FastAPI version on the Azure ML compute image.
"""
import argparse, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pandas as pd
import mlflow.pyfunc

ap = argparse.ArgumentParser()
ap.add_argument("--model-uri", required=True)
ap.add_argument("--port", type=int, default=5000)
a = ap.parse_args()
model = mlflow.pyfunc.load_model(a.model_uri)
print(f"model loaded from {a.model_uri}; serving on port {a.port}", flush=True)

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/ping", "/health"):
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/invocations":
            return self._send(404, {"error": "not found"})
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if "dataframe_split" in payload:
                d = payload["dataframe_split"]; df = pd.DataFrame(d["data"], columns=d["columns"])
            elif "dataframe_records" in payload:
                df = pd.DataFrame(payload["dataframe_records"])
            else:
                return self._send(400, {"error": "use dataframe_split or dataframe_records"})
            self._send(200, {"predictions": [int(p) for p in model.predict(df)]})
        except Exception as e:
            self._send(400, {"error": str(e)})

    def log_message(self, *args):
        pass

ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
