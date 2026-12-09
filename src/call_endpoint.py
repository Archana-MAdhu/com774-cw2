"""Send real test incidents to a served model and compare with the true label.

    python src/call_endpoint.py --url http://127.0.0.1:5000/invocations --n 10
"""
import argparse, json, urllib.request
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:5000/invocations")
ap.add_argument("--data", default="data/model_ready_test.csv")
ap.add_argument("--n", type=int, default=10)
a = ap.parse_args()

df = pd.read_csv(a.data).head(a.n)
X = df.drop(columns=["sla_breach", "number"])
body = json.dumps({"dataframe_split": {"columns": list(X.columns), "data": X.values.tolist()}}).encode()
req = urllib.request.Request(a.url, data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=60) as r:
    out = json.loads(r.read())
preds = out["predictions"] if isinstance(out, dict) else out
res = pd.DataFrame({"incident": df["number"], "predicted_breach": preds, "actual_breach": df["sla_breach"]})
print(res.to_string(index=False))
print("matches:", int((res.predicted_breach == res.actual_breach).sum()), "/", len(res))
