"""Regression gate: fail (exit 1) if the new model is worse than the baseline.

    python src/check_regression.py --baseline baseline_metrics.json --new outputs/metrics.json
"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("--baseline", required=True)
ap.add_argument("--new", required=True)
ap.add_argument("--tolerance", type=float, default=0.01, help="allowed drop per metric")
ap.add_argument("--metrics", nargs="+", default=["f1", "recall"])
a = ap.parse_args()

base, new = json.load(open(a.baseline)), json.load(open(a.new))
failed = False
for k in a.metrics:
    drop = base[k] - new[k]
    ok = drop <= a.tolerance
    failed |= not ok
    print(f"{'PASS' if ok else 'FAIL'}  {k}: baseline={base[k]:.3f} new={new[k]:.3f} change={-drop:+.3f}")
sys.exit(1 if failed else 0)
