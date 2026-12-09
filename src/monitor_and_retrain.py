"""Monitoring and retraining (CW2): detect drift on new incidents, then retrain if needed.

Simulates production: the model was trained on the OLD incidents (train set). The test
period is split in time order into
  * "recent"  - new incidents that have closed, so their SLA outcome (label) is now known
  * "holdout" - the newest incidents, used only to judge old vs retrained model fairly

Steps
  1. Monitor: Population Stability Index (PSI) per feature (data drift) and the change in
     breach rate (label drift - CW1 found it falls from 40% to 23%).
  2. Decide: retrain if any feature PSI > 0.25 or the breach rate moved > 10 points.
  3. Retrain: same model settings (v3), trained on old + recent incidents, with the recent
     incidents weighted 3x because, after drift, they describe today's process best.
  4. Gate: retrained (challenger) vs current (champion) on the holdout, F1 and recall.
Everything is logged to MLflow (Azure ML on the compute instance).

    python src/monitor_and_retrain.py --model rf2
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from train import load, build, TARGET, ID

try:
    import mlflow, mlflow.sklearn
except ImportError:          # lets the script run where MLflow is not installed
    mlflow = None

PSI_SEVERE, LABEL_SHIFT = 0.25, 0.10


def psi(ref, cur, bins=10):
    """Population Stability Index: <0.1 stable, 0.1-0.25 moderate, >0.25 significant shift."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    if len(np.unique(ref)) <= bins:                       # binary / few levels: compare category shares
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats]); c_ = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref); c_ = np.histogram(cur, edges)[0] / len(cur)
    r, c_ = np.clip(r, 1e-4, None), np.clip(c_, 1e-4, None)
    return float(np.sum((c_ - r) * np.log(c_ / r)))


def scores(model, X, y):
    pred, proba = model.predict(X), model.predict_proba(X)[:, 1]
    return {"f1": f1_score(y, pred), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/model_ready_train.csv")
    ap.add_argument("--test", default="data/model_ready_test.csv")
    ap.add_argument("--model", default="rf2", help="settings of the production model (v3 = rf2)")
    ap.add_argument("--out", default="outputs_monitoring")
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--recent-weight", type=float, default=3.0, help="sample weight of recent incidents")
    a = ap.parse_args()

    Xtr, ytr = load(a.train)
    test = pd.read_csv(a.test)                            # rows are in time order (CW1 time split)
    half = len(test) // 2
    recent, holdout = test.iloc[:half], test.iloc[half:]
    Xre, yre = recent.drop(columns=[TARGET, ID]), recent[TARGET]
    Xho, yho = holdout.drop(columns=[TARGET, ID]), holdout[TARGET]

    # 1. monitor
    drift = sorted(({"feature": c, "psi": round(psi(Xtr[c], Xre[c]), 4)} for c in Xtr.columns),
                   key=lambda d: -d["psi"])
    severe = [d["feature"] for d in drift if d["psi"] > PSI_SEVERE]
    label_shift = float(yre.mean() - ytr.mean())
    print(f"Breach rate: training {ytr.mean():.1%} -> recent {yre.mean():.1%} (shift {label_shift:+.1%})")
    print("Top drifted features (PSI):")
    for d in drift[:6]:
        flag = "  <- significant" if d["psi"] > PSI_SEVERE else ""
        print(f"  {d['feature']:<28}{d['psi']:.3f}{flag}")

    # 2. decide
    reasons = ([f"data drift in {', '.join(severe)}"] if severe else []) + \
              ([f"label drift {label_shift:+.1%}"] if abs(label_shift) > LABEL_SHIFT else [])
    retrain = bool(reasons)
    print("Retraining needed:", "YES - " + "; ".join(reasons) if retrain else "no")

    report = {"train_breach_rate": round(float(ytr.mean()), 4), "recent_breach_rate": round(float(yre.mean()), 4),
              "label_shift": round(label_shift, 4), "psi": drift, "retrain": retrain, "reasons": reasons}

    if retrain:
        # 3. retrain on old + recent labelled incidents; champion keeps the old training data
        champion = build(a.model).fit(Xtr, ytr)
        weights = np.r_[np.ones(len(Xtr)), np.full(len(Xre), a.recent_weight)]
        challenger = build(a.model).fit(pd.concat([Xtr, Xre]), pd.concat([ytr, yre]), sample_weight=weights)
        old, new = scores(champion, Xho, yho), scores(challenger, Xho, yho)
        print(f"\nOn the newest {len(holdout)} incidents (holdout):")
        print(f"  {'':<10}{'F1':>7}{'recall':>8}{'precision':>11}{'ROC-AUC':>9}")
        for name, m in (("current", old), ("retrained", new)):
            print(f"  {name:<10}{m['f1']:7.3f}{m['recall']:8.3f}{m['precision']:11.3f}{m['roc_auc']:9.3f}")

        # 4. gate: promote only if the retrained model is not worse
        promote = True
        for k in ("f1", "recall"):
            ok = old[k] - new[k] <= a.tolerance
            promote &= ok
            print(f"{'PASS' if ok else 'FAIL'}  {k}: current={old[k]:.3f} retrained={new[k]:.3f} change={new[k]-old[k]:+.3f}")
        print("Decision:", "PROMOTE retrained model" if promote else "KEEP current model")
        report.update({"holdout_rows": len(holdout), "current": old, "retrained": new, "promote": bool(promote)})

        if mlflow is not None:
            if not os.environ.get("MLFLOW_TRACKING_URI"):
                mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("sla-breach")
            with mlflow.start_run(run_name="v5_retrained_after_drift"):
                mlflow.log_params({"model": a.model, "trigger": "; ".join(reasons), "recent_weight": a.recent_weight,
                                   "n_train": len(Xtr) + len(Xre), "promoted": promote})
                mlflow.log_metrics({**{f"holdout_{k}": v for k, v in new.items()},
                                    **{f"champion_holdout_{k}": v for k, v in old.items()},
                                    "label_shift": label_shift, "max_psi": drift[0]["psi"]})
                mlflow.sklearn.log_model(challenger, "model", serialization_format="cloudpickle")

    os.makedirs(a.out, exist_ok=True)
    json.dump(report, open(os.path.join(a.out, "monitoring_report.json"), "w"), indent=2)
    print(f"\nReport saved to {a.out}/monitoring_report.json")


if __name__ == "__main__":
    main()
