"""Train an SLA-breach model on the CW1 model-ready data and track it with MLflow.

Usage (local or inside an Azure ML job):
    python src/train.py --model logreg --run-name v1_logreg
    python src/train.py --model rf     --run-name v2_random_forest
"""
import argparse, json, os
import pandas as pd
import mlflow, mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score

TARGET, ID = "sla_breach", "number"

def load(path):
    df = pd.read_csv(path)
    return df.drop(columns=[TARGET, ID], errors="ignore"), df[TARGET]

def build(name):
    if name == "logreg":      # iteration 1: simple, interpretable baseline (same as CW1 sanity check)
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "rf":          # iteration 2: non-linear model
        return RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                      class_weight="balanced", n_jobs=-1, random_state=42)
    if name == "rf2":         # iteration 3: shallower, regularised forest (fixes the recall drop flagged by the gate)
        return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                      class_weight="balanced", n_jobs=-1, random_state=42)
    if name == "weak":        # deliberately poor model: used to prove the regression gate fails
        return LogisticRegression(max_iter=1000, C=1e-5)
    raise ValueError(name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/model_ready_train.csv")
    ap.add_argument("--test", default="data/model_ready_test.csv")
    ap.add_argument("--model", default="logreg", choices=["logreg", "rf", "rf2", "weak"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    Xtr, ytr = load(a.train); Xte, yte = load(a.test)
    if not os.environ.get("MLFLOW_TRACKING_URI"):      # Azure ML / your Docker MLflow server set this; otherwise use a local db
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("sla-breach")
    with mlflow.start_run(run_name=a.run_name or a.model):
        model = build(a.model).fit(Xtr, ytr)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        m = {"precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
             "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, proba),
             "accuracy": accuracy_score(yte, pred)}
        mlflow.log_params({"model": a.model, "n_train": len(Xtr), "n_test": len(Xte),
                           "n_features": Xtr.shape[1], **model.get_params()})
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(model, "model", serialization_format="cloudpickle")
        os.makedirs(a.out, exist_ok=True)
        json.dump({"model": a.model, **m}, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
        print(json.dumps({"model": a.model, **{k: round(v, 3) for k, v in m.items()}}, indent=2))

if __name__ == "__main__":
    main()
