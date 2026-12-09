"""Score incidents with the trained model (local MLflow model folder or a registered model).

    python src/score.py --model-uri runs:/<run_id>/model --n 5
"""
import argparse
import pandas as pd, mlflow.sklearn

ap = argparse.ArgumentParser()
ap.add_argument("--model-uri", required=True)
ap.add_argument("--data", default="data/model_ready_test.csv")
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()

df = pd.read_csv(a.data).head(a.n)
X = df.drop(columns=["sla_breach", "number"], errors="ignore")
model = mlflow.sklearn.load_model(a.model_uri)
out = pd.DataFrame({"incident": df["number"], "p_breach": model.predict_proba(X)[:, 1].round(3),
                    "predicted_breach": model.predict(X), "actual_breach": df["sla_breach"]})
print(out.to_string(index=False))
