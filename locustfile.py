"""Load test for the served model (Lab 11 style).

1. Serve:  mlflow models serve -m runs:/<RUN_ID>/model -p 5000 --env-manager local
2. Run:    python -m locust            then open http://127.0.0.1:8089 and use host http://127.0.0.1:5000
"""
import pandas as pd
from locust import HttpUser, task, between

df = pd.read_csv("data/model_ready_test.csv").drop(columns=["sla_breach", "number"]).head(50)
ROWS = df.values.tolist()

class IncidentUser(HttpUser):
    wait_time = between(0.5, 1.5)
    i = 0

    @task
    def predict(self):
        row = ROWS[self.i % len(ROWS)]; self.i += 1
        self.client.post("/invocations", json={"dataframe_split": {"columns": list(df.columns), "data": [row]}})
