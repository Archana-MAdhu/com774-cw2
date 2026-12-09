# COM774 CW2 – SLA-breach MLOps pipeline

Data: CW1 model-ready incident data (data/). Target: sla_breach.

## Run locally
    pip install -r requirements.txt
    python -m unittest discover -s tests -v                              # unit + integration tests
    python src/train.py --model logreg --run-name v1_logreg --out outputs_v1   # iteration 1
    python src/train.py --model rf     --run-name v2_rf     --out outputs_v2   # iteration 2
    python src/check_regression.py --baseline baseline_metrics.json --new outputs_v2/metrics.json   # PASS
    python src/train.py --model rf2    --run-name v3_rf_regularised --out outputs_v3  # iteration 3 (fixes recall)
    python src/check_regression.py --baseline baseline_metrics.json --new outputs_v3/metrics.json   # PASS
    python src/train.py --model weak --run-name v4_weak --out outputs_weak
    python src/check_regression.py --baseline baseline_metrics.json --new outputs_weak/metrics.json # FAIL (gate works)

## Track in your own MLflow server (Lab 7/8)
    docker run --rm -p 8080:8080 -it ghcr.io/mlflow/mlflow:v2.0.1 mlflow server --host 0.0.0.0 --port 8080 --backend-store-uri sqlite:///mlflow.db
    set MLFLOW_TRACKING_URI=http://127.0.0.1:8080      (PowerShell: $env:MLFLOW_TRACKING_URI="http://127.0.0.1:8080")
    then run the train commands above; open http://127.0.0.1:8080

## Serve and load test (Lab 8/11)
    mlflow models serve -m runs:/<RUN_ID>/model -p 5000 --env-manager local
    python -m locust            # UI at http://127.0.0.1:8089, host http://127.0.0.1:5000

## CI (Lab 6/9): .github/workflows/ci.yml runs the tests, trains the candidate and applies the regression gate.

## Azure ML (hosted) – run from the folder `azureml/`
    az ml data create --name sla_train --version 1 --type uri_file --path ../data/model_ready_train.csv -g <RG> -w <WORKSPACE>
    az ml data create --name sla_test  --version 1 --type uri_file --path ../data/model_ready_test.csv  -g <RG> -w <WORKSPACE>
    az ml job create --file job_v1.yml -g <RG> -w <WORKSPACE>
    az ml job create --file job_v2.yml -g <RG> -w <WORKSPACE>
Replace <YOUR-CLUSTER-NAME> in the job files with your compute cluster name.

## Monitoring and retraining
    python src/monitor_and_retrain.py      # PSI data drift + breach-rate (label) drift -> retrain v3 with recent data -> gate vs current model
Writes outputs_monitoring/monitoring_report.json and logs run v5_retrained_after_drift to MLflow.
