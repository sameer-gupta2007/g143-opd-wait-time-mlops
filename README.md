
# G143 · MP007 · OPD Waiting Time (Lucknow)

SCSE3040 MLOps mini project, Batch 39. The service estimates the minutes between taking an OPD token and being called to the doctor's room. Model performance is measured in mean absolute error (MAE), in minutes.

| Team member | Enrolment number |
| --- | --- |
| Sameer Gupta | S24CSEU2143 |
| Sagar | S24CSEU1701 |

## Set up the workspace

Use Python 3.12 and run the commands from this directory. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
```

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python`. The tests build synthetic samples and run without the original CSVs or the trained model.

## Reproduce the pipeline

Use the CSV files from the issued group bundle. Copy them byte-for-byte into `data/raw/` as `train.csv`, `later.csv`, and `holdout_features.csv`. If you have the local DVC cache, `dvc checkout` can restore them. This project uses local DVC storage. The public repository needs the three pointers and DVC config. The source CSVs and the original assignment documents stay local.

```powershell
.venv/Scripts/dvc.exe status
.venv/Scripts/python.exe -m src.mp007.data
.venv/Scripts/python.exe -m src.mp007.pipeline
```

The original `train.csv` SHA-256 is `c22094e3f3a1b005be7ac237bd0daff646ba1192cea2ecd95e7684373a558239`.

The pipeline:

1. Audits the seven handbook issue types, drops duplicate records, converts Old Wing distances from metres to kilometres, marks stuck doctor readings as missing, and normalizes department names.
2. Compares three settings on a chronological training-only validation split. It refits the winning setting on all cleaned training rows and registers v1. The model pipeline learns numeric medians and encodes categories from the appropriate fit data.
3. Measures drift with ten equal-width bins fitted on the training range, with overflow in the end bins. It reports the six input PSIs in the findings and records the target PSI in MLflow. It also records v1 MAE for each wing.
4. Fits v2 on the cleaned training data plus the first 210 later rows by date. Each recent row receives six times the weight of a historical row in fitting. The last 90 later rows determine whether the improvement reaches the 10% promotion threshold.
5. Loads the selected model by the MLflow `champion` alias, exports it for the API, and predicts all 250 September records.

The checked outputs are [findings](reports/findings.yaml), [holdout predictions](predictions/holdout_predictions.csv), `models/model.joblib`, and `mlflow.db`. On the 90-row check set, v1 had 21.237 minutes MAE and v2 had 6.638 minutes MAE, so version 2 became champion. September labels are held by the course grader.

MLflow stores local artifact paths in its database. The exported service model works from a fresh checkout. To regenerate the MLflow artifacts after moving the project, start with a fresh SQLite database. By default the pipeline appends runs and new versions to an existing local database. Use a separate working copy to compare a fresh run without rewriting the checked outputs. To inspect the original local registry:

```powershell
.venv/Scripts/mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

## Run the service

```powershell
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open `http://127.0.0.1:8000/` for the illustrated wait estimator. Use **Load example** to fill in a sample visit, then select **Calculate wait**. The interactive API documentation is at `/docs`.

`GET /health` returns `{"status":"ok"}` once the model is loaded. `POST /predict` accepts this JSON and returns a numeric `prediction` in minutes:

```json
{
  "patients_ahead": 12,
  "doctors_on_duty": 4,
  "arrival_hour": 11,
  "avg_consult_min": 8.0,
  "lab_tests_pending": 15,
  "distance_km": 3.1,
  "department": "General",
  "wing": "Annexe"
}
```

The API returns HTTP 422 for `lab_tests_pending > 70`, `avg_consult_min < 2`, and requests with missing or extra fields. Each prediction emits one JSON event to stdout with latency and the predicted wait.

```text
docker build -t mp007-api:1.0 .
docker run --rm -p 8000:8000 mp007-api:1.0
```

For a local Kubernetes cluster, load the image into the cluster before applying the manifests. For example, with kind:

```text
kind load docker-image mp007-api:1.0
kubectl apply -f k8s/
kubectl rollout status deployment/mp007-api
kubectl port-forward service/mp007-svc 8080:80
```

The Deployment runs two replicas with separate readiness and liveness probes. GitHub Actions runs the synthetic test suite, builds the Docker image, and smoke-tests the packaged model on every push and pull request.

## Local verification

A fresh training run reproduced all 250 predictions byte-for-byte. The 13 tests passed on Windows and inside the Linux image. The standalone container served the packaged model, rejected both out-of-bounds requests, and emitted one JSON prediction event. In a local kind cluster, both replicas became ready and the Service returned a prediction on port 80.

## Action plan for team verification

| Owner | Work to verify | Evidence |
| --- | --- | --- |
| Sameer | Run the audit and training. Explain each cleaning step, the chronology, and the promotion decision. | DVC status, raw hash, MLflow runs and alias, findings, 250 predictions. |
| Sagar | Exercise both endpoints, validate the two 422 limits, and verify the CI and deployment configurations. | Pytest results, JSON log, image smoke test, green GitHub Actions run after the push. |
| Both | Confirm the official submission roster with faculty. Review the final push and use the shared repository link on individual forms. | Faculty-confirmed roster, contributions recorded accurately, and both submission confirmations. |


## Dashboard demo walkthrough

1. Start the service and open `http://127.0.0.1:8000/health`. A response of `{"status":"ok"}` confirms the champion model loaded.
2. Open `http://127.0.0.1:8000/`, click **Load example**, then click **Calculate wait**. The bundled model should show an estimate of about **51 minutes** for the sample General visit in Annexe.
3. Open `http://127.0.0.1:8000/docs` and submit the same sample to `POST /predict` with `lab_tests_pending` changed to `71`. Verify that the API responds with **422**. Set the value back to `15` and run the request again to show a successful prediction.
