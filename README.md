# OPD Wait Time MLOps

G143 · MP007

This repository contains the data preparation, model definition, and monitoring modules from an outpatient wait-time estimation project for a fictional hospital in Lucknow.

| File | Purpose |
| --- | --- |
| `src/mp007/schema.py` | Input feature names and regression target |
| `src/mp007/data.py` | Audit checks, duplicate handling, unit correction, and category normalization |
| `src/mp007/modeling.py` | Feature preprocessing, Ridge and gradient boosting, and predictions in minutes |
| `src/mp007/monitoring.py` | Population Stability Index and the mean absolute error promotion rule |
| `tests/` | Synthetic tests for cleaning, drift, and promotion |

## Run the tests

Use Python 3.12 from the root of the repository.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

This is a partial project repository. The data audit command requires the original assignment files and configuration. The training pipeline, API, model artifacts, and assignment data are outside the scope of this public repository.
