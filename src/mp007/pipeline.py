
"""Run the audit, train and register both models, and export champion outputs."""

import argparse
import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from .data import audit_data, clean_training, read_inputs, read_settings
from .modeling import build_model, predict_minutes
from .monitoring import population_stability_index, promotion_decision
from .schema import FEATURES, NUMERIC_FEATURES, TARGET


def model_inputs(rows):
    return rows.loc[:, FEATURES]


def score(model, rows):
    return float(mean_absolute_error(rows[TARGET], predict_minutes(model, model_inputs(rows))))


def fit_candidate(candidate, rows, seed, weights=None):
    model = build_model(candidate, seed)
    return model.fit(model_inputs(rows), rows[TARGET], regressor__sample_weight=weights)


def register_model(model, registry_name, stage, example):
    logged = mlflow.sklearn.log_model(
        model,
        name=stage,
        input_example=model_inputs(example),
        code_paths=["src"],
        serialization_format="cloudpickle",
    )
    version = mlflow.register_model(logged.model_uri, registry_name)
    return int(version.version)


def train_v1(train, later, settings, client, experiment_id, data_hash):
    config = settings["model"]
    split = int(len(train) * (1 - config["validation_fraction"]))
    fit, validation = train.iloc[:split], train.iloc[split:]
    candidates = []
    for number, candidate in enumerate(config["candidates"], start=1):
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"v1-candidate-{number}") as run:
            mlflow.log_params({**candidate, "data_sha256": data_hash,
                               "seed": config["seed"], "fit_rows": len(fit)})
            model = fit_candidate(candidate, fit, config["seed"])
            mae = score(model, validation)
            mlflow.log_metric("mae_validation", mae)
            candidates.append((mae, run.info.run_id, candidate))
    _, run_id, candidate = min(candidates, key=lambda result: result[0])
    model = fit_candidate(candidate, train, config["seed"])
    registry_name = settings["tracking"]["registered_model"]
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param("refit_rows", len(train))
        mlflow.log_metric("mae_later", score(model, later))
        version = register_model(model, registry_name, "v1", train.dropna(subset=list(FEATURES)).head(5))
    client.set_registered_model_alias(registry_name, "champion", version)
    return model, version, run_id, candidate


def retrain(train, later, v1, candidate, settings, experiment_id, data_hash):
    config = settings["model"]
    monitoring = settings["monitoring"]
    later = later.sort_values("date", kind="stable")
    split = int(len(later) * monitoring["fit_fraction"])
    recent, check = later.iloc[:split], later.iloc[split:]
    combined = pd.concat([train, recent], ignore_index=True)
    # A fixed higher weight lets the recent labels influence the fit while
    # retaining every cleaned historical row.
    weights = np.r_[np.ones(len(train)), np.full(len(recent), config["recent_sample_weight"])]
    v2 = fit_candidate(candidate, combined, config["seed"], weights)
    mae_v1, mae_v2 = score(v1, check), score(v2, check)
    decision = promotion_decision(mae_v1, mae_v2, monitoring["min_improvement"])

    psi = {
        column: population_stability_index(train[column], later[column], monitoring["bins"])
        for column in NUMERIC_FEATURES
    }
    mae_by_group = {wing: score(v1, rows) for wing, rows in later.groupby("wing")}
    with mlflow.start_run(experiment_id=experiment_id, run_name="v2-retrained"):
        mlflow.log_params({
            **candidate, "data_sha256": data_hash, "seed": config["seed"],
            "fit_rows": len(combined), "later_fit_rows": len(recent),
            "later_check_rows": len(check), "recent_sample_weight": config["recent_sample_weight"],
            "decision": decision,
        })
        mlflow.log_metrics({
            "mae_v1_on_check": mae_v1,
            "mae_v2_on_check": mae_v2,
            "psi_wait_min": population_stability_index(train[TARGET], later[TARGET], monitoring["bins"]),
            **{f"psi_{column}": value for column, value in psi.items()},
            **{f"mae_v1_{wing.lower().replace(' ', '_')}": value for wing, value in mae_by_group.items()},
        })
        version = register_model(v2, settings["tracking"]["registered_model"], "v2", recent.head(5))

    results = {
        "psi": psi,
        "most_drifted_feature": max(psi, key=psi.get),
        "mae_by_group": mae_by_group,
        "worst_served_group": max(mae_by_group, key=mae_by_group.get),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "decision": decision,
    }
    return results, version


def run_pipeline(settings, tracking_uri=None):
    paths = settings["paths"]
    tracking = settings["tracking"]
    registry_name = tracking["registered_model"]
    raw, later, holdout = read_inputs(settings)
    data_hash = hashlib.sha256(Path(paths["train"]).read_bytes()).hexdigest()
    issues = audit_data(raw, later, holdout)
    train = clean_training(raw, later, issues)
    data_path = Path(paths["findings_template"])
    findings = yaml.safe_load(data_path.read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(tracking_uri or tracking["uri"])
    mlflow.set_registry_uri(mlflow.get_tracking_uri())
    client = MlflowClient()
    experiment = client.get_experiment_by_name(tracking["experiment"])
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        tracking["experiment"], artifact_location=Path(paths["artifacts"]).resolve().as_uri()
    )
    v1, v1_version, best_run, candidate = train_v1(train, later, settings, client, experiment_id, data_hash)
    results, v2_version = retrain(train, later, v1, candidate, settings, experiment_id, data_hash)
    chosen_version = v2_version if results["decision"] == "promote" else v1_version
    client.set_registered_model_alias(registry_name, "champion", chosen_version)
    champion = mlflow.sklearn.load_model(f"models:/{registry_name}@champion")

    findings["data_issues"] = issues
    findings["monitoring"] = results
    findings["tracking"] = {
        "experiment_name": tracking["experiment"],
        "best_run_id": best_run,
        "registered_model_name": registry_name,
        "champion_version": chosen_version,
    }
    for name in ("findings", "model", "predictions"):
        Path(paths[name]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, paths["model"], compress=3)
    pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": predict_minutes(champion, model_inputs(holdout)),
    }).to_csv(paths["predictions"], index=False)
    Path(paths["findings"]).write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")
    print(f"Champion version {chosen_version}. Decision: {results['decision']}.")
    print(f"Check MAE: v1 {results['mae_v1_on_check']:.3f}, v2 {results['mae_v2_on_check']:.3f} minutes.")
    print(f"Wrote {len(holdout)} predictions to {paths['predictions']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", help="Use a separate SQLite database for a fresh rerun.")
    args = parser.parse_args()
    run_pipeline(read_settings(), args.tracking_uri)
