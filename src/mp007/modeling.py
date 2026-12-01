
"""Fit candidate regressors and predict waiting time in minutes."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


WINGS = ("Old Wing", "New Wing", "Annexe")


def add_wing_interactions(features):
    # Allow queue and distance effects to differ between the building wings.
    expanded = features.copy()
    for wing in WINGS:
        in_wing = features["wing"].eq(wing)
        for column in ("lab_tests_pending", "distance_km"):
            expanded[f"{column}_{wing}"] = features[column].where(in_wing, 0)
    return expanded


def build_model(candidate, seed):
    name = candidate["name"]
    options = {key: value for key, value in candidate.items() if key != "name"}
    numeric = list(NUMERIC_FEATURES)
    steps = []
    if name == "ridge":
        steps.append(("interactions", FunctionTransformer(add_wing_interactions)))
        numeric.extend(f"{col}_{wing}" for wing in WINGS for col in ("lab_tests_pending", "distance_km"))
        estimator = Ridge(**options)
    elif name == "gradient_boosting":
        estimator = GradientBoostingRegressor(random_state=seed, **options)
    else:
        raise ValueError(f"Unknown model candidate: {name}")
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(CATEGORICAL_FEATURES)),
    ])
    return Pipeline([*steps, ("preprocess", preprocessing), ("regressor", estimator)])


def predict_minutes(model, features):
    return np.maximum(model.predict(features), 0)
