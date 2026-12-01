
"""Shared fields for training, monitoring and API inference."""

NUMERIC_FEATURES = (
    "patients_ahead",
    "doctors_on_duty",
    "arrival_hour",
    "avg_consult_min",
    "lab_tests_pending",
    "distance_km",
)
CATEGORICAL_FEATURES = ("department", "wing")
FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
TARGET = "wait_min"
