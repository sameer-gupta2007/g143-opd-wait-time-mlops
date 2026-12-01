
import pandas as pd

from src.mp007.data import audit_data, clean_training, find_stuck_sensor
from src.mp007.schema import TARGET


def test_audit_and_correct_duplicates_units_and_spelling():
    later = pd.DataFrame([
        dict(date="2026-01-01", record_id="A", patients_ahead=1, doctors_on_duty=2, arrival_hour=9,
             avg_consult_min=8.0, lab_tests_pending=2, distance_km=2.0, department="General",
             wing="Old Wing", wait_min=35),
        dict(date="2026-01-02", record_id="B", patients_ahead=2, doctors_on_duty=3, arrival_hour=10,
             avg_consult_min=9.0, lab_tests_pending=3, distance_km=2.0, department="Paediatrics",
             wing="New Wing", wait_min=50),
    ])
    raw = later.copy()
    raw.loc[0, ["distance_km", "department"]] = [2000.0, " Gen. "]
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    issues = audit_data(raw, later, later.drop(columns=TARGET))
    assert issues["unit_mixup"] == {
        "present": True, "column": "distance_km", "group_value": "Old Wing", "factor": 1000,
    }
    assert issues["duplicate_rows"]["count"] == 1
    assert issues["spelling_variants"]["true_levels"] == 2
    assert issues["leaking_column"]["present"] is False
    pd.testing.assert_frame_equal(clean_training(raw, later, issues), later)


def test_stuck_sensor_uses_complete_days():
    dates = pd.date_range("2026-01-01", periods=9).strftime("%Y-%m-%d")
    raw = pd.DataFrame({
        "date": dates.repeat(2),
        "patients_ahead": [1, 2] * 9,
        "doctors_on_duty": [1, 4] + [4, 4] * 7 + [4, 2],
        "arrival_hour": [9, 10] * 9,
        "avg_consult_min": [8.0, 9.0] * 9,
        "lab_tests_pending": [2, 3] * 9,
        "distance_km": [2.0, 3.0] * 9,
    })
    assert find_stuck_sensor(raw) == {
        "present": True, "column": "doctors_on_duty", "start_date": dates[1], "end_date": dates[-2],
    }
