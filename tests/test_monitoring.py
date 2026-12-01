
import pandas as pd
import pytest

from src.mp007.monitoring import population_stability_index, promotion_decision


def test_psi_includes_out_of_range_observations():
    reference = pd.Series(range(20))
    assert population_stability_index(reference, reference) == pytest.approx(0)
    assert population_stability_index(reference, pd.Series([40] * 20)) > 1


@pytest.mark.parametrize(("v1", "v2", "expected"), [
    (20, 18, "promote"),
    (20, 18.01, "keep"),
    (0, 0, "keep"),
])
def test_promotion_threshold(v1, v2, expected):
    assert promotion_decision(v1, v2, min_improvement=0.1) == expected
