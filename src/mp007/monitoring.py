
"""Distribution drift and the model promotion gate."""

import numpy as np


def population_stability_index(reference, current, bins=10):
    reference = reference.dropna().to_numpy(dtype=float)
    current = current.dropna().to_numpy(dtype=float)
    if not len(reference) or not len(current):
        raise ValueError("PSI needs at least one observed value in both samples")

    low, high = reference.min(), reference.max()
    if low == high:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, bins + 1)
    # The endpoint bins include readings beyond the training range.
    edges[0], edges[-1] = -np.inf, np.inf

    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    observed = np.histogram(current, bins=edges)[0] / len(current)

    # Smooth zero proportions so empty bins produce a finite result.
    expected = np.maximum(expected, 1e-6)
    observed = np.maximum(observed, 1e-6)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def promotion_decision(mae_v1, mae_v2, min_improvement):
    if mae_v1 > 0 and mae_v2 <= mae_v1 - mae_v1 * min_improvement:
        return "promote"
    return "keep"
