"""Held-out comparison helpers for the frozen selective decoder router.

These functions never fit a model or choose an operating threshold. The caller
supplies scores and thresholds fixed from validation before test access.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from .decoders import outcome_masks
from .evaluate import system_metrics
from .routing import choose_correlated, routed_prediction


def _binary_vector(values, name, n=None):
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0 or not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must be a nonempty binary 1D array")
    if n is not None and array.size != n:
        raise ValueError(f"{name} must have {n} rows")
    return array.astype(np.uint8)


def stored_comparison(label, pymatching, correlated_matching, use_correlated):
    """Four systems on the same ordered rows, including the oracle bound."""
    y = _binary_vector(label, "label")
    pm = _binary_vector(pymatching, "pymatching", len(y))
    cm = _binary_vector(correlated_matching, "correlated_matching", len(y))
    decision = _binary_vector(use_correlated, "use_correlated", len(y)).astype(bool)
    oracle = outcome_masks(y, pm, cm)["rescue"]
    methods = {
        "always_pymatching": np.zeros(len(y), dtype=bool),
        "always_correlated_matching": np.ones(len(y), dtype=bool),
        "frozen_router": decision,
        "two_decoder_oracle": oracle,
    }
    rows = []
    for name, select_cm in methods.items():
        metrics = system_metrics(y, pm, cm, select_cm)
        rows.append({
            "method": name,
            "shots": len(y),
            "errors": int(round(metrics["logical_error_rate"] * len(y))),
            **metrics,
        })
    return pd.DataFrame(rows).set_index("method", drop=False)


def paired_ler_difference(label, prediction_a, prediction_b, *, confidence=0.95):
    """Paired shot-level LER difference (A minus B), with a normal CI.

    Each row contributes -1, 0, or +1 to the error difference. The interval
    uses the sample standard deviation of those paired differences, so it
    accounts for the two methods being evaluated on identical shots.
    """
    y = _binary_vector(label, "label")
    a = _binary_vector(prediction_a, "prediction_a", len(y))
    b = _binary_vector(prediction_b, "prediction_b", len(y))
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie between 0 and 1")
    diff = (a != y).astype(np.int8) - (b != y).astype(np.int8)
    delta = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(len(y))) if len(y) > 1 else 0.0
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    return {
        "shots": len(y),
        "difference_a_minus_b": delta,
        "confidence": confidence,
        "ci_low": delta - z * se,
        "ci_high": delta + z * se,
        "a_wrong_b_correct": int(np.count_nonzero(diff == 1)),
        "a_correct_b_wrong": int(np.count_nonzero(diff == -1)),
        "method": "paired normal interval on per-shot error differences",
    }


def fixed_threshold_curve(label, pymatching, correlated_matching, scores, thresholds):
    """Evaluate only predeclared thresholds; never select one from test rows."""
    y = _binary_vector(label, "label")
    pm = _binary_vector(pymatching, "pymatching", len(y))
    cm = _binary_vector(correlated_matching, "correlated_matching", len(y))
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(y),) or not np.isfinite(values).all():
        raise ValueError("scores must be finite with one value per shot")
    fixed = np.asarray(tuple(thresholds), dtype=float)
    if fixed.ndim != 1 or fixed.size == 0 or not np.isfinite(fixed).all():
        raise ValueError("thresholds must be a nonempty finite 1D sequence")
    rows = []
    for threshold in fixed:
        decision = choose_correlated(values, float(threshold))
        rows.append({"threshold": float(threshold), **system_metrics(y, pm, cm, decision)})
    return pd.DataFrame(rows)


def validation_threshold_grid(scores, *, usage_targets=(0.1, 0.2, 0.3, 0.4,
                                                         0.5, 0.6, 0.7, 0.8, 0.9)):
    """Choose score thresholds from validation scores before opening test.

    For each target usage, use the highest observed score whose cumulative
    selection count reaches that target. Tied scores remain together. The
    returned thresholds are unique and sorted from high to low.
    """
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be a nonempty finite 1D array")
    if (values < 0).any() or (values > 1).any():
        raise ValueError("scores must lie in [0, 1]")
    targets = np.asarray(tuple(usage_targets), dtype=float)
    if targets.ndim != 1 or not np.isfinite(targets).all() or ((targets <= 0) | (targets >= 1)).any():
        raise ValueError("usage targets must lie strictly between 0 and 1")
    descending = np.sort(values)[::-1]
    chosen = [descending[min(len(values) - 1, max(0, int(np.ceil(t * len(values))) - 1))]
              for t in targets]
    return sorted({float(t) for t in chosen}, reverse=True)


def subgroup_comparison(frame, label, pymatching, correlated_matching,
                        use_correlated, *, columns=("basis", "distance", "rounds")):
    """Descriptive fixed-router results for each basis, distance and round group."""
    y = _binary_vector(label, "label")
    pm = _binary_vector(pymatching, "pymatching", len(y))
    cm = _binary_vector(correlated_matching, "correlated_matching", len(y))
    decision = _binary_vector(use_correlated, "use_correlated", len(y)).astype(bool)
    if len(frame) != len(y):
        raise ValueError("frame and outcomes must have the same row order and length")
    rows = []
    for column in columns:
        if column not in frame:
            raise ValueError(f"missing subgroup column: {column}")
        for value in sorted(pd.unique(frame[column])):
            take = np.asarray(frame[column] == value)
            comparison = stored_comparison(y[take], pm[take], cm[take], decision[take])
            for _, row in comparison.iterrows():
                rows.append({"group_by": column, "group": value, **row.to_dict()})
    return pd.DataFrame(rows)


def frozen_prediction(pymatching, correlated_matching, use_correlated):
    """Return the selected stored prediction on each ordered row."""
    return routed_prediction(use_correlated, pymatching, correlated_matching)
