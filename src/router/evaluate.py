"""Validation metrics, threshold sweeps and the Week 3 model/threshold freeze.

The 0.5 threshold used in notebook 02 is provisional. Week 3 Task 3 replaces it
with a validation-chosen operating point: ``threshold_sweep`` enumerates every
distinct validation score as a ``>=`` threshold, and ``select_operating_point``
applies the shared selection rule from ``docs/WEEK_3_TASK_GUIDE.md``. Nothing
here loads data, so the test split is never touched.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from .decoders import outcome_masks
from .routing import choose_correlated, routed_prediction


def rescue_metrics(y_true, rescue_probability, threshold=0.5):
    """Score the rescue class on one validation sample.

    Average precision uses the continuous scores. Precision, recall, and F1
    use the stated threshold; undefined values are reported as zero.
    """
    y = np.asarray(y_true)
    if y.ndim != 1 or y.size == 0 or not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be a nonempty binary 1D array")
    predicted = choose_correlated(rescue_probability, threshold)
    if predicted.shape != y.shape:
        raise ValueError("scores and y_true must have the same length")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y.astype(int), predicted.astype(int), average="binary", zero_division=0
    )
    return {
        "average_precision": float(average_precision_score(y, rescue_probability)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def system_metrics(label, pymatching, correlated_matching, use_correlated):
    """Evaluate selected stored predictions on the same ordered rows.

    A rescue is captured when correlated matching is selected on a rescue row.
    A harmful switch selects it where PyMatching alone was correct.
    """
    masks = outcome_masks(label, pymatching, correlated_matching)
    decision = np.asarray(use_correlated)
    n = len(masks["rescue"])
    if decision.shape != (n,) or not np.isin(decision, (False, True)).all():
        raise ValueError("use_correlated must be a binary 1D decision for every row")
    decision = decision.astype(bool)
    final_prediction = routed_prediction(decision, pymatching, correlated_matching)
    return {
        "logical_error_rate": float(np.mean(final_prediction != np.asarray(label))),
        "correlated_usage": float(np.mean(decision)),
        "rescues_captured": int(np.count_nonzero(decision & masks["rescue"])),
        "harmful_switches": int(np.count_nonzero(decision & masks["harmful_switch"])),
    }


# --------------------------------------------------------------------------
# Week 3 Task 3: threshold sweep, selection rule, freeze record
# --------------------------------------------------------------------------
ALWAYS_PM = "always_pymatching"
ALWAYS_CM = "always_correlated_matching"
ORACLE = "two_decoder_oracle"

# Tie order from the shared evaluation rules (docs/WEEK_3_TASK_GUIDE.md).
DECISION_ORDER = (
    ALWAYS_PM,
    "logistic_regression",
    "random_forest",
    "xgboost",
    "dummy",
    "vqc",
)
DEFAULT_BUDGET = 0.5
TIE_RULE = (
    "Among validation (model, threshold) pairs with CM usage <= budget, choose the "
    "lowest system LER; break ties by lower CM usage, then by model order "
    "(always_pymatching, logistic_regression, random_forest, xgboost, dummy, vqc), "
    "then by the higher threshold. Thresholds are the distinct validation scores "
    "applied with '>=', plus threshold 0 (all correlated matching); always-PyMatching "
    "is an explicit baseline candidate."
)
SWEEP_COLUMNS = (
    "model", "threshold", "correlated_usage", "cm_calls", "logical_error_rate",
    "errors", "rescues_captured", "harmful_switches", "n_shots",
)


def _counts(label, pymatching, correlated_matching):
    masks = outcome_masks(label, pymatching, correlated_matching)
    return masks, len(masks["rescue"])


def _make_rows(model, threshold, cm_calls, rescues, harms, pm_errors, n):
    cm_calls = np.asarray(cm_calls, dtype=np.int64)
    rescues = np.asarray(rescues, dtype=np.int64)
    harms = np.asarray(harms, dtype=np.int64)
    # A switch on a rescue row fixes one error, on a harmful row adds one, and
    # on both-correct / both-wrong rows changes nothing.
    errors = pm_errors - rescues + harms
    return pd.DataFrame({
        "model": model,
        "threshold": np.asarray(threshold, dtype=float),
        "correlated_usage": cm_calls / n,
        "cm_calls": cm_calls,
        "logical_error_rate": errors / n,
        "errors": errors,
        "rescues_captured": rescues,
        "harmful_switches": harms,
        "n_shots": n,
    }, columns=list(SWEEP_COLUMNS))


def threshold_sweep(label, pymatching, correlated_matching, score, *, model):
    """Every distinct validation score as a ``>=`` threshold, plus threshold 0.

    Returns one row per threshold, ordered from the highest threshold (least
    correlated-matching use) to the lowest (all correlated matching). Tied
    scores are grouped, so each row is a decision the router can really make.
    Row values equal ``system_metrics`` for ``choose_correlated(score, t)``.
    """
    masks, n = _counts(label, pymatching, correlated_matching)
    scores = np.asarray(score, dtype=float)
    if scores.shape != (n,):
        raise ValueError("score must have one value per shot")
    choose_correlated(scores, 0.0)  # validates: finite, 1D, within [0, 1]
    pm_errors = int(np.count_nonzero(masks["rescue"] | masks["both_wrong"]))

    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    last_of_tie = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    thresholds = s[last_of_tie]
    cm_calls = last_of_tie + 1
    rescues = np.cumsum(masks["rescue"][order])[last_of_tie]
    harms = np.cumsum(masks["harmful_switch"][order])[last_of_tie]

    if thresholds[-1] > 0.0:  # explicit all-CM point at threshold 0
        thresholds = np.r_[thresholds, 0.0]
        cm_calls = np.r_[cm_calls, n]
        rescues = np.r_[rescues, int(masks["rescue"].sum())]
        harms = np.r_[harms, int(masks["harmful_switch"].sum())]
    return _make_rows(model, thresholds, cm_calls, rescues, harms, pm_errors, n)


def reference_points(label, pymatching, correlated_matching):
    """Always-PM, always-CM and the two-decoder oracle as sweep-style rows."""
    masks, n = _counts(label, pymatching, correlated_matching)
    pm_errors = int(np.count_nonzero(masks["rescue"] | masks["both_wrong"]))
    n_rescue = int(masks["rescue"].sum())
    n_harm = int(masks["harmful_switch"].sum())
    rows = pd.concat([
        _make_rows(ALWAYS_PM, [np.nan], [0], [0], [0], pm_errors, n),
        _make_rows(ALWAYS_CM, [np.nan], [n], [n_rescue], [n_harm], pm_errors, n),
        _make_rows(ORACLE, [np.nan], [n_rescue], [n_rescue], [0], pm_errors, n),
    ], ignore_index=True)
    return rows.set_index("model", drop=False).rename_axis(None)


def select_operating_point(sweeps, references, *, budget=DEFAULT_BUDGET,
                           model_order=DECISION_ORDER):
    """Apply the shared selection rule; return ``(selected_row, candidates)``.

    ``sweeps`` maps model name -> ``threshold_sweep`` frame. Candidates are all
    sweep rows within the budget plus the always-PyMatching baseline. Sorting
    uses integer error and call counts, so ties are exact, not float-close.
    """
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must lie between 0 and 1")
    unknown = sorted(set(sweeps) - set(model_order))
    if unknown:
        raise ValueError(f"models missing from the tie order: {unknown}")
    frames = [references.loc[[ALWAYS_PM]].reset_index(drop=True)]
    frames += [sweeps[name] for name in sweeps]
    pool = pd.concat(frames, ignore_index=True)
    n = int(pool["n_shots"].iloc[0])
    if (pool["n_shots"] != n).any():
        raise ValueError("all candidates must use the same validation rows")
    candidates = pool[pool["cm_calls"] <= budget * n + 1e-9].copy()
    candidates["_order"] = candidates["model"].map({m: i for i, m in enumerate(model_order)})
    candidates["_neg_threshold"] = -candidates["threshold"].fillna(np.inf)
    candidates = candidates.sort_values(
        ["errors", "cm_calls", "_order", "_neg_threshold"], kind="mergesort"
    ).drop(columns=["_order", "_neg_threshold"]).reset_index(drop=True)
    return candidates.iloc[0], candidates


def operating_point_report(selected, references):
    """Task 3 reporting numbers for the selected point (all on validation)."""
    pm_row, cm_row, oracle_row = (references.loc[k] for k in (ALWAYS_PM, ALWAYS_CM, ORACLE))
    n = int(selected["n_shots"])
    gain = float(pm_row["logical_error_rate"] - selected["logical_error_rate"])
    return {
        "model": str(selected["model"]),
        "threshold": None if pd.isna(selected["threshold"]) else float(selected["threshold"]),
        "logical_error_rate": float(selected["logical_error_rate"]),
        "correlated_usage": float(selected["correlated_usage"]),
        "cm_calls_per_1000_shots": 1000.0 * float(selected["cm_calls"]) / n,
        "rescues_captured": int(selected["rescues_captured"]),
        "harmful_switches": int(selected["harmful_switches"]),
        "ler_improvement_over_always_pm": gain,
        "relative_ler_improvement_over_always_pm": gain / float(pm_row["logical_error_rate"]),
        # positive = the selected router is still worse than always using CM
        "ler_gap_to_always_cm": float(selected["logical_error_rate"] - cm_row["logical_error_rate"]),
        "ler_gap_to_oracle": float(selected["logical_error_rate"] - oracle_row["logical_error_rate"]),
        "improves_on_always_pm": bool(selected["errors"] < pm_row["errors"]),
        "n_validation_shots": n,
    }


def validation_summary(label, pymatching, correlated_matching, use_correlated):
    """The numbers Task 4 must reproduce after reloading the frozen router."""
    out = system_metrics(label, pymatching, correlated_matching, use_correlated)
    masks, n = _counts(label, pymatching, correlated_matching)
    out["validation_rows"] = n
    out["rescue_prevalence"] = float(np.mean(masks["rescue"]))
    return out


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def build_freeze_record(report, *, budget, model_files, dataset, dataset_revision,
                        source_commit, train_rows, validation_rows, sampling_seed,
                        feature_schema, model_settings, package_versions,
                        timing_mode, candidate_models, created_utc):
    """Machine-readable ``freeze.json`` content. Pure data; no files are written."""
    return _jsonable({
        "status": "frozen_before_test_access",
        "test_split_requested": False,
        "created_utc": created_utc,
        "selected_model": report["model"],
        "model_files": list(model_files),  # empty if always-PyMatching wins
        "threshold": report["threshold"],
        "threshold_rule": ">= (route to correlated matching when score >= threshold)",
        "cm_usage_budget": budget,
        "tie_rule": TIE_RULE,
        "candidate_models": list(candidate_models),
        "selected_validation_point": report,
        "dataset": dataset,
        "dataset_revision": dataset_revision,
        "source_commit": source_commit,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "sampling_seed": sampling_seed,
        "feature_schema": list(feature_schema),
        "model_settings": model_settings,
        "package_versions": package_versions,
        "timing_mode": timing_mode,
    })
