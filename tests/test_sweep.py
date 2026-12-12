import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from router.decoders import summarize_outcomes
from router.evaluate import (
    ALWAYS_CM, ALWAYS_PM, ORACLE, SWEEP_COLUMNS, build_freeze_record,
    operating_point_report, reference_points, select_operating_point,
    system_metrics, threshold_sweep, validation_summary,
)
from router.routing import choose_correlated


def _toy(n=600, seed=0, decimals=2):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    pm = np.where(rng.random(n) < 0.28, 1 - label, label)
    cm = np.where(rng.random(n) < 0.26, 1 - label, label)
    score = np.round(rng.random(n), decimals)  # rounding creates tied scores
    return label, pm, cm, score


def _row(model, threshold, errors, calls, n=100):
    return {
        "model": model, "threshold": threshold, "correlated_usage": calls / n,
        "cm_calls": calls, "logical_error_rate": errors / n, "errors": errors,
        "rescues_captured": 0, "harmful_switches": 0, "n_shots": n,
    }


def _frame(*rows):
    return pd.DataFrame(list(rows), columns=list(SWEEP_COLUMNS))


class SweepTests(unittest.TestCase):
    def test_every_row_matches_system_metrics_including_ties(self):
        label, pm, cm, score = _toy()
        sweep = threshold_sweep(label, pm, cm, score, model="toy")
        self.assertEqual(list(sweep.columns), list(SWEEP_COLUMNS))
        for _, row in sweep.iterrows():
            decision = choose_correlated(score, row["threshold"])
            expected = system_metrics(label, pm, cm, decision)
            self.assertAlmostEqual(row["logical_error_rate"], expected["logical_error_rate"])
            self.assertAlmostEqual(row["correlated_usage"], expected["correlated_usage"])
            self.assertEqual(row["rescues_captured"], expected["rescues_captured"])
            self.assertEqual(row["harmful_switches"], expected["harmful_switches"])
            self.assertEqual(row["cm_calls"], int(decision.sum()))

    def test_thresholds_are_distinct_scores_plus_zero_ordered_by_usage(self):
        label, pm, cm, score = _toy()
        sweep = threshold_sweep(label, pm, cm, score, model="toy")
        expected = set(np.unique(score)) | {0.0}
        self.assertEqual(set(sweep["threshold"]), expected)
        self.assertEqual(sweep["threshold"].is_unique, True)
        self.assertTrue(sweep["threshold"].is_monotonic_decreasing)
        self.assertTrue(sweep["cm_calls"].is_monotonic_increasing)
        self.assertEqual(sweep.iloc[-1]["threshold"], 0.0)
        self.assertEqual(sweep.iloc[-1]["correlated_usage"], 1.0)

    def test_threshold_zero_not_duplicated_when_a_score_is_zero(self):
        label = np.array([0, 1, 0, 1])
        pm = np.array([1, 1, 0, 0])
        cm = np.array([0, 1, 0, 1])
        sweep = threshold_sweep(label, pm, cm, [0.0, 0.4, 0.4, 0.9], model="toy")
        self.assertEqual(sweep["threshold"].tolist(), [0.9, 0.4, 0.0])
        self.assertEqual(sweep["cm_calls"].tolist(), [1, 3, 4])

    def test_constant_scores_give_only_all_cm(self):
        label, pm, cm, _ = _toy(50)
        sweep = threshold_sweep(label, pm, cm, np.full(50, 0.09), model="dummy")
        self.assertEqual(sweep["cm_calls"].tolist(), [50, 50])  # t=0.09 and t=0

    def test_bad_scores_rejected(self):
        label, pm, cm, score = _toy(20)
        with self.assertRaises(ValueError):
            threshold_sweep(label, pm, cm, score[:-1], model="x")
        with self.assertRaises(ValueError):
            threshold_sweep(label, pm, cm, score + 1.0, model="x")

    def test_reference_points_match_outcome_summary(self):
        label, pm, cm, _ = _toy()
        refs = reference_points(label, pm, cm)
        s = summarize_outcomes(label, pm, cm)
        self.assertAlmostEqual(refs.loc[ALWAYS_PM, "logical_error_rate"], s["pymatching_ler"])
        self.assertAlmostEqual(refs.loc[ALWAYS_CM, "logical_error_rate"], s["correlated_matching_ler"])
        self.assertAlmostEqual(refs.loc[ORACLE, "logical_error_rate"], s["oracle_ler"])
        self.assertAlmostEqual(refs.loc[ORACLE, "correlated_usage"], s["rescue_opportunity"])
        self.assertEqual(refs.loc[ALWAYS_PM, "cm_calls"], 0)


class SelectionRuleTests(unittest.TestCase):
    def setUp(self):
        label, pm, cm, _ = _toy(100, seed=3)
        self.refs = reference_points(label, pm, cm)

    def test_lowest_ler_within_budget_wins_and_budget_is_enforced(self):
        sweeps = {
            "logistic_regression": _frame(_row("logistic_regression", 0.6, 20, 30),
                                          _row("logistic_regression", 0.3, 18, 50)),
            "xgboost": _frame(_row("xgboost", 0.2, 10, 51)),  # better but over budget
        }
        best, _ = select_operating_point(sweeps, self.refs, budget=0.5)
        self.assertEqual((best["model"], best["errors"], best["cm_calls"]), ("logistic_regression", 18, 50))

    def test_budget_boundary_is_inclusive(self):
        sweeps = {"xgboost": _frame(_row("xgboost", 0.2, 5, 50))}
        best, cand = select_operating_point(sweeps, self.refs, budget=0.5)
        self.assertEqual(best["model"], "xgboost")
        sweeps = {"xgboost": _frame(_row("xgboost", 0.2, 5, 51))}
        best, _ = select_operating_point(sweeps, self.refs, budget=0.5)
        self.assertEqual(best["model"], ALWAYS_PM)

    def test_tie_breaks_usage_then_model_order_then_higher_threshold(self):
        # same LER everywhere; lower usage wins first
        sweeps = {
            "xgboost": _frame(_row("xgboost", 0.5, 10, 20)),
            "logistic_regression": _frame(_row("logistic_regression", 0.5, 10, 30)),
        }
        best, _ = select_operating_point(sweeps, self.refs)
        self.assertEqual(best["model"], "xgboost")
        # same LER and usage; model order wins (LR before RF before XGB before dummy before VQC)
        sweeps = {
            "vqc": _frame(_row("vqc", 0.5, 10, 20)),
            "dummy": _frame(_row("dummy", 0.5, 10, 20)),
            "random_forest": _frame(_row("random_forest", 0.5, 10, 20)),
        }
        best, _ = select_operating_point(sweeps, self.refs)
        self.assertEqual(best["model"], "random_forest")
        sweeps = {"vqc": _frame(_row("vqc", 0.5, 10, 20)), "dummy": _frame(_row("dummy", 0.5, 10, 20))}
        self.assertEqual(select_operating_point(sweeps, self.refs)[0]["model"], "dummy")
        # same model, LER and usage; higher threshold wins
        sweeps = {"xgboost": _frame(_row("xgboost", 0.4, 10, 20), _row("xgboost", 0.7, 10, 20))}
        best, _ = select_operating_point(sweeps, self.refs)
        self.assertEqual(best["threshold"], 0.7)

    def test_always_pm_wins_when_no_candidate_improves(self):
        pm_errors = int(self.refs.loc[ALWAYS_PM, "errors"])
        sweeps = {"logistic_regression": _frame(_row("logistic_regression", 0.5, pm_errors, 10),
                                                _row("logistic_regression", 0.2, pm_errors + 3, 40))}
        best, _ = select_operating_point(sweeps, self.refs)
        self.assertEqual(best["model"], ALWAYS_PM)
        report = operating_point_report(best, self.refs)
        self.assertFalse(report["improves_on_always_pm"])
        self.assertIsNone(report["threshold"])
        self.assertEqual(report["ler_improvement_over_always_pm"], 0.0)

    def test_unknown_model_name_rejected(self):
        with self.assertRaises(ValueError):
            select_operating_point({"lr7": _frame(_row("lr7", 0.5, 1, 1))}, self.refs)

    def test_end_to_end_report_and_freeze_record_are_json_safe(self):
        label, pm, cm, score = _toy(800, seed=5, decimals=3)
        refs = reference_points(label, pm, cm)
        sweeps = {"logistic_regression": threshold_sweep(label, pm, cm, score, model="logistic_regression")}
        best, cand = select_operating_point(sweeps, refs)
        self.assertTrue((cand["correlated_usage"] <= 0.5).all())
        self.assertEqual(best["errors"], cand["errors"].min())
        report = operating_point_report(best, refs)
        self.assertAlmostEqual(report["cm_calls_per_1000_shots"], 1000 * best["correlated_usage"])
        self.assertAlmostEqual(
            report["ler_gap_to_always_cm"],
            best["logical_error_rate"] - refs.loc[ALWAYS_CM, "logical_error_rate"])
        record = build_freeze_record(
            report, budget=0.5, model_files=["m.joblib"], dataset="d", dataset_revision="r",
            source_commit="c", train_rows=10, validation_rows=800, sampling_seed=42,
            feature_schema=["a"], model_settings={"k": np.int64(3)}, package_versions={"numpy": "x"},
            timing_mode="sequential_per_shot", candidate_models=["logistic_regression"],
            created_utc="2026-01-01T00:00:00Z")
        round_trip = json.loads(json.dumps(record))
        self.assertEqual(round_trip["threshold"], report["threshold"])  # exact float round trip
        self.assertFalse(round_trip["test_split_requested"])
        summary = validation_summary(label, pm, cm, choose_correlated(score, report["threshold"]))
        self.assertEqual(summary["validation_rows"], 800)
        self.assertEqual(summary["harmful_switches"], report["harmful_switches"])


class PlotTests(unittest.TestCase):
    def test_plot_writes_png(self):
        import matplotlib
        matplotlib.use("Agg")
        from router.plots import plot_ler_vs_usage
        label, pm, cm, score = _toy(400, seed=7, decimals=3)
        refs = reference_points(label, pm, cm)
        sweeps = {"logistic_regression": threshold_sweep(label, pm, cm, score, model="logistic_regression")}
        best, _ = select_operating_point(sweeps, refs)
        for zoom in (False, True):
            fig = plot_ler_vs_usage(sweeps, refs, selected=best, zoom=zoom)
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "f.png")
                fig.savefig(path, dpi=60)
                self.assertGreater(os.path.getsize(path), 1000)


if __name__ == "__main__":
    unittest.main()
