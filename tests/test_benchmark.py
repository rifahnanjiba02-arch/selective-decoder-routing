"""Focused checks for src/router/benchmark.py (Week 3 Task 1). No network."""

import unittest

import numpy as np

from router.benchmark import (
    PATHS,
    alignment_verdict,
    break_even_estimate_us,
    check_routed_predictions,
    compare_predictions,
    environment_info,
    make_router,
    match_shots,
    pad_syndrome,
    predict_paths,
    raw_shot_featurizer,
    summarize_timings,
    time_paths,
    unpad_syndrome,
)
from router.features import row_features

try:
    import pymatching
    import stim
except ImportError:  # the real-decoder test is skipped without them
    pymatching = None
    stim = None

# 3 time steps, width 4, real widths 2, 3, 1 -> 6 detectors
WIDTHS = [2, 3, 1]
PADDED = [1, 0, 7, 7,  1, 1, 0, 7,  1, 7, 7, 7]  # 7 marks padding slots
EVENTS = [1, 0, 1, 1, 0, 1]


class FormatTests(unittest.TestCase):
    def test_unpad_takes_only_real_positions(self):
        padded = [1, 0, 0, 0,  1, 1, 0, 0,  1, 0, 0, 0]
        self.assertEqual(unpad_syndrome(padded, WIDTHS, 3, 4).tolist(), [1, 0, 1, 1, 0, 1])

    def test_pad_unpad_round_trip(self):
        flat = pad_syndrome(EVENTS, WIDTHS, 4)
        self.assertEqual(flat.tolist(), [1, 0, 0, 0,  1, 1, 0, 0,  1, 0, 0, 0])
        self.assertEqual(unpad_syndrome(flat, WIDTHS, 3, 4).tolist(), EVENTS)

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            pad_syndrome([1, 0, 1], WIDTHS, 4)  # needs 6 events
        with self.assertRaises(ValueError):
            pad_syndrome(EVENTS, [2, 3, 5], 4)  # width above max
        with self.assertRaises(ValueError):
            unpad_syndrome([0] * 11, WIDTHS, 3, 4)

    def test_featurizer_matches_week2_extractor(self):
        featurize = raw_shot_featurizer(WIDTHS, 4, 3, 2, "X")
        padded = pad_syndrome(EVENTS, WIDTHS, 4)
        expected = row_features(padded, WIDTHS, 3, 4, 3, 2, "X")
        self.assertEqual(featurize(np.array(EVENTS)), expected)
        self.assertEqual(expected["detection_event_count"], 4)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        # archive: 5 shots, 3 detectors. Shot 0 and 3 share the same events.
        self.archive = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 1]])
        self.actual = np.array([0, 1, 0, 0, 1])
        self.pm = np.array([0, 1, 1, 0, 1])
        self.cm = np.array([0, 0, 0, 0, 1])

    def test_counts_unique_ambiguous_and_unmatched(self):
        hf = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 1]])
        report = match_shots(hf, self.archive)
        self.assertEqual(report["matched_rows"], 2)
        self.assertEqual(report["unique_candidate_rows"], 1)
        self.assertEqual(report["ambiguous_rows"], 1)
        self.assertEqual(report["unmatched_rows"], 1)
        self.assertEqual(alignment_verdict(report), "partial")

    def test_conflicts_in_label_and_predictions(self):
        hf = np.array([[1, 0, 0], [0, 1, 1], [1, 1, 1]])
        report = match_shots(
            hf, self.archive,
            hf_label=np.array([1, 0, 0]), archive_actual=self.actual,
            hf_pm=np.array([1, 1, 1]), archive_pm=self.pm,
            hf_cm=np.array([0, 0, 1]), archive_cm=self.cm,
        )
        self.assertEqual(report["matched_rows"], 3)
        self.assertEqual(report["label_conflict_rows"], 1)  # row 2: label 0 vs 1
        self.assertEqual(report["pm_conflict_rows"], 0)
        self.assertEqual(report["cm_conflict_rows"], 0)
        self.assertEqual(alignment_verdict(report), "events_only")

    def test_ambiguous_candidates_that_disagree_count_as_conflict(self):
        archive_actual = np.array([0, 1, 0, 1, 1])  # shots 0 and 3 differ
        report = match_shots(np.array([[0, 0, 0]]), self.archive,
                             hf_label=np.array([0]), archive_actual=archive_actual)
        self.assertEqual(report["ambiguous_rows"], 1)
        self.assertEqual(report["label_conflict_rows"], 1)

    def test_fully_aligned_and_not_aligned(self):
        report = match_shots(self.archive[1:3], self.archive,
                             hf_label=self.actual[1:3], archive_actual=self.actual)
        self.assertEqual(alignment_verdict(report), "aligned")
        none = match_shots(np.array([[1, 1, 0]]), self.archive)
        self.assertEqual(alignment_verdict(none), "not_aligned")

    def test_detector_count_mismatch_and_half_given_arrays_raise(self):
        with self.assertRaises(ValueError):
            match_shots(np.zeros((1, 2)), self.archive)
        with self.assertRaises(ValueError):
            match_shots(self.archive, self.archive, hf_label=self.actual)

    def test_compare_predictions_counts_and_ler(self):
        out = compare_predictions(
            label=[0, 0, 1, 1], stored_pm=[0, 1, 1, 1], stored_cm=[0, 0, 0, 1],
            new_pm=[0, 1, 1, 0], new_cm=[0, 0, 0, 1])
        self.assertEqual(out["pm_mismatch_shots"], 1)
        self.assertEqual(out["cm_mismatch_shots"], 0)
        self.assertEqual(out["stored_pm_ler"], 0.25)
        self.assertEqual(out["recomputed_pm_ler"], 0.5)
        self.assertEqual(out["stored_cm_ler"], 0.25)


# Fake decoders: PM predicts parity, CM predicts "any event". They record calls.
class FakeDecoders:
    def __init__(self):
        self.calls = {"pm": 0, "cm": 0}

    def pm(self, shot):
        self.calls["pm"] += 1
        return [int(np.sum(shot)) % 2]

    def cm(self, shot):
        self.calls["cm"] += 1
        return [int(np.sum(shot) > 0)]


def sum_router(threshold_events):
    # score = events / 10, so "use CM" when events >= threshold_events
    return make_router(lambda s: float(np.sum(s)), lambda x: x / 10, threshold_events / 10)


class RoutingAndTimingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.shots = rng.integers(0, 2, size=(40, 6)).astype(np.uint8)

    def test_threshold_is_inclusive_and_validated(self):
        router = make_router(lambda s: s, lambda x: 0.5, 0.5)
        self.assertTrue(router(None))
        with self.assertRaises(ValueError):
            make_router(lambda s: s, lambda x: 0.5, 1.5)

    def test_routed_predictions_match_direct_decoding(self):
        d = FakeDecoders()
        out = check_routed_predictions(self.shots, d.pm, d.cm, sum_router(3))
        self.assertEqual(out["routed_mismatch_shots"], 0)
        self.assertEqual(out["routed_to_cm"] + out["routed_to_pm"], 40)
        self.assertEqual(out["routed_to_cm"], int((self.shots.sum(axis=1) >= 3).sum()))

    def test_predict_paths_selects_cm_only_where_routed(self):
        d = FakeDecoders()
        out = predict_paths(self.shots, d.pm, d.cm, sum_router(3))
        expected = np.where(out["use_cm"], out["cm"], out["pm"])
        self.assertEqual(out["routed"].tolist(), expected.tolist())

    def test_check_catches_unstable_decoder(self):
        state = {"n": 0}

        def flaky(shot):
            state["n"] += 1
            return [state["n"] % 2]

        d = FakeDecoders()
        out = check_routed_predictions(self.shots, d.pm, flaky, sum_router(0))
        self.assertGreater(out["routed_mismatch_shots"], 0)

    def test_every_repetition_has_all_paths_and_order_rotates(self):
        d = FakeDecoders()
        router = sum_router(3)
        records = time_paths(self.shots, d.pm, d.cm, router, repeats=6, warmup=10, passes=2)
        self.assertEqual(len(records), 18)
        # every repetition has all three paths, each timed over the same shot count
        for r in range(1, 7):
            rep = [x for x in records if x["repetition"] == r]
            self.assertEqual(sorted(x["path"] for x in rep), sorted(PATHS))
            self.assertTrue(all(x["shots"] == 40 and x["passes"] == 2 for x in rep))
        # across 6 repetitions each path occupies each position twice
        for path in PATHS:
            positions = sorted(x["order_position"] for x in records if x["path"] == path)
            self.assertEqual(positions, [1, 1, 2, 2, 3, 3])
        self.assertEqual({x["cm_usage"] for x in records if x["path"] == "always_pm"}, {0.0})
        self.assertEqual({x["cm_usage"] for x in records if x["path"] == "always_cm"}, {1.0})

    def test_call_counts_include_warmup_and_every_pass(self):
        d = FakeDecoders()
        router = sum_router(3)
        usage = float(np.mean([router(s) for s in self.shots]))
        used_cm = int((self.shots.sum(axis=1) >= 3).sum())
        time_paths(self.shots, d.pm, d.cm, router, repeats=6, warmup=10, passes=2)
        # always_pm: warm 10 + 6 reps * 40 * 2 ; always_cm same ; routed splits shots
        warm = self.shots[:10]
        warm_cm = int((warm.sum(axis=1) >= 3).sum())
        total_pm = 10 + 6 * 80 + (10 - warm_cm) + 6 * 2 * (40 - used_cm)
        total_cm = 10 + 6 * 80 + warm_cm + 6 * 2 * used_cm
        self.assertEqual(d.calls["pm"], total_pm)
        self.assertEqual(d.calls["cm"], total_cm)
        self.assertGreater(usage, 0)

    def test_invalid_timing_arguments(self):
        d = FakeDecoders()
        with self.assertRaises(ValueError):
            time_paths(self.shots[:0], d.pm, d.cm, sum_router(3))
        with self.assertRaises(ValueError):
            time_paths(self.shots, d.pm, d.cm, sum_router(3), repeats=0)

    def test_summary_saving_formula_hand_checked(self):
        records = []
        times = {1: (10.0, 20.0, 15.0), 2: (10.0, 20.0, 18.0), 3: (10.0, 20.0, 12.0)}
        for rep, (pm, cm, routed) in times.items():
            for path, value in zip(PATHS, (pm, cm, routed)):
                records.append({"repetition": rep, "path": path, "us_per_shot": value})
        s = summarize_timings(records)
        self.assertEqual(s["routed"]["median_us"], 15.0)
        self.assertEqual(s["always_cm"]["median_us"], 20.0)
        self.assertEqual(s["saving_vs_cm_percent"], 25.0)
        self.assertEqual(s["saving_vs_cm_percent_by_repetition"], [25.0, 10.0, 40.0])
        self.assertEqual(s["saving_vs_cm_percent_range"], [10.0, 40.0])
        slower = [dict(r, us_per_shot=25.0) if r["path"] == "routed" else r for r in records]
        self.assertLess(summarize_timings(slower)["saving_vs_cm_percent"], 0)

    def test_break_even_estimate(self):
        self.assertAlmostEqual(break_even_estimate_us(0.441, 155.0, 5.0), 0.559 * 150.0)
        self.assertEqual(break_even_estimate_us(1.0, 155.0, 5.0), 0.0)
        with self.assertRaises(ValueError):
            break_even_estimate_us(1.2, 1.0, 1.0)

    def test_environment_info_has_required_fields(self):
        info = environment_info()
        for key in ("python", "numpy", "platform", "cpu_model", "pymatching", "stim"):
            self.assertIn(key, info)


@unittest.skipIf(pymatching is None, "pymatching/stim not installed")
class RealDecoderTests(unittest.TestCase):
    def test_pymatching_wrappers_match_batch_decoding_and_routed_check(self):
        from router.benchmark import pymatching_decoders

        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_x", distance=3, rounds=3,
            after_clifford_depolarization=0.01, before_measure_flip_probability=0.01,
            after_reset_flip_probability=0.01, before_round_data_depolarization=0.01)
        dem = circuit.detector_error_model(decompose_errors=True)
        events, _ = circuit.compile_detector_sampler(seed=1).sample(300, separate_observables=True)
        shots = events.astype(np.uint8)

        built = pymatching_decoders(dem)
        self.assertEqual(set(built["build_seconds"]), {"pm", "cm"})
        pm = pymatching.Matching.from_detector_error_model(dem, enable_correlations=False)
        cm = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        direct_pm = np.asarray(pm.decode_batch(shots)).reshape(300)
        direct_cm = np.asarray(cm.decode_batch(shots, enable_correlations=True)).reshape(300)

        router = make_router(lambda s: float(np.sum(s)), lambda x: x / 20, 0.15)
        out = predict_paths(shots, built["decode_pm"], built["decode_cm"], router)
        self.assertEqual(out["pm"].tolist(), direct_pm.tolist())
        self.assertEqual(out["cm"].tolist(), direct_cm.tolist())
        check = check_routed_predictions(shots, built["decode_pm"], built["decode_cm"], router)
        self.assertEqual(check["routed_mismatch_shots"], 0)
        records = time_paths(shots[:100], built["decode_pm"], built["decode_cm"],
                             router, repeats=6, warmup=10)
        self.assertEqual(len(records), 18)


if __name__ == "__main__":
    unittest.main()
