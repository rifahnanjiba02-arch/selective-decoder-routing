"""Focused checks for frozen Task 4 accounting; no dataset or network."""

import numpy as np
import pandas as pd
import pytest

from router.final import (
    fixed_threshold_curve, frozen_prediction, paired_ler_difference,
    stored_comparison, subgroup_comparison, validation_threshold_grid,
)


def sample():
    label = np.array([0, 0, 0, 0, 1, 1])
    pm = np.array([0, 1, 0, 1, 1, 0])
    cm = np.array([0, 0, 1, 1, 0, 1])
    decision = np.array([0, 1, 0, 0, 0, 1], dtype=bool)
    return label, pm, cm, decision


def test_stored_methods_share_rows_and_oracle_is_rescue_only():
    y, pm, cm, decision = sample()
    table = stored_comparison(y, pm, cm, decision)
    assert set(table.index) == {
        "always_pymatching", "always_correlated_matching",
        "frozen_router", "two_decoder_oracle",
    }
    assert (table["shots"] == len(y)).all()
    assert table.loc["always_pymatching", "errors"] == 3
    assert table.loc["always_correlated_matching", "errors"] == 3
    assert table.loc["frozen_router", "errors"] == 1
    assert table.loc["two_decoder_oracle", "errors"] == 1
    assert table.loc["frozen_router", "rescues_captured"] == 2
    assert table.loc["frozen_router", "harmful_switches"] == 0
    assert np.array_equal(frozen_prediction(pm, cm, decision), [0, 0, 0, 1, 1, 1])


def test_paired_difference_counts_discordant_shots():
    y = np.zeros(4, dtype=int)
    a = np.array([0, 1, 1, 0])
    b = np.array([0, 0, 1, 1])
    result = paired_ler_difference(y, a, b)
    assert result["difference_a_minus_b"] == 0
    assert result["a_wrong_b_correct"] == 1
    assert result["a_correct_b_wrong"] == 1
    assert result["ci_low"] < 0 < result["ci_high"]
    assert paired_ler_difference(y, a, a)["ci_low"] == 0


def test_curve_uses_only_supplied_thresholds_and_subgroups_sum_to_total():
    y, pm, cm, decision = sample()
    score = np.array([.1, .9, .2, .3, .4, .8])
    thresholds = [.7, .5]
    curve = fixed_threshold_curve(y, pm, cm, score, thresholds)
    assert curve["threshold"].tolist() == thresholds
    assert curve["correlated_usage"].tolist() == [2 / 6, 2 / 6]
    frame = pd.DataFrame({"basis": ["X", "X", "Z", "Z", "X", "Z"],
                          "distance": [3, 3, 3, 3, 5, 5],
                          "rounds": [5, 5, 5, 5, 25, 25]})
    groups = subgroup_comparison(frame, y, pm, cm, decision)
    for column in ("basis", "distance", "rounds"):
        routed = groups[(groups["group_by"] == column) &
                        (groups["method"] == "frozen_router")]
        assert routed["shots"].sum() == len(y)
        assert routed["errors"].sum() == 1


def test_validation_threshold_grid_groups_ties_and_rejects_bad_input():
    assert validation_threshold_grid([.9, .9, .4, .2, .1],
                                     usage_targets=(.2, .4, .6)) == [.9, .4]
    with pytest.raises(ValueError):
        validation_threshold_grid([.2, 1.2])
    with pytest.raises(ValueError):
        fixed_threshold_curve(*sample()[:3], [.2] * 6, [float("nan")])
