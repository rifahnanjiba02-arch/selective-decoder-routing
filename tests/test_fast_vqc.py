"""The lookup must exactly reproduce routing from the canonical shot features."""

from itertools import product

import numpy as np
import pandas as pd

from router.benchmark import pad_syndrome
from router.fast_vqc import ExactVQCLookup
from router.features import row_features
from router.models.qml import SELECTED_FEATURES


class FixedScoreModel:
    features = SELECTED_FEATURES

    def predict_proba(self, frame):
        return np.asarray(
            1 / (1 + np.exp(-(
                0.35 * frame["detection_event_count"]
                + 0.22 * frame["active_rounds"]
                - 0.18 * frame["maximum_round_activity"]
                + 0.4 * frame["event_density"]
                - 1.1
            ))), dtype=float,
        )


def test_exact_lookup_matches_canonical_features_and_scores():
    model = FixedScoreModel()
    threshold = 0.58
    for widths in ((2, 1, 3), (2, 0, 2)):
        lookup = ExactVQCLookup(model, threshold, widths, distance=3, rounds=2, basis="X")
        for bits in product((0, 1), repeat=sum(widths)):
            shot = np.asarray(bits, dtype=np.uint8)
            features = row_features(
                pad_syndrome(shot, widths, max(widths)), widths,
                len(widths), max(widths), 3, 2, "X",
            )
            expected = model.predict_proba(pd.DataFrame([features]))[0] >= threshold
            assert lookup.signature(shot) == (
                features["detection_event_count"], features["active_rounds"],
                features["maximum_round_activity"],
            )
            assert lookup(shot) == expected


def test_saved_lookup_reloads_without_model_and_checks_identity(tmp_path):
    widths = (2, 1, 3)
    lookup = ExactVQCLookup(FixedScoreModel(), 0.58, widths, 3, 2, "X")
    source_sha256 = "a" * 64
    path = tmp_path / "lookup.npz"
    lookup.save(path, source_sha256=source_sha256)
    loaded = ExactVQCLookup.load(
        path, source_sha256=source_sha256, threshold=0.58,
        round_widths=widths, distance=3, rounds=2, basis="X",
    )
    for bits in product((0, 1), repeat=sum(widths)):
        shot = np.asarray(bits, dtype=np.uint8)
        assert loaded(shot) == lookup(shot)
    assert loaded.entry_count == lookup.entry_count
    try:
        ExactVQCLookup.load(
            path, source_sha256="b" * 64, threshold=0.58,
            round_widths=widths, distance=3, rounds=2, basis="X",
        )
    except ValueError as exc:
        assert "source model" in str(exc)
    else:
        raise AssertionError("lookup accepted the wrong source model")
