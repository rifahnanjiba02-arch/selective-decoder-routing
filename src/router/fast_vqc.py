"""Exact decision lookup for a frozen VQC on one fixed experiment.

The VQC's seven inputs reduce to three varying integer summaries when the
experiment's distance, rounds, basis and detector widths are fixed. Enumerate
every reachable summary before timing, score it with the frozen model, and use
the resulting table for online per-shot routing. No test rows or labels are
needed to build the table.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .models.qml import SELECTED_FEATURES


def reachable_summaries(round_widths):
    """All (event count, active rounds, maximum round activity) triples."""
    widths = tuple(int(w) for w in round_widths)
    if not widths or any(w < 0 for w in widths):
        raise ValueError("round_widths must be a nonempty sequence of nonnegative integers")
    states = {(0, 0, 0)}
    for width in widths:
        states = {
            (total + count, active + (count > 0), max(largest, count))
            for total, active, largest in states
            for count in range(width + 1)
        }
        if len(states) > 250_000:
            raise ValueError("lookup would exceed 250,000 reachable summaries")
    return sorted(states)


class ExactVQCLookup:
    """Route raw shots with the same decisions as a frozen VQC and threshold."""

    def __init__(self, model, threshold, round_widths, distance, rounds, basis):
        if tuple(model.features) != SELECTED_FEATURES:
            raise ValueError("lookup requires the predeclared seven VQC features")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must lie between zero and one")
        widths = np.asarray(round_widths, dtype=np.int64)
        if widths.ndim != 1 or len(widths) != int(rounds) + 1 or (widths < 0).any():
            raise ValueError("invalid round_widths for this experiment")
        self.offsets = np.r_[0, np.cumsum(widths)]
        self.all_positive = bool((widths > 0).all())
        self.shot_size = int(self.offsets[-1])
        self.threshold = float(threshold)
        self.distance = int(distance)
        self.rounds = int(rounds)
        self.basis = str(basis)

        started = time.perf_counter()
        states = reachable_summaries(widths)
        counts = np.asarray([s[0] for s in states], dtype=np.int64)
        frame = pd.DataFrame({
            "detection_event_count": counts,
            "event_density": counts / self.shot_size if self.shot_size else np.zeros(len(states)),
            "active_rounds": [s[1] for s in states],
            "maximum_round_activity": [s[2] for s in states],
            "distance": int(distance),
            "rounds": int(rounds),
            "basis": str(basis),
        })
        scores = np.asarray(model.predict_proba(frame), dtype=float)
        if scores.shape != (len(states),):
            raise ValueError("model returned the wrong number of scores")
        table = np.full(
            (self.shot_size + 1, len(widths) + 1, int(widths.max()) + 1),
            -1, dtype=np.int8,
        )
        for key, selected in zip(states, scores >= threshold):
            table[key] = int(selected)
        self.table = table
        self.entry_count = len(states)
        self.build_seconds = time.perf_counter() - started

    def save(self, path, *, source_sha256):
        """Save the frozen decisions and the identity of their source model."""
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("lookup path must end in .npz")
        if len(source_sha256) != 64 or any(c not in "0123456789abcdef" for c in source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 hex digest")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            version=np.int64(1),
            table=self.table,
            round_widths=np.diff(self.offsets),
            threshold=np.float64(self.threshold),
            distance=np.int64(self.distance),
            rounds=np.int64(self.rounds),
            basis=np.str_(self.basis),
            entry_count=np.int64(self.entry_count),
            source_sha256=np.str_(source_sha256),
        )

    @classmethod
    def load(cls, path, *, source_sha256, threshold, round_widths, distance, rounds, basis):
        """Load a table only when its model and experiment metadata match."""
        started = time.perf_counter()
        widths = np.asarray(round_widths, dtype=np.int64)
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["version"]) != 1:
                raise ValueError("unsupported lookup format")
            if str(saved["source_sha256"]) != source_sha256:
                raise ValueError("lookup source model does not match")
            if not np.array_equal(saved["round_widths"], widths):
                raise ValueError("lookup round widths do not match")
            if (float(saved["threshold"]) != float(threshold)
                    or int(saved["distance"]) != int(distance)
                    or int(saved["rounds"]) != int(rounds)
                    or str(saved["basis"]) != str(basis)):
                raise ValueError("lookup threshold or experiment does not match")
            table = saved["table"]
            entry_count = int(saved["entry_count"])
        if widths.ndim != 1 or not len(widths) or (widths < 0).any():
            raise ValueError("invalid lookup round widths")
        if len(widths) != int(rounds) + 1:
            raise ValueError("lookup rounds do not match round widths")
        expected_shape = (int(widths.sum()) + 1, len(widths) + 1, int(widths.max()) + 1)
        if table.dtype != np.int8 or table.shape != expected_shape or not np.isin(table, (-1, 0, 1)).all():
            raise ValueError("invalid lookup decision table")
        if int(np.count_nonzero(table >= 0)) != entry_count:
            raise ValueError("lookup entry count does not match table")
        self = cls.__new__(cls)
        self.offsets = np.r_[0, np.cumsum(widths)]
        self.all_positive = bool((widths > 0).all())
        self.shot_size = int(self.offsets[-1])
        self.threshold = float(threshold)
        self.distance = int(distance)
        self.rounds = int(rounds)
        self.basis = str(basis)
        self.table = table
        self.entry_count = entry_count
        self.build_seconds = 0.0
        self.load_seconds = time.perf_counter() - started
        return self

    def signature(self, shot):
        """Compute exactly the VQC's three varying features from raw events."""
        if len(shot) != self.shot_size:
            raise ValueError("shot has the wrong detector count")
        if self.all_positive:
            per_round = np.add.reduceat(shot, self.offsets[:-1])
        else:
            prefix = np.empty(self.shot_size + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(shot, dtype=np.int64, out=prefix[1:])
            per_round = prefix[self.offsets[1:]] - prefix[self.offsets[:-1]]
        return (int(per_round.sum()), int(np.count_nonzero(per_round)), int(per_round.max()))

    def __call__(self, shot):
        selected = int(self.table[self.signature(shot)])
        if selected < 0:
            raise ValueError("shot summary was not present in the complete lookup")
        return bool(selected)
