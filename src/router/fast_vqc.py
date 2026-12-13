"""Exact decision lookup for a frozen VQC on one fixed experiment.

The VQC's seven inputs reduce to three varying integer summaries when the
experiment's distance, rounds, basis and detector widths are fixed. Enumerate
every reachable summary before timing, score it with the frozen model, and use
the resulting table for online per-shot routing. No test rows or labels are
needed to build the table.
"""

from __future__ import annotations

import time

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
