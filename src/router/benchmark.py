"""Week 3 Task 1: same-shot decoder timing harness and shot alignment checks.

Two jobs live here.

1. Alignment: check whether dataset rows (padded syndromes on Hugging Face) can
   be matched to detector events in the Google archive that the decoders run on,
   and how often recomputed predictions differ from the stored ones.
2. Timing: time always-PM, always-CM and routed decoding on the SAME ordered raw
   shots. The routed path includes feature extraction, model inference, the
   threshold decision and the selected decoder. Decoder graphs, data loading and
   feature setup happen before any timer starts.

Decoders are plain callables decode(shot) -> prediction, so the harness does not
depend on pymatching (see pymatching_decoders for the real ones). A router is a
callable router(shot) -> bool, True meaning "use correlated matching".

Nothing in here uses true labels to route. Labels only appear in the alignment
and comparison helpers, which are evaluation-only.
"""

import gc
import itertools
import os
import platform
import sys
import time

import numpy as np

from .features import row_features

PATHS = ("always_pm", "always_cm", "routed")


# ---------------------------------------------------------------- shot format

def unpad_syndrome(syndrome, round_widths, time_steps, width):
    """Dataset row -> 1-D uint8 vector of the real detector positions.

    Takes the first round_widths[t] positions of each time step and joins them,
    which is the detector-event order the archive decoders expect (to be
    confirmed by the alignment check, not assumed).
    """
    syn = np.asarray(syndrome)
    widths = np.asarray(round_widths)
    if syn.ndim != 1 or widths.ndim != 1:
        raise ValueError("syndrome and round_widths must be 1-D")
    if syn.size != time_steps * width or widths.size != time_steps:
        raise ValueError("syndrome/round_widths do not match time_steps and width")
    if (widths < 0).any() or (widths > width).any():
        raise ValueError("each round width must be between 0 and width")
    grid = syn.reshape(time_steps, width)
    return np.concatenate([grid[t, : widths[t]] for t in range(time_steps)]).astype(
        np.uint8
    )


def pad_syndrome(events, round_widths, width):
    """Raw detector events -> flat padded syndrome (inverse of unpad_syndrome)."""
    ev = np.asarray(events)
    widths = np.asarray(round_widths)
    if ev.ndim != 1 or widths.ndim != 1:
        raise ValueError("events and round_widths must be 1-D")
    if ev.size != int(widths.sum()):
        raise ValueError(
            f"{ev.size} detector events but round_widths sum to {int(widths.sum())}"
        )
    if (widths < 0).any() or (widths > width).any():
        raise ValueError("each round width must be between 0 and width")
    grid = np.zeros((widths.size, width), dtype=np.uint8)
    start = 0
    for t, w in enumerate(widths):
        grid[t, :w] = ev[start : start + w]
        start += w
    return grid.reshape(-1)


def raw_shot_featurizer(round_widths, width, distance, rounds, basis):
    """Build featurize(events) -> feature dict for raw shots of one experiment.

    round_widths, width, distance, rounds and basis are fixed per experiment, so
    they are set once here, outside any timer. Per shot the work is padding the
    events back to the dataset layout and calling the Week 2 extractor, which is
    counted as router overhead when timed.
    """
    rw = np.asarray(round_widths)
    steps = int(rw.size)

    def featurize(events):
        return row_features(
            pad_syndrome(events, rw, width), rw, steps, width, distance, rounds, basis
        )

    return featurize


def make_router(featurize, score_fn, threshold):
    """router(shot) -> True if the rescue score is >= threshold (use CM).

    featurize(shot) builds whatever score_fn takes; score_fn returns one score.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie between 0 and 1")

    def router(shot):
        return bool(np.ravel(score_fn(featurize(shot)))[0] >= threshold)

    return router


# ------------------------------------------------------------------ alignment

def _packed_keys(events):
    ev = np.asarray(events, dtype=np.uint8)
    if ev.ndim != 2:
        raise ValueError("events must be a 2-D (shots, detectors) array")
    return [row.tobytes() for row in np.packbits(ev, axis=1)]


def match_shots(
    hf_events,
    archive_events,
    hf_label=None,
    archive_actual=None,
    hf_pm=None,
    archive_pm=None,
    hf_cm=None,
    archive_cm=None,
):
    """Match dataset rows to archive shots by their detector-event vector.

    Both event arrays are (shots, detectors). Detector patterns repeat (the
    all-zero shot is common), so a match is a set of archive candidates, not one
    shot. For each dataset row we look at all candidates with the same events
    and check whether their actual label and stored PM/CM predictions agree with
    the dataset row. A conflict means the row cannot be tied to the archive's
    predictions by events alone.

    Returns plain-int counts. Optional arrays are 1-D (single observable).
    """
    hf = np.asarray(hf_events)
    arch = np.asarray(archive_events)
    if hf.ndim != 2 or arch.ndim != 2:
        raise ValueError("events must be 2-D")
    if hf.shape[1] != arch.shape[1]:
        raise ValueError(
            f"detector count differs: dataset {hf.shape[1]}, archive {arch.shape[1]}"
        )

    index = {}
    for i, key in enumerate(_packed_keys(arch)):
        index.setdefault(key, []).append(i)

    report = {
        "dataset_rows": int(hf.shape[0]),
        "archive_shots": int(arch.shape[0]),
        "detectors": int(hf.shape[1]),
        "matched_rows": 0,
        "unmatched_rows": 0,
        "unique_candidate_rows": 0,
        "ambiguous_rows": 0,
    }
    pairs = [
        ("label", hf_label, archive_actual),
        ("pm", hf_pm, archive_pm),
        ("cm", hf_cm, archive_cm),
    ]
    for name, mine, theirs in pairs:
        if (mine is None) != (theirs is None):
            raise ValueError(f"give both dataset and archive arrays for {name}")
        if mine is not None:
            report[f"{name}_conflict_rows"] = 0

    for r, key in enumerate(_packed_keys(hf)):
        candidates = index.get(key)
        if not candidates:
            report["unmatched_rows"] += 1
            continue
        report["matched_rows"] += 1
        report["unique_candidate_rows" if len(candidates) == 1 else "ambiguous_rows"] += 1
        for name, mine, theirs in pairs:
            if mine is not None and np.any(np.asarray(theirs)[candidates] != mine[r]):
                report[f"{name}_conflict_rows"] += 1
    return report


def alignment_verdict(report):
    """One-word reading of a match_shots report, with the rule spelled out.

    aligned          every dataset row matched and no label/PM/CM conflicts.
    events_only      every row matched but some label or stored prediction
                     conflicts, so events match yet the archive record differs.
    partial          some rows matched, some did not.
    not_aligned      no row matched.
    """
    if report["dataset_rows"] == 0 or report["matched_rows"] == 0:
        return "not_aligned"
    if report["unmatched_rows"] > 0:
        return "partial"
    conflicts = sum(v for k, v in report.items() if k.endswith("_conflict_rows"))
    return "aligned" if conflicts == 0 else "events_only"


def compare_predictions(label, stored_pm, stored_cm, new_pm, new_cm):
    """Recomputed versus stored predictions on the same shots (1-D arrays).

    Counts the shots where the recomputed prediction differs from the stored one
    and gives the logical error rate of each. Stored-prediction LER and
    recomputed-prediction LER must be reported separately, never mixed.
    """
    arrays = [np.asarray(a) for a in (label, stored_pm, stored_cm, new_pm, new_cm)]
    n = arrays[0].size
    if n == 0 or any(a.shape != (n,) for a in arrays):
        raise ValueError("inputs must be equal-length nonempty 1-D arrays")
    y, spm, scm, npm, ncm = arrays
    return {
        "shots": int(n),
        "pm_mismatch_shots": int((spm != npm).sum()),
        "cm_mismatch_shots": int((scm != ncm).sum()),
        "stored_pm_ler": float((spm != y).mean()),
        "stored_cm_ler": float((scm != y).mean()),
        "recomputed_pm_ler": float((npm != y).mean()),
        "recomputed_cm_ler": float((ncm != y).mean()),
    }


# -------------------------------------------------------------------- decoders

def pymatching_decoders(dem):
    """Build PM and CM decoders from a stim DetectorErrorModel.

    Construction is timed here and returned separately; it must stay outside the
    per-shot timers. Returns {"decode_pm", "decode_cm", "build_seconds"}.
    """
    import pymatching  # imported here so the rest of the module needs no pymatching

    build = {}
    start = time.perf_counter_ns()
    pm = pymatching.Matching.from_detector_error_model(dem, enable_correlations=False)
    build["pm"] = (time.perf_counter_ns() - start) / 1e9
    start = time.perf_counter_ns()
    cm = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    build["cm"] = (time.perf_counter_ns() - start) / 1e9

    def decode_pm(shot):
        return pm.decode(shot, enable_correlations=False)

    def decode_cm(shot):
        return cm.decode(shot, enable_correlations=True)

    return {"decode_pm": decode_pm, "decode_cm": decode_cm, "build_seconds": build}


def _first_bit(result):
    arr = np.asarray(result).ravel()
    if arr.size != 1:
        raise ValueError("expected exactly one observable per shot")
    return int(arr[0])


def predict_paths(shots, decode_pm, decode_cm, router):
    """Untimed pass: direct PM, direct CM, router decisions and routed output."""
    n = len(shots)
    pm = np.empty(n, dtype=np.uint8)
    cm = np.empty(n, dtype=np.uint8)
    use_cm = np.empty(n, dtype=bool)
    routed = np.empty(n, dtype=np.uint8)
    for i, shot in enumerate(shots):
        pm[i] = _first_bit(decode_pm(shot))
        cm[i] = _first_bit(decode_cm(shot))
        use_cm[i] = router(shot)
        routed[i] = _first_bit(decode_cm(shot) if use_cm[i] else decode_pm(shot))
    return {"pm": pm, "cm": cm, "use_cm": use_cm, "routed": routed}


def check_routed_predictions(shots, decode_pm, decode_cm, router):
    """Routed output must equal direct decoding on the selected shots.

    Returns counts; routed_mismatch_shots must be 0.
    """
    out = predict_paths(shots, decode_pm, decode_cm, router)
    selected = np.where(out["use_cm"], out["cm"], out["pm"])
    return {
        "shots": len(shots),
        "routed_to_cm": int(out["use_cm"].sum()),
        "routed_to_pm": int((~out["use_cm"]).sum()),
        "cm_usage": float(out["use_cm"].mean()) if len(shots) else float("nan"),
        "routed_mismatch_shots": int((selected != out["routed"]).sum()),
    }


# ---------------------------------------------------------------------- timing

def _run_always(decode, shots, passes):
    for _ in range(passes):
        for shot in shots:
            decode(shot)


def _run_routed(router, decode_pm, decode_cm, shots, passes):
    for _ in range(passes):
        for shot in shots:
            if router(shot):
                decode_cm(shot)
            else:
                decode_pm(shot)


def time_paths(shots, decode_pm, decode_cm, router, repeats=6, warmup=100, passes=1):
    """Time the three paths sequentially per shot on the same ordered shots.

    - Warm-up: every path runs over the same first `warmup` shots first.
    - Order: repetition r uses permutation r % 6 of the three paths, so no path
      is always first or last (repeats=6 covers all orders once).
    - Garbage collection is paused inside each timed block.
    - Each block loops over all shots `passes` times (use >1 for short runs).

    Returns one record per (repetition, path). Decoder construction, data
    loading and feature setup must already be done by the caller.
    """
    if len(shots) == 0 or repeats < 1 or passes < 1:
        raise ValueError("need shots, repeats >= 1 and passes >= 1")
    cm_usage = float(np.mean([router(s) for s in shots]))  # untimed, for the record

    def run(path, data, n_passes):
        if path == "always_pm":
            _run_always(decode_pm, data, n_passes)
        elif path == "always_cm":
            _run_always(decode_cm, data, n_passes)
        else:
            _run_routed(router, decode_pm, decode_cm, data, n_passes)

    warm = shots[: min(warmup, len(shots))]
    for path in PATHS:
        run(path, warm, 1)

    orders = list(itertools.permutations(PATHS))
    records = []
    for repetition in range(repeats):
        for position, path in enumerate(orders[repetition % len(orders)]):
            gc.collect()
            gc.disable()
            try:
                start = time.perf_counter_ns()
                run(path, shots, passes)
                elapsed = time.perf_counter_ns() - start
            finally:
                gc.enable()
            timed = len(shots) * passes
            records.append(
                {
                    "repetition": repetition + 1,
                    "order_position": position + 1,
                    "path": path,
                    "shots": len(shots),
                    "passes": passes,
                    "elapsed_s": elapsed / 1e9,
                    "us_per_shot": elapsed / timed / 1e3,
                    "cm_usage": cm_usage if path == "routed" else (
                        1.0 if path == "always_cm" else 0.0
                    ),
                }
            )
    return records


def summarize_timings(records):
    """Median, quartiles and spread per path, plus saving versus always-CM.

    saving_vs_cm_percent = 100 * (T_CM - T_routed) / T_CM using medians, with the
    per-repetition values and their range alongside. Negative means the router
    is slower than always-CM.
    """
    by_path = {p: {} for p in PATHS}
    for rec in records:
        by_path[rec["path"]][rec["repetition"]] = rec["us_per_shot"]
    summary = {}
    for path, per_rep in by_path.items():
        if not per_rep:
            raise ValueError(f"no records for path {path}")
        values = np.array(list(per_rep.values()))
        q1, med, q3 = np.percentile(values, [25, 50, 75])
        summary[path] = {
            "median_us": float(med),
            "q1_us": float(q1),
            "q3_us": float(q3),
            "iqr_us": float(q3 - q1),
            "min_us": float(values.min()),
            "max_us": float(values.max()),
            "repeats": int(values.size),
        }
    cm, routed = by_path["always_cm"], by_path["routed"]
    paired = [
        100 * (cm[r] - routed[r]) / cm[r] for r in sorted(set(cm) & set(routed))
    ]
    summary["saving_vs_cm_percent"] = float(
        100 * (summary["always_cm"]["median_us"] - summary["routed"]["median_us"])
        / summary["always_cm"]["median_us"]
    )
    summary["saving_vs_cm_percent_by_repetition"] = [float(x) for x in paired]
    summary["saving_vs_cm_percent_range"] = (
        [float(min(paired)), float(max(paired))] if paired else None
    )
    return summary


def break_even_estimate_us(cm_usage, t_cm_us, t_pm_us):
    """Gross decoder time avoided per shot: (1 - CM usage) * (T_CM - T_PM).

    This is an ESTIMATE of what routing could avoid before router overhead. It
    is not a measured saving. Router overhead (feature extraction, inference,
    decision) must be smaller than this for routing to save time.
    """
    if not 0 <= cm_usage <= 1:
        raise ValueError("cm_usage must lie between 0 and 1")
    return (1 - cm_usage) * (t_cm_us - t_pm_us)


def environment_info():
    """Software, hardware and timer details to save beside every timing run."""
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "timer": time.get_clock_info("perf_counter").implementation,
        "timer_resolution_s": time.get_clock_info("perf_counter").resolution,
        "cpu_model": "unknown",
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    for module in ("pymatching", "stim", "sklearn"):
        try:
            info[module] = __import__(module).__version__
        except ImportError:
            info[module] = None
    return info
