"""Plot actual PM, lookup-router, and CM timing repetitions from notebook 05."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/tables/week3_fast_lookup_timing_blocks.csv"
OUTPUT = ROOT / "results/figures/week3_lookup_measured_runtime_repetitions"
PATHS = (
    ("always_pm", "PM", "#3D6F9E"),
    ("routed", "Lookup router", "#2F9B77"),
    ("always_cm", "CM", "#777777"),
)


def main() -> None:
    with TABLE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    shots = {int(row["shots"]) for row in rows}
    repetitions = sorted({int(row["repetition"]) for row in rows})
    if shots != {500} or repetitions != list(range(1, 7)):
        raise ValueError("Expected six repetitions of the same 500-shot workload")

    fig, ax = plt.subplots(figsize=(9.5, 5.3), layout="constrained")
    for key, label, color in PATHS:
        selected = {int(row["repetition"]): float(row["us_per_shot"]) for row in rows if row["path"] == key}
        if len(selected) != len(repetitions):
            raise ValueError(f"Missing or duplicate timing block for {key}")
        values = [selected[repetition] for repetition in repetitions]
        ax.plot(
            repetitions,
            values,
            marker="o",
            markersize=7,
            linewidth=2.4,
            color=color,
            label=f"{label} (median {median(values):.2f} µs/shot)",
        )

    ax.set_title("Measured PM–lookup router–CM runtime across six repetitions", fontsize=14, weight="bold")
    ax.set_xlabel("Timing repetition (same 500 shots each time)")
    ax.set_ylabel("Measured warm runtime (µs/shot)")
    ax.set_xticks(repetitions)
    ax.set_ylim(0, 75)
    ax.grid(color="#D8DDE2", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)
    fig.text(
        0.5,
        -0.035,
        "One fixed configuration; sequential CPU timing with rotated path order. "
        "Each point is one actual 500-shot timing block.\n"
        "Lookup already built; decoder graph construction excluded. "
        "Original per-shot VQC route is not shown (median 18,986.5 µs/shot).",
        ha="center",
        va="top",
        fontsize=8.6,
        color="#555555",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT.with_suffix('.png')} and {OUTPUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
