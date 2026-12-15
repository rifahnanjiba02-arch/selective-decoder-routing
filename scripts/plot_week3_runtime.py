"""Plot the measured PM/router/CM runtime for the Week 3 timing workload.

The right panel is a calculated 500-shot total: one-time lookup construction
plus 500 times the measured median warm per-shot time. It is not a fresh
end-to-end timing run.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/tables/week3_fast_lookup_runtime.csv"
DETAILS = ROOT / "results/tables/week3_fast_lookup_details.json"
OUTPUT = ROOT / "results/figures/week3_pm_router_cm_runtime"

PATHS = (
    ("PM", "always PM", "#3D6F9E"),
    ("Router", "exact VQC lookup + selected decoder", "#2F9B77"),
    ("CM", "always CM", "#777777"),
)


def main() -> None:
    with TABLE.open(newline="", encoding="utf-8") as handle:
        timing = {row["path"]: float(row["us_per_shot"]) for row in csv.DictReader(handle)}
    with DETAILS.open(encoding="utf-8") as handle:
        details = json.load(handle)

    shots = int(details["timing_shots"])
    build_s = float(details["one_time_build_seconds"])
    labels = [item[0] for item in PATHS]
    colors = [item[2] for item in PATHS]
    warm_us = [timing[item[1]] for item in PATHS]
    total_ms = [shots * value / 1000 for value in warm_us]
    total_ms[1] += build_s * 1000
    saving = 100 * (warm_us[2] - warm_us[1]) / warm_us[2]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.1), layout="constrained")
    fig.suptitle("PM, router, and CM runtime on the same 500 shots", fontsize=15, weight="bold")

    left = axes[0]
    bars = left.bar(labels, warm_us, color=colors, width=0.62)
    left.set_ylim(0, 54)
    left.set_ylabel("Microseconds per shot")
    left.set_title("Measured warm runtime", fontsize=12)
    left.grid(axis="y", color="#D8DDE2", alpha=0.8)
    left.set_axisbelow(True)
    for bar, value in zip(bars, warm_us, strict=True):
        left.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}", ha="center", fontsize=10)
    left.text(0.98, 0.95, f"Router {saving:.1f}% faster than CM\nafter lookup build", transform=left.transAxes,
              ha="right", va="top", fontsize=9, color="#235D49")

    right = axes[1]
    y_positions = [2, 1, 0]
    right.scatter(total_ms, y_positions, s=130, c=colors, zorder=3)
    right.set_yticks(y_positions, labels)
    right.set_xscale("log")
    right.set_xlim(8, 3500)
    right.set_xticks([10, 100, 1000])
    right.xaxis.set_major_formatter(ScalarFormatter())
    right.set_xlabel("Calculated total for 500 shots (milliseconds, log scale)")
    right.set_title("Lookup setup included", fontsize=12)
    right.grid(axis="x", which="major", color="#D8DDE2", alpha=0.8)
    right.set_axisbelow(True)
    for x, y in zip(total_ms, y_positions, strict=True):
        value = f"{x / 1000:.3f} s" if x >= 1000 else f"{x:.1f} ms"
        right.annotate(value, (x, y), xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=10, weight="bold")
    right.set_ylim(-0.6, 2.6)
    right.text(0.97, 0.96,
               f"Router/CM break-even: ~{int(details['net_build_break_even_shots_vs_cm']):,} shots",
               transform=right.transAxes, ha="right", va="top", fontsize=9, color="#235D49")

    fig.text(0.5, -0.015,
             "One fixed configuration; recomputed decoders; sequential CPU timing. "
             "Right panel adds 1.054 s lookup construction to median warm times; "
             "decoder graph construction is excluded for all paths.",
             ha="center", va="top", fontsize=8.4, color="#555555")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT.with_suffix('.png')} and {OUTPUT.with_suffix('.pdf')}")
    print(f"Warm microseconds/shot: {dict(zip(labels, warm_us, strict=True))}")
    print(f"Calculated {shots}-shot total milliseconds: {dict(zip(labels, total_ms, strict=True))}")


if __name__ == "__main__":
    main()
