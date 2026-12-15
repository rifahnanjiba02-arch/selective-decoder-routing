"""Plot modeled cumulative runtime from the saved Week 3 timing measurements.

Only the 500-shot warm path and one-time lookup build were measured. Every
other workload size on this graph is a linear extrapolation for the same
configuration and CPU, with decoder graph construction excluded.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/tables/week3_fast_lookup_runtime.csv"
DETAILS = ROOT / "results/tables/week3_fast_lookup_details.json"
OUTPUT = ROOT / "results/figures/week3_cumulative_runtime"


def main() -> None:
    with TABLE.open(newline="", encoding="utf-8") as handle:
        timing = {row["path"]: float(row["us_per_shot"]) for row in csv.DictReader(handle)}
    with DETAILS.open(encoding="utf-8") as handle:
        details = json.load(handle)

    build_s = float(details["one_time_build_seconds"])
    measured_shots = int(details["timing_shots"])
    break_even = int(details["net_build_break_even_shots_vs_cm"])
    paths = (
        ("PM", timing["always PM"], 0.0, "#3D6F9E"),
        ("Lookup router", timing["exact VQC lookup + selected decoder"], build_s, "#2F9B77"),
        ("CM", timing["always CM"], 0.0, "#777777"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    fig.suptitle("Cumulative PM–router–CM runtime: one fixed configuration", fontsize=15, weight="bold")
    for ax, max_shots in zip(axes, (5000, 300000), strict=True):
        for label, us_per_shot, setup_s, color in paths:
            ax.plot(
                [0, max_shots],
                [setup_s, setup_s + max_shots * us_per_shot / 1_000_000],
                label=label,
                color=color,
                linewidth=2.5,
            )
        ax.set_xlim(0, max_shots)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Shots from the same configuration")
        ax.grid(color="#D8DDE2", alpha=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))

    axes[0].set_title("Lookup solution: 0–5,000 shots")
    axes[0].set_ylabel("Calculated total time (seconds)")
    axes[0].axvline(measured_shots, color="#222222", linestyle=":", linewidth=1.4)
    axes[0].annotate(
        "500-shot benchmark\n(calculated total includes build)",
        xy=(measured_shots, build_s + measured_shots * paths[1][1] / 1_000_000),
        xytext=(1150, 0.73),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=9,
    )

    axes[1].set_title("Lookup solution: long-run extrapolation")
    axes[1].axvline(break_even, color="#222222", linestyle=":", linewidth=1.4)
    axes[1].annotate(
        f"Router–CM break-even\n~{break_even:,} shots",
        xy=(break_even, break_even * paths[2][1] / 1_000_000),
        xytext=(135000, 12.3),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=9,
    )
    axes[1].legend(loc="upper left", frameon=False)

    original_us = timing["original per-shot VQC + selected decoder"]
    fig.text(
        0.5,
        -0.035,
        "Lines = measured median warm time × shots, plus 1.054 s lookup build for router. "
        "Only 500 shots were timed; larger sizes are extrapolated.\n"
        f"Original per-shot VQC route: {original_us:,.1f} µs/shot (off scale). "
        "Decoder graph construction excluded for all paths.",
        ha="center",
        va="top",
        fontsize=8.4,
        color="#555555",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT.with_suffix('.png')} and {OUTPUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
