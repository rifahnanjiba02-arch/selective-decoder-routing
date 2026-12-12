"""Shared plots, especially LER versus correlated-matching usage.

Plot functions only draw what they are given (frames from
``router.evaluate.threshold_sweep`` and ``reference_points``); they never load
data. The curve shows the accuracy-versus-decoder-use tradeoff. It is not a
timing result: 44% usage is not a 44% time saving.
"""

from .evaluate import ALWAYS_CM, ALWAYS_PM, ORACLE

_REFERENCE_STYLE = {
    ALWAYS_PM: ("Always PyMatching", "s", "black"),
    ALWAYS_CM: ("Always correlated matching", "D", "dimgray"),
    ORACLE: ("Two-decoder oracle (not deployable)", "^", "tab:green"),
}


def plot_ler_vs_usage(sweeps, references, *, selected=None, budget=0.5,
                      zoom=False, title=None, ax=None):
    """Draw system LER against correlated-matching usage; return the figure.

    ``sweeps`` maps model name -> sweep frame (one curve each). ``references``
    holds the fixed-decoder and oracle points. ``selected`` is the chosen row
    (star). ``zoom=True`` limits the view to the budget region so the small
    differences between routers are visible; the oracle is then off-scale and
    is named in the legend instead.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
    else:
        fig = ax.figure

    x_max = min(1.0, budget + 0.15) if zoom else 1.0
    visible_lers = []
    for name, frame in sweeps.items():
        ordered = frame.sort_values("correlated_usage", kind="mergesort")
        ax.plot(ordered["correlated_usage"], ordered["logical_error_rate"],
                lw=1.4, label=name.replace("_", " "))
        visible_lers += ordered.loc[ordered["correlated_usage"] <= x_max,
                                    "logical_error_rate"].tolist()

    for key, (label, marker, color) in _REFERENCE_STYLE.items():
        row = references.loc[key]
        if zoom and key == ORACLE:
            ax.plot([], [], marker, color=color, ls="none",
                    label=f"{label}: LER {row['logical_error_rate']:.4f} (off scale)")
            continue
        if zoom and row["correlated_usage"] > x_max:
            continue
        ax.plot(row["correlated_usage"], row["logical_error_rate"], marker, color=color,
                ms=8, ls="none", label=label)
        visible_lers.append(row["logical_error_rate"])

    ax.axvline(budget, color="tab:red", ls="--", lw=1.0, label=f"CM budget {budget:.0%}")
    if selected is not None:
        ax.plot(selected["correlated_usage"], selected["logical_error_rate"], "*",
                color="gold", mec="black", ms=16, zorder=5,
                label=f"Selected: {str(selected['model']).replace('_', ' ')}")

    ax.set_xlim(-0.01, x_max + 0.01)
    if zoom and visible_lers:
        lo, hi = min(visible_lers), max(visible_lers)
        pad = 0.08 * ((hi - lo) or 1e-3)
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Correlated-matching usage (fraction of validation shots)")
    ax.set_ylabel("System logical error rate (validation)")
    ax.set_title(title or ("LER versus correlated-matching usage"
                           + (" (zoom to budget region)" if zoom else "")))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig
