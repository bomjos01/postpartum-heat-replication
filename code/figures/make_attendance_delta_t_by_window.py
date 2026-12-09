"""Plot continuous-temperature associations for the three attendance windows."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from make_attendance_figure import CARE, FIELDS, INK, LAG, MUTED, PAYERS, RULE, SAME_DAY, ZERO, label


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_3_attendance"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTCOMES = ("in_person", "office", "ed", "hosp_outpt", "rx_fill")
WINDOWS = {SAME_DAY: "Same day", "dT_lag0_3": "Days 0–3", LAG: "Days 0–7"}
Y_POINTS = np.arange(len(OUTCOMES))[::-1]


def load_results():
    saved = pd.read_csv(OUT / "attendance_results.csv")
    added = pd.read_csv(OUT / "lag03_attendance_results.csv")
    rows = pd.concat([saved, added], ignore_index=True)
    rows = rows[rows.cluster.eq("zip3") & rows.group.isin(PAYERS)]
    keys = ["model", "outcome", "group"]
    index = pd.MultiIndex.from_product([WINDOWS, OUTCOMES, PAYERS], names=keys)
    plotted = rows.set_index(keys, verify_integrity=True).loc[index]
    if plotted.n.nunique() != 1 or not np.isfinite(plotted[FIELDS].to_numpy()).all():
        raise ValueError("Each plotted estimate must use the same model sample and have finite intervals")
    baseline = plotted.baseline_per1000.unstack("model")
    for model in WINDOWS:
        np.testing.assert_allclose(baseline[model], baseline[SAME_DAY], rtol=1e-9)
    return plotted, baseline[SAME_DAY]


def draw_panel(ax, points, limits, show_labels):
    ax.set(xlim=limits, ylim=(-0.52, Y_POINTS[0] + 0.52))
    ax.axvline(0, color=ZERO, lw=0.9, zorder=1)
    for y in Y_POINTS[:-1]:
        ax.axhline(y - 0.5, color=RULE, lw=0.55, zorder=0)
    for y, outcome in zip(Y_POINTS, OUTCOMES):
        for offset, (payer, (_, color, marker)) in zip((0.155, -0.155), PAYERS.items()):
            estimate, low, high = points.loc[(outcome, payer), FIELDS]
            if not low <= estimate <= high:
                raise ValueError(f"Confidence interval does not contain the estimate for {outcome} / {payer}")
            ax.plot([low, high], [y + offset] * 2, color=color, lw=1.8,
                    solid_capstyle="round", zorder=2)
            ax.plot(estimate, y + offset, marker=marker, ms=5.8, color=color,
                    mec="white", mew=0.9, zorder=3)
    ax.set_yticks(Y_POINTS, [CARE[outcome] for outcome in OUTCOMES], fontsize=9.2, color=INK)
    ax.tick_params(axis="y", labelleft=show_labels, length=0, pad=6)
    ax.tick_params(axis="x", labelsize=8.5, colors=MUTED, length=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    if show_labels:
        ax.get_yticklabels()[0].set_fontweight("semibold")


def draw_baseline(fig, plot, baseline):
    left, width = 0.844, 0.127
    bounds = plot.get_position()
    ax = fig.add_axes((left, bounds.y0, width, bounds.height), sharey=plot)
    ax.set_xlim(0, 1)
    ax.set_axis_off()
    for y in Y_POINTS[:-1]:
        ax.axhline(y - 0.5, color=RULE, lw=0.55)
    ax.axhline(plot.get_ylim()[0], color=RULE, lw=0.55)
    center = left + width / 2
    label(fig, center, 0.835, "Baseline rate", size=9.5, weight="semibold", align="center")
    label(fig, center, 0.790, "per 1,000 woman-days", size=8.4, color=MUTED, align="center")
    for x, (payer, (name, color, _)) in zip((0.22, 0.78), PAYERS.items()):
        label(fig, left + width * x, 0.728, name, size=8.1, color=color, align="center")
        for y, outcome in zip(Y_POINTS, OUTCOMES):
            ax.text(x, y, f"{baseline.loc[(outcome, payer)]:.1f}", ha="center", va="center",
                    color=INK, fontsize=9)


def make_figure():
    results, baseline = load_results()
    low = min(0, results.ci_low_pct.min())
    high = max(0, results.ci_high_pct.max())
    padding = 0.055 * (high - low)
    limits = low - padding, high + padding

    fig = plt.figure(figsize=(11.0, 4.45), facecolor="white")
    label(fig, 0.035, 0.917, "Medical attendance and heat by insurance", size=17.5, weight="bold")
    for i, ((model, name), left) in enumerate(zip(WINDOWS.items(), (0.183, 0.401, 0.619))):
        width = 0.198
        label(fig, left + width / 2, 0.772, name, size=11, weight="semibold", align="center")
        ax = fig.add_axes((left, 0.248, width, 0.450))
        draw_panel(ax, results.loc[model], limits, i == 0)
    draw_baseline(fig, ax, baseline)
    label(fig, 0.50, 0.147, "Change from each payer’s baseline (%) per 1 °C higher ΔT",
          size=9.3, color=MUTED, align="center")

    handles = [Line2D([], [], marker=marker, markersize=5.8, color=color, lw=0, label=name)
               for name, color, marker in PAYERS.values()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.040, 0.053), ncol=2,
               fontsize=9.1, labelcolor=INK, frameon=False, handletextpad=0.25, columnspacing=1.75)
    label(fig, 0.969, 0.053, "Bars show ZIP3-clustered 95% confidence intervals",
          size=8.4, color=MUTED, align="right")

    for dpi in (220, 600):
        suffix = "_600dpi" if dpi == 600 else ""
        fig.savefig(FIGURE_DIR / f"medical_attendance_delta_t_by_window{suffix}.png", dpi=dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
