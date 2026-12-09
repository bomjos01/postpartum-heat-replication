"""Plot Table 1 and the continuous-temperature results discussed in the text."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_3_attendance"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
PAYERS = {"commercial": ("Commercial", "#246abc", "o"), "medicaid": ("Medicaid", "#c45028", "s")}
INK, MUTED, RULE, ZERO = "#172639", "#526073", "#d8dee6", "#758498"
HOT_DAY = "hot_same_day"
SAME_DAY = "dT_same_day"
LAG = "dT_lag0_7"
CARE = {
    "in_person": "Any in-person visit",
    "office": "Office or clinic",
    "hosp_outpt": "Hospital outpatient",
    "lab": "Laboratory",
    "ed": "Emergency department",
    "inpatient": "Inpatient admission",
    "telehealth": "Telehealth",
    "rx_fill": "Prescription fill",
}
TABLE_ROWS = [(care, HOT_DAY, label) for care, label in CARE.items()]
CONTINUOUS_ROWS = [
    ("in_person", LAG, "Any in-person visit · days 0–7"),
    ("rx_fill", LAG, "Prescription fill · days 0–7"),
    ("telehealth", SAME_DAY, "Telehealth · same day"),
    ("lab", SAME_DAY, "Laboratory · same day"),
    ("ed", SAME_DAY, "Emergency department · same day"),
    ("inpatient", SAME_DAY, "Inpatient admission · same day"),
]
FIELDS = ["estimate_pct", "ci_low_pct", "ci_high_pct"]


def label(fig, x, y, text, *, size=9, color=INK, weight="normal", align="left"):
    fig.text(x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight=weight)


def add_panel(fig, results, rows, bottom, height, limits, tick_step, axis_label, *,
              plot_span=(0.278, 0.754), test_span=(0.784, 0.965)):
    plot_left, plot_right = plot_span
    ax = fig.add_axes((plot_left, bottom, plot_right - plot_left, height))
    ys = np.arange(len(rows))[::-1]
    ax.set(xlim=limits, ylim=(-0.55, ys[0] + 0.55))
    ax.axvline(0, color=ZERO, lw=0.9, zorder=1)
    for y in ys[:-1]:
        ax.axhline(y - 0.50, color=RULE, lw=0.55, zorder=0)
    for y, (care, model, _) in zip(ys, rows):
        for offset, (payer, (_, color, symbol)) in zip((0.163, -0.163), PAYERS.items()):
            estimate, low, high = results.loc[(care, model, "zip3", payer), FIELDS]
            if not limits[0] < low <= estimate <= high < limits[1]:
                raise ValueError(f"Invalid or clipped interval for {care} / {model} / {payer}")
            ax.plot([low, high], [y + offset] * 2, color=color, lw=1.8,
                    solid_capstyle="round", zorder=2)
            ax.plot(estimate, y + offset, marker=symbol, ms=5.8, color=color,
                    mec="white", mew=0.9, zorder=3)

    ax.set_yticks(ys, [name for _, _, name in rows])
    ax.xaxis.set_major_locator(MultipleLocator(tick_step))
    ax.tick_params(axis="x", length=0, labelsize=8.6, colors=MUTED)
    ax.tick_params(axis="y", length=0, labelsize=9.3, colors=INK, pad=6)
    ax.set_xlabel(axis_label, fontsize=9.2, color=MUTED, labelpad=7)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    for tick, (care, _, _) in zip(ax.get_yticklabels(), rows):
        if care == "in_person":
            tick.set_fontweight("semibold")
    if test_span is not None:
        add_insurance_tests(fig, ax, results, rows, ys, test_span)
    return ax


def add_insurance_tests(fig, plot, results, rows, ys, test_span):
    left, right = test_span
    width = right - left
    bounds = plot.get_position()
    tests = fig.add_axes((left, bounds.y0, width, bounds.height), sharey=plot)
    tests.set_xlim(0, 1)
    tests.set_axis_off()
    for y in ys[:-1]:
        tests.axhline(y - 0.50, color=RULE, lw=0.55, zorder=0)
    tests.axhline(plot.get_ylim()[0], color=RULE, lw=0.55)
    for y, (care, model, _) in zip(ys, rows):
        for x, cluster in ((0.23, "zip3"), (0.77, "state")):
            p = results.loc[(care, model, cluster, "commercial_minus_medicaid"), "p"]
            if not 0 <= p <= 1:
                raise ValueError(f"Invalid payer contrast for {care} / {model} / {cluster}")
            formatted = "<0.001" if p < 0.001 else f"{p:.3f}"
            tests.text(x, y, formatted, ha="center", va="center", color=INK, fontsize=9)
    label(fig, left + 0.5 * width, bounds.y1 + 0.045, "P for insurance difference",
          size=9, weight="semibold", align="center")
    for x, name in ((0.23, "ZIP3"), (0.77, "State")):
        label(fig, left + x * width, bounds.y1 + 0.016, name, size=8.7, color=MUTED, align="center")


def make_figure():
    results = pd.read_csv(OUT / "attendance_results.csv").set_index(
        ["outcome", "model", "cluster", "group"], verify_integrity=True
    )
    sample = json.loads((OUT / "attendance_sample.json").read_text())
    women, days = sample["women"] / 1e6, sample["woman_days"] / 1e9
    fig = plt.figure(figsize=(9.3, 7.4), facecolor="white")
    label(fig, 0.035, 0.954, "Medical attendance and heat by insurance", size=17.5, weight="bold")
    label(fig, 0.035, 0.914, f"{women:.1f} million women · {days:.2f} billion enrolled woman-days · May–September 2021–2024",
          size=9.3, color=MUTED)

    label(fig, 0.035, 0.858, "a", size=12, weight="bold")
    label(fig, 0.064, 0.858, "Attendance on extreme-heat days", size=11, weight="semibold")
    add_panel(fig, results, TABLE_ROWS, 0.505, 0.304, (-6.75, 3.55), 2,
              "Change from each payer’s baseline (%) on extreme-heat days")

    fig.add_artist(Line2D([0.035, 0.965], [0.423, 0.423], transform=fig.transFigure, color=RULE, lw=0.8))
    label(fig, 0.035, 0.389, "b", size=12, weight="bold")
    label(fig, 0.064, 0.389, "Attendance by outcome window", size=11, weight="semibold")
    add_panel(fig, results, CONTINUOUS_ROWS, 0.120, 0.221, (-0.76, 0.73), 0.25,
              "Change from each payer’s baseline (%) per 1 °C higher ΔT")

    handles = [Line2D([], [], marker=symbol, markersize=5.8, color=color, lw=0, label=name)
               for name, color, symbol in PAYERS.values()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.040, 0.036), ncol=2,
               fontsize=9.1, labelcolor=INK, frameon=False, handletextpad=0.25, columnspacing=1.75)
    label(fig, 0.965, 0.036, "Bars show ZIP3-clustered 95% confidence intervals", size=8.4,
          color=MUTED, align="right")

    name = "medical_attendance_by_insurance"
    for dpi in (220, 600):
        suffix = "_600dpi" if dpi == 600 else ""
        fig.savefig(FIGURE_DIR / f"{name}{suffix}.png", dpi=dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
