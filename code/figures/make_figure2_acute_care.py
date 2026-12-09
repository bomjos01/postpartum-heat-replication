"""Render the two Figure 2 layouts from the original ZIP3-clustered estimates."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_2_acute_care"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTCOMES = {"ed_visit": "ED visits", "complication": "Complications requiring emergency or inpatient care"}
PAYERS = {"commercial": ("Commercial", "#246abc", "o"), "medicaid": ("Medicaid", "#c45028", "s")}
DAILY = {"day0": "Same day", "next3": "Next 3 days", "next7": "Next 7 days"}
INK = "#172639"
MUTED = "#526073"
RULE = "#d8dee6"
ZERO = "#758498"
FIELD = ["estimate_pct", "ci_low_pct", "ci_high_pct"]
EFFECT = "Relative change from each payer’s baseline (%) per 1 °C higher ΔT"


def load_results():
    source = pd.read_csv(OUT / "ncc_results.csv")
    rows = source[(source.exposure == "dT") & (source.cluster == "zip3") & source.group.isin(PAYERS)]
    keys = ["outcome", "timing", "group"]
    index = pd.MultiIndex.from_product([OUTCOMES, ["60day", *DAILY], PAYERS], names=keys)
    figure = rows.set_index(keys, verify_integrity=True).loc[index, FIELD]
    assert np.isfinite(figure.to_numpy()).all()
    return figure


def label(fig, x, y, text, *, size=9, color=INK, weight="normal", align="left"):
    fig.text(x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight=weight)


def heading(fig, title):
    label(fig, 0.035, 0.946, title, size=17, weight="bold")
    label(fig, 0.035, 0.899, "Original models with 95% confidence intervals clustered by ZIP3", size=9, color=MUTED)


def legend(fig, y):
    handles = [Line2D([], [], marker=marker, markersize=6, color=color, lw=0, label=name)
               for name, color, marker in PAYERS.values()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.51, y), ncol=2,
               fontsize=9, labelcolor=INK, frameon=False, handletextpad=0.25, columnspacing=1.9)


def spines(ax, edges):
    for name, spine in ax.spines.items():
        spine.set_visible(name in edges)
        spine.set_color(RULE)
    ax.tick_params(length=0, labelsize=8.5, colors=MUTED)


def interval(ax, estimate, low, high, position, payer, vertical=False):
    _, color, marker = PAYERS[payer]
    if vertical:
        ax.plot([position] * 2, [low, high], color=color, lw=2, solid_capstyle="round", zorder=3)
        point = (position, estimate)
    else:
        ax.plot([low, high], [position] * 2, color=color, lw=2, solid_capstyle="round", zorder=3)
        point = (estimate, position)
    ax.plot(*point, marker=marker, ms=7, color=color, mec="white", mew=1.1, zorder=4)


def signed(number):
    return f"{number:+.2f}".replace("-", "−")


def draw_daily_forest(ax, results, show_labels):
    ypos = [2, 1, 0]
    for y in ypos:
        ax.axhline(y, lw=0.75, color=RULE, zorder=0)
    ax.axvline(0, lw=0.95, color=ZERO, zorder=1)
    for y, timing in zip(ypos, DAILY):
        for offset, payer in zip((0.16, -0.16), PAYERS):
            interval(ax, *results.loc[(timing, payer)], y + offset, payer)
    ax.set(xlim=(-0.6, 1.53), ylim=(-0.44, 2.44))
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_yticks(ypos, DAILY.values(), fontsize=9, color=INK)
    spines(ax, {"bottom"})
    ax.tick_params(axis="y", labelleft=show_labels, labelcolor=INK, labelsize=9)


def sixty_day_first(results):
    fig = plt.figure(figsize=(9.3, 5.3), facecolor="white")
    heading(fig, "Heat and acute care after childbirth")
    columns = [(0.178, 0.362), (0.601, 0.362)]
    fig.add_artist(Rectangle((0.035, 0.558), 0.93, 0.208, transform=fig.transFigure,
                             facecolor="#f2f5f9", edgecolor="none", zorder=-10))
    label(fig, 0.048, 0.701, "60-day risk", size=11, weight="bold")
    label(fig, 0.048, 0.646, "Per 1 °C higher\nmean ΔT, days 1–60", size=8.2, color=MUTED)
    label(fig, 0.035, 0.510, "Daily models", size=11, weight="bold")
    label(fig, 0.174, 0.510, "ΔT measured on day 0", size=8.5, color=MUTED)
    for i, ((outcome, title), (left, width)) in enumerate(zip(OUTCOMES.items(), columns)):
        if outcome == "complication":
            title = "Complications\nrequiring emergency or inpatient care"
        label(fig, left, 0.816, title, size=11, weight="bold")
        for shift, (payer, (name, color, _)) in zip((0.015, 0.192), PAYERS.items()):
            estimate, low, high = results.loc[(outcome, "60day", payer)]
            label(fig, left + shift, 0.729, name, size=9.2, color=color, weight="bold")
            label(fig, left + shift, 0.665, f"{signed(estimate)}%", size=21, color=color, weight="bold")
            label(fig, left + shift, 0.602, f"95% CI {signed(low)} to {signed(high)}%", size=8.1, color=MUTED)
        ax = fig.add_axes((left, 0.177, width, 0.305))
        draw_daily_forest(ax, results.loc[outcome], i == 0)
    label(fig, 0.51, 0.096, EFFECT, size=8.8, color=MUTED, align="center")
    legend(fig, 0.047)
    fig.savefig(FIGURE_DIR / "figure2_option_a_60day_first.png", dpi=240, facecolor="white")
    plt.close(fig)


def draw_window_key(fig, plot_left, plot_width):
    for i, (title, included) in enumerate(zip(DAILY.values(), ((0,), (1, 2, 3), tuple(range(1, 8))))):
        center = plot_left + plot_width * (i + 0.55) / 3.1
        label(fig, center, 0.766, title, size=9.1, weight="bold", align="center")
        cell, gap = 0.0135, 0.0028
        left = center - (8 * cell + 7 * gap) / 2
        for day in range(8):
            box = Rectangle((left + day * (cell + gap), 0.723), cell, 0.019, transform=fig.transFigure,
                            facecolor="#65778d" if day in included else "#edf0f4",
                            edgecolor=INK if day == 0 else "none", lw=0.8)
            fig.add_artist(box)


def draw_time_panel(ax, results, timings, scale):
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.65, color=RULE)
    ax.axhline(0, lw=0.95, color=ZERO, zorder=2)
    for i, timing in enumerate(timings):
        for offset, payer in zip((-0.13, 0.13), PAYERS):
            interval(ax, *results.loc[(timing, payer)], i + offset, payer, vertical=True)
    ax.set(xlim=(-0.55, len(timings) - 0.45), ylim=scale, xticks=[])
    ax.yaxis.set_major_locator(MultipleLocator(0.5 if len(timings) > 1 else 1.0))
    spines(ax, {"left"})
    ax.tick_params(axis="y", pad=5)


def heat_day_windows(results, *, dpi=240):
    fig = plt.figure(figsize=(9.3, 5.8), facecolor="white")
    label(fig, 0.035, 0.946, "Acute care by outcome window", size=17, weight="bold")
    daily_left, daily_width = 0.125, 0.59
    period_left, period_width = 0.778, 0.179
    label(fig, daily_left, 0.839, "Daily models", size=10.5, weight="bold")
    label(fig, daily_left, 0.807, "Outline marks the day ΔT is measured. Shading marks outcome days.",
          size=8.2, color=MUTED)
    draw_window_key(fig, daily_left, daily_width)
    label(fig, period_left + period_width / 2, 0.795, "60-day model", size=10.5, weight="bold", align="center")
    label(fig, period_left + period_width / 2, 0.750, "Mean ΔT over days 1–60", size=8.3, color=MUTED, align="center")
    divider = Line2D([0.744, 0.744], [0.121, 0.851], transform=fig.transFigure, color=RULE, lw=0.8)
    fig.add_artist(divider)
    for (outcome, title), bottom in zip(OUTCOMES.items(), (0.438, 0.138)):
        height = 0.213
        label(fig, 0.035, bottom + height + 0.041, title, size=10, weight="bold")
        left = fig.add_axes((daily_left, bottom, daily_width, height))
        right = fig.add_axes((period_left, bottom, period_width, height))
        draw_time_panel(left, results.loc[outcome], list(DAILY), (-0.54, 1.43))
        draw_time_panel(right, results.loc[outcome], ["60day"], (-0.5, 3.2))
    label(fig, 0.51, 0.082, "Vertical axes show relative change from each payer’s baseline (%) per 1 °C higher ΔT",
          size=8.8, color=MUTED, align="center")
    legend(fig, 0.037)
    suffix = "" if dpi == 240 else f"_{dpi}dpi"
    fig.savefig(FIGURE_DIR / f"figure2_option_b_heat_day_windows{suffix}.png", dpi=dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    estimates = load_results()
    sixty_day_first(estimates)
    heat_day_windows(estimates)
