"""Standardize and plot selected diagnoses in the manuscript delivery cohort."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_4_diagnoses"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
INK, MUTED, RULE = "#172639", "#526073", "#d8dee6"
PAYERS = {"commercial": ("Commercial", "#246abc", "o"), "medicaid": ("Medicaid", "#c45028", "s")}
CONDITIONS = {
    "hypertension": "Hypertension or hypertensive\npregnancy disorder",
    "diabetes": "Diabetes, including gestational",
    "obesity": "Obesity",
    "anemia": "Anemia",
    "asthma": "Asthma",
    "depression": "Depressive disorders (F32–F33)",
    "anxiety": "Anxiety disorders (F41)",
    "substance_related": "Substance-related diagnoses",
}
PERIODS = {"delivery": "Delivery admission through discharge", "postpartum": "Days 1–60 after discharge"}
SUMMARY_CONDITION = "any_physical"
POSITIONS = dict(zip(CONDITIONS, (8, 7, 6, 5, 4, 2, 1, 0)))
STRATUM = ["year", "age_group"]
DENOMINATOR = ["zip3", "payer", *STRATUM]
COHORT = {"commercial": 385_317, "medicaid": 847_727}


def load_counts():
    data = pd.concat([
        pd.read_csv(FIGURE_DIR / name, dtype={"zip3": str})
        for name in ("physical_counts.csv", "mental_counts_cache_only.csv")
    ], ignore_index=True)
    outcomes = (*CONDITIONS, SUMMARY_CONDITION)
    data = data[data.condition.isin(outcomes) & data.period.isin(PERIODS)].copy()
    keys = ["period", "condition", *DENOMINATOR]
    assert not data.duplicated(keys).any()
    assert data.zip3.str.fullmatch(r"[0-9]{3}").all()
    assert (data.n > 0).all() and ((data.events >= 0) & (data.events <= data.n)).all()
    reference = data[(data.period == "delivery") & (data.condition == "hypertension")]
    reference = reference.set_index(DENOMINATOR).n.sort_index()
    assert reference.groupby("payer").sum().to_dict() == COHORT
    for period in PERIODS:
        for condition in outcomes:
            counts = data[(data.period == period) & (data.condition == condition)]
            pd.testing.assert_series_equal(counts.set_index(DENOMINATOR).n.sort_index(), reference)
    weights = reference.groupby(STRATUM).sum() / reference.sum()
    return data, weights.rename("target_weight")


def payer_estimate(rows, weights):
    totals = rows.groupby(STRATUM)[["n", "events"]].sum().reindex(weights.index)
    if totals.n.isna().any() or (totals.n <= 0).any():
        raise ValueError("Both payers must be represented in every age and year stratum")
    totals["stratum_rate"] = totals.events / totals.n
    totals["standardization_factor"] = weights / totals.n
    terms = rows.join(totals[["stratum_rate", "standardization_factor"]], on=STRATUM)
    adjusted_score = (terms.events - terms.n * terms.stratum_rate) * terms.standardization_factor
    location_score = adjusted_score.groupby(terms.zip3).sum()
    rate = float(weights @ totals.stratum_rate)
    n, events = int(totals.n.sum()), int(totals.events.sum())
    return rate, location_score, n, events


def summarize(data, weights):
    summaries = []
    for (period, condition), rows in data.groupby(["period", "condition"], sort=False):
        locations = sorted(rows.zip3.unique())
        correction = len(locations) / (len(locations) - 1)
        fits = {payer: payer_estimate(rows[rows.payer == payer], weights) for payer in PAYERS}
        for payer, (rate, score, n, events) in fits.items():
            se = np.sqrt(correction * (score @ score))
            summaries.append({
                "period": period, "condition": condition, "payer": payer,
                "n_deliveries": n, "deliveries_with_diagnosis": events, "crude_per100": 100 * events / n,
                "standardized_per100": 100 * rate,
                "ci_low_per100": 100 * max(0, rate - 1.96 * se),
                "ci_high_per100": 100 * min(1, rate + 1.96 * se),
            })
        medicaid, commercial = fits["medicaid"], fits["commercial"]
        gap = medicaid[0] - commercial[0]
        gap_score = medicaid[1].reindex(locations, fill_value=0) - commercial[1].reindex(locations, fill_value=0)
        gap_se = np.sqrt(correction * (gap_score @ gap_score))
        summaries.append({
            "period": period, "condition": condition, "payer": "medicaid_minus_commercial",
            "n_deliveries": medicaid[2] + commercial[2], "deliveries_with_diagnosis": None,
            "crude_per100": 100 * (medicaid[3] / medicaid[2] - commercial[3] / commercial[2]),
            "standardized_per100": 100 * gap,
            "ci_low_per100": 100 * (gap - 1.96 * gap_se),
            "ci_high_per100": 100 * (gap + 1.96 * gap_se),
        })
    return pd.DataFrame(summaries)


def label(fig, x, y, text, *, size=9, color=INK, weight="normal", align="left"):
    fig.text(x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight=weight)


def draw_period(fig, points, left, limit, show_labels):
    bottom, height, plot_width = 0.185, 0.541, 0.198
    ax = fig.add_axes((left, bottom, plot_width, height))
    text_left, text_width = left + plot_width + 0.012, 0.145
    values = fig.add_axes((text_left, bottom, text_width, height), sharey=ax)
    values.set_xlim(0, 1)
    values.set_axis_off()
    ax.set(xlim=(0, limit), ylim=(-0.54, 9.25))
    for y in (7.5, 6.5, 5.5, 4.5, 3.5, 1.5, 0.5):
        ax.axhline(y, color=RULE, lw=0.55, zorder=0)
        values.axhline(y, color=RULE, lw=0.55)
    for offset, number_x, (payer, (name, color, marker)) in zip((0.155, -0.155), (0.24, 0.76), PAYERS.items()):
        value_column = text_left + number_x * text_width
        label(fig, value_column, 0.819, name, size=8.3, color=color, align="center")
        summary = points.loc[(SUMMARY_CONDITION, payer), "standardized_per100"]
        label(fig, value_column, 0.767, f"{summary:.1f}", size=9.4, weight="semibold", align="center")
        for condition, y in POSITIONS.items():
            row = points.loc[(condition, payer)]
            point, low, high = row.standardized_per100, row.ci_low_per100, row.ci_high_per100
            ax.plot([low, high], [y + offset] * 2, color=color, lw=1.8,
                    solid_capstyle="round", zorder=2)
            ax.plot(point, y + offset, marker=marker, ms=5.7, color=color, mec="white", mew=0.85, zorder=3)
            values.text(number_x, y, f"{point:.1f}", va="center", ha="center", fontsize=8.8, color=INK)
    ax.set_yticks(list(POSITIONS.values()), list(CONDITIONS.values()), fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0, labelleft=show_labels, pad=8)
    ax.tick_params(axis="x", labelsize=8.5, colors=MUTED, length=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    if show_labels:
        for y, heading in ((8.74, "Physical conditions"), (2.94, "Mental and behavioral health")):
            ax.text(-0.94, y, heading, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=9.3, color=INK, fontweight="semibold", clip_on=False)


def render(results):
    rows = results[results.payer.isin(PAYERS)].set_index(["period", "condition", "payer"], verify_integrity=True)
    details = rows[rows.index.get_level_values("condition").isin(CONDITIONS)]
    limit = float(MaxNLocator(nbins=4, integer=True).tick_values(0, details.ci_high_per100.max() * 1.04)[-1])
    fig = plt.figure(figsize=(11.4, 5.95), facecolor="white")
    label(fig, 0.035, 0.942, "Selected diagnoses around childbirth by insurance", size=17.5, weight="bold")
    fig.add_artist(Rectangle((0.032, 0.744), 0.937, 0.046, transform=fig.transFigure,
                             facecolor="#f2f5f9", edgecolor="none", zorder=-5))
    label(fig, 0.037, 0.767, "Any of the five physical diagnoses", size=9.3, weight="semibold")
    for i, ((period, title), left) in enumerate(zip(PERIODS.items(), (0.217, 0.612))):
        label(fig, left, 0.865, title, size=11.5, weight="semibold")
        draw_period(fig, rows.loc[period], left, limit, i == 0)
    fig.add_artist(Line2D([0.590, 0.590], [0.170, 0.871], transform=fig.transFigure, color=RULE, lw=0.75))
    label(fig, 0.546, 0.096, "Deliveries with a diagnosis per 100 deliveries, standardized for age and year",
          size=9.4, color=MUTED, align="center")

    handles = [Line2D([], [], marker=marker, markersize=5.7, color=color, lw=0, label=name)
               for name, color, marker in PAYERS.values()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.040, 0.036), ncol=2,
               fontsize=9.1, labelcolor=INK, frameon=False, handletextpad=0.25, columnspacing=1.75)
    label(fig, 0.965, 0.036, "Bars show ZIP3-clustered 95% confidence intervals", size=8.4,
          color=MUTED, align="right")
    for dpi in (220, 600):
        suffix = "_600dpi" if dpi == 600 else ""
        fig.savefig(FIGURE_DIR / f"figure4_postpartum_health_by_insurance{suffix}.png", dpi=dpi, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    counts, standard_weights = load_counts()
    results = summarize(counts, standard_weights)
    results.to_csv(FIGURE_DIR / "figure4_diagnosis_rates.csv", index=False)
    render(results)
