"""Make Figure 5 from the population-standardized exposure and outcome series."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from make_fig1_exposure_60day import geographic_data


OUT = Path(__file__).resolve().parents[2] / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_5_projections"
DATA = OUT / "projections"
YEARS = np.arange(2026, 2101)
PATHWAYS = {"ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
SERIES = {
    ("commercial", "estimated"): ("Commercial claims", "#1565a7", "-"),
    ("medicaid", "estimated"): ("Medicaid claims", "#b5451c", "-"),
    ("medicaid", "potential_need"): ("Medicaid care-planning benchmark", "#70468c", (0, (4, 2))),
}
INK = "#23282b"
MUTED = "#4c565c"
GRID = "#d9dfe2"


def annual_panels(fig, slot, data, columns, keys, ylabel, observed=None):
    """Keep both emissions pathways on the same scale and validate each 75-year series."""
    panels = slot.subgridspec(1, 2, wspace=.17)
    shared = None
    bounds = data.loc[:, columns[1:]].to_numpy()
    bottom, top = min(0, bounds.min()), bounds.max()
    span = top - bottom
    for i, (scenario, label) in enumerate(PATHWAYS.items()):
        ax = fig.add_subplot(panels[0, i], sharey=shared)
        if shared is None:
            shared = ax
            ax.set_ylabel(ylabel, labelpad=5)
        ax.set_title(label, pad=4, fontsize=8.8)
        ax.set_xlim(2024, 2102)
        ax.set_ylim(bottom - (.035 * span if bottom < 0 else 0), top + .045 * span)
        ax.set_xticks([2026, 2050, 2075, 2100])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(length=0, pad=3)
        ax.tick_params(axis="y", labelleft=(i == 0))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.55)
        if observed is None:
            ax.axhline(0, color="#849097", linewidth=.65)
        else:
            ax.axhspan(*observed, color="#798287", alpha=.50, lw=0)
        for payer, kind in keys:
            subset = data.loc[(data.scenario == scenario) & (data.payer == payer) &
                              (data.kind == kind)].sort_values("year")
            np.testing.assert_array_equal(subset.year, YEARS)
            center, low, high = subset[columns].to_numpy().T
            if not (np.isfinite([center, low, high]).all() and
                    (low <= center).all() and (center <= high).all()):
                raise ValueError(f"Invalid interval in {scenario}, {payer}, {kind}")
            _, color, style = SERIES[payer, kind]
            ax.fill_between(YEARS, low, high, color=color, alpha=.12, lw=0)
            ax.plot(YEARS, center, color=color, linestyle=style, lw=1.05)


def midcentury_map(fig, slot):
    data = pd.read_csv(DATA / "zip3_map.csv", dtype={"zip3": str})
    data = data.query("scenario == 'ssp245' and period == '2041-2060'").set_index(
        "zip3", verify_integrity=True)
    pts, states = geographic_data()
    data = data.join(pts[["x", "y"]], validate="one_to_one")
    delta = data.hot_days_future - data.hot_days_obs
    if len(data) != 874 or not np.isfinite(data[["x", "y"]]).all().all() or not np.isfinite(delta).all():
        raise ValueError("Incomplete mid-century map data")
    ax = fig.add_subplot(slot)
    for state in states:
        ax.add_patch(PathPatch(state, facecolor="#f4f4f2", edgecolor="#c9c8c3", linewidth=.4))
    colors = LinearSegmentedColormap.from_list("postpartum_heat", ["#ffe1cc", "#ef996b", "#db6334", "#923615", "#632107"])
    step = 4 if delta.max() <= 20 else 5
    lower = min(0, step * np.floor(delta.min() / step))
    upper = step * np.ceil(delta.max() / step)
    scatter = ax.scatter(data.x, data.y, c=delta, s=7.2, cmap=colors, norm=Normalize(lower, upper),
                         edgecolors="white", linewidths=.22)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_anchor("N")
    color_ax = ax.inset_axes([.04, -.11, .55, .043])
    bar = fig.colorbar(scatter, cax=color_ax, orientation="horizontal", ticks=np.arange(lower, upper+step, step))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, pad=1.5, labelsize=7.6)
    color_ax.set_title("Additional extreme-heat days per delivery", loc="left", color=MUTED, fontsize=7.7, pad=3)


def render():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8.6, "axes.labelsize": 8.6,
                         "xtick.labelsize": 7.7, "ytick.labelsize": 7.8, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    exposure = pd.read_csv(DATA / "exposure_summary.csv").assign(kind="estimated")
    exposure = exposure[exposure.payer.isin(["commercial", "medicaid"]) & exposure.scenario.isin(PATHWAYS)]
    obs = pd.read_csv(DATA / "observed_exposure.csv").set_index("payer").loc[
        ["commercial", "medicaid"], "hot_days"]
    events = pd.read_csv(DATA / "acute_care.csv")
    events = events[events.kind.isin(["estimated", "potential_need"])]
    fig = plt.figure(figsize=(9.2, 6.55))
    panels = fig.add_gridspec(2, 2, left=.091, right=.985, top=.795, bottom=.119, wspace=.31, hspace=.53)
    for slot, letter, title in zip(panels, "abcd", ["Mid-century heat change by ZIP3", "Postpartum heat exposure",
                                                    "Any emergency department visit", "Complication requiring acute care"]):
        pos = slot.get_position(fig)
        fig.text(pos.x0, pos.y1+.055, letter, va="bottom", fontsize=12.2, weight="bold")
        fig.text(pos.x0+.024, pos.y1+.055, title, va="bottom", fontsize=10.6, weight="semibold")
    midcentury_map(fig, panels[0, 0])
    loc = panels[0, 0].get_position(fig)
    fig.text(loc.x0+.024, loc.y1+.024, "SSP2-4.5, 2041–2060 vs. 2021–2024", color=MUTED, fontsize=8.2)
    annual_panels(fig, panels[0, 1], exposure, ["hot_days_median", "hot_days_p10", "hot_days_p90"],
                  list(SERIES)[:2], "Extreme-heat days in 60 days", (obs.min(), obs.max()))
    for slot, outcome in zip([panels[1, 0], panels[1, 1]], ["ed_visit", "complication"]):
        annual_panels(fig, slot, events[events.outcome == outcome], ["per100k", "per100k_low", "per100k_high"],
                      SERIES, "Additional deliveries with an event\nper 100,000 deliveries")
    fig.text(.5, .976, "May–August deliveries in the 48 contiguous states and DC",
             ha="center", va="top", fontsize=10.3, weight="semibold")
    handles = [Line2D([], [], color=color, ls=style, lw=1.8, label=label) for label, color, style in SERIES.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.50, .939), ncol=3,
               handlelength=2.6, columnspacing=1.9, frameon=False, fontsize=8.6, borderaxespad=0)
    fig.text(.091, .030, "Shading shows the 10th–90th climate-model percentiles in b and pointwise 95% uncertainty intervals in c and d.\n"
             "The gray band in b spans the two payer groups’ population-weighted mean exposure in 2021–2024.",
             color=MUTED, fontsize=7.85, linespacing=1.32)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "Figure_5_population_weighted.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    render()
