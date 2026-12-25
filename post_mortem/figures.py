"""Draw the four figures of the paper from results/*.json.

Usage: python figures.py, writes figures/*.svg. No result is typed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
BLUE, GREY, INK, SOFT, RULE = "#257de0", "#8c8c8c", "#191919", "#666666", "#d9d9d9"
ONE_SIDED_5 = 1.645
CHECKS = {
    "C1": "Volume",
    "C2": "Signif.",
    "C3": "Deflated",
    "C4": "Concen.",
    "C5": "Decay",
    "C6": "Rival",
    "C7": "Costs",
    "C8": "New data",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": RULE,
    "svg.hashsalt": "post_mortem",  # the same file at every run
}


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def minus(text: str) -> str:
    return text.replace("-", "\N{MINUS SIGN}")


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def canvas(height: float, title: str, subtitle: str, box: tuple[float, float, float, float]) -> tuple[Figure, Axes]:
    """A figure with its title, and axes in `box`: left, bottom, width and height, as shares of the figure."""
    figure = Figure(figsize=(7.6, height), facecolor="white")
    figure.text(0.02, 1 - 0.14 / height, title, fontsize=12, va="top")
    figure.text(0.02, 1 - 0.42 / height, subtitle, color=SOFT, va="top")
    axes = figure.add_axes(box)
    axes.spines[["top", "left", "right"]].set_visible(False)
    axes.set_yticks([])
    axes.tick_params(length=0)
    return figure, axes


def size() -> Figure:
    curves = load("queue_fill")["q2_size_response"]
    published, corrected = (
        [run["bps_day"] for run in curves[f"{engine} M4 oos"].values()] for engine in ("published", "corrected")
    )
    names = ["$0.01", "$100", "$1,000", "$10,000\nsize used in the study", "$100,000"]
    last = len(names) - 1
    figure, axes = canvas(
        3.8,
        "The published gain is what an order of almost nothing would earn",
        "Net result of M4, bps a day, by order size, same 32 days",
        (0.07, 0.14, 0.7, 0.66),
    )
    axes.axhline(0, color=RULE, lw=1, zorder=0)
    axes.text(-0.3, 0, "0", color=SOFT, ha="right", va="center")
    axes.plot(published, "-o", color=GREY, lw=2, ms=6)
    axes.plot(corrected, "-o", color=BLUE, lw=2, ms=6)
    for i, value in enumerate(corrected):
        axes.text(i - 0.06, value - 20, minus(f"{value:+.0f}"), ha="center", va="top")
    axes.text(last + 0.15, published[-1], f"Published engine\n{published[-1]:+.0f} at every size", va="center")
    axes.text(last + 0.15, corrected[-1], "Corrected engine", va="center")
    axes.set(xlim=(-0.25, last + 0.1), ylim=(-160, 335))
    axes.set_xticks(range(len(names)), names)
    axes.spines["bottom"].set_visible(False)
    return figure


def days() -> Figure:
    zero_edge = load("study_f")["pairs_with_zero_true_mean"]
    shares = zero_edge["by_days_windows_drawn_with_replacement"] | {"6": zero_edge["primary_passes"]}
    figure, axes = canvas(
        3.6,
        f"With no edge at all, the six-day test still passes {percent(shares['6'])} of the time",
        "Study F with its average result set to zero: share of samples that pass a one-sided 5% test",
        (0.03, 0.2, 0.8, 0.58),
    )
    colours = [BLUE if count == "6" else GREY for count in shares]
    axes.bar(range(len(shares)), list(shares.values()), width=0.64, color=colours)
    for i, share in enumerate(shares.values()):
        axes.text(i, share + 0.006, percent(share), ha="center", va="bottom")
    axes.axhline(0.05, color=INK, lw=1, ls=(0, (4, 4)))
    axes.text(len(shares) - 0.42, 0.05, "Nominal level: 5%", color=SOFT, va="center")
    axes.set(xlim=(-0.5, len(shares) - 0.5), ylim=(0, 0.33))
    axes.set_xticks(range(len(shares)), list(shares))
    axes.set_xlabel("Days in the sample, on a doubling scale. The published test had six.", color=SOFT, labelpad=8)
    return figure


def decades() -> Figure:
    periods = load("premia_kf49")["policies_by_period"]["premia_v2_full 1x"]
    names = ("1975-1985", "1986-1995", "1996-2005", "2006-2015", "2016-2025")
    values, whole = [periods[name]["net_sharpe"] for name in names], periods["1975-2025"]["net_sharpe"]
    figure, axes = canvas(
        3.4,
        "The industry policy stopped earning in the 1990s",
        "Net Sharpe ratio by period, at the cost the repository assumes",
        (0.03, 0.1, 0.94, 0.68),
    )
    axes.bar(range(len(names)), values, width=0.5, color=BLUE)
    for i, value in enumerate(values):
        axes.text(i, value + 0.04, f"{value:.2f}", ha="center", va="bottom")
    axes.axhline(whole, color=INK, lw=1, ls=(0, (4, 4)))
    axes.text(len(names) - 0.52, whole + 0.04, f"All 51 years: {whole:.2f}", color=SOFT, ha="right", va="bottom")
    axes.set(xlim=(-0.5, len(names) - 0.5), ylim=(0, 2.15))
    axes.set_xticks(range(len(names)), [name.replace("-", "\N{EN DASH}") for name in names])
    return figure


def matrix() -> Figure:
    headings = {"failed": "Failed", "held": "Held", "unclear": "Unclear outcome"}
    claims, new_data = load("matrix")["claims"], load("robustness")["new_data"]
    height, step, column, right = 5.6, 0.27, 0.47, 7.0  # inches
    figure, axes = canvas(height, "Unused data confirmed both claims made by the bug", "", (0, 0, 1, 1))
    axes.axis("off")
    axes.set(xlim=(0, 7.6), ylim=(height, 0))
    axes.add_patch(FancyBboxPatch((0.17, 0.46), 0.1, 0.1, "round,pad=0.01", color=GREY, lw=0))
    axes.text(0.35, 0.51, "raises a flag", color=SOFT, va="center")
    axes.plot(1.4, 0.51, "o", color=GREY, ms=3.5)
    axes.text(1.5, 0.51, "passes", color=SOFT, va="center")
    axes.text(2.15, 0.51, "empty: does not apply", color=SOFT, va="center")
    places = {check: 2.9 + column * i for i, check in enumerate(CHECKS)}
    for check, x in places.items():
        axes.text(x, 0.86, check, ha="center")
        axes.text(x, 1.01, CHECKS[check], ha="center", fontsize=7, color=SOFT)
    axes.text(right, 0.86, "t statistic", ha="center")
    axes.text(right, 1.01, "on unused data", ha="center", fontsize=7, color=SOFT)
    y = 1.0
    for label, heading in headings.items():
        y += 0.36
        axes.text(0.15, y, heading, weight="bold", va="center")
        for claim in (claim for claim in claims if claim["label"] == label):
            y += step
            name, t = claim["claim"], new_data[claim["claim"]]["t"]
            axes.text(0.15, y, name, va="center")
            axes.plot([0.15, 7.45], [y + step / 2] * 2, color=RULE, lw=0.6)
            for check, x in places.items():
                if claim[check]:
                    axes.add_patch(FancyBboxPatch((x - 0.07, y - 0.07), 0.14, 0.14, "round,pad=0.01", color=GREY, lw=0))
                elif claim[check] is False:
                    axes.plot(x, y, "o", color=GREY, ms=3.5)
            if name[:2] in ("M3", "M4"):  # made by the fill bug
                box = FancyBboxPatch((right - 0.24, y - 0.09), 0.48, 0.18, "round,pad=0.01", color=BLUE, alpha=0.25, lw=0)
                axes.add_patch(box)
            weight = "bold" if t > ONE_SIDED_5 else "normal"
            axes.text(right, y, minus(f"{t:.1f}"), ha="center", va="center", weight=weight)
    note = "Bold: the unused data confirm the claim at 5%, one-sided. Shaded: the two claims made by the bug."
    axes.text(0.15, y + 0.36, note, color=SOFT, va="center")
    return figure


def main() -> None:
    (ROOT / "figures").mkdir(exist_ok=True)
    with rc_context(STYLE):
        for draw in (size, days, decades, matrix):
            draw().savefig(ROOT / "figures" / f"{draw.__name__}.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
