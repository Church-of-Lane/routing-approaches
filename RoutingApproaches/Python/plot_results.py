"""
Bar chart of F1 and AUC for every approach, with eval.py's bootstrap intervals as error bars. Left panel is the full
test set, right panel the human evaluation subset. Numbers come straight from eval.py, so they always match its tables.

Usage: python plot_results.py [output.png]   (default results.png next to this script)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

import eval as ev

METRICS    = {"f1": ("F1", "#C4362A"), "auc": ("AUC", "#2B4FA0")}
NAMES      = {"symbolic": "Symbolic", "ml": "ML", "llm": "LLM", "human": "Human"}
TEXT       = "#1A2233"  # titles, error bars
TEXT_2     = "#55607A"  # captions, axis labels, tick labels, values
BACKGROUND = "#F4F6FA"
GRID       = "#C9D0DC"

# Open Sans Medium (weight 500), bundled so the chart looks the same on any machine
FONT = ev.FOLDER / "fonts" / "OpenSans-Medium.ttf"
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({
    "font.family"     : font_manager.FontProperties(fname=FONT).get_name(),
    "font.weight"     : "medium",
    "figure.facecolor": BACKGROUND,
    "axes.facecolor"  : BACKGROUND,
})


def results() -> tuple[dict, dict]:
    ground_truth = ev.load_ground_truth()
    approaches   = {name: ev.load_approach(path, ground_truth) for name, path in ev.APPROACH_CSVS.items() if path.exists()}

    test_keys   = sorted(next(iter(approaches.values())))
    human       = ev.load_human(ev.HUMAN_CSV, ground_truth)
    subset_keys = sorted(key for key in human if key in approaches[next(iter(approaches))])

    full   = {name: ev.score(scores, test_keys, ground_truth) for name, scores in approaches.items()}
    subset = {name: ev.score(scores, subset_keys, ground_truth) for name, scores in {"human": human, **approaches}.items()}
    return full, subset


def panel(ax, title: str, rows: dict) -> None:
    names = list(rows)
    x     = np.arange(len(names))
    width = 0.36
    gap   = 0.01  # thin surface gap between a group's two bars

    for i, (metric, (label, color)) in enumerate(METRICS.items()):
        offset = (i - 0.5) * (width + gap)
        values = np.array([rows[n][0][metric] for n in names])
        low    = np.array([rows[n][1][metric][0] for n in names])
        high   = np.array([rows[n][1][metric][1] for n in names])

        ax.bar(x + offset, values, width, color=color, label=label, zorder=2)
        ax.errorbar(x + offset, values, yerr=[values - low, high - values], fmt="none",
                    ecolor=TEXT, elinewidth=1.2, capsize=4, capthick=1.2, zorder=3)
        for xi, v, h in zip(x + offset, values, high):
            ax.text(xi, max(v, h) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)

    ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=10)
    ax.set_xticks(x, [NAMES.get(n, n) for n in names])
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else ev.FOLDER / "results.png"
    full, subset = results()

    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 4.4), sharey=True,
                                      gridspec_kw={"width_ratios": [len(full), len(subset)]})
    n_subset = next(iter(subset.values()))[0]
    panel(left,  f"Full test set ({next(iter(full.values()))[0]['points']:,} points)", full)
    panel(right, f"Human evaluation subset ({n_subset['points']} points, {n_subset['positives']} positive)", subset)
    left.set_ylabel("Score", color=TEXT_2)

    fig.legend(*left.get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.text(0.01, 0.01, f"Error bars: {ev.CONFIDENCE:.0%} bootstrap intervals over lines ({ev.RESAMPLES} resamples). "
                         f"Cutoff {ev.CUTOFF}.", fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=3)

    # divider halfway between the two panels, from the x-axis up through the titles
    l, r = left.get_position(), right.get_position()
    x    = (l.x1 + r.x0) / 2
    fig.add_artist(plt.Line2D([x, x], [l.y0, 0.93], transform=fig.transFigure, color=TEXT_2, alpha=0.6, linewidth=1.2))

    fig.savefig(out, dpi=200)
    print(f"Saved {out}")
