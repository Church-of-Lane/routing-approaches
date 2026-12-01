import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from machine_learning import HISTORY, ROUTING_CUTOFF
from style import BACKGROUND, BLUE, GRID, TEXT, TEXT_2, tint

"""
Draws how the symbolic approach (symbolic.py's Symbolic.score_text) scores a candidate, as a left to right flowchart,
with the two early exits dropping below the questions that take them. Spellcheck is off by default in
message_contains_name, so it's left out.

Usage: python symbolic_diagram.py [OUT.png]   (default symbolic_diagram.png next to this script)
"""

BOX_W, BOX_H, GAP, DROP = 232, 83, 100, 70  # DROP: space between the main row and the exits below it
MARGIN                  = 27
NAME_SIZE, LABEL_SIZE   = 15, 13

WHITE, STEP, OUTCOME = "#FFFFFF", tint(GRID, 0.5), tint(BLUE, 0.15)
EDGE                 = tint(TEXT_2, 0.6)


def draw(path: str) -> None:
    # (box text, label on the arrow into the next box; None for the last box)
    row = [
        (f"Last {HISTORY} lines\nand a candidate",        ""),
        ("Who wrote\nthe last line?",                     "someone\nelse"),
        ("Does it mention\nthe candidate?",               "no"),
        ("Sum the speaker's\nmentions, with decay",       ""),
        ("Average over the\nspeaker's lines",             ""),
        (f"Reply if score is\nat least {ROUTING_CUTOFF}", None),
    ]
    # (index in row of the question that exits, label on the arrow down, box text)
    exits = [(1, "the candidate", "Score 0"),
             (2, "yes",           "Score 1, or 0.9\nignoring case")]

    width  = 2 * MARGIN + len(row) * BOX_W + (len(row) - 1) * GAP
    height = 2 * MARGIN + 2 * BOX_H + DROP

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax  = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def box(x: float, y: float, text: str, color: str) -> None:
        ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0,rounding_size=12", facecolor=color,
                                    edgecolor=EDGE, linewidth=1.8))
        ax.text(x + BOX_W / 2, y + BOX_H / 2, text, ha="center", va="center", fontsize=NAME_SIZE, color=TEXT,
                linespacing=1.3)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.5", color=EDGE, lw=1.8,
                                    shrinkA=0, shrinkB=0))

    def label(x: float, y: float, text: str, **kwargs) -> None:
        ax.text(x, y, text, fontsize=LABEL_SIZE, color=TEXT_2, linespacing=1.2, **kwargs)

    top = MARGIN
    mid = top + BOX_H / 2
    xs  = [MARGIN + i * (BOX_W + GAP) for i in range(len(row))]

    for i, (text, next_label) in enumerate(row):
        box(xs[i], top, text, WHITE if i == 0 else OUTCOME if next_label is None else STEP)
        if next_label is not None:
            arrow(xs[i] + BOX_W, mid, xs[i + 1], mid)
            if next_label:
                label(xs[i] + BOX_W + GAP / 2, mid - 8, next_label, ha="center", va="bottom")

    for i, down_label, text in exits:
        cx = xs[i] + BOX_W / 2
        arrow(cx, top + BOX_H, cx, top + BOX_H + DROP)
        label(cx + 12, top + BOX_H + DROP / 2, down_label, ha="left", va="center")
        box(xs[i], top + BOX_H + DROP, text, OUTCOME)

    fig.savefig(path, dpi=100, facecolor=BACKGROUND)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    from pathlib import Path
    from sys import argv

    draw(argv[1] if len(argv) > 1 else str(Path(__file__).resolve().parent / "symbolic_diagram.png"))
