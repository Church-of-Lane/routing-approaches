import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from machine_learning import HISTORY, ROUTING_CUTOFF
from style import BLUE, GRID, TEXT, TEXT_2, save, text_width, tint

"""
Draws how the symbolic approach (symbolic.py's Symbolic.score_text) scores a candidate, as a left to right flowchart,
with the two early exits dropping below the questions that take them. Spellcheck is off by default in
message_contains_name, so it's left out.

Usage: python symbolic_diagram.py [OUT.png]   (default symbolic_diagram.png next to this script)
"""

# drawing units are 1/100 inch. Each column is as wide as its widest text plus PAD on both sides, and each gap as wide
# as the label on its arrow plus PAD on both sides, but at least GAP
BOX_H, PAD, GAP, DROP = 100, 24, 70, 80  # DROP: space between the main row and the exits below it
MARGIN                = 27
NAME_SIZE, LABEL_SIZE = 19, 18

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

    below  = {i: text for i, _, text in exits}
    widths = [max(text_width(text, NAME_SIZE), text_width(below.get(i, ""), NAME_SIZE)) + 2 * PAD
              for i, (text, _) in enumerate(row)]
    gaps   = [max(GAP, text_width(next_label, LABEL_SIZE) + 2 * PAD) for _, next_label in row[:-1]]
    xs     = [MARGIN + sum(widths[:i]) + sum(gaps[:i]) for i in range(len(row))]

    width  = 2 * MARGIN + sum(widths) + sum(gaps)
    height = 2 * MARGIN + 2 * BOX_H + DROP

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax  = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def box(x: float, y: float, w: float, text: str, color: str) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, BOX_H, boxstyle="round,pad=0,rounding_size=12", facecolor=color,
                                    edgecolor=EDGE, linewidth=1.8))
        ax.text(x + w / 2, y + BOX_H / 2, text, ha="center", va="center", fontsize=NAME_SIZE, color=TEXT,
                linespacing=1.3)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.5", color=EDGE, lw=1.8,
                                    shrinkA=0, shrinkB=0))

    def label(x: float, y: float, text: str, **kwargs) -> None:
        ax.text(x, y, text, fontsize=LABEL_SIZE, color=TEXT_2, linespacing=1.2, **kwargs)

    top = MARGIN
    mid = top + BOX_H / 2

    for i, (text, next_label) in enumerate(row):
        box(xs[i], top, widths[i], text, WHITE if i == 0 else OUTCOME if next_label is None else STEP)
        if next_label is not None:
            arrow(xs[i] + widths[i], mid, xs[i + 1], mid)
            if next_label:
                label(xs[i] + widths[i] + gaps[i] / 2, mid - 8, next_label, ha="center", va="bottom")

    for i, down_label, text in exits:
        cx = xs[i] + widths[i] / 2
        arrow(cx, top + BOX_H, cx, top + BOX_H + DROP)
        label(cx + 12, top + BOX_H + DROP / 2, down_label, ha="left", va="center")
        box(xs[i], top + BOX_H + DROP, widths[i], text, OUTCOME)

    save(fig, path)
    plt.close(fig)


if __name__ == "__main__":
    from pathlib import Path
    from sys import argv

    draw(argv[1] if len(argv) > 1 else str(Path(__file__).resolve().parent / "symbolic_diagram.png"))
