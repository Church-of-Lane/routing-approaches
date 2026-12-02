"""
Colors, font and saving shared by the figures (plot_results.py, architecture_diagram.py, symbolic_diagram.py).
Importing this registers Open Sans Medium, bundled in fonts/ so figures look the same on any machine, and makes it
matplotlib's default.

save() writes every figure for the poster: printed PRINT_WIDTH inches wide at PRINT_DPI, with no text smaller than
MIN_TEXT_PX CSS pixels (1/96 inch) at that width.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from matplotlib.textpath import TextPath

TEXT       = "#1A2233"  # titles, names, error bars
TEXT_2     = "#55607A"  # captions, axis labels, secondary text
BACKGROUND = "#F4F6FA"
GRID       = "#C9D0DC"  # gridlines, axis lines
RED        = "#C4362A"  # F1 bars; tinted for feature layers
BLUE       = "#2B4FA0"  # AUC bars; tinted for text layers

FONT      = Path(__file__).resolve().parent / "fonts" / "OpenSans-Medium.ttf"

PRINT_WIDTH = 20.9  # inches
PRINT_DPI   = 300
MIN_TEXT_PX = 24    # CSS pixels, 1/96 inch, at PRINT_WIDTH


def tint(color: str, amount: float) -> str:
    """color mixed with white, amount of the way from white to color"""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 - amount * (255 - c)):02X}" for c in rgb)


font_manager.fontManager.addfont(FONT)
FONT_NAME = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({
    "font.family"     : FONT_NAME,
    "font.weight"     : "medium",
    "figure.facecolor": BACKGROUND,
    "axes.facecolor"  : BACKGROUND,
})


def text_width(text: str, size: float) -> float:
    """width of the widest line of text at size points, in 1/100 inch (the diagrams' drawing units)"""
    prop = FontProperties(fname=FONT)
    return max(0 if not line else TextPath((0, 0), line, size=size, prop=prop).get_extents().width for line in text.split("\n")) * 100 / 72


def save(fig: plt.Figure, path) -> None:
    """saves fig scaled to PRINT_WIDTH inches at PRINT_DPI; raises if any text would be under MIN_TEXT_PX"""
    scale = PRINT_WIDTH / fig.get_figwidth()

    fig.draw_without_rendering()  # creates the tick labels
    texts    = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    smallest = min(texts, key=Text.get_fontsize)
    px       = smallest.get_fontsize() * scale * 96 / 72
    if px < MIN_TEXT_PX:
        raise ValueError(f"{smallest.get_text()!r} would be {px:.1f}px at {PRINT_WIDTH}in wide, under {MIN_TEXT_PX}px")

    # half a pixel over, so float error can't truncate the width to one pixel short
    fig.savefig(path, dpi=(PRINT_WIDTH * PRINT_DPI + 0.5) / fig.get_figwidth(), pil_kwargs={"dpi": (PRINT_DPI, PRINT_DPI)})
    print(f"Saved {path} (smallest text {px:.1f}px at {PRINT_WIDTH}in)")
