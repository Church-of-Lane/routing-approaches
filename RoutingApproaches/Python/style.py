"""
Colors and font shared by the figures (plot_results.py, architecture_diagram.py). Importing this registers Open Sans
Medium, bundled in fonts/ so figures look the same on any machine, and makes it matplotlib's default.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

TEXT       = "#1A2233"  # titles, names, error bars
TEXT_2     = "#55607A"  # captions, axis labels, secondary text
BACKGROUND = "#F4F6FA"
GRID       = "#C9D0DC"  # gridlines, axis lines
RED        = "#C4362A"  # F1 bars; tinted for feature layers
BLUE       = "#2B4FA0"  # AUC bars; tinted for text layers

FONT      = Path(__file__).resolve().parent / "fonts" / "OpenSans-Medium.ttf"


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
