"""Shared 3b1b-style palette and typographic helpers."""

from manim import *

# Palette taken from 3blue1brown's own config.
INK = "#FFFFFF"
DIM = "#DDDDDD"
FAINT = "#9A9A9A"
MUTED = "#888888"
BLUE = "#58C4DD"
BLUE_DEEP = "#1C758A"
BLUE_PALE = "#9CDCEB"
TEAL = "#5CD0B3"
GOLD = "#F0AC5F"
GOLD_DEEP = "#C78D46"
WARM = "#FF862F"
RED = "#FC6255"

# 3b1b renders on pure black.
config.background_color = "#000000"

# Computer Modern through LaTeX, like the channel's serif type.
def captions(text, size=32, color=DIM, **kwargs):
    return Tex(text, font_size=size, color=color, **kwargs)
