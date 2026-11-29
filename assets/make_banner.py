"""Render the README banner: "LATENT CREW" with some letters shown as
object-detection results (bounding box + label) and others as
semantic-segmentation results (per-pixel class mask).

The background is transparent. Two variants are written, one for GitHub's
light theme and one for its dark theme (picked in the README with <picture>).

Usage (from the repository root):
    uv run python assets/make_banner.py     # writes assets/banner-{light,dark}.png
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

# ---------------------------------------------------------------- style
FONT = FontProperties(family="DejaVu Sans", weight="bold")
TITLE_SIZE = 150  # font size of the big letters in data units
LETTER_GAP = 36  # extra horizontal space between letters
WORD_GAP = 90  # space between the two words
PIXEL = 9  # cell size of the segmentation mask "pixels"


@dataclass
class Theme:
    """Colours that depend on the page background."""

    text: str  # glyph colour of detection letters
    muted: str  # subtitle
    tag_text: str  # text on the coloured label tags
    palette: dict[str, str]  # class name -> colour


THEMES = {
    "dark": Theme(
        text="#e6edf3", muted="#8b949e", tag_text="#0d1117",
        palette={"lamp": "#ff7b72", "chair": "#d2a8ff", "table": "#79c0ff", "bed": "#7ee787",
                 "sofa": "#ffa657", "desk": "#f778ba", "pillow": "#56d4dd", "door": "#e3b341",
                 "window": "#a5d6ff", "shelves": "#ff9bce"},
    ),
    "light": Theme(
        text="#1f2328", muted="#59636e", tag_text="#ffffff",
        palette={"lamp": "#cf222e", "chair": "#8250df", "table": "#0969da", "bed": "#1a7f37",
                 "sofa": "#bc4c00", "desk": "#bf3989", "pillow": "#1b7c83", "door": "#9a6700",
                 "window": "#218bff", "shelves": "#d6336c"},
    ),
}


@dataclass
class Letter:
    """One character of the banner and how it is rendered."""

    char: str
    mode: str  # "box" (detection) or "seg" (segmentation)
    label: str  # SUN RGB-D class name, also selects the colour
    score: float = 0.0  # detection confidence shown on the tag


# Alternating detection / segmentation letters.
WORDS = [
    [Letter("L", "box", "lamp", 0.97), Letter("A", "seg", "chair"),
     Letter("T", "box", "table", 0.93), Letter("E", "seg", "bed"),
     Letter("N", "box", "sofa", 0.89), Letter("T", "seg", "desk")],
    [Letter("C", "seg", "pillow"), Letter("R", "box", "door", 0.91),
     Letter("E", "seg", "window"), Letter("W", "box", "shelves", 0.86)],
]


# ---------------------------------------------------------------- geometry
def letter_path(char: str, x: float, y: float) -> MplPath:
    """Glyph outline of `char` with its lower-left ink corner at (x, y)."""
    path = TextPath((0, 0), char, size=TITLE_SIZE, prop=FONT)
    ext = path.get_extents()
    return path.transformed(Affine2D().translate(x - ext.x0, y - ext.y0))


def layout(words: list[list[Letter]], x0: float, baseline: float) -> tuple[list, float]:
    """Place every letter left to right; returns [(Letter, path)] and the right edge."""
    placed, x = [], x0
    for w, word in enumerate(words):
        if w:
            x += WORD_GAP
        for letter in word:
            path = letter_path(letter.char, x, baseline)
            placed.append((letter, path))
            x = path.get_extents().x1 + LETTER_GAP
    return placed, x - LETTER_GAP


# ---------------------------------------------------------------- drawing
def draw_detection(ax, letter: Letter, path: MplPath, theme: Theme) -> None:
    """Plain glyph inside a bounding box with a `class score` tag on top."""
    color = theme.palette[letter.label]
    ax.add_patch(PathPatch(path, facecolor=theme.text, edgecolor="none"))
    ext = path.get_extents()
    pad = 10
    ax.add_patch(Rectangle((ext.x0 - pad, ext.y0 - pad), ext.width + 2 * pad,
                           ext.height + 2 * pad, fill=False, edgecolor=color, linewidth=2.6))
    ax.text(ext.x0 - pad, ext.y1 + pad, f" {letter.label} {letter.score:.2f} ",
            color=theme.tag_text, fontsize=11, fontweight="bold", family="DejaVu Sans Mono",
            va="bottom", ha="left",
            bbox=dict(boxstyle="square,pad=0.15", facecolor=color, edgecolor="none"))


def draw_segmentation(ax, letter: Letter, path: MplPath, theme: Theme) -> None:
    """Glyph as a blocky per-pixel class mask with a crisp contour."""
    color = theme.palette[letter.label]
    ext = path.get_extents()
    xs = np.arange(ext.x0 - PIXEL, ext.x1 + PIXEL, PIXEL)
    ys = np.arange(ext.y0 - PIXEL, ext.y1 + PIXEL, PIXEL)
    gx, gy = np.meshgrid(xs, ys)
    centers = np.column_stack([gx.ravel() + PIXEL / 2, gy.ravel() + PIXEL / 2])
    for cx, cy in centers[path.contains_points(centers)]:
        ax.add_patch(Rectangle((cx - PIXEL / 2, cy - PIXEL / 2), PIXEL * 0.9, PIXEL * 0.9,
                               facecolor=color, edgecolor="none", alpha=0.85))
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, linewidth=1.6))
    ax.text(ext.x0 + ext.width / 2, ext.y0 - 22, letter.label, color=color,
            fontsize=10, family="DejaVu Sans Mono", ha="center", va="top")


def render(theme: Theme, out: Path) -> None:
    """Draw the banner with one theme on a transparent canvas and save it."""
    margin_x, height, baseline = 20, 250, 80
    placed, right = layout(WORDS, margin_x, baseline)
    width = right + margin_x

    fig = plt.figure(figsize=(width / 100, height / 100), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    for letter, path in placed:
        draw = draw_detection if letter.mode == "box" else draw_segmentation
        draw(ax, letter, path, theme)

    ax.text(width / 2, 14, "RGB-D semantic segmentation & object detection  ·  SUN RGB-D",
            color=theme.muted, fontsize=13, ha="center", va="center", family="DejaVu Sans")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    out_dir = parser.parse_args().out_dir
    for name, theme in THEMES.items():
        render(theme, out_dir / f"banner-{name}.png")


if __name__ == "__main__":
    main()
