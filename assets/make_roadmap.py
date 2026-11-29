"""Render the README roadmap as a git-history style graph:

    Create repo -> Prepare data -+-> Basic segmentation -> HPO segmentation -+-> Deploy to camera
                                 +-> Basic detection    -> HPO detection    -+

Each milestone is a commit dot: green and filled = done, blue and hollow = still to do.
Two transparent variants are written, for GitHub's light and dark theme.

Usage (from the repository root):
    uv run python assets/make_roadmap.py    # writes assets/roadmap-{light,dark}.png
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

from make_banner import THEMES, Theme  # shared light/dark colours

LANE_Y = {"main": 0.0, "seg": 1.0, "det": -1.0}  # vertical position of each branch
STATUS_COLOR = {"done": "bed", "todo": "table"}  # palette keys from the banner: green / blue
DOT_RADIUS = 0.17
OUTLINE = "#000000"  # black outline around every line and dot
LINE_W = 4  # width of the coloured edge lines
OUTLINED = [pe.Stroke(linewidth=LINE_W + 3, foreground=OUTLINE), pe.Normal()]


@dataclass
class Milestone:
    """One commit dot on the graph."""

    title: str
    lane: str  # "main", "seg" or "det"
    x: float
    status: str  # "done" or "todo"


MILESTONES = [
    Milestone("Create repo", "main", 0, "done"),
    Milestone("Prepare data", "main", 1.6, "done"),
    Milestone("Basic\nsegmentation", "seg", 3.4, "done"),
    Milestone("Basic\ndetection", "det", 3.4, "done"),
    Milestone("Hyperparameter-optimised\nsegmentation", "seg", 5.4, "done"),
    Milestone("Hyperparameter-optimised\ndetection", "det", 5.4, "todo"),
    Milestone("Deploy to camera", "main", 7.2, "todo"),
]


def curve(x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth S-curve between two points (branch / merge edge)."""
    t = np.linspace(0, 1, 60)
    s = 3 * t**2 - 2 * t**3  # smoothstep
    return x0 + (x1 - x0) * t, y0 + (y1 - y0) * s


def trimmed(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut an edge so it starts and ends at the rim of its dots, not inside them."""
    keep = ((np.hypot(xs - xs[0], ys - ys[0]) >= DOT_RADIUS)
            & (np.hypot(xs - xs[-1], ys - ys[-1]) >= DOT_RADIUS))
    return xs[keep], ys[keep]


def edge(ax, x0: float, y0: float, x1: float, y1: float, theme: Theme, status: str) -> None:
    """One edge between two dots, coloured by the status of the dot it leads to."""
    color, dashed = theme.palette[STATUS_COLOR[status]], status != "done"
    xs, ys = curve(x0, y0, x1, y1) if y0 != y1 else (np.linspace(x0, x1, 60), np.full(60, y0))
    ax.plot(*trimmed(xs, ys), color=color, lw=LINE_W, solid_capstyle="round",
            dash_capstyle="round", linestyle=(0, (2, 1.5)) if dashed else "-",
            path_effects=OUTLINED)


def draw_edges(ax, theme: Theme) -> None:
    """Branch lines: main, then a fork into seg/det lanes and a merge back."""
    by_title = {m.title: m for m in MILESTONES}
    data = by_title["Prepare data"]
    deploy = by_title["Deploy to camera"]
    edge(ax, 0, 0, data.x, 0, theme, data.status)
    for lane in ("seg", "det"):
        nodes = [m for m in MILESTONES if m.lane == lane]
        y = LANE_Y[lane]
        edge(ax, data.x, 0, nodes[0].x, y, theme, nodes[0].status)
        for a, b in zip(nodes, nodes[1:]):
            edge(ax, a.x, y, b.x, y, theme, b.status)
        edge(ax, nodes[-1].x, y, deploy.x, 0, theme, deploy.status)


def draw_dot(ax, m: Milestone, theme: Theme) -> None:
    """Commit dot styled by status, with the title beside it."""
    color = theme.palette[STATUS_COLOR[m.status]]
    y = LANE_Y[m.lane]
    face = color if m.status == "done" else "none"
    # black ring under the coloured ring = outline on both sides of it
    ax.add_patch(plt.Circle((m.x, y), DOT_RADIUS, facecolor=face, edgecolor=OUTLINE, lw=7, zorder=3))
    ax.add_patch(plt.Circle((m.x, y), DOT_RADIUS, facecolor=face, edgecolor=color, lw=3.5, zorder=3))
    if m.status == "done":  # checkmark inside done dots
        r = DOT_RADIUS
        ax.plot([m.x - 0.45 * r, m.x - 0.1 * r, m.x + 0.5 * r], [y + 0.0 * r, y - 0.35 * r, y + 0.4 * r],
                color="white", lw=3.2, solid_capstyle="round", solid_joinstyle="round", zorder=4,
                path_effects=[pe.Stroke(linewidth=5, foreground=OUTLINE), pe.Normal()])
    # labels: above the seg lane, below the det lane, alternating on main
    if m.lane == "seg":
        ax.text(m.x, y + 0.32, m.title, ha="center", va="bottom", color=theme.text, fontsize=12,
                fontweight="bold", linespacing=1.2)
    elif m.lane == "det":
        ax.text(m.x, y - 0.32, m.title, ha="center", va="top", color=theme.text, fontsize=12,
                fontweight="bold", linespacing=1.2)
    else:
        ax.text(m.x, y - 0.32, m.title, ha="center", va="top", color=theme.text, fontsize=12,
                fontweight="bold")


def draw_legend(ax, theme: Theme, x: float, y: float) -> None:
    """Status legend: done / to do."""
    for i, (label, status) in enumerate([("done", "done"), ("to do", "todo")]):
        color = theme.palette[STATUS_COLOR[status]]
        cx = x + i * 1.1
        ax.add_patch(plt.Circle((cx, y), 0.08, facecolor=color if status == "done" else "none",
                                edgecolor=color, lw=2))
        ax.text(cx + 0.15, y, label, va="center", ha="left", color=theme.muted, fontsize=11)


def render(theme: Theme, out: Path) -> None:
    """Draw the roadmap with one theme on a transparent canvas and save it."""
    fig = plt.figure(figsize=(13.4, 4.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.75, 8.0)
    ax.set_ylim(-2.15, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_edges(ax, theme)
    for m in MILESTONES:
        draw_dot(ax, m, theme)
    draw_legend(ax, theme, 5.9, -2.0)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    out_dir = parser.parse_args().out_dir
    for name, theme in THEMES.items():
        render(theme, out_dir / f"roadmap-{name}.png")


if __name__ == "__main__":
    main()
