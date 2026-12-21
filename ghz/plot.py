"""The figures' shared style, and `save`. Layouts are in TeX points; marks, lines and text offsets in points of 1/72
inch. The text needs `latex`, `kpsewhich` and the packages that matplotlib's `text.usetex` loads.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pypdfium2  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

OUT = Path(os.environ.get("GHZ_OUT", Path(__file__).resolve().parent.parent / "out"))  # GHZ_OUT: another folder
PT = 1 / 72.27  # a TeX point, in inches
TEXT_WIDTH = 510 * PT  # the paper's \textwidth

# Orange: our late-joining tree; blue: the breadth-first reference trees; gray: published values.
ORANGE, BLUE, GRAY = "#eb6834", "#2a78d6", "#8a8983"
INK, INK2, GRID, FAINT, PAPER = "#0b0b0b", "#52514e", "#d9d8d4", "#bdbcb6", "#ffffff"
REFERENCE_LINE = {"color": GRID, "linewidth": 0.6}  # F = 1/2, zero

plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "lines.linewidth": 1.1, "axes.spines.top": False, "axes.spines.right": False,
})


def results(step: str) -> dict:
    """out/<step>.json."""
    path = OUT / f"{step}.json"
    if not path.exists():
        sys.exit(f"out/{step}.json is missing. Run this first: python -m ghz {step}")
    return json.loads(path.read_text())


def figure(height: float):
    return plt.figure(figsize=(TEXT_WIDTH, height * PT))


def axes(fig, x: float, y: float, width: float, height: float):
    """An axes, from its lower left corner and size."""
    full_width, full_height = fig.get_size_inches() / PT
    return fig.add_axes([x / full_width, y / full_height, width / full_width, height / full_height])


def panel(ax, letter: str, dx: float, title: str = "") -> None:
    """The panel's letter, and its title if any, above the axes, the left edge dx from them."""
    ax.annotate(f"({letter}) {title}".strip(), (0, 1), xycoords="axes fraction", xytext=(dx, 4),
                textcoords="offset points", ha="left", va="bottom", color=INK)


def key_row(fig, entries: list, columnspacing: float, pad: float) -> None:
    """One row of keys along the bottom. entries: (a handle or a tuple of them, text), or None for a rule."""
    rule = (Line2D([], [], linestyle="none", marker="|", markersize=9, markeredgecolor=FAINT, markeredgewidth=0.8), "")
    marks, texts = zip(*(rule if entry is None else entry for entry in entries))
    fig.legend(marks, texts, loc="lower center", bbox_to_anchor=(0.5, 2 * PT / fig.get_figheight()),
               ncol=len(marks), frameon=False, borderpad=0, handletextpad=0.4, columnspacing=columnspacing,
               handlelength=2.1, handler_map={tuple: HandlerTuple(ndivide=None, pad=pad)})


DPI = 1200  # of the image in which `ink_box` looks for the ink
MARGIN = 0.5  # of that image around the canvas, in inches
TOLERANCE = 0.04 * PT  # of the width of the ink


def ink_box(fig) -> tuple:
    """(left, bottom, right, top) of the non-white pixels of the figure's PDF, in inches from the canvas's corner."""
    box = Bbox.from_extents(-MARGIN, -MARGIN, *(fig.get_size_inches() + MARGIN))
    pdf = io.BytesIO()
    fig.savefig(pdf, format="pdf", bbox_inches=box)
    image = pypdfium2.PdfDocument(pdf.getvalue())[0].render(scale=DPI / 72, grayscale=True).to_numpy()
    ink = image.reshape(image.shape[:2]) < 255
    columns, rows = np.flatnonzero(ink.any(axis=0)), np.flatnonzero(ink.any(axis=1))
    # A pixel is not exactly 1 / DPI, so an edge is a share of the image's size
    left, right = np.array([columns[0], columns[-1] + 1]) / ink.shape[1] * box.width - MARGIN
    bottom, top = (1 - np.array([rows[-1] + 1, rows[0]]) / ink.shape[0]) * box.height - MARGIN
    return left, bottom, right, top


def save(fig, path: Path) -> None:
    """Write the figure as a PDF page cut to its ink, after every axes is widened about the middle by one factor
    until the ink is as wide as the paper's text."""
    places = {ax: ax.get_position(original=True).bounds for ax in fig.axes}
    stretch, narrow, wide = 1.0, None, None  # narrow, wide: factors that leave the ink too narrow, too wide
    for _ in range(30):
        for ax, (x, y, width, height) in places.items():
            ax.set_position([0.5 + stretch * (x - 0.5), y, stretch * width, height])
        left, bottom, right, top = ink_box(fig)
        if abs(right - left - TEXT_WIDTH) < TOLERANCE:
            break
        narrow, wide = (stretch, wide) if right - left < TEXT_WIDTH else (narrow, stretch)
        # Halfway once both are known, so as not to hop over the nearest pixel
        stretch = (narrow + wide) / 2 if narrow and wide else stretch * TEXT_WIDTH / (right - left)
    else:
        raise RuntimeError(f"{path.name}: the ink did not reach the width of the text")
    path.parent.mkdir(exist_ok=True)
    page = Bbox.from_extents(left, bottom, left + TEXT_WIDTH, top)
    fig.savefig(path, bbox_inches=page)
    plt.close(fig)
