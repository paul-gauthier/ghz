"""Fig. 1, from the compiled circuits of the day-1 state-certification job (timing.py), with each design's two-day
fidelity from out/states.json.

    python -m ghz states fig1    # writes out/states.json, which the figure reads, and then out/fig1.pdf
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox, ScaledTranslation, TransformedBbox

from . import fmt, jobs, plot, timing
from .plot import BLUE, INK, ORANGE, PAPER, PT
from .states import DESIGNS, N

COLUMNS, ROWS = 10, 12  # qubit q is at column q % COLUMNS and row q // COLUMNS
PANELS = (  # (letter, tree, short subtitle for the blog, design, a barrier follows each layer)
    ("a", "Breadth-first", "lockstep + checks", "reference_barriers", True),
    ("b", "Breadth-first", "ALAP + checks", "reference", False),
    ("c", "Breadth-first", "ALAP, no checks", "reference_tree", False),
    ("d", "Late-joining", "ALAP (this work)", "late_joining", False),
)
UNIT = r"qubit$\cdot\mu$s"

# The layout, in TeX points.
HEIGHT = 209.0
CHIP_X, CHIP_Y, CHIP_WIDTH = (0.0, 91.0, 182.0, 273.0), 73.0, 81.0
CHIP_HEIGHT = CHIP_WIDTH * (ROWS + 0.2) / (COLUMNS + 0.2)
# The marks of a chip panel, in points of 1/72 inch.
STEP = 72 * PT * CHIP_WIDTH / (COLUMNS + 0.2)  # one step of the lattice
DISC = 3.55  # a qubit's diameter
ROOT_CENTER = 1.9
BAND = 2.1  # the width of a gate of the tree
SHADE_STEP = 2.0  # the largest change of CIE L* from one flat piece of a gate to the next
OUTLINE, OUTLINE_WIDTH = "#9c9b96", 0.26
GAP = BAND / 2 + OUTLINE_WIDTH + 0.25  # half the length of a barrier's white gap
CHECK_WIDTH, ANCILLA, ANCILLA_EDGE = 0.95, 3.25, 0.75  # a check's gate; the side and the outline of its ancilla
DOT = {"linestyle": "none", "marker": "o", "markeredgecolor": "none"}


def tint(color: str, share: float) -> tuple:
    """The color mixed with white."""
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


CURVES = (  # of (e), for each panel: (line style, line color, line width, fill)
    ((0, (1.0, 1.3)), BLUE, 1.05, tint(BLUE, 0.130)),
    ((0, (2.6, 1.6)), BLUE, 1.05, tint(BLUE, 0.259)),
    ((0, (5.5, 1.8)), BLUE, 1.05, tint(BLUE, 0.388)),
    ("-", "#c4572b", 1.1, tint(ORANGE, 0.612)),
)


def design(job, arm: str) -> dict:
    """{"time": {qubit: t_i in microseconds}; "ancilla_time": the same for the check ancillas; "tree": `timing.tree`;
    "checks": the qubit pairs of the check gates; "root"; "layers": the depth in CZ gates, check gates included}."""
    info = job.design(arm, N)
    state = info["ghz_qubits"]
    circuit = job.circuits[job.find("ghz", n=N, arm=arm)[0]]
    checks = [pair for gate, pair, _, _ in timing.schedule(circuit) if gate == "cz" and not set(pair) <= set(state)]
    ancillas = sorted({q for pair in checks for q in pair} - set(state))
    return {"time": timing.waits(job, arm, N), "ancilla_time": timing.waits(job, arm, N, ancillas),
            "tree": timing.tree(circuit, state, info["root"]), "checks": checks, "root": info["root"],
            "layers": timing.layers(circuit, state + ancillas)}


def gray_ramp() -> LinearSegmentedColormap:
    """A warm gray ramp, linear in CIE L* from white to L* = 12."""
    luminance = ((np.linspace(100.0, 12.0, 256) + 16) / 116) ** 3
    v = 1.055 * luminance ** (1 / 2.4) - 0.055  # sRGB
    warm = 4 * v * (1 - v)
    return LinearSegmentedColormap.from_list("time", np.column_stack([v, v - 0.004 * warm, v - 0.022 * warm]))


def lightness(color) -> float:
    """CIE L* of an sRGB color."""
    v = np.array(to_rgb(color))
    y = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92) @ [0.2126, 0.7152, 0.0722]
    return float(116 * np.cbrt(y) - 16 if y > 0.008856 else 903.3 * y)


def band(start, end, disc: float, shade) -> LineCollection:
    """A gate of the tree, in flat pieces of at most SHADE_STEP. shade(m): the color at the share m of the way between
    the discs' edges; disc: a disc's radius. Each piece runs on to the far end, under the pieces after it, so that no
    gap shows between two pieces."""
    start, end = np.array(start, float), np.array(end, float)
    pieces = max(1, int(np.ceil(abs(lightness(shade(0.0)) - lightness(shade(1.0))) / SHADE_STEP)))
    edge = disc / float(np.hypot(*(end - start)))
    cuts = [0.0, *(edge + (1 - 2 * edge) * np.arange(1, pieces) / pieces)]
    return LineCollection([(start + cut * (end - start), end) for cut in cuts],
                          colors=[shade((k + 0.5) / pieces) for k in range(pieces)], linewidths=BAND, capstyle="butt",
                          zorder=2)


def segments(ax, pairs: list, **style) -> None:
    """The segments between the pairs of points, as one path."""
    if pairs:
        ax.plot(*np.array([p for a, b in pairs for p in (a, b, (np.nan, np.nan))]).T, solid_capstyle="butt", **style)


def chip(ax, d: dict, shade, barriers: bool) -> None:
    """One design on the lattice. shade(t): the color for t_i = t. barriers: a white gap across each gate."""
    at = {q: (q % COLUMNS, -(q // COLUMNS)) for q in range(COLUMNS * ROWS)}
    time = d["time"]
    ax.set_xlim(-0.6, COLUMNS - 0.4)
    ax.set_ylim(0.4 - ROWS, 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    segments(ax, [(at[a], at[b]) for a, b in d["tree"]], color=OUTLINE, linewidth=BAND + 2 * OUTLINE_WIDTH, zorder=1)
    ax.plot(*zip(*(at[q] for q in time)), markersize=DISC + 2 * OUTLINE_WIDTH, markerfacecolor=OUTLINE, zorder=1, **DOT)
    gaps = []
    for a, b in d["tree"]:
        ax.add_collection(band(at[a], at[b], DISC / 2 / STEP, lambda m: shade(time[a] + m * (time[b] - time[a]))))
        (xa, ya), (xb, yb), gap = at[a], at[b], GAP / STEP
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        gaps.append(((mx, my - gap), (mx, my + gap)) if ya == yb else ((mx - gap, my), (mx + gap, my)))
    if barriers:
        segments(ax, gaps, color=PAPER, linewidth=0.6, zorder=2.5)
    for q, t in time.items():
        ax.plot(*at[q], markersize=DISC, markerfacecolor=shade(t), zorder=3, **DOT)
    segments(ax, [(at[a], at[b]) for a, b in d["checks"]], color=OUTLINE, linewidth=CHECK_WIDTH, zorder=2.6)
    for q, t in d["ancilla_time"].items():
        ax.plot(*at[q], marker="s", markersize=ANCILLA, markerfacecolor=shade(t), markeredgecolor=OUTLINE,
                markeredgewidth=ANCILLA_EDGE, zorder=3.2)
    ax.plot(*at[d["root"]], marker="o", markersize=DISC, markerfacecolor="none", markeredgecolor=INK,
            markeredgewidth=0.35, zorder=4)
    ax.plot(*at[d["root"]], markersize=ROOT_CENTER, markerfacecolor=PAPER, zorder=5, **DOT)


class Key:
    """A legend key: draw(x, y, width, height) gives its artists for its box; cut clips them to the box."""

    def __init__(self, draw, cut: bool = False):
        self.draw, self.cut = draw, cut

    @staticmethod
    def legend_artist(legend, key, fontsize, box):
        x, y, width, height = -box.xdescent, -box.ydescent, box.width, box.height
        inside = TransformedBbox(Bbox.from_bounds(x, y - 10, width, height + 20), box.get_transform())
        artists = key.draw(x, y, width, height)
        for artist in artists:
            artist.set_transform(box.get_transform())
            if key.cut:
                artist.set_clip_box(inside)
            box.add_artist(artist)
        return artists[0]


def check_key(x, y, width, height) -> list:
    """The key for a check."""
    y += height / 2
    return [Line2D([x + 1, x + width - 1], [y, y], color=OUTLINE, linewidth=CHECK_WIDTH, solid_capstyle="butt"),
            Line2D([x + width / 2], [y], linestyle="none", marker="s", markersize=ANCILLA, markerfacecolor=PAPER,
                   markeredgecolor=OUTLINE, markeredgewidth=ANCILLA_EDGE)]


def barrier_key(left, right):
    """The key for a barrier: a gate with its gap, between qubits in the shades `left` and `right`."""
    left, right = np.array(left), np.array(right)

    def draw(x, y, width, height) -> list:
        y += height / 2
        ends = [x, x + width], [y, y]
        return [Line2D(*ends, color=OUTLINE, linewidth=BAND + 2 * OUTLINE_WIDTH, solid_capstyle="butt"),
                Line2D(*ends, markersize=DISC + 2 * OUTLINE_WIDTH, markerfacecolor=OUTLINE, **DOT),
                band((x, y), (x + width, y), DISC / 2, lambda m: left + m * (right - left)),
                Line2D([x], [y], markersize=DISC, markerfacecolor=left, **DOT),
                Line2D([x + width], [y], markersize=DISC, markerfacecolor=right, **DOT),
                Line2D([x + width / 2] * 2, [y - GAP, y + GAP], color=PAPER, linewidth=0.6, solid_capstyle="butt")]
    return draw


def area_key(style, color, linewidth, fill):
    """The key for a curve of (e)."""
    def draw(x, y, width, height) -> list:
        top = y + height - 0.5
        return [Rectangle((x, y + 0.5), width, height - 1, facecolor=fill, edgecolor="none"),
                Line2D([x, x + width], [top, top], color=color, linestyle=style, linewidth=linewidth)]
    return draw


def draw():
    job = jobs.Job(jobs.index(day=1, role="state")[0]["job_id"])
    measured = plot.results("states")["two_days"]["designs"]
    designs = [design(job, DESIGNS[row][0]) for *_, row, _ in PANELS]
    taus = [sum(d["time"].values()) for d in designs]
    longest = max(max(d["time"].values()) for d in designs)
    ramp = gray_ramp()
    fig = plot.figure(HEIGHT)
    # (a)-(d)
    for x, (letter, kind, _, row, barriers), d, tau in zip(CHIP_X, PANELS, designs, taus):
        ax = plot.axes(fig, x, CHIP_Y, CHIP_WIDTH, CHIP_HEIGHT)
        chip(ax, d, lambda t: ramp(t / longest), barriers)
        checks = len(d["ancilla_time"])
        schedule = "Lockstep" if barriers else "ALAP"
        check_label = f"{checks} checks" if checks else "No checks"
        for text, corner, offset, ha, va in (
                (f"({letter})", (0, 1), (0, 23), "left", "bottom"),
                (schedule, (0.5, 1), (0, 23), "center", "bottom"),
                (check_label, (0.5, 1), (0, 13), "center", "bottom"),
                (f"{kind} tree", (0.5, 1), (0, 3), "center", "bottom"),
                (f"{d['layers']} layers", (0.5, 0), (0, -1), "center", "top"),
                (f"{tau:.0f} {UNIT}", (0.5, 0), (0, -12), "center", "top"),
                (f"$F = {fmt.paren(*measured[row]['F'])}$", (0.5, 0), (0, -23), "center", "top")):
            ax.annotate(text, corner, xycoords="axes fraction", xytext=offset, textcoords="offset points", ha=ha,
                        va=va, color=INK)
    # the scale of the shades, under (a), in flat pieces that overlap as in `band`
    bar = plot.axes(fig, 4, 23, 92, 5)
    steps = int(np.ceil(2 * lightness(ramp(0.0)) / SHADE_STEP))
    for k in range(steps):
        bar.axvspan(k / steps * longest, longest, color=ramp((k + 0.5) / steps), linewidth=0, zorder=0)
    bar.set_xlim(0, longest)
    bar.spines[:].set(visible=True, linewidth=0.4)
    bar.tick_params(length=2)
    bar.set_xticks([0, 0.5, 1, 1.5, 2], labels=["0", "0.5", "1", "1.5", "2"])
    bar.set_yticks([])
    bar.set_xlabel(r"idle time in state $t_i$ ($\mu$s)", labelpad=1.0)
    # the keys under (b)-(d)
    root = (Line2D([], [], markersize=DISC, markerfacecolor=ramp(0.75), **DOT),
            Line2D([], [], linestyle="none", marker="o", markersize=DISC, markerfacecolor="none",
                   markeredgecolor=INK, markeredgewidth=0.35),
            Line2D([], [], markersize=ROOT_CENTER, markerfacecolor=PAPER, **DOT))
    under_c = fig.axes[2].transAxes + ScaledTranslation(4.5 / 72, -(CHIP_Y - 21) / 72, fig.dpi_scale_trans)
    fig.axes[2].legend([root, Key(check_key), Key(barrier_key(ramp(0.62), ramp(0.38)), cut=True)],
                       ["root", "check ancilla", "layer barrier"], loc="center", bbox_to_anchor=(0.5, 0),
                       bbox_transform=under_c, ncol=3, frameon=False, handletextpad=0.45, columnspacing=1.5,
                       borderpad=0, handlelength=2.0, handler_map={tuple: HandlerTuple(ndivide=1, pad=0), Key: Key})
    # (e)
    ax = plot.axes(fig, 386, 30, 116, CHIP_Y + CHIP_HEIGHT - 30)
    ax.annotate("(e)", (0, 1), xycoords="axes fraction", xytext=(-34, 23), textcoords="offset points", ha="left",
                va="bottom", color=INK)
    sorted_times(ax, designs, taus, r"$\mu$s", UNIT)
    return fig


def sorted_times(ax, designs: list, taus: list, micro: str, unit: str) -> None:
    """(e): the idle times t_i of each design, longest first, one bar of width 1 a qubit, so that the area under a
    curve is its tau. micro: the text of "μs"; unit: that of tau's unit."""
    edges = np.arange(N + 1) + 0.5
    times = [np.sort(list(d["time"].values()))[::-1] for d in designs]
    for t, (*_, fill) in zip(times, CURVES):
        ax.stairs(t, edges, fill=True, color=fill, linewidth=0)
    for t, (style, color, linewidth, _) in zip(times, CURVES):
        ax.stairs(t, edges, baseline=None, color=color, linewidth=linewidth, linestyle=style)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, max(t[0] for t in times) * 1.04)
    ax.set_xticks([1, 50, 100])
    ax.set_yticks([0, 0.5, 1, 1.5, 2], labels=["0", "0.5", "1", "1.5", "2"])
    ax.set_xlabel("qubit, longest idle first", labelpad=2)
    ax.set_ylabel(f"idle time $t_i$ ({micro})", labelpad=2)
    key = ax.legend([Key(area_key(*look)) for look in CURVES],
                    [f"({letter}) {tau:.0f}" for (letter, *_), tau in zip(PANELS, taus)], loc="upper right",
                    frameon=False, title=rf"$\tau$ ({unit})", alignment="left", borderpad=0, borderaxespad=0.28,
                    labelspacing=0.28, handlelength=2.1, handletextpad=0.4, handler_map={Key: Key})
    key.get_title().set_color(INK)
