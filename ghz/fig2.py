"""Fig. 2, from out/states.json and the state jobs: the fidelity against the size, every shot kept, beside published
values, (a) without and (b) with readout mitigation; (c) the parity oscillation of the 100-qubit state.

    python -m ghz states fig2    # writes out/states.json, which the figure reads, and then out/fig2.pdf
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from . import fidelity, jobs, plot, readout
from .plot import FAINT, GRAY, INK2, ORANGE, PAPER, REFERENCE_LINE
from .states import DESIGNS, N, design_jobs

# Published GHZ fidelities with every shot kept, from their authors' papers and public data: (key in the paper's
# references, qubits, F, its error, platform, readout mitigated, the side of its label)
PUBLISHED = (
    ("mooney2021generation", 27, 0.546, 0.017, "superconducting", True, "above"),
    ("kam2024characterization", 32, 0.519, 0.014, "superconducting", True, "right"),
    ("kam2024characterization", 32, 0.219, 0.006, "superconducting", False, "right"),
    ("kumar2026quantum", 45, 0.5007, 0.0021, "superconducting", False, "below"),
    ("bao2024creating", 60, 0.595, 0.008, "superconducting", True, "above"),
    ("dasu2026computing", 94, 0.64, 0.02, "ions", False, "right"),
)
SHAPE = {"superconducting": "D", "ions": "^"}  # published marks, by platform
SIZE = {"D": 3.5, "^": 4.3}
OURS = "o"  # the shape of our points
HEIGHT, PANEL_Y, PANEL_HEIGHT = 196.0, 46.0, 132.0  # the layout, in TeX points
LOW, HIGH = 0.14, 0.89  # the range of F in (a) and in (b): one axis, so that a value and a slope read the same in both


def rows(states: dict) -> list:
    """The points of ours in (a) and (b), from out/states.json: {"n", "arm", "F", "F_raw"}, the smallest first. A
    row is one design."""
    return [{"n": row["n"], "arm": row["arms"][0], "F": row["F"], "F_raw": row["F_raw"]}
            for row in sorted(states["sizes"], key=lambda row: row["n"])]


def filled(color: str) -> dict:
    """A mark, filled. The panel's title, or the label of a trace, says if it is readout mitigated."""
    return {"markerfacecolor": color, "markeredgecolor": PAPER if color == ORANGE else color, "markeredgewidth": 0.4}


def sizes_panel(ax, ours: list, mitigated: bool, claim: tuple = (None, None)) -> None:
    """(a) or (b). ours: our rows, as `rows` gives them. No line joins them. mitigated: which fidelities the panel
    shows, ours and the published ones. claim: (qubits, side) of the paper's claim in this panel, its size labelled in
    orange at its point: "upper right" of the first point of that size, or "above" the top one. (None, None) for no
    label."""
    ax.axhline(0.5, **REFERENCE_LINE)
    if mitigated:  # (b) names the line; (a) shares its axis
        ax.annotate("$F = 1/2$", (1, 0.5), xycoords=("axes fraction", "data"), xytext=(0, -2),
                    textcoords="offset points", ha="right", va="top", color=INK2)
    per_unit = PANEL_HEIGHT * 72 / 72.27 / (HIGH - LOW)  # points of the page for a unit of F
    for _, qubits, F, error, platform, theirs, side in PUBLISHED:
        if theirs != mitigated:
            continue
        marker = SHAPE[platform]
        ax.errorbar(qubits, F, yerr=error, fmt="none", ecolor=FAINT, elinewidth=0.7, zorder=1)
        ax.plot(qubits, F, linestyle="none", marker=marker, markersize=SIZE[marker], zorder=2,
                **filled(GRAY))
        clear = 3 + error * per_unit  # clear of the error bar, in points
        offset, ha, va = {"above": ((0, clear), "center", "bottom"), "below": ((0, -clear), "center", "top"),
                          "right": ((5, 0), "left", "center")}[side]
        ax.annotate(str(qubits), (qubits, F), xytext=offset, textcoords="offset points", color=INK2, ha=ha, va=va)
    key = "F" if mitigated else "F_raw"
    n = [row["n"] for row in ours]  # each point at its own size: no point is moved
    F, error = np.array([row[key] for row in ours]).T
    ax.errorbar(n, F, yerr=error, fmt="none", ecolor=ORANGE, elinewidth=0.7, zorder=3)
    ax.plot(n, F, linestyle="none", marker=OURS, markersize=4.3, zorder=4, **filled(ORANGE))
    matched = [(x, f, e) for x, f, e in zip(n, F, error) if x == claim[0]]
    if matched and claim[1] == "above":
        top_x, top_f, top_e = max(matched, key=lambda p: p[1])
        clear = max(4.5, 3 + top_e * per_unit)
        ax.annotate(str(claim[0]), (top_x, top_f), xytext=(0, clear), textcoords="offset points",
                    ha="center", va="bottom", color=ORANGE, zorder=5)
    elif matched:  # "upper right"
        ax.annotate(str(claim[0]), (matched[0][0], float(np.mean([f for _, f, _ in matched]))),
                    xytext=(3, 3), textcoords="offset points", ha="left", va="bottom", color=ORANGE, zorder=5)
    ax.set_xlim(20, 120)
    ax.set_ylim(LOW, HIGH)
    ax.set_xticks([20, 40, 60, 80, 100, 120])
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("qubits in the GHZ state", labelpad=1.5)
    if mitigated:
        ax.tick_params(labelleft=False)  # (a) labels the axis that both share
    else:
        ax.set_ylabel("fidelity, every shot kept", labelpad=2)


def parity(job) -> tuple:
    """<Pi(theta_k)> of the 100-qubit late-joining design at its 2N + 2 angles theta_k = k pi / (N + 1), every shot
    kept: (raw, over prod_i s_i)."""
    arm = DESIGNS["late_joining"][0]
    places = sorted(job.find("ghz", n=N, arm=arm, setting="osc"), key=lambda i: job.labels[i]["k"])
    raw = np.array([np.mean(1 - 2 * (fidelity.kept(job, i, checks=False).sum(axis=1) % 2)) for i in places])
    scale = np.prod(readout.scales(job)[0][job.columns(job.design(arm, N)["ghz_qubits"])])
    return raw, raw / scale


def oscillation_panel(ax, states: dict) -> None:
    """(c): the two-day mean of each angle against N theta_k mod 2 pi, and the cosine of the coherence that the
    oscillation gives, with readout mitigation (solid) and raw (dashed). A label at the trough of each curve says which
    it is. <Pi(theta)> = C cos(N theta) has N periods in theta, and 2N + 2 angles are too few to draw them, so each
    point goes at N theta_k mod 2 pi. For even N, the 2N + 2 angles give N + 1 values of N theta_k mod 2 pi, two angles
    at each."""
    days = [jobs.Job(entry["job_id"]) for entry in design_jobs()]
    raw, mitigated = np.mean([parity(job) for job in days], axis=0)
    phases = (N * np.arange(2 * N + 2)) % (2 * N + 2) / (N + 1)  # N theta_k mod 2 pi, in units of pi
    fine = np.linspace(0, 2, 400)
    coherence = states["two_days"]["designs"]["late_joining"]["C_PO"][0]
    scale = states["two_days"]["calibration"]["scale"]
    for points, amplitude, mitigated in ((mitigated, coherence, True), (raw, coherence * scale, False)):
        ax.plot(fine, amplitude * np.cos(np.pi * fine), color=ORANGE, linewidth=0.9,
                linestyle="-" if mitigated else (0, (3, 1.6)))
        ax.plot(phases, points, linestyle="none", marker="o", markersize=1.9, alpha=0.8, **filled(ORANGE))
    ax.annotate("mitigated", (1, -coherence), xytext=(0, -6), textcoords="offset points", ha="center", va="top",
                color=INK2)
    ax.annotate("raw", (1, -coherence * scale), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                color=INK2)
    ax.axhline(0, **REFERENCE_LINE)
    ax.set_xlim(0, 2)
    ax.set_ylim(-0.85, 0.85)
    ax.set_xticks([0, 0.5, 1, 1.5, 2], labels=["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_yticks([-0.6, -0.3, 0, 0.3, 0.6], labels=["$-0.6$", "$-0.3$", "0", "0.3", "0.6"])
    ax.set_xlabel(r"$N\theta_k$ mod $2\pi$", labelpad=1.5)
    ax.set_ylabel(r"parity $\langle \Pi \rangle$", labelpad=1)


def draw():
    """The figure, from out/states.json."""
    states = plot.results("states")
    ours = rows(states)
    fig = plot.figure(HEIGHT)
    a = plot.axes(fig, 36, PANEL_Y, 146, PANEL_HEIGHT)
    b = plot.axes(fig, 200, PANEL_Y, 146, PANEL_HEIGHT)
    c = plot.axes(fig, 396, PANEL_Y, 112, PANEL_HEIGHT)
    plot.panel(a, "a", -36, "without readout mitigation")
    plot.panel(b, "b", 0, "with readout mitigation")
    plot.panel(c, "c", -36, "100 qubits")
    # the claims: in (a) the raw size, the largest above 1/2 by both estimators; in (b) the 100-qubit states,
    # labelled centered above the two 100-qubit designs
    raw_largest = (states.get("raw") or {}).get("largest", {}).get("both")
    sizes_panel(a, ours, mitigated=False, claim=(raw_largest, "upper right"))
    sizes_panel(b, ours, mitigated=True, claim=(N, "above"))
    oscillation_panel(c, states)

    def mark(marker: str, size: float, style: dict) -> Line2D:
        return Line2D([], [], linestyle="none", marker=marker, markersize=size, **style)
    entries = [(mark(OURS, 4.3, filled(ORANGE)), "ours"),
               (mark(SHAPE["superconducting"], 3.5, filled(GRAY)), "published, superconducting"),
                (mark(SHAPE["ions"], 4.3, filled(GRAY)), "published, ions")]
    plot.key_row(fig, entries, columnspacing=2.5, pad=0.35)
    return fig
