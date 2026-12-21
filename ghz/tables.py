"""The LaTeX lines of the bodies of the paper's tables: the rows, with \\hline between groups. Table I (the states of
each size) is in the main text; the others are in the appendices.
"""
from __future__ import annotations

from datetime import datetime

from . import fmt, jobs, readout
from .states import DESIGNS, RAW, SIZES

HLINE = r"\hline"
# The paper sets each column of decimal values as a siunitx S column, which aligns the values on the decimal point.
# An S column parses each cell as a number: it prints a plain "-" as a minus sign, and it needs text such as "---"
# in braces.
NONE = "{---}"  # a value that a reading does not have, in an S column
ROLES = {"phase": "Phase calibration", "state": "State certification", "size": "Sizes"}  # a job's label
LABELS = {  # a design of Fig. 1: its label in the per-day table
    "reference_barriers": "(a) Reference, with barriers",
    "reference": "(b) Reference, no barriers",
    "reference_tree": "(c) Reference tree, no checks",
    "late_joining": "(d) Late-joining tree",
}
CHECKED_LABEL = "Late-joining tree with checks"  # the design with checks of the same jobs (states.CHECKED)
POOLED = ("factorized_64", "factorized_all", "factorized_P", "no_hadamard_shift")  # the pooled readout tests


def n100(tag: str) -> str:
    """The N cell of a 100-qubit design, such as 100_M. \\rlap sets the subscript in a box of zero width, so it hangs in
    the gap after the right-aligned N column, and the last digit of 100 aligns with the last digit of the other
    sizes."""
    return rf"100\rlap{{$_{{\mathrm{{{tag}}}}}$}}"


def line(cells) -> str:
    return " & ".join(str(c) for c in cells) + r" \\"


def grouped(groups) -> list:
    """The lines of the groups, with \\hline between two groups."""
    out = []
    for group in groups:
        if out:
            out.append(HLINE)
        out.extend(group)
    return out


RUN = 4  # a job's sizes: a run of this many or more neighbours in Table I is written as a range


def size_table(states: dict) -> list:
    """Table I: one row for each design, every shot kept, in descending N, split into two blocks by search objective.
    The upper block lists the gate-and-idle designs (days 1 and 2); the lower block lists the readout-aware designs
    (day 3). The largest readout-aware design is no larger than the smallest gate-and-idle one, so the whole table
    is in descending N."""
    raw_arms = set(RAW.values())
    blocks = (
        ("Search on gate and idle errors", [r for r in states["sizes"] if r["arms"][0] not in raw_arms], "M"),
        ("Search including readout error", [r for r in states["sizes"] if r["arms"][0] in raw_arms], "U"),
    )

    def row(r: dict, tag: str) -> str:
        F_PO = fmt.paren(*r["F_PO"]) if "F_PO" in r else NONE
        F_PO_raw = fmt.paren(*r["F_PO_raw"]) if "F_PO_raw" in r else NONE
        n_cell = n100(tag) if r["n"] == 100 else r["n"]
        return line([n_cell, f"{r['tau']:.1f}", fmt.paren(*r["F_raw"]), F_PO_raw, f"{r['scale']:.3f}",
                     fmt.paren(*r["F"]), F_PO])

    groups = [[rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\",
               *(row(r, tag) for r in sorted(rows, key=lambda r: -r["n"]))]
              for title, rows, tag in blocks if rows]
    return grouped(groups)


def sizes_text(sizes) -> str:
    """The sizes of a job: "100, 111, 114", or "56--100" for a run of RUN or more neighbours in Table I."""
    order = sorted(n for n, _, _ in SIZES)
    runs = []
    for n in sorted(sizes):
        if runs and order.index(n) == order.index(runs[-1][-1]) + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return ", ".join(f"{run[0]}--{run[-1]}" if len(run) >= RUN else ", ".join(map(str, run)) for run in runs)


def job_table() -> list:
    """The jobs in Table II."""
    by_day = {}
    for entry in jobs.index():
        job = jobs.Job(entry["job_id"])
        ghz = len(job.find("ghz"))
        wait = 1e6 * job.labels[readout.places(job, readout.IDLE)[0]]["idle_s"]
        submitted = datetime.strptime(job.meta["submitted_utc"], "%Y%m%dT%H%M%SZ").strftime("%b %d %H:%M")
        by_day.setdefault(entry["day"], []).append(line([
            entry["day"], ROLES[entry["role"]], rf"\texttt{{{job.id}}}", submitted,
            sizes_text({n for n, _ in job.arms()}),
            f"{len(job.labels)} ({ghz}/{len(job.labels) - ghz})", f"{job.shots:,}".replace(",", r"\,"),
            f"{wait:.3f}"]))
    return grouped(by_day.values())


def per_day_table(states: dict) -> list:
    """Each design of Fig. 1, then the design with checks of the same jobs (`states.CHECKED`), and each other state
    of Table I, on each day. The other states are in three blocks: the day-1 Sizes job (111 and 114 qubits), the
    DFE-only state-certification repeats of 111 and 114 qubits on days 1 and 2, and the readout-aware designs of
    day 3. The last column is the fidelity with both calibration adjustments (`states.bounds`), for the readings whose
    job measured both calibration biases of that design: Fig. 1(d), the Sizes job and day 3."""
    def row(label, r, day, n, adjusted=None) -> str:
        F_PO = fmt.paren(*r["F_PO"]) if "F_PO" in r else NONE
        F_PO_raw = fmt.paren(*r["F_PO_raw"]) if "F_PO_raw" in r else NONE
        adjusted = adjusted or r.get("F_adjusted")
        return line([label, day, n, r["checks"], f"{r['tau']:.1f}", fmt.paren(*r["P"]), fmt.paren(*r["C"]),
                     fmt.paren(*r["F"]), F_PO, fmt.paren(*r["F_raw"]), F_PO_raw,
                     fmt.paren(*adjusted) if adjusted else NONE])
    designs = [[row(label if d["day"] == 1 else "", d["designs"][key], d["day"],
                    n100("M") if key == "late_joining" else 100,
                    d["calibration"]["F_adjusted"] if key == "late_joining" else None) for d in states["days"]]
               for key, label in LABELS.items()]
    checked = [d for d in states["days"] if "checked" in d]
    designs.append([row(CHECKED_LABEL if k == 0 else "", d["checked"], d["day"], 100) for k, d in enumerate(checked)])
    first, days = DESIGNS["late_joining"][0], {d["day"] for d in states["days"]}
    sizes_job, day3 = [], []
    for size in sorted(states["sizes"], key=lambda s: s["n"]):
        for r in size["readings"]:
            if r["arm"] == first:
                continue
            if r["day"] in days:
                sizes_job.append(row("Late-joining tree (Sizes)", r, r["day"], size["n"]))
            else:
                n_cell = n100("U") if size["n"] == 100 else size["n"]
                day3.append(row("Late-joining tree", r, r["day"], n_cell))
    repeats = [row("Late-joining tree (state)" if k == 0 else "", r, r["day"], rep["n"])
               for rep in sorted(states.get("repeats", []), key=lambda s: s["n"])
               for k, r in enumerate(rep["readings"])]
    return grouped([sum(designs, []), *(block for block in (sizes_job + repeats, day3) if block)])


def readout_table(states: dict) -> list:
    """The checks of the readout calibration of Fig. 1(d), the 114-qubit state, and the largest design of each job
    of `states.RAW`, in that job."""
    def row(label, scale, cal) -> str:
        def test(key, digits, factor=1):
            return fmt.paren(factor * cal[key][0], factor * cal[key][1], digits)
        return line([label, f"{scale:.3f}", test("factorized_64", 2, 100), test("factorized_all", 1, 100),
                     test("factorized_P", 4), f"{cal['detection_min']:.3f}", test("excitation_bound", 4), test("no_hadamard_shift", 3),
                     fmt.paren(*cal["no_hadamard_P"]), fmt.paren(*cal["F_adjusted"]),
                     f"{100 * cal['bias_to_half']:.2f}/{100 * cal['bias_to_half_adjusted']:.2f}"])
    two = states["two_days"]["calibration"]
    pooled = {**two, **{key: [two[key]["mean"], two[key]["error"]] for key in POOLED}}
    days = [row(f"Day {d['day']}", d["designs"]["late_joining"]["scale"], d["calibration"]) for d in states["days"]]
    sizes = [row("114q", r["scale"], r) for s in states["sizes"] if s["n"] == 114 for r in s["readings"]]
    raw_arms = set(RAW.values())
    raw_rows = [row(r"$100_{\mathrm{U}}$" if s["n"] == 100 else f"{s['n']}q", r["scale"], r)
                for s in sorted(states["sizes"], key=lambda s: s["n"]) for r in s["readings"]
                if r["arm"] in raw_arms and "factorized_all" in r]
    days.append(row("Pooled", two["scale"], pooled))
    return grouped([block for block in (days, sizes, raw_rows) if block])


def rows(states: dict) -> dict:
    """{table label: the lines of its body}, in the order of the paper's files."""
    assert list(LABELS) == list(DESIGNS)
    return {"tab:sizes": size_table(states), "tab:sm-jobs": job_table(), "tab:sm-perday": per_day_table(states),
            "tab:sm-readout": readout_table(states)}
