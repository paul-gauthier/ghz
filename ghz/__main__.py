"""Reproduce the measured results, table rows and figures from data/.

    python -m ghz               # every step
    python -m ghz fig2 check    # the named steps alone, from the results that out/ holds after a full run

The steps, in order: states (out/states.json); numbers (out/numbers.tex, the paper's number macros); tables
(out/tables.tex, the rows of the paper's tables); fig1, fig2 (out/<step>.pdf); check (numbers.tex and tables.tex
against expected/, the paper's values).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

from . import fig1, fig2, jobs, plot, states, tables
from .plot import OUT

EXPECTED = Path(__file__).resolve().parent.parent / "expected"
FIGURES = {"fig1": fig1, "fig2": fig2}
STEPS = ("states", "numbers", "tables", *FIGURES, "check")


def numbers() -> str:
    """The text of numbers.tex: one macro a line."""
    macros = states.macros(plot.results("states"))
    return "".join(f"\\newcommand{{\\{name}}}{{{text}}}\n" for name, text in macros.items())


def table_rows() -> str:
    """The text of tables.tex: for each table, a comment line with its label, then its rows."""
    rows = tables.rows(plot.results("states"))
    return "\n".join(f"% {label}\n" + "".join(line + "\n" for line in lines) for label, lines in rows.items())


def check() -> bool:
    """Compare out/numbers.tex and out/tables.tex with expected/. -> true if none differs."""
    for name in ("numbers", "tables"):
        if not (OUT / f"{name}.tex").exists():
            sys.exit(f"out/{name}.tex is missing. Run this first: python -m ghz {name}")
    macro = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", re.M)
    here, paper = (dict(macro.findall((folder / "numbers.tex").read_text())) for folder in (OUT, EXPECTED))
    different = [f"  \\{name}: {paper.get(name)} in the paper, {text} here"
                 for name, text in here.items() if paper.get(name) != text]
    print(f"numbers.tex: {len(here)} macros, {len(different)} differ from the paper", *different, sep="\n")
    absent = sorted(set(paper) - set(here))
    if absent:
        print("  not computed here:", " ".join(absent))
    here, paper = ((folder / "tables.tex").read_text().splitlines() for folder in (OUT, EXPECTED))
    rows = [f"  the paper: {a}\n  here:      {b}" for a, b in zip(paper, here) if a != b]
    if len(here) != len(paper):
        rows.append(f"  {len(paper)} lines in the paper, {len(here)} here")
    print(f"tables.tex: {len(here)} lines, {len(rows)} differ from the paper", *rows, sep="\n")
    return not different and not absent and not rows


def main(steps: list) -> None:
    if set(steps) - set(STEPS):
        sys.exit(f"The steps are: {' '.join(STEPS)}")
    steps = [step for step in STEPS if not steps or step in steps]
    if jobs.missing():
        sys.exit(f"data/jobs/ lacks {len(jobs.missing())} of the {len(jobs.index())} job folders. "
                 "Unzip jobs.zip in this folder (see README.md).")
    if set(steps) & set(FIGURES) and not shutil.which("latex"):
        sys.exit("The figures need LaTeX: the program `latex` is not on the PATH.")
    OUT.mkdir(exist_ok=True)
    same = True
    for step in steps:
        print(f"--- {step}", flush=True)
        if step == "states":
            (OUT / "states.json").write_text(json.dumps(states.analyse(), indent=1) + "\n")
        elif step == "numbers":
            (OUT / "numbers.tex").write_text(numbers())
        elif step == "tables":
            (OUT / "tables.tex").write_text(table_rows())
        elif step in FIGURES:
            plot.save(FIGURES[step].draw(), OUT / f"{step}.pdf")
        else:
            same = check()
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
