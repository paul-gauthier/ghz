"""The split of the gain in ln F from the design of Fig. 1(c) to that of Fig. 1(d) (Appendix A, "Design search").

The step changes two things: the couplers of the tree, and the tree's shape, which sets tau. The split reads:
- the couplers: a Stim simulation of each design's tree with no error but that of its CZ gates (`gate_only`). Both
  trees have 99 CZ gates, so the two differ only in which couplers they use. The gain is ln of the ratio of the two
  designs' simulated F, each the mean of days 1 and 2;
- tau: the rate k at which ln F rises as tau falls, times the fall in tau over the step. k is the gain in ln F from
  Fig. 1(a) to 1(b) over the fall in tau. That step removes the barriers and keeps the qubits, the tree and the CZ
  gates, so it changes only the timing;
- the rest: the measured gain in ln F less those two.
Every F and tau here is a two-day mean of `states.analyse`.
"""
from __future__ import annotations

import numpy as np
import stim

from . import fmt, jobs, stats, timing

DEPOLARIZING = 1.25  # an average gate error e of two qubits is a depolarizing probability of (d + 1) / d e, d = 4
SHOTS, SEED = 1_000_000, 20261212  # of the Stim simulation
# `gate_only` against `first_order`: the largest difference in F. The simulation's own error is about 0.0005, and the
# terms of second order in the CZ errors, which `first_order` leaves out, are about 0.001 for these trees.
FIRST_ORDER = 0.005
STEP = ("reference_tree", "late_joining")  # the rows of states.DESIGNS: Fig. 1(c) and Fig. 1(d)
TIMING = ("reference_barriers", "reference")  # Fig. 1(a) and Fig. 1(b): the step that changes only the timing
WORDS = {"a quarter": 1 / 4, "a third": 1 / 3, "half": 1 / 2, "two-thirds": 2 / 3, "three-quarters": 3 / 4}


def gate_only(tree: list, root: int, cz: dict) -> list:
    """[F, its error] of the GHZ state that `tree`, [(parent, child)] in the circuit's order, prepares from `root`,
    with a two-qubit depolarizing channel after each CNOT at DEPOLARIZING times the coupler's CZ error and no other
    error. The channel commutes with every gate on its own two qubits, so the single-qubit gates that make a CNOT
    from a CZ do not change the result. F is the share of shots in which every stabilizer of the state reads +1: Z
    of the root times Z of each other qubit, and the product of X on every qubit."""
    circuit = stim.Circuit()
    circuit.append("H", [root])
    for parent, child in tree:
        circuit.append("CX", [parent, child])
        circuit.append("DEPOLARIZE2", [parent, child], DEPOLARIZING * cz[tuple(sorted((parent, child)))])
    qubits = [root] + [child for _, child in tree]
    for q in qubits[1:]:
        circuit.append("MPP", [stim.target_z(root), stim.target_combiner(), stim.target_z(q)])
        circuit.append("DETECTOR", [stim.target_rec(-1)])
    targets = [t for q in qubits for t in (stim.target_x(q), stim.target_combiner())][:-1]
    circuit.append("MPP", targets)
    circuit.append("DETECTOR", [stim.target_rec(-1)])
    fired = circuit.compile_detector_sampler(seed=SEED).sample(SHOTS, bit_packed=True)
    F = float(1 - np.count_nonzero(fired.any(axis=1)) / SHOTS)
    return [F, float(np.sqrt(F * (1 - F) / SHOTS))]


def first_order(tree: list, cz: dict) -> float:
    """The gate-only F to first order in the CZ errors: the known-answer check of `gate_only` in `gates`. After a
    CNOT the only
    two-qubit Paulis on its pair that leave the state as it is are those of its stabilizers: II and ZZ, and also XX
    and YY for the first CNOT, whose state has only two qubits. So a depolarizing probability p harms with 12/15 p
    at the first CNOT and 14/15 p at each other."""
    harm = [(12 if k == 0 else 14) / 15 * DEPOLARIZING * cz[tuple(sorted(edge))] for k, edge in enumerate(tree)]
    return float(np.prod([1 - h for h in harm]))


def design_tree(job, arm: str, n: int = 100) -> tuple:
    """(the tree [(parent, child)], its root) of a design, from its first Z-setting circuit. ValueError if the tree
    does not join every qubit of the design once."""
    info = job.design(arm, n)
    circuit = job.circuits[job.find("ghz", n=n, arm=arm, setting="z")[0]]
    tree = timing.tree(circuit, info["ghz_qubits"], info["root"])
    if sorted([info["root"]] + [child for _, child in tree]) != sorted(int(q) for q in info["ghz_qubits"]):
        raise ValueError(f"the tree of {arm} in {job.id} does not join each of its qubits once")
    return tree, info["root"]


def gates(entries: list, arms: dict) -> dict:
    """{row: {"F": [mean, error] of the gate-only F over the days, "days": [{"job", "F"}]}} for each row of `arms`,
    {row: arm}, in the state jobs of `entries`. ValueError if `gate_only` and `first_order` differ by more than
    FIRST_ORDER."""
    out = {}
    for row, arm in arms.items():
        days = []
        for entry in entries:
            job = jobs.Job(entry["job_id"])
            tree, root = design_tree(job, arm)
            F = gate_only(tree, root, job.vendor["cz"])
            if abs(F[0] - first_order(tree, job.vendor["cz"])) > FIRST_ORDER:
                raise ValueError(f"the gate-only F of {arm} in {job.id} is not that of the first-order check")
            days.append({"job": job.id, "F": F})
        out[row] = {"F": stats.mean_of_days([d["F"] for d in days]), "days": days}
    return out


def gain(designs: dict, before: str, after: str) -> list:
    """[ln F of `after` less ln F of `before`, its error], with the two designs' errors taken as independent. They
    share each job's readout calibration, which would make the true error smaller."""
    (F_0, error_0), (F_1, error_1) = designs[before]["F"], designs[after]["F"]
    return [float(np.log(F_1 / F_0)), float(np.hypot(error_0 / F_0, error_1 / F_1))]


def analyse(entries: list, designs: dict, arms: dict) -> dict:
    """The split. entries: the state jobs of days 1 and 2; designs: the two-day means of states.analyse; arms: {row:
    arm} of states.DESIGNS. -> {"gates": `gates`, "k": [the rise of ln F per qubit-us of tau removed, its error],
    "tau_fall", "ln_F": [the measured gain, its error], "ln_gates", "ln_tau", "rest"}."""
    ln_timing = gain(designs, *TIMING)
    timing_fall = designs[TIMING[0]]["tau"] - designs[TIMING[1]]["tau"]
    k = [ln_timing[0] / timing_fall, ln_timing[1] / timing_fall]
    before, after = STEP
    gate_rows = gates(entries, {row: arms[row] for row in STEP})
    ln_F = gain(designs, before, after)
    tau_fall = designs[before]["tau"] - designs[after]["tau"]
    ln_gates = float(np.log(gate_rows[after]["F"][0] / gate_rows[before]["F"][0]))
    ln_tau = float(k[0] * tau_fall)
    return {"gates": gate_rows, "k": [float(v) for v in k], "tau_fall": float(tau_fall), "ln_F": ln_F,
            "ln_gates": ln_gates, "ln_tau": ln_tau, "rest": float(ln_F[0] - ln_gates - ln_tau)}


def words(share: float) -> str:
    """A share as the text reads it after "about": the nearest of WORDS within two percentage points, or else a
    percentage to the nearest ten. The error of the measured gain is about 15% of it, so a share is not known to
    better than about ten points."""
    name, value = min(WORDS.items(), key=lambda item: abs(item[1] - share))
    return name if abs(value - share) <= 0.02 else f"{10 * round(10 * share):.0f}\\%"


def macros(split: dict) -> dict:
    """The text of this module's macros."""
    k, k_error = split["k"]
    return {"StepLnF": fmt.paren(*split["ln_F"], 3), "StepLnGates": fmt.fixed(split["ln_gates"], 3),
            "StepLnTau": fmt.fixed(split["ln_tau"], 3), "StepLnRest": fmt.fixed(split["rest"], 3),
            "StepTauFall": fmt.fixed(split["tau_fall"], 1),
            "StepShareGates": words(split["ln_gates"] / split["ln_F"][0]),
            "StepShareTau": words(split["ln_tau"] / split["ln_F"][0]),
            "IdleSlope": fmt.paren(1e3 * k, 1e3 * k_error)}
