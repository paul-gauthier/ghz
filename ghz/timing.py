"""When the gates of a compiled circuit run, and the time t_i of each qubit in the GHZ state (main text,
"Preparation"). t_i runs from the start of the qubit's first CZ to the start of the readout, less its own CZ gates,
each taken as the device's median CZ length. tau = sum_i t_i, in qubit-microseconds.
"""
from __future__ import annotations

from functools import cache

import numpy as np

from . import jobs


@cache
def _device() -> tuple:
    """(dt in s, {gate: length}, {(a, b): CZ length}, the median CZ length), lengths in dt."""
    device = jobs.device()
    dt = device["dt_s"]
    cz = {tuple(int(q) for q in pair.split("-")): round(ns * 1e-9 / dt) for pair, ns in device["cz_length_ns"].items()}
    lengths = {gate: round(ns * 1e-9 / dt) for gate, ns in device["length_ns"].items()}
    return dt, lengths, cz, int(np.median(list(cz.values())))


def cz_median_ns() -> float:
    """The device's median CZ length in ns, which `time_in_state` takes for each of a qubit's own CZ gates."""
    dt, _, _, median = _device()
    return 1e9 * dt * median


def schedule(circuit) -> list:
    """[(gate, qubits, start, length)] for each gate and readout, in dt from the start of the shot; every idle time is
    a delay. A CZ has the length of its coupler. ValueError if the two qubits of a CZ are not free at one time."""
    _, length, cz_length, _ = _device()
    index = {q: i for i, q in enumerate(circuit.qubits)}
    free, out = {}, []  # free: when each qubit ends its last gate or delay
    for inst in circuit.data:
        gate = inst.operation.name
        if gate == "barrier":
            continue
        qubits = tuple(index[q] for q in inst.qubits)
        start = max(free.get(q, 0) for q in qubits)
        if gate == "delay":
            if inst.operation.unit != "dt":
                raise ValueError(f"a delay in {inst.operation.unit}, not in dt")
            free[qubits[0]] = start + int(inst.operation.duration)
            continue
        if gate == "cz" and free.get(qubits[0], 0) != free.get(qubits[1], 0):
            raise ValueError(f"the qubits of the CZ on {qubits} are not free at one time")
        took = cz_length[tuple(sorted(qubits))] if gate == "cz" else length[gate]
        for q in qubits:
            free[q] = start + took
        out.append((gate, qubits, start, took))
    return out


def time_in_state(circuit, qubits) -> dict:
    """{qubit: t_i in microseconds} for one circuit."""
    dt, _, _, median = _device()
    gates = schedule(circuit)
    readout = max(start for gate, _, start, _ in gates if gate == "measure")
    first, own = {}, {}
    for gate, pair, start, _ in gates:
        if gate == "cz":
            for q in pair:
                first.setdefault(q, start)
                own[q] = own.get(q, 0) + median
    return {int(q): 1e6 * dt * (readout - first[q] - own[q]) for q in qubits}


def waits(job, arm, n: int | None = None, qubits=None) -> dict:
    """{qubit: t_i in microseconds} for an arm: the mean over its circuits with an X/Y setting, whose timings can
    differ when there is no barrier before the readout. `qubits`: the state's by default, or the check ancillas."""
    qubits = job.design(arm, n)["ghz_qubits"] if qubits is None else qubits
    each = [time_in_state(job.circuits[i], qubits) for i in job.find("ghz", arm=arm, n=n, setting="xy")]
    return {int(q): float(np.mean([t[q] for t in each])) for q in qubits}


def tau(job, arm, n: int | None = None) -> float:
    """tau of an arm: the sum of `waits`."""
    return float(sum(waits(job, arm, n).values()))


def tree(circuit, qubits, root: int) -> list:
    """[(parent, child)] for each CZ between two of `qubits`, the state's, in the circuit's order."""
    inside, grown, out = set(qubits), {root}, []
    for gate, pair, _, _ in schedule(circuit):
        if gate == "cz" and inside.issuperset(pair):
            parent, child = pair if pair[0] in grown else pair[::-1]
            grown.add(child)
            out.append((parent, child))
    return out


def layers(circuit, qubits) -> int:
    """The depth in CZ gates between two of `qubits`: with the state's, the layers of the tree, check gates left out."""
    inside, last = {int(q) for q in qubits}, {}
    for gate, pair, _, _ in schedule(circuit):
        if gate == "cz" and inside.issuperset(pair):
            last[pair[0]] = last[pair[1]] = 1 + max(last.get(q, 0) for q in pair)
    return max(last.values())
