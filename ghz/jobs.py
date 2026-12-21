"""The saved hardware jobs.

data/jobs.json lists the jobs in Table II by day and role. The state and size jobs give the measurements.
The phase jobs supply the other rows of Table II. GHZ_DATA selects another data folder.

Each data/jobs/<job id>/ contains four files.

job.json records the times, shots, options and repetition delay (rep_delay_used, in seconds).
ibm_values_dated is the version of IBM's calibration report seen before submission.
cal_qubits lists the qubits read by the calibration circuits. designs lists the GHZ designs.
labels gives each circuit's kind in job order. For GHZ circuits, arm names a design and
schedule and n counts the qubits. The modules that read each kind describe the other labels.

vendor.json records the report for the first batch of shots. Its version_date can differ from
ibm_values_dated. Each entry in values gives IBM's value and its own date, often days earlier.

circuits.qpy.gz holds the compiled circuits in job order. shots.npz stores a uint8 array of
shape [shots, bytes] named "<i:04d>_<r>" for each circuit i and nonempty register r.
For a GHZ circuit, c1 holds the final readout. Bit k corresponds to ghz_qubits[k].
The c2 register holds the check outcomes, which the reader ignores by default.
Calibration circuits use cal_qubits[k]. In cal2, c1 holds the first readout and c4 the second.
A label's twirl has one entry per bit of c1. A 1 denotes an X pulse just before readout.

In the code of this package, a variable i is a circuit's place in its job, as above. In a
formula of a docstring, such as s_i or u_i = h_i / L_i, i is the paper's qubit index.
"""
from __future__ import annotations

import gzip
import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("GHZ_DATA", Path(__file__).resolve().parent.parent / "data"))


def index(**match) -> list:
    """The entries of data/jobs.json whose keys equal `match`, in the order of the file."""
    jobs = json.loads((DATA / "jobs.json").read_text())
    return [j for j in jobs if all(j.get(k) == v for k, v in match.items())]


def missing() -> list:
    """The ids of the jobs of data/jobs.json that have no folder data/jobs/<id>/."""
    return [j["job_id"] for j in index() if not (DATA / "jobs" / j["job_id"]).is_dir()]


def device() -> dict:
    """data/device.json: {"dt_s": the time step, "length_ns": {gate: ns}, "cz_length_ns": {"a-b": ns}, "reported":
    IBM's error rates and coherence times for the device's qubits and couplers}."""
    return json.loads((DATA / "device.json").read_text())


def unpack(a: np.ndarray, width: int) -> np.ndarray:
    """bool [shots, width] from the saved bytes. Bit k is bit (k % 8) of byte (last - k // 8)."""
    bits = np.unpackbits(np.asarray(a, dtype=np.uint8)[:, ::-1], axis=1, bitorder="little")
    return bits[:, :width].astype(bool)


class Job:
    """One saved job."""

    def __init__(self, job_id: str, *, data: Path = DATA):
        self.id = job_id
        self.folder = data / "jobs" / job_id
        meta = json.loads((self.folder / "job.json").read_text())
        self.meta, self.labels = meta, meta["labels"]
        self.shots = int(meta["shots"])
        self.cal_qubits = [int(q) for q in meta["cal_qubits"]]
        self._column = {q: k for k, q in enumerate(self.cal_qubits)}
        self._npz = np.load(self.folder / "shots.npz")
        self._bits: dict = {}

    def find(self, kind: str, **match) -> list:
        """The places of the circuits of one kind whose labels match `match`; a key given as None is not tested."""
        return [i for i, lab in enumerate(self.labels)
                if lab["kind"] == kind and all(v is None or lab.get(k) == v for k, v in match.items())]

    def bits(self, i: int, register: str = "c1") -> np.ndarray:
        """bool [shots, bits]: a register of circuit i, as read."""
        key = (i, register)
        if key not in self._bits:
            self._bits[key] = unpack(self._npz[f"{i:04d}_{register}"], int(self.labels[i]["registers"][register]))
        return self._bits[key]

    def twirl(self, i: int) -> np.ndarray:
        return np.array(self.labels[i]["twirl"], dtype=bool)

    def flips(self, i: int) -> np.ndarray:
        """bool [shots, bits]: c1 of circuit i with the readout twirl undone."""
        return self.bits(i) ^ self.twirl(i)

    def passes(self, i: int, checks=False) -> np.ndarray:
        """Keep all shots by default. True requires all c2 bits to be zero."""
        if not checks or not self.labels[i]["registers"].get("c2"):
            return np.ones(self.shots, dtype=bool)
        return ~self.bits(i, "c2").any(axis=1)

    def arms(self) -> list:
        """(qubits, arm) of each GHZ design of the job, in the order of first use."""
        return list(dict.fromkeys((lab["n"], lab["arm"]) for lab in self.labels if lab["kind"] == "ghz"))

    def design(self, arm: str, n: int | None = None) -> dict:
        """The design of an arm: its `name`, `ghz_qubits` in the order of c1, `checks` as (ancilla, qubit, qubit),
        and `root`. n: its count of qubits, where a job runs an arm at several."""
        (design,) = [d for d in self.meta["designs"] if d["arm"] == arm and n in (None, d["n"])]
        return design

    def columns(self, qubits) -> np.ndarray:
        """The column of each qubit in c1 of a calibration circuit."""
        return np.array([self._column[int(q)] for q in qubits])

    @cached_property
    def circuits(self) -> list:
        """The compiled circuits, in the order of the labels."""
        from qiskit import qpy

        with gzip.open(self.folder / "circuits.qpy.gz", "rb") as f:
            return qpy.load(f)

    @cached_property
    def vendor(self) -> dict:
        """IBM's gate errors in vendor.json, without the dates: {"cz": {(a, b): error}, "sx": {q: error}}, with
        a < b. A qubit or coupler with no value is left out."""
        values = json.loads((self.folder / "vendor.json").read_text())["values"]
        out = {"cz": {}, "sx": {}}
        for key, (value, _date) in values.items():
            if value is None:
                continue
            head, _, tail = key.partition(" ")
            if head == "cz":
                a, b = sorted(int(q) for q in tail.split("-"))
                out["cz"][(a, b)] = float(value)
            elif head == "sx":
                out["sx"][int(tail)] = float(value)
        return out
