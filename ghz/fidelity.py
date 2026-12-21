"""The fidelity estimators, F = (P + C) / 2 (Appendix C, "Execution protocol and statistics").

All estimators keep every shot by default. Pass checks=True to post-select on the ancilla outcomes.

Saved labels of a design's circuits: `setting` is `z` (Z basis), `xy` (one X/Y stabilizer: `stab` is its number,
`sign` its sign, `odd` marks an odd count of Y) or `osc` (parity oscillation at the angle k pi / (N + 1)).
"""
from __future__ import annotations

import numpy as np

from . import readout, stats
from .readout import ALL

QUARTERS = 4  # the chronological parts of the shots whose scatter enters the error of F


def kept(job, i: int, shots=ALL, checks=False) -> np.ndarray:
    """bool [shots, qubits]: `Job.flips` of circuit i, for the shots in `shots` that pass `checks` (`Job.passes`)."""
    return job.flips(i)[shots][job.passes(i, checks)[shots]]


def z_shots(job, n: int, arm: str, shots=ALL, checks=False) -> np.ndarray:
    """bool [shots, qubits]: the kept shots of the design's Z-basis circuits."""
    return np.concatenate([kept(job, i, shots, checks) for i in job.find("ghz", n=n, arm=arm, setting="z")])


def population(bits: np.ndarray, s=None) -> tuple:
    """(P, its standard error) from Z-basis shots. s: the readout scales, or None for no mitigation. A shot's
    mitigated value is prod_i (1 + z_i / s_i) / 2 + prod_i (1 - z_i / s_i) / 2, z_i = +1 for 0."""
    if s is None:
        ones = bits.sum(axis=1)
        value = (ones == 0) | (ones == bits.shape[1])
    else:
        agree, differ = (1 + 1 / s) / 2, (1 - 1 / s) / 2  # the factors of a qubit; `differ` is below 0 for s < 1
        with np.errstate(divide="ignore"):
            log_agree, log_differ, minus = np.log(agree), np.log(np.abs(differ)), differ < 0
        zeros = (-1.0) ** (bits & minus).sum(axis=1) * np.exp(np.where(bits, log_differ, log_agree).sum(axis=1))
        ones = (-1.0) ** (~bits & minus).sum(axis=1) * np.exp(np.where(bits, log_agree, log_differ).sum(axis=1))
        value = zeros + ones
    return float(np.mean(value)), stats.standard_error(value)


def stabilizers(job, n: int, arm: str, odd: bool, shots=ALL, checks=False) -> tuple:
    """(mean, error) of the raw values of the X/Y settings with an odd count of Y if `odd` (2 Im rho_{0...0,1...1}),
    else an even count (2 Re). The error is the larger of the scatter over the settings and their shot noise."""
    parities = {}
    for i in job.find("ghz", n=n, arm=arm, setting="xy"):
        label = job.labels[i]
        if bool(label.get("odd")) == odd:
            parity = 1 - 2 * (kept(job, i, shots, checks).sum(axis=1) % 2)
            parities.setdefault(label["stab"], []).append(label["sign"] * parity)
    values = [np.concatenate(v) for v in parities.values()]
    mean, count = np.array([v.mean() for v in values]), np.array([len(v) for v in values])
    shot_noise = float(np.sqrt(((1 - mean ** 2) / count).sum()) / len(mean))
    return float(mean.mean()), max(stats.standard_error(mean), shot_noise)


def oscillation(job, n: int, arm: str, shots=ALL, checks=False) -> tuple:
    """(value, error) of the raw coherence by the parity oscillation: 2 Re of the Fourier component at N."""
    places = sorted(job.find("ghz", n=n, arm=arm, setting="osc"), key=lambda i: job.labels[i]["k"])
    parity = [1 - 2 * (kept(job, i, shots, checks).sum(axis=1) % 2) for i in places]
    mean, count = np.array([p.mean() for p in parity]), np.array([len(p) for p in parity])
    weight = np.cos(n * np.arange(2 * n + 2) * np.pi / (n + 1)) / (n + 1)
    return float(weight @ mean), float(np.sqrt(weight ** 2 @ ((1 - mean ** 2) / count)))


def measure(job, n: int, arm: str, checks=False, shots=ALL) -> dict:
    """The parts of F for one design, from one range of the shots of each circuit. -> {"s", "var": the readout scales
    and their variances; "P": `population`; "P_raw": `population` unmitigated; "re", "im": `stabilizers`; "osc":
    `oscillation`, if any}."""
    columns = job.columns(job.design(arm, n)["ghz_qubits"])
    s, var = (v[columns] for v in readout.scales(job, shots))
    z = z_shots(job, n, arm, shots, checks)
    out = {"s": s, "var": var, "P": population(z, s), "P_raw": population(z),
           "re": stabilizers(job, n, arm, False, shots, checks), "im": stabilizers(job, n, arm, True, shots, checks)}
    if job.find("ghz", n=n, arm=arm, setting="osc"):
        out["osc"] = oscillation(job, n, arm, shots, checks)
    return out


def quarters(job) -> list:
    """The chronological quarters of the shots of each circuit, as slices."""
    edges = [k * job.shots // QUARTERS for k in range(QUARTERS + 1)]
    return [slice(lo, hi) for lo, hi in zip(edges, edges[1:])]


def population_error(P: float, P_shots: float, s, var) -> float:
    """The error of a mitigated P: its shot error and the calibration noise of the scales s, with variances var."""
    return float(np.hypot(P_shots, P * np.sqrt(np.sum(var / (s * (s + 1)) ** 2))))


def statistical_error(P: float, P_shots: float, c: float, c_error: float, s, var) -> float:
    """The propagated error of F = (P + c / S) / 2, S = prod_i s_i, with the calibration noise counted once across P
    and C. P_shots: the shot error of P. c_error: the error of the raw coherence c, from `stabilizers` or
    `oscillation`."""
    S = np.prod(s)
    shared = np.sum((P / (s * (s + 1)) + c / S / s) ** 2 * var)
    return float(np.sqrt(P_shots ** 2 + (c_error / S) ** 2 + shared) / 2)


def estimate(job, n: int, arm: str, checks=False) -> dict:
    """One design of one job. -> {"kept": the share of the shots kept; "scale": prod_i s_i; "P", "C", "F": [value,
    error] at the ideal phase, C = 2 Re rho_{0...0,1...1};
    "phase_deg": the phase of rho_{1...1,0...0}; "F_raw": [value, error] with no mitigation; "F_quarters"; "C_PO",
    "F_PO": by the parity oscillation, if any; "C_raw", "C_PO_raw", "F_PO_raw": [value, error], C by DFE and by the
    parity oscillation and F by the parity oscillation, with no mitigation (the last two if the job has the
    oscillation)}. The error of F is the larger of `statistical_error` and the standard error over the quarters, each
    with its own calibration shots. The error of a raw value is the larger of the standard error over the quarters
    and its propagated error: from the error of `stabilizers` or `oscillation` and, for F, the shot error of P."""
    whole = measure(job, n, arm, checks)
    parts = [measure(job, n, arm, checks, quarter) for quarter in quarters(job)]
    s, var, (P, P_shots) = whole["s"], whole["var"], whole["P"]
    S, S_error = readout.product(s, var)

    def reading(raw) -> tuple:
        """([C, error], [F, error], F by quarter); raw(m): the raw coherence (value, error)."""
        c, c_error = raw(whole)
        by_quarter = [float((q["P"][0] + raw(q)[0] / np.prod(q["s"])) / 2) for q in parts]
        error = max(statistical_error(P, P_shots, c, c_error, s, var), stats.standard_error(by_quarter))
        return [c / S, float(np.hypot(c_error, c * S_error / S) / S)], [(P + c / S) / 2, error], by_quarter

    (re, _), (im, _) = whole["re"], whole["im"]
    C, F, F_quarters = reading(lambda m: m["re"])
    P_raw, P_raw_shots = whole["P_raw"]

    def raw_reading(raw) -> tuple:
        """([C, error], [F, error]) with no mitigation; raw(m): the raw coherence (value, error)."""
        c, c_shots = raw(whole)
        by_quarter = [raw(q)[0] for q in parts]
        F_by_quarter = [(q["P_raw"][0] + c_q) / 2 for q, c_q in zip(parts, by_quarter)]
        return ([c, max(c_shots, stats.standard_error(by_quarter))],
                [(P_raw + c) / 2, max(float(np.hypot(P_raw_shots, c_shots) / 2), stats.standard_error(F_by_quarter))])
    C_raw, F_raw = raw_reading(lambda m: m["re"])
    out = {"kept": float(np.mean([job.passes(i, checks) for i in job.find("ghz", n=n, arm=arm)])),
           "scale": S, "P": [P, population_error(P, P_shots, s, var)], "C": C, "F": F,
           "phase_deg": float(np.degrees(np.arctan2(-im, re))), "C_raw": C_raw, "F_raw": F_raw,
           "F_quarters": F_quarters}
    if "osc" in whole:
        out["C_PO"], out["F_PO"], _ = reading(lambda m: m["osc"])
        out["C_PO_raw"], out["F_PO_raw"] = raw_reading(lambda m: m["osc"])
    return out
