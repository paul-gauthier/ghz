"""The readout calibration (Appendix D, "Readout mitigation and calibration checks").

A calibration circuit prepares the calibrated qubits in |0>, applies the readout twirl and reads. A bit is misread
when it differs from its twirl bit; e0 and e1 are a qubit's shares of misread shots with twirl bit 0 and 1. The
readout scale s_i is by Eq. (1), or by `no_wait_scales` for a job with no idle calibration.

Saved circuit kinds: `cal1` and `cal2`, the no-wait calibration (`cal2` reads c1 and then c4, with no intervening pulse);
`cal_idle`, the idle calibration, waits in |0> before the twirl. All designs in a job share this wait.
"""
from __future__ import annotations

import numpy as np

ALL = slice(None)  # every shot of a circuit
NO_WAIT, IDLE = ("cal1", "cal2"), ("cal_idle",)


def places(job, kinds) -> list:
    """The places of the circuits of the given kinds."""
    return [i for kind in kinds for i in job.find(kind)]


def error_rates(job, places, shots=ALL) -> dict:
    """{"e0", "e1", "var0", "var1"} of each bit of c1 over the circuits at `places`, with binomial variances."""
    width = len(job.twirl(places[0]))
    wrong, count = np.zeros((2, width)), np.zeros((2, width))
    for i in places:
        flips = job.flips(i)[shots]
        prepared, bit = job.twirl(i).astype(int), np.arange(width)
        wrong[prepared, bit] += flips.sum(axis=0)
        count[prepared, bit] += len(flips)
    e = wrong / np.maximum(count, 1)
    var = e * (1 - e) / np.maximum(count, 1)
    return {"e0": e[0], "e1": e[1], "var0": var[0], "var1": var[1]}


def scale(waited: dict, no_wait: dict) -> tuple:
    """Eq. (1): (s_i, its variance) from the error rates after a wait in |0> and after no wait."""
    s = 1 - (waited["e1"] - waited["e0"]) - 2 * no_wait["e0"]
    return s, waited["var0"] + waited["var1"] + 4 * no_wait["var0"]


def scales(job, shots=ALL) -> tuple:
    """(s_i, its variance) of each calibrated qubit by Eq. (1)."""
    return scale(error_rates(job, places(job, IDLE), shots), error_rates(job, places(job, NO_WAIT), shots))


def no_wait_scales(job, shots=ALL) -> tuple:
    """(s_i, its variance) from the no-wait calibration alone: 1 - 2 x_i, x_i the share of misread shots."""
    wrong = np.concatenate([job.flips(i)[shots] for i in places(job, NO_WAIT)])
    x = wrong.mean(axis=0)
    return 1 - 2 * x, 4 * x * (1 - x) / len(wrong)


def product(s, var) -> tuple:
    """(prod_i s_i, its error)."""
    total = float(np.prod(s))
    return total, abs(total) * float(np.sqrt(np.sum(var / s ** 2)))


def detection_rates(job) -> np.ndarray:
    """L_i: the measured rate of two ones after X, the smaller of each qubit's X patterns.

    The readout model assumes that an initial one without X is at least as detectable as the weaker X
    preparation. L_i is then at most the probability of two ones given an initial one. The two reads need not
    be independent.
    """
    places = job.find("cal2")
    if not places:
        raise ValueError("missing two-readout calibration")
    masks = np.array([job.twirl(i) for i in places])
    if np.any(masks.all(axis=0) | ~masks.any(axis=0)):
        raise ValueError("each calibrated qubit needs both X and no-X controls")
    rates = np.array([(job.bits(i, "c1") & job.bits(i, "c4")).mean(axis=0) for i in places])
    if np.any(rates[masks] == 0):
        raise ValueError("no positive detection rate")
    return np.where(masks, rates, 1.0).min(axis=0)


def excitation(job, rates, shots=ALL) -> tuple:
    """(u_i = h_i / L_i, its variance). h_i is the rate of two ones without X, with its binomial variance."""
    both = np.zeros(len(rates))
    paired = np.zeros_like(both)
    for i in job.find("cal2"):
        use = ~job.twirl(i)
        pair = job.bits(i, "c1")[shots] & job.bits(i, "c4")[shots]
        both += use * pair.sum(axis=0)
        paired += use * len(pair)
    h = both / paired
    bound = h / rates
    if np.any(bound >= 0.5):
        raise ValueError("initial-excitation bound leaves no positive scale factor")
    return bound, h * (1 - h) / (paired * rates**2)


def adjusted_scales(circuit, variance, bound, var_bound) -> tuple:
    """(s_i / (1 - 2 u_i), its variance) from the no-Hadamard scales and the initial-excitation bounds."""
    denominator = 1 - 2 * bound
    adjusted = circuit / denominator
    return adjusted, (variance + 4 * adjusted**2 * var_bound) / denominator**2
