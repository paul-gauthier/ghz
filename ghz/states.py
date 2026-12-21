"""Analyse the state and size jobs for Fig. 1, Tables I, III and IV and the raw fidelity threshold.

Every table row keeps every shot. Only the separate comparison in the caption of Table III
uses the check outcomes to select shots.

    python -m ghz states    # writes out/states.json

Saved circuit kinds read here, beside the designs' circuits and the calibrations of readout.py:
- `cal2`: optional X on each qubit, then two consecutive readouts (c1 and c4).
- `herald_twin`: waits `idle_s` in |0>, then the twirl and the readout.
- `incircuit`: a design's preparation tree with no root Hadamard, then the twirl and the readout.
- `carry`: prepares every qubit in `state`, 0 or 1, and reads.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from . import fidelity, fmt, jobs, readout, split, stats, timing

N = 100  # the qubits of each design of Fig. 1
DESIGNS = {  # the designs of Fig. 1, in its order: (its arm, the stem of its macros)
    "reference_barriers": ("ctlb", "ctlLock"),  # the reference design with a barrier after each layer
    "reference": ("ctl", "ctl"),  # the same design with no barriers
    "reference_tree": ("ctlt", "ctlTree"),  # its tree with the check gates removed
    "late_joining": ("lnc100", "all"),
}
# A late-joining tree of 100 qubits with 8 check gates, from a separate study of designs that post-select on their
# checks. The state jobs of days 1 and 2 ran it beside the designs of Fig. 1. Table III reads it with every shot kept.
CHECKED = "lateP1"
RAW = {n: f"q{n}" for n in (56, 64, 68, 72, 76, 80, 88, 100)}  # the designs of day 3, which reads the raw size
# Each Table I entry names its size, design and the role of its source job.
# The two 100-qubit designs have separate entries.
SIZES = (
    (100, "lnc100", "state"),
    (100, RAW[100], "state"),
    (111, "q111", "size"),
    (114, "q114", "size"),
    *((n, arm, "state") for n, arm in RAW.items() if n != 100),
)
STATE_REPEATS = (  # DFE-only repeats of the larger designs in the state jobs of days 1 and 2 (Table III)
    (111, "q111"),
    (114, "q114"),
)
ABOVE = 3  # a raw fidelity is above 1/2 when it is above by this many standard errors, one-sided
SLOPE_SIZES = (64, 80)  # the slope of F_raw near 1/2: a fit over the sizes of day 3 in this range, where they are dense
NO_CHECK, BARRIERED = "lnc100", "ctlb"
SEED = 1  # of the random sets of qubits and of the bootstrap in `factorized_tests`
SUBSETS, SUBSET_SIZE, EVEN_SETS = 100, 64, 400  # the random sets of qubits
BOOTSTRAP, BLOCK = 200, 200  # bootstrap draws, over blocks of this many calibration shots
HEATING = 0.003  # anomalous wait-time heating: e0 rises by more than this during the idle wait


def reader(job, arm: str, n: int = N) -> tuple:
    """(Z shots, raw coherence, its error, F as a function of the readout scales) of a design, every shot kept, by
    DFE."""
    z = fidelity.z_shots(job, n, arm, checks=False)
    re, re_error = fidelity.stabilizers(job, n, arm, odd=False, checks=False)
    return z, re, re_error, lambda s: (fidelity.population(z, s)[0] + re / np.prod(s)) / 2


def factorized_tests(wrong: np.ndarray, z: np.ndarray) -> dict:
    """Tests of the factorized readout scale. wrong: bool [shots, qubits], the idle calibration's misread bits; z: the
    design's Z shots. -> [value, bootstrap error] of "subsets", "all": the mean of ln(direct / factorized scale)
    over random sets of 64 qubits, and for all; "P": P by direct less P by factorized scales of random even-weight
    Z products."""
    rng = np.random.default_rng(SEED)
    n = wrong.shape[1]
    edges = np.arange(0, len(wrong), BLOCK)
    count = np.diff(np.append(edges, len(wrong))).astype(float)
    block_wrong = np.add.reduceat(wrong.astype(float), edges, axis=0)

    def parity(bits, sets):
        """float32 [shots, sets]: the product of Z over each set of qubits."""
        return 1 - 2 * ((bits.astype(np.float32) @ sets.T.astype(np.float32)) % 2)

    def subsets(size: int, draws: int):
        sets = np.zeros((draws, n), dtype=bool)
        for row in sets:
            row[rng.choice(n, size=size, replace=False)] = True
        return sets

    def test(sets, statistic) -> list:
        block_parity = np.add.reduceat(parity(wrong, sets), edges, axis=0).astype(float)

        def draw(weight):
            total = weight @ count
            s = 1 - 2 * (weight @ block_wrong) / total
            return statistic((weight @ block_parity) / total, np.exp(sets.astype(float) @ np.log(s)))
        value = draw(np.ones(len(count)))
        boot = [draw(rng.poisson(1.0, size=len(count)).astype(float)) for _ in range(BOOTSTRAP)]
        return [float(value), float(np.std(boot, ddof=1))]

    def log_ratio(direct, factorized):
        return np.mean(np.log(direct / factorized))
    out = {"subsets": test(subsets(SUBSET_SIZE, SUBSETS), log_ratio)}
    out["all"] = test(subsets(n, 1), log_ratio)
    even = np.zeros((EVEN_SETS, n), dtype=bool)  # uniform draws over the sets with an even count of qubits
    for row in even:
        row[:] = rng.integers(0, 2, size=n)
        if row.sum() % 2:
            row[rng.integers(0, n)] ^= True
    raw = parity(z, even).mean(axis=0).astype(float)
    out["P"] = test(even, lambda direct, factorized: np.mean(raw / direct) - np.mean(raw / factorized))
    return out


def direct_shift(re: float, s: np.ndarray, tests: dict) -> float:
    """[the change of a design's F if the direct scale replaced the product of the scales s, its error]. With r, the
    full-register ln(direct / product) of `factorized_tests`, the coherence re / prod(s) becomes re / prod(s) /
    exp(r); P moves by the test's "P". The error is from those of r and of "P". re: the raw coherence. It assumes
    that the idle calibration's ratios hold in the state circuits."""
    (r, r_error), (dP, dP_error) = tests["all"], tests["P"]
    C = re / np.prod(s)
    return [float((C * (np.exp(-r) - 1) + dP) / 2), float(np.hypot(C * np.exp(-r) * r_error, dP_error) / 2)]


def factorized(job, arm: str, n: int) -> dict:
    """`factorized_tests` on the qubits of one design, in the idle calibration of its job, and `direct_shift`."""
    columns = job.columns(job.design(arm, n)["ghz_qubits"])
    wrong = np.concatenate([job.flips(i)[:, columns] for i in readout.places(job, readout.IDLE)])
    tests = factorized_tests(wrong, fidelity.z_shots(job, n, arm, checks=False))
    re, _ = fidelity.stabilizers(job, n, arm, odd=False, checks=False)
    return {"factorized_64": tests["subsets"], "factorized_all": tests["all"], "factorized_P": tests["P"],
            "factorized_F_shift": direct_shift(re, readout.scales(job)[0][columns], tests)}


def carryover(job) -> list:
    """[sum, error] over the calibrated qubits of e0 of an all-0 `carry` circuit after an all-1 one, less e0 after
    an all-0 one."""
    places, after = job.find("carry"), {0: [], 1: []}
    for before, i in zip(places, places[1:]):
        if job.labels[i]["state"] == 0:
            after[job.labels[before]["state"]].append(job.flips(i))
    (e_0, n_0), (e_1, n_1) = ((np.concatenate(v).mean(axis=0), sum(map(len, v))) for v in (after[0], after[1]))
    return [float((e_1 - e_0).sum()), float(np.sqrt((e_1 * (1 - e_1) / n_1 + e_0 * (1 - e_0) / n_0).sum()))]


def extrapolation(job, idle: dict, start: dict) -> dict:
    """e0 extrapolated linearly to no wait from the idle and the longest `herald_twin` calibrations, less e0 with no
    wait. "waits_us": the idle and the longest wait; "sum": [value, error] over the qubits whose e0 rises by HEATING
    or less; "sum_every_qubit": the same over every qubit; "heating": the other qubits."""
    def wait(i):
        return 1e6 * job.labels[i]["idle_s"]  # microseconds in |0> before the twirl
    twins = job.find("herald_twin")
    t, t_long = wait(readout.places(job, readout.IDLE)[0]), max(wait(i) for i in twins)
    long = readout.error_rates(job, [i for i in twins if wait(i) == t_long])
    slope = (long["e0"] - idle["e0"]) / (t_long - t)
    rise = idle["e0"] - start["e0"]
    difference = rise - slope * t
    a = t / (t_long - t)  # the idle rate enters the rise and the slope: difference = (1 + a) idle - a long - start
    var = (1 + a) ** 2 * idle["var0"] + a ** 2 * long["var0"] + start["var0"]
    heating = rise > HEATING
    return {"waits_us": [t, t_long], "sum": [float(difference[~heating].sum()), float(np.sqrt(var[~heating].sum()))],
            "sum_every_qubit": [float(difference.sum()), float(np.sqrt(var.sum()))],
            "heating": [job.cal_qubits[k] for k in np.flatnonzero(heating)]}


def own_time_places(job) -> list:
    """The places of the shortest `herald_twin` calibrations. Their wait is the readout time of the barriered
    reference design."""
    twins = job.find("herald_twin")
    shortest = min(job.labels[i]["wait_s"] for i in twins)
    return [i for i in twins if job.labels[i]["wait_s"] == shortest]


def own_time_shift(job, idle: dict, start: dict) -> list:
    """[shift, error] of F of the barriered reference design, every shot kept, with `own_time_places` (its own
    duration) as the idle calibration. The error is that of the scale ratio."""
    own = readout.error_rates(job, own_time_places(job))
    columns = job.columns(job.design(BARRIERED, N)["ghz_qubits"])
    s_own, s = readout.scale(own, start)[0][columns], readout.scale(idle, start)[0][columns]
    *_, F = reader(job, BARRIERED)
    shift, lift = F(s_own) - F(s), np.prod(s_own) / np.prod(s) - 1
    var = (own["var0"] + own["var1"] + idle["var0"] + idle["var1"])[columns]
    return [float(shift), float(abs(shift / lift) * abs(1 + lift) * np.sqrt(np.sum(var / s_own ** 2)))]


BOUNDS = ("F_adjusted", "bias_to_half", "bias_to_half_adjusted", "detection_min", "excitation_bound",
          "no_hadamard_shift", "no_hadamard_P")  # the keys of `bounds`


def bounds(job, arm: str, n: int) -> dict:
    """Calibration checks of one design. Use the measured no-Hadamard asymmetry and the estimated
    initial-excitation bound together. Recompute the adjusted fidelity in each quarter at the same
    detection rates. The uniform relative scale margins refer to the nominal and adjusted fidelities."""
    columns = job.columns(job.design(arm, n)["ghz_qubits"])
    idle = readout.error_rates(job, readout.places(job, readout.IDLE))
    start = readout.error_rates(job, readout.places(job, readout.NO_WAIT))
    s, var = (v[columns] for v in readout.scale(idle, start))
    z, re, re_error, F = reader(job, arm, n)

    def bias_to_half(scales) -> float:
        """The b at which F(s / (1 - b)) = 1/2."""
        return brentq(lambda b: F(scales / (1 - b)) - 0.5, 0.0, 0.5, xtol=1e-15)

    detection = readout.detection_rates(job)
    no_h_places = job.find("incircuit", arm=arm)
    no_h = readout.error_rates(job, no_h_places)
    no_wait = readout.places(job, readout.NO_WAIT)

    def adjust(rates, zero, shots):
        estimate = readout.excitation(job, detection, shots)
        circuit = readout.scale(rates, {k: v[columns] for k, v in zero.items()})
        args = [v[columns] for v in estimate]
        return readout.adjusted_scales(*circuit, *args), args

    (s_adjusted, var_adjusted), (p, var_p) = adjust(no_h, start, readout.ALL)
    quarters = []
    for q in fidelity.quarters(job):
        (sq, _), _ = adjust(readout.error_rates(job, no_h_places, q), readout.error_rates(job, no_wait, q), q)
        zq = fidelity.z_shots(job, n, arm, q, checks=False)
        cq, _ = fidelity.stabilizers(job, n, arm, False, q, checks=False)
        quarters.append((fidelity.population(zq, sq)[0] + cq / np.prod(sq)) / 2)
    shift = (no_h["e1"] - no_h["e0"]) - (idle["e1"] - idle["e0"])[columns]
    shift_var = no_h["var0"] + no_h["var1"] + (idle["var0"] + idle["var1"])[columns]
    P_adjusted, P_shots = fidelity.population(z, s_adjusted)
    adjusted_error = fidelity.statistical_error(P_adjusted, P_shots, re, re_error, s_adjusted, var_adjusted)
    P_no_h, P_no_h_shots = fidelity.population(np.concatenate([job.flips(i) for i in no_h_places]), s)
    return {"F_adjusted": [float(F(s_adjusted)), max(adjusted_error, stats.standard_error(quarters))],
            "bias_to_half": bias_to_half(s), "bias_to_half_adjusted": bias_to_half(s_adjusted),
            "detection_min": float(detection[columns].min()),
            "excitation_bound": [float(p.sum()), float(np.sqrt(var_p.sum()))],
            "no_hadamard_shift": [float(shift.sum()), float(np.sqrt(shift_var.sum()))],
            "no_hadamard_P": [P_no_h, fidelity.population_error(P_no_h, P_no_h_shots, s, var)]}


def calibration_checks(job) -> dict:
    """The checks of the readout calibration on the late-joining 100-qubit design in Appendix D and Table IV."""
    columns = job.columns(job.design(NO_CHECK, N)["ghz_qubits"])
    idle = readout.error_rates(job, readout.places(job, readout.IDLE))
    start = readout.error_rates(job, readout.places(job, readout.NO_WAIT))
    s = readout.scale(idle, start)[0][columns]
    z, re, _, F = reader(job, NO_CHECK)
    idle_wrong = np.concatenate([job.flips(i)[:, columns] for i in readout.places(job, readout.IDLE)])
    factorized = factorized_tests(idle_wrong, z)
    return {
        **bounds(job, NO_CHECK, N),
        "wait_flips": [float((idle["e0"] - start["e0"])[columns].sum()),
                       float(np.sqrt((idle["var0"] + start["var0"])[columns].sum()))],
        "wait_flips_F": float(F((1 - idle["e0"] - idle["e1"])[columns]) - F(s)),  # F with the wait flips left in
        "no_wait_lift": float(F(readout.no_wait_scales(job)[0][columns]) - F(s)),
        "start_excess_max": float((start["e1"] - idle["e1"]).max()),  # over the calibrated qubits
        "factorized_64": factorized["subsets"], "factorized_all": factorized["all"], "factorized_P": factorized["P"],
        "factorized_F_shift": direct_shift(re, s, factorized),
        "carryover": carryover(job), "extrapolation": extrapolation(job, idle, start),
        "own_time_shift": own_time_shift(job, idle, start),
        "own_wait_us": 1e6 * job.labels[own_time_places(job)[0]]["idle_s"]}


def job_checks(job) -> dict:
    """The checks of the readout calibration that need no design of Fig. 1, on one job, with its largest design:
    the carryover, extrapolation, start excess and independence tests of `calibration_checks`."""
    n, arm = max(job.arms())
    idle = readout.error_rates(job, readout.places(job, readout.IDLE))
    start = readout.error_rates(job, readout.places(job, readout.NO_WAIT))
    return {"job": job.id, "n": n, "arm": arm, "carryover": carryover(job),
            "extrapolation": extrapolation(job, idle, start),
            "start_excess_max": float((start["e1"] - idle["e1"]).max()), **factorized(job, arm, n)}


def design(job, arm: str, n: int = N) -> dict:
    """One design of one job, every shot kept: "checks" (its check gates, which run and are not read), "tau", the
    "layers" of the tree, and `fidelity.estimate`."""
    info = job.design(arm, n)
    circuit = job.circuits[job.find("ghz", n=n, arm=arm, setting="z")[0]]
    return {"checks": len(info["checks"]), "tau": timing.tau(job, arm, n),
            "layers": timing.layers(circuit, info["ghz_qubits"]), **fidelity.estimate(job, n, arm, checks=False)}


def day(job) -> dict:
    """One state job: its UTC "date", the designs of Fig. 1, "calibration", and if the job runs CHECKED, "checked":
    its `design` with "post_selected", the "kept" share and "F" of `fidelity.estimate` when a shot whose checks read
    1 is dropped."""
    rows = {row: design(job, arm) for row, (arm, _) in DESIGNS.items()}
    out = {"job": job.id, "date": job.meta["submitted_utc"][:8], "designs": rows,
           "calibration": calibration_checks(job)}
    if (N, CHECKED) in job.arms():
        post = fidelity.estimate(job, N, CHECKED, checks=True)
        out["checked"] = {**design(job, CHECKED), "post_selected": {"kept": post["kept"], "F": post["F"]}}
    return out


def design_jobs() -> list:
    """The entries of data/jobs.json of the state jobs that run the four designs of Fig. 1 (days 1 and 2)."""
    arms = {(N, arm) for arm, _ in DESIGNS.values()}
    return [entry for entry in jobs.index(role="state")
            if arms.issubset(jobs.Job(entry["job_id"]).arms())]


def day_mean(readings: list, key: str) -> list:
    """[value, error] of `key` over the readings of several days by the rules of stats.py, or the one reading's."""
    return stats.mean_of_days([r[key] for r in readings]) if len(readings) > 1 else readings[0][key]


def readings(n: int, arm: str, role: str) -> list:
    """The `design` and `bounds` of a design in each job of `role` that runs it."""
    out = []
    for entry in jobs.index(role=role):
        job = jobs.Job(entry["job_id"])
        if (n, arm) in job.arms():
            out.append({"day": entry["day"], "job": job.id, "arm": arm, **design(job, arm, n), **bounds(job, arm, n)})
    return out


def size(n: int, arm: str, readings: list) -> dict:
    """One design of Table I, as the mean of its readings."""
    out = {"n": n, "arms": [arm], "readings": readings}
    if not readings:
        return out
    out["scale"] = float(np.mean([r["scale"] for r in readings]))
    out["tau"] = float(np.mean([r["tau"] for r in readings]))
    for key in ("F", "F_raw", "F_PO", "F_PO_raw"):
        if all(key in r for r in readings):
            out[key] = day_mean(readings, key)
    return out


def slope(rows: list) -> list | None:
    """[the loss of F_raw for each added qubit, its error]: a fit of a line to F_raw against the qubits, weighted by
    1 / error^2, over the rows in SLOPE_SIZES. None with fewer than two such rows."""
    near = [r for r in rows if SLOPE_SIZES[0] <= r["n"] <= SLOPE_SIZES[1]]
    if len(near) < 2:
        return None
    n = np.array([r["n"] for r in near], dtype=float)
    F, error = np.array([r["F_raw"] for r in near], dtype=float).T
    (gradient, _), covariance = np.polyfit(n, F, 1, w=1 / error, cov="unscaled")
    return [float(-gradient), float(np.sqrt(covariance[0, 0]))]


def raw(sizes: list, cal: list, size_checks: list) -> dict:
    """The raw size: the largest design of RAW whose F_raw is above 1/2 by ABOVE errors by both
    DFE and the parity oscillation. cal: the "calibration" of each day of Fig. 1; size_checks: `job_checks` of each
    Sizes job. -> {} if no job runs a design of
    RAW. Else {"sizes": [{"n", "days", "F", "F_raw", "F_PO_raw", "errors_above_half": {"dfe", "osc"}, "above":
    {"dfe", "osc", "both"}}]; "not_measured": the sizes of RAW that no
    job read; "largest": {"dfe", "osc", "both"}, the largest size above 1/2 by each, or None; "next": the measured
    size after the largest by both, or None; "smaller_all_above": every smaller size is above 1/2 by both; "slope":
    `slope`; "date": the UTC date of the first job that reads a design of RAW; "checks": `job_checks` of each job that
    reads a design of RAW; "size_checks"; "table_jobs": the count of the jobs behind Table I (the days of Fig. 1, the
    Sizes jobs and those of RAW); over them, "pooled_checks": the carryover and the extrapolation, with and without
    the heating qubits, by stats.pooled; "start_excess_max"; "F_shifts": `direct_shift` of each; and
    "long_waits_us": the longest wait of the extrapolation of each}."""
    readings = {n: [r for row in sizes for r in row["readings"] if r["arm"] == arm] for n, arm in RAW.items()}
    if not any(readings.values()):
        return {}
    rows = []
    for n, each in readings.items():
        if not each:
            continue
        row = {"n": n, "days": [r["day"] for r in each]}
        row.update({key: day_mean(each, key) for key in ("F", "F_raw", "F_PO_raw") if all(key in r for r in each)})
        estimators = {"dfe": "F_raw", "osc": "F_PO_raw"}
        row["errors_above_half"] = {name: float((row[key][0] - 0.5) / row[key][1])
                                    for name, key in estimators.items() if key in row}
        row["above"] = {name: row["errors_above_half"].get(name, -np.inf) > ABOVE for name in estimators}
        row["above"]["both"] = row["above"]["dfe"] and row["above"]["osc"]
        rows.append(row)

    def largest(name: str) -> int | None:
        return max((r["n"] for r in rows if r["above"][name]), default=None)
    top = largest("both")
    ids = sorted({r["job"] for each in readings.values() for r in each},
                 key=lambda i: jobs.Job(i).meta["submitted_utc"])
    checks = [job_checks(jobs.Job(i)) for i in ids]
    every = cal + size_checks + checks  # the jobs behind Table I
    pooled = {"carryover": stats.pooled([c["carryover"] for c in every])}
    for key, part in (("extrapolation", "sum"), ("extrapolation_every_qubit", "sum_every_qubit")):
        pooled[key] = stats.pooled([c["extrapolation"][part] for c in every])
    return {"sizes": rows, "not_measured": [n for n, each in readings.items() if not each],
            "largest": {name: largest(name) for name in ("dfe", "osc", "both")},
            "next": None if top is None else min((r["n"] for r in rows if r["n"] > top), default=None),
            "smaller_all_above": top is not None and all(r["above"]["both"] for r in rows if r["n"] < top),
            "slope": slope(rows), "date": jobs.Job(ids[0]).meta["submitted_utc"][:8], "checks": checks,
            "size_checks": size_checks, "table_jobs": len(every), "pooled_checks": pooled,
            "start_excess_max": max(c["start_excess_max"] for c in every),
            "F_shifts": [c["factorized_F_shift"] for c in every],
            "long_waits_us": [c["extrapolation"]["waits_us"][1] for c in every]}


def analyse() -> dict:
    """{"device": its count of qubits, the medians of the "reported" values of data/device.json, and the median CZ
    length that tau uses; "days"; "two_days", by the rules of stats.py; "split": `split.analyse`, the split of the
    step from Fig. 1(c) to 1(d); "sizes": `size` for each row of SIZES that a job reads; "repeats"; "raw": `raw`;
    "phase_left_deg": the largest residual phase of every state that the export reads}."""
    entries = design_jobs()
    days = [{"day": entry["day"], **day(jobs.Job(entry["job_id"]))} for entry in entries]
    cal = [d["calibration"] for d in days]

    def mean(values) -> float:
        return float(np.mean(values))
    reported = jobs.device()["reported"]
    median = {key: float(np.median(list(reported[key].values()))) for key in ("t1", "t2", "cz", "sx", "readout")}
    device = {"qubits": len(reported["readout"]), "t1_us": 1e6 * median["t1"], "t2_us": 1e6 * median["t2"],
              "cz_error": median["cz"], "sx_error": median["sx"], "readout_error": median["readout"],
              "cz_median_ns": timing.cz_median_ns()}
    designs = {}
    for row in DESIGNS:
        each = [d["designs"][row] for d in days]
        designs[row] = {"tau": mean([r["tau"] for r in each]),
                        **{key: stats.mean_of_days([r[key] for r in each])
                           for key in ("F", "F_raw", "C_PO") if key in each[0]}}
    calibration = {"scale": mean([d["designs"]["late_joining"]["scale"] for d in days])}
    for key in ("wait_flips_F", "no_wait_lift", "bias_to_half", "bias_to_half_adjusted"):
        calibration[key] = mean([c[key] for c in cal])
    calibration["detection_min"] = min(c["detection_min"] for c in cal)
    for key in ("wait_flips", "no_hadamard_P", "F_adjusted", "excitation_bound"):
        calibration[key] = stats.mean_of_days([c[key] for c in cal])
    # The checks that every job behind Table I runs (carryover, extrapolation, start excess) are pooled in `raw`.
    for key in ("factorized_64", "factorized_all", "factorized_P", "no_hadamard_shift", "own_time_shift"):
        calibration[key] = stats.pooled([c[key] for c in cal])
    # Table I's 100_M row is the late-joining design of Fig. 1 as `day` read it, with the `bounds` in its calibration.
    late = DESIGNS["late_joining"][0]
    fig1d = [{"day": d["day"], "job": d["job"], "arm": late, **d["designs"]["late_joining"],
              **{key: d["calibration"][key] for key in BOUNDS}} for d in days]
    sizes = [size(n, arm, fig1d if arm == late else readings(n, arm, role)) for n, arm, role in SIZES]
    size_ids = {r["job"] for row in sizes for r in row["readings"]} & {e["job_id"] for e in jobs.index(role="size")}
    size_checks = [job_checks(jobs.Job(i)) for i in sorted(size_ids, key=lambda i: jobs.Job(i).meta["submitted_utc"])]
    repeats = [
        {"n": n, "arm": arm, "readings": [
            {"day": entry["day"], "job": entry["job_id"], "arm": arm, **design(jobs.Job(entry["job_id"]), arm, n)}
            for entry in entries if (n, arm) in jobs.Job(entry["job_id"]).arms()]}
        for n, arm in STATE_REPEATS]
    # Appendix D pools the full-register independence test of the 114 qubits over the size job and the state
    # jobs. The other tests of `factorized_tests` run too: they draw from the same seeded stream before it.
    for row in repeats:
        if row["n"] == 114:
            for r in row["readings"]:
                r["factorized_all"] = factorized(jobs.Job(r["job"]), row["arm"], row["n"])["factorized_all"]
    # Table IV gives the independence tests of the largest design of each Sizes job (the 114-qubit row of Table I,
    # in the same job and qubit order) and of each job of RAW, beside its other checks.
    raw_size = raw(sizes, cal, size_checks)
    tests = {(c["job"], c["arm"]): c for c in size_checks + raw_size.get("checks", [])}
    for row in sizes:
        for r in row["readings"]:
            if (r["job"], r["arm"]) in tests:
                r.update({k: tests[r["job"], r["arm"]][k] for k in ("factorized_64", "factorized_all", "factorized_P")})
        if row["n"] == 114 and not all("factorized_all" in r for r in row["readings"]):
            raise ValueError("the readout checks of the Sizes job refer to another design than the 114-qubit row")
    arms = {row: arm for row, (arm, _) in DESIGNS.items()}
    every_state = [r for d in days for r in (*d["designs"].values(), *([d["checked"]] if "checked" in d else []))]
    every_state += [r for row in sizes + repeats for r in row["readings"]]
    return {"device": device, "days": days, "two_days": {"designs": designs, "calibration": calibration},
            "split": split.analyse(entries, designs, arms),
            "sizes": [row for row in sizes if row["readings"]], "repeats": [r for r in repeats if r["readings"]],
            "raw": raw_size, "phase_left_deg": max(abs(r["phase_deg"]) for r in every_state)}


def macros(results: dict) -> dict:
    """The text of this module's macros."""
    device, days, two_days = results["device"], results["days"], results["two_days"]
    designs, cal = two_days["designs"], two_days["calibration"]
    reference_checks = [d["designs"]["reference"]["checks"] for d in days]

    def pooled(key: str, digits: int, factor: float = 1.0) -> str:
        return fmt.paren(factor * cal[key]["mean"], abs(factor) * cal[key]["error"], digits)
    out = {
        "Ndev": str(device["qubits"]), "Tone": f"{device['t1_us']:.0f}", "Ttwo": f"{device['t2_us']:.0f}",
        "CZerr": fmt.percent(device["cz_error"], 2), "SXerr": fmt.percent(device["sx_error"], 3),
        "Readerr": fmt.percent(device["readout_error"], 2), "CZns": f"{device['cz_median_ns']:.0f}",
        "NreferenceDays": fmt.WORDS[len(days)], "DesignDates": fmt.dates([d["date"] for d in days]),
        "ChecksRef": "--".join(str(c) for c in sorted(set(reference_checks))),
        "ChecksRefOne": str(reference_checks[0]),
        "NoWaitLift": f"{cal['no_wait_lift']:.2f}", "WaitFlips": fmt.paren(*cal["wait_flips"], 3),
        "WaitFlipsF": f"{cal['wait_flips_F']:.3f}",
        "ProdSixtyFour": pooled("factorized_64", 2, 100) + "\\%", "ProdAll": pooled("factorized_all", 1, 100) + "\\%",
        "ProdP": pooled("factorized_P", 4), "ScaleHundred": f"{cal['scale']:.2f}",
        "ScaleMarginHundred": fmt.percent(cal["bias_to_half"], 2),
        "ScaleMarginHundredWorst": fmt.percent(cal["bias_to_half_adjusted"], 2),
        "CtlLockOwnShift": pooled("own_time_shift", 3),
        "StartInOneLimitHundred": fmt.paren(*cal["excitation_bound"], 4),
        "InCircuitGapHundred": pooled("no_hadamard_shift", 3, -1), "FallWorst": fmt.paren(*cal["F_adjusted"])}
    for stem, row in (("CtlLock", "reference_barriers"), ("Ctl", "reference"), ("BF", "reference_tree"),
                      ("Bare", "late_joining")):
        out[f"Tau{stem}"] = f"{designs[row]['tau']:.1f}"
    out["TauGain"] = f"{designs['reference_barriers']['tau'] / designs['late_joining']['tau']:.1f}"
    # the share of tau that one step of Fig. 1 removes: the barriers, (a) to (b), and the tree, (c) to (d)
    for stem, before, after in (("Timing", "reference_barriers", "reference"),
                                ("Tree", "reference_tree", "late_joining")):
        out[f"TauCut{stem}"] = fmt.percent(1 - designs[after]["tau"] / designs[before]["tau"], 0)
    # The text says that the tree of Fig. 1(d) has one layer more than that of Fig. 1(c).
    (layers,) = {d["designs"]["late_joining"]["layers"] for d in days}
    (tree_layers,) = {d["designs"]["reference_tree"]["layers"] for d in days}
    if layers == tree_layers + 1:
        out["DepthBare"] = str(layers)
    for row, (_, stem) in DESIGNS.items():
        out[f"F{stem}"] = fmt.paren(*designs[row]["F"])
    out["FallRaw"] = fmt.paren(*designs["late_joining"]["F_raw"])
    checked = [d["checked"]["post_selected"] for d in days if "checked" in d]
    if checked:  # the design with checks, post-selected on them, over the days that ran it
        out["FCheckedPost"] = fmt.paren(*day_mean(checked, "F"))
        out["KeptCheckedPost"] = fmt.percent(float(np.mean([c["kept"] for c in checked])), 0)
    for row in results["sizes"]:
        arm = row["arms"][0]
        if arm in ("q111", "q114"):
            word = "OneEleven" if arm == "q111" else "OneFourteen"
            out[f"F{word}"] = fmt.paren(*row["F"])
            out[f"FBoth{word}"] = fmt.paren(*day_mean(row["readings"], "F_adjusted"))
            if arm == "q114":
                (reading,) = row["readings"]
                value, error = reading["factorized_all"]  # ln(direct / product)
                out["ProdAllOneFourteenLower"] = fmt.paren(-100 * value, 100 * error, 1) + "\\%"
                out["ScaleMarginOneFourteen"] = fmt.percent(reading["bias_to_half"], 2)
                out["ScaleMarginOneFourteenWorst"] = fmt.percent(reading["bias_to_half_adjusted"], 2)
    for row in results["repeats"]:
        if row["n"] == 114:  # ln(direct / product) on the 114 qubits: each state job, then pooled with the size job
            (size_reading,) = [r for size_row in results["sizes"] if size_row["n"] == 114 for r in size_row["readings"]]
            tests = {r["day"]: r["factorized_all"] for r in row["readings"]}
            pooled_all = stats.pooled([size_reading["factorized_all"], *tests.values()])
            # Appendix D says "lower" and "higher" in words; a new sign needs new words.
            if not tests[1][0] < 0 < tests[2][0]:
                raise ValueError("the signs of the 114-qubit independence tests differ from the paper's words")
            out["ProdAllOneFourteenStateOneLower"] = fmt.paren(-100 * tests[1][0], 100 * tests[1][1], 1) + "\\%"
            out["ProdAllOneFourteenStateTwoHigher"] = fmt.paren(100 * tests[2][0], 100 * tests[2][1], 1) + "\\%"
            out["ProdAllOneFourteenPooled"] = fmt.paren(100 * pooled_all["mean"], 100 * pooled_all["error"], 1) + "\\%"
    out.update(calibration_macros(days, cal))
    out.update(split.macros(results["split"]))
    return {**out, **raw_macros(results["raw"], results["phase_left_deg"])}


def calibration_macros(days: list, cal: dict) -> dict:
    """The macros of the calibration waits of days 1 and 2, their heating qubits, and the chi^2 of the pooled tests.
    A macro whose words do not fit the data is left out, so the paper does not build."""
    checks = [d["calibration"] for d in days]
    out = {}
    # The text names the heating qubits of the day-1 job and of no other day of Fig. 1.
    first, *others = checks
    if all(heating_text([c]) == "no qubit" for c in others):
        out["HeatingDayOne"] = heating_text([first])
    # Appendices B and D give one idle wait for the days of Fig. 1, and how much later the barriered reference
    # reads out.
    idle = {f"{c['extrapolation']['waits_us'][0]:.2f}" for c in checks}
    later = {f"{c['own_wait_us'] - c['extrapolation']['waits_us'][0]:.1f}" for c in checks}
    if len(idle) == len(later) == 1:
        out.update(WaitIdle=idle.pop(), WaitOwnLater=later.pop())
    # The caption of Table IV says that the errors of the three independence tests are scaled by sqrt(chi^2 / nu),
    # each with one nu, and the no-Hadamard shift's is not (stats.pooled).
    tests = [cal[key] for key in ("factorized_64", "factorized_all", "factorized_P")]
    shift = cal["no_hadamard_shift"]
    dofs = {t["dof"] for t in (*tests, shift)}
    if all(t["chi2"] > t["dof"] for t in tests) and shift["chi2"] <= shift["dof"] and len(dofs) == 1:
        out.update({f"ChiProd{name}": f"{t['chi2']:.2f}" for name, t in zip(("SixtyFour", "All", "P"), tests)})
        out["ChiDof"] = str(dofs.pop())
    return out


def raw_macros(raw: dict, phase_left_deg: float) -> dict:
    """The macros of the raw size, from `raw`, and `state_job_macros`; none if no job reads a design of RAW. A macro
    whose value does not exist, such as the size after the largest when no larger size was read, is left out.
    phase_left_deg: the largest residual phase of every state that the export reads."""
    if not raw:
        return {}
    rows = {row["n"]: row for row in raw["sizes"]}
    below = [n for n in rows if n < max(RAW)]
    out = {"RawDate": fmt.dates([raw["date"]]), "PhaseLeftAll": f"${math.ceil(phase_left_deg - 1e-9)}^\\circ$"}
    if below:
        out["RawArms"] = f"{min(below)}--{max(below)}"
    top, after = raw["largest"]["both"], raw["next"]
    if top is not None:
        out.update(RawN=str(top), RawF=fmt.paren(*rows[top]["F_raw"]), RawFOsc=fmt.paren(*rows[top]["F_PO_raw"]),
                   RawSigma=f"{rows[top]['errors_above_half']['dfe']:.0f}")
    if after is not None and raw["smaller_all_above"]:  # the text says that every smaller state is above 1/2
        out.update(RawNextN=str(after), RawNextF=fmt.paren(*rows[after]["F_raw"]))
    if raw["slope"] is not None:
        out["RawSlope"] = f"{raw['slope'][0]:.3f}"
    return {**out, **state_job_macros(raw)}


def heating_text(checks: list) -> str:
    """The heating qubits of the extrapolation of these jobs, as the text names them: "q99" for one job, "q10 in two
    jobs and q73 in one job" for several, or "no qubit"."""
    counts = {}
    for c in checks:
        for q in c["extrapolation"]["heating"]:
            counts[int(q)] = counts.get(int(q), 0) + 1
    if not counts:
        return "no qubit"
    named = [f"q{q}" if len(checks) == 1 else f"q{q} in {fmt.WORDS[k]} job{'s' if k > 1 else ''}"
             for q, k in sorted(counts.items())]
    return ", ".join(named[:-1]) + (" and " if len(named) > 1 else "") + named[-1]


def state_job_macros(raw: dict) -> dict:
    """The macros of the readout checks that every job behind Table I runs, from `raw`. The text says that the pooled
    extrapolation difference is positive, and gives the range of `direct_shift` as a fall to a rise of F. If the data
    do not fit those words, the macros are left out, so the paper does not build."""
    pooled = raw["pooled_checks"]

    def pool(key: str) -> str:
        return fmt.paren(pooled[key]["mean"], pooled[key]["error"])
    out = {"NtableJobs": fmt.WORDS[raw["table_jobs"]], "CarryBlockSum": pool("carryover")}
    if pooled["extrapolation"]["mean"] > 0:
        out["StartZeroLine"] = pool("extrapolation")
    out.update(StartZeroLineEvery=pool("extrapolation_every_qubit"),
               StartExcessMax=fmt.percent(raw["start_excess_max"], 1),
               HeatingSizes=heating_text(raw["size_checks"]), HeatingDayThree=heating_text(raw["checks"]))
    long = {f"{w:.2f}" for w in raw["long_waits_us"]}
    if len(long) == 1:  # the text gives one long wait for every job behind Table I
        out["WaitLong"] = long.pop()
    low, high = min(raw["F_shifts"]), max(raw["F_shifts"])
    if low[0] < 0 < high[0]:
        out.update(FShiftDirectLow=fmt.paren(*low), FShiftDirectHigh=fmt.paren(*high))
    return out
