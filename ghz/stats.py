"""The rules that combine shot quarters and jobs (Appendix C, "Execution protocol and statistics")."""
from __future__ import annotations

import numpy as np


def standard_error(values) -> float:
    """The standard error of the mean, from the scatter."""
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def mean_of_days(rows) -> list:
    """[mean, error] from each day's (value, error). The error is the larger of the standard error of the mean and
    the rms of the single-job errors."""
    value, error = np.array(rows, dtype=float).T
    return [float(value.mean()), max(standard_error(value), float(np.sqrt(np.mean(error ** 2))))]


def pooled(rows) -> dict:
    """A test pooled over jobs from each job's (value, error): the inverse-variance weighted mean and its error,
    scaled by sqrt(chi2 / dof) when chi2 exceeds dof."""
    value, error = np.array(rows, dtype=float).T
    weight = 1 / error ** 2
    mean = float((weight * value).sum() / weight.sum())
    chi2, dof = float((weight * (value - mean) ** 2).sum()), len(value) - 1
    scale = float(np.sqrt(chi2 / dof)) if chi2 > dof else 1.0
    return {"mean": mean, "error": float(scale / np.sqrt(weight.sum())), "chi2": chi2, "dof": dof}
