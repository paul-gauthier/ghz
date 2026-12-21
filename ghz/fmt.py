"""Number formats of the paper's macros."""
from __future__ import annotations

import math

WORDS = ("zero", "one", "two", "three", "four", "five", "six")  # a small count in words
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")


def paren(value: float, error: float, digits: int | None = None) -> str:
    """value(error): 0.6912 +- 0.0061 is 0.691(6). With no `digits`, the error has one digit, or two when its first
    digit is 1: 0.458 +- 0.013 is 0.458(13)."""
    if digits is None:
        first = math.floor(math.log10(error))  # the decimal place of the error's first digit
        digits = max(0, -first + (1 if error < 2 * 10 ** first else 0))
    if round(value, digits) == 0:
        value = 0.0  # no minus sign on a zero
    return f"{value:.{digits}f}({round(error * 10 ** digits):d})"


def fixed(value: float, digits: int = 2) -> str:
    """A number with fixed decimals, and no minus sign on a zero."""
    return f"{round(value, digits) + 0.0:.{digits}f}"


def dates(days: list) -> str:
    """UTC dates "YYYYMMDD" of one month, as the text gives them: "12 December 2026", or "22 and 23 November 2026"."""
    (month,) = {d[:6] for d in days}
    numbers = [str(int(d[6:8])) for d in sorted(days)]
    joined = ", ".join(numbers[:-1]) + (" and " if len(numbers) > 1 else "") + numbers[-1]
    return f"{joined} {MONTHS[int(month[4:]) - 1]} {month[:4]}"


def percent(value: float, digits: int) -> str:
    """A share as a percentage: 0.7895 is 79\\% with no digit."""
    return f"{100 * value:.{digits}f}\\%"
