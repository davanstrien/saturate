"""Checks for the settings a caller passes in: one table per entry point, one check for all.

A setting that cannot work is refused when the object is built, with a message that names the
setting, the range it needs and the value given, not discovered mid-run.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, cast


@dataclass(frozen=True)
class Setting:
    """One numeric setting: whole or real, and its range. `low_open` / `high_open` exclude
    that end; `optional` allows None."""

    name: str
    whole: bool
    low: float = -math.inf
    high: float = math.inf
    low_open: bool = False
    high_open: bool = False
    optional: bool = False

    def requirement(self) -> str:
        """What the setting needs, in words, e.g. `0 < kv_hi <= 1, a number`."""
        low = "<" if self.low_open else "<="
        high = "<" if self.high_open else "<="
        if self.low == -math.inf and self.high == math.inf and not (self.low_open or self.high_open):
            text = self.name
        elif self.high == math.inf and not self.high_open:  # no upper bound: `step >= 1`
            text = f"{self.name} {'>' if self.low_open else '>='} {_number(self.low)}"
        else:
            text = f"{_number(self.low)} {low} {self.name} {high} {_number(self.high)}"
        text += ", a whole number" if self.whole else ", a number"
        return text + (" or None" if self.optional else "")

    def allows(self, value: object) -> bool:
        """None only when optional; a whole setting takes an int (Python's or NumPy's); a real
        one also takes a float, Fraction or Decimal. Never a bool, a string, nan or an array."""
        if value is None:
            return self.optional
        if isinstance(value, bool):  # True is an int to Python, never a window or a share
            return False
        kinds = (numbers.Integral,) if self.whole else (numbers.Real, Decimal)
        if not isinstance(value, kinds):
            return False
        if isinstance(value, float) and math.isnan(value):
            return False
        if isinstance(value, Decimal) and value.is_nan():  # NaN or sNaN: neither compares
            return False
        number = cast(float, value)  # for the type checker: a real number, comparable with the bounds
        above = number > self.low if self.low_open else number >= self.low
        below = number < self.high if self.high_open else number <= self.high
        return bool(above and below)  # a NumPy comparison gives numpy.bool_


def _number(bound: float) -> str:
    """A bound as written in the table: 1, 1,000,000,000, 0.5, inf (repr keeps every digit)."""
    if isinstance(bound, int):
        return f"{bound:,}"
    return repr(bound)


def check(owner: str, table: tuple[Setting, ...], values: dict[str, object]) -> None:
    """Raise ValueError for the first setting in `table` whose value in `values` it does not
    allow."""
    for setting in table:
        value = values[setting.name]
        if not setting.allows(value):
            raise ValueError(f"{owner} requires {setting.requirement()}, not {value!r}")


def _infinite(value: object) -> bool:
    """Whether the number given is infinite itself (a huge finite Decimal is not, though it
    becomes inf as a float)."""
    if isinstance(value, Decimal):
        return value.is_infinite()
    if isinstance(value, (numbers.Integral, Fraction)):
        return False
    return math.isinf(cast(float, value))


def native(
    owner: str, setting: Setting, value: object, *, allow_zero_underflow: bool = True
) -> int | float | None:
    """Coerce an allowed setting value to Python's native int or float (or None), refusing
    values whose float conversion overflows, rounds onto an excluded bound, or (when
    `allow_zero_underflow=False`, e.g. durations where 0 means no timer) underflows from > 0 to 0.0."""
    if value is None:
        return None
    if setting.whole:
        return int(cast(int, value))
    try:
        number = float(cast(float, value))
    except OverflowError:
        raise ValueError(f"{owner} requires {setting.requirement()}, not {value!r} (too large)") from None
    if not allow_zero_underflow and cast(float, value) > 0 and number == 0:
        raise ValueError(
            f"{owner} requires {setting.requirement()}, not {value!r}: it rounds to 0.0 as a "
            "float, which would mean no limit"
        )
    if not setting.allows(number) or (math.isinf(number) and not _infinite(value)):
        raise ValueError(
            f"{owner} requires {setting.requirement()}, not {value!r}: it becomes {number!r} as a float"
        )
    return number


def coerce(owner: str, table: tuple[Setting, ...], values: dict[str, object]) -> dict[str, Any]:
    """Validate `values` against `table` and return them coerced to native Python ints/floats."""
    check(owner, table, values)
    return {setting.name: native(owner, setting, values[setting.name]) for setting in table}


def seconds(name: str, *, optional: bool = False, infinite: bool = False) -> Setting:
    """A duration in seconds, 0 or more. Finite unless `infinite`: an infinite HTTP timeout
    fails every request."""
    return Setting(name, whole=False, low=0, high_open=not infinite, optional=optional)


PHASES = ("connect", "write", "pool")
TIMEOUT_PHASES = {phase: seconds(f"timeouts[{phase!r}]", optional=True) for phase in PHASES}
SIGNAL_SOURCES = ("auto", "none")
DURATION_SETTINGS = (
    seconds("read_timeout", optional=True),  # 0 or None: no read limit; None needs retry_budget_s
    seconds("retry_budget_s", optional=True, infinite=True),  # 0: the first attempt only
)


def check_signal_source(owner: str, signal_source: object) -> None:
    """Refuse a signal source outside (`auto`, `none`) before any probe or scrape starts."""
    if signal_source not in SIGNAL_SOURCES:
        raise ValueError(f"{owner} requires signal_source in {SIGNAL_SOURCES}, not {signal_source!r}")


def check_durations(
    owner: str, read_timeout: object, retry_budget_s: object
) -> tuple[float | None, float | None]:
    """Validate a row's two durations (`read_timeout`, `retry_budget_s`) and return native floats.
    `read_timeout=None` (no read limit) needs an explicit `retry_budget_s`."""
    check(
        owner,
        DURATION_SETTINGS,
        {"read_timeout": read_timeout, "retry_budget_s": retry_budget_s},
    )
    if read_timeout is None and retry_budget_s is None:
        raise ValueError(f"{owner} requires retry_budget_s when read_timeout is None")
    return (
        native(owner, DURATION_SETTINGS[0], read_timeout, allow_zero_underflow=False),
        native(owner, DURATION_SETTINGS[1], retry_budget_s, allow_zero_underflow=False),
    )


def check_timeouts(owner: str, timeouts: object) -> dict[str, float | None] | None:
    """Validate a mapping of the non-read HTTP phase timeouts (`connect`, `write`, `pool`) and
    return native floats (None or 0 means no limit, as in `Timeouts`)."""
    if timeouts is None:
        return None
    if not isinstance(timeouts, Mapping):
        raise ValueError(f"{owner} requires timeouts to be a dict or None, not {timeouts!r}")
    unknown = sorted(set(timeouts) - set(PHASES))
    if unknown:
        raise ValueError(f"{owner} timeouts: unknown phase(s) {unknown}; the read timeout is read_timeout")
    check(
        owner,
        tuple(TIMEOUT_PHASES.values()),
        {TIMEOUT_PHASES[phase].name: timeouts.get(phase) for phase in PHASES},
    )
    return {
        phase: native(owner, TIMEOUT_PHASES[phase], value, allow_zero_underflow=False)
        for phase, value in timeouts.items()
    }
