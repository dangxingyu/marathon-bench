"""Precision-aware temporal utilities: RFC 3339 parsing, conservative upper-bound gating & anchor step math."""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone
from typing import Literal

TimePrecision = Literal["second", "minute", "day", "month", "year"]

_STEP_RE = re.compile(r"^(\d+)(s|m|h|d|y)$", re.IGNORECASE)


def parse_iso_utc(ts: str) -> datetime:
    """Parse ISO-8601 / RFC 3339 timestamps (or YYYY-MM-DD / YYYY) into timezone-aware UTC datetime."""
    s = ts.strip()
    if len(s) == 4 and s.isdigit():
        return datetime(int(s), 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    if len(s) == 7 and s[4] == "-":
        y, m = int(s[:4]), int(s[5:7])
        return datetime(y, m, 1, 0, 0, 0, tzinfo=timezone.utc)
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
        return datetime(y, m, d, 0, 0, 0, tzinfo=timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def epoch_to_iso(epoch: int) -> str:
    """Format a UTC Unix epoch integer as RFC 3339 `YYYY-MM-DDTHH:MM:SSZ`."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def year_end_epoch(year: int) -> int:
    """Exact UTC Unix epoch of `YYYY-12-31T23:59:59Z`."""
    return int(datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())


def year_start_epoch(year: int) -> int:
    """Exact UTC Unix epoch of `YYYY-01-01T00:00:00Z`."""
    return int(datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())


def compute_available_after_epoch(
    timestamp: str,
    year: int,
    precision: TimePrecision = "second",
) -> int:
    """Compute the CONSERVATIVE upper-bound Unix epoch at which a document becomes causally visible.

    Zero-leakage guarantee for sub-year (e.g., 5-minute) snapshots:
    - `second`: exact UTC second of `timestamp`.
    - `minute`: end of that UTC minute (`:59`).
    - `day`: end of that UTC day (`23:59:59Z`), so day-only records never leak intradaily.
    - `month`: end of that calendar month (`YYYY-MM-{last_day}T23:59:59Z`).
    - `year`: end of that calendar year (`YYYY-12-31T23:59:59Z`), so year-only records
      never leak into mid-year fine-grained snapshots.
    """
    try:
        dt = parse_iso_utc(timestamp)
    except Exception:
        return year_end_epoch(year)

    if precision == "second":
        return int(dt.timestamp())
    if precision == "minute":
        dt_end = dt.replace(second=59, microsecond=0)
        return int(dt_end.timestamp())
    if precision == "day":
        dt_end = dt.replace(hour=23, minute=59, second=59, microsecond=0)
        return int(dt_end.timestamp())
    if precision == "month":
        last_day = calendar.monthrange(dt.year, dt.month)[1]
        dt_end = datetime(dt.year, dt.month, last_day, 23, 59, 59, tzinfo=timezone.utc)
        return int(dt_end.timestamp())
    # precision == "year"
    return year_end_epoch(year)


def window_floor(epoch: int, step_sec: int) -> int:
    """Start of the fixed `step_sec` window containing `epoch` (windows are aligned to the Unix epoch)."""
    if step_sec <= 0:
        raise ValueError("step_sec must be positive")
    return (int(epoch) // step_sec) * step_sec


def window_bounds(epoch: int, step_sec: int) -> tuple[int, int]:
    """Half-open window `[start, end)` of length `step_sec` that contains `epoch`.

    Windows partition time: a document with `available_after_epoch == end` belongs to the NEXT window. All
    documents of a window are visible at `as_of = end - 1` (same convention as a year, whose `as_of` is
    `year_end_epoch(y) = year_start_epoch(y + 1) - 1`). `index.TimeGatedIndex.stream_window` uses the same
    half-open convention.
    """
    start = window_floor(epoch, step_sec)
    return start, start + step_sec


def parse_as_of(value: str | int) -> int:
    """Parse an `as_of` / `snapshot_as_of` cutoff into a UTC Unix epoch integer.

    Accepts:
    - int year (e.g. `2005` -> `2005-12-31T23:59:59Z`)
    - 4-digit year string (`"2005"` -> `2005-12-31T23:59:59Z`)
    - date string (`"2024-11-05"` -> `2024-11-05T23:59:59Z`)
    - RFC 3339 timestamp (`"2024-11-05T14:05:00Z"` -> exact UTC second)
    """
    if isinstance(value, int):
        return year_end_epoch(value)
    s = value.strip()
    if len(s) == 4 and s.isdigit():
        return year_end_epoch(int(s))
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = parse_iso_utc(s).replace(hour=23, minute=59, second=59)
        return int(dt.timestamp())
    return int(parse_iso_utc(s).timestamp())


def advance_epoch(current_epoch: int, step: str) -> int:
    """Advance a UTC Unix epoch by a human-readable step (`5m`, `15m`, `1h`, `1d`, `1y`)."""
    m = _STEP_RE.match(step.strip())
    if not m:
        raise ValueError(f"Invalid step '{step}'. Expected format like '5m', '15m', '1h', '1d', or '1y'.")
    qty = int(m.group(1))
    unit = m.group(2).lower()
    if qty <= 0:
        raise ValueError("Step quantity must be positive.")

    if unit == "y":
        dt = datetime.fromtimestamp(current_epoch, tz=timezone.utc)
        return year_end_epoch(dt.year + qty)
    deltas = {
        "s": timedelta(seconds=qty),
        "m": timedelta(minutes=qty),
        "h": timedelta(hours=qty),
        "d": timedelta(days=qty),
    }
    return int((datetime.fromtimestamp(current_epoch, tz=timezone.utc) + deltas[unit]).timestamp())
