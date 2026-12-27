"""Headline score and paired comparison over periods."""

from __future__ import annotations

import math

import numpy as np

BLOCK = {"weekly": 13, "daily": 28}


def marathon_score(per_period_bpb) -> float:
    """Unweighted mean of per-period BPB: every week (or day) counts equally."""
    values = np.asarray(per_period_bpb, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("need finite per-period BPB")
    return float(values.mean())


def block_bootstrap(delta, block: int, draws: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    """Mean and paired moving-block 95% interval of per-period differences."""
    delta = np.asarray(delta, dtype=np.float64)
    n = len(delta)
    block = min(n, block)
    size = (draws, math.ceil(n / block))
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=size)
    lengths = np.full(size[1], block)
    lengths[-1] = n - block * (size[1] - 1)
    sums = np.r_[0.0, np.cumsum(delta)]
    boot = (sums[starts + lengths] - sums[starts]).sum(axis=1) / n
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(delta.mean()), float(low), float(high)


def compare(candidate: dict, reference: dict, track: str, periods=None, bar: float = 0.003) -> dict:
    """Candidate minus reference, both {period id: BPB}; a win needs mean <= -bar and high < 0.

    `periods` (the official test-half ids, in time order) must be covered exactly by both.
    """
    ids = list(periods) if periods is not None else sorted(reference)
    if set(candidate) != set(ids) or set(reference) != set(ids):
        raise ValueError("candidate and reference must cover exactly the same periods")
    a = np.array([candidate[i] for i in ids], float)
    b = np.array([reference[i] for i in ids], float)
    mean, low, high = block_bootstrap(a - b, BLOCK[track])
    return {"delta": mean, "low": low, "high": high, "win": bool(mean <= -bar and high < 0)}
