"""Small, dependency-free statistics used by aggregation and reporting."""

import math
import random
from typing import Any, Dict, List, Optional, Sequence


def rate(numerator: int, denominator: int, **extra: Any) -> Dict[str, Any]:
    """A proportion that always carries its counts (None if no population)."""
    return {
        "value": (numerator / denominator) if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        **extra,
    }


def mean_of(values: Sequence[Optional[float]], missing: int = 0) -> Dict[str, Any]:
    """Mean of defined values; None values are counted, not averaged."""
    defined = [float(v) for v in values if v is not None]
    return {
        "mean": (sum(defined) / len(defined)) if defined else None,
        "n": len(defined),
        "undefined": len(values) - len(defined),
        "missing": missing,
    }


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolation percentile (numpy's default), q in [0, 100]."""
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    data = sorted(float(v) for v in values)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * q / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    return data[lower] + (data[upper] - data[lower]) * (position - lower)


def latency_summary(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    defined = [float(v) for v in values if v is not None]
    return {
        "n": len(defined),
        "mean_ms": (sum(defined) / len(defined)) if defined else None,
        "p50_ms": percentile(defined, 50),
        "p95_ms": percentile(defined, 95),
        "max_ms": max(defined) if defined else None,
    }


def bootstrap_mean_ci(differences: Sequence[float], *, resamples: int = 2000,
                      confidence: float = 0.95, seed: int = 0) -> Dict[str, Any]:
    """Percentile bootstrap CI for the mean of paired differences.

    Deterministic for a given seed. With fewer than 2 pairs no interval is
    computed.
    """
    n = len(differences)
    mean = (sum(differences) / n) if n else None
    if n < 2:
        return {"n": n, "mean_difference": mean, "ci_low": None,
                "ci_high": None, "confidence": confidence}
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(resamples):
        sample = [differences[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    alpha = (1 - confidence) / 2 * 100
    return {
        "n": n,
        "mean_difference": mean,
        "ci_low": percentile(means, alpha),
        "ci_high": percentile(means, 100 - alpha),
        "confidence": confidence,
    }
