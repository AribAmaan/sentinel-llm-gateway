"""A/B routing experiments: consistent sticky hashing, SRM chi-square & bootstrap CIs (Section 14)."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from sentinel.schemas import ExperimentVariant


def assign_variant(
    experiment_id: str,
    unit_id: str,
    variants: Sequence[ExperimentVariant],
) -> ExperimentVariant:
    """Deterministic sticky assignment via SHA-256(experiment_id:unit_id) -> [0, total_weight)."""
    if not variants:
        raise ValueError("Experiment must contain at least one variant")
    total_w = sum(v.weight for v in variants)
    if total_w <= 0:
        raise ValueError("Sum of variant weights must be positive")
    digest = hashlib.sha256(f"{experiment_id}:{unit_id}".encode()).digest()
    u = struct.unpack(">Q", digest[:8])[0] / float(1 << 64)
    target = u * total_w
    acc = 0.0
    for v in variants:
        acc += v.weight
        if target < acc:
            return v
    return variants[-1]


def sample_size_two_proportions(
    p_bar: float,
    delta: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Per-arm sample size from Section 14.2: n = 2*(z_{1-a/2} + z_{1-b})^2 * p*(1-p) / delta^2."""
    if not (0.0 < p_bar < 1.0):
        raise ValueError("p_bar must be strictly between 0 and 1")
    if delta <= 0.0:
        raise ValueError("delta (minimum detectable difference) must be positive")
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    n = 2.0 * ((z_alpha + z_beta) ** 2) * p_bar * (1.0 - p_bar) / (delta**2)
    return int(math.ceil(n))


@dataclass(slots=True)
class SRMResult:
    chi2: float
    p_value: float
    srm_detected: bool
    alpha: float
    observed: dict[str, int]
    expected: dict[str, float]


def srm_chi_square(
    observed_counts: dict[str, int],
    expected_weights: dict[str, float],
    *,
    alpha: float = 0.001,
) -> SRMResult:
    """Sample Ratio Mismatch (SRM) goodness-of-fit chi-square test (Section 14.1).

    Uses industry-standard strict `alpha = 0.001` by default (configurable).
    """
    keys = sorted(expected_weights)
    total_obs = sum(observed_counts.get(k, 0) for k in keys)
    total_w = sum(expected_weights[k] for k in keys)
    if total_obs == 0 or total_w <= 0:
        raise ValueError("Need positive observed counts and expected weights for SRM test")
    obs = np.array([observed_counts.get(k, 0) for k in keys], dtype=np.float64)
    exp = np.array([total_obs * (expected_weights[k] / total_w) for k in keys], dtype=np.float64)
    chi2_val, p_val = stats.chisquare(f_obs=obs, f_exp=exp)
    return SRMResult(
        chi2=round(float(chi2_val), 6),
        p_value=round(float(p_val), 6),
        srm_detected=bool(float(p_val) < alpha),
        alpha=alpha,
        observed={k: int(observed_counts.get(k, 0)) for k in keys},
        expected={k: round(float(total_obs * (expected_weights[k] / total_w)), 2) for k in keys},
    )


@dataclass(slots=True)
class BootstrapCI:
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    n_resamples: int
    n_samples: int


def _stat_fn(arr: np.ndarray, stat: str, percentile: float | None = None) -> np.ndarray:
    if stat == "mean":
        return np.mean(arr, axis=-1)
    if stat == "median":
        return np.median(arr, axis=-1)
    if stat == "percentile":
        q = 95.0 if percentile is None else percentile
        return np.percentile(arr, q, axis=-1)
    raise ValueError(f"Unsupported statistic {stat!r}")


def bootstrap_ci(
    values: Sequence[float],
    *,
    stat: str = "median",
    percentile: float | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Percentile bootstrap CI for heavy-tailed latency/cost distributions (1000+ resamples)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI of empty sequence")
    point = float(_stat_fn(arr, stat, percentile))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boots = _stat_fn(arr[idx], stat, percentile)
    alpha = 1.0 - confidence
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapCI(
        estimate=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        confidence=confidence,
        n_resamples=n_resamples,
        n_samples=int(arr.size),
    )


def bootstrap_diff_ci(
    control: Sequence[float],
    treatment: Sequence[float],
    *,
    stat: str = "median",
    percentile: float | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[BootstrapCI, float]:
    """Two-sample bootstrap CI for `(treatment - control)` plus two-sided bootstrap p-value."""
    a = np.asarray(control, dtype=np.float64)
    b = np.asarray(treatment, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("Both control and treatment must be non-empty")
    point = float(_stat_fn(b, stat, percentile) - _stat_fn(a, stat, percentile))
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, a.size, size=(n_resamples, a.size))
    idx_b = rng.integers(0, b.size, size=(n_resamples, b.size))
    diffs = _stat_fn(b[idx_b], stat, percentile) - _stat_fn(a[idx_a], stat, percentile)
    alpha = 1.0 - confidence
    lo = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    ci = BootstrapCI(
        estimate=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        confidence=confidence,
        n_resamples=n_resamples,
        n_samples=int(a.size + b.size),
    )
    return ci, round(p_val, 6)
