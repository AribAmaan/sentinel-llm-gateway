"""Tests for A/B experiment sticky hashing, sample size formula, SRM & bootstrap CIs."""

from __future__ import annotations

from sentinel.routing.experiments import (
    assign_variant,
    bootstrap_ci,
    bootstrap_diff_ci,
    sample_size_two_proportions,
    srm_chi_square,
)
from sentinel.schemas import ExperimentVariant


def test_consistent_sticky_assignment_and_balance() -> None:
    variants = [
        ExperimentVariant(name="control", provider="p1", model="m1", weight=0.5),
        ExperimentVariant(name="treatment", provider="p2", model="m2", weight=0.5),
    ]
    first = assign_variant("exp-1", "user-abc", variants).name
    assert all(assign_variant("exp-1", "user-abc", variants).name == first for _ in range(20))

    counts = {"control": 0, "treatment": 0}
    for i in range(2000):
        counts[assign_variant("exp-1", f"u-{i}", variants).name] += 1
    srm = srm_chi_square(counts, {"control": 0.5, "treatment": 0.5}, alpha=0.001)
    assert not srm.srm_detected


def test_srm_detects_broken_split() -> None:
    srm = srm_chi_square({"control": 620, "treatment": 380}, {"control": 0.5, "treatment": 0.5})
    assert srm.srm_detected and srm.p_value < 0.001


def test_sample_size_and_bootstrap_ci() -> None:
    # Classic benchmark: p=0.5, delta=0.10, alpha=0.05, power=0.80 -> ~393 per arm
    n = sample_size_two_proportions(0.5, 0.10, alpha=0.05, power=0.80)
    assert 380 <= n <= 410

    a = [10.0, 11.0, 12.0, 10.5, 11.5, 12.5, 10.2, 11.8] * 10
    b = [4.0, 4.5, 5.0, 4.2, 4.8, 5.1, 4.3, 4.7] * 10
    ci = bootstrap_ci(a, stat="median", n_resamples=1200)
    assert ci.ci_low <= ci.estimate <= ci.ci_high
    diff_ci, p_val = bootstrap_diff_ci(a, b, stat="median", n_resamples=1200)
    assert diff_ci.estimate < -5.0 and diff_ci.ci_high < 0.0 and p_val < 0.01
