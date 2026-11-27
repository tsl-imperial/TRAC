# TRAC: Seed-stable saturation rule for the capacity sweep.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Seed-stable saturation rule for the capacity sweep.

Applied per seed first, then checked for cross-seed stability.
Never apply to averaged-over-seeds data — that hides per-seed disagreement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class SeedKneeResult:
    seed_idx: int
    grid_param_counts: list[int]
    grid_val_ades: list[float]
    argmin_idx: int        # index of the minimum val_ade grid point
    argmin_capacity: int   # param_count at argmin
    knee_idx: int          # index of the saturation knee (walk left from argmin)
    knee_capacity: int     # param_count at the knee
    saturated_within_grid: bool  # False if the curve is still improving at the last grid point


@dataclass
class SaturationResult:
    per_seed_knees: list[SeedKneeResult]
    saturation_seed_unstable: bool   # True if knees disagree by > 1 grid step
    consensus_knee_capacity: int | None  # set only when saturation_seed_unstable is False
    consensus_knee_param_count: int | None
    param_count: int | None  # same as consensus_knee_param_count when stable


def find_knee_for_seed(
    param_counts: Sequence[int],
    val_ades: Sequence[float],
    threshold_pct: float,
    seed_idx: int = 0,
) -> SeedKneeResult:
    """Find the saturation knee for a single seed.

    Handles:
    - Normal plateau: smallest capacity where next-larger improves val_ade by < threshold_pct.
    - U-shaped / overfit: val_ade increases at larger capacity — argmin is the knee, then
      walk left while relative improvement from the next-smaller point is >= threshold_pct.
    - Tie-break: toward smaller capacity.
    - Monotone-still-improving: knee = largest grid point, saturated_within_grid=False.

    Args:
        param_counts: Parameter counts for each grid point.
        val_ades: Validation ADE values corresponding to ``param_counts``.
        threshold_pct: Relative improvement threshold in percent (e.g. 2.0 means 2%).
        seed_idx: Index identifying the seed being evaluated.

    Returns:
        Per-seed saturation knee result.
    """
    n = len(param_counts)
    assert n == len(val_ades), "param_counts and val_ades must have the same length"
    assert n >= 1, "Need at least one grid point"
    counts = list(param_counts)
    ades = list(val_ades)

    # Sort by param count ascending.
    order = sorted(range(n), key=lambda i: counts[i])
    counts = [counts[i] for i in order]
    ades = [ades[i] for i in order]

    # Find argmin (handles U-shape).
    argmin_idx = min(range(n), key=lambda i: ades[i])
    argmin_capacity = counts[argmin_idx]

    def rel_improvement(ade_from: float, ade_to: float) -> float:
        """Compute relative improvement from ``ade_from`` to ``ade_to`` in percent.

        Args:
            ade_from: Baseline validation ADE value.
            ade_to: Comparison validation ADE value.

        Returns:
            Percentage reduction in ADE (positive indicates improvement).
        """
        if ade_from <= 0:
            return 0.0
        return (ade_from - ade_to) / ade_from * 100.0

    # Walk left from argmin to find the knee: the leftmost point from which
    # the improvement going right is >= threshold_pct.
    knee_idx = argmin_idx
    for i in range(argmin_idx - 1, -1, -1):
        if rel_improvement(ades[i], ades[knee_idx]) >= threshold_pct:
            # Moving from i to knee_idx is a significant improvement — keep knee_idx.
            break
        else:
            # Moving from i to knee_idx is sub-threshold — i could be the knee instead.
            knee_idx = i

    saturated_within_grid = argmin_idx < n - 1 or (
        argmin_idx == n - 1 and rel_improvement(ades[n - 2], ades[n - 1]) < threshold_pct
        if n >= 2 else True
    )

    return SeedKneeResult(
        seed_idx=seed_idx,
        grid_param_counts=counts,
        grid_val_ades=ades,
        argmin_idx=argmin_idx,
        argmin_capacity=argmin_capacity,
        knee_idx=knee_idx,
        knee_capacity=counts[knee_idx],
        saturated_within_grid=saturated_within_grid,
    )


def check_seed_stability(
    seed_results: list[SeedKneeResult],
    max_grid_steps: int = 1,
) -> SaturationResult:
    """Check whether knee capacities agree across seeds within ``max_grid_steps``.

    Args:
        seed_results: Per-seed saturation knee results.
        max_grid_steps: Maximum allowed grid-step separation between any two seeds' knees.

    Returns:
        Saturation stability summary with consensus capacity when stable, or
        ``saturation_seed_unstable=True`` and ``None`` consensus fields otherwise.
    """
    if not seed_results:
        return SaturationResult(
            per_seed_knees=[],
            saturation_seed_unstable=False,
            consensus_knee_capacity=None,
            consensus_knee_param_count=None,
            param_count=None,
        )

    # Use the first seed's grid as the reference for step distance.
    ref_counts = seed_results[0].grid_param_counts
    knee_caps = [r.knee_capacity for r in seed_results]

    def grid_distance(cap_a: int, cap_b: int) -> int:
        """Return the number of grid steps between two capacities in the reference grid.

        Args:
            cap_a: First capacity value.
            cap_b: Second capacity value.

        Returns:
            Absolute index distance between the nearest reference grid points.
        """
        idx_a = min(range(len(ref_counts)), key=lambda i: abs(ref_counts[i] - cap_a))
        idx_b = min(range(len(ref_counts)), key=lambda i: abs(ref_counts[i] - cap_b))
        return abs(idx_a - idx_b)

    max_dist = 0
    for i in range(len(knee_caps)):
        for j in range(i + 1, len(knee_caps)):
            max_dist = max(max_dist, grid_distance(knee_caps[i], knee_caps[j]))

    unstable = max_dist > max_grid_steps

    if unstable:
        return SaturationResult(
            per_seed_knees=seed_results,
            saturation_seed_unstable=True,
            consensus_knee_capacity=None,
            consensus_knee_param_count=None,
            param_count=None,
        )

    # Consensus: pick the smallest knee capacity (tie-break toward smaller capacity).
    consensus_cap = min(knee_caps)
    # Find its index and the reference param_count.
    ref_idx = min(range(len(ref_counts)), key=lambda i: abs(ref_counts[i] - consensus_cap))
    consensus_param_count = ref_counts[ref_idx]

    return SaturationResult(
        per_seed_knees=seed_results,
        saturation_seed_unstable=False,
        consensus_knee_capacity=consensus_cap,
        consensus_knee_param_count=consensus_param_count,
        param_count=consensus_param_count,
    )
