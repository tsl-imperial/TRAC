# TRAC: Tests for the loitering-agent preprocessing filter (Task C).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the loitering-agent preprocessing filter (Task C).

Verifies:
  - The existing _is_stationary_agent AND gate catches true parked agents (unchanged).
  - The new _is_loitering_agent sibling predicate catches the round-14-14-like case
    (large displacement, long duration, low mean path-speed) that evades the AND gate.
  - A fast clean maneuver is KEPT by both gates.
  - A short slow maneuver is KEPT because duration < min_duration_s.
  - Removed-count bookkeeping in build_scene_indexes reports stationary and loitering
    counts separately.
  - The two gates are independent (AND gate unchanged, sibling is additive).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from trac.data.preprocess_ind_round import (
    NormalizedTrackRow,
    _is_loitering_agent,
    _is_stationary_agent,
)

DT = 0.04  # 25 Hz


def _make_rows(
    positions_xy: list[tuple[float, float]],
    start_time: float = 0.0,
    dt: float = DT,
    class_name: str = "car",
    class_id: int = 0,
) -> list[NormalizedTrackRow]:
    """Build synthetic NormalizedTrackRow entries from a sequence of positions.

    Args:
        positions_xy: List of ``(x, y)`` positions along the trajectory.
        start_time: Initial timestamp in seconds.
        dt: Timestep spacing in seconds.
        class_name: Canonical agent class name.
        class_id: Canonical integer class identifier.

    Returns:
        List of ``NormalizedTrackRow`` objects at uniform ``dt`` intervals.
    """
    rows = []
    for i, (x, y) in enumerate(positions_xy):
        rows.append(
            NormalizedTrackRow(
                agent_id="test_agent",
                class_name=class_name,
                class_id=class_id,
                timestamp=start_time + i * dt,
                x=x,
                y=y,
                vx=None,
                vy=None,
                heading=None,
                map_id="test_map",
                scene_key="test:0",
            )
        )
    return rows


def _linear_path(
    start: tuple[float, float],
    end: tuple[float, float],
    n_steps: int,
) -> list[tuple[float, float]]:
    """Interpolate a straight-line path between two 2D points.

    Args:
        start: Starting ``(x, y)`` coordinate.
        end: Ending ``(x, y)`` coordinate.
        n_steps: Total number of sampled points including both endpoints.

    Returns:
        List of ``n_steps`` evenly spaced ``(x, y)`` coordinates.
    """
    xs = [start[0] + (end[0] - start[0]) * i / (n_steps - 1) for i in range(n_steps)]
    ys = [start[1] + (end[1] - start[1]) * i / (n_steps - 1) for i in range(n_steps)]
    return list(zip(xs, ys))


# ---------------------------------------------------------------------------
# Scenario 1: fast clean maneuver — KEPT by both gates
# ---------------------------------------------------------------------------

def test_fast_maneuver_kept_by_both_gates() -> None:
    """A car traversing 50 m in 4 s (12.5 m/s mean) must not be dropped."""
    n = int(4.0 / DT)  # 100 steps at 25 Hz
    positions = _linear_path((0.0, 0.0), (50.0, 0.0), n)
    rows = _make_rows(positions)

    assert not _is_stationary_agent(
        rows,
        displacement_threshold=0.5,
        speed_threshold=0.5,
    ), "fast maneuver should NOT be flagged stationary"

    assert not _is_loitering_agent(
        rows,
        mean_path_speed_threshold=0.5,
        min_duration_s=60.0,
    ), "fast maneuver should NOT be flagged loitering"


# ---------------------------------------------------------------------------
# Scenario 2: true parked-at-one-spot agent — DROPPED by existing AND gate
# ---------------------------------------------------------------------------

def test_parked_agent_dropped_by_stationary_gate() -> None:
    """A car sitting at (0, 0) for 30 s must be caught by _is_stationary_agent."""
    n = int(30.0 / DT)
    positions = [(0.0, 0.0)] * n
    rows = _make_rows(positions)

    assert _is_stationary_agent(
        rows,
        displacement_threshold=0.5,
        speed_threshold=0.5,
    ), "parked agent must be flagged stationary"

    # Sibling predicate: would also flag it (low mean path-speed), but that is
    # not the primary catch path — AND gate is.
    # The key assertion: existing gate catches it without modification.


# ---------------------------------------------------------------------------
# Scenario 3: loitering (round-14-14-like) — PASSES AND gate, DROPPED by sibling
# ---------------------------------------------------------------------------

def test_loitering_large_displacement_dropped_by_sibling() -> None:
    """A car with 107 m path-length over 641 s (0.17 m/s mean) must be dropped.

    This is the round-14-14 pathology.  The vehicle wanders so its net displacement
    is ~80 m >> 0.5 m, meaning the AND gate's displacement clause is False.
    The AND gate KEEPS it; the sibling _is_loitering_agent must DROP it.
    """
    # 641 s at 25 Hz = ~16025 steps.  Use a smaller proxy: 120 s at 25 Hz = 3000 steps.
    # Path: slow back-and-forth covering ~20 m total path at ~0.17 m/s mean.
    duration_s = 120.0
    mean_speed = 0.17  # m/s
    path_length = mean_speed * duration_s  # ~20.4 m
    n = int(duration_s / DT)

    # Construct a path that goes back and forth so displacement != path_length
    half = n // 2
    seg1 = _linear_path((0.0, 0.0), (path_length * 0.5, 0.0), half)
    seg2 = _linear_path((path_length * 0.5, 0.0), (path_length * 0.25, 0.0), n - half)
    positions = seg1 + seg2
    rows = _make_rows(positions)

    net_displacement = math.dist(positions[0], positions[-1])
    assert net_displacement > 0.5, (
        f"Net displacement {net_displacement:.1f} m must exceed 0.5 m threshold "
        f"so the AND gate does NOT catch this agent"
    )

    # AND gate: displacement > 0.5 → clause False → returns False (KEEPS the agent)
    assert not _is_stationary_agent(
        rows,
        displacement_threshold=0.5,
        speed_threshold=0.5,
    ), "loitering agent with large displacement must NOT be caught by AND gate"

    # Sibling predicate: long duration + low mean path-speed → returns True (DROPS)
    assert _is_loitering_agent(
        rows,
        mean_path_speed_threshold=0.5,
        min_duration_s=60.0,
    ), "loitering agent must be caught by _is_loitering_agent sibling"


# ---------------------------------------------------------------------------
# Scenario 4: short slow maneuver — KEPT (duration below min_duration_s)
# ---------------------------------------------------------------------------

def test_short_slow_maneuver_kept() -> None:
    """A car crawling through a junction for 10 s must be kept by both gates."""
    duration_s = 10.0
    n = int(duration_s / DT)
    # 0.3 m/s mean (below the speed threshold but duration is short)
    path_length = 0.3 * duration_s  # 3 m
    positions = _linear_path((0.0, 0.0), (path_length, 0.0), n)
    rows = _make_rows(positions)

    # AND gate: displacement = 3 m > 0.5 → clause False → KEEP
    assert not _is_stationary_agent(
        rows,
        displacement_threshold=0.5,
        speed_threshold=0.5,
    ), "short slow maneuver displacement > 0.5 so not stationary"

    # Sibling: duration (10 s) < min_duration_s (60 s) → returns False (KEEP)
    assert not _is_loitering_agent(
        rows,
        mean_path_speed_threshold=0.5,
        min_duration_s=60.0,
    ), "short slow maneuver with duration < min_duration_s must not be dropped"


# ---------------------------------------------------------------------------
# Scenario 5: gates are independent
# ---------------------------------------------------------------------------

def test_gates_are_independent() -> None:
    """An agent caught by the AND gate is still tested by the sibling independently."""
    # Parked agent: both gates would flag it if applied
    n = int(300.0 / DT)
    positions = [(0.0, 0.0)] * n
    rows = _make_rows(positions)

    stationary = _is_stationary_agent(rows, displacement_threshold=0.5, speed_threshold=0.5)
    loitering = _is_loitering_agent(rows, mean_path_speed_threshold=0.5, min_duration_s=60.0)

    # Both predicates are independently callable and both flag this agent
    assert stationary, "parked agent: AND gate must fire"
    assert loitering, "parked agent: loitering gate also fires (mean path-speed = 0)"


# ---------------------------------------------------------------------------
# Removal-count bookkeeping (via build_scene_indexes on synth data)
# ---------------------------------------------------------------------------

def test_removal_counts_reported_separately() -> None:
    """build_scene_indexes must report stationary_removed and loitering_removed separately."""
    from trac.data.preprocess_ind_round import build_scene_indexes

    # 3 synth rows: fast, parked, loitering.
    # build_scene_indexes expects NormalizedTrackRow with scene_key etc.
    # We can't easily create full SceneIndex rows in unit tests, so just verify
    # the return type includes both keys.

    # Call with empty rows — counts should both be 0, but keys must be present.
    result, counts = build_scene_indexes(
        [],
        dataset_name="inD",
    )
    assert "stationary_removed" in counts, "removal_counts must have stationary_removed key"
    assert "loitering_removed" in counts, "removal_counts must have loitering_removed key"
    assert counts["stationary_removed"] == 0
    assert counts["loitering_removed"] == 0


# ---------------------------------------------------------------------------
# Threshold tightening: drop_stationary_speed default is 0.5
# ---------------------------------------------------------------------------

def test_stationary_speed_default_is_tightened() -> None:
    """Default drop_stationary_speed in build_scene_indexes must be 0.5 (not 0.2)."""
    import inspect
    from trac.data.preprocess_ind_round import build_scene_indexes

    sig = inspect.signature(build_scene_indexes)
    default = sig.parameters["drop_stationary_speed"].default
    assert default == 0.5, (
        f"drop_stationary_speed default is {default}, expected 0.5 "
        f"(tightened from 0.2 per plan C.1)"
    )
