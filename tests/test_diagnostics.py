# TRAC: Unit tests for diagnostics.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math

import torch

from trac.eval.diagnostics import (
    TimingRecord,
    derived_label_recovery_diagnostics,
    residual_magnitude_summary,
    unicycle_heading_residual,
)


# ---------------------------------------------------------------------------
# TimingRecord
# ---------------------------------------------------------------------------


def test_timing_record_construction() -> None:
    """TimingRecord stores per-module and total neural timing fields verbatim."""
    record = TimingRecord(
        module1_s=0.01,
        module2_s=0.02,
        module3_s=None,
        projection_s=None,
        total_neural_s=0.03,
    )
    assert record.module1_s == 0.01
    assert record.module2_s == 0.02
    assert record.module3_s is None
    assert record.projection_s is None
    assert record.total_neural_s == 0.03


def test_timing_record_module1_only() -> None:
    """TimingRecord supports Module 1-only timing with optional downstream fields unset."""
    record = TimingRecord(
        module1_s=0.005,
        module2_s=None,
        module3_s=None,
        projection_s=None,
        total_neural_s=0.005,
    )
    assert record.module2_s is None
    assert record.module3_s is None
    assert record.total_neural_s == record.module1_s


# ---------------------------------------------------------------------------
# residual_magnitude_summary
# ---------------------------------------------------------------------------


def test_residual_magnitude_summary_zero_residual() -> None:
    """Zero residuals yield zero L2 summary statistics and frac_near_zero equal to 1."""
    B, T = 4, 10
    residual_xy = torch.zeros(B, T, 2)
    mask = torch.ones(B, T, dtype=torch.bool)
    result = residual_magnitude_summary(residual_xy, mask)

    assert result["mean_l2_residual"] == 0.0
    assert result["max_l2_residual"] == 0.0
    assert result["p95_l2_residual"] == 0.0
    assert result["frac_near_zero"] == 1.0


def test_residual_magnitude_summary_keys() -> None:
    """residual_magnitude_summary returns the expected dictionary keys."""
    B, T = 2, 8
    residual_xy = torch.randn(B, T, 2)
    mask = torch.ones(B, T, dtype=torch.bool)
    result = residual_magnitude_summary(residual_xy, mask)

    assert set(result) == {"mean_l2_residual", "max_l2_residual", "p95_l2_residual", "frac_near_zero"}


def test_residual_magnitude_summary_respects_mask() -> None:
    """Masked-out padded timesteps are ignored by residual_magnitude_summary."""
    # All valid timesteps have zero residual; padded timesteps have large values
    # but should be ignored.
    B, T = 2, 6
    residual_xy = torch.zeros(B, T, 2)
    residual_xy[:, -2:] = 100.0  # padded region
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, -2:] = False

    result = residual_magnitude_summary(residual_xy, mask)
    assert result["mean_l2_residual"] == 0.0
    assert result["max_l2_residual"] == 0.0
    assert result["frac_near_zero"] == 1.0


def test_residual_magnitude_summary_frac_near_zero_partial() -> None:
    """frac_near_zero equals the exact fraction of valid steps below the threshold."""
    # Half the valid residuals are exactly 0, half are 1.0 (l2 = 1.0 > 0.01)
    B, T = 1, 4
    residual_xy = torch.zeros(B, T, 2)
    residual_xy[0, 2:, 0] = 1.0  # last two steps have l2 = 1.0
    mask = torch.ones(B, T, dtype=torch.bool)

    result = residual_magnitude_summary(residual_xy, mask)
    assert abs(result["frac_near_zero"] - 0.5) < 1e-5


def test_residual_magnitude_summary_empty_mask() -> None:
    """An all-False mask returns zero mean residual and frac_near_zero of 1."""
    B, T = 2, 5
    residual_xy = torch.ones(B, T, 2)
    mask = torch.zeros(B, T, dtype=torch.bool)

    result = residual_magnitude_summary(residual_xy, mask)
    assert result["mean_l2_residual"] == 0.0
    assert result["frac_near_zero"] == 1.0


# ---------------------------------------------------------------------------
# unicycle_heading_residual
# ---------------------------------------------------------------------------


def test_unicycle_heading_residual_perfect_consistency() -> None:
    """Heading derived from atan2(vy, vx) should give near-zero residual."""
    B, T = 2, 10
    # Constant horizontal motion: vx = 1, vy = 0 -> heading = 0
    vx = torch.ones(B, T)
    vy = torch.zeros(B, T)
    heading = torch.atan2(vy, vx)  # all zeros

    # Build 7D state: [x, y, heading, vx, vy, ax, ay]
    state_7d = torch.stack(
        [
            torch.zeros(B, T),  # x
            torch.zeros(B, T),  # y
            heading,
            vx,
            vy,
            torch.zeros(B, T),  # ax
            torch.zeros(B, T),  # ay
        ],
        dim=-1,
    )
    mask = torch.ones(B, T, dtype=torch.bool)

    result = unicycle_heading_residual(state_7d, mask)

    assert result["mean_heading_residual_rad"] < 1e-5
    assert result["max_heading_residual_rad"] < 1e-5
    assert set(result) == {"mean_heading_residual_rad", "max_heading_residual_rad", "frac_stationary_timesteps"}


def test_unicycle_heading_residual_stationary_fraction() -> None:
    """Half the timesteps are stationary (speed = 0), half are moving."""
    B, T = 1, 8
    vx = torch.zeros(B, T)
    vy = torch.zeros(B, T)
    # First half: moving at speed 1
    vx[0, :4] = 1.0
    heading = torch.atan2(vy, vx)

    state_7d = torch.stack(
        [
            torch.zeros(B, T),
            torch.zeros(B, T),
            heading,
            vx,
            vy,
            torch.zeros(B, T),
            torch.zeros(B, T),
        ],
        dim=-1,
    )
    mask = torch.ones(B, T, dtype=torch.bool)
    result = unicycle_heading_residual(state_7d, mask)

    assert abs(result["frac_stationary_timesteps"] - 0.5) < 1e-5


def test_unicycle_heading_residual_diagonal_motion() -> None:
    """45-degree diagonal motion: heading = pi/4, atan2(1,1) = pi/4."""
    B, T = 1, 6
    speed = 1.0 / math.sqrt(2)
    vx = torch.full((B, T), speed)
    vy = torch.full((B, T), speed)
    heading = torch.atan2(vy, vx)  # pi/4

    state_7d = torch.stack(
        [
            torch.zeros(B, T),
            torch.zeros(B, T),
            heading,
            vx,
            vy,
            torch.zeros(B, T),
            torch.zeros(B, T),
        ],
        dim=-1,
    )
    mask = torch.ones(B, T, dtype=torch.bool)
    result = unicycle_heading_residual(state_7d, mask)

    assert result["mean_heading_residual_rad"] < 1e-5


# ---------------------------------------------------------------------------
# derived_label_recovery_diagnostics
# ---------------------------------------------------------------------------


def test_derived_label_recovery_linear_motion() -> None:
    """Linear constant-velocity motion should have near-perfect recovery."""
    B, T = 2, 20
    dt = 0.04
    # x increases by vx * dt each step, y stays constant
    vx_true = 2.0
    t_indices = torch.arange(T).float()
    x = vx_true * t_indices * dt  # [T]
    y = torch.zeros(T)
    positions = torch.stack([x, y], dim=-1).unsqueeze(0).expand(B, T, 2).clone()

    mask = torch.ones(B, T, dtype=torch.bool)
    result = derived_label_recovery_diagnostics(positions, mask, dt=dt)

    assert result["position_recovery_mae"] < 1e-3
    assert result["heading_consistency_mae_rad"] < 1e-3
    assert result["accel_consistency_mae"] < 1e-1  # central diff vs forward diff tolerance
    assert set(result) == {"position_recovery_mae", "heading_consistency_mae_rad", "accel_consistency_mae"}


def test_derived_label_recovery_respects_mask() -> None:
    """Padded timesteps should not inflate errors."""
    B, T = 1, 10
    dt = 0.04
    t_indices = torch.arange(T).float()
    x = 1.0 * t_indices * dt
    y = torch.zeros(T)
    positions = torch.stack([x, y], dim=-1).unsqueeze(0)

    # Only first 6 steps are valid
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :6] = True

    result_masked = derived_label_recovery_diagnostics(positions, mask, dt=dt)
    mask_full = torch.ones(B, T, dtype=torch.bool)
    result_full = derived_label_recovery_diagnostics(positions, mask_full, dt=dt)

    # Both should be small since this is linear motion
    assert result_masked["position_recovery_mae"] < 1e-3
    assert result_full["position_recovery_mae"] < 1e-3


def test_derived_label_recovery_keys() -> None:
    """derived_label_recovery_diagnostics returns the expected three error keys."""
    B, T = 1, 5
    positions = torch.randn(B, T, 2)
    mask = torch.ones(B, T, dtype=torch.bool)
    result = derived_label_recovery_diagnostics(positions, mask)
    assert set(result) == {"position_recovery_mae", "heading_consistency_mae_rad", "accel_consistency_mae"}
