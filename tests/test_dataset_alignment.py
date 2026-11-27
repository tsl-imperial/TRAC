# TRAC: Unit tests for dataset alignment.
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

from trac.models.dataset_alignment import (
    SEVEN_CHANNEL_ORDER,
    auxiliary_seven_channel_supervision,
)
from trac.models.state_derivation import (
    derive_kinematic_state,
    derive_4d_state_from_positions,
    map_4d_to_seven_channel,
)



def _make_straight_4d(B: int = 1, T: int = 8, v: float = 2.0, theta: float = 0.0, dt: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a straight constant-velocity 4D trajectory tensor and all-valid mask.

    Args:
        B: Batch size.
        T: Number of timesteps.
        v: Constant travel speed.
        theta: Constant heading angle in radians.
        dt: Nominal timestep parameter.

    Returns:
        Tuple of (state_4d, mask) tensors with shapes (B, T, 4) and (B, T).
    """
    state_4d = torch.zeros(B, T, 4)
    for t in range(T):
        state_4d[:, t, 0] = v * math.cos(theta) * t
        state_4d[:, t, 1] = v * math.sin(theta) * t
    state_4d[:, :, 2] = theta
    state_4d[:, :, 3] = v
    mask = torch.ones(B, T, dtype=torch.bool)
    return state_4d, mask



def test_seven_channel_order_length() -> None:
    """SEVEN_CHANNEL_ORDER matches the canonical 7-channel kinematic layout."""
    assert len(SEVEN_CHANNEL_ORDER) == 7
    assert SEVEN_CHANNEL_ORDER == ("x", "y", "theta", "vx", "vy", "ax", "ay")



def test_auxiliary_supervision_zero_weight_short_circuit() -> None:
    """Auxiliary seven-channel supervision returns zero when weights are None or all zero."""
    pred_4d, mask = _make_straight_4d()
    target_7d = torch.randn(1, 8, 7)
    result = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=None)
    assert result.item() == 0.0

    result2 = auxiliary_seven_channel_supervision(
        pred_4d, target_7d, mask=mask, weights={"vx": 0.0, "vy": 0.0, "ax": 0.0, "ay": 0.0}
    )
    assert result2.item() == 0.0



def test_auxiliary_supervision_is_differentiable() -> None:
    """Auxiliary seven-channel supervision propagates non-zero gradients to 4D states."""
    pred_4d, mask = _make_straight_4d()
    pred_4d = pred_4d.requires_grad_(True)
    target_7d = torch.randn(1, 8, 7)
    weights = {"vx": 1.0, "vy": 1.0, "ax": 1.0, "ay": 1.0}
    loss = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=weights)
    loss.backward()
    assert pred_4d.grad is not None
    assert torch.any(pred_4d.grad != 0)



def test_auxiliary_supervision_zero_loss_on_consistent_trajectory() -> None:
    """Auxiliary supervision is near zero when target_7d matches map_4d_to_seven_channel."""
    # Build a 4D state, map to 7D via polar, then use that as the target.
    # Loss should be ~0 since pred and target agree.
    pred_4d, mask = _make_straight_4d(v=3.0, theta=math.pi / 6, dt=0.04)
    target_7d = map_4d_to_seven_channel(pred_4d, mask=mask, dt=0.04)
    weights = {"vx": 1.0, "vy": 1.0, "ax": 1.0, "ay": 1.0}
    loss = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=weights, dt=0.04)
    assert loss.item() < 1e-8



def test_auxiliary_supervision_per_channel_weighting() -> None:
    """Per-channel supervision weights isolate individual velocity channels."""
    pred_4d, mask = _make_straight_4d()
    target_7d = torch.zeros(1, 8, 7)
    # Only vx contributes with weight 1; others zero
    weights_vx_only = {"vx": 1.0, "vy": 0.0, "ax": 0.0, "ay": 0.0}
    loss_vx = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=weights_vx_only)
    weights_vy_only = {"vx": 0.0, "vy": 1.0, "ax": 0.0, "ay": 0.0}
    loss_vy = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=weights_vy_only)
    # Both nonzero (trajectory has nonzero vx and zero vy for theta=0)
    assert loss_vx.item() > 0.0
    assert loss_vy.item() == 0.0  # theta=0, so vy=0 => vy channel matches target 0



def test_auxiliary_supervision_non_negative() -> None:
    """Auxiliary seven-channel supervision loss is non-negative."""
    pred_4d, mask = _make_straight_4d()
    target_7d = torch.randn(1, 8, 7)
    weights = {"vx": 1.0, "vy": 1.0, "ax": 0.5, "ay": 0.5}
    loss = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=weights)
    assert loss.item() >= 0.0



def test_auxiliary_supervision_mask_excludes_boundary_mismatch() -> None:
    """Trimmed supervision_mask excludes boundary target corruption from the loss."""
    # Target agrees with the prediction everywhere, then is corrupted at the
    # first/last 2 valid samples. A trimmed supervision_mask must zero the
    # loss while the full mask keeps it positive.
    pred_4d, mask = _make_straight_4d(v=3.0, theta=0.3, dt=0.04)
    target_7d = map_4d_to_seven_channel(pred_4d, mask=mask, dt=0.04)
    target_7d[:, :2] += 5.0
    target_7d[:, -2:] += 5.0
    weights = {"vx": 1.0, "vy": 1.0, "ax": 1.0, "ay": 1.0}
    full = auxiliary_seven_channel_supervision(pred_4d, target_7d, mask=mask, weights=weights, dt=0.04)
    interior = mask.clone()
    interior[:, :2] = False
    interior[:, -2:] = False
    trimmed = auxiliary_seven_channel_supervision(
        pred_4d, target_7d, mask=mask, weights=weights, dt=0.04, supervision_mask=interior
    )
    assert full.item() > 0.0
    assert trimmed.item() < 1e-10



def test_auxiliary_supervision_mapping_stencils_unaffected_by_supervision_mask() -> None:
    """Passing supervision_mask trims the MSE without altering finite-difference stencils."""
    # A trimmed supervision_mask restricts only the MSE. Trimming the validity
    # mask itself would shift the near-boundary interior samples onto one-sided
    # stencils, which for a quadratic speed ramp gives a different (wrong) ax.
    T = 10
    state_4d = torch.zeros(1, T, 4)
    t = torch.arange(T, dtype=torch.float32)
    state_4d[0, :, 3] = 0.1 * t * t
    mask = torch.ones(1, T, dtype=torch.bool)
    target_7d = map_4d_to_seven_channel(state_4d, mask=mask, dt=0.04)
    interior = mask.clone()
    interior[:, :2] = False
    interior[:, -2:] = False
    weights = {"ax": 1.0}
    correct = auxiliary_seven_channel_supervision(
        state_4d, target_7d, mask=mask, weights=weights, dt=0.04, supervision_mask=interior
    )
    stencil_shifted = auxiliary_seven_channel_supervision(
        state_4d, target_7d, mask=interior, weights=weights, dt=0.04
    )
    assert correct.item() < 1e-10
    assert stencil_shifted.item() > 1e-6



def test_4d_to_7d_consistent_with_dataset_helper_on_noise_free_trajectory() -> None:
    """Polar 4D-to-7D mapping agrees with Cartesian kinematic derivation on noise-free motion."""
    # On a noise-free constant-velocity trajectory, the polar map and Cartesian
    # derivation should agree to within 1e-4 at interior steps.
    T = 20
    dt = 0.04
    v, theta = 3.0, math.pi / 5
    positions = torch.zeros(1, T, 2)
    for t in range(T):
        positions[0, t, 0] = v * math.cos(theta) * t * dt
        positions[0, t, 1] = v * math.sin(theta) * t * dt
    mask = torch.ones(1, T, dtype=torch.bool)
    state_4d = derive_4d_state_from_positions(positions, mask=mask, dt=dt)
    state_7d_polar = map_4d_to_seven_channel(state_4d, mask=mask, dt=dt)
    state_7d_cartesian = derive_kinematic_state(positions, mask=mask, dt=dt)
    # vx, vy should agree at interior steps
    interior = slice(1, T - 1)
    assert torch.allclose(state_7d_polar[0, interior, 3], state_7d_cartesian[0, interior, 3], atol=1e-4)
    assert torch.allclose(state_7d_polar[0, interior, 4], state_7d_cartesian[0, interior, 4], atol=1e-4)
