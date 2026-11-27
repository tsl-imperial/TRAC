# TRAC: Unit tests for kinematic smoothness.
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

from trac.losses.kinematic_smoothness import kinematic_smoothness_loss



def test_kinematic_smoothness_rejects_wrong_dim() -> None:
    """Verify kinematic_smoothness_loss raises ValueError on non-4D state tensors."""
    state = torch.zeros(1, 5, 7)
    mask = torch.ones(1, 5, dtype=torch.bool)
    try:
        kinematic_smoothness_loss(state, mask=mask)
        assert False, "Expected ValueError"
    except ValueError:
        pass



def test_kinematic_smoothness_zero_for_constant_state() -> None:
    """Verify kinematic_smoothness_loss is zero for a constant-speed straight trajectory."""
    state = torch.zeros(1, 5, 4)
    state[..., 3] = 2.0  # constant speed
    mask = torch.ones(1, 5, dtype=torch.bool)
    loss = kinematic_smoothness_loss(state, mask=mask, dt=1.0)
    assert loss.item() == 0.0



def test_kinematic_smoothness_nonzero_for_varying_speed() -> None:
    """Verify kinematic_smoothness_loss is positive when speed changes across timesteps."""
    state = torch.zeros(1, 3, 4)
    state[0, 0, 3] = 0.0
    state[0, 1, 3] = 5.0
    state[0, 2, 3] = 0.0
    mask = torch.ones(1, 3, dtype=torch.bool)
    loss = kinematic_smoothness_loss(state, mask=mask, dt=1.0)
    assert loss.item() > 0.0



def test_kinematic_smoothness_handles_pi_wrap() -> None:
    """Verify heading differences wrap across the +-pi discontinuity without spiking."""
    # A small physical heading change that crosses the ±pi discontinuity.
    # Without wrap_to_pi_torch, the delta would be ~2pi instead of ~0.1 rad,
    # spiking the loss by (2pi / dt)^2.
    dt = 0.04
    theta_before = math.pi - 0.05   # just below +pi
    theta_after = -math.pi + 0.05   # just above -pi
    physical_change = 0.1           # actual angular change ≈ 0.1 rad

    state = torch.zeros(1, 2, 4)
    state[0, 0, 2] = theta_before
    state[0, 1, 2] = theta_after
    state[0, :, 3] = 2.0  # some speed so heading is meaningful
    mask = torch.ones(1, 2, dtype=torch.bool)

    loss = kinematic_smoothness_loss(state, mask=mask, dt=dt)

    # Expected contribution from heading_delta ≈ (0.1 / dt)^2 = (2.5)^2 = 6.25
    # Without wrapping it would be ((2pi - 0.1) / dt)^2 ≈ 24700 — vastly larger
    expected_approx = (physical_change / dt) ** 2
    assert loss.item() < expected_approx * 2, (
        f"Loss {loss.item()} suggests heading wrap was not applied; expected ~{expected_approx}"
    )
    # Definitely not the unwrapped spike
    unwrapped_spike = ((2 * math.pi - physical_change) / dt) ** 2
    assert loss.item() < unwrapped_spike / 10, "Loss appears to use unwrapped heading delta"
