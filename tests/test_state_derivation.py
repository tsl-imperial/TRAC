# TRAC: Unit tests for state derivation.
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

from trac.models.state_derivation import (
    derive_4d_state_from_positions,
    derive_kinematic_state,
    map_4d_to_seven_channel,
    masked_first_derivative,
)



def test_masked_first_derivative_handles_suffix_padding() -> None:
    """Verify that masked_first_derivative computes finite differences on valid steps and zeroes padding."""
    values = torch.tensor([[[0.0], [1.0], [2.0], [0.0], [0.0]]])
    mask = torch.tensor([[True, True, True, False, False]])
    derivative = masked_first_derivative(values, mask=mask, dt=1.0)
    expected = torch.tensor([[[1.0], [1.0], [1.0], [0.0], [0.0]]])
    assert torch.allclose(derivative, expected)



def test_derive_kinematic_state_recovers_constant_velocity_motion() -> None:
    """Verify that derive_kinematic_state recovers 7D kinematics for constant-velocity motion."""
    positions = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    mask = torch.tensor([[True, True, True, True]])
    state = derive_kinematic_state(positions, mask=mask, dt=1.0)
    assert state.shape == (1, 4, 7)
    assert torch.allclose(state[..., 3], torch.ones(1, 4))
    assert torch.allclose(state[..., 4], torch.zeros(1, 4))
    assert torch.allclose(state[..., 2], torch.zeros(1, 4))
    assert torch.allclose(state[..., 5:], torch.zeros(1, 4, 2))



def test_derive_kinematic_state_zeroes_invalid_steps() -> None:
    """Verify that derive_kinematic_state zeroes padded timesteps."""
    positions = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[True, True, True, False]])
    state = derive_kinematic_state(positions, mask=mask, dt=1.0)
    assert torch.allclose(state[:, -1], torch.zeros(1, 7))



def test_derive_4d_state_from_positions_shape_and_values() -> None:
    """Verify that derive_4d_state_from_positions outputs (B, T, 4) with accurate speed and heading."""
    positions = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    mask = torch.tensor([[True, True, True, True]])
    state = derive_4d_state_from_positions(positions, mask=mask, dt=1.0)
    assert state.shape == (1, 4, 4)
    # speed should be 1.0 (moving along x at 1 unit/step)
    assert torch.allclose(state[..., 3], torch.ones(1, 4), atol=1e-5)
    # heading should be 0 (moving along +x)
    assert torch.allclose(state[..., 2], torch.zeros(1, 4), atol=1e-5)



def test_derive_4d_state_from_positions_zeroes_padded() -> None:
    """Verify that derive_4d_state_from_positions zeroes padded timesteps."""
    positions = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[True, True, True, False]])
    state = derive_4d_state_from_positions(positions, mask=mask, dt=1.0)
    assert torch.allclose(state[:, -1], torch.zeros(1, 4))



def test_derive_4d_state_recovers_unicycle_input() -> None:
    """Verify that derive_4d_state_from_positions recovers unit speed and zero heading at 25 Hz."""
    # Constant-curvature trajectory: move at speed 1 with heading 0
    T = 10
    dt = 0.04
    positions = torch.zeros(1, T, 2)
    for t in range(T):
        positions[0, t, 0] = t * dt  # x = v * t, heading = 0
    mask = torch.ones(1, T, dtype=torch.bool)
    state = derive_4d_state_from_positions(positions, mask=mask, dt=dt)
    # Interior steps should have speed ≈ 1.0, heading ≈ 0
    interior = slice(1, T - 1)
    assert torch.allclose(state[0, interior, 3], torch.ones(T - 2), atol=1e-2)
    assert torch.allclose(state[0, interior, 2], torch.zeros(T - 2), atol=1e-2)



def test_map_4d_to_seven_channel_round_trip() -> None:
    """Verify that map_4d_to_seven_channel computes velocity components and zero interior acceleration."""
    # Build a 4D state with known (v, theta)
    B, T = 1, 6
    dt = 1.0
    v = 2.0
    theta = math.pi / 4
    state_4d = torch.zeros(B, T, 4)
    state_4d[..., 3] = v
    state_4d[..., 2] = theta
    # positions: integrate from 0
    for t in range(T):
        state_4d[0, t, 0] = v * math.cos(theta) * t
        state_4d[0, t, 1] = v * math.sin(theta) * t
    mask = torch.ones(B, T, dtype=torch.bool)
    state_7d = map_4d_to_seven_channel(state_4d, mask=mask, dt=dt)
    assert state_7d.shape == (B, T, 7)
    # vx == v * cos(theta), vy == v * sin(theta) (within float eps)
    expected_vx = v * math.cos(theta)
    expected_vy = v * math.sin(theta)
    assert torch.allclose(state_7d[0, :, 3], torch.full((T,), expected_vx), atol=1e-5)
    assert torch.allclose(state_7d[0, :, 4], torch.full((T,), expected_vy), atol=1e-5)
    # acceleration at interior steps should be near zero (constant velocity)
    assert torch.allclose(state_7d[0, 1:-1, 5], torch.zeros(T - 2), atol=1e-2)
    assert torch.allclose(state_7d[0, 1:-1, 6], torch.zeros(T - 2), atol=1e-2)



def test_derive_4d_state_handles_stationary_segment() -> None:
    """Verify that derive_4d_state_from_positions stays finite across stationary prefixes."""
    # First 3 steps stationary, last 3 steps moving
    T = 6
    dt = 1.0
    positions = torch.tensor([
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
    ])
    mask = torch.ones(1, T, dtype=torch.bool)
    state = derive_4d_state_from_positions(positions, mask=mask, dt=dt)
    assert state.shape == (1, T, 4)
    # No NaN or Inf from heading at stationary
    assert torch.all(torch.isfinite(state))
