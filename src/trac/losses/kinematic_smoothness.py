# TRAC: Module for kinematic smoothness (src/trac/losses/kinematic_smoothness.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.utils import wrap_to_pi_torch



def kinematic_smoothness_loss(
    state: torch.Tensor,
    *,
    mask: torch.Tensor,
    dt: float = 0.04,
) -> torch.Tensor:
    """Penalize rapid changes in speed and heading over valid consecutive steps.

    Args:
        state: 4D kinematic state tensor ``[x, y, theta, v]`` of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        dt: Time step duration in seconds.

    Returns:
        Scalar mean squared speed-rate plus heading-rate smoothness loss tensor.
    """
    if state.ndim != 3 or state.shape[-1] != 4:
        raise ValueError("Expected state shape [batch, steps, 4].")
    mask = mask.to(device=state.device, dtype=torch.bool)
    valid_pairs = mask[:, 1:] & mask[:, :-1]
    if not torch.any(valid_pairs):
        return torch.zeros((), device=state.device, dtype=state.dtype)

    speed_delta = (state[:, 1:, 3] - state[:, :-1, 3]) / dt
    heading_delta = wrap_to_pi_torch(state[:, 1:, 2] - state[:, :-1, 2]) / dt

    pair_mask_flat = valid_pairs.to(dtype=state.dtype)
    speed_term = (speed_delta.square() * pair_mask_flat).sum()
    heading_term = (heading_delta.square() * pair_mask_flat).sum()
    denom = pair_mask_flat.sum().clamp_min(1.0)
    return (speed_term + heading_term) / denom
