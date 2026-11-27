# TRAC: Module for dataset alignment (src/trac/models/dataset_alignment.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from .state_derivation import derive_kinematic_state, map_4d_to_seven_channel


SEVEN_CHANNEL_ORDER = ("x", "y", "theta", "vx", "vy", "ax", "ay")

_CHANNEL_INDEX = {ch: i for i, ch in enumerate(SEVEN_CHANNEL_ORDER)}
_SUPERVISED_CHANNELS = ("vx", "vy", "ax", "ay")


def auxiliary_seven_channel_supervision(
    pred_4d: torch.Tensor,
    target_7d: torch.Tensor,
    *,
    mask: torch.Tensor,
    weights: dict[str, float] | None,
    dt: float = 0.04,
    supervision_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute weighted MSE between the polar-mapped 7D prediction and Cartesian target.

    Short-circuits to 0.0 when weights is None or all channel weights are 0.
    Only supervises (vx, vy, ax, ay); positions and heading are optimized by
    ego-ADE and the cascade directly.

    `mask` is the sequence-validity mask and drives the finite-difference
    stencils of the 7D mapping. `supervision_mask` (defaults to `mask`)
    selects which timesteps enter the MSE, so callers can drop the biased
    one-sided boundary stencils without shifting the interior stencils.

    Args:
        pred_4d: Predicted 4D unicycle state ``[x, y, heading, speed]`` of shape ``[B, T, 4]``.
        target_7d: Ground-truth 7D state ``[x, y, theta, vx, vy, ax, ay]`` of shape ``[B, T, 7]``.
        mask: Boolean sequence-validity mask of shape ``[B, T]``.
        weights: Optional per-channel weights for ``vx``, ``vy``, ``ax``, ``ay``.
        dt: Timestep duration in seconds.
        supervision_mask: Optional boolean mask of shape ``[B, T]`` selecting
            timesteps included in the MSE; defaults to ``mask``.

    Returns:
        Scalar weighted MSE loss tensor.
    """
    if weights is None or all(float(weights.get(ch, 0.0)) == 0.0 for ch in _SUPERVISED_CHANNELS):
        return torch.zeros((), device=pred_4d.device, dtype=pred_4d.dtype)
    if supervision_mask is None:
        supervision_mask = mask

    pred_7d = map_4d_to_seven_channel(pred_4d, mask=mask, dt=dt)
    mask_f = supervision_mask.to(dtype=pred_4d.dtype)  # [B, T]

    total = torch.zeros((), device=pred_4d.device, dtype=pred_4d.dtype)
    n_valid = mask_f.sum().clamp_min(1.0)

    for ch in _SUPERVISED_CHANNELS:
        w = float(weights.get(ch, 0.0))
        if w == 0.0:
            continue
        idx = _CHANNEL_INDEX[ch]
        mse = ((pred_7d[..., idx] - target_7d[..., idx]).square() * mask_f).sum() / n_valid
        total = total + w * mse

    return total


__all__ = [
    "SEVEN_CHANNEL_ORDER",
    "auxiliary_seven_channel_supervision",
    "derive_kinematic_state",
    "map_4d_to_seven_channel",
]
