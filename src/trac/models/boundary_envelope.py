# TRAC: Module for boundary envelope (src/trac/models/boundary_envelope.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch


EPS = 1e-8


def normalized_quartic_envelope(tau: torch.Tensor) -> torch.Tensor:
    """Compute the normalized quartic boundary envelope 16*tau^2*(1-tau)^2.

    Args:
        tau: Normalized time tensor in ``[0, 1]``.

    Returns:
        Envelope values with the same shape and dtype as ``tau``.
    """
    return 16.0 * tau.square() * (1.0 - tau).square()



def normalized_quartic_envelope_derivative(tau: torch.Tensor) -> torch.Tensor:
    """Compute the first derivative of the normalized quartic boundary envelope.

    Args:
        tau: Normalized time tensor in ``[0, 1]``.

    Returns:
        First derivative ``d(envelope)/d(tau)`` with the same shape as ``tau``.
    """
    return 32.0 * tau * (1.0 - tau) * (1.0 - 2.0 * tau)



def build_normalized_time(
    *,
    steps: int | None = None,
    mask: torch.Tensor | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Create normalized time coordinates.

    When a mask is provided, valid steps use a per-sequence denominator of
    ``valid_length - 1`` and padded steps are forced to zero.

    Args:
        steps: Fixed sequence length used when ``mask`` is omitted.
        mask: Optional boolean validity mask of shape ``[..., steps]``.
        device: Optional target tensor device.
        dtype: Optional target floating-point dtype.

    Returns:
        Normalized time tensor in ``[0, 1]`` matching ``mask`` shape or ``(steps,)``.
    """
    if mask is None and steps is None:
        raise ValueError("Either steps or mask must be provided.")

    if mask is None:
        if steps is None or steps <= 0:
            raise ValueError("steps must be a positive integer when mask is omitted.")
        device = device or torch.device("cpu")
        dtype = dtype or torch.float32
        if steps == 1:
            return torch.zeros(1, device=device, dtype=dtype)
        return torch.linspace(0.0, 1.0, steps=steps, device=device, dtype=dtype)

    if mask.dtype is not torch.bool:
        mask = mask.to(dtype=torch.bool)
    device = device or mask.device
    dtype = dtype or torch.float32
    valid_counts = mask.sum(dim=-1, keepdim=True)
    denom = (valid_counts - 1).clamp_min(1)
    positions = torch.arange(mask.shape[-1], device=device, dtype=dtype)
    for _ in range(mask.ndim - 1):
        positions = positions.unsqueeze(0)
    # Masks are assumed to be contiguous validity prefixes. A gap mask would clamp every trailing valid step to tau 1.
    tau = positions / denom.to(dtype=dtype)
    tau = torch.where(mask, tau.clamp(0.0, 1.0), torch.zeros_like(tau))
    return tau



def apply_boundary_envelope(
    prior_xy: torch.Tensor,
    residual_xy: torch.Tensor,
    *,
    tau: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the normalized quartic envelope to learned position residuals only.

    When mask is given and tau is omitted, tau is normalized per sequence so
    the envelope vanishes at each sequence's own first and last valid steps.
    When mask is absent, tau is a uniform linspace over the padded sequence length.

    Args:
        prior_xy: Prior position trajectory of shape ``[..., steps, 2]``.
        residual_xy: Learned position residual of shape ``[..., steps, 2]``.
        tau: Optional precomputed normalized time coordinates of shape ``[..., steps]``.
        mask: Optional boolean validity mask of shape ``[..., steps]``.

    Returns:
        Tuple ``(corrected_xy, envelope)`` where ``corrected_xy`` has shape
        ``[..., steps, 2]`` and ``envelope`` has shape ``[..., steps]``.
    """
    if prior_xy.shape != residual_xy.shape:
        raise ValueError(
            f"prior_xy shape {prior_xy.shape} does not match residual_xy shape {residual_xy.shape}."
        )
    if prior_xy.shape[-1] != 2:
        raise ValueError("Boundary envelope applies to [x, y] channels only.")

    if tau is None:
        if mask is not None:
            tau = build_normalized_time(mask=mask, device=prior_xy.device, dtype=prior_xy.dtype)
        else:
            tau = build_normalized_time(steps=prior_xy.shape[-2], device=prior_xy.device, dtype=prior_xy.dtype)
            while tau.ndim < prior_xy.ndim - 1:
                tau = tau.unsqueeze(0)
    tau = tau.to(device=prior_xy.device, dtype=prior_xy.dtype)
    envelope = normalized_quartic_envelope(tau).unsqueeze(-1)

    if mask is not None:
        envelope = envelope * mask.to(device=prior_xy.device, dtype=prior_xy.dtype).unsqueeze(-1)

    corrected = prior_xy + envelope * residual_xy
    return corrected, envelope.squeeze(-1)
