# TRAC: Unit tests for boundary envelope.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.models.boundary_envelope import (
    apply_boundary_envelope,
    build_normalized_time,
    normalized_quartic_envelope,
    normalized_quartic_envelope_derivative,
)



def test_normalized_quartic_envelope_and_derivative_vanish_at_endpoints() -> None:
    """Normalized quartic envelope and its derivative vanish at tau=0 and tau=1."""
    tau = torch.tensor([0.0, 1.0])
    envelope = normalized_quartic_envelope(tau)
    derivative = normalized_quartic_envelope_derivative(tau)
    assert torch.allclose(envelope, torch.zeros_like(envelope))
    assert torch.allclose(derivative, torch.zeros_like(derivative))



def test_build_normalized_time_respects_mask_lengths() -> None:
    """Normalized time grids scale per sequence to match valid mask lengths."""
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    tau = build_normalized_time(mask=mask)
    assert torch.allclose(tau[0, :3], torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(tau[0, 3:], torch.zeros(2))
    assert torch.allclose(tau[1], torch.linspace(0.0, 1.0, steps=5))



def test_apply_boundary_envelope_keeps_endpoints_fixed() -> None:
    """Applying the boundary envelope preserves exact start and end prior positions."""
    prior = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])
    residual = torch.ones_like(prior) * 10.0
    corrected, envelope = apply_boundary_envelope(prior, residual)
    assert torch.allclose(corrected[:, 0], prior[:, 0])
    assert torch.allclose(corrected[:, -1], prior[:, -1])
    assert envelope[0, 1] == 1.0
