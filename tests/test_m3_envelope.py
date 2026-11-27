# TRAC: Unit tests for m3 envelope.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.models.boundary_envelope import build_normalized_time, normalized_quartic_envelope
from trac.models.kinematic_regularizer import KinematicRegularizer


def _ragged_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Create two sequences of different valid lengths padded to a common horizon.

    Returns:
        Tuple of ``(state, mask)`` tensors with shapes ``(2, 6, 4)`` and ``(2, 6)``.
    """
    batch, steps = 2, 6
    state = torch.randn(batch, steps, 4)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, True, True, True],
        ]
    )
    return state, mask


def _nonzero_head(model: KinematicRegularizer) -> None:
    """Initialise the KinematicRegularizer output head with nonzero Gaussian weights.

    Args:
        model: Regulariser model whose final linear head is modified in place.
    """
    torch.nn.init.normal_(model.head.weight, std=1.0)
    torch.nn.init.normal_(model.head.bias, std=1.0)


def test_endpoint_positions_preserved_zero_init_head() -> None:
    """Verify zero-initialised Module 3 preserves entry and exit positions exactly."""
    model = KinematicRegularizer(hidden_dim=16)
    state, mask = _ragged_batch()
    out = model(state, mask=mask)
    smoothed = out["smoothed_state"]

    for b in range(state.shape[0]):
        valid = torch.nonzero(mask[b], as_tuple=False).flatten()
        first, last = int(valid[0]), int(valid[-1])
        assert torch.allclose(smoothed[b, first, :2], state[b, first, :2], atol=1e-6)
        assert torch.allclose(smoothed[b, last, :2], state[b, last, :2], atol=1e-6)


def test_endpoint_positions_preserved_and_interior_moves_nonzero_head() -> None:
    """Verify nonzero-head Module 3 pins endpoints while allowing interior position updates."""
    model = KinematicRegularizer(hidden_dim=16)
    _nonzero_head(model)
    state, mask = _ragged_batch()
    out = model(state, mask=mask)
    smoothed = out["smoothed_state"]

    moved_interior = False
    for b in range(state.shape[0]):
        valid = torch.nonzero(mask[b], as_tuple=False).flatten()
        first, last = int(valid[0]), int(valid[-1])
        assert torch.allclose(smoothed[b, first, :2], state[b, first, :2], atol=1e-6)
        assert torch.allclose(smoothed[b, last, :2], state[b, last, :2], atol=1e-6)
        for t in valid[1:-1].tolist():
            if not torch.allclose(smoothed[b, t, :2], state[b, t, :2], atol=1e-6):
                moved_interior = True
    assert moved_interior, "Interior positions should move once the head has nonzero weights."


def test_heading_speed_can_change_at_endpoints_nonzero_head() -> None:
    """Verify the position boundary envelope leaves endpoint heading and speed free to update."""
    model = KinematicRegularizer(hidden_dim=16)
    _nonzero_head(model)
    state, mask = _ragged_batch()
    out = model(state, mask=mask)
    smoothed = out["smoothed_state"]

    changed = False
    for b in range(state.shape[0]):
        valid = torch.nonzero(mask[b], as_tuple=False).flatten()
        first, last = int(valid[0]), int(valid[-1])
        for t in (first, last):
            if not torch.allclose(smoothed[b, t, 2:4], state[b, t, 2:4], atol=1e-6):
                changed = True
    assert changed, "Heading/speed at endpoints should be free to change."


def test_padded_steps_residual_exactly_zero() -> None:
    """Verify Module 3 emits strictly zero state residuals at padded timesteps."""
    model = KinematicRegularizer(hidden_dim=16)
    _nonzero_head(model)
    state, mask = _ragged_batch()
    out = model(state, mask=mask)
    residual = out["state_residual"]

    pad = ~mask
    assert torch.allclose(residual[pad], torch.zeros_like(residual[pad]), atol=0.0)


def test_smoothed_equals_state_plus_residual_invariant() -> None:
    """Verify smoothed_state equals input state plus state_residual elementwise."""
    model = KinematicRegularizer(hidden_dim=16)
    _nonzero_head(model)
    state, mask = _ragged_batch()
    out = model(state, mask=mask)
    assert torch.allclose(out["smoothed_state"], state + out["state_residual"], atol=1e-6)


def test_envelope_matches_normalized_quartic_envelope_helper() -> None:
    """Verify Module 3's exported envelope matches normalized_quartic_envelope masked to valid steps."""
    model = KinematicRegularizer(hidden_dim=16)
    state, mask = _ragged_batch()
    out = model(state, mask=mask)

    tau = build_normalized_time(mask=mask, device=state.device, dtype=state.dtype)
    expected_envelope = normalized_quartic_envelope(tau)
    expected_envelope = torch.where(mask, expected_envelope, torch.zeros_like(expected_envelope))

    assert torch.allclose(out["envelope"], expected_envelope, atol=1e-6)
    assert torch.allclose(out["envelope"][~mask], torch.zeros_like(out["envelope"][~mask]), atol=0.0)
