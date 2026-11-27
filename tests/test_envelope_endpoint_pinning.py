# TRAC: Intended behaviour of the boundary envelope on padded batches.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Intended behaviour of the boundary envelope on padded batches.

The quartic envelope guarantees endpoint satisfaction by construction only if
tau reaches exactly 1 at each sequence's own last valid step. These tests pin
that contract for masked variable-length batches. A sequence shorter than the
padded horizon must still have zero envelope at its last valid step, so the
corrected exit equals the prior exit regardless of batch composition.
"""

from __future__ import annotations

import torch
from torch import nn

from trac.models.boundary_envelope import apply_boundary_envelope
from trac.models.endpoint_residual_model import (
    EndpointResidualModel,
    Module12Cascade,
)
from trac.models.spatiotemporal_interaction import SpatioTemporalInteractionBlock


def _force_nonzero_head(linear: nn.Linear) -> None:
    """Overwrite a zero-initialised output head so residuals are nonzero.

    Args:
        linear: Linear projection layer whose weights and bias are re-initialised.
    """
    torch.nn.init.normal_(linear.weight, std=0.5)
    torch.nn.init.normal_(linear.bias, std=0.5)


def _padded_two_sequence_batch(
    total_steps: int, valid_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a two-sequence batch where sequence 0 is padded and sequence 1 is full length.

    Args:
        total_steps: Total padded sequence length.
        valid_len: Number of valid timesteps for sequence 0.

    Returns:
        Tuple of ``(ego, mask)`` tensors with shapes ``(2, total_steps, 2)`` and ``(2, total_steps)``.
    """
    ego = torch.randn(2, total_steps, 2)
    mask = torch.zeros(2, total_steps, dtype=torch.bool)
    mask[0, :valid_len] = True
    mask[1, :] = True
    return ego, mask


def test_apply_boundary_envelope_pins_last_valid_step_of_padded_sequences() -> None:
    """Verify the boundary envelope vanishes at each padded sequence's own last valid step."""
    torch.manual_seed(0)
    total_steps, valid_len = 10, 6
    prior, mask = _padded_two_sequence_batch(total_steps, valid_len)
    residual = torch.ones(2, total_steps, 2)

    corrected, envelope = apply_boundary_envelope(prior, residual, mask=mask)

    # Entry is pinned for both sequences (tau 0 at index 0 in either convention).
    assert torch.allclose(corrected[:, 0], prior[:, 0])
    # The full-length sequence's exit is pinned.
    assert torch.allclose(corrected[1, -1], prior[1, -1])
    # Intended behaviour under padding. The padded sequence's own last valid
    # step must also sit at tau 1, so the envelope vanishes there too.
    assert envelope[0, valid_len - 1].item() == 0.0
    assert torch.allclose(corrected[0, valid_len - 1], prior[0, valid_len - 1])


def test_apply_boundary_envelope_is_invariant_to_padding_length() -> None:
    """Verify valid prefix corrections do not change when trailing padding is added."""
    torch.manual_seed(0)
    valid_len, total_steps = 6, 12
    prior_short = torch.randn(1, valid_len, 2)
    residual_short = torch.randn(1, valid_len, 2)
    full_mask = torch.ones(1, valid_len, dtype=torch.bool)
    corrected_alone, _ = apply_boundary_envelope(prior_short, residual_short, mask=full_mask)

    prior_padded = torch.zeros(1, total_steps, 2)
    residual_padded = torch.zeros(1, total_steps, 2)
    prior_padded[:, :valid_len] = prior_short
    residual_padded[:, :valid_len] = residual_short
    mask = torch.zeros(1, total_steps, dtype=torch.bool)
    mask[:, :valid_len] = True

    corrected_padded, _ = apply_boundary_envelope(prior_padded, residual_padded, mask=mask)

    # The corrected valid prefix must not depend on how much padding the batch adds.
    assert torch.allclose(corrected_padded[:, :valid_len], corrected_alone)


def test_module1_forward_pins_exit_for_padded_sequences() -> None:
    """Verify Module 1 pins the exit position at each padded sequence's last valid step."""
    torch.manual_seed(0)
    model = EndpointResidualModel(hidden_dim=8)
    _force_nonzero_head(model.residual_head[-1])

    total_steps, valid_len = 12, 7
    ego, mask = _padded_two_sequence_batch(total_steps, valid_len)

    output = model(ego, ego_mask=mask)

    # Full-length sequence exit is pinned to the prior.
    assert torch.allclose(output["corrected_ego_xy"][1, -1], ego[1, -1], atol=1e-6)
    # Padded sequence exit must be pinned at its own last valid step.
    assert output["envelope"][0, 0, valid_len - 1].item() == 0.0
    assert torch.allclose(
        output["corrected_ego_xy"][0, valid_len - 1], ego[0, valid_len - 1], atol=1e-6
    )


def test_cascade_forward_pins_exit_for_padded_sequences() -> None:
    """Verify the Module 1+2 cascade preserves exit pinning on padded sequences."""
    torch.manual_seed(0)
    cascade = Module12Cascade(EndpointResidualModel(hidden_dim=8), SpatioTemporalInteractionBlock())
    _force_nonzero_head(cascade.module1.residual_head[-1])
    _force_nonzero_head(cascade.module2.readout[-1])

    total_steps, valid_len = 12, 7
    ego, mask = _padded_two_sequence_batch(total_steps, valid_len)

    output = cascade(ego, ego_mask=mask)

    # Full-length sequence exit survives both envelope applications exactly.
    assert torch.allclose(output["corrected_ego_xy"][1, -1], ego[1, -1], atol=1e-6)
    # Padded sequence exit must survive both envelope applications too.
    assert torch.allclose(
        output["corrected_ego_xy"][0, valid_len - 1], ego[0, valid_len - 1], atol=1e-6
    )


def test_apply_boundary_envelope_single_valid_step_is_pinned() -> None:
    """Verify a single-step masked sequence remains pinned with finite outputs."""
    torch.manual_seed(1)
    # Batch of 2 sequences where row 0 has exactly 1 valid step, row 1 has all 4.
    total_steps = 4
    prior = torch.randn(2, total_steps, 2)
    residual = torch.randn(2, total_steps, 2)
    mask = torch.zeros(2, total_steps, dtype=torch.bool)
    mask[0, 0] = True   # exactly one valid step
    mask[1, :] = True

    corrected, envelope = apply_boundary_envelope(prior, residual, mask=mask)

    # Tau denominator is clamped to 1 so position 0 gives tau=0 and envelope=0.
    assert envelope[0, 0].item() == 0.0
    assert torch.allclose(corrected[0, 0], prior[0, 0])
    # No NaN or inf anywhere in the outputs.
    assert torch.isfinite(corrected).all()
    assert torch.isfinite(envelope).all()


def test_apply_boundary_envelope_all_false_mask_row_is_safe() -> None:
    """Verify an all-False mask row returns the unmodified prior with finite outputs."""
    torch.manual_seed(2)
    # Batch of 2 where row 0 mask is entirely False (empty context slot shape [B*N, T]).
    total_steps = 5
    prior = torch.randn(2, total_steps, 2)
    residual = torch.randn(2, total_steps, 2)
    mask = torch.zeros(2, total_steps, dtype=torch.bool)
    mask[1, :] = True   # row 1 is fully valid, row 0 is empty

    corrected, envelope = apply_boundary_envelope(prior, residual, mask=mask)

    # Row 0 corrected must equal the prior because the mask zeros all envelope values.
    assert torch.allclose(corrected[0], prior[0])
    # No NaN or inf in any output.
    assert torch.isfinite(corrected).all()
    assert torch.isfinite(envelope).all()


def test_apply_boundary_envelope_without_mask_keeps_uniform_tau() -> None:
    """Verify mask-free envelope evaluation uses uniform normalised time tau."""
    torch.manual_seed(3)
    # Regression guard for the mask-absent path.
    T = 5
    prior = torch.zeros(1, T, 2)
    residual = torch.ones(1, T, 2)

    corrected, envelope = apply_boundary_envelope(prior, residual)

    # Endpoints are pinned via tau=0 and tau=1.
    assert torch.allclose(corrected[:, 0], prior[:, 0])
    assert torch.allclose(corrected[:, -1], prior[:, -1])
    # Middle index has tau=0.5, so b(0.5) = 16 * 0.25 * 0.25 = 1.0 exactly.
    assert envelope[0, 2].item() == 1.0


def test_module1_envelope_matches_exported_tau() -> None:
    """Verify Module 1's exported envelope equals the masked quartic function of exported tau."""
    torch.manual_seed(4)
    model = EndpointResidualModel(hidden_dim=8)

    total_steps, valid_len = 12, 7
    ego, mask = _padded_two_sequence_batch(total_steps, valid_len)

    output = model(ego, ego_mask=mask)

    # For the ego agent (index 0 on the agents dim), the applied envelope must
    # equal 16 * tau^2 * (1 - tau)^2 multiplied by the ego mask.
    ego_tau = output["tau"][:, 0]        # [batch, steps]
    ego_mask_f = output["ego_mask"].float()   # [batch, steps]
    expected = 16.0 * ego_tau ** 2 * (1.0 - ego_tau) ** 2 * ego_mask_f
    assert torch.allclose(output["envelope"][:, 0], expected, atol=1e-6)


def test_apply_boundary_envelope_explicit_tau_overrides_mask_tau() -> None:
    """Verify an explicit tau argument overrides per-sequence mask tau while zeroing padded steps."""
    torch.manual_seed(5)
    # When an explicit tau is supplied together with a padded mask, the explicit
    # tau must be used as-is rather than replaced by the per-sequence mask tau.
    B, T = 2, 6
    prior = torch.randn(B, T, 2)
    residual = torch.randn(B, T, 2)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, :4] = True   # sequence 0 is padded, valid length 4
    mask[1, :] = True    # sequence 1 is full length

    # Build a uniform tau broadcast to [B, T] and pass it explicitly.
    uniform_tau = torch.linspace(0.0, 1.0, steps=T).unsqueeze(0).expand(B, T)

    corrected, envelope = apply_boundary_envelope(prior, residual, tau=uniform_tau, mask=mask)

    # The envelope must equal b(uniform_tau) multiplied by the mask, not b(per-sequence tau).
    expected_envelope = 16.0 * uniform_tau ** 2 * (1.0 - uniform_tau) ** 2 * mask.float()
    assert torch.allclose(envelope, expected_envelope, atol=1e-6)

    # Padded columns must have zero envelope regardless of tau value.
    assert (envelope[0, 4:] == 0.0).all()
    assert (envelope[1, :] >= 0.0).all()
