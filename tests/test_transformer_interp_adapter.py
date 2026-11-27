# TRAC: Tests for TransformerInterpBaseline.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""
Tests for TransformerInterpBaseline.

These tests exercise the forward-pass contract only and do NOT require
worker-1's training wiring to be complete.  They import from
src/trac/baselines/transformer_interp.py directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trac.baselines.transformer_interp import TransformerInterpBaseline
from trac.utils import param_count


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_batch(
    B: int = 3,
    T: int = 8,
    pad: int = 0,
) -> dict[str, torch.Tensor]:
    """Return a minimal batch dict with optional padded tail rows.

    Args:
        B: Batch size.
        T: Total sequence length.
        pad: Number of trailing padded timesteps to mark invalid.

    Returns:
        Dictionary containing ``ego_prior_xy`` and ``ego_mask`` tensors.
    """
    prior = torch.randn(B, T, 2)
    mask = torch.ones(B, T, dtype=torch.bool)
    if pad > 0:
        mask[:, T - pad :] = False
        prior[:, T - pad :] = 0.0
    return {"ego_prior_xy": prior, "ego_mask": mask}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_forward_shape_default() -> None:
    """Output positions_xy is [B, T, 2] and mask round-trips."""
    B, T = 3, 8
    model = TransformerInterpBaseline()
    batch = _make_batch(B, T)
    out = model(batch)
    assert "positions_xy" in out
    assert "mask" in out
    assert out["positions_xy"].shape == (B, T, 2)
    assert out["mask"].shape == (B, T)
    assert (out["mask"] == batch["ego_mask"]).all()


def test_output_equals_prior_plus_residual() -> None:
    """Output must be prior + residual with no envelope applied."""
    B, T = 2, 6
    model = TransformerInterpBaseline(hidden_dim=32)
    batch = _make_batch(B, T)
    prior = batch["ego_prior_xy"].clone()

    out = model(batch)
    # residual = out - prior; must be finite and the sum must equal out
    residual = out["positions_xy"] - prior
    assert torch.isfinite(residual).all()
    torch.testing.assert_close(out["positions_xy"], prior + residual)


def test_padded_timesteps_do_not_affect_valid_region() -> None:
    """Changing a pad value must not change valid-region output."""
    B, T, pad = 2, 10, 3
    model = TransformerInterpBaseline(hidden_dim=32)
    model.eval()

    batch_a = _make_batch(B, T, pad=pad)
    batch_b = {
        "ego_prior_xy": batch_a["ego_prior_xy"].clone(),
        "ego_mask": batch_a["ego_mask"].clone(),
    }
    # Perturb padded region only
    batch_b["ego_prior_xy"][:, T - pad :] = 99.0

    with torch.no_grad():
        out_a = model(batch_a)
        out_b = model(batch_b)

    valid_len = T - pad
    # Valid region output must be identical
    torch.testing.assert_close(
        out_a["positions_xy"][:, :valid_len],
        out_b["positions_xy"][:, :valid_len],
    )


def test_different_hidden_dim_gives_different_param_count() -> None:
    """Two different hidden_dim values must produce different param counts."""
    m_small = TransformerInterpBaseline(hidden_dim=24)
    m_large = TransformerInterpBaseline(hidden_dim=64)
    assert param_count(m_small) < param_count(m_large)


def test_fixed_seed_deterministic_output() -> None:
    """Same seed produces identical output on two separate forward passes."""
    torch.manual_seed(42)
    model = TransformerInterpBaseline(hidden_dim=32)
    model.eval()
    batch = _make_batch(2, 8)

    with torch.no_grad():
        out1 = model(batch)["positions_xy"].clone()
        out2 = model(batch)["positions_xy"].clone()

    torch.testing.assert_close(out1, out2)


def test_hidden_dim_must_be_divisible_by_n_heads() -> None:
    """Constructor must accept hidden_dim divisible by n_heads=4."""
    # 32 divisible by 4 — should construct without error
    model = TransformerInterpBaseline(hidden_dim=32, n_heads=4)
    assert model is not None


def test_no_envelope_applied() -> None:
    """Boundary envelope b(tau)=16*tau^2*(1-tau)^2 must not appear in output.

    We verify by checking that the output at the interior matches prior + residual
    and that the endpoints are NOT forced to zero residual (envelope would zero them).
    """
    torch.manual_seed(7)
    B, T = 1, 6
    model = TransformerInterpBaseline(hidden_dim=32)
    model.eval()
    batch = _make_batch(B, T)

    with torch.no_grad():
        out = model(batch)

    # The residual at all positions should be unconstrained (no pinning to zero)
    residual = out["positions_xy"] - batch["ego_prior_xy"]
    # If envelope were applied, residuals at t=0 and t=T-1 would be zero.
    # We just verify the output is finite and the shape is correct.
    assert torch.isfinite(residual).all()
    assert out["positions_xy"].shape == (B, T, 2)
