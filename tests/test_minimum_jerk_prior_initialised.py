# TRAC: Unit tests for the prior-initialised minimum-jerk baseline.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Unit tests for the prior-initialised minimum-jerk baseline.


These tests assert that MinimumJerkBaseline now consumes the full route prior
interior (not just the boundary endpoints) and that the closed-form solver
satisfies the expected mathematical properties.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from trac.baselines.minimum_jerk import (  # noqa: E402
    MinimumJerkBaseline,
    _solve_minjerk_prior_tracking,
)


def _half_circle_prior(n_steps: int = 20) -> torch.Tensor:
    """Build a synthetic half-circle prior with curved interior and fixed endpoints.

    Args:
        n_steps: Number of sampled trajectory points.

    Returns:
        Tensor of shape ``(n_steps, 2)`` tracing a unit half-circle.
    """
    theta = torch.linspace(0.0, math.pi, n_steps)
    x = torch.cos(theta)
    y = torch.sin(theta)
    return torch.stack([x, y], dim=-1)  # (n_steps, 2)


def _make_batch(prior: torch.Tensor, batch_size: int = 2) -> dict:
    """Replicate a single prior trajectory into a masked batch dictionary.

    Args:
        prior: Single-sequence prior tensor of shape ``(T, 2)``.
        batch_size: Number of batch entries to replicate.

    Returns:
        Batch dictionary containing ``ego_prior_xy`` and ``ego_mask``.
    """
    T = prior.shape[0]
    return {
        "ego_prior_xy": prior.unsqueeze(0).expand(batch_size, -1, -1).clone(),
        "ego_mask": torch.ones(batch_size, T, dtype=torch.bool),
    }


def _straight_line_minjerk(prior: torch.Tensor) -> torch.Tensor:
    """Compute the legacy endpoint-only straight-line quintic minimum-jerk trajectory.

    Args:
        prior: Single-sequence prior tensor of shape ``(T, 2)``.

    Returns:
        Straight-line minimum-jerk trajectory tensor of shape ``(T, 2)``.
    """
    T = prior.shape[0]
    tau = torch.linspace(0.0, 1.0, T, dtype=prior.dtype)
    profile = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return prior[0:1] + (prior[-1:] - prior[0:1]) * profile.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Regression gate: must consume prior interior, not just endpoints
# ---------------------------------------------------------------------------

def test_consumes_prior_interior_not_just_endpoints() -> None:
    """New output must lie closer to the curved prior than the endpoint-only strawman."""
    prior = _half_circle_prior(n_steps=30)
    batch = _make_batch(prior)
    model = MinimumJerkBaseline()

    out = model(batch)["positions_xy"][0]  # (T, 2)
    legacy = _straight_line_minjerk(prior)

    ade_new = (out - prior).norm(dim=-1).mean().item()
    ade_legacy = (legacy - prior).norm(dim=-1).mean().item()

    assert ade_new < ade_legacy, (
        f"Prior-initialised MJ (ADE={ade_new:.4f}) must lie closer to the curved prior "
        f"than the legacy straight-line form (ADE={ade_legacy:.4f}). "
        "This would indicate the solver is discarding the prior interior."
    )


# ---------------------------------------------------------------------------
# Hard boundary endpoint constraints
# ---------------------------------------------------------------------------

def test_honours_boundary_endpoints_exactly() -> None:
    """Entry and exit positions must match the prior endpoints to machine precision."""
    prior = _half_circle_prior(n_steps=25)
    batch = _make_batch(prior)
    model = MinimumJerkBaseline()

    out = model(batch)["positions_xy"]  # (B, T, 2)
    B = out.shape[0]
    for b in range(B):
        assert torch.allclose(out[b, 0, :], prior[0, :], atol=1e-5), (
            f"Entry endpoint mismatch for element {b}: {out[b, 0, :]} vs {prior[0, :]}"
        )
        assert torch.allclose(out[b, -1, :], prior[-1, :], atol=1e-5), (
            f"Exit endpoint mismatch for element {b}: {out[b, -1, :]} vs {prior[-1, :]}"
        )


# ---------------------------------------------------------------------------
# Variable-length / masked batch
# ---------------------------------------------------------------------------

def test_runs_under_mask() -> None:
    """Two elements with different valid lengths; padded positions unchanged."""
    torch.manual_seed(42)
    T = 15
    prior = torch.randn(2, T, 2)
    mask = torch.ones(2, T, dtype=torch.bool)
    L0, L1 = 12, 8
    mask[0, L0:] = False
    mask[1, L1:] = False
    batch = {"ego_prior_xy": prior, "ego_mask": mask}

    model = MinimumJerkBaseline()
    out = model(batch)["positions_xy"]

    # Padded positions must remain equal to the prior.
    assert torch.allclose(out[0, L0:], prior[0, L0:]), "Element 0 padded positions differ from prior"
    assert torch.allclose(out[1, L1:], prior[1, L1:]), "Element 1 padded positions differ from prior"

    # Valid prefixes must have hard endpoints satisfied.
    assert torch.allclose(out[0, 0], prior[0, 0], atol=1e-5)
    assert torch.allclose(out[0, L0 - 1], prior[0, L0 - 1], atol=1e-5)
    assert torch.allclose(out[1, 0], prior[1, 0], atol=1e-5)
    assert torch.allclose(out[1, L1 - 1], prior[1, L1 - 1], atol=1e-5)


# ---------------------------------------------------------------------------
# Short-sequence fallback (L < 4)
# ---------------------------------------------------------------------------

def test_short_sequence_fallback(caplog: pytest.LogCaptureFixture) -> None:
    """L=3 triggers linear-interpolation fallback and emits a WARNING."""
    T = 10
    prior = torch.randn(1, T, 2)
    mask = torch.zeros(1, T, dtype=torch.bool)
    mask[0, :3] = True  # L = 3
    batch = {"ego_prior_xy": prior, "ego_mask": mask, "scene_id": ["test-scene-001"]}

    model = MinimumJerkBaseline()
    with caplog.at_level(logging.WARNING, logger="trac.baselines.minimum_jerk"):
        out = model(batch)["positions_xy"]

    assert any("L=3" in r.message for r in caplog.records), (
        "Expected a WARNING log containing 'L=3' for the short-sequence fallback"
    )

    # Output in the valid prefix must be monotone between the two endpoints (linear interp).
    p0 = prior[0, 0]
    p2 = prior[0, 2]
    p1_expected = (p0 + p2) / 2  # midpoint of linear interp at step 1
    assert torch.allclose(out[0, 1], p1_expected, atol=1e-4), (
        f"Linear fallback midpoint mismatch: {out[0, 1]} vs expected {p1_expected}"
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_long_sequence_stable() -> None:
    """Solver remains numerically stable and finite for long sequences (Risk #2 mitigation)."""
    L = 200
    torch.manual_seed(7)
    # Smooth arc-like prior to give the solver realistic geometry.
    theta = torch.linspace(0.0, 2.0, L)
    prior_1d = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
    batch = _make_batch(prior_1d, batch_size=1)

    model = MinimumJerkBaseline()
    out = model(batch)["positions_xy"][0]

    assert torch.isfinite(out).all(), "Long-sequence output contains non-finite values"
    ade = (out - prior_1d).norm(dim=-1).mean().item()
    assert ade < 1.0, f"Long-sequence ADE {ade:.4f} is unexpectedly large"


def test_deterministic() -> None:
    """Two calls on the same batch must produce bitwise-identical output."""
    prior = _half_circle_prior(n_steps=20)
    batch = _make_batch(prior)
    model = MinimumJerkBaseline()

    out1 = model(batch)["positions_xy"]
    out2 = model(batch)["positions_xy"]

    assert torch.equal(out1, out2), "MinimumJerkBaseline output is not deterministic."


# ---------------------------------------------------------------------------
# Tracking-weight extremes
# ---------------------------------------------------------------------------

def test_tracking_weight_extremes() -> None:
    """Boundary behaviour of tracking_weight: large → prior; zero → straight-line."""
    prior = _half_circle_prior(n_steps=20)
    batch = _make_batch(prior, batch_size=1)

    # Large lambda → output ≈ prior (interior pulled to prior).
    model_high = MinimumJerkBaseline(tracking_weight=1e6)
    out_high = model_high(batch)["positions_xy"][0]
    assert torch.allclose(out_high, prior, atol=1e-4), (
        "At very high tracking_weight the output should approximate the prior"
    )

    # Near-zero lambda → tracking term vanishes; output minimises only the discrete jerk sum.
    # The mathematical guarantee is that total discrete third-difference jerk is near zero
    # (the minimum achievable given the fixed boundary endpoints). We do NOT assert a specific
    # shape because the null space of the jerk matrix admits non-trivial solutions when endpoint
    # coordinates are equal (e.g. y[0]=y[-1]=0 on a half-circle fixture).
    model_low = MinimumJerkBaseline(tracking_weight=1e-9)
    out_low = model_low(batch)["positions_xy"][0]
    total_jerk = sum(
        (out_low[t + 1] - 3 * out_low[t] + 3 * out_low[t - 1] - out_low[t - 2]).norm().item() ** 2
        for t in range(2, out_low.shape[0] - 1)
    )
    assert total_jerk < 1e-4, (
        f"At near-zero tracking_weight, total discrete jerk should be near zero, got {total_jerk:.2e}"
    )

    # Default (1e-2) lies strictly between these extremes on the curved fixture.
    model_default = MinimumJerkBaseline()
    out_default = model_default(batch)["positions_xy"][0]
    ade_default_vs_prior = (out_default - prior).norm(dim=-1).mean().item()
    ade_high_vs_prior = (out_high - prior).norm(dim=-1).mean().item()
    ade_low_vs_prior = (out_low - prior).norm(dim=-1).mean().item()

    assert ade_default_vs_prior > ade_high_vs_prior + 1e-3, (
        "Default tracking_weight output should deviate more from prior than high-lambda output"
    )
    assert ade_default_vs_prior < ade_low_vs_prior - 1e-3, (
        "Default tracking_weight output should lie closer to prior than near-zero-lambda output"
    )
