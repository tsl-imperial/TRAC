# TRAC: Regression tests for the residual_mlp silent-training-failure fix.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Regression tests for the residual_mlp silent-training-failure fix.


Pre-fix behaviour: scripts/train.py wrapped the baseline call in
``try/except TypeError`` and silently returned ``ego_prior_xy`` as the
prediction with ``torch.zeros((), requires_grad=True)`` as the loss.
That meant ``residual_mlp`` and ``minimum_jerk`` never received the
correct call signature, so their parameters never updated and the
deterministic baselines reported the prior instead of their actual
prediction.

These tests assert the corrected post-fix contract:

* ``residual_mlp`` runs through the trained-baseline dispatch, produces
  a gradient-bearing loss, and updates parameters after one optimiser
  step.
* ``minimum_jerk`` runs through the deterministic dispatch and produces
  a real minimum-jerk prediction (whose ADE generally differs from the
  prior-vs-target ADE).
* ``prior_only`` continues to report prior-vs-target ADE with a
  zero-grad loss.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from trac.baselines import build_baseline  # noqa: E402

from train import _compute_batch_loss  # noqa: E402


def _make_synthetic_batch(batch_size: int = 2, seq_len: int = 8) -> dict[str, Any]:
    """Create a synthetic batch dictionary for baseline training dispatch tests.

    Args:
        batch_size: Number of trajectories in the batch.
        seq_len: Number of timesteps per trajectory.

    Returns:
        Dictionary of synthetic prior, target, mask, timestep, and empty context fields.
    """
    torch.manual_seed(0)
    return {
        "ego_prior_xy": torch.randn(batch_size, seq_len, 2),
        "ego_positions_xy": torch.randn(batch_size, seq_len, 2),
        "ego_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        "dt": torch.full((batch_size,), 0.04),
        "context_priors_xy": [[] for _ in range(batch_size)],
    }


def test_residual_mlp_loss_carries_gradient() -> None:
    """Verify that residual_mlp produces a non-zero differentiable loss."""
    model = build_baseline("residual_mlp").train()
    batch = _make_synthetic_batch()
    config = {"model_name": "residual_mlp"}

    loss, components = _compute_batch_loss(model, batch, stage="baseline", config=config)

    assert loss.requires_grad, "residual_mlp loss must carry gradient (pre-fix returned torch.zeros)"
    assert "ade_xy" in components and "total" in components
    assert components["total"] > 0.0, "loss should be non-zero on a random synthetic batch"


def test_residual_mlp_parameters_update_after_one_optimizer_step() -> None:
    """Verify that one Adam step updates residual_mlp weights."""
    model = build_baseline("residual_mlp").train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    batch = _make_synthetic_batch()
    config = {"model_name": "residual_mlp"}

    before = {name: param.detach().clone() for name, param in model.named_parameters()}

    optimizer.zero_grad()
    loss, _ = _compute_batch_loss(model, batch, stage="baseline", config=config)
    loss.backward()
    optimizer.step()

    moved = []
    for name, param in model.named_parameters():
        if not torch.equal(before[name], param.detach()):
            moved.append(name)
    assert moved, (
        "residual_mlp parameters did not change after one optimiser step. "
        "Pre-fix the silent try/except TypeError path made training a no-op."
    )


# Updated (2026-05-26):
# minimum_jerk now consumes the full route prior (closed-form prior-tracking quadratic);
# the assertion below still holds — MJ ADE differs from the prior-vs-target ADE.
def test_minimum_jerk_reports_real_prediction_ade() -> None:
    """Verify that minimum_jerk reports its closed-form prediction ADE rather than prior ADE."""
    model = build_baseline("minimum_jerk")
    batch = _make_synthetic_batch()
    config = {"model_name": "minimum_jerk"}

    loss, components = _compute_batch_loss(model, batch, stage="baseline", config=config)

    # Deterministic baseline: zero-grad loss, no parameter updates.
    assert components["total"] >= 0.0
    assert loss.detach().abs().item() == pytest.approx(0.0, abs=1e-12)
    assert loss.requires_grad, "loss tensor still wraps grad=True so optimizer.step is a no-op safely"

    # Sanity: the reported ADE is the actual min-jerk prediction, not a
    # silent prior fallback. Build the prior-only ADE for comparison.
    prior_ade = torch.linalg.norm(batch["ego_prior_xy"] - batch["ego_positions_xy"], dim=-1).mean().item()
    assert components["ade_xy"] != pytest.approx(prior_ade, rel=1e-6), (
        "minimum_jerk ADE must differ from the prior-vs-target ADE in general. "
        "Equality here would indicate the pre-fix silent fallback to prior."
    )


def test_prior_only_reports_prior_vs_target_ade() -> None:
    """Verify that prior_only reports exact prior-vs-target ADE with zero loss."""
    model = build_baseline("prior_only")  # dataclass, not nn.Module
    batch = _make_synthetic_batch()
    config = {"model_name": "prior_only"}

    loss, components = _compute_batch_loss(model, batch, stage="baseline", config=config)

    prior_ade = torch.linalg.norm(batch["ego_prior_xy"] - batch["ego_positions_xy"], dim=-1).mean().item()
    assert components["ade_xy"] == pytest.approx(prior_ade, rel=1e-5)
    assert loss.detach().abs().item() == pytest.approx(0.0, abs=1e-12)


def test_unknown_baseline_raises_not_implemented() -> None:
    """Removed silent try/except now surfaces registry mismatches loudly."""
    batch = _make_synthetic_batch()
    config = {"model_name": "does_not_exist_baseline"}

    sentinel = object()
    with pytest.raises(NotImplementedError):
        _compute_batch_loss(sentinel, batch, stage="baseline", config=config)
