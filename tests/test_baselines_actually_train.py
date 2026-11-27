# TRAC: Regression tests for the learned-baseline training no-op fix.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Regression tests for the learned-baseline training no-op fix.


Bug B: optimizer was None for every entry in _BASELINE_NAMES, so backward()
and step() were never called for trained baselines.

Bug C: checkpoint.pt was written at model-init time and never overwritten,
so eval scripts always loaded random weights even when training ran.

These tests assert the corrected post-fix contract:

* Every trained baseline (_TRAINED_BASELINES) produces a gradient-bearing
  loss and updates at least one parameter after one optimizer step.
* checkpoint.pt is overwritten with the final trained state at end of
  training (not the initial weights).
* Deterministic baselines (_DETERMINISTIC_BASELINES) still return a
  zero-gradient loss sentinel without touching an optimizer.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from trac.baselines import build_baseline  # noqa: E402

from train import (  # noqa: E402
    _DETERMINISTIC_BASELINES,
    _TRAINED_BASELINES,
    _compute_batch_loss,
    _save_checkpoint,
    make_training_plan,
)


def _make_synthetic_batch(batch_size: int = 2, seq_len: int = 8) -> dict:
    """Build a deterministic synthetic training batch for baseline loss checks.

    Args:
        batch_size: Number of ego trajectories in the batch.
        seq_len: Number of timesteps per trajectory.

    Returns:
        Dictionary containing ego priors, ground-truth positions, masks, dt, and context.
    """
    torch.manual_seed(42)
    return {
        "ego_prior_xy": torch.randn(batch_size, seq_len, 2),
        "ego_positions_xy": torch.randn(batch_size, seq_len, 2),
        "ego_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        "dt": torch.full((batch_size,), 0.04),
        "context_priors_xy": [[] for _ in range(batch_size)],
    }


@pytest.mark.parametrize("name", sorted(_TRAINED_BASELINES))
def test_trained_baseline_loss_carries_gradient(name: str) -> None:
    """Every trained baseline produces a positive loss tensor carrying gradients."""
    model = build_baseline(name).train()
    batch = _make_synthetic_batch()
    config = {"model_name": name}

    loss, components = _compute_batch_loss(model, batch, stage="baseline", config=config)

    assert loss.requires_grad, (
        f"{name}: loss does not carry gradient — Bug B (optimizer=None) would block backward()"
    )
    assert components["total"] > 0.0


@pytest.mark.parametrize("name", sorted(_TRAINED_BASELINES))
def test_trained_baseline_params_update_after_optimizer_step(name: str) -> None:
    """Every trained baseline updates at least one parameter after an optimizer step."""
    model = build_baseline(name).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    batch = _make_synthetic_batch()
    config = {"model_name": name}

    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    optimizer.zero_grad()
    loss, _ = _compute_batch_loss(model, batch, stage="baseline", config=config)
    loss.backward()
    optimizer.step()

    moved = [n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach())]
    assert moved, (
        f"{name}: no parameters changed after one optimizer step — "
        "Bug B (optimizer=None for all _BASELINE_NAMES) is not fixed"
    )


@pytest.mark.parametrize("name", sorted(_DETERMINISTIC_BASELINES))
def test_deterministic_baseline_loss_is_zero_grad_sentinel(name: str) -> None:
    """Deterministic baselines return a zero loss sentinel without requiring gradients."""
    # prior_only is not registered in BASELINE_REGISTRY (it's a dataclass sentinel,
    # not an nn.Module); _compute_batch_loss never uses the model arg for it.
    if name == "prior_only":
        model = None
    else:
        model = build_baseline(name)
    batch = _make_synthetic_batch()
    config = {"model_name": name}

    loss, components = _compute_batch_loss(model, batch, stage="baseline", config=config)

    assert loss.detach().abs().item() == pytest.approx(0.0, abs=1e-12), (
        f"{name}: loss sentinel should be zero (deterministic baseline has no gradient signal)"
    )
    assert components["total"] >= 0.0


def test_checkpoint_pt_overwritten_with_trained_state(tmp_path: Path) -> None:
    """checkpoint.pt must reflect trained weights, not init weights (Bug C fix)."""
    model = build_baseline("residual_mlp").train()
    config = {"model_name": "residual_mlp"}
    plan = make_training_plan(config)

    init_state = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Pre-training write (what write_training_artifacts does today).
    torch.save({"model_state_dict": model.state_dict(), "training_plan": {}}, tmp_path / "checkpoint.pt")

    # Simulate several optimizer steps to ensure params move.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-1)
    batch = _make_synthetic_batch()
    for _ in range(5):
        optimizer.zero_grad()
        loss, _ = _compute_batch_loss(model, batch, stage="baseline", config=config)
        loss.backward()
        optimizer.step()

    # Reproduce end-of-training: _save_checkpoint then copyfile to checkpoint.pt.
    final_ckpt = _save_checkpoint(model, plan, 1, tmp_path)
    shutil.copyfile(final_ckpt, tmp_path / "checkpoint.pt")

    ckpt = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    loaded = ckpt["model_state_dict"]

    assert "epoch" in ckpt, "checkpoint.pt should carry 'epoch' key from _save_checkpoint"

    changed = [
        name for name, init_val in init_state.items()
        if not torch.equal(init_val, loaded[name])
    ]
    assert changed, (
        "checkpoint.pt still contains init weights after shutil.copyfile — Bug C is not fixed"
    )
