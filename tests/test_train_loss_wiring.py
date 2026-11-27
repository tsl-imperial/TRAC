# TRAC: Config-to-loss wiring tests for scripts/train.py.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Config-to-loss wiring tests for scripts/train.py.

Pins two wirings flagged in the 2026-07-10 paper-code audit
(an internal paper-code audit):

1. ConstraintWeights are read from the ``constraint_loss`` config block (the
   block every shipped config actually sets), so a non-default
   ``equality_weight`` really changes the Stage 3/4 loss. Previously train.py
   read a top-level ``constraint_weights`` key no config ever set, silently
   falling back to the 1.0 defaults.
2. The Stage-4 auxiliary seven-channel supervision excludes the boundary
   samples via ``boundary_exclusion_mask`` (same k as the constraint terms)
   instead of supervising the biased one-sided stencils at full weight.

Also pins the 2026-07-22 stage-4 objective rework (contract C1): the new
``constraint_loss.ade_weight`` config knob really scales the stage-4 loss via
``ConstraintWeights.ade``, mirroring the existing equality-weight wiring test.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trac.losses.physics_regularization import boundary_exclusion_mask
from scripts.train import _compute_batch_loss, _constraint_weights_from_config



def _tiny_cascade() -> Any:
    """Build a small deterministic Module123Cascade in eval mode.

    Returns:
        Instantiated ``Module123Cascade`` model.
    """
    from trac.models.endpoint_residual_model import EndpointResidualModel
    from trac.models.kinematic_regularizer import KinematicRegularizer, Module123Cascade
    from trac.models.spatiotemporal_interaction import SpatioTemporalInteractionBlock

    torch.manual_seed(0)
    model = Module123Cascade(
        EndpointResidualModel(hidden_dim=8),
        SpatioTemporalInteractionBlock(),
        KinematicRegularizer(hidden_dim=16),
    )
    model.eval()
    return model


def _tiny_batch(batch_size: int = 2, seq_len: int = 12) -> dict[str, torch.Tensor]:
    """Generate a synthetic ego-only batch for loss-wiring tests.

    Args:
        batch_size: Number of trajectories in the batch.
        seq_len: Number of timesteps per trajectory.

    Returns:
        Dictionary with prior, target, mask, and timestep tensors.
    """
    gen = torch.Generator().manual_seed(7)
    prior = torch.randn(batch_size, seq_len, 2, generator=gen)
    target = prior + 0.1 * torch.randn(batch_size, seq_len, 2, generator=gen)
    return {
        "ego_prior_xy": prior,
        "ego_positions_xy": target,
        "ego_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        "dt": torch.full((batch_size,), 0.04),
    }


def _stage_config(stage: str, equality_weight: float = 1.0) -> dict[str, Any]:
    """Build a minimal Stage 3 or Stage 4 configuration dictionary.

    Args:
        stage: Training stage name (``"stage3"`` or ``"stage4"``).
        equality_weight: Equality constraint loss weight.

    Returns:
        Training configuration dictionary.
    """
    return {
        "model_name": "module123_stage3",
        "stage": stage,
        "k_boundary_exclusion": 2,
        "constraint_loss": {
            "equality_weight": equality_weight,
            "inequality_weight": 1.0,
            "v_min": 0.0,
            "v_max": 30.0,
            "a_max": 5.0,
            "omega_max": 0.7854,
        },
    }



def test_constraint_weights_read_from_constraint_loss_block() -> None:
    """Verify _constraint_weights_from_config reads all weights from constraint_loss."""
    config = {
        "constraint_loss": {
            "equality_weight": 3.0,
            "inequality_weight": 0.5,
            "deviation_weight": 2.0,
            "smoothness_weight": 0.25,
            "constraint_multiplier": 4.0,
        }
    }
    weights = _constraint_weights_from_config(config)
    assert weights.equality == 3.0
    assert weights.inequality == 0.5
    assert weights.deviation == 2.0
    assert weights.smoothness == 0.25
    assert weights.constraint_multiplier == 4.0



def test_constraint_weights_default_without_block() -> None:
    """Verify _constraint_weights_from_config falls back to defaults when block is absent."""
    weights = _constraint_weights_from_config({})
    assert weights.equality == 1.0
    assert weights.inequality == 1.0
    assert weights.deviation == 1.0
    assert weights.smoothness == 0.0
    assert weights.constraint_multiplier == 1.0



def test_non_default_equality_weight_changes_stage3_loss() -> None:
    """Verify that scaling equality_weight scales the Stage 3 loss proportionally."""
    model = _tiny_cascade()
    batch = _tiny_batch()
    with torch.no_grad():
        base_loss, base_parts = _compute_batch_loss(model, batch, "stage3", _stage_config("stage3", 1.0))
        boosted_loss, boosted_parts = _compute_batch_loss(model, batch, "stage3", _stage_config("stage3", 10.0))
    assert base_parts["equality"] > 0.0
    # stage3 total = eq_w * equality + ineq_w * inequality + deviation; the raw
    # equality component is weight-independent, so the delta is 9x it (up to
    # float32 cancellation on the large totals).
    expected_delta = 9.0 * base_parts["equality"]
    assert abs(float(boosted_loss - base_loss) - expected_delta) < 1e-2 * expected_delta



def test_non_default_equality_weight_changes_stage4_loss() -> None:
    """Verify that scaling equality_weight scales the Stage 4 loss proportionally."""
    model = _tiny_cascade()
    batch = _tiny_batch()
    with torch.no_grad():
        base_loss, base_parts = _compute_batch_loss(model, batch, "stage4", _stage_config("stage4", 1.0))
        boosted_loss, _ = _compute_batch_loss(model, batch, "stage4", _stage_config("stage4", 10.0))
    assert base_parts["equality"] > 0.0
    expected_delta = 9.0 * base_parts["equality"]
    assert abs(float(boosted_loss - base_loss) - expected_delta) < 1e-2 * expected_delta



def test_non_default_ade_weight_changes_stage4_loss() -> None:
    """contract C1: constraint_loss.ade_weight -> ConstraintWeights.ade -> stage4 total."""
    model = _tiny_cascade()
    batch = _tiny_batch()
    base_config = _stage_config("stage4")
    base_config["constraint_loss"]["ade_weight"] = 1.0
    boosted_config = _stage_config("stage4")
    boosted_config["constraint_loss"]["ade_weight"] = 10.0
    with torch.no_grad():
        base_loss, base_parts = _compute_batch_loss(model, batch, "stage4", base_config)
        boosted_loss, _ = _compute_batch_loss(model, batch, "stage4", boosted_config)
    assert base_parts["final_ade_xy"] > 0.0
    # total = ade_w * final_ade_xy + constraint_multiplier * (eq_w * equality +
    # ineq_w * inequality); only ade_w varies between the two configs, so the
    # delta is 9x the (weight-independent) final_ade_xy component.
    expected_delta = 9.0 * base_parts["final_ade_xy"]
    assert abs(float(boosted_loss - base_loss) - expected_delta) < 1e-2 * expected_delta



def test_stage4_loss_components_have_no_ego_ade_xy_key() -> None:
    """contract C1: ego_ade_xy is removed from the stage-4 component dict; the
    data-anchor key is now final_ade_xy (the M3/final output ADE), with a
    separate no-grad m2_ade_xy diagnostic that never feeds the objective."""
    model = _tiny_cascade()
    batch = _tiny_batch()
    with torch.no_grad():
        _, parts = _compute_batch_loss(model, batch, "stage4", _stage_config("stage4"))
    assert "ego_ade_xy" not in parts
    assert "deviation" not in parts
    assert {"total", "final_ade_xy", "equality", "inequality", "m2_ade_xy"} <= set(parts)



def test_stage4_aux_supervision_uses_boundary_exclusion_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that Stage 4 auxiliary 7-channel supervision passes boundary_exclusion_mask."""
    import trac.models.dataset_alignment as dataset_alignment

    captured = {}
    real = dataset_alignment.auxiliary_seven_channel_supervision

    def spy(
        pred_4d: torch.Tensor,
        target_7d: torch.Tensor,
        *,
        mask: torch.Tensor,
        weights: dict[str, float],
        dt: float | torch.Tensor = 0.04,
        supervision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Capture mask arguments and forward to auxiliary_seven_channel_supervision.

        Args:
            pred_4d: Predicted 4D state tensor.
            target_7d: Target 7D kinematic tensor.
            mask: Full boolean validity mask.
            weights: Per-channel loss weight mapping.
            dt: Timestep scalar or tensor.
            supervision_mask: Optional interior supervision mask.

        Returns:
            Scalar auxiliary supervision loss tensor.
        """
        captured["mask"] = mask
        captured["supervision_mask"] = supervision_mask
        return real(pred_4d, target_7d, mask=mask, weights=weights, dt=dt, supervision_mask=supervision_mask)

    monkeypatch.setattr(dataset_alignment, "auxiliary_seven_channel_supervision", spy)

    model = _tiny_cascade()
    batch = _tiny_batch()
    config = _stage_config("stage4")
    config["auxiliary_seven_channel_supervision"] = {
        "weight": 0.01,
        "per_channel_weights": {"vx": 1.0, "vy": 1.0, "ax": 1.0, "ay": 1.0},
    }
    with torch.no_grad():
        _, components = _compute_batch_loss(model, batch, "stage4", config)

    assert "auxiliary_seven_channel_supervision" in components
    expected = boundary_exclusion_mask(batch["ego_mask"], k_boundary_exclusion=2)
    assert captured["supervision_mask"] is not None
    assert torch.equal(captured["supervision_mask"], expected)
    # The validity mask handed to the 7D mapping stays untrimmed.
    assert torch.equal(captured["mask"], batch["ego_mask"])
