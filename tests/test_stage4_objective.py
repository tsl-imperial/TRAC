# TRAC: Tests for the stage-4 objective rework (2026-07-22 decision, contract C1).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the stage-4 objective rework (2026-07-22 decision, contract C1).

Covers:
  - ConstraintWeights gains an ``ade`` field (default 1.0), read from
    ``constraint_loss.ade_weight`` by ``_constraint_weights_from_config``.
  - ``stage4_objective`` composes
    ``total = weights.ade * final_ade_xy + weights.constraint_multiplier *
    (weights.equality * equality + weights.inequality * inequality)`` with NO
    deviation term, and its component dict no longer carries ``ego_ade_xy``.
  - ``scripts/train.py``'s stage-4 branch feeds the objective the ADE of the
    FINAL Module 3 output (not the Module 2 output), and separately records a
    no-grad ``m2_ade_xy`` diagnostic.
  - ``_sweep_val_ade`` falls through to ``"total"`` for stage-4-shaped metrics
    now that ``ade_xy``/``ego_ade_xy`` are never emitted.
  - ``hp_sweep.lr_grid_for("stage4")`` is usable.
  - ``init_modules`` can point THREE prefixes (module1/module2/module3) at the
    SAME full-cascade checkpoint file (the stage-3 promoted checkpoint shape).
  - ``--weight-cell`` mode generalizes past stage3 to accept a stage-4 config.

Run with: PYTHONPATH=src CUDA_VISIBLE_DEVICES="" python -m pytest \
    tests/test_stage4_objective.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trac.losses.physics_regularization import ConstraintWeights, stage4_objective

import scripts.train as train_mod
from scripts.train import (
    _ade_loss,
    _apply_init_modules,
    _compute_batch_loss,
    _constraint_weights_from_config,
    _run_weight_sweep_cell,
    _sweep_val_ade,
    make_training_plan,
)


# --- shared tiny-cascade helpers (mirrors tests/test_train_loss_wiring.py) --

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
    """Generate a synthetic ego-only batch for Stage 4 objective tests.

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


def _stage4_config(
    *,
    equality_weight: float = 100.0,
    inequality_weight: float = 0.1,
    ade_weight: float = 1.0,
) -> dict[str, Any]:
    """Build a minimal Stage 4 configuration with custom constraint loss weights.

    Args:
        equality_weight: Weight applied to equality constraint residuals.
        inequality_weight: Weight applied to inequality constraint residuals.
        ade_weight: Weight applied to final ADE term.

    Returns:
        Stage 4 configuration dictionary.
    """
    return {
        "model_name": "module123_stage3",
        "stage": "stage4",
        "k_boundary_exclusion": 2,
        "constraint_loss": {
            "equality_weight": equality_weight,
            "inequality_weight": inequality_weight,
            "ade_weight": ade_weight,
            "v_min": 0.0,
            "v_max": 30.0,
            "a_max": 5.0,
            "omega_max": 0.7854,
        },
    }


# --- ConstraintWeights.ade + config wiring ----------------------------------

def test_constraint_weights_ade_defaults_to_one() -> None:
    """Verify that ConstraintWeights.ade defaults to 1.0."""
    assert ConstraintWeights().ade == 1.0


def test_constraint_weights_from_config_reads_ade_weight() -> None:
    """Verify that _constraint_weights_from_config reads constraint_loss.ade_weight."""
    weights = _constraint_weights_from_config({"constraint_loss": {"ade_weight": 5.0}})
    assert weights.ade == 5.0


def test_constraint_weights_from_config_ade_default_without_key() -> None:
    """Verify that _constraint_weights_from_config defaults ade to 1.0 when omitted."""
    weights = _constraint_weights_from_config({"constraint_loss": {"equality_weight": 2.0}})
    assert weights.ade == 1.0


# --- stage4_objective composition -------------------------------------------

def test_stage4_objective_total_composition_with_nondefault_weights() -> None:
    """Verify Stage 4 total loss formula with non-default ADE and constraint weights."""
    # Nonzero equality/inequality residual: constant nonzero speed with a heading
    # jump violates the unicycle integrator (equality) and the omega bound
    # (inequality) is left at its default (tight enough at this delta).
    state = torch.zeros(1, 5, 4)
    state[..., 3] = 5.0  # speed
    state[0, :, 2] = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0])  # heading ramps fast
    mask = torch.ones(1, 5, dtype=torch.bool)
    final_ade_xy = torch.tensor(2.0)
    weights = ConstraintWeights(ade=3.0, equality=2.0, inequality=0.5, constraint_multiplier=10.0)

    components = stage4_objective(
        final_ade_xy, state, mask=mask, k_boundary_exclusion=1, weights=weights,
    )
    expected_total = (
        weights.ade * final_ade_xy
        + weights.constraint_multiplier * (weights.equality * components["equality"] + weights.inequality * components["inequality"])
    )
    assert torch.isclose(components["total"], expected_total, atol=1e-6)
    assert torch.isclose(components["final_ade_xy"], final_ade_xy)


def test_stage4_objective_key_set_has_no_deviation_or_ego_ade_key() -> None:
    """Verify that stage4_objective omits legacy deviation and ego_ade_xy keys."""
    state = torch.zeros(1, 5, 4)
    mask = torch.ones(1, 5, dtype=torch.bool)
    components = stage4_objective(torch.tensor(1.5), state, mask=mask, k_boundary_exclusion=1)
    assert set(components) == {"total", "final_ade_xy", "equality", "inequality"}
    assert "deviation" not in components
    assert "ego_ade_xy" not in components


# --- train.py wiring: final_ade_xy anchors on the M3 (final) output ---------

def test_final_ade_and_total_track_m3_output_with_m2_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturbing ONLY the Module 3 output (M2 held fixed) must move final_ade_xy
    and total, while the m2_ade_xy diagnostic (computed from the untouched M2
    output) stays put. This pins that the objective's data anchor is the final
    cascade output, not the M2 output it replaced."""
    model = _tiny_cascade()
    batch = _tiny_batch()
    config = _stage4_config()

    with torch.no_grad():
        _, base_components = _compute_batch_loss(model, batch, "stage4", config)

    real_forward = model.module3.forward

    def shifted_forward(
        state: torch.Tensor, *, mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Shift Module 3 smoothed_state positions by +5.0 while delegating to real_forward.

        Args:
            state: Derived 4D state tensor passed into Module 3.
            mask: Optional boolean validity mask.

        Returns:
            Module 3 output dictionary with shifted ``smoothed_state`` coordinates.
        """
        out = dict(real_forward(state, mask=mask))
        shifted_state = out["smoothed_state"].clone()
        shifted_state[..., :2] = shifted_state[..., :2] + 5.0
        out["smoothed_state"] = shifted_state
        return out

    monkeypatch.setattr(model.module3, "forward", shifted_forward)
    with torch.no_grad():
        _, shifted_components = _compute_batch_loss(model, batch, "stage4", config)

    # M2 is untouched by the module3 monkeypatch: its diagnostic ADE is unchanged.
    assert abs(shifted_components["m2_ade_xy"] - base_components["m2_ade_xy"]) < 1e-6
    # The final (M3) output moved by a large uniform xy shift, so final_ade_xy and
    # total (which weights it at 1.0 by default) must move with it.
    assert shifted_components["final_ade_xy"] > base_components["final_ade_xy"] + 1.0
    assert shifted_components["total"] > base_components["total"] + 1.0


def test_m2_ade_xy_diagnostic_is_no_grad_and_final_ade_requires_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify m2_ade_xy runs under no_grad while final_ade_xy retains autograd."""
    model = _tiny_cascade()
    model.train()
    batch = _tiny_batch()
    config = _stage4_config()

    real_ade_loss = train_mod._ade_loss
    captured: list[torch.Tensor] = []

    def spy(pred_xy: torch.Tensor, target_xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Delegate to _ade_loss and record each returned scalar tensor.

        Args:
            pred_xy: Predicted trajectory positions.
            target_xy: Ground-truth trajectory positions.
            mask: Boolean validity mask.

        Returns:
            ADE scalar tensor from ``_ade_loss``.
        """
        result = real_ade_loss(pred_xy, target_xy, mask)
        captured.append(result)
        return result

    monkeypatch.setattr(train_mod, "_ade_loss", spy)
    loss, components = _compute_batch_loss(model, batch, "stage4", config)

    assert "m2_ade_xy" in components
    # First _ade_loss call in the stage4 branch computes m2_ade_xy (torch.no_grad()
    # diagnostic, never in the objective); the second computes final_ade_xy (feeds
    # the objective, must carry a graph back to module1/2/3).
    assert len(captured) >= 2
    m2_ade_tensor, final_ade_tensor = captured[0], captured[1]
    assert m2_ade_tensor.requires_grad is False
    assert final_ade_tensor.requires_grad is True
    assert loss.requires_grad is True


def test_stage4_components_have_no_ade_xy_or_ego_ade_xy_keys() -> None:
    """Verify that Stage 4 batch-loss components exclude ade_xy and ego_ade_xy."""
    model = _tiny_cascade()
    batch = _tiny_batch()
    config = _stage4_config()
    with torch.no_grad():
        _, components = _compute_batch_loss(model, batch, "stage4", config)
    assert "ade_xy" not in components
    assert "ego_ade_xy" not in components
    assert {"total", "final_ade_xy", "equality", "inequality", "m2_ade_xy"} <= set(components)


# --- _sweep_val_ade falls through to "total" for stage-4-shaped metrics -----

def test_sweep_val_ade_falls_through_to_total_for_stage4_metrics() -> None:
    """Verify that _sweep_val_ade selects total when Stage 4 metrics lack ade_xy."""
    result = {
        "best_val_metrics": {
            "total": 3.5,
            "final_ade_xy": 1.2,
            "equality": 0.1,
            "inequality": 0.05,
            "m2_ade_xy": 1.4,
        }
    }
    assert _sweep_val_ade(result) == 3.5


# --- hp_sweep.lr_grid_for("stage4") is usable --------------------------------

def test_hp_sweep_lr_grid_for_stage4_is_usable() -> None:
    """Verify that hp_sweep.lr_grid_for returns a non-empty list of floats for stage4."""
    from trac.calibration import hp_sweep

    grid = hp_sweep.lr_grid_for("stage4")
    assert isinstance(grid, list)
    assert len(grid) > 0
    assert all(isinstance(lr, float) for lr in grid)


# --- init_modules: three prefixes, ONE shared full-cascade checkpoint -------

def test_init_modules_three_prefixes_load_from_same_full_cascade_checkpoint(
    tmp_path: Path,
) -> None:
    """Verify that init_modules can warm-start module1, module2, and module3 from one checkpoint."""
    source = _tiny_cascade()
    ckpt_path = tmp_path / "module123_stage3_checkpoint.pt"
    torch.save({"model_state_dict": source.state_dict(), "epoch": 3}, ckpt_path)

    target = _tiny_cascade()
    # Make target's weights provably different from source before warm-start.
    with torch.no_grad():
        for p in target.parameters():
            p.add_(1.0)

    config = {
        "model_name": "module123_stage3",
        "stage": "stage4",
        "init_modules": {
            "module1": str(ckpt_path),
            "module2": str(ckpt_path),
            "module3": str(ckpt_path),
        },
    }
    provenance = _apply_init_modules(target, config)

    assert set(provenance) == {"module1", "module2", "module3"}
    for prefix in ("module1", "module2", "module3"):
        assert provenance[prefix]["path"] == str(ckpt_path)

    source_sd = source.state_dict()
    target_sd = target.state_dict()
    for key, value in source_sd.items():
        assert torch.equal(target_sd[key], value), f"{key} was not warm-started from the shared checkpoint"


# --- --weight-cell generalizes to stage4 ------------------------------------

def test_weight_cell_stage4_writes_required_val_metrics_and_ade_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that _run_weight_sweep_cell records Stage 4 validation metrics and ade_weight."""
    cfg = _stage4_config(equality_weight=100.0, inequality_weight=0.1, ade_weight=10.0)
    cfg["weight_sweep"] = {"proxy_epochs": 1}
    plan = make_training_plan(cfg)

    fake_metrics = {
        "total": 3.0, "final_ade_xy": 1.0, "equality": 0.01, "inequality": 0.02, "m2_ade_xy": 1.2,
    }

    def fake_run_training(
        model: Any,
        plan: Any,
        config: dict[str, Any],
        data_root: Path | str,
        device: Any,
        out_dir: Path | str,
        **kw: Any,
    ) -> dict[str, Any]:
        """Return pre-populated validation metrics without running real training.

        Args:
            model: Unused model instance.
            plan: Unused training plan.
            config: Unused training configuration.
            data_root: Unused dataset root path.
            device: Unused target device.
            out_dir: Unused output directory.
            **kw: Unused keyword arguments.

        Returns:
            Dictionary containing ``best_val_metrics``.
        """
        return {"best_val_metrics": fake_metrics}

    monkeypatch.setattr(train_mod, "run_training", fake_run_training)

    out_dir = tmp_path / "cell_0"
    out_dir.mkdir()
    result = _run_weight_sweep_cell(plan, cfg, "artifacts/", torch.device("cpu"), out_dir)

    assert result["val_metrics"] == fake_metrics
    assert {"total", "final_ade_xy", "equality", "inequality"} <= set(result["val_metrics"])
    assert result["weights"]["ade_weight"] == 10.0
    assert "deviation_weight" not in result["weights"]

    on_disk = json.loads((out_dir / "cell_result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_weight_cell_rejects_non_stage3_stage4() -> None:
    """Verify that _run_weight_sweep_cell exits for stages other than stage3 and stage4."""
    cfg = {"model_name": "module1_stage1", "stage": "stage1"}
    plan = make_training_plan(cfg)
    with pytest.raises(SystemExit, match="stage3/stage4"):
        _run_weight_sweep_cell(plan, cfg, "artifacts/", torch.device("cpu"), Path("/tmp"))
