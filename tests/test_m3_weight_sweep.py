# TRAC: Tests for the Module 3 constraint-weight sweep (calibration module + config injection).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the Module 3 constraint-weight sweep (calibration module + config injection)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from trac.calibration import weight_sweep

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "shell"))
from _gen_seed_config import generate  # noqa: E402


# ---------------------------------------------------------------------------
# Grid loading and enumeration
# ---------------------------------------------------------------------------

def _write_grid(tmp_path: Path, **overrides: Any) -> Path:
    """Write a temporary constraint-weight sweep grid YAML with optional field overrides.

    Args:
        tmp_path: Temporary directory for the grid YAML.
        **overrides: Top-level key-value overrides merged into the default grid dict.

    Returns:
        Path to the written grid YAML file.
    """
    grid = {
        "deviation_weight": 1.0,
        "equality_grid": [0.1, 1.0],
        "inequality_grid": [1.0, 10.0],
        "proxy_epochs": 3,
        "batch_size": 32,
        "selection": {
            "feasibility_factor": 2.0,
            "abs_floor_equality": 1e-6,
            "abs_floor_inequality": 1e-6,
        },
    }
    grid.update(overrides)
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(grid), encoding="utf-8")
    return path


def test_enumerate_cells_equality_major_with_pinned_deviation(tmp_path: Path) -> None:
    """Verify enumerate_cells orders grid points equality-major with pinned deviation weight."""
    grid = weight_sweep.load_grid(_write_grid(tmp_path, deviation_weight=2.5))
    cells = weight_sweep.enumerate_cells(grid)
    assert [c["index"] for c in cells] == [0, 1, 2, 3]
    assert [(c["equality_weight"], c["inequality_weight"]) for c in cells] == [
        (0.1, 1.0), (0.1, 10.0), (1.0, 1.0), (1.0, 10.0),
    ]
    assert all(c["deviation_weight"] == 2.5 for c in cells)


def test_load_grid_rejects_empty_axis(tmp_path: Path) -> None:
    """Verify load_grid raises ValueError when a sweep axis is empty."""
    path = _write_grid(tmp_path, equality_grid=[])
    with pytest.raises(ValueError, match="non-empty"):
        weight_sweep.load_grid(path)


def test_shipped_grid_loads() -> None:
    """Verify the repository's shipped m3_weight_grid.yaml parses and enumerates cleanly."""
    grid = weight_sweep.load_grid(REPO_ROOT / "configs/calibration/m3_weight_grid.yaml")
    cells = weight_sweep.enumerate_cells(grid)
    assert len(cells) == len(grid["equality_grid"]) * len(grid["inequality_grid"])
    assert grid["deviation_weight"] == 1.0


# ---------------------------------------------------------------------------
# GT constraint-floor accumulator
# ---------------------------------------------------------------------------

def _random_state(batch: int, steps: int, generator: torch.Generator) -> torch.Tensor:
    """Sample a random 4D unicycle state batch with positive speeds.

    Args:
        batch: Number of sequences in the batch.
        steps: Sequence horizon length.
        generator: PyTorch RNG for reproducible sampling.

    Returns:
        Random state tensor of shape ``(batch, steps, 4)``.
    """
    state = torch.randn(batch, steps, 4, generator=generator)
    state[..., 3] = state[..., 3].abs() * 5.0  # plausible speeds
    return state


def test_floor_accumulator_is_batching_invariant() -> None:
    """Verify ConstraintFloorAccumulator produces identical results whether updated whole or chunked."""
    generator = torch.Generator().manual_seed(0)
    state = _random_state(6, 40, generator)
    mask = torch.ones(6, 40, dtype=torch.bool)

    whole = weight_sweep.ConstraintFloorAccumulator(k_boundary_exclusion=2)
    whole.update(state, mask, dt=0.04)

    split = weight_sweep.ConstraintFloorAccumulator(k_boundary_exclusion=2)
    split.update(state[:2], mask[:2], dt=0.04)
    split.update(state[2:], mask[2:], dt=0.04)

    a, b = whole.result(), split.result()
    assert a["equality"] == pytest.approx(b["equality"], rel=1e-6)
    assert a["inequality"] == pytest.approx(b["inequality"], rel=1e-6)
    assert a["num_pairs"] == b["num_pairs"]
    assert b["num_sequences"] == 6


def test_floor_near_zero_for_unicycle_consistent_trajectory() -> None:
    """Verify ConstraintFloorAccumulator measures near-zero residuals on a constant-speed straight trajectory."""
    steps, dt, speed = 50, 0.04, 5.0
    state = torch.zeros(1, steps, 4)
    state[0, :, 0] = torch.arange(steps) * dt * speed  # x advances at constant v, theta 0
    state[0, :, 3] = speed
    mask = torch.ones(1, steps, dtype=torch.bool)
    accumulator = weight_sweep.ConstraintFloorAccumulator(k_boundary_exclusion=2)
    accumulator.update(state, mask, dt=dt)
    floor = accumulator.result()
    assert floor["equality"] == pytest.approx(0.0, abs=1e-10)
    assert floor["inequality"] == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Epsilon-constraint selection
# ---------------------------------------------------------------------------

def _cell(
    index: int,
    eq: float,
    ineq: float,
    ade: float | None,
    deviation: float = 0.5,
) -> dict[str, Any]:
    """Construct a synthetic weight-sweep cell record for selection tests.

    Args:
        index: Grid cell index.
        eq: Validation equality constraint residual.
        ineq: Validation inequality constraint residual.
        ade: Optional validation smoothed ADE metric.
        deviation: Validation deviation loss value.

    Returns:
        Dictionary matching the weight-sweep cell schema.
    """
    metrics = {"equality": eq, "inequality": ineq, "deviation": deviation}
    if ade is not None:
        metrics["smoothed_ade_xy"] = ade
    return {
        "index": index,
        "equality_weight": 1.0,
        "inequality_weight": 1.0,
        "deviation_weight": 1.0,
        "val_metrics": metrics,
    }


SELECT_KW = {"feasibility_factor": 2.0, "abs_floor_equality": 1e-6, "abs_floor_inequality": 1e-6}
FLOOR = {"equality": 1e-3, "inequality": 1e-4}


def test_thresholds_fall_back_to_abs_floor_when_gt_floor_zero() -> None:
    """Verify feasibility_thresholds falls back to configured absolute floors when GT floor is zero."""
    thresholds = weight_sweep.feasibility_thresholds(
        {"equality": 0.0, "inequality": 0.0}, **SELECT_KW
    )
    assert thresholds == {"equality": 1e-6, "inequality": 1e-6}


def test_winner_is_best_ade_among_feasible_not_overall() -> None:
    """Verify select_winner picks the lowest-ADE cell among feasible candidates only."""
    cells = [
        _cell(0, eq=5e-2, ineq=1e-5, ade=1.0),   # best ADE but equality infeasible
        _cell(1, eq=1.5e-3, ineq=1e-4, ade=2.0),  # feasible
        _cell(2, eq=1e-3, ineq=2e-4, ade=3.0),    # feasible, worse ADE
    ]
    selection = weight_sweep.select_winner(cells, FLOOR, **SELECT_KW)
    assert selection["feasible_indices"] == [1, 2]
    assert selection["winner"]["index"] == 1


def test_nan_cells_are_unusable_and_no_feasible_gives_none() -> None:
    """Verify NaN cells are excluded and absence of feasible cells yields a None winner."""
    cells = [
        _cell(0, eq=float("nan"), ineq=1e-5, ade=0.1),
        _cell(1, eq=5e-1, ineq=5e-1, ade=0.2),  # infeasible on both axes
    ]
    selection = weight_sweep.select_winner(cells, FLOOR, **SELECT_KW)
    assert selection["num_usable"] == 1
    assert selection["feasible_indices"] == []
    assert selection["winner"] is None


def test_selection_falls_back_to_deviation_when_ade_missing() -> None:
    """Verify select_winner ranks feasible cells by deviation when smoothed_ade_xy is absent."""
    cells = [
        _cell(0, eq=1e-3, ineq=1e-4, ade=None, deviation=0.9),
        _cell(1, eq=1e-3, ineq=1e-4, ade=None, deviation=0.2),
    ]
    selection = weight_sweep.select_winner(cells, FLOOR, **SELECT_KW)
    assert selection["winner"]["index"] == 1


# ---------------------------------------------------------------------------
# Lock-file readers
# ---------------------------------------------------------------------------

def _write_lock(
    tmp_path: Path, eq: float | None, ineq: float | None, dev: float | None
) -> Path:
    """Write a temporary constraint-weights lock YAML file for Stage 3.

    Args:
        tmp_path: Temporary directory for the lock YAML.
        eq: Stage-3 equality weight or None.
        ineq: Stage-3 inequality weight or None.
        dev: Stage-3 deviation weight or None.

    Returns:
        Path to the written lock YAML file.
    """
    path = tmp_path / "lock.yaml"
    path.write_text(yaml.safe_dump({
        "schema_version": 1,
        "per_stage": {"stage3": {
            "equality_weight": eq, "inequality_weight": ineq, "deviation_weight": dev,
        }},
    }), encoding="utf-8")
    return path


def test_lock_readers_null_missing_and_locked(tmp_path: Path) -> None:
    """Verify lock readers handle absent, partially null, and fully locked weight files."""
    missing_file = tmp_path / "absent.yaml"
    assert weight_sweep.missing_locked_weight_keys(missing_file) == list(weight_sweep.LOCK_KEYS)
    assert weight_sweep.read_locked_weights(missing_file) is None

    partial = _write_lock(tmp_path, 10.0, None, 1.0)
    assert weight_sweep.missing_locked_weight_keys(partial) == ["inequality_weight"]
    assert weight_sweep.read_locked_weights(partial) is None

    locked = _write_lock(tmp_path, 10.0, 1.0, 1.0)
    assert weight_sweep.missing_locked_weight_keys(locked) == []
    assert weight_sweep.read_locked_weights(locked) == {
        "equality_weight": 10.0, "inequality_weight": 1.0, "deviation_weight": 1.0,
    }


def test_shipped_lock_schema_parses() -> None:
    """Verify the repository's shipped constraint_weights.yaml contains all required stage3 keys."""
    raw = yaml.safe_load(
        (REPO_ROOT / "configs/calibration/constraint_weights.yaml").read_text(encoding="utf-8")
    )
    stage3 = raw["per_stage"]["stage3"]
    assert set(weight_sweep.LOCK_KEYS) <= set(stage3.keys())


# ---------------------------------------------------------------------------
# Seed-config injection (_gen_seed_config.generate)
# ---------------------------------------------------------------------------

BASE = {
    "model_name": "module123_stage3",
    "stage": "stage3",
    "seed": 7,
    "constraint_loss": {"equality_weight": 1.0, "inequality_weight": 1.0, "v_max": 30.0},
}


def test_generate_merges_constraint_weights_and_preserves_bounds() -> None:
    """Verify generate merges locked constraint weights while preserving non-weight bounds."""
    weights = {"equality_weight": 10.0, "inequality_weight": 0.1, "deviation_weight": 1.0}
    cfg = generate(BASE, 1, satbudget=True, sweep=True, first_seed=0,
                   constraint_weights=weights)
    assert cfg["constraint_loss"]["equality_weight"] == 10.0
    assert cfg["constraint_loss"]["inequality_weight"] == 0.1
    assert cfg["constraint_loss"]["deviation_weight"] == 1.0
    assert cfg["constraint_loss"]["v_max"] == 30.0  # non-weight keys preserved
    # The base config's nested block must not be mutated.
    assert BASE["constraint_loss"]["equality_weight"] == 1.0
    assert "deviation_weight" not in BASE["constraint_loss"]


def test_generate_without_constraint_weights_is_untouched() -> None:
    """Verify generate leaves constraint_loss unchanged when constraint_weights is omitted."""
    cfg = generate(BASE, 1, satbudget=True, sweep=True, first_seed=0)
    assert cfg["constraint_loss"] == BASE["constraint_loss"]


def test_generate_independent_configs_do_not_share_constraint_block() -> None:
    """Verify generated seed configs receive independent constraint_loss dictionaries."""
    weights = {"equality_weight": 10.0, "inequality_weight": 0.1, "deviation_weight": 1.0}
    cfg_a = generate(BASE, 1, satbudget=True, sweep=True, first_seed=0,
                     constraint_weights=weights)
    cfg_b = generate(BASE, 2, satbudget=True, sweep=True, first_seed=0,
                     constraint_weights=weights)
    cfg_a["constraint_loss"]["equality_weight"] = 999.0
    assert cfg_b["constraint_loss"]["equality_weight"] == 10.0
