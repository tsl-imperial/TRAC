# TRAC: Tests for the stage-4 (full_cascade_finetune) ADE-weight sweep.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the stage-4 (full_cascade_finetune) ADE-weight sweep.

Covers the calibration-module additions (stage-4 grid load/enumerate, stage-4 lock
readers + null-gate, epsilon-constraint selection on the stage-4 metric) and the
sweep_stage4_weights.py driver's gate helpers. No subprocess/GPU work: cells are
never actually trained here, only the config-building and gate-check pure functions.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from trac.calibration import weight_sweep

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import sweep_stage4_weights as driver  # noqa: E402


# ---------------------------------------------------------------------------
# Stage-4 grid loading and enumeration
# ---------------------------------------------------------------------------

def _write_stage4_grid(tmp_path: Path, **overrides: Any) -> Path:
    """Write a temporary Stage 4 ADE-weight sweep grid YAML file.

    Args:
        tmp_path: Temporary directory for the grid YAML.
        **overrides: Optional key-value overrides merged into the default grid.

    Returns:
        Path to the created Stage 4 grid YAML file.
    """
    grid = {
        "ade_grid": [0.1, 1.0, 10.0, 100.0],
        "proxy_epochs": 3,
        "batch_size": 32,
        "selection": {
            "feasibility_factor": 2.0,
            "abs_floor_equality": 1e-6,
            "abs_floor_inequality": 1e-6,
        },
    }
    grid.update(overrides)
    path = tmp_path / "stage4_grid.yaml"
    path.write_text(yaml.safe_dump(grid), encoding="utf-8")
    return path


def _write_lock(
    tmp_path: Path,
    *,
    eq: float | None,
    ineq: float | None,
    ade: float | None,
    name: str = "lock.yaml",
) -> Path:
    """Write a temporary constraint-weights lock YAML file for Stage 3 and Stage 4.

    Args:
        tmp_path: Temporary directory for the lock file.
        eq: Stage-4 equality weight or None.
        ineq: Stage-4 inequality weight or None.
        ade: Stage-4 ADE weight or None.
        name: Filename to create under ``tmp_path``.

    Returns:
        Path to the written lock YAML file.
    """
    path = tmp_path / name
    path.write_text(yaml.safe_dump({
        "schema_version": 1,
        "per_stage": {
            "stage3": {"equality_weight": 100.0, "inequality_weight": 0.1, "deviation_weight": 1.0},
            "stage4": {"equality_weight": eq, "inequality_weight": ineq, "ade_weight": ade},
        },
    }), encoding="utf-8")
    return path


def test_load_stage4_grid_reads_ade_axis(tmp_path: Path) -> None:
    """Verify that load_stage4_grid parses the ADE axis and selection settings."""
    grid = weight_sweep.load_stage4_grid(_write_stage4_grid(tmp_path))
    assert grid["ade_grid"] == [0.1, 1.0, 10.0, 100.0]
    assert grid["proxy_epochs"] == 3
    assert grid["batch_size"] == 32
    assert grid["selection"]["feasibility_factor"] == 2.0


def test_load_stage4_grid_rejects_empty_axis(tmp_path: Path) -> None:
    """Verify that load_stage4_grid rejects an empty ade_grid list."""
    path = _write_stage4_grid(tmp_path, ade_grid=[])
    with pytest.raises(ValueError, match="non-empty"):
        weight_sweep.load_stage4_grid(path)


def test_shipped_stage4_grid_loads() -> None:
    """Verify that the repository's shipped stage4_weight_grid.yaml loads cleanly."""
    grid = weight_sweep.load_stage4_grid(REPO_ROOT / "configs/calibration/stage4_weight_grid.yaml")
    assert len(grid["ade_grid"]) == 4


def test_enumerate_stage4_cells_pins_eq_ineq_from_tmp_lock(tmp_path: Path) -> None:
    """Verify that enumerate_stage4_cells combines ade_grid with locked eq/ineq weights."""
    lock_path = _write_lock(tmp_path, eq=100.0, ineq=0.1, ade=None)
    eq_ineq = weight_sweep.read_locked_weights(
        lock_path, stage="stage4", keys=("equality_weight", "inequality_weight")
    )
    grid = weight_sweep.load_stage4_grid(_write_stage4_grid(tmp_path))
    cells = weight_sweep.enumerate_stage4_cells(grid, eq_ineq)
    assert [c["index"] for c in cells] == [0, 1, 2, 3]
    assert [c["ade_weight"] for c in cells] == [0.1, 1.0, 10.0, 100.0]
    assert all(c["equality_weight"] == 100.0 and c["inequality_weight"] == 0.1 for c in cells)


# ---------------------------------------------------------------------------
# Stage-4 lock readers + null gate
# ---------------------------------------------------------------------------

def test_missing_locked_weight_keys_stage4_full_tuple(tmp_path: Path) -> None:
    """Verify missing_locked_weight_keys and read_locked_weights for absent, partial, and locked files."""
    missing_file = tmp_path / "absent.yaml"
    assert weight_sweep.missing_locked_weight_keys(missing_file, stage="stage4") == [
        "equality_weight", "inequality_weight", "ade_weight",
    ]

    partial = _write_lock(tmp_path, eq=100.0, ineq=0.1, ade=None, name="partial.yaml")
    assert weight_sweep.missing_locked_weight_keys(partial, stage="stage4") == ["ade_weight"]
    assert weight_sweep.read_locked_weights(partial, stage="stage4") is None

    locked = _write_lock(tmp_path, eq=100.0, ineq=0.1, ade=1.0, name="locked.yaml")
    assert weight_sweep.missing_locked_weight_keys(locked, stage="stage4") == []
    assert weight_sweep.read_locked_weights(locked, stage="stage4") == {
        "equality_weight": 100.0, "inequality_weight": 0.1, "ade_weight": 1.0,
    }


def test_missing_locked_weight_keys_stage4_eq_ineq_subset_ignores_ade_weight(
    tmp_path: Path,
) -> None:
    """Verify that subset lock reading ignores a null ade_weight when eq/ineq are set."""
    # The sweep driver's own gate: eq/ineq must be locked, ade_weight is allowed to
    # still be null (that is the value this sweep is determining).
    partial = _write_lock(tmp_path, eq=100.0, ineq=0.1, ade=None)
    subset = ("equality_weight", "inequality_weight")
    assert weight_sweep.missing_locked_weight_keys(partial, stage="stage4", keys=subset) == []
    assert weight_sweep.read_locked_weights(partial, stage="stage4", keys=subset) == {
        "equality_weight": 100.0, "inequality_weight": 0.1,
    }


def test_missing_locked_weight_keys_stage4_eq_ineq_subset_still_gates_on_eq(
    tmp_path: Path,
) -> None:
    """Verify that subset lock reading still flags a null equality_weight."""
    partial = _write_lock(tmp_path, eq=None, ineq=0.1, ade=None)
    subset = ("equality_weight", "inequality_weight")
    assert weight_sweep.missing_locked_weight_keys(partial, stage="stage4", keys=subset) == [
        "equality_weight"
    ]
    assert weight_sweep.read_locked_weights(partial, stage="stage4", keys=subset) is None


def test_stage3_lock_reader_default_is_unchanged_by_stage_registry(tmp_path: Path) -> None:
    """Verify that missing_locked_weight_keys defaults to the Stage 3 key set."""
    missing_file = tmp_path / "absent.yaml"
    assert weight_sweep.missing_locked_weight_keys(missing_file) == list(weight_sweep.LOCK_KEYS)
    assert weight_sweep.STAGE_LOCK_KEYS["stage3"] == weight_sweep.LOCK_KEYS


def test_unknown_stage_raises() -> None:
    """Verify that an unregistered stage name raises ValueError."""
    with pytest.raises(ValueError, match="no lock keys registered"):
        weight_sweep.missing_locked_weight_keys(
            REPO_ROOT / "configs/calibration/constraint_weights.yaml", stage="stage99"
        )


def test_shipped_lock_schema_has_stage4_block() -> None:
    """Post-lock reality (2026-07-24, operator commit 3c37726 locked ade_weight from the
    ADE-weight sweep winner): per_stage.stage4 now has all three keys filled, not just
    equality/inequality with a null ade_weight. ade_weight is asserted as "a positive
    float" rather than pinned to the current 100.0 value so a future deliberate re-lock
    (a different sweep winner) does not spuriously break this schema test -- only the
    schema (all keys present, numeric, positive) is this test's concern."""
    raw = yaml.safe_load(
        (REPO_ROOT / "configs/calibration/constraint_weights.yaml").read_text(encoding="utf-8")
    )
    stage4 = raw["per_stage"]["stage4"]
    assert set(weight_sweep.STAGE_LOCK_KEYS["stage4"]) <= set(stage4.keys())
    assert isinstance(stage4["equality_weight"], float) and stage4["equality_weight"] == 100.0
    assert isinstance(stage4["inequality_weight"], float) and stage4["inequality_weight"] == 0.1
    assert isinstance(stage4["ade_weight"], float) and stage4["ade_weight"] > 0.0


# ---------------------------------------------------------------------------
# Epsilon-constraint selection on the stage-4 metric (final_ade_xy) + fallback
# ---------------------------------------------------------------------------

def _stage4_cell(
    index: int,
    eq: float,
    ineq: float,
    final_ade_xy: float | None = None,
) -> dict[str, Any]:
    """Construct a synthetic Stage 4 weight-sweep cell record for winner selection.

    Args:
        index: Cell index in the sweep grid.
        eq: Validation equality constraint metric.
        ineq: Validation inequality constraint metric.
        final_ade_xy: Optional validation ``final_ade_xy`` metric.

    Returns:
        Cell dictionary matching ``weight_sweep.select_winner`` expectations.
    """
    metrics = {"equality": eq, "inequality": ineq}
    if final_ade_xy is not None:
        metrics["final_ade_xy"] = final_ade_xy
    return {
        "index": index,
        "ade_weight": 1.0,
        "equality_weight": 100.0,
        "inequality_weight": 0.1,
        "val_metrics": metrics,
    }


STAGE4_SELECT_KW = {"feasibility_factor": 2.0, "abs_floor_equality": 1e-6, "abs_floor_inequality": 1e-6}
STAGE4_FLOOR = {"equality": 1e-3, "inequality": 1e-4}


def test_stage4_selection_uses_final_ade_xy() -> None:
    """Verify that Stage 4 winner selection picks the lowest final_ade_xy among feasible cells."""
    cells = [
        _stage4_cell(0, eq=5e-2, ineq=1e-5, final_ade_xy=1.0),   # infeasible on equality
        _stage4_cell(1, eq=1.5e-3, ineq=1e-4, final_ade_xy=2.0),  # feasible
        _stage4_cell(2, eq=1e-3, ineq=2e-4, final_ade_xy=3.0),    # feasible, worse ade
    ]
    selection = weight_sweep.select_winner(
        cells, STAGE4_FLOOR, **STAGE4_SELECT_KW,
        metric=weight_sweep.STAGE4_SELECTION_METRIC, fallback=weight_sweep.STAGE4_FALLBACK_METRIC,
    )
    assert selection["selection_metric"] == "final_ade_xy"
    assert selection["fallback_metric"] == "equality"
    assert selection["feasible_indices"] == [1, 2]
    assert selection["winner"]["index"] == 1


def test_stage4_selection_falls_back_to_equality_when_final_ade_xy_missing() -> None:
    """Verify that Stage 4 selection falls back to equality when final_ade_xy is absent."""
    cells = [
        _stage4_cell(0, eq=1e-3, ineq=1e-4, final_ade_xy=None),
        _stage4_cell(1, eq=5e-4, ineq=1e-4, final_ade_xy=None),
    ]
    selection = weight_sweep.select_winner(
        cells, STAGE4_FLOOR, **STAGE4_SELECT_KW,
        metric=weight_sweep.STAGE4_SELECTION_METRIC, fallback=weight_sweep.STAGE4_FALLBACK_METRIC,
    )
    # both feasible; winner is min equality (the fallback) since final_ade_xy is absent
    assert selection["winner"]["index"] == 1


def test_select_winner_default_metric_is_still_stage3_smoothed_ade_xy() -> None:
    """Verify that select_winner defaults remain Stage 3's smoothed_ade_xy and deviation."""
    # select_winner's defaults must remain stage-3's, unaffected by the stage-4 params.
    cells = [{"index": 0, "val_metrics": {"equality": 1e-3, "inequality": 1e-4, "smoothed_ade_xy": 1.0}}]
    selection = weight_sweep.select_winner(cells, STAGE4_FLOOR, **STAGE4_SELECT_KW)
    assert selection["selection_metric"] == "smoothed_ade_xy"
    assert selection["fallback_metric"] == "deviation"


# ---------------------------------------------------------------------------
# Driver gate helpers (tmp dirs; no subprocess / GPU work)
# ---------------------------------------------------------------------------

def test_missing_stage4_eq_ineq_gate(tmp_path: Path) -> None:
    """Verify driver._missing_stage4_eq_ineq reports missing eq/ineq lock keys."""
    locked = _write_lock(tmp_path, eq=100.0, ineq=0.1, ade=None)
    assert driver._missing_stage4_eq_ineq(locked) == []

    partial = _write_lock(tmp_path, eq=None, ineq=0.1, ade=None, name="partial.yaml")
    assert driver._missing_stage4_eq_ineq(partial) == ["equality_weight"]

    missing_file = tmp_path / "absent.yaml"
    assert driver._missing_stage4_eq_ineq(missing_file) == ["equality_weight", "inequality_weight"]


def test_read_stage4_eq_ineq_returns_values(tmp_path: Path) -> None:
    """Verify driver._read_stage4_eq_ineq returns locked equality and inequality weights."""
    locked = _write_lock(tmp_path, eq=100.0, ineq=0.1, ade=None)
    assert driver._read_stage4_eq_ineq(locked) == {"equality_weight": 100.0, "inequality_weight": 0.1}


def test_is_trained_checkpoint_gate_reused_from_m3_driver(tmp_path: Path) -> None:
    """Verify driver._is_trained_checkpoint validates checkpoint existence and epoch key."""
    missing = tmp_path / "nope.pt"
    assert driver._is_trained_checkpoint(missing) is False

    untrained = tmp_path / "untrained.pt"
    torch.save({"model_state_dict": {}}, untrained)
    assert driver._is_trained_checkpoint(untrained) is False

    trained = tmp_path / "trained.pt"
    torch.save({"model_state_dict": {}, "epoch": 3}, trained)
    assert driver._is_trained_checkpoint(trained) is True


def test_missing_budget_knobs_gate_reused_from_m3_driver() -> None:
    """Verify that the repository's saturation budgets satisfy driver._missing_budget_knobs."""
    # Real repo saturation_budgets.yaml has both cascade sub-budget knobs locked
    # (see planning context: m2_hidden_dim=24, m3_hidden_dim=48).
    assert driver._missing_budget_knobs() == []


def test_build_cell_config_sets_all_three_prefixes_to_same_checkpoint_and_seed_7() -> None:
    """Verify _build_cell_config wires shared init_modules, weights, and seed without mutating base."""
    base = {
        "model_name": "module123_stage3", "stage": "stage4", "seed": 0,
        "constraint_loss": {"equality_weight": 1.0, "inequality_weight": 1.0, "v_max": 30.0},
        "init_modules": {"module1": "should-be-overridden.pt"},
    }
    cell = {"index": 0, "ade_weight": 10.0, "equality_weight": 100.0, "inequality_weight": 0.1}
    grid = {"batch_size": 32, "proxy_epochs": 7}
    cfg = driver._build_cell_config(
        base, cell, grid, graph_type="geometric_static", stage3_checkpoint="artifacts/x/checkpoint.pt"
    )
    assert cfg["seed"] == 7
    assert cfg["use_saturation_budget"] is True
    assert cfg["graph"] == {"type": "geometric_static"}
    assert cfg["init_modules"] == {
        "module1": "artifacts/x/checkpoint.pt",
        "module2": "artifacts/x/checkpoint.pt",
        "module3": "artifacts/x/checkpoint.pt",
    }
    assert cfg["sweep"] == {"enabled": False}
    assert cfg["batch_size"] == 32
    assert cfg["weight_sweep"] == {"proxy_epochs": 7}
    assert cfg["constraint_loss"]["equality_weight"] == 100.0
    assert cfg["constraint_loss"]["inequality_weight"] == 0.1
    assert cfg["constraint_loss"]["ade_weight"] == 10.0
    assert cfg["constraint_loss"]["v_max"] == 30.0  # non-weight keys preserved

    # Base config must not be mutated (independent deep copy).
    assert base["init_modules"] == {"module1": "should-be-overridden.pt"}
    assert base["constraint_loss"] == {"equality_weight": 1.0, "inequality_weight": 1.0, "v_max": 30.0}


def test_build_cell_config_independent_across_cells() -> None:
    """Verify that configs built for distinct cells do not share mutable sub-dictionaries."""
    base = {"constraint_loss": {"equality_weight": 1.0, "inequality_weight": 1.0}}
    grid = {"batch_size": 32, "proxy_epochs": 7}
    cell_a = {"index": 0, "ade_weight": 1.0, "equality_weight": 100.0, "inequality_weight": 0.1}
    cell_b = {"index": 1, "ade_weight": 10.0, "equality_weight": 100.0, "inequality_weight": 0.1}
    cfg_a = driver._build_cell_config(base, cell_a, grid, graph_type="geometric_static",
                                      stage3_checkpoint="ckpt.pt")
    cfg_b = driver._build_cell_config(base, cell_b, grid, graph_type="geometric_static",
                                      stage3_checkpoint="ckpt.pt")
    cfg_a["constraint_loss"]["ade_weight"] = 999.0
    cfg_a["init_modules"]["module1"] = "mutated.pt"
    assert cfg_b["constraint_loss"]["ade_weight"] == 10.0
    assert cfg_b["init_modules"]["module1"] == "ckpt.pt"
