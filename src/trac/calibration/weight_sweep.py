# TRAC: Module 3 constraint-weight sweep: grid enumeration, GT-floor calibration, selection.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Module 3 constraint-weight sweep: grid enumeration, GT-floor calibration, selection.

Methodology (epsilon-constraint selection). The stage-3 objective mixes three terms
whose weighted ``total`` is NOT comparable across cells that optimise different
weightings, so selection never reads it. Instead, the equality and inequality
residuals have a measurable noise floor on the ground-truth trajectories themselves
(discretisation plus tracking noise at 25 Hz), computed once per split by
``ConstraintFloorAccumulator``. A cell is feasibility-passing when its held-out val
residuals land within ``feasibility_factor`` of that floor (with an absolute floor
guarding a near-zero GT floor), and among passing cells the winner is the one with
the best weight-independent accuracy metric (val ``smoothed_ade_xy``, falling back
to ``deviation``). ``deviation_weight`` is the fixed anchor (only ratios matter);
the grid sweeps ``equality_weight`` x ``inequality_weight``.

Consumed by ``scripts/sweep_m3_weights.py`` (driver) and the Module 3 dispatcher
gate. Like ``hp_sweep``, this module must NOT import ``scripts.train``.

Stage 4 (the joint full-cascade fine-tune) reuses the same lock-reading and
epsilon-constraint-selection machinery with two differences: its grid sweeps
``ade_weight`` alone (equality/inequality are inherited unchanged from the stage-3
lock, see ``per_stage.stage4`` in ``configs/calibration/constraint_weights.yaml``),
and its weight-independent selection metric is the final-output ``final_ade_xy``
(falling back to ``equality``) rather than stage 3's ``smoothed_ade_xy`` /
``deviation``, since stage 4 has no deviation term. ``load_stage4_grid`` /
``enumerate_stage4_cells`` are the stage-4 analogues of ``load_grid`` /
``enumerate_cells``; ``read_locked_weights`` / ``missing_locked_weight_keys`` accept
``stage="stage4"`` (and an optional ``keys`` override so a caller can gate on just
the eq/ineq subset while ``ade_weight`` is still being swept). Consumed by
``scripts/sweep_stage4_weights.py``.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import torch
import yaml

from trac.losses.physics_regularization import (
    boundary_exclusion_mask,
    equality_constraint_loss,
    inequality_constraint_loss,
)

DEFAULT_GRID_PATH = "configs/calibration/m3_weight_grid.yaml"
DEFAULT_STAGE4_GRID_PATH = "configs/calibration/stage4_weight_grid.yaml"
DEFAULT_LOCK_PATH = "configs/calibration/constraint_weights.yaml"
LOCK_KEYS = ("equality_weight", "inequality_weight", "deviation_weight")
STAGE_LOCK_KEYS: dict[str, tuple[str, ...]] = {
    "stage3": LOCK_KEYS,
    "stage4": ("equality_weight", "inequality_weight", "ade_weight"),
}
SELECTION_METRIC = "smoothed_ade_xy"
FALLBACK_METRIC = "deviation"
STAGE4_SELECTION_METRIC = "final_ade_xy"
STAGE4_FALLBACK_METRIC = "equality"


def _lock_keys_for_stage(stage: str) -> tuple[str, ...]:
    """Return the tuple of locked weight keys expected for ``stage``.

    Args:
        stage: Stage name registered in ``STAGE_LOCK_KEYS`` (e.g. ``"stage3"`` or ``"stage4"``).

    Returns:
        Tuple of required constraint-weight key names for ``stage``.
    """
    try:
        return STAGE_LOCK_KEYS[stage]
    except KeyError as exc:
        raise ValueError(
            f"no lock keys registered for stage={stage!r}; known stages: "
            f"{sorted(STAGE_LOCK_KEYS)}"
        ) from exc


def load_grid(path: str | Path = DEFAULT_GRID_PATH) -> dict[str, Any]:
    """Load and validate the weight-sweep grid config.

    Args:
        path: Path to the stage-3 weight-grid YAML file.

    Returns:
        Validated grid configuration dictionary with equality/inequality axes,
        batch/epoch settings, and selection thresholds.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    equality_grid = [float(v) for v in (raw.get("equality_grid") or [])]
    inequality_grid = [float(v) for v in (raw.get("inequality_grid") or [])]
    if not equality_grid or not inequality_grid:
        raise ValueError(f"weight grid {path} needs non-empty equality_grid and inequality_grid")
    selection = raw.get("selection") or {}
    return {
        "deviation_weight": float(raw.get("deviation_weight", 1.0)),
        "equality_grid": equality_grid,
        "inequality_grid": inequality_grid,
        "proxy_epochs": int(raw.get("proxy_epochs", 10)),
        "batch_size": int(raw.get("batch_size", 32)),
        "selection": {
            "feasibility_factor": float(selection.get("feasibility_factor", 2.0)),
            "abs_floor_equality": float(selection.get("abs_floor_equality", 1e-6)),
            "abs_floor_inequality": float(selection.get("abs_floor_inequality", 1e-6)),
        },
    }


def enumerate_cells(grid: dict[str, Any]) -> list[dict[str, Any]]:
    """Enumerate the (equality x inequality) grid, deviation pinned, equality-major order.

    Args:
        grid: Validated stage-3 grid dictionary returned by ``load_grid``.

    Returns:
        List of indexed sweep cell dictionaries containing ``equality_weight``,
        ``inequality_weight``, and ``deviation_weight``.
    """
    cells: list[dict[str, Any]] = []
    for index, (w_eq, w_ineq) in enumerate(
        itertools.product(grid["equality_grid"], grid["inequality_grid"])
    ):
        cells.append(
            {
                "index": index,
                "equality_weight": float(w_eq),
                "inequality_weight": float(w_ineq),
                "deviation_weight": float(grid["deviation_weight"]),
            }
        )
    return cells


def load_stage4_grid(path: str | Path = DEFAULT_STAGE4_GRID_PATH) -> dict[str, Any]:
    """Load and validate the stage-4 ADE-weight sweep grid config.

    Unlike ``load_grid`` (stage 3's equality x inequality grid), stage 4 sweeps a
    single ``ade_grid`` axis; equality/inequality are inherited from the stage-3 lock
    and are deliberately absent from this file (the driver reads them off
    ``per_stage.stage4``, keeping the fixed values single-sourced).

    Args:
        path: Path to the stage-4 weight-grid YAML file.

    Returns:
        Validated stage-4 grid configuration dictionary.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    ade_grid = [float(v) for v in (raw.get("ade_grid") or [])]
    if not ade_grid:
        raise ValueError(f"stage-4 weight grid {path} needs a non-empty ade_grid")
    selection = raw.get("selection") or {}
    return {
        "ade_grid": ade_grid,
        "proxy_epochs": int(raw.get("proxy_epochs", 10)),
        "batch_size": int(raw.get("batch_size", 32)),
        "selection": {
            "feasibility_factor": float(selection.get("feasibility_factor", 2.0)),
            "abs_floor_equality": float(selection.get("abs_floor_equality", 1e-6)),
            "abs_floor_inequality": float(selection.get("abs_floor_inequality", 1e-6)),
        },
    }


def enumerate_stage4_cells(
    grid: dict[str, Any], locked_eq_ineq: dict[str, float]
) -> list[dict[str, Any]]:
    """Enumerate the ``ade_grid``, with equality/inequality pinned from the lock.

    ``locked_eq_ineq`` must carry ``equality_weight`` and ``inequality_weight`` (the
    driver reads these from ``per_stage.stage4`` before calling this, since the gate
    requires them non-null while ``ade_weight`` is still unswept).

    Args:
        grid: Validated stage-4 grid dictionary returned by ``load_stage4_grid``.
        locked_eq_ineq: Mapping providing locked ``equality_weight`` and ``inequality_weight``.

    Returns:
        List of indexed stage-4 sweep cell dictionaries.
    """
    cells: list[dict[str, Any]] = []
    for index, ade_weight in enumerate(grid["ade_grid"]):
        cells.append(
            {
                "index": index,
                "ade_weight": float(ade_weight),
                "equality_weight": float(locked_eq_ineq["equality_weight"]),
                "inequality_weight": float(locked_eq_ineq["inequality_weight"]),
            }
        )
    return cells


class ConstraintFloorAccumulator:
    """Split-level mean of the GT constraint residuals via count-weighted batch means.

    ``equality_constraint_loss`` / ``inequality_constraint_loss`` return per-batch
    MEANS over valid pairs / valid steps, so cross-batch aggregation re-weights each
    batch mean by its own denominator (recomputed here with the same boundary
    exclusion) to recover the exact split-level mean regardless of batching.
    """

    def __init__(self, *, k_boundary_exclusion: int, dt: float = 0.04,
                 bounds: dict[str, float] | None = None) -> None:
        """Initialise running sums for split-level constraint floor estimation.

        Args:
            k_boundary_exclusion: Number of boundary steps excluded at each end.
            dt: Default time step duration in seconds.
            bounds: Optional kinematic inequality bound overrides.
        """
        self.k = int(k_boundary_exclusion)
        self.dt = float(dt)
        self.bounds = dict(bounds or {})
        self._eq_sum = 0.0
        self._eq_count = 0.0
        self._ineq_sum = 0.0
        self._ineq_count = 0.0
        self._num_sequences = 0

    def update(self, state: torch.Tensor, mask: torch.Tensor, *, dt: float | None = None) -> None:
        """Accumulate weighted equality and inequality residuals for one batch.

        Args:
            state: Derived 4D state tensor of shape ``[B, T, 4]``.
            mask: Boolean validity mask of shape ``[B, T]``.
            dt: Optional per-batch time step override in seconds.
        """
        dt_val = self.dt if dt is None else float(dt)
        equality = equality_constraint_loss(
            state, mask=mask, dt=dt_val, k_boundary_exclusion=self.k
        )
        inequality = inequality_constraint_loss(
            state, mask=mask, dt=dt_val, k_boundary_exclusion=self.k, **self.bounds
        )
        trimmed = boundary_exclusion_mask(mask, k_boundary_exclusion=self.k)
        pairs = float((trimmed[:, 1:] & trimmed[:, :-1]).sum().item())
        steps = float(trimmed.sum().item())
        self._eq_sum += float(equality.detach().cpu()) * pairs
        self._eq_count += pairs
        self._ineq_sum += float(inequality.detach().cpu()) * steps
        self._ineq_count += steps
        self._num_sequences += int(state.shape[0])

    def result(self) -> dict[str, Any]:
        """Compute exact split-level mean constraint residuals and counts.

        Returns:
            Dictionary with ``equality``, ``inequality``, ``num_sequences``,
            ``num_pairs``, and ``num_steps``.
        """
        return {
            "equality": self._eq_sum / max(self._eq_count, 1.0),
            "inequality": self._ineq_sum / max(self._ineq_count, 1.0),
            "num_sequences": self._num_sequences,
            "num_pairs": int(self._eq_count),
            "num_steps": int(self._ineq_count),
        }


def feasibility_thresholds(
    floor: dict[str, Any],
    *,
    feasibility_factor: float,
    abs_floor_equality: float,
    abs_floor_inequality: float,
) -> dict[str, float]:
    """Compute per-metric pass thresholds from the GT floor and absolute guards.

    Args:
        floor: Ground-truth residual floor dict containing ``equality`` and ``inequality``.
        feasibility_factor: Multiplicative tolerance applied to the GT floor.
        abs_floor_equality: Minimum allowed equality pass threshold.
        abs_floor_inequality: Minimum allowed inequality pass threshold.

    Returns:
        Dictionary with ``equality`` and ``inequality`` threshold floats.
    """
    return {
        "equality": max(feasibility_factor * float(floor["equality"]), abs_floor_equality),
        "inequality": max(feasibility_factor * float(floor["inequality"]), abs_floor_inequality),
    }


def _cell_metric(
    cell: dict[str, Any], *, metric: str = SELECTION_METRIC, fallback: str = FALLBACK_METRIC
) -> float:
    """Extract the finite selection metric (or fallback) from an evaluated cell.

    Args:
        cell: Evaluated sweep cell dictionary containing ``val_metrics``.
        metric: Primary validation metric key.
        fallback: Fallback validation metric key when ``metric`` is missing or non-finite.

    Returns:
        Finite metric value, or ``inf`` if neither key is finite.
    """
    metrics = cell.get("val_metrics") or {}
    for key in (metric, fallback):
        value = metrics.get(key)
        if value is not None and math.isfinite(float(value)):
            return float(value)
    return float("inf")


def _cell_usable(
    cell: dict[str, Any], *, metric: str = SELECTION_METRIC, fallback: str = FALLBACK_METRIC
) -> bool:
    """Check whether a cell has finite constraint residuals and selection metric.

    Args:
        cell: Evaluated sweep cell dictionary containing ``val_metrics``.
        metric: Primary validation metric key.
        fallback: Fallback validation metric key.

    Returns:
        ``True`` if equality, inequality, and the selection metric are all finite.
    """
    metrics = cell.get("val_metrics") or {}
    for key in ("equality", "inequality"):
        value = metrics.get(key)
        if value is None or not math.isfinite(float(value)):
            return False
    return math.isfinite(_cell_metric(cell, metric=metric, fallback=fallback))


def select_winner(
    cells: list[dict[str, Any]],
    floor: dict[str, Any],
    *,
    feasibility_factor: float,
    abs_floor_equality: float,
    abs_floor_inequality: float,
    metric: str = SELECTION_METRIC,
    fallback: str = FALLBACK_METRIC,
) -> dict[str, Any]:
    """Apply the epsilon-constraint rule and return the selection block for the report.

    Feasible = usable cells whose val equality AND inequality are within the
    thresholds. Winner = min ``metric`` (fallback ``fallback``) among the feasible;
    ``None`` when nothing passes (the report then shows the Pareto data so the
    operator can relax the factor or extend the grid deliberately). Defaults are
    stage 3's ``smoothed_ade_xy`` / ``deviation``; the stage-4 driver passes
    ``metric=STAGE4_SELECTION_METRIC, fallback=STAGE4_FALLBACK_METRIC``
    (``final_ade_xy`` / ``equality``, since stage 4 has no deviation term).

    Args:
        cells: Evaluated sweep cell dictionaries.
        floor: Ground-truth constraint floor dictionary.
        feasibility_factor: Multiplicative tolerance applied to the GT floor.
        abs_floor_equality: Minimum equality pass threshold.
        abs_floor_inequality: Minimum inequality pass threshold.
        metric: Primary accuracy metric minimised among feasible cells.
        fallback: Fallback metric used when ``metric`` is unavailable.

    Returns:
        Selection summary dictionary including thresholds, feasible indices, and ``winner``.
    """
    thresholds = feasibility_thresholds(
        floor,
        feasibility_factor=feasibility_factor,
        abs_floor_equality=abs_floor_equality,
        abs_floor_inequality=abs_floor_inequality,
    )
    usable = [c for c in cells if _cell_usable(c, metric=metric, fallback=fallback)]
    feasible = [
        c
        for c in usable
        if float(c["val_metrics"]["equality"]) <= thresholds["equality"]
        and float(c["val_metrics"]["inequality"]) <= thresholds["inequality"]
    ]
    winner = (
        min(feasible, key=lambda c: _cell_metric(c, metric=metric, fallback=fallback))
        if feasible
        else None
    )
    return {
        "thresholds": thresholds,
        "feasibility_factor": feasibility_factor,
        "selection_metric": metric,
        "fallback_metric": fallback,
        "num_cells": len(cells),
        "num_usable": len(usable),
        "feasible_indices": sorted(int(c["index"]) for c in feasible),
        "winner": winner,
    }


def read_locked_weights(
    path: str | Path = DEFAULT_LOCK_PATH,
    *,
    stage: str = "stage3",
    keys: tuple[str, ...] | None = None,
) -> dict[str, float] | None:
    """Return the locked weights dict, or None while any key is null/missing.

    ``keys`` defaults to the full lock-key tuple for ``stage`` (``LOCK_KEYS`` for
    stage 3, equality/inequality/ade_weight for stage 4). Pass an explicit subset
    (e.g. ``("equality_weight", "inequality_weight")``) to read/gate on only part of
    a stage's lock, as the stage-4 weight-sweep driver does while ``ade_weight`` is
    still unswept.

    Args:
        path: Path to ``constraint_weights.yaml``.
        stage: Training stage name under ``per_stage``.
        keys: Optional subset of weight keys to require and read.

    Returns:
        Mapping of locked weight names to floats, or ``None`` if any required key is unset.
    """
    keys = keys if keys is not None else _lock_keys_for_stage(stage)
    if missing_locked_weight_keys(path, stage=stage, keys=keys):
        return None
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    weights = (raw.get("per_stage") or {}).get(stage) or {}
    return {key: float(weights[key]) for key in keys}


def missing_locked_weight_keys(
    path: str | Path = DEFAULT_LOCK_PATH,
    *,
    stage: str = "stage3",
    keys: tuple[str, ...] | None = None,
) -> list[str]:
    """List lock keys still null/missing (empty list means fully locked).

    See ``read_locked_weights`` for the ``keys`` override.

    Args:
        path: Path to ``constraint_weights.yaml``.
        stage: Training stage name under ``per_stage``.
        keys: Optional subset of weight keys to check.

    Returns:
        List of required key names that are missing or ``None``.
    """
    keys = keys if keys is not None else _lock_keys_for_stage(stage)
    lock_path = Path(path)
    if not lock_path.exists():
        return list(keys)
    raw = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    weights = (raw.get("per_stage") or {}).get(stage) or {}
    return [key for key in keys if weights.get(key) is None]
