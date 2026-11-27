# TRAC: Unit tests for smoke pipeline.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

REPO = Path(__file__).parent.parent


def test_smoke_flag_in_argparse() -> None:
    """Verify that train.py CLI parser recognises the --smoke flag."""
    import sys as _sys

    old = _sys.argv
    _sys.argv = ["train.py", "--smoke", "some_config.yaml"]
    try:
        from scripts.train import parse_args as _parse

        args = _parse()
        assert args.smoke is True
    finally:
        _sys.argv = old


# ---------------------------------------------------------------------------
# First-seed lr+batch sweep gating (slice 3b). The sweep must stay INERT for the
# smoke path, deterministic baselines, and any config without a `sweep` block.
# ---------------------------------------------------------------------------

def test_sweep_enabled_gating() -> None:
    """Verify that _sweep_enabled activates only for opted-in parametric models."""
    from scripts import train

    # No `sweep` block -> inert (existing configs, smoke, and current tests unaffected).
    assert train._sweep_enabled({}, "module1_stage1") is False
    # Block present -> default true for a parametric model (opt-in by adding the block).
    assert train._sweep_enabled({"sweep": {}}, "module1_stage1") is True
    assert train._sweep_enabled({"sweep": {"enabled": False}}, "module1_stage1") is False
    # Smoke path is forced false even with a block present.
    assert train._sweep_enabled({"sweep": {}, "_smoke": True}, "module1_stage1") is False
    # Deterministic baselines never sweep.
    assert train._sweep_enabled({"sweep": {}}, "minimum_jerk") is False
    assert train._sweep_enabled({"sweep": {}}, "kalman") is False
    assert train._sweep_enabled({"sweep": {}}, "prior_only") is False


def test_sweep_action_matrix() -> None:
    """Verify all branches of the _sweep_action decision table."""
    from scripts import train

    cfg = {"sweep": {}}
    assert train._sweep_action(cfg, "module1_stage1", is_first_seed=True, has_valid_entry=False) == "fire"
    assert train._sweep_action(cfg, "module1_stage1", is_first_seed=False, has_valid_entry=True) == "inherit"
    assert train._sweep_action(cfg, "module1_stage1", is_first_seed=True, has_valid_entry=True) == "inherit"
    assert train._sweep_action(cfg, "module1_stage1", is_first_seed=False, has_valid_entry=False) == "block"
    # No block -> skip (never blocks an existing-config run).
    assert train._sweep_action({}, "module1_stage1", is_first_seed=False, has_valid_entry=False) == "skip"
    # Smoke and deterministic -> skip.
    assert train._sweep_action({"sweep": {}, "_smoke": True}, "module1_stage1", is_first_seed=True, has_valid_entry=False) == "skip"
    assert train._sweep_action({"sweep": {}}, "minimum_jerk", is_first_seed=True, has_valid_entry=False) == "skip"


def test_h9_capacity_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that _capacity_guard_violated rejects empty saturation budgets."""
    from scripts import train

    # use_saturation_budget set but budget resolves empty -> REFUSE (H9).
    monkeypatch.setattr(train, "_resolve_capacity_config", lambda c: {})
    assert train._capacity_guard_violated({"use_saturation_budget": True}) is True
    # Filled budget -> no violation.
    monkeypatch.setattr(train, "_resolve_capacity_config", lambda c: {"hidden_dim": 48})
    assert train._capacity_guard_violated({"use_saturation_budget": True}) is False
    # No flag -> never violated.
    assert train._capacity_guard_violated({}) is False


def test_normal_path_without_sweep_block_returns_none() -> None:
    """Verify that _maybe_resolve_sweep returns None when no sweep block is configured."""
    import torch

    from scripts import train

    cfg = {"model_name": "module1_stage1", "stage": "stage1", "seed": 0}  # no `sweep` block
    plan = train.make_training_plan(cfg)
    assert train._maybe_resolve_sweep(plan, cfg, "artifacts/", torch.device("cpu"), Path("/tmp/x")) is None


def test_h3_blocks_non_first_seed_without_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a non-first seed exits when no valid swept_hyperparams entry exists."""
    import torch

    from trac.calibration import hp_sweep
    from trac.data import entry_exit_dataset
    from scripts import train

    monkeypatch.setattr(entry_exit_dataset, "resolve_artifact_root", lambda dr: ("src", "ts", "cp"))
    monkeypatch.setattr(hp_sweep, "data_fingerprint", lambda *a, **k: "fp")
    monkeypatch.setattr(hp_sweep, "load_entry", lambda *a, **k: None)

    cfg = {"model_name": "module1_stage1", "stage": "stage1", "seed": 1, "sweep": {"enabled": True}}
    plan = train.make_training_plan(cfg)
    with pytest.raises(SystemExit, match=r"no valid swept_hyperparams\.yaml entry"):
        train._maybe_resolve_sweep(plan, cfg, "artifacts/", torch.device("cpu"), Path("/tmp/x"))


def test_sweep_first_seed_override_makes_that_seed_fire(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """sweep.first_seed lets the dispatcher align train.py's sweeping seed with SEEDS[0]
    (SEV2-b): seed 1 with first_seed=1 fires instead of blocking."""
    import torch

    from trac.calibration import hp_sweep
    from trac.data import entry_exit_dataset
    from scripts import train

    monkeypatch.setattr(entry_exit_dataset, "resolve_artifact_root", lambda dr: ("src", "ts", "cp"))
    monkeypatch.setattr(hp_sweep, "data_fingerprint", lambda *a, **k: "fp")
    monkeypatch.setattr(hp_sweep, "load_entry", lambda *a, **k: None)

    class _Selected:
        lr = 1e-3
        batch_size = 64
        proxy_epochs = 15

    monkeypatch.setattr(train, "_run_lr_batch_sweep", lambda *a, **k: _Selected())

    cfg = {"model_name": "module1_stage1", "stage": "stage1", "seed": 1,
           "sweep": {"enabled": True, "first_seed": 1}}
    plan = train.make_training_plan(cfg)
    provenance = train._maybe_resolve_sweep(plan, cfg, "artifacts/", torch.device("cpu"), tmp_path)
    assert provenance is not None and provenance["source"] == "swept"
    assert cfg["optimizer"]["lr"] == 1e-3
    assert cfg["batch_size"] == 64


def test_sweep_quarantines_trial_checkpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """H8: trial cells write under <seed_dir>/_sweep/cell_*/ only; the dispatcher
    skip sentinel <seed_dir>/checkpoint.pt is never written by a trial."""
    import torch

    from trac.calibration import hp_sweep
    from scripts import train

    monkeypatch.setattr(hp_sweep, "feasible_batches", lambda *a, **k: [32])
    monkeypatch.setattr(hp_sweep, "write_entry", lambda *a, **k: Path(a[0]) if a else None)
    monkeypatch.setattr(train, "build_model_from_config", lambda c: object())

    def stub_run_training(
        model: Any,
        plan: Any,
        config: dict[str, Any],
        data_root: Path | str,
        device: Any,
        output_dir: Path | str,
        *,
        num_epochs: int,
        smoke_batch_cap: int | None = None,
        provenance: Any = None,
    ) -> dict[str, Any]:
        """Write a stub checkpoint under output_dir and return dummy validation metrics.

        Args:
            model: Unused model instance.
            plan: Unused training plan.
            config: Unused training configuration.
            data_root: Unused dataset root path.
            device: Unused compute device.
            output_dir: Directory where the trial checkpoint is written.
            num_epochs: Number of epochs reported in the stub summary.
            smoke_batch_cap: Unused smoke batch limit.
            provenance: Sweep provenance (must be None for trial cells).

        Returns:
            Dictionary mimicking ``run_training`` output metrics.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "checkpoint.pt").write_text("stub")
        assert provenance is None, "trial cells must pass provenance=None"
        return {"best_val_metrics": {"ade_xy": 0.5}, "final_epoch": num_epochs,
                "best_ckpt_path": None, "stopped_early": False}

    monkeypatch.setattr(train, "run_training", stub_run_training)

    cfg = {
        "model_name": "module1_stage1", "stage": "stage1", "optimizer": {"lr": 1e-3},
        "sweep": {"enabled": True, "lr_grid": [1e-3], "batch_candidates": [32], "proxy_epochs": 3},
    }
    plan = train.make_training_plan(cfg)
    seed_dir = tmp_path / "seed_0"
    seed_dir.mkdir()

    selected = train._run_lr_batch_sweep(
        "module1_stage1", plan, cfg, "artifacts/", torch.device("cpu"), seed_dir, fingerprint="fp",
    )
    assert selected.lr == 1e-3 and selected.batch_size == 32
    # The dispatcher skip sentinel at the seed dir is NOT written by a trial cell.
    assert not (seed_dir / "checkpoint.pt").exists()
    # The trial checkpoint is quarantined under _sweep/cell_0/.
    assert (seed_dir / "_sweep" / "cell_0" / "checkpoint.pt").exists()


# --- sweep-only mode (Phase 4 dispatcher Phase S, decoupled 2026-06-07) ----------


def test_sweep_only_flag_in_argparse() -> None:
    """Verify that train.py CLI parser recognises the --sweep-only flag."""
    import sys as _sys

    old = _sys.argv
    _sys.argv = ["train.py", "--sweep-only", "some_config.yaml"]
    try:
        from scripts.train import parse_args as _parse

        args = _parse()
        assert args.sweep_only is True
    finally:
        _sys.argv = old


def _patch_sweep_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    entry: dict[str, Any] | None,
    fingerprint: str = "fp",
) -> list[str]:
    """Patch the artifact-root + hp_sweep lookups _run_sweep_only depends on, and
    return a list that records each _run_lr_batch_sweep invocation.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        entry: Committed hyperparameter entry returned by ``hp_sweep.load_entry``.
        fingerprint: Synthetic dataset fingerprint string.

    Returns:
        List populated with model names for each ``_run_lr_batch_sweep`` call.
    """
    from trac.calibration import hp_sweep
    from trac.data import entry_exit_dataset
    from scripts import train

    monkeypatch.setattr(entry_exit_dataset, "resolve_artifact_root", lambda dr: ("src", "ts", "cp"))
    monkeypatch.setattr(hp_sweep, "data_fingerprint", lambda *a, **k: fingerprint)
    monkeypatch.setattr(hp_sweep, "load_entry", lambda *a, **k: entry)

    fired: list[str] = []
    monkeypatch.setattr(train, "_run_lr_batch_sweep", lambda *a, **k: fired.append(a[0]) or object())
    return fired


def test_sweep_only_fires_on_first_seed_without_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """First seed + no committed entry -> runs the grid and returns True (commit happens)."""
    import torch

    from scripts import train

    fired = _patch_sweep_env(monkeypatch, entry=None)
    cfg = {"model_name": "module1_stage1", "stage": "stage1", "seed": 0,
           "sweep": {"enabled": True, "first_seed": 0}}
    plan = train.make_training_plan(cfg)
    ran = train._run_sweep_only(plan, cfg, "artifacts/", torch.device("cpu"), tmp_path)
    assert ran is True
    assert fired == ["module1_stage1"], "the sweep grid must run exactly once"


def test_sweep_only_noops_when_entry_already_valid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A valid committed entry -> fast no-op (no grid), so re-invoking the dispatcher is cheap."""
    import torch

    from scripts import train

    fired = _patch_sweep_env(
        monkeypatch,
        entry={"data_fingerprint": "fp", "lr": 1e-3, "batch_size": 64},
        fingerprint="fp",
    )
    cfg = {"model_name": "module1_stage1", "stage": "stage1", "seed": 0,
           "sweep": {"enabled": True, "first_seed": 0}}
    plan = train.make_training_plan(cfg)
    ran = train._run_sweep_only(plan, cfg, "artifacts/", torch.device("cpu"), tmp_path)
    assert ran is False
    assert fired == [], "a valid entry must skip the grid"


def test_sweep_only_noops_on_non_sweeping_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only the sweeping seed sweeps; a later seed with no entry no-ops (the committing
    seed owns the sweep), rather than firing a redundant grid."""
    import torch

    from scripts import train

    fired = _patch_sweep_env(monkeypatch, entry=None)
    cfg = {"model_name": "module1_stage1", "stage": "stage1", "seed": 1,
           "sweep": {"enabled": True, "first_seed": 0}}
    plan = train.make_training_plan(cfg)
    ran = train._run_sweep_only(plan, cfg, "artifacts/", torch.device("cpu"), tmp_path)
    assert ran is False
    assert fired == []


def test_sweep_only_noops_without_sweep_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No sweep block -> nothing to do (matches the inert-by-default sweep contract)."""
    import torch

    from scripts import train

    fired = _patch_sweep_env(monkeypatch, entry=None)
    cfg = {"model_name": "residual_mlp", "stage": "baseline", "seed": 0}
    plan = train.make_training_plan(cfg)
    ran = train._run_sweep_only(plan, cfg, "artifacts/", torch.device("cpu"), tmp_path)
    assert ran is False
    assert fired == []
