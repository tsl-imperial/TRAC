# TRAC: Tests for the Phase 4 wall-clock timing instrumentation and the wandb gate.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the Phase 4 wall-clock timing instrumentation and the wandb gate.

These exercise two additive changes to ``scripts/train.py`` (plan
``.omc/plans/phase4-unified-dispatcher.md`` Steps 1 and 2):

1. ``run_training`` writes ``train_timing.json`` ONLY for real (non-sweep-trial)
   runs, suppressing it under ``<seed_dir>/_sweep/cell_<i>`` scratch dirs, and
   stamps ``epoch_time_s`` into every per-epoch ``train_log.json`` row (must-fix A1).
2. The sweep-cell wandb logging at the ``_run_lr_batch_sweep`` call site fires only
   when a config opts in via ``wandb.enabled`` (default off, baselines stay
   wandb-silent; the cascade can opt in) (must-fix #6).

The timing test reuses the deterministic micro-fixture from
``tests/test_run_training_equiv.py`` (fake in-memory dataloader, num_workers=0,
CPU) so ``run_training`` runs cheaply.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.test_run_training_equiv import (  # reuse the CPU micro-fixture
    _fixture_batches,
    _install_fake_loader,
    _tiny_config,
)


# --- Test 1: train_timing.json suppression + epoch_time_s rows (must-fix A1) ---


def test_train_timing_suppressed_for_sweep_cell_and_written_for_real_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify train_timing.json is skipped for sweep cells and written with epoch_time_s for real runs."""
    import torch

    from scripts.train import (
        build_model_from_config,
        make_training_plan,
        run_training,
        seed_everything,
    )

    batches = _fixture_batches()
    _install_fake_loader(monkeypatch, batches)

    # (a) A sweep trial cell lives under <seed_dir>/_sweep/cell_<i>: NO sidecar.
    sweep_dir = tmp_path / "seed_0" / "_sweep" / "cell_0"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    config = _tiny_config()
    seed_everything(config["seed"])
    model = build_model_from_config(config)
    plan = make_training_plan(config)
    run_training(
        model, plan, config, "unused", torch.device("cpu"), sweep_dir,
        num_epochs=config["num_epochs"], smoke_batch_cap=None, provenance=None,
    )
    assert not (sweep_dir / "train_timing.json").exists(), (
        "train_timing.json must be suppressed for sweep trial cells under _sweep/cell_*"
    )

    # (b) A normal run dir DOES get the sidecar with total_train_time_s.
    real_dir = tmp_path / "seed_0"
    real_dir.mkdir(parents=True, exist_ok=True)
    config = _tiny_config()
    seed_everything(config["seed"])
    model = build_model_from_config(config)
    plan = make_training_plan(config)
    result = run_training(
        model, plan, config, "unused", torch.device("cpu"), real_dir,
        num_epochs=config["num_epochs"], smoke_batch_cap=None, provenance=None,
    )

    timing_path = real_dir / "train_timing.json"
    assert timing_path.exists(), "train_timing.json must be written for a real (non-sweep) run"
    timing = json.loads(timing_path.read_text())
    assert "total_train_time_s" in timing
    assert isinstance(timing["total_train_time_s"], (int, float))
    assert "total_train_time_s" in result

    # Each per-epoch row in train_log.json carries epoch_time_s.
    log = json.loads((real_dir / "train_log.json").read_text())
    assert log, "train_log.json should have at least one epoch row"
    for entry in log:
        assert "epoch_time_s" in entry, "every per-epoch row must carry epoch_time_s"
        assert isinstance(entry["epoch_time_s"], (int, float))


# --- Test 2: wandb sweep-cell logging gate (must-fix #6) ---------------------


def _run_gated_sweep(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: dict[str, Any],
    recorder: list[Any],
) -> None:
    """Drive _run_lr_batch_sweep on CPU with run_training + feasible_batches stubbed,
    recording every _wandb_log_sweep_cell invocation into ``recorder``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory for redirected sweep artifacts.
        config: Training and sweep configuration dictionary.
        recorder: Mutable list appended with captured wandb logging calls.
    """
    import torch

    from trac.calibration import hp_sweep
    from scripts import train

    monkeypatch.setattr(hp_sweep, "feasible_batches", lambda *a, **k: [32])
    # Redirect the registry write to tmp_path. Without this the sweep's final
    # write_entry lands in the REAL configs/calibration/swept_hyperparams.yaml
    # (the module constant is a relative path) and clobbers the live registry.
    monkeypatch.setattr(train, "_SWEPT_HPARAMS_PATH", str(tmp_path / "swept.yaml"))

    def stub_run_training(
        model: Any,
        plan: Any,
        cfg: dict[str, Any],
        data_root: Path | str,
        device: Any,
        output_dir: Path | str,
        *,
        num_epochs: int,
        smoke_batch_cap: int | None = None,
        provenance: Any = None,
    ) -> dict[str, Any]:
        """Write a stub checkpoint and return dummy validation metrics.

        Args:
            model: Unused model object.
            plan: Unused training plan.
            cfg: Unused training configuration.
            data_root: Unused dataset root path.
            device: Unused compute device.
            output_dir: Directory where the stub checkpoint is saved.
            num_epochs: Epoch count echoed in the return payload.
            smoke_batch_cap: Unused smoke batch cap.
            provenance: Unused sweep provenance metadata.

        Returns:
            Dictionary mimicking ``run_training`` return fields.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "checkpoint.pt").write_text("stub")
        return {"best_val_metrics": {"ade_xy": 0.5}, "final_epoch": num_epochs,
                "best_ckpt_path": None, "stopped_early": False}

    monkeypatch.setattr(train, "build_model_from_config", lambda c: object())
    monkeypatch.setattr(train, "run_training", stub_run_training)
    monkeypatch.setattr(
        train, "_wandb_log_sweep_cell",
        lambda *a, **k: recorder.append((a, k)),
    )

    plan = train.make_training_plan(config)
    seed_dir = tmp_path / "seed_0"
    seed_dir.mkdir()
    train._run_lr_batch_sweep(
        config["model_name"], plan, config, "artifacts/", torch.device("cpu"),
        seed_dir, fingerprint="fp",
    )


def _sweep_config() -> dict[str, Any]:
    """Build a minimal single-cell sweep configuration without a wandb block.

    Returns:
        Stage 1 sweep configuration dictionary.
    """
    return {
        "model_name": "module1_stage1", "stage": "stage1", "optimizer": {"lr": 1e-3},
        "sweep": {"enabled": True, "lr_grid": [1e-3], "batch_candidates": [32], "proxy_epochs": 3},
    }


def test_wandb_not_logged_without_wandb_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Baseline default config (no wandb block) -> sweep cell logging is silent."""
    recorder: list = []
    config = _sweep_config()
    assert "wandb" not in config
    # Predicate the call site reads is falsey for the baseline default.
    assert not (config.get("wandb") or {}).get("enabled")
    _run_gated_sweep(monkeypatch, tmp_path, config, recorder)
    assert recorder == [], "_wandb_log_sweep_cell must NOT fire without a wandb block"


def test_wandb_logged_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cascade opt-in config (wandb.enabled true) -> sweep cell logging fires."""
    recorder: list = []
    config = _sweep_config()
    config["wandb"] = {"enabled": True}
    # Predicate the call site reads is truthy for the opt-in.
    assert (config.get("wandb") or {}).get("enabled")
    _run_gated_sweep(monkeypatch, tmp_path, config, recorder)
    assert len(recorder) == 1, "_wandb_log_sweep_cell must fire once per cell when wandb.enabled"
    args, _kwargs = recorder[0]
    # Match the existing call's positional argument shape:
    # (model_name, stage, lr, batch_size, val_ade)
    assert args[0] == config["model_name"]
    assert args[1] == config["stage"]
    assert args[2] == 1e-3
    assert args[3] == 32
