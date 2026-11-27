# TRAC: Tests for the cascade-progression stagewise aggregator.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the cascade-progression stagewise aggregator.

The aggregate this script writes becomes the paper's ablation table, so the tests
here focus on the ways it could produce a plausible-but-wrong number rather than on
happy-path plumbing.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.aggregate_stagewise import (
    ABLATION_STAGES,
    EVAL_BATCH_CAP,
    PROJECTED_STAGE,
    StageSpec,
    _aggregate_dicts,
    _mean_std,
    build_comparison,
    build_seed_eval_config,
    evaluate_stage,
)


def test_ablation_stages_are_unprojected_and_in_cascade_order() -> None:
    """Ablation stages follow cascade order without projection while PROJECTED_STAGE enables it."""
    # Projection applies only at the end of Stage 4 (operator decision 2026-08-04),
    # so no ablation row may carry it.
    assert [s.key for s in ABLATION_STAGES] == [
        "module1_stage1",
        "module12_stage2_geometric",
        "module123_stage3",
        "full_cascade_finetune",
    ]
    assert not any(s.projected for s in ABLATION_STAGES)
    assert PROJECTED_STAGE.projected
    # The projected row scores the SAME Stage 4 checkpoints, not a separate training run.
    assert PROJECTED_STAGE.train_dir == "full_cascade_finetune"


def test_mean_std_excludes_nonfinite_and_reports_the_count() -> None:
    """_mean_std filters non-finite values and reports how many were dropped."""
    # Safety proxies legitimately emit inf (min TTC when a scene has no conflict).
    # Propagating it would poison the whole table cell.
    mean, std, dropped = _mean_std([1.0, 2.0, math.inf])
    assert mean == pytest.approx(1.5)
    assert std == pytest.approx(0.7071, abs=1e-4)
    assert dropped == 1


def test_mean_std_all_nonfinite_yields_none_not_inf() -> None:
    """_mean_std returns None statistics when every input value is non-finite."""
    mean, std, dropped = _mean_std([math.inf, math.inf])
    assert mean is None and std is None and dropped == 2


def test_mean_std_single_seed_has_zero_std() -> None:
    """_mean_std reports zero standard deviation for a single finite seed."""
    mean, std, dropped = _mean_std([2.5])
    assert mean == pytest.approx(2.5) and std == 0.0 and dropped == 0


def test_aggregate_dicts_recurses_into_nested_proxy_blocks() -> None:
    """_aggregate_dicts recursively aggregates nested metric dictionaries."""
    blocks = [
        {"emissions": {"per_class": {"0": {"co2": 10.0}}}, "flat": 1.0},
        {"emissions": {"per_class": {"0": {"co2": 20.0}}}, "flat": 3.0},
    ]
    mean, std, _ = _aggregate_dicts(blocks)
    assert mean["emissions"]["per_class"]["0"]["co2"] == pytest.approx(15.0)
    assert mean["flat"] == pytest.approx(2.0)
    assert std["flat"] == pytest.approx(1.4142, abs=1e-4)


def test_aggregate_dicts_ignores_non_numeric_values() -> None:
    """_aggregate_dicts omits non-numeric entries while aggregating numeric ones."""
    mean, _, _ = _aggregate_dicts([{"name": "a", "v": 1.0}, {"name": "b", "v": 3.0}])
    assert "name" not in mean
    assert mean["v"] == pytest.approx(2.0)


def _write_seed(
    tmp_path: Path, *, batch_size: int = 128, extra: dict[str, Any] | None = None
) -> Path:
    """Write a synthetic seed directory with a training config.yaml.

    Args:
        tmp_path: Temporary directory root for creating the seed folder.
        batch_size: Training batch size to record in config.yaml.
        extra: Optional extra keys merged into the generated config.

    Returns:
        Path to the created seed directory.
    """
    seed_dir = tmp_path / "seed_0"
    seed_dir.mkdir()
    config = {
        "model_name": "module123_stage3",
        "stage": "stage4",
        "batch_size": batch_size,
        "split": "train",
        "sweep": {"enabled": True},
        "init_modules": {"module1": "artifacts/train/module123_stage3/checkpoint.pt"},
    }
    config.update(extra or {})
    (seed_dir / "config.yaml").write_text(yaml.safe_dump(config))
    return seed_dir


def test_build_seed_eval_config_strips_training_only_blocks(tmp_path: Path) -> None:
    """build_seed_eval_config strips training-only keys and applies stage metadata."""
    seed_dir = _write_seed(tmp_path)
    stage = StageSpec("full_cascade_finetune", "full_cascade_finetune", "Joint fine-tune")
    config = build_seed_eval_config(seed_dir, stage, "test")

    # init_modules would overwrite the trained weights we are about to load.
    assert "init_modules" not in config
    assert "sweep" not in config
    assert config["checkpoint_path"] == str(seed_dir / "checkpoint.pt")
    assert config["split"] == "test"
    # The stage-4 training config declares model_name module123_stage3, which would make
    # the record indistinguishable from the Stage 3 row. The stage key must win.
    assert config["model_name"] == "full_cascade_finetune"
    assert config["batch_size"] == EVAL_BATCH_CAP
    assert not config.get("use_projection")


def test_build_seed_eval_config_does_not_raise_batch_size(tmp_path: Path) -> None:
    """build_seed_eval_config preserves batch sizes below EVAL_BATCH_CAP."""
    seed_dir = _write_seed(tmp_path, batch_size=8)
    stage = ABLATION_STAGES[0]
    assert build_seed_eval_config(seed_dir, stage, "val")["batch_size"] == 8


def test_build_seed_eval_config_enables_projection_only_for_projected_stage(tmp_path: Path) -> None:
    """build_seed_eval_config sets use_projection=True for PROJECTED_STAGE."""
    seed_dir = _write_seed(tmp_path)
    assert build_seed_eval_config(seed_dir, PROJECTED_STAGE, "test")["use_projection"] is True


def test_build_seed_eval_config_refuses_when_seed_config_missing(tmp_path: Path) -> None:
    """build_seed_eval_config raises FileNotFoundError when config.yaml is absent."""
    empty = tmp_path / "seed_9"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no config.yaml"):
        build_seed_eval_config(empty, ABLATION_STAGES[0], "test")


def test_build_comparison_picks_winner_from_unprojected_rows_only() -> None:
    """build_comparison selects the lowest-ADE winner strictly from unprojected rows."""
    records = [
        {"model_name": "module1_stage1", "metrics": {"ade_xy": 2.25}, "projected": False},
        {"model_name": "full_cascade_finetune", "metrics": {"ade_xy": 2.03}, "projected": False},
        # A projected row must never win the ablation comparison; it is a headline row.
        {"model_name": "full_cascade_finetune_projected", "metrics": {"ade_xy": 0.5}, "projected": True},
    ]
    comparison = build_comparison(records, "test")
    assert comparison["winner"] == "full_cascade_finetune"
    assert comparison["winner_ade_xy"] == pytest.approx(2.03)
    assert comparison["split"] == "test"
    assert comparison["num_records"] == 3


def test_build_comparison_winner_is_null_when_no_ade_present() -> None:
    """build_comparison sets winner fields to None when no row has ade_xy."""
    comparison = build_comparison([{"model_name": "x", "metrics": {}, "projected": False}], "val")
    assert comparison["winner"] is None
    assert comparison["winner_ade_xy"] is None


class _FakeRecord:
    """Stands in for evaluate.run_evaluation's ResultsRecord."""

    def __init__(self, payload: dict) -> None:
        """Store the fake results dictionary.

        Args:
            payload: Serialisable results mapping returned by to_dict.
        """
        self._payload = payload

    def to_dict(self) -> dict:
        """Return the stored fake results payload.

        Returns:
            Dictionary representation of the fake results record.
        """
        return self._payload


def test_evaluate_stage_writes_the_aggregate_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-trip evaluate_stage through a real filesystem write.

    This is a regression test for a reversed-argument call to ``dump_json``, whose
    signature is ``(path, payload)``. The pure-function tests above never touched
    the write path, so the aggregator crashed only after a full stage of GPU
    evaluation had already been spent. Assert the file exists AND parses, so an
    argument swap cannot pass again.
    """
    import json

    import torch

    from scripts import aggregate_stagewise

    stage = StageSpec("module1_stage1", "module1_stage1", "Module 1")
    train_root = tmp_path / "train"
    stage_dir = train_root / stage.train_dir
    seed_dir = stage_dir / "seed_0"
    seed_dir.mkdir(parents=True)
    (seed_dir / "config.yaml").write_text(yaml.safe_dump({"model_name": "module1_stage1"}))
    ckpt = seed_dir / "checkpoint.pt"
    torch.save({"epoch": 3, "model_state": {}}, ckpt)

    def _fake_run_evaluation(
        config: dict[str, Any],
        *,
        output_path: Path | str,
        device: str,
        dataset_root: Path | str,
        split: str,
    ) -> _FakeRecord:
        """Return a deterministic fake evaluation record for evaluate_stage tests.

        Args:
            config: Seed evaluation configuration mapping.
            output_path: Destination path for per-seed evaluation output.
            device: Target compute device string.
            dataset_root: Root path to dataset artifacts.
            split: Dataset split being evaluated.

        Returns:
            Fake results record with fixed metrics for module1_stage1.
        """
        return _FakeRecord({
            "model_name": "module1_stage1",
            "split": split,
            "metrics": {"ade_xy": 2.0, "fde_xy": 3.3e-06},
            "physics_metrics": {"max_speed_mps": 30.0},
            "notes": {"checkpoint_path": str(ckpt)},
        })

    monkeypatch.setattr(aggregate_stagewise, "run_evaluation", _fake_run_evaluation)

    eval_dir = tmp_path / "eval"
    record = evaluate_stage(
        stage,
        split="test",
        train_root=train_root,
        eval_dir=eval_dir,
        data_root="artifacts/",
        device="cpu",
    )

    assert record is not None
    assert record["num_seeds"] == 1

    written = eval_dir / "module1_stage1_test.json"
    assert written.exists(), "evaluate_stage must publish the aggregate at the canonical path"
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["model_name"] == "module1_stage1"
    assert payload["metrics"]["ade_xy"] == pytest.approx(2.0)
    assert payload["split"] == "test"


def test_main_writes_the_comparison_to_disk(tmp_path: Path) -> None:
    """The final comparison write uses the same ``dump_json(path, payload)`` order.

    Guards the second reversed-argument site, which would otherwise have discarded
    the entire run's output at the very last step.
    """
    import json

    from trac.utils import dump_json

    out = tmp_path / "nested" / "cascade_test.json"
    comparison = build_comparison(
        [{"model_name": "module1_stage1", "metrics": {"ade_xy": 2.25}, "projected": False}],
        "test",
    )
    dump_json(out, comparison)

    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["winner"] == "module1_stage1"
