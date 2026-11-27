# TRAC: Unit tests for the hp_sweep grid/selection/persistence core (spec 12, slice 1).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Unit tests for the hp_sweep grid/selection/persistence core (spec 12, slice 1).

Pure-Python, no GPU, no scripts.train import.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trac.calibration import hp_sweep


# --- lr ladders (spec 3.1) -------------------------------------------------

def test_lr_grid_from_scratch_regimes() -> None:
    """Verify from-scratch training regimes use the canonical learning-rate ladder."""
    assert hp_sweep.lr_grid_for("stage1") == [1e-4, 3e-4, 1e-3, 3e-3]
    assert hp_sweep.lr_grid_for("stage2") == [1e-4, 3e-4, 1e-3, 3e-3]
    assert hp_sweep.lr_grid_for("stage3") == [1e-4, 3e-4, 1e-3, 3e-3]
    assert hp_sweep.lr_grid_for("baseline") == [1e-4, 3e-4, 1e-3, 3e-3]


def test_lr_grid_fine_tune_regimes() -> None:
    """Verify Stage-4 and full-cascade fine-tune regimes use the lowered learning-rate ladder."""
    assert hp_sweep.lr_grid_for("stage4") == [3e-5, 1e-4, 3e-4, 1e-3]
    assert hp_sweep.lr_grid_for("full_cascade_finetune") == [3e-5, 1e-4, 3e-4, 1e-3]
    assert hp_sweep.lr_grid_for("full_cascade_finetune_projected") == [3e-5, 1e-4, 3e-4, 1e-3]


def test_lr_grid_returns_fresh_list() -> None:
    """Verify lr_grid_for returns a fresh list copy so caller mutation does not persist."""
    a = hp_sweep.lr_grid_for("stage1")
    a.append(99.0)
    assert hp_sweep.lr_grid_for("stage1") == [1e-4, 3e-4, 1e-3, 3e-3]


# --- full feasible grid (spec 3.3) -----------------------------------------

def test_grid_for_is_full_cross_product_axes() -> None:
    """Verify grid_for returns the regime learning-rate axis alongside feasible batch sizes."""
    grid = hp_sweep.grid_for("stage1", [32, 64, 128])
    assert grid["lr"] == [1e-4, 3e-4, 1e-3, 3e-3]
    assert grid["batch"] == [32, 64, 128]


# --- selection + tie-break (spec 4.2) --------------------------------------

def test_select_best_minimises_val_ade() -> None:
    """Verify select_best picks the sweep cell with the lowest validation ADE."""
    cells = [
        {"lr": 1e-3, "batch": 64, "val_ade_xy": 0.50},
        {"lr": 3e-4, "batch": 128, "val_ade_xy": 0.40},
        {"lr": 1e-4, "batch": 32, "val_ade_xy": 0.60},
    ]
    best = hp_sweep.select_best(cells)
    assert best.lr == 3e-4
    assert best.batch_size == 128
    assert best.selected_val_ade == 0.40


def test_select_best_tie_break_prefers_larger_batch_then_lower_lr() -> None:
    """Verify select_best breaks ADE ties by larger batch size and then lower learning rate."""
    cells = [
        {"lr": 1e-3, "batch": 64, "val_ade_xy": 0.40},
        {"lr": 1e-3, "batch": 128, "val_ade_xy": 0.40},   # same ade, larger batch wins
        {"lr": 3e-4, "batch": 128, "val_ade_xy": 0.40},   # same ade + batch, lower lr wins
    ]
    best = hp_sweep.select_best(cells)
    assert best.batch_size == 128
    assert best.lr == 3e-4


def test_select_best_empty_raises() -> None:
    """Verify select_best raises ValueError on an empty cell sequence."""
    with pytest.raises(ValueError):
        hp_sweep.select_best([])


def test_select_best_attaches_metadata() -> None:
    """Verify select_best attaches supplied sweep metadata fields to the returned result."""
    best = hp_sweep.select_best(
        [{"lr": 1e-3, "batch": 64, "val_ade_xy": 0.42}],
        lr_grid=[1e-4, 3e-4, 1e-3, 3e-3],
        proxy_epochs=15,
        device="cuda",
        feasible_batch=[32, 64],
        fingerprint_source="build_summary.json",
    )
    assert best.proxy_epochs == 15
    assert best.device == "cuda"
    assert best.feasible_batch == [32, 64]
    assert best.fingerprint_source == "build_summary.json"


# --- persistence round-trip + atomic write (H5) ----------------------------

def test_persistence_round_trips(tmp_path: Path) -> None:
    """Verify sweep entries write to YAML and load back with identical fields."""
    path = tmp_path / "swept_hyperparams.yaml"
    result = hp_sweep.select_best(
        [{"lr": 1e-3, "batch": 64, "val_ade_xy": 0.42}],
        lr_grid=[1e-4, 3e-4, 1e-3, 3e-3],
        proxy_epochs=15,
        device="cuda",
        feasible_batch=[32, 64],
        fingerprint_source="build_summary.json",
    )
    hp_sweep.write_entry(path, "module1_stage1", hp_sweep.entry_from_result(result), "fp-abc")

    loaded = hp_sweep.load_entry(path, "module1_stage1")
    assert loaded is not None
    assert loaded["lr"] == 1e-3
    assert loaded["batch_size"] == 64
    assert loaded["proxy_epochs"] == 15
    assert loaded["data_fingerprint"] == "fp-abc"
    assert hp_sweep.load_entry(path, "not-a-key") is None


def test_write_entry_upserts_without_clobbering_siblings(tmp_path: Path) -> None:
    """Verify writing a new sweep key preserves existing sibling entries."""
    path = tmp_path / "swept_hyperparams.yaml"
    hp_sweep.write_entry(path, "module1_stage1", {"lr": 1e-3, "batch_size": 64}, "fp")
    hp_sweep.write_entry(path, "residual_mlp", {"lr": 3e-4, "batch_size": 128}, "fp")
    assert hp_sweep.load_entry(path, "module1_stage1")["lr"] == 1e-3
    assert hp_sweep.load_entry(path, "residual_mlp")["lr"] == 3e-4


def test_atomic_write_leaves_no_tmp_files(tmp_path: Path) -> None:
    """Verify atomic persistence cleans up temporary files after writing."""
    path = tmp_path / "swept_hyperparams.yaml"
    hp_sweep.write_entry(path, "k", {"lr": 1e-3, "batch_size": 64}, "fp")
    assert list(tmp_path.glob("*.tmp*")) == []
    assert path.exists()


def test_load_entry_missing_file_returns_none(tmp_path: Path) -> None:
    """Verify load_entry returns None when the persistence YAML does not exist."""
    assert hp_sweep.load_entry(tmp_path / "nope.yaml", "k") is None


# --- fingerprint invalidation + stability (H1) -----------------------------

def test_is_entry_valid_matches_only_on_equal_fingerprint() -> None:
    """Verify is_entry_valid returns True only when entry and current fingerprints match."""
    entry = {"lr": 1e-3, "batch_size": 64, "data_fingerprint": "fp-old"}
    assert hp_sweep.is_entry_valid(entry, "fp-old") is True
    assert hp_sweep.is_entry_valid(entry, "fp-new") is False
    assert hp_sweep.is_entry_valid(entry, None) is False
    assert hp_sweep.is_entry_valid(None, "fp-old") is False


def _make_dataset(tmp_path: Path, summary_obj: dict[str, Any]) -> tuple[Path, Path]:
    """Create minimal track_store and splits directories for fingerprint tests.

    Args:
        tmp_path: Temporary directory root.
        summary_obj: JSON-serialisable dictionary written to ``build_summary.json``.

    Returns:
        Tuple of ``(track_store_dir, splits_dir)`` paths.
    """
    ts = tmp_path / "track_store"
    ts.mkdir(exist_ok=True)
    splits = tmp_path / "splits"
    splits.mkdir(exist_ok=True)
    (ts / "build_summary.json").write_text(json.dumps(summary_obj, sort_keys=True))
    (splits / "train.json").write_text("[]")
    (splits / "val.json").write_text("[]")
    return ts, splits


def test_data_fingerprint_stable_across_calls(tmp_path: Path) -> None:
    """Verify data_fingerprint returns identical hashes on repeated calls for unchanged inputs."""
    ts, splits = _make_dataset(tmp_path, {"dataset_name": "round", "x": 1})
    fp1 = hp_sweep.data_fingerprint(ts, splits)
    fp2 = hp_sweep.data_fingerprint(ts, splits)
    assert fp1 is not None
    assert fp1 == fp2


def test_data_fingerprint_changes_on_summary_edit(tmp_path: Path) -> None:
    """Verify editing build_summary.json changes the computed data fingerprint."""
    ts, splits = _make_dataset(tmp_path, {"dataset_name": "round", "x": 1})
    fp1 = hp_sweep.data_fingerprint(ts, splits)
    (ts / "build_summary.json").write_text(json.dumps({"dataset_name": "ind", "x": 2}, sort_keys=True))
    assert hp_sweep.data_fingerprint(ts, splits) != fp1


def test_data_fingerprint_changes_on_split_set_change(tmp_path: Path) -> None:
    """Verify adding or modifying split files changes the computed data fingerprint."""
    ts, splits = _make_dataset(tmp_path, {"dataset_name": "round", "x": 1})
    fp1 = hp_sweep.data_fingerprint(ts, splits)
    (splits / "test.json").write_text("[]")
    assert hp_sweep.data_fingerprint(ts, splits) != fp1


def test_data_fingerprint_none_when_summary_absent(tmp_path: Path) -> None:
    """Verify data_fingerprint returns None when build_summary.json is absent."""
    ts = tmp_path / "track_store"
    ts.mkdir()
    splits = tmp_path / "splits"
    splits.mkdir()
    assert hp_sweep.data_fingerprint(ts, splits) is None


# --- persistence key (spec example) ----------------------------------------

def test_persistence_key_matches_spec_examples() -> None:
    """Verify persistence_key returns canonical model keys for stage and baseline examples."""
    assert hp_sweep.persistence_key("module1_stage1", "stage1") == "module1_stage1"
    assert hp_sweep.persistence_key("residual_mlp", "baseline") == "residual_mlp"
    assert hp_sweep.persistence_key("module12_stage2_geometric", "stage2") == "module12_stage2_geometric"


# --- concurrent write safety (SEV1 fix: interprocess lock) ------------------

def _concurrent_writer(path_str: str, key: str, fingerprint: str) -> None:
    """Write a single sweep entry from a child worker process.

    Args:
        path_str: String path to the shared swept_hyperparams YAML file.
        key: Sweep entry key to upsert.
        fingerprint: Dataset fingerprint recorded with the entry.
    """
    from trac.calibration import hp_sweep as module

    module.write_entry(path_str, key, {"lr": 1e-3, "batch_size": 64}, fingerprint)


def test_write_entry_concurrent_no_lost_update(tmp_path: Path) -> None:
    """Parallel seed-0 sweeps write distinct keys to the same yaml; the lock must
    keep every entry (no lost update from racing read-modify-replace)."""
    import multiprocessing as mp

    path = tmp_path / "swept_hyperparams.yaml"
    keys = [f"model_{i}" for i in range(12)]
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_concurrent_writer, args=(str(path), k, "fp")) for k in keys]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    for p in procs:
        assert p.exitcode == 0, "a concurrent writer process failed"
    for k in keys:
        assert hp_sweep.load_entry(path, k) is not None, f"lost entry for {k} under concurrent writes"
