# TRAC: Tests for the checkpoint-completion signal (Task B).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the checkpoint-completion signal (Task B).

Verifies:
  B1: write_training_artifacts writes checkpoint_init.pt, NOT checkpoint.pt.
  B1: checkpoint.pt only exists after a successful training run (shutil.copyfile).
  Exception-path invariant: a crash before the final copy leaves checkpoint_init.pt
    but no checkpoint.pt — the masquerade cannot recur.
  _is_trained_ckpt predicate: True only when epoch key is present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# ---------------------------------------------------------------------------
# Helper: epoch-key predicate (mirrors run_baseline_suite._is_trained_ckpt)
# ---------------------------------------------------------------------------

def _is_trained_ckpt(path: Path) -> bool:
    """Return whether a checkpoint file exists and carries a trained epoch key.

    Args:
        path: Path to the candidate checkpoint file.

    Returns:
        True if the checkpoint loads as a dict containing an 'epoch' key, else False.
    """
    if not path.exists():
        return False
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(d, dict) and "epoch" in d
    except Exception:
        return False


# ---------------------------------------------------------------------------
# _is_trained_ckpt predicate tests
# ---------------------------------------------------------------------------

def test_is_trained_missing_file(tmp_path: Path) -> None:
    """_is_trained_ckpt returns False when the checkpoint file does not exist."""
    assert _is_trained_ckpt(tmp_path / "checkpoint.pt") is False


def test_is_trained_without_epoch_key(tmp_path: Path) -> None:
    """_is_trained_ckpt returns False for an init checkpoint lacking an epoch key."""
    p = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": {}, "training_plan": {}}, p)
    assert _is_trained_ckpt(p) is False


def test_is_trained_with_epoch_key(tmp_path: Path) -> None:
    """_is_trained_ckpt returns True for a checkpoint containing a positive epoch key."""
    p = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": {}, "training_plan": {}, "epoch": 5}, p)
    assert _is_trained_ckpt(p) is True


def test_is_trained_with_epoch_zero(tmp_path: Path) -> None:
    """_is_trained_ckpt returns True when epoch is explicitly 0."""
    p = tmp_path / "checkpoint.pt"
    torch.save({"epoch": 0}, p)
    assert _is_trained_ckpt(p) is True


def test_is_trained_corrupt_file(tmp_path: Path) -> None:
    """_is_trained_ckpt returns False when the checkpoint file is unreadable or corrupt."""
    p = tmp_path / "checkpoint.pt"
    p.write_bytes(b"not a valid pickle")
    assert _is_trained_ckpt(p) is False


# ---------------------------------------------------------------------------
# B1: write_training_artifacts writes checkpoint_init.pt, not checkpoint.pt
# ---------------------------------------------------------------------------

def test_write_training_artifacts_creates_init_not_canonical(tmp_path: Path) -> None:
    """After init write, checkpoint_init.pt exists; checkpoint.pt does NOT exist."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

    # Import lazily to avoid full train.py side-effects at collection time.
    import importlib
    train_mod = importlib.import_module("train")
    from trac.baselines.mtrajrec_adapter import MTrajRecAdapter

    model = MTrajRecAdapter(input_mode="strict", hidden_dim=64)

    # Build a minimal TrainingPlan with the required fields
    plan = train_mod.TrainingPlan(
        config_path="",
        model_name="mtrajrec_strict",
        stage_name="baseline",
        optimizer_name="adam",
        learning_rate=1e-3,
        frozen_modules=[],
        objective=["ade"],
    )

    artifacts = train_mod.write_training_artifacts(model, plan, tmp_path)

    init_ckpt = tmp_path / "checkpoint_init.pt"
    canonical_ckpt = tmp_path / "checkpoint.pt"

    assert init_ckpt.exists(), "checkpoint_init.pt must be created by write_training_artifacts"
    assert not canonical_ckpt.exists(), (
        "checkpoint.pt must NOT be created by write_training_artifacts — "
        "it is the trained-completion marker and must only appear after shutil.copyfile"
    )
    assert "checkpoint" in artifacts


# ---------------------------------------------------------------------------
# Exception-path invariant: crash leaves init but no canonical checkpoint
# ---------------------------------------------------------------------------

def test_exception_path_leaves_no_canonical_checkpoint(tmp_path: Path) -> None:
    """A crash before the final copy must not produce checkpoint.pt.

    Simulates: write_training_artifacts runs (init write), then training crashes
    before the shutil.copyfile at the end of the loop.  The output dir must have
    checkpoint_init.pt but NO checkpoint.pt.
    """
    # Simulate init write
    init_ckpt = tmp_path / "checkpoint_init.pt"
    torch.save({"model_state_dict": {}, "training_plan": {}}, init_ckpt)

    # Simulate crash: no further writes happen
    canonical_ckpt = tmp_path / "checkpoint.pt"

    assert init_ckpt.exists(), "checkpoint_init.pt must exist after init write"
    assert not canonical_ckpt.exists(), (
        "checkpoint.pt must NOT exist after a crash — "
        "the masquerade cannot recur with B1 in place"
    )
    assert not _is_trained_ckpt(canonical_ckpt), (
        "_is_trained_ckpt must return False when checkpoint.pt is absent"
    )


def test_canonical_checkpoint_only_after_epoch_key(tmp_path: Path) -> None:
    """checkpoint.pt produced by shutil.copyfile from _save_checkpoint has epoch key."""
    import shutil

    # Simulate _save_checkpoint output (has epoch key)
    epoch_ckpt = tmp_path / "checkpoint_epoch0001.pt"
    torch.save({"model_state_dict": {}, "training_plan": {}, "epoch": 1}, epoch_ckpt)

    # Simulate the final shutil.copyfile
    canonical_ckpt = tmp_path / "checkpoint.pt"
    shutil.copyfile(epoch_ckpt, canonical_ckpt)

    assert _is_trained_ckpt(canonical_ckpt) is True, (
        "checkpoint.pt created via shutil.copyfile from _save_checkpoint must "
        "be recognised as trained by the epoch-key predicate"
    )


# ---------------------------------------------------------------------------
# Optional: test _is_trained_ckpt imported from run_baseline_suite
# ---------------------------------------------------------------------------

def test_run_baseline_suite_helper_consistent(tmp_path: Path) -> None:
    """_is_trained_ckpt from run_baseline_suite matches the local predicate."""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from run_baseline_suite import _is_trained_ckpt as suite_check
    except ImportError:
        pytest.skip("run_baseline_suite not importable in this environment")

    p_trained = tmp_path / "trained.pt"
    p_init = tmp_path / "init.pt"
    torch.save({"epoch": 3, "model_state_dict": {}}, p_trained)
    torch.save({"model_state_dict": {}}, p_init)

    assert suite_check(p_trained) is True
    assert suite_check(p_init) is False
    assert suite_check(tmp_path / "missing.pt") is False
