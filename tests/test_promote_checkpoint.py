# TRAC: US-007 / D8 tests: promote-seed-0 canonical checkpoint contract.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""US-007 / D8 tests: promote-seed-0 canonical checkpoint contract."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import promote_checkpoint as P  # noqa: E402


def _write_ckpt(path: Path, *, trained: bool) -> None:
    """Write a minimal checkpoint file to disk.

    Args:
        path: Destination checkpoint path.
        trained: Whether to include an ``epoch`` key marking the checkpoint as trained.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": {"w": torch.zeros(2)}}
    if trained:
        payload["epoch"] = 3
    torch.save(payload, path)


def test_promote_writes_canonical_path(tmp_path: Path) -> None:
    """Verify that promote copies the seed checkpoint to the canonical path."""
    stage = tmp_path / "module1_stage1"
    _write_ckpt(stage / "seed_0" / "checkpoint.pt", trained=True)
    dest = P.promote(stage, seed=0)
    assert dest == stage / "checkpoint.pt"
    assert dest.exists()
    # Promoted content equals the source seed checkpoint.
    src = torch.load(stage / "seed_0" / "checkpoint.pt", map_location="cpu", weights_only=False)
    got = torch.load(dest, map_location="cpu", weights_only=False)
    assert got["epoch"] == src["epoch"]


def test_promote_fails_loud_on_untrained_seed(tmp_path: Path) -> None:
    """Verify that promote exits when the seed checkpoint lacks an epoch key."""
    stage = tmp_path / "module1_stage1"
    _write_ckpt(stage / "seed_0" / "checkpoint.pt", trained=False)  # no epoch key
    with pytest.raises(SystemExit):
        P.promote(stage, seed=0)


def test_promote_fails_loud_on_missing_seed(tmp_path: Path) -> None:
    """Verify that promote exits when the requested seed directory is absent."""
    stage = tmp_path / "module1_stage1"  # no seed_0 dir at all
    with pytest.raises(SystemExit):
        P.promote(stage, seed=0)


def test_is_trained_gate(tmp_path: Path) -> None:
    """Verify that is_trained distinguishes trained, untrained, and missing files."""
    trained = tmp_path / "t.pt"
    _write_ckpt(trained, trained=True)
    untrained = tmp_path / "u.pt"
    _write_ckpt(untrained, trained=False)
    assert P.is_trained(trained) is True
    assert P.is_trained(untrained) is False
    assert P.is_trained(tmp_path / "missing.pt") is False
