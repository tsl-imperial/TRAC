# TRAC: Seed-averaged training-time aggregation in run_baseline_suite.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Seed-averaged training-time aggregation in run_baseline_suite.

The paper's runtime table reports total training time as the per-method
wall-clock averaged across seeds. train.py writes a per-seed train_timing.json
sidecar; this checks run_baseline_suite._aggregate_train_timing rolls those up
into mean/std, and tolerates seeds that lack (or have malformed) sidecars.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from run_baseline_suite import _aggregate_train_timing  # type: ignore  # noqa: E402


def _seed_dir(root: Path, name: str, total: float | None) -> Path:
    """Create a synthetic seed directory with an optional train_timing.json file.

    Args:
        root: Parent directory in which to create the seed folder.
        name: Subdirectory name for the seed.
        total: Total training time in seconds, or None to omit the timing file.

    Returns:
        Path to the created seed directory.
    """
    d = root / name
    d.mkdir(parents=True)
    if total is not None:
        (d / "train_timing.json").write_text(
            json.dumps({"total_train_time_s": total, "num_epochs_run": 5, "stopped_early": False})
        )
    return d


def test_mean_and_std_across_seeds(tmp_path: Path) -> None:
    """Timing aggregation computes mean and population std across all valid seeds."""
    dirs = [
        _seed_dir(tmp_path, "seed_0", 100.0),
        _seed_dir(tmp_path, "seed_1", 200.0),
        _seed_dir(tmp_path, "seed_2", 300.0),
    ]
    agg = _aggregate_train_timing(dirs)
    assert agg is not None
    assert agg["n_seeds"] == 3
    assert abs(agg["mean_total_train_time_s"] - 200.0) < 1e-9
    # population std of {100,200,300} = 81.6497...
    assert abs(agg["std_total_train_time_s"] - 81.6496580927726) < 1e-6
    assert len(agg["per_seed"]) == 3


def test_missing_sidecar_is_excluded_not_fatal(tmp_path: Path) -> None:
    """Seeds missing train_timing.json are excluded without failing aggregation."""
    dirs = [
        _seed_dir(tmp_path, "seed_0", 120.0),
        _seed_dir(tmp_path, "seed_1", None),  # no train_timing.json (e.g. crashed)
    ]
    agg = _aggregate_train_timing(dirs)
    assert agg is not None
    assert agg["n_seeds"] == 1
    assert abs(agg["mean_total_train_time_s"] - 120.0) < 1e-9


def test_no_timing_anywhere_returns_none(tmp_path: Path) -> None:
    """Aggregation returns None when no seed provides a timing sidecar."""
    dirs = [_seed_dir(tmp_path, "seed_0", None)]
    assert _aggregate_train_timing(dirs) is None


def test_malformed_sidecar_is_skipped(tmp_path: Path) -> None:
    """Malformed train_timing.json files are skipped while retaining valid seeds."""
    good = _seed_dir(tmp_path, "seed_0", 90.0)
    bad = tmp_path / "seed_1"
    bad.mkdir()
    (bad / "train_timing.json").write_text("{not valid json")
    agg = _aggregate_train_timing([good, bad])
    assert agg is not None and agg["n_seeds"] == 1
