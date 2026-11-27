# TRAC: Coverage for the residual_mlp capacity-exempt branch of _aggregate_seeded.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Coverage for the residual_mlp capacity-exempt branch of _aggregate_seeded.

This exercises the REAL run_baseline_suite._aggregate_seeded function (not a
replicated copy of the suffix logic) by monkeypatching the run_evaluation it
calls with a recorder. The recorder captures, per call, the resolved checkpoint
path and the use_saturation_budget flag so we can assert the two invariants:

  residual_mlp under --checkpoint-suffix satbudget must source its DEFAULT seed
  dirs (artifacts/train/residual_mlp/seed_*, NOT residual_mlp_satbudget) and must
  NEVER be built at saturation budget (capacity-exempt invariant, plan D1 /.

  A parametric method (mtrajrec_strict) under the same suffix must source
  artifacts/train/mtrajrec_strict_satbudget/seed_* and set use_saturation_budget.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

# scripts/ is not importable under PYTHONPATH=src, so add it the same way the
# sibling test (tests/test_satbudget_supersede.py) and run_baseline_suite.py do.
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import run_baseline_suite  # noqa: E402
from trac.reporting import ResultsRecord  # noqa: E402


def _make_recorder(calls: list[dict[str, Any]]) -> Callable[..., ResultsRecord]:
    """Return a run_evaluation stand-in that records each call and returns a
    minimal valid ResultsRecord so aggregation completes.

    Args:
        calls: Mutable list appended with captured evaluation call metadata.

    Returns:
        Stub callable matching the ``run_evaluation`` interface.
    """

    def _recorder(
        config: dict[str, Any],
        *,
        output_path: Path | str | None = None,
        device: str | None = None,
        dataset_root: Path | str | None = None,
        split: str | None = None,
    ) -> ResultsRecord:
        """Record resolved checkpoint settings and return a synthetic ResultsRecord.

        Args:
            config: Evaluation configuration dictionary.
            output_path: Unused output path argument.
            device: Unused device specification.
            dataset_root: Unused dataset root path.
            split: Dataset split name.

        Returns:
            Minimal valid ``ResultsRecord`` for aggregation.
        """
        calls.append(
            {
                "checkpoint_path": config.get("checkpoint_path"),
                "use_saturation_budget": config.get("use_saturation_budget"),
            }
        )
        return ResultsRecord(
            split=split or "val",
            model_name=str(config.get("model_name", "stub")),
            metrics={"ADE": 1.0, "FDE": 2.0},
        )

    return _recorder


def _build_seed_dirs(root: Path, train_subdir: str, n_seeds: int = 3) -> None:
    """Create n_seeds fake seed dirs with a placeholder checkpoint.pt each.

    Args:
        root: Temporary workspace root directory.
        train_subdir: Subdirectory name under ``artifacts/train``.
        n_seeds: Number of seed subdirectories to create.
    """
    base = root / "artifacts" / "train" / train_subdir
    for s in range(n_seeds):
        seed_dir = base / f"seed_{s}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "checkpoint.pt").write_bytes(b"fake")


def test_residual_mlp_satbudget_sources_default_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """residual_mlp + satbudget globs artifacts/train/residual_mlp/seed_* and
    NEVER sets use_saturation_budget."""
    # Build ONLY the default-path seed dirs; a _satbudget dir is deliberately absent.
    _build_seed_dirs(tmp_path, "residual_mlp", n_seeds=3)

    calls: list[dict] = []
    monkeypatch.setattr(run_baseline_suite, "run_evaluation", _make_recorder(calls))
    # checkpoint.pt files are placeholders, not real torch checkpoints; bypass the
    # trained-completion marker so the per-seed branch runs.
    monkeypatch.setattr(run_baseline_suite, "_is_trained_ckpt", lambda _p: True)
    # _train_dir is resolved relative to cwd, so run from tmp_path.
    monkeypatch.chdir(tmp_path)

    out_dir = tmp_path / "artifacts" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = run_baseline_suite._aggregate_seeded(
        "residual_mlp",
        REPO / "configs" / "experiments" / "residual_mlp.yaml",
        out_dir,
        "val",
        "cpu",
        str(tmp_path),
        checkpoint_suffix="satbudget",
    )

    # Three default seed dirs => proper 3-seed aggregate (not a 1-record fallback).
    assert len(result["per_seed"]) == 3
    assert len(calls) == 3
    for call in calls:
        ckpt = call["checkpoint_path"]
        assert ckpt is not None
        # Default path, NOT the _satbudget path.
        assert f"artifacts/train/residual_mlp/seed_" in ckpt.replace("\\", "/")
        assert "residual_mlp_satbudget" not in ckpt
        # Capacity-exempt: never built at saturation budget.
        assert call["use_saturation_budget"] is None


def test_parametric_satbudget_sources_satbudget_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mtrajrec_strict + satbudget globs {name}_satbudget/seed_* and sets
    use_saturation_budget=True."""
    _build_seed_dirs(tmp_path, "mtrajrec_strict_satbudget", n_seeds=3)

    calls: list[dict] = []
    monkeypatch.setattr(run_baseline_suite, "run_evaluation", _make_recorder(calls))
    monkeypatch.setattr(run_baseline_suite, "_is_trained_ckpt", lambda _p: True)
    monkeypatch.chdir(tmp_path)

    out_dir = tmp_path / "artifacts" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = run_baseline_suite._aggregate_seeded(
        "mtrajrec_strict",
        REPO / "configs" / "experiments" / "mtrajrec_strict.yaml",
        out_dir,
        "val",
        "cpu",
        str(tmp_path),
        checkpoint_suffix="satbudget",
    )

    assert len(result["per_seed"]) == 3
    assert len(calls) == 3
    for call in calls:
        ckpt = call["checkpoint_path"]
        assert ckpt is not None
        assert "mtrajrec_strict_satbudget/seed_" in ckpt.replace("\\", "/")
        assert call["use_saturation_budget"] is True
