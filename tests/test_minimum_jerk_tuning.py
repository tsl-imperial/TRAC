# TRAC: Tests for the minimum_jerk tuning pass (spec 12, slice 5).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the minimum_jerk tuning pass (spec 12, slice 5).

Offline and CPU-only: run_evaluation is mocked so no real eval runs.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import tune_minimum_jerk as tmj  # noqa: E402


class _FakeRecord:
    def __init__(self, metrics: dict[str, float]) -> None:
        """Store synthetic evaluation metrics for a mocked run_evaluation call.

        Args:
            metrics: Mapping of evaluation metric names to scalar values.
        """
        self.metrics = metrics


def _make_fake_eval(calls: list[float]) -> Callable[..., _FakeRecord]:
    """Build a mocked run_evaluation callable whose ADE minimum is at tracking_weight=1e-2.

    Args:
        calls: Mutable list recording each evaluated ``tracking_weight``.

    Returns:
        Mock ``run_evaluation`` function returning synthetic ``_FakeRecord`` instances.
    """
    # tracking_weight=1e-2 is the unique minimiser of ade_xy.
    def fake_run_evaluation(
        cfg: dict[str, Any],
        *,
        output_path: Path | str | None = None,
        device: str | None = None,
        dataset_root: Path | str | None = None,
        **kwargs: Any,
    ) -> _FakeRecord:
        """Record the tested tracking_weight and return a synthetic ADE metric record.

        Args:
            cfg: Evaluation configuration dictionary containing ``model.tracking_weight``.
            output_path: Unused output artifact path.
            device: Unused execution device name.
            dataset_root: Unused dataset directory path.
            **kwargs: Unused additional keyword arguments.

        Returns:
            Synthetic ``_FakeRecord`` with ``ade_xy`` and ``fde_xy`` entries.
        """
        tw = cfg["model"]["tracking_weight"]
        calls.append(tw)
        ade = abs(tw - 1e-2) + 0.1
        return _FakeRecord({"ade_xy": ade, "fde_xy": ade + 0.05})

    return fake_run_evaluation


def test_sweeps_grid_and_selects_min_ade(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify tune_minimum_jerk sweeps the default grid and writes the min-ADE winner."""
    calls: list[float] = []
    monkeypatch.setattr(tmj, "run_evaluation", _make_fake_eval(calls))
    summary = tmp_path / "minimum_jerk_tuning.json"
    monkeypatch.setattr(
        sys, "argv",
        ["tune_minimum_jerk.py", "--data-root", "artifacts/",
         "--summary", str(summary), "--output-dir", str(tmp_path / "eval")],
    )
    tmj.main()

    # The full default grid was swept.
    assert sorted(calls) == sorted([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    # The tuning JSON was written with the correct minimiser.
    assert summary.exists()
    data = json.loads(summary.read_text())
    assert data["metric"] == "ade_xy"
    assert len(data["sweep"]) == 5
    assert data["best"]["tracking_weight"] == 1e-2


def test_write_locks_config_family(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify --write updates tracking_weight across all files in the minimum_jerk config family."""
    # Point the config family at writable temp copies so the real configs are untouched.
    family = []
    for name in ("minimum_jerk.yaml", "minimum_jerk_val.yaml", "minimum_jerk_test.yaml"):
        p = tmp_path / name
        p.write_text("model_name: minimum_jerk\nmodel:\n  tracking_weight: 1.0e-2\nsplit: val\n")
        family.append(str(p))
    monkeypatch.setattr(tmj, "_CONFIG_FAMILY", family)

    calls: list[float] = []
    monkeypatch.setattr(tmj, "run_evaluation", _make_fake_eval(calls))
    base = tmp_path / "base.yaml"
    base.write_text("model_name: minimum_jerk\nmodel:\n  tracking_weight: 1.0e-2\nsplit: val\n")
    monkeypatch.setattr(
        sys, "argv",
        ["tune_minimum_jerk.py", "--data-root", "artifacts/", "--config", str(base),
         "--summary", str(tmp_path / "mj.json"), "--output-dir", str(tmp_path / "eval"), "--write"],
    )
    tmj.main()

    from trac.utils import load_yaml

    for rel in family:
        cfg = load_yaml(rel)
        assert cfg["model"]["tracking_weight"] == 1e-2


def test_help_smoke() -> None:
    """Verify tune_minimum_jerk.py --help exits cleanly and mentions tracking_weight."""
    import subprocess

    proc = subprocess.run(
        [sys.executable, "scripts/tune_minimum_jerk.py", "--help"],
        cwd=str(REPO),
        env={**__import__("os").environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "tracking_weight" in proc.stdout.lower()
