# TRAC: Crash-safety ordering test for the deterministic tune scripts (must-fix #3).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Crash-safety ordering test for the deterministic tune scripts (must-fix #3).

On the ``--write`` path both ``tune_kalman.py`` and ``tune_minimum_jerk.py`` must
call ``_lock_value`` BEFORE writing the evidence JSON via ``dump_json``. The
evidence presence is the dispatcher's tuning gate, so if a crash landed between
the evidence write and the config lock the next run would skip tuning and
silently evaluate the un-tuned default. Writing evidence LAST guarantees that
evidence-present implies the lock already succeeded.

Offline and CPU-only: ``run_evaluation`` is stubbed so no real eval, data, or GPU
is touched.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import tune_kalman as tk  # noqa: E402
import tune_minimum_jerk as tmj  # noqa: E402


class _FakeRecord:
    def __init__(self, metrics: dict[str, float]) -> None:
        """Store synthetic evaluation metrics on the stub record.

        Args:
            metrics: Metric name-to-value mapping.
        """
        self.metrics = metrics


def _stub_eval(
    _cfg: dict[str, Any],
    *,
    output_path: Path | str | None = None,
    device: str | None = None,
    dataset_root: Path | str | None = None,
    **kwargs: Any,
) -> _FakeRecord:
    """Return a constant-metric stub evaluation record for crash-safety ordering tests.

    Args:
        _cfg: Unused evaluation configuration dictionary.
        output_path: Unused output path argument.
        device: Unused compute device specification.
        dataset_root: Unused dataset root path.
        **kwargs: Additional unused keyword arguments.

    Returns:
        Stub ``_FakeRecord`` carrying finite ADE and FDE metrics.
    """
    # Constant finite metric so a non-None best exists and the grid sweep is instant.
    return _FakeRecord({"ade_xy": 0.1, "fde_xy": 0.15})


def _run_and_record_order(
    module: Any, argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Invoke module.main() on the --write path, recording lock vs dump order.

    Args:
        module: Tuning script module exposing ``main``, ``_lock_value``, and ``dump_json``.
        argv: Synthetic CLI argument vector assigned to ``sys.argv``.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Ordered list of ``"lock"`` and ``"dump"`` events observed during execution.
    """
    order: list[str] = []

    monkeypatch.setattr(module, "run_evaluation", _stub_eval)

    real_lock = module._lock_value

    def recording_lock(*args: Any, **kwargs: Any) -> Any:
        """Record a lock event and forward to the module's real ``_lock_value``.

        Args:
            *args: Positional arguments forwarded to ``_lock_value``.
            **kwargs: Keyword arguments forwarded to ``_lock_value``.

        Returns:
            Result returned by ``real_lock``.
        """
        order.append("lock")
        # Preserve the real return shape (a list of written paths). The config
        # family points at temp copies so the real configs are untouched.
        return real_lock(*args, **kwargs)

    monkeypatch.setattr(module, "_lock_value", recording_lock)

    def recording_dump(*args: Any, **kwargs: Any) -> None:
        """Record a dump event without writing the evidence JSON file.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.
        """
        order.append("dump")

    monkeypatch.setattr(module, "dump_json", recording_dump)

    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return order


def test_minimum_jerk_locks_before_evidence_dump(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify tune_minimum_jerk locks configs before writing the evidence JSON."""
    # Writable temp config family so the lock writes harmless copies.
    family = []
    for name in ("minimum_jerk.yaml", "minimum_jerk_val.yaml", "minimum_jerk_test.yaml"):
        p = tmp_path / name
        p.write_text("model_name: minimum_jerk\nmodel:\n  tracking_weight: 1.0e-2\nsplit: val\n")
        family.append(str(p))
    monkeypatch.setattr(tmj, "_CONFIG_FAMILY", family)

    base = tmp_path / "base.yaml"
    base.write_text("model_name: minimum_jerk\nmodel:\n  tracking_weight: 1.0e-2\nsplit: val\n")
    argv = [
        "tune_minimum_jerk.py", "--data-root", str(tmp_path), "--config", str(base),
        "--summary", str(tmp_path / "mj.json"), "--output-dir", str(tmp_path / "eval"),
        "--write",
    ]
    order = _run_and_record_order(tmj, argv, monkeypatch)

    assert order == ["lock", "dump"], f"expected lock before evidence dump, got {order}"


def test_kalman_locks_before_evidence_dump(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify tune_kalman locks configs before writing the evidence JSON."""
    family = []
    for name in ("kalman.yaml", "kalman_val.yaml", "kalman_test.yaml"):
        p = tmp_path / name
        p.write_text(
            "model_name: kalman\nmodel:\n  Q_scale_vehicle: 0.1\n"
            "  R_endpoint: 1.0e-6\n  P_init_scale: 1.0\nsplit: val\n"
        )
        family.append(str(p))
    monkeypatch.setattr(tk, "_CONFIG_FAMILY", family)

    base = tmp_path / "base.yaml"
    base.write_text(
        "model_name: kalman\nmodel:\n  Q_scale_vehicle: 0.1\n"
        "  R_endpoint: 1.0e-6\n  P_init_scale: 1.0\nsplit: val\n"
    )
    argv = [
        "tune_kalman.py", "--data-root", str(tmp_path), "--config", str(base),
        "--summary", str(tmp_path / "kal.json"), "--output-dir", str(tmp_path / "eval"),
        "--write",
    ]
    order = _run_and_record_order(tk, argv, monkeypatch)

    assert order == ["lock", "dump"], f"expected lock before evidence dump, got {order}"
