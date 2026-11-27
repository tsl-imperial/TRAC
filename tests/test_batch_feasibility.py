# TRAC: Tests for the hp_sweep batch-feasibility probe (spec 12, slice 2).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the hp_sweep batch-feasibility probe (spec 12, slice 2).

CPU-only: the probe subprocess is mocked for the filtering logic, and a single
real `--self-check` subprocess proves the child resolves `scripts.train` under
the parent-pinned env (N1). No CUDA required.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from trac.calibration import hp_sweep

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pinned_env() -> dict[str, str]:
    """Return the current environment with PYTHONPATH pinned to src and repo root.

    Returns:
        Environment dictionary suitable for spawning probe subprocesses.
    """
    return {**os.environ, "PYTHONPATH": "src" + os.pathsep + str(REPO_ROOT)}


# --- filtering logic (mocked child) ----------------------------------------

def test_cpu_no_cuda_returns_candidates_unfiltered(monkeypatch: pytest.MonkeyPatch) -> None:
    """When no CUDA memory cap exists, all candidate batch sizes are returned unchanged."""
    monkeypatch.setattr(hp_sweep, "_device_memory_cap", lambda device, margin: None)
    out = hp_sweep.feasible_batches({}, "artifacts/", "cpu", [32, 64, 128, 256])
    assert out == [32, 64, 128, 256]


def test_cap_drops_oversize_keeps_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Candidate batch sizes whose probed peak exceeds the memory cap are filtered out."""
    monkeypatch.setattr(hp_sweep, "_device_memory_cap", lambda device, margin: 1000.0)
    peaks = {32: 500, 64: 900, 128: 1500, 256: 3000}

    def fake_probe(
        config_path: str,
        data_root: str,
        batch: int,
        margin_frac: float,
        scan_k: int,
        env: dict[str, str],
        device: str | None,
    ) -> dict[str, Any]:
        """Return a mock probe result with predetermined peak memory usage.

        Args:
            config_path: Path to the experiment configuration file.
            data_root: Root directory for dataset artifacts.
            batch: Candidate batch size being probed.
            margin_frac: Memory safety margin fraction.
            scan_k: Number of scan steps for the probe.
            env: Environment variables passed to the subprocess.
            device: Target device string or None.

        Returns:
            Mock probe result dictionary with peak reserved bytes.
        """
        return {"batch": batch, "peak_reserved_bytes": peaks[batch], "ok": True, "source": "mock"}

    monkeypatch.setattr(hp_sweep, "_run_probe", fake_probe)
    out = hp_sweep.feasible_batches(
        {"_config_path": "cfg.yaml"}, "artifacts/", "cuda:0", [32, 64, 128, 256]
    )
    assert out == [32, 64]


def test_floor_always_attempted_even_if_not_in_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """The minimum floor batch size is always probed even if omitted from candidates."""
    monkeypatch.setattr(hp_sweep, "_device_memory_cap", lambda device, margin: 1_000_000.0)
    seen: list[int] = []

    def fake_probe(
        config_path: str,
        data_root: str,
        batch: int,
        margin_frac: float,
        scan_k: int,
        env: dict[str, str],
        device: str | None,
    ) -> dict[str, Any]:
        """Record each probed batch size and return a passing mock result.

        Args:
            config_path: Path to the experiment configuration file.
            data_root: Root directory for dataset artifacts.
            batch: Candidate batch size being probed.
            margin_frac: Memory safety margin fraction.
            scan_k: Number of scan steps for the probe.
            env: Environment variables passed to the subprocess.
            device: Target device string or None.

        Returns:
            Mock probe result dictionary indicating minimal memory usage.
        """
        seen.append(batch)
        return {"batch": batch, "peak_reserved_bytes": 1, "ok": True, "source": "mock"}

    monkeypatch.setattr(hp_sweep, "_run_probe", fake_probe)
    out = hp_sweep.feasible_batches({"_config_path": "cfg.yaml"}, "artifacts/", "cuda:0", [64, 128])
    assert 32 in seen  # floor probed even though candidates were [64, 128]
    assert 32 in out


def test_all_oom_never_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """If every probed batch size OOMs, feasible_batches falls back to the floor batch size."""
    monkeypatch.setattr(hp_sweep, "_device_memory_cap", lambda device, margin: 100.0)

    def fake_probe(
        config_path: str,
        data_root: str,
        batch: int,
        margin_frac: float,
        scan_k: int,
        env: dict[str, str],
        device: str | None,
    ) -> dict[str, Any]:
        """Return an out-of-memory failure payload for any probed batch size.

        Args:
            config_path: Path to the experiment configuration file.
            data_root: Root directory for dataset artifacts.
            batch: Candidate batch size being probed.
            margin_frac: Memory safety margin fraction.
            scan_k: Number of scan steps for the probe.
            env: Environment variables passed to the subprocess.
            device: Target device string or None.

        Returns:
            Mock probe failure dictionary with reason set to oom.
        """
        return {"batch": batch, "ok": False, "reason": "oom"}

    monkeypatch.setattr(hp_sweep, "_run_probe", fake_probe)
    out = hp_sweep.feasible_batches({"_config_path": "cfg.yaml"}, "artifacts/", "cuda:0", [32, 64])
    assert out == [32]  # floor fallback, never empty


def test_import_error_raises_not_silent_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-OOM probe failures such as import_error raise RuntimeError instead of falling back."""
    monkeypatch.setattr(hp_sweep, "_device_memory_cap", lambda device, margin: 1_000_000.0)

    def fake_probe(
        config_path: str,
        data_root: str,
        batch: int,
        margin_frac: float,
        scan_k: int,
        env: dict[str, str],
        device: str | None,
    ) -> dict[str, Any]:
        """Return an import_error probe failure payload.

        Args:
            config_path: Path to the experiment configuration file.
            data_root: Root directory for dataset artifacts.
            batch: Candidate batch size being probed.
            margin_frac: Memory safety margin fraction.
            scan_k: Number of scan steps for the probe.
            env: Environment variables passed to the subprocess.
            device: Target device string or None.

        Returns:
            Mock probe failure dictionary with reason set to import_error.
        """
        return {"batch": batch, "ok": False, "reason": "import_error"}

    monkeypatch.setattr(hp_sweep, "_run_probe", fake_probe)
    with pytest.raises(RuntimeError, match="import_error"):
        hp_sweep.feasible_batches({"_config_path": "cfg.yaml"}, "artifacts/", "cuda:0", [32, 64])


def test_missing_config_path_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing _config_path in the config dict raises ValueError before probing."""
    monkeypatch.setattr(hp_sweep, "_device_memory_cap", lambda device, margin: 1000.0)
    with pytest.raises(ValueError, match="_config_path"):
        hp_sweep.feasible_batches({}, "artifacts/", "cuda:0", [32])


# --- probe output parsing + no-JSON-line guard -----------------------------

def test_parse_probe_output_picks_last_json_line() -> None:
    """Output parser selects the last valid JSON line from mixed stdout output."""
    stdout = 'some warning\n{"batch": 32, "ok": false}\n{"batch": 32, "peak_reserved_bytes": 5, "ok": true}\n'
    parsed = hp_sweep._parse_probe_output(stdout)
    assert parsed == {"batch": 32, "peak_reserved_bytes": 5, "ok": True}


def test_parse_probe_output_none_on_garbage() -> None:
    """Output parser returns None when stdout contains no valid JSON lines."""
    assert hp_sweep._parse_probe_output("no json here\nstill none\n") is None


def test_run_probe_raises_when_no_json_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Probe runner raises RuntimeError when the child process emits no JSON line."""
    class _Proc:
        stdout = "garbage with no json\n"
        stderr = "boom"
        returncode = 1

    monkeypatch.setattr(hp_sweep.subprocess, "run", lambda *a, **k: _Proc())
    with pytest.raises(RuntimeError, match="no JSON result line"):
        hp_sweep._run_probe("cfg.yaml", "artifacts/", 32, 0.9, 8, {}, None)


# --- real child subprocess (N1 env-resolution guard) -----------------------

def test_probe_self_check_resolves_scripts_train() -> None:
    """The REAL probe child must import scripts.train under the parent-pinned env."""
    proc = subprocess.run(
        [sys.executable, "-m", "trac.calibration._probe", "--self-check"],
        env=_pinned_env(),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"self-check failed: {proc.stdout}\n{proc.stderr}"
    assert '"import_ok": true' in proc.stdout


def test_probe_help_smoke() -> None:
    """Running the probe module with --help exits cleanly and prints usage."""
    proc = subprocess.run(
        [sys.executable, "-m", "trac.calibration._probe", "--help"],
        env=_pinned_env(),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "usage" in proc.stdout.lower()
