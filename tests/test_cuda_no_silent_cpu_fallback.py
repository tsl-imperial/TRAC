# TRAC: Regression tests: a CUDA request must never degrade silently to CPU.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Regression tests: a CUDA request must never degrade silently to CPU.

Incident 2026-07-31/08-01. GPU 0 fell off the bus mid-run and took NVML down
box-wide, so ``torch.cuda.is_available()`` returned False for every subsequent
process. ``scripts/train.py`` already carried a guard for exactly this case, but
it compared ``requested_device == "cuda"`` while every dispatcher path passes an
INDEXED device (``--device cuda:0``). ``"cuda:0" == "cuda"`` is False, so the
guard was skipped, ``assign_device`` fell through to its CPU branch, and a sweep
cell ground away on CPU for 31 hours at ~174 s/batch (versus ~1.4 s on GPU)
before anyone noticed. Nothing in the logs said "this is wrong" beyond a single
``device=cpu`` line in the header.

The contract these tests pin: if the caller asked for cuda in ANY form and CUDA
is unavailable, ``main`` raises ``SystemExit`` before doing any work. An explicit
``cpu`` request, or no request at all, keeps the existing fallback behaviour.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.train as train_mod


def _minimal_config(tmp_path: Path) -> Path:
    """Write a minimal config that load_training_config accepts before the device guard runs.

    Args:
        tmp_path: Temporary directory in which to write cfg.yaml.

    Returns:
        Path to the generated YAML config file.
    """
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"model_name": "prior_only", "seed": 0}), encoding="utf-8")
    return cfg_path


@pytest.mark.parametrize("requested", ["cuda", "cuda:0", "cuda:1"])
def test_cuda_request_refuses_when_cuda_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    """Every cuda spelling must refuse. 'cuda:0' is the one the dispatchers actually send."""
    cfg_path = _minimal_config(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys, "argv", ["train.py", "--config", str(cfg_path), "--device", requested]
    )

    with pytest.raises(SystemExit) as excinfo:
        train_mod.main()

    message = str(excinfo.value)
    assert requested in message, "the refusal must name the device that was actually requested"
    assert "Refusing to fall back to CPU" in message


def test_explicit_cpu_request_is_not_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--device cpu is a legitimate choice and must not trip the cuda guard.

    With no data_root the run writes its plan and initial checkpoint and returns,
    so reaching the end of main() without SystemExit is the pass condition.
    """
    cfg_path = _minimal_config(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--config", str(cfg_path), "--device", "cpu",
         "--output-dir", str(tmp_path / "out_cpu")],
    )

    train_mod.main()  # must not raise


def test_no_device_request_is_not_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting the device entirely keeps the historical auto-select behaviour."""
    cfg_path = _minimal_config(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--config", str(cfg_path), "--output-dir", str(tmp_path / "out_auto")],
    )

    train_mod.main()  # must not raise
