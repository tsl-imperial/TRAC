# TRAC: Behaviour-preserving equivalence test for the run_training extraction (H2, slice 3a).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Behaviour-preserving equivalence test for the run_training extraction (H2, slice 3a).

A deterministic micro-fixture (fixed seed, num_workers=0, ~4 in-memory samples,
max_epochs = early-stop patience + 2) exercises the early-stop branch. The golden
``tests/fixtures/run_training_equiv_golden.json`` is captured against the CURRENT
(pre-refactor) ``main()`` epoch loop via ``capture_golden`` and committed in the
same slice, so the test compares ``run_training`` to the PRE-REFACTOR reference,
never to itself (the tautology that proves nothing). Comparison is within a tight
``rtol`` because float reductions are order-sensitive, not bitwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "run_training_equiv_golden.json"

RTOL = 1e-5
ATOL = 1e-7


# --- shared micro-fixture (no scripts.train import at module top) ----------

def _tiny_config() -> dict[str, Any]:
    """Return a minimal training configuration for equivalence testing.

    Returns:
        Dictionary of configuration parameters for a 4-epoch stage-1 run.
    """
    return {
        "model_name": "module1_stage1",
        "stage": "stage1",
        "seed": 0,
        "device": "cpu",
        "num_epochs": 4,            # early-stop patience (2) + 2
        "save_every": 0,
        "early_stopping": {"enabled": True, "patience": 2, "min_delta": 1e-4, "metric": "total"},
        "inputs": {"use_context": False},
        "optimizer": {"name": "adam", "lr": 1e-3},
        "objective": ["ade_xy"],
    }


def _fixture_batches() -> list[dict[str, Any]]:
    """Two batches of 2 samples (~4), built with a LOCAL generator so the global
    RNG (which seeds model init) is untouched.

    Returns:
        List of synthetic batch dictionaries for training and validation.
    """
    import torch

    gen = torch.Generator().manual_seed(1234)
    batch_size, seq_len = 2, 10
    batches = []
    for _ in range(2):
        prior = torch.randn(batch_size, seq_len, 2, generator=gen)
        target = prior + 0.1 * torch.randn(batch_size, seq_len, 2, generator=gen)
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
        dt = torch.full((batch_size,), 0.04)
        batches.append({
            "ego_prior_xy": prior,
            "ego_positions_xy": target,
            "ego_mask": mask,
            "dt": dt,
        })
    return batches


def _install_fake_loader(monkeyish: Any, batches: list[dict[str, Any]]) -> None:
    """Replace scripts.train._build_dataloader with a fixture-returning stub.

    ``monkeyish`` is either a pytest monkeypatch object or a simple shim exposing
    ``setattr`` (used by capture_golden, which has no pytest fixture).

    Args:
        monkeyish: Patching object exposing ``setattr``.
        batches: Prebuilt synthetic batches returned by the fake dataloader.
    """
    from scripts import train as train_mod

    def fake_build_dataloader(
        config: dict[str, Any],
        data_root: Path | str,
        device: Any,
        *,
        split: str | None = None,
        shuffle: bool = True,
        num_workers: int | None = None,
        persistent_workers: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Return shallow copies of the synthetic fixture batches.

        Args:
            config: Unused training configuration.
            data_root: Unused dataset root path.
            device: Unused target device.
            split: Unused split name.
            shuffle: Unused shuffle flag.
            num_workers: Unused worker count.
            persistent_workers: Unused persistent worker flag.

        Returns:
            List of copied synthetic batch dictionaries.
        """
        return [dict(b) for b in batches]

    monkeyish.setattr(train_mod, "_build_dataloader", fake_build_dataloader)


class _Patcher:
    """Minimal setattr/undo shim so capture_golden can patch without pytest."""

    def __init__(self) -> None:
        """Initialise the empty undo stack."""
        self._undo = []

    def setattr(self, obj: Any, name: str, value: Any) -> None:
        """Record the previous attribute value and overwrite it on ``obj``.

        Args:
            obj: Target object to patch.
            name: Attribute name on ``obj``.
            value: Replacement attribute value.
        """
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def restore(self) -> None:
        """Restore all patched attributes in reverse order."""
        for obj, name, value in reversed(self._undo):
            setattr(obj, name, value)


def _train_log_view(log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project each epoch entry to the equivalence-relevant fields.

    Args:
        log: Raw epoch log records loaded from ``train_log.json``.

    Returns:
        List of filtered epoch dictionaries for golden comparison.
    """
    view = []
    for entry in log:
        view.append({
            "epoch": entry.get("epoch"),
            "num_batches": entry.get("num_batches"),
            "metrics": entry.get("metrics", {}),
            "val_metrics": entry.get("val_metrics", {}),
            "early_stopping": entry.get("early_stopping", {}),
        })
    return view


def capture_golden(out_path: Path = GOLDEN) -> list[dict[str, Any]]:
    """Run the CURRENT main() loop on the micro-fixture and write the golden.

    Run this ONCE pre-refactor to seed the golden, then commit it. It invokes
    scripts.train.main() (the inline loop pre-refactor; the run_training call
    post-refactor), so it stays valid either way, but the test only ever LOADS
    the committed file.

    Args:
        out_path: Destination JSON file for the captured golden log.

    Returns:
        Filtered epoch log view written to ``out_path``.
    """
    import tempfile

    from scripts import train as train_mod

    batches = _fixture_batches()
    patcher = _Patcher()
    _install_fake_loader(patcher, batches)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _tiny_config()
            cfg_path = Path(tmp) / "tiny.yaml"
            import yaml
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            out_dir = Path(tmp) / "run"
            old_argv = sys.argv
            sys.argv = [
                "train.py", str(cfg_path),
                "--data-root", "unused",
                "--output-dir", str(out_dir),
                "--device", "cpu",
            ]
            try:
                train_mod.main()
            finally:
                sys.argv = old_argv
            log = json.loads((out_dir / "train_log.json").read_text())
    finally:
        patcher.restore()

    view = _train_log_view(log)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(view, indent=2, sort_keys=True))
    return view


# --- numeric comparison ----------------------------------------------------

def _close(a: Any, b: Any, path: str = "") -> None:
    """Recursively assert that two nested JSON-like structures match within tolerances.

    Args:
        a: Observed value.
        b: Expected reference value.
        path: Dotted path prefix for diagnostic assertion messages.
    """
    if isinstance(a, dict):
        assert isinstance(b, dict), f"type mismatch at {path}: {type(a)} vs {type(b)}"
        assert set(a) == set(b), f"key mismatch at {path}: {set(a)} vs {set(b)}"
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"length mismatch at {path}: {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool):
        assert a == b, f"bool mismatch at {path}: {a} vs {b}"
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert abs(float(a) - float(b)) <= ATOL + RTOL * abs(float(b)), f"value mismatch at {path}: {a} vs {b}"
    else:
        assert a == b, f"mismatch at {path}: {a!r} vs {b!r}"


# --- the equivalence test --------------------------------------------------

def test_run_training_matches_pre_refactor_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that run_training reproduces the committed pre-refactor golden log."""
    import torch

    from scripts.train import (  # imported inside the test: absent pre-refactor
        build_model_from_config,
        make_training_plan,
        run_training,
        seed_everything,
    )

    assert GOLDEN.exists(), (
        "Missing golden fixture. Capture it against the PRE-REFACTOR loop with "
        "`python -c 'from tests.test_run_training_equiv import capture_golden; capture_golden()'` "
        "and commit it in this slice."
    )
    golden = json.loads(GOLDEN.read_text())

    batches = _fixture_batches()
    _install_fake_loader(monkeypatch, batches)

    config = _tiny_config()
    out_dir = tmp_path / "run"
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(config["seed"])
    model = build_model_from_config(config)
    plan = make_training_plan(config)
    result = run_training(
        model, plan, config, "unused", torch.device("cpu"), out_dir,
        num_epochs=config["num_epochs"], smoke_batch_cap=None, provenance=None,
    )

    log = json.loads((out_dir / "train_log.json").read_text())
    view = _train_log_view(log)

    # 1) train_log.json reproduces the pre-refactor golden within rtol.
    _close(view, golden, "train_log")

    # 2) the returned result dict is consistent with the golden.
    assert set(result) >= {"best_val_metrics", "final_epoch", "best_ckpt_path", "stopped_early"}
    expected_stopped = len(golden) < config["num_epochs"]
    assert result["stopped_early"] == expected_stopped
    expected_final_epoch = (golden[-1]["epoch"] + 1) if expected_stopped else config["num_epochs"]
    assert result["final_epoch"] == expected_final_epoch

    # best_val_metrics tracks the val metrics at the epoch whose val total last
    # improved by more than min_delta, which is exactly the early-stop "best"
    # recorded in the golden (NOT the naive global min, which ignores min_delta).
    expected_best = golden[-1]["early_stopping"]["best"]
    assert abs(float(result["best_val_metrics"]["total"]) - expected_best) <= ATOL + RTOL * abs(expected_best)


if __name__ == "__main__":
    # Allow `python tests/test_run_training_equiv.py` to (re)capture the golden.
    capture_golden()
    print(f"wrote golden to {GOLDEN}")
