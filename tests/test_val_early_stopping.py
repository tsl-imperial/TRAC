# TRAC: Guard: training early-stops on a HELD-OUT VAL metric and ships the best-on-val checkpoint.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Guard: training early-stops on a HELD-OUT VAL metric and ships the best-on-val checkpoint.

Source-level guards (no data / GPU needed) so a future revert to train-loss early stopping,
or dropping the best-on-val checkpoint selection, fails here. The behavioral verification is
the `train.py --smoke` run, which logs `early_stopping.metric_split: "val"`.
"""

from __future__ import annotations

from pathlib import Path

_TRAIN = Path(__file__).resolve().parents[1] / "scripts" / "train.py"


def test_early_stopping_uses_held_out_val() -> None:
    """Verify train.py evaluates a held-out val split for early stopping and best checkpoint."""
    src = _TRAIN.read_text()
    # A val loader is built specifically for early stopping.
    assert 'split="val"' in src, "no held-out val loader built for early stopping"
    # The early-stopping value comes from the val pass, not the train-epoch average.
    assert "val_averaged.get(es_metric" in src, "early stopping not keyed on the val metric"
    assert '"metric_split": metric_split' in src, "metric split not recorded in the log"
    # checkpoint.pt is sourced from the best-on-val checkpoint, not the final epoch.
    assert "checkpoint_best.pt" in src, "best-on-val checkpoint not saved"
    assert "best_for_eval" in src, "checkpoint.pt not sourced from the best-on-val checkpoint"


def test_helpers_present() -> None:
    """Verify train.py defines _evaluate_epoch and split override on _build_dataloader."""
    src = _TRAIN.read_text()
    assert "def _evaluate_epoch(" in src, "no-grad val evaluation helper missing"
    assert "split: str | None = None" in src, "_build_dataloader lacks the split override"
