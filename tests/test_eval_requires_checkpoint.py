# TRAC: Regression tests: evaluate.py must refuse to score a learned model checkpoint-free.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Regression tests: evaluate.py must refuse to score a learned model checkpoint-free.

Incident this pins (2026-08-04): ``_load_checkpoint`` returns silently when
``checkpoint_path`` is absent, so evaluating a base config produced a
randomly-initialised model's metrics in a file that looked exactly like a real
result. ``artifacts/baselines/residual_mlp_val.json`` carries
``notes.checkpoint_path == "none"`` and ADE 5.9475 while the same model's trained
seeds score 4.62-4.66.

An earlier fix enumerated the GUARDED names and missed ``module12_stage2_geometric``
and ``full_cascade_finetune_projected`` (the projected headline row) while listing
``module12_stage2``, which no config uses. The guard is therefore a whitelist of the
models that legitimately run checkpoint-free, so anything new is guarded by default.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "scripts"))

from evaluate import CHECKPOINT_FREE_MODELS, run_evaluation  # noqa: E402


# Every learned model_name that appears in configs/experiments/. The two marked below
# are the ones the previous enumeration let through.
LEARNED_MODEL_NAMES = [
    "module1_stage1",
    "module12_stage2_geometric",  # bypassed the old guard
    "module12_stage2_ttc",
    "module12_stage2_dist",
    "module123_stage3",
    "module123_stage3_projected",
    "full_cascade_finetune",
    "full_cascade_finetune_projected",  # bypassed the old guard; the projected headline row
    "residual_mlp",
    "transformer_interp",
    "trajectron_pp_strict",
    "trajectron_pp_native",
    "mtrajrec_strict",
    "mtrajrec_native",
]


@pytest.mark.parametrize("model_name", LEARNED_MODEL_NAMES)
def test_learned_model_without_checkpoint_is_refused(model_name: str) -> None:
    """Verify evaluating a learned model without a checkpoint_path raises ValueError."""
    with pytest.raises(ValueError, match="requires a checkpoint_path"):
        run_evaluation({"model_name": model_name, "split": "val"}, split="val")


@pytest.mark.parametrize("model_name", sorted(CHECKPOINT_FREE_MODELS))
def test_checkpoint_free_models_still_evaluate(model_name: str) -> None:
    """Verify non-parametric checkpoint-free models evaluate without a checkpoint."""
    # prior_only / minimum_jerk / kalman carry no learned weights, so a checkpoint-free
    # eval is meaningful for them and must not regress.
    record = run_evaluation({"model_name": model_name, "split": "val"}, split="val")
    assert record.split == "val"


def test_declared_but_absent_checkpoint_is_refused(tmp_path: Path) -> None:
    """Verify a declared checkpoint_path that does not exist on disk raises FileNotFoundError."""
    # A dead checkpoint_path must fail loudly rather than load nothing and score an
    # untrained model. The shipped *_val.yaml / *_test.yaml cascade configs point at
    # checkpoints/<stage>/checkpoint.pt, which does not exist in the repo.
    missing = tmp_path / "nope.pt"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_evaluation(
            {"model_name": "module1_stage1", "checkpoint_path": str(missing), "split": "val"},
            split="val",
        )


def test_guard_precedes_dataset_work() -> None:
    """Verify the missing-checkpoint guard fires before dataset loading."""
    # The guard must fire without a data_root: it is checked before the dataset build so a
    # misconfigured sweep fails on the offending config rather than after building a
    # dataset per model. Passing no dataset_root would otherwise return a scaffold record.
    with pytest.raises(ValueError, match="requires a checkpoint_path"):
        run_evaluation({"model_name": "full_cascade_finetune"}, split="test")
