# TRAC: run_evaluation / evaluate.py honor an explicit split override, decoupling the EVALUATION.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""run_evaluation / evaluate.py honor an explicit split override, decoupling the EVALUATION
split from the TRAINING split carried in the config.

These use the data-free scaffold path (no data_root -> a scaffold ResultsRecord whose split
label reflects the effective split), so they need no preprocessed artifacts.
"""

from __future__ import annotations

import pytest

from scripts.evaluate import run_evaluation


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_split_override_wins_over_config() -> None:
    """Verify an explicit split argument overrides the split field in the config."""
    # Config says train (the training split); explicit override scores on val.
    record = run_evaluation({"model_name": "prior_only", "split": "train"}, split="val")
    assert record.split == "val"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_split_defaults_to_config_when_no_override() -> None:
    """Verify evaluation uses the config split when no explicit override is supplied."""
    record = run_evaluation({"model_name": "prior_only", "split": "test"})
    assert record.split == "test"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_split_defaults_to_val_when_absent() -> None:
    """Verify evaluation defaults to the val split when neither config nor override sets one."""
    record = run_evaluation({"model_name": "prior_only"})
    assert record.split == "val"
