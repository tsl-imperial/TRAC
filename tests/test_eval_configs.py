# TRAC: Unit tests for eval configs.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from pathlib import Path

import yaml

MODELS = {
    "prior_only", "minimum_jerk", "kalman",
    "residual_mlp", "transformer_interp",
    "trajectron_pp_strict", "trajectron_pp_native",
    "mtrajrec_strict", "mtrajrec_native",
    "module1_stage1",
    "module12_stage2_geometric", "module12_stage2_ttc", "module12_stage2_dist",
    "module123_stage3", "module123_stage3_projected", "full_cascade_finetune", "full_cascade_finetune_projected",
}


def test_val_test_eval_configs_exist_and_have_split_fields() -> None:
    """Verify every model has val and test eval configs with required split and checkpoint fields."""
    for model in MODELS:
        for split in ("val", "test"):
            path = Path("configs/experiments") / f"{model}_{split}.yaml"
            assert path.exists(), path
            data = yaml.safe_load(path.read_text())
            assert data["model_name"] == model
            assert data["split"] == split
            assert data["splits_dir"] == "artifacts/splits"
            assert "checkpoint_path" in data


# Base (no-suffix) configs of the LEARNED baselines are TRAINING configs. They must train on
# the train split — never the val split, which would leak val into baseline weights and give
# them ~5x less data than the cascade. Deterministic baselines (prior_only/minimum_jerk/kalman)
# are excluded: they do not train (kalman is tuned on val by tune_kalman.py by design).
TRAINED_BASELINE_BASE_CONFIGS = {
    "residual_mlp", "transformer_interp",
    "trajectron_pp_strict", "trajectron_pp_native",
    "mtrajrec_strict", "mtrajrec_native",
}


def test_trained_baseline_base_configs_train_on_train_split() -> None:
    """Verify base configs for learned baselines train exclusively on the train split."""
    for model in TRAINED_BASELINE_BASE_CONFIGS:
        path = Path("configs/experiments") / f"{model}.yaml"
        assert path.exists(), path
        data = yaml.safe_load(path.read_text())
        assert data["split"] == "train", (
            f"{model}.yaml must train on 'train' (got {data.get('split')!r}); "
            "a val split here trains the baseline on the validation set."
        )
