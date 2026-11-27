# TRAC: Unit tests for train eval cli.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from pathlib import Path
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from scripts.train import build_model_from_config, load_training_config, make_training_plan
from scripts.evaluate import load_eval_config
from scripts.run_baseline_suite import aggregate_baseline_results
from trac.reporting import ResultsRecord

CONFIGS = WORKSPACE / "configs" / "experiments"


def test_all_expected_configs_load_and_build() -> None:
    """Verify that all expected experiment YAML configs load and build valid models."""
    config_names = [
        "prior_only.yaml",
        "minimum_jerk.yaml",
        "residual_mlp.yaml",
        "trajectron_pp_strict.yaml",
        "trajectron_pp_native.yaml",
        "mtrajrec_strict.yaml",
        "mtrajrec_native.yaml",
        "module1_stage1.yaml",
        "module12_stage2_geometric.yaml",
        "module12_stage2_spatiotemporal_ttc.yaml",
        "module12_stage2_spatiotemporal_distance.yaml",
        "module123_stage3.yaml",
        "full_cascade_finetune.yaml",
        "module123_stage3_projected.yaml",
        "full_cascade_finetune_projected.yaml",
    ]
    for name in config_names:
        path = CONFIGS / name
        config = load_training_config(path)
        assert build_model_from_config(config) is not None
        assert make_training_plan(config).model_name
        assert load_eval_config(path)["model_name"]


def test_scaffold_results_record_has_breakdown_keys() -> None:
    """Verify that make_results_record exposes per_class and per_scene_type keys."""
    from scripts.evaluate import make_results_record
    record = make_results_record("test_model", {})
    d = record.to_dict()
    assert "per_class" in d
    assert "per_scene_type" in d
    assert d["per_class"] is None
    assert d["per_scene_type"] is None


def test_baseline_aggregation_helper() -> None:
    """Verify baseline result aggregation helper."""
    baseline_payload = aggregate_baseline_results([ResultsRecord(split="val", model_name="prior_only")])
    assert baseline_payload["models"] == ["prior_only"]
