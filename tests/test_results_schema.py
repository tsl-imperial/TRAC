# TRAC: Unit tests for results schema.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from trac.reporting import ResultsRecord


def test_results_record_to_dict_shape() -> None:
    """Verify that ResultsRecord.to_dict emits the expected v1.1.0 schema keys."""
    record = ResultsRecord(split="val", model_name="baseline")
    payload = record.to_dict()
    assert payload["split"] == "val"
    assert payload["model_name"] == "baseline"
    assert payload["schema_version"] == "1.1.0"
    assert set(payload) == {
        "split",
        "model_name",
        "schema_version",
        "metrics",
        "physics_metrics",
        "runtime_metrics",
        "proxy_metrics",
        "case_ids",
        "notes",
        "per_class",
        "per_scene_type",
        "seven_channel_metrics",
    }
    assert payload["seven_channel_metrics"] is None


def test_results_record_per_class_per_scene_type_fields() -> None:
    """Verify that per_class and per_scene_type mappings survive to_dict serialisation."""
    record = ResultsRecord(
        split="val",
        model_name="test",
        per_class={0: {"ade_xy": 1.0}},
        per_scene_type={"conflict": {"ade_xy": 2.0}, "non_conflict": {"ade_xy": 0.5}},
    )
    d = record.to_dict()
    assert d["per_class"] == {0: {"ade_xy": 1.0}}
    assert d["per_scene_type"]["conflict"]["ade_xy"] == 2.0
