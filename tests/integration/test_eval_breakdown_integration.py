# TRAC: Integration test: per-class and per-scene-type breakdowns through the full eval pipeline.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Integration test: per-class and per-scene-type breakdowns through the full eval pipeline."""
from __future__ import annotations

import torch
import pytest


def test_eval_breakdown_fields_in_to_dict() -> None:
    """ResultsRecord with populated breakdowns round-trips through to_dict correctly."""
    from trac.reporting import ResultsRecord
    record = ResultsRecord(
        split="val",
        model_name="test",
        metrics={"ade_xy": 1.5, "fde_xy": 2.0},
        per_class={"0": {"ade_xy": 1.2, "fde_xy": 1.8}, "1": {"ade_xy": 1.8, "fde_xy": 2.2}},
        per_scene_type={"conflict": {"ade_xy": 2.0, "fde_xy": 2.5}, "non_conflict": {"ade_xy": 1.2, "fde_xy": 1.7}},
    )
    d = record.to_dict()
    assert d["per_class"]["0"]["ade_xy"] == pytest.approx(1.2)
    assert d["per_scene_type"]["conflict"]["ade_xy"] == pytest.approx(2.0)
    assert d["per_scene_type"]["non_conflict"]["ade_xy"] == pytest.approx(1.2)


def test_aggregate_by_class_matches_top_level_for_equal_classes() -> None:
    """Unweighted average of per-class ADE matches top-level ADE for balanced classes."""
    from trac.eval.breakdowns import aggregate_by_class
    ade = torch.tensor([1.0, 3.0, 2.0, 4.0])
    class_ids = torch.tensor([0, 0, 1, 1])
    result = aggregate_by_class({"ade_xy": ade}, class_ids)
    class_mean = (result[0]["ade_xy"] + result[1]["ade_xy"]) / 2
    assert abs(class_mean - float(ade.mean())) < 1e-5


def test_scene_type_and_class_breakdown_pipeline() -> None:
    """Full pipeline: compute scene types, aggregate breakdowns by class and scene type."""
    from trac.eval.breakdowns import (
        compute_scene_types, aggregate_by_class, aggregate_by_scene_type
    )
    B, T = 4, 25
    dt = 0.04
    ego_xy = torch.zeros(B, T, 2)

    # Samples 0,1: context approaching ego (closing speed > 0, TTC < 3s)
    # Samples 2,3: context diverging from ego (no conflict)
    ctx_approaching = torch.zeros(B, T, 2)
    for t in range(T):
        ctx_approaching[:2, t, 0] = 1.0 - t * dt   # approaching: distance shrinks
        ctx_approaching[2:, t, 0] = 1.0 + t * dt   # diverging: distance grows

    ego_mask = torch.ones(B, T, dtype=torch.bool)
    labels = compute_scene_types(ego_xy, [ctx_approaching], ego_mask, dt=dt)

    assert labels[0] == "conflict"
    assert labels[1] == "conflict"
    assert labels[2] == "non_conflict"
    assert labels[3] == "non_conflict"

    ade = torch.tensor([2.0, 1.5, 1.0, 0.8])
    class_ids = torch.tensor([0, 1, 0, 1])

    by_class = aggregate_by_class({"ade_xy": ade}, class_ids)
    assert 0 in by_class and 1 in by_class

    by_scene = aggregate_by_scene_type({"ade_xy": ade}, labels)
    assert "conflict" in by_scene and "non_conflict" in by_scene
    # Conflict: samples 0,1 -> ade mean = (2.0+1.5)/2 = 1.75
    assert abs(by_scene["conflict"]["ade_xy"] - 1.75) < 1e-4
    # Non-conflict: samples 2,3 -> ade mean = (1.0+0.8)/2 = 0.9
    assert abs(by_scene["non_conflict"]["ade_xy"] - 0.9) < 1e-4
