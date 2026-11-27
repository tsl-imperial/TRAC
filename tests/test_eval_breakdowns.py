# TRAC: Unit tests for eval breakdowns.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.eval.breakdowns import (
    aggregate_by_class,
    aggregate_by_scene_type,
    aggregate_emissions_by_class,
    aggregate_safety_by_class,
    compute_scene_types,
)


def test_aggregate_by_class_basic() -> None:
    """Verify aggregate_by_class computes per-class means accurately."""
    metric_values = {"ade": torch.tensor([1.0, 2.0, 3.0, 4.0])}
    class_ids = torch.tensor([0, 0, 1, 1])
    result = aggregate_by_class(metric_values, class_ids)
    assert set(result.keys()) == {0, 1}
    assert abs(result[0]["ade"] - 1.5) < 1e-6
    assert abs(result[1]["ade"] - 3.5) < 1e-6


def test_aggregate_by_class_weighted_combination() -> None:
    """Verify balanced class means average to the global mean."""
    metric_values = {"ade": torch.tensor([1.0, 3.0, 2.0, 4.0])}
    class_ids = torch.tensor([0, 0, 1, 1])
    result = aggregate_by_class(metric_values, class_ids)
    mean_of_class_means = (result[0]["ade"] + result[1]["ade"]) / 2.0
    global_mean = float(metric_values["ade"].mean())
    assert abs(mean_of_class_means - global_mean) < 1e-6


def test_aggregate_by_class_empty_class_absent() -> None:
    """Verify classes with no samples are omitted from the aggregated dictionary."""
    metric_values = {"ade": torch.tensor([1.0, 2.0])}
    class_ids = torch.tensor([0, 0])
    result = aggregate_by_class(metric_values, class_ids)
    assert 1 not in result
    assert 0 in result


def test_aggregate_by_scene_type_basic() -> None:
    """Verify aggregate_by_scene_type groups metrics by conflict and non-conflict labels."""
    metric_values = {"ade": torch.tensor([1.0, 2.0, 3.0, 4.0])}
    scene_types = ["conflict", "non_conflict", "conflict", "non_conflict"]
    result = aggregate_by_scene_type(metric_values, scene_types)
    assert set(result.keys()) == {"conflict", "non_conflict"}
    assert abs(result["conflict"]["ade"] - 2.0) < 1e-6
    assert abs(result["non_conflict"]["ade"] - 3.0) < 1e-6


def test_aggregate_by_scene_type_all_same() -> None:
    """Verify aggregate_by_scene_type returns a single key when all scenes share one label."""
    metric_values = {"ade": torch.tensor([1.0, 2.0, 3.0])}
    scene_types = ["conflict", "conflict", "conflict"]
    result = aggregate_by_scene_type(metric_values, scene_types)
    assert set(result.keys()) == {"conflict"}
    assert abs(result["conflict"]["ade"] - 2.0) < 1e-6


def test_compute_scene_types_no_context() -> None:
    """Verify scenes without context agents are labelled non_conflict."""
    ego = torch.zeros(3, 10, 2)
    mask = torch.ones(3, 10, dtype=torch.bool)
    labels = compute_scene_types(ego, [], mask)
    assert labels == ["non_conflict", "non_conflict", "non_conflict"]


def test_compute_scene_types_approaching_context() -> None:
    """Verify an approaching context agent with low TTC produces a conflict label."""
    # Context starts 2m away and approaches at 1 m/s. dt=0.04 so per step = 0.04m.
    # TTC at t=0: dist=2.0, closing_speed=1.0 → TTC=2.0s < 3.0s → conflict
    B, T = 2, 10
    ego = torch.zeros(B, T, 2)
    # context x starts at 2.0 and decreases by 0.04 each step (closing at 1 m/s)
    ctx_x = torch.tensor([2.0 - 0.04 * t for t in range(T)]).unsqueeze(0).unsqueeze(-1).expand(B, T, 1)
    ctx = torch.cat([ctx_x, torch.zeros(B, T, 1)], dim=-1)
    mask = torch.ones(B, T, dtype=torch.bool)
    labels = compute_scene_types(ego, [ctx], mask, dt=0.04)
    assert all(l == "conflict" for l in labels)


def test_compute_scene_types_diverging_context() -> None:
    """Verify a diverging context agent produces a non_conflict label."""
    B, T = 2, 10
    ego = torch.zeros(B, T, 2)
    # context moves away from ego
    ctx_x = torch.tensor([2.0 + 0.04 * t for t in range(T)]).unsqueeze(0).unsqueeze(-1).expand(B, T, 1)
    ctx = torch.cat([ctx_x, torch.zeros(B, T, 1)], dim=-1)
    mask = torch.ones(B, T, dtype=torch.bool)
    labels = compute_scene_types(ego, [ctx], mask, dt=0.04)
    assert all(l == "non_conflict" for l in labels)


def test_compute_scene_types_masks_out_padding_boundary() -> None:
    """Verify context masks prevent zero-padded boundaries from fabricating false conflicts."""
    # Time-aligned context: agent present and diverging for frames [0:5], then
    # absent (zero-padded to the ego origin) for [5:10]. The real->pad boundary at
    # t=4->5 looks like a high-speed approach to the ego (dist collapses to 0),
    # which fabricates a conflict if padding is not masked out.
    B, T = 2, 10
    ego = torch.zeros(B, T, 2)
    ctx_x = torch.tensor(
        [5.0 + 0.04 * t for t in range(5)] + [0.0] * 5
    ).unsqueeze(0).unsqueeze(-1).expand(B, T, 1)
    ctx = torch.cat([ctx_x, torch.zeros(B, T, 1)], dim=-1)
    ego_mask = torch.ones(B, T, dtype=torch.bool)
    agent_mask = torch.tensor([True] * 5 + [False] * 5).unsqueeze(0).expand(B, T)

    # Without the mask the trailing pad boundary fabricates a conflict.
    unmasked = compute_scene_types(ego, [ctx], ego_mask, dt=0.04)
    assert all(l == "conflict" for l in unmasked)

    # With the mask, the padded frames are excluded and the diverging agent is
    # correctly non_conflict.
    masked = compute_scene_types(ego, [ctx], ego_mask, dt=0.04, context_masks=[agent_mask])
    assert all(l == "non_conflict" for l in masked)


def test_aggregate_emissions_by_class() -> None:
    """Verify emissions proxies are aggregated per class with expected keys."""
    positions = torch.zeros(4, 6, 2)
    class_ids = torch.tensor([0, 1, 0, 1])
    result = aggregate_emissions_by_class(positions, class_ids)
    assert set(result.keys()) == {0, 1}
    for cls_metrics in result.values():
        assert set(cls_metrics.keys()) == {"co2_proxy", "fuel_proxy"}


def test_aggregate_safety_by_class() -> None:
    """Verify safety metrics are aggregated per class including minimum distance."""
    ego = torch.zeros(4, 4, 2)
    ctx = [torch.ones(4, 4, 2)]
    class_ids = torch.tensor([0, 1, 0, 1])
    result = aggregate_safety_by_class(ego, ctx, class_ids)
    assert set(result.keys()) == {0, 1}
    for cls_metrics in result.values():
        assert "min_distance" in cls_metrics
