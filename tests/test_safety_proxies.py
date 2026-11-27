# TRAC: Unit tests for safety proxies.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

import torch

from trac.eval.safety_proxies import compute_safety_proxies


def test_safety_proxy_outputs() -> None:
    """Verify that compute_safety_proxies returns expected keys and batch shapes."""
    ego = torch.zeros(2, 4, 2)
    ctx = [torch.ones(2, 4, 2)]
    output = compute_safety_proxies(ego, ctx)
    assert {"min_distance", "num_conflict_candidates"}.issubset(output)
    assert output["min_distance"].shape == (2,)
    assert output["num_conflict_candidates"].shape == (2,)


def test_safety_proxy_by_class() -> None:
    """Verify that aggregate_safety_by_class groups safety metrics by class id."""
    from trac.eval.breakdowns import aggregate_safety_by_class
    ego = torch.zeros(4, 4, 2)
    ctx = [torch.ones(4, 4, 2)]
    class_ids = torch.tensor([0, 1, 0, 1])
    result = aggregate_safety_by_class(ego, ctx, class_ids)
    assert set(result.keys()) == {0, 1}
    for cls_metrics in result.values():
        assert "min_distance" in cls_metrics
