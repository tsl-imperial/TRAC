# TRAC: Unit tests for emissions vtmicro.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

import torch

from trac.eval.emissions_vtmicro import aggregate_emissions_proxy, compute_emissions_proxy


def test_emissions_proxy_shapes_and_keys() -> None:
    """Per-sample and aggregated VT-Micro emissions proxies return co2_proxy and fuel_proxy."""
    positions = torch.zeros(2, 6, 2)
    sample = compute_emissions_proxy(positions)
    assert set(sample) == {"co2_proxy", "fuel_proxy"}
    assert sample["co2_proxy"].shape == (2,)
    aggregate = aggregate_emissions_proxy(positions)
    assert set(aggregate) == {"co2_proxy", "fuel_proxy"}


def test_emissions_proxy_by_class() -> None:
    """aggregate_emissions_by_class groups co2_proxy and fuel_proxy by ego class ID."""
    from trac.eval.breakdowns import aggregate_emissions_by_class
    positions = torch.zeros(4, 6, 2)
    class_ids = torch.tensor([0, 1, 0, 1])
    result = aggregate_emissions_by_class(positions, class_ids)
    assert set(result.keys()) == {0, 1}
    for cls_metrics in result.values():
        assert set(cls_metrics.keys()) == {"co2_proxy", "fuel_proxy"}
