# TRAC: Unit tests for proxy metrics wiring.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.eval.emissions_vtmicro import compute_emissions_proxy
from trac.eval.safety_proxies import compute_safety_proxies


def test_proxy_metric_families_are_non_empty() -> None:
    """Verify that emissions and safety proxy evaluators return expected keys."""
    ego = torch.zeros(2, 5, 2)
    ego[0, :, 0] = torch.arange(5)
    ctx = [torch.ones(2, 5, 2)]
    emissions = compute_emissions_proxy(ego, dt=0.04)
    safety = compute_safety_proxies(ego, ctx, dt=0.04)
    assert emissions
    assert safety
    assert "co2_proxy" in emissions
    assert "min_ttc" in safety
