# TRAC: Unit tests for safety proxy physics.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.eval.safety_proxies import compute_safety_proxies


def test_safety_proxy_ttc_pet_and_harsh_events() -> None:
    """Verify TTC, PET, and harsh brake/accel event detection on synthetic tracks."""
    dt = 1.0
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [5.0, 0.0], [9.0, 0.0]]])
    ctx = [torch.tensor([[[4.0, 0.0], [3.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 0.0]]])]
    out = compute_safety_proxies(ego, ctx, dt=dt)
    assert set(out) == {"min_distance", "num_conflict_candidates", "min_ttc", "pet", "harsh_brake_events", "harsh_accel_events"}
    assert out["min_ttc"].item() > 0
    assert out["pet"].item() >= 0
    assert out["harsh_brake_events"].item() >= 1
    assert out["harsh_accel_events"].item() >= 1
