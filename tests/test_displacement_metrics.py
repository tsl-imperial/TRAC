# TRAC: Unit tests for displacement metrics.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from scripts.evaluate import _displacement_metrics, _speed_heading_rmse
from tests.fixtures.eval_synthetic import synthetic_eval_batch


def test_displacement_and_speed_heading_metrics_are_present() -> None:
    """Displacement and kinematic RMSE helpers populate all expected metric keys."""
    batch = synthetic_eval_batch()
    metrics = _displacement_metrics(batch["pred_xy"], batch["target_xy"], batch["mask"])
    kin = _speed_heading_rmse(batch["pred_xy"], batch["target_xy"], batch["mask"], batch["dt"])
    assert metrics["ade_xy"].item() > 0
    assert metrics["fde_xy"].item() > 0
    assert metrics["mde_xy"].item() >= metrics["ade_xy"].item()
    assert 0 <= metrics["miss_at_1m"].item() <= 1
    assert kin["rmse_v"].item() >= 0
    assert kin["rmse_theta"].item() >= 0


def test_miss_at_1m_is_per_timestep_fraction_over_threshold() -> None:
    """Miss@1m is the per-trajectory fraction of valid timesteps with error > 1m,
    averaged across trajectories, with padded steps excluded. It is not the
    endpoint-only rate (which would be 1.0 for this batch)."""
    import torch

    target = torch.zeros(2, 4, 2)
    pred = torch.zeros(2, 4, 2)
    # trajectory 0: errors [0.5, 2.0, 0.5, 3.0] -> 2 of 4 valid steps over 1m
    pred[0, :, 0] = torch.tensor([0.5, 2.0, 0.5, 3.0])
    # trajectory 1: valid errors [0.0, 0.0, 5.0] with a large padded final step
    pred[1, :, 0] = torch.tensor([0.0, 0.0, 5.0, 100.0])
    mask = torch.tensor([[True, True, True, True], [True, True, True, False]])

    metrics = _displacement_metrics(pred, target, mask)
    expected = (2 / 4 + 1 / 3) / 2
    assert abs(metrics["miss_at_1m"].item() - expected) < 1e-6
    # padded step is excluded, and this is not the endpoint-only rate of 1.0
    assert metrics["miss_at_1m"].item() < 0.999
