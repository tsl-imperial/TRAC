# TRAC: Module for eval synthetic (tests/fixtures/eval_synthetic.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch


def synthetic_eval_batch() -> dict:
    """Build a synthetic evaluation batch for breakdown and safety tests.

    Returns:
        Dictionary with predicted and target trajectories, mask, timestep, class IDs,
        scene types, and context agent positions.
    """
    dt = 0.04
    steps = 30
    t = torch.arange(steps, dtype=torch.float32) * dt
    ego = torch.stack(
        [
            torch.stack([t * 4.0, torch.zeros_like(t)], dim=-1),
            torch.stack([t * 3.0, torch.ones_like(t) * 3.0], dim=-1),
            torch.stack([t * 5.0, torch.zeros_like(t)], dim=-1),
        ],
        dim=0,
    )
    pred = ego.clone()
    pred[0, :, 1] += 0.2
    pred[1, :, 0] += torch.linspace(0, 1.2, steps)
    pred[2, :, 0] += 0.5
    mask = torch.ones(3, steps, dtype=torch.bool)
    ctx_head_on = torch.stack([torch.flip(ego[2, :, 0], dims=[0]), torch.zeros_like(t)], dim=-1)
    return {
        "pred_xy": pred,
        "target_xy": ego,
        "mask": mask,
        "dt": dt,
        "ego_class_id": torch.tensor([0, 1, 4]),
        "scene_types": ["non_conflict", "non_conflict", "conflict"],
        "context_positions_xy": [[], [], [ctx_head_on]],
    }
