# TRAC: Unit tests for baseline forward shapes.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

import torch

from trac.baselines import build_baseline


def make_batch(batch_size: int = 2, seq_len: int = 5) -> dict[str, torch.Tensor]:
    """Create a minimal synthetic batch matching baseline forward inputs.

    Args:
        batch_size: Number of trajectories in the batch.
        seq_len: Number of timesteps per trajectory.

    Returns:
        Dictionary of synthetic ego priors, masks, static features, and empty context.
    """
    prior = torch.linspace(0.0, 1.0, batch_size * seq_len * 2).reshape(batch_size, seq_len, 2)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    return {
        "ego_prior_xy": prior,
        "ego_mask": mask,
        "ego_static_features": torch.zeros(batch_size, 3),
        "context_prior_xy": torch.zeros(batch_size, 0, seq_len, 2),
        "context_mask": torch.zeros(batch_size, 0, seq_len, dtype=torch.bool),
        "lanelet_metadata": [{} for _ in range(batch_size)],
    }


def test_baseline_outputs_match_prior_shape() -> None:
    """Every registered baseline preserves ego prior position and mask shapes."""
    batch = make_batch()
    for name in [
        "minimum_jerk",
        "kalman",
        "residual_mlp",
        "transformer_interp",
        "trajectron_pp_strict",
        "trajectron_pp_native",
        "mtrajrec_strict",
        "mtrajrec_native",
    ]:
        model = build_baseline(name)
        output = model(batch)
        assert output["positions_xy"].shape == batch["ego_prior_xy"].shape
        assert output["mask"].shape == batch["ego_mask"].shape
