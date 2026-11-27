# TRAC: Module for residual mlp (src/trac/baselines/residual_mlp.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch
from torch import nn


class ResidualMLPBaseline(nn.Module):
    def __init__(self, hidden_dim: int = 64) -> None:
        """Initialise the pointwise residual MLP baseline.

        Args:
            hidden_dim: Hidden layer width of the three-layer MLP.
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Predict reconstructed positions by adding an MLP residual to the prior.

        Args:
            batch: Collated batch containing ``ego_prior_xy`` ``[B, T, 2]`` and
                ``ego_mask`` ``[B, T]``.

        Returns:
            Dictionary with ``positions_xy`` ``[B, T, 2]`` and forwarded ``mask`` ``[B, T]``.
        """
        prior = batch["ego_prior_xy"]
        residual = self.network(prior)
        return {"positions_xy": prior + residual, "mask": batch["ego_mask"]}
