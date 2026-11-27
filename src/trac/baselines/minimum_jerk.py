# TRAC: Prior-initialised minimum-jerk baseline. See planning/specs/minimum-jerk-prior-initialised.md.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Prior-initialised minimum-jerk baseline. See planning/specs/minimum-jerk-prior-initialised.md."""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


def _solve_minjerk_prior_tracking(prior_seq: torch.Tensor, lam: float) -> torch.Tensor:
    """Solve closed-form minimum-jerk with prior tracking for one valid sequence.

    Minimises Σ ||third-difference||² + lam·Σ ||p - p_prior||² subject to hard
    boundary endpoints. For the fixed 25 Hz rate (dt = 0.04 s), dt scaling is
    absorbed into lam: a given lam corresponds to lam / dt^6 in physical units.

    Falls back to linear interpolation for L < 4 (not enough points for the
    third-difference stencil; upstream filtering makes this case extremely rare).

    Args:
        prior_seq: Route prior positions of shape ``[L, 2]``.
        lam: Non-negative weight on the prior-tracking quadratic term.

    Returns:
        Smoothed position trajectory of shape ``[L, 2]`` matching input dtype.
    """
    L = prior_seq.shape[0]
    device = prior_seq.device
    dtype_in = prior_seq.dtype

    if L < 4:
        tau = torch.linspace(0.0, 1.0, L, device=device, dtype=dtype_in)
        return prior_seq[0:1] + tau.unsqueeze(-1) * (prior_seq[-1:] - prior_seq[0:1])

    n = L - 2  # free variables: interior points p[1..L-2]
    p = prior_seq.to(torch.float64)
    p0 = p[0]   # entry endpoint (fixed)
    pL = p[-1]  # exit endpoint (fixed)

    num_jerk = L - 3  # number of third-difference stencil rows

    # Build J: (num_jerk, n). Stencil for row k: p[k+3] - 3p[k+2] + 3p[k+1] - p[k].
    # Free variable u[j] = p[j+1] for j = 0..n-1. Four diagonals:
    J = torch.zeros(num_jerk, n, dtype=torch.float64, device=device)
    J[range(1, num_jerk), range(num_jerk - 1)] = -1.0          # diag -1
    J[range(num_jerk), range(num_jerk)] = 3.0                   # diag  0
    J[range(num_jerk), range(1, num_jerk + 1)] = -3.0           # diag +1
    if num_jerk >= 2:
        J[range(num_jerk - 1), range(2, num_jerk + 1)] = 1.0   # diag +2

    # Constant offsets from boundary endpoints (moved from LHS to RHS of the stencil).
    c = torch.zeros(num_jerk, 2, dtype=torch.float64, device=device)
    c[0] += -1.0 * p0   # p[0] has coefficient -1 in the k=0 stencil
    c[-1] += 1.0 * pL   # p[L-1] has coefficient +1 in the k=num_jerk-1 stencil

    # Normal equations: (J^T J + lam*I) u = lam*q - J^T c
    A = J.T @ J + lam * torch.eye(n, dtype=torch.float64, device=device)
    q = p[1 : L - 1]  # (n, 2) interior prior positions
    b = lam * q - J.T @ c

    u = torch.linalg.solve(A, b)  # (n, 2)

    out = torch.empty_like(p)
    out[0] = p0
    out[1 : L - 1] = u
    out[-1] = pL
    return out.to(dtype_in)


class MinimumJerkBaseline(nn.Module):
    """Minimum-jerk reconstruction initialised and shaped by the full route prior.

    Solves a closed-form prior-tracking quadratic: minimise discrete third-difference
    jerk penalty plus a tracking term towards the route prior, with hard endpoint
    constraints. The route prior interior (lanelet geometry + Catmull-Rom shape) is
    consumed; tracking_weight controls how closely the smoother follows it.
    dt is absorbed into tracking_weight for the fixed 25 Hz rate (dt = 0.04 s).
    """

    def __init__(self, tracking_weight: float = 1e-2) -> None:
        """Initialise the minimum-jerk prior-tracking baseline.

        Args:
            tracking_weight: Weight on the prior-tracking term in the quadratic solve.
        """
        super().__init__()
        self.tracking_weight = tracking_weight

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Reconstruct trajectories for a batch via closed-form minimum-jerk smoothing.

        Args:
            batch: Collated batch containing ``ego_prior_xy`` ``[B, T, 2]``,
                ``ego_mask`` ``[B, T]``, and optionally ``scene_id``.

        Returns:
            Dictionary with ``positions_xy`` ``[B, T, 2]`` and forwarded ``mask`` ``[B, T]``.
        """
        prior = batch["ego_prior_xy"]  # (B, T, 2)
        mask = batch["ego_mask"]       # (B, T) bool
        B, _T, _ = prior.shape

        trajectories = prior.clone()
        lengths = mask.sum(dim=1).clamp_min(1)  # (B,)

        scene_ids = batch.get("scene_id", None)
        for b in range(B):
            L = int(lengths[b].item())
            if L < 4:
                sid = scene_ids[b] if scene_ids is not None else "?"
                logger.warning(
                    "MinimumJerkBaseline: L=%d < 4 for element %d (scene_id=%s); "
                    "falling back to linear interpolation.",
                    L, b, sid,
                )
            trajectories[b, :L] = _solve_minjerk_prior_tracking(
                prior[b, :L], self.tracking_weight
            )
            # Positions beyond L remain as prior (consistent with other deterministic baselines).

        return {"positions_xy": trajectories, "mask": mask}
