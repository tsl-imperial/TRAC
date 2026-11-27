# TRAC: Module for problem builder (src/trac/optim/problem_builder.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(slots=True)
class ProjectionBounds:
    max_speed_mps: float = 30.0
    max_acceleration_mps2: float = 5.0
    max_yaw_rate_radps: float = float(torch.pi / 4)


@dataclass(slots=True)
class ProjectionResult:
    projected_state: torch.Tensor
    diagnostics: dict[str, float | int | bool | str]


@dataclass(slots=True)
class FeasibilityProblem:
    predicted_state: torch.Tensor
    mask: torch.Tensor
    start_state: torch.Tensor
    end_state: torch.Tensor
    dt: float
    bounds: ProjectionBounds

    def to_serializable(self) -> dict[str, object]:
        """Serialize problem metadata and tensor shapes to a JSON-safe dictionary.

        Returns:
            Dictionary containing scalar fields, bounds, and tensor shapes with
            raw tensor fields omitted.
        """
        payload = asdict(self)
        payload.update(
            {
                "predicted_state_shape": list(self.predicted_state.shape),
                "mask_shape": list(self.mask.shape),
            }
        )
        payload.pop("predicted_state")
        payload.pop("mask")
        payload.pop("start_state")
        payload.pop("end_state")
        return payload



def build_feasibility_problem(
    predicted_state: torch.Tensor,
    *,
    mask: torch.Tensor,
    start_state: torch.Tensor,
    end_state: torch.Tensor,
    dt: float = 0.04,
    bounds: ProjectionBounds | None = None,
) -> FeasibilityProblem:
    """Validate inputs and construct a ``FeasibilityProblem`` bundle.

    Args:
        predicted_state: Predicted 4D unicycle trajectory of shape ``[batch, steps, 4]``.
        mask: Boolean validity mask of shape ``[batch, steps]``.
        start_state: Entry boundary states of shape ``[batch, >=3]``.
        end_state: Exit boundary states of shape ``[batch, >=3]``.
        dt: Timestep duration in seconds.
        bounds: Optional kinematic projection bounds; defaults to ``ProjectionBounds()``.

    Returns:
        Validated ``FeasibilityProblem`` instance.
    """
    if predicted_state.ndim != 3 or predicted_state.shape[-1] != 4:
        raise ValueError("predicted_state must have shape [batch, steps, 4].")
    if mask.shape != predicted_state.shape[:2]:
        raise ValueError("mask shape must match predicted_state batch/time dimensions.")
    if start_state.shape != end_state.shape or start_state.shape[-1] < 3:
        raise ValueError("start_state and end_state must share trailing state dimension >= 3.")
    return FeasibilityProblem(
        predicted_state=predicted_state,
        mask=mask.to(dtype=torch.bool),
        start_state=start_state,
        end_state=end_state,
        dt=dt,
        bounds=bounds if bounds is not None else ProjectionBounds(),
    )
