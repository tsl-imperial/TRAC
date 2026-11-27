# TRAC: Package initialization for losses.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from .kinematic_smoothness import kinematic_smoothness_loss
from .physics_regularization import (
    boundary_exclusion_mask,
    compute_constraint_diagnostics,
    deviation_from_input_loss,
    equality_constraint_loss,
    inequality_constraint_loss,
    stage3_objective,
    stage4_objective,
)

__all__ = [
    "boundary_exclusion_mask",
    "compute_constraint_diagnostics",
    "deviation_from_input_loss",
    "equality_constraint_loss",
    "inequality_constraint_loss",
    "kinematic_smoothness_loss",
    "stage3_objective",
    "stage4_objective",
]
