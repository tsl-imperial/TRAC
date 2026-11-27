# TRAC: Package initialization for optim.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from .problem_builder import FeasibilityProblem, ProjectionBounds, ProjectionResult, build_feasibility_problem

# CasADiUnicycleProjector requires CasADi and is not imported at package load time.
# Use: from trac.optim.unicycle_projector import CasADiUnicycleProjector

__all__ = [
    "FeasibilityProblem",
    "ProjectionBounds",
    "ProjectionResult",
    "build_feasibility_problem",
]
