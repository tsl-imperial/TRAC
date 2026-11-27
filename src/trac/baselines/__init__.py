# TRAC: Package initialization for baselines.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from .kalman import KalmanBaseline
from .minimum_jerk import MinimumJerkBaseline
from .mtrajrec_adapter import MTrajRecAdapter
from .registry import BASELINE_REGISTRY, build_baseline
from .residual_mlp import ResidualMLPBaseline
from .trajectron_pp_adapter import TrajectronPPAdapter
from .transformer_interp import TransformerInterpBaseline

__all__ = [
    "BASELINE_REGISTRY",
    "KalmanBaseline",
    "MinimumJerkBaseline",
    "MTrajRecAdapter",
    "ResidualMLPBaseline",
    "TrajectronPPAdapter",
    "TransformerInterpBaseline",
    "build_baseline",
]
