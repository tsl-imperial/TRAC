# TRAC: Unit tests for baseline registry.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from trac.baselines import BASELINE_REGISTRY, build_baseline


def test_required_baselines_registered_when_available() -> None:
    """All required baselines are registered and constructible via build_baseline."""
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
        assert name in BASELINE_REGISTRY
        assert build_baseline(name) is not None
