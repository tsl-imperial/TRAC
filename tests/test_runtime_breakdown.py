# TRAC: Unit tests for runtime breakdown.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from trac.reporting import ResultsRecord


def test_runtime_breakdown_keys_are_separate() -> None:
    """Verify that prior, neural, and projection runtimes remain distinct fields."""
    record = ResultsRecord(
        split="val",
        model_name="prior_only",
        runtime_metrics={"prior_runtime_s": 0.01, "neural_runtime_s": 0.02, "projection_runtime_s": 0.0},
    )
    payload = record.to_dict()["runtime_metrics"]
    assert payload["prior_runtime_s"] > 0
    assert payload["neural_runtime_s"] > 0
    assert payload["prior_runtime_s"] != payload["neural_runtime_s"]
