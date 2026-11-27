# TRAC: Unit tests for stage2 candidate routing.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import pytest

from scripts.evaluate import _build_model as build_eval_model
from scripts.train import build_model_from_config


def test_stage2_suffix_routes_graph_config() -> None:
    """Verify that stage-2 model name suffixes select the corresponding graph type."""
    model = build_model_from_config({"model_name": "module12_stage2_ttc"})
    assert model.module2.graph_type == "spatiotemporal_ttc"
    model = build_eval_model({"model_name": "module12_stage2_dist"})
    assert model.module2.graph_type == "spatiotemporal_distance"


def test_legacy_stage2_warns_without_graph() -> None:
    """Verify that unsuffixed module12_stage2 emits a deprecation warning."""
    with pytest.warns(DeprecationWarning):
        model = build_model_from_config({"model_name": "module12_stage2"})
    assert model.module2.graph_type == "spatiotemporal_distance"
