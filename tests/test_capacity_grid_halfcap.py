# TRAC: US-006 / D4 tests: half-cap M2/M3 capacity grid + upstream-width reconciliation.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""US-006 / D4 tests: half-cap M2/M3 capacity grid + upstream-width reconciliation.

The module2_proxy / module3_proxy grids must cap the swept knob at 64 (half the 128 cap of
the baseline+M1 sweep) and pin the upstream M1 width to the LOCKED 128 so the init_modules
warm-start of a 128-width M1 checkpoint passes the strict shape check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import run_capacity_sweep as R  # noqa: E402

GRID = yaml.safe_load((REPO / "configs" / "calibration" / "capacity_grid.yaml").read_text())


def test_grid_loads() -> None:
    """Capacity grid YAML defines both module2_proxy and module3_proxy entries."""
    assert "module2_proxy" in GRID and "module3_proxy" in GRID


def test_module2_proxy_half_cap_and_m1_width_reconciled() -> None:
    """module2_proxy caps m2_hidden_dim at 64 and pins upstream M1 width to 128."""
    points = GRID["module2_proxy"]["points"]
    assert GRID["module2_proxy"]["knob"] == "m2_hidden_dim"
    assert max(p["m2_hidden_dim"] for p in points) == 64, "m2 swept knob must cap at 64"
    for p in points:
        assert p["hidden_dim"] == 128, "M1 width must be reconciled to the locked 128, not 32"
        assert "module1" in p["init_modules"]


def test_module3_proxy_half_cap_and_upstream_widths_reconciled() -> None:
    """module3_proxy caps m3_hidden_dim at 64 and reconciles upstream M1 and M2 widths."""
    points = GRID["module3_proxy"]["points"]
    assert GRID["module3_proxy"]["knob"] == "m3_hidden_dim"
    assert max(p["m3_hidden_dim"] for p in points) == 64, "m3 swept knob must cap at 64"
    for p in points:
        assert p["hidden_dim"] == 128, "M1 width must be reconciled to the locked 128"
        assert p["m2_hidden_dim"] != 32, "M2 width must be a locked-M2 placeholder, not the default 32"
        assert {"module1", "module2"} <= set(p["init_modules"]), "stage3 proxy warm-starts M1 and M2"


def test_compose_lifts_graph_to_top_level_not_model() -> None:
    """_compose_cell_config lifts graph and init_modules to top-level keys outside model."""
    point = GRID["module2_proxy"]["points"][0]
    cfg = R._compose_cell_config({"model_name": "module12_stage2_spatiotemporal_distance"}, point, 0)
    assert "graph" in cfg, "graph must be lifted to the cell-config top level"
    assert "graph" not in cfg.get("model", {}), "graph must NOT land in cfg['model']"
    assert "init_modules" in cfg, "init_modules must be lifted to the top level"
    assert cfg["model"]["m2_hidden_dim"] == point["m2_hidden_dim"]
    assert cfg["model"]["hidden_dim"] == 128
