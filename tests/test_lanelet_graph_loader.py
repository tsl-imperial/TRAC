# TRAC: Unit tests for lanelet graph loader.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("utm")
pytest.importorskip("lanelet2")

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.priors.lanelet_graph import load_osm_to_lanelet_graph_data


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "lanelet" / "tiny.osm"



def test_lanelet_graph_loader_builds_routable_graph_from_osm_fixture() -> None:
    """Verify loading a tiny OSM fixture builds a routable lanelet graph with centerlines."""
    graph = load_osm_to_lanelet_graph_data(
        FIXTURE,
        lat_location=50.0,
        lon_location=8.0,
        x_utm=428333.552,
        y_utm=5539109.815,
        map_id="tiny",
    )

    assert graph.map_id == "tiny"
    assert len(graph.lanelets) >= 2
    lanelet_ids = sorted(graph.lanelets)
    assert graph.lanelets[lanelet_ids[0]].centerline
    path = graph.shortest_path(lanelet_ids[0], lanelet_ids[-1])
    assert path is not None
    assert path[0] == lanelet_ids[0]
    assert path[-1] == lanelet_ids[-1]
