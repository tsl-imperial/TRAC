# TRAC: Unit tests for lanelet graph.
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

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.priors.lanelet_graph import LaneletRecord, build_lanelet_graph



def test_with_geometric_successors_adds_edge_at_shared_endpoint() -> None:
    """Verify geometric stitching connects physically contiguous lanelets without mutating the source."""
    # Two lanelets physically continuous at (2.0, 0.0) but with no explicit
    # successor link. Stitching should add 1 -> 2 as a successor.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(max_gap_m=0.5, max_heading_err_deg=10.0)

    assert 2 in stitched.neighbors(1)
    # Original graph is not mutated.
    assert 2 not in graph.neighbors(1)



def test_with_geometric_successors_skips_existing_successor() -> None:
    """Verify geometric stitching does not duplicate an existing successor edge."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(max_gap_m=0.5, max_heading_err_deg=10.0)

    # No duplicate; the existing edge is preserved exactly as-is.
    assert stitched.lanelets[1].successors == (2,)



def test_with_geometric_successors_respects_heading_tolerance() -> None:
    """Verify geometric stitching rejects lanelets exceeding the heading tolerance."""
    # Lanelet 2 starts at the same endpoint but is going the opposite
    # direction. Stitching with a tight heading tolerance must reject it so
    # we never create wrong-way edges.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((2.0, 0.0), (0.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(max_gap_m=0.5, max_heading_err_deg=30.0)

    assert 2 not in stitched.neighbors(1)



def test_with_geometric_successors_respects_gap_threshold() -> None:
    """Verify geometric stitching rejects lanelets separated by more than max_gap_m."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((10.0, 0.0), (12.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(max_gap_m=2.0, max_heading_err_deg=30.0)

    assert 2 not in stitched.neighbors(1)



def test_with_geometric_successors_caps_per_node() -> None:
    """Verify per_node limits the number of geometrically stitched outgoing successors."""
    # Three candidate forward continuations at lanelet 1's end. With
    # per_node=2 only the two closest (by gap, then heading error) should be
    # stitched.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
            LaneletRecord(3, ((2.0, 0.05), (4.0, 0.5)), successors=()),
            LaneletRecord(4, ((2.0, -0.05), (4.0, -0.5)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(
        max_gap_m=0.2, max_heading_err_deg=60.0, per_node=2,
    )

    assert len(stitched.lanelets[1].successors) == 2



def test_with_geometric_successors_does_not_mutate_lefts_rights_or_speed_limit() -> None:
    """Verify geometric stitching preserves lefts, rights, and speed_limit metadata."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(
                1, ((0.0, 0.0), (2.0, 0.0)),
                successors=(), lefts=(99,), rights=(98,), speed_limit=13.4,
            ),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(max_gap_m=0.5, max_heading_err_deg=10.0)

    src = stitched.lanelets[1]
    assert src.lefts == (99,)
    assert src.rights == (98,)
    assert src.speed_limit == 13.4



def test_with_geometric_successors_catches_turn_onset_connectors() -> None:
    """Verify the default heading threshold stitches curved turn-onset connectors."""
    # Real-world failure mode: lanelet A ends going due-west, lanelet B
    # (a left-turn-curve connector) starts at the same point but already
    # curving south. Its start-heading differs from A's end-heading by ~65°.
    # A 60° threshold would miss this (the original ind-30-27 holdout); a
    # 90° threshold catches it correctly. Confirms the default catches
    # turn-onset connectors at intersections.
    graph = build_lanelet_graph(
        "1",
        [
            # A: going due-west, ends at (0, 0)
            LaneletRecord(1, ((2.0, 0.0), (0.0, 0.0)), successors=()),
            # B: a turn-onset connector starting at (0, 0) already curving south
            LaneletRecord(2, ((0.0, 0.0), (-0.5, -1.5)), successors=()),
        ],
    )

    stitched_default = graph.with_geometric_successors()
    assert 2 in stitched_default.neighbors(1)

    stitched_tight = graph.with_geometric_successors(max_heading_err_deg=60.0)
    assert 2 not in stitched_tight.neighbors(1)



def test_with_geometric_successors_still_rejects_oncoming_lanelet_at_default() -> None:
    """Verify default geometric stitching rejects directly oncoming 180-degree lanelets."""
    # Even at the looser 90° default, a lanelet running directly opposite
    # must NEVER get stitched. heading_err = 180° > 90°.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((2.0, 0.0), (0.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors()

    assert 2 not in stitched.neighbors(1)



def test_with_geometric_successors_closes_a_small_ring() -> None:
    """Verify geometric stitching closes a four-lanelet square ring into a strongly connected cycle."""
    # Four lanelets forming a square ring whose consecutive endpoints share
    # the same physical node but are NOT explicitly connected. Stitching
    # should close the ring into a single strongly-connected cycle.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (1.0, 0.0)), successors=()),
            LaneletRecord(2, ((1.0, 0.0), (1.0, 1.0)), successors=()),
            LaneletRecord(3, ((1.0, 1.0), (0.0, 1.0)), successors=()),
            LaneletRecord(4, ((0.0, 1.0), (0.0, 0.0)), successors=()),
        ],
    )

    stitched = graph.with_geometric_successors(max_gap_m=0.1, max_heading_err_deg=95.0)

    # Each lanelet should reach every other via Dijkstra after stitching.
    for src in stitched.lanelets:
        for dst in stitched.lanelets:
            if src == dst:
                continue
            assert stitched.shortest_path(src, dst) is not None
