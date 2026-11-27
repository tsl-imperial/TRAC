# TRAC: Unit tests for lanelet match.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.priors.lanelet_graph import LaneletRecord, build_lanelet_graph
from trac.priors.lanelet_match import (
    match_pair_with_reachability,
    match_state_to_lanelet,
    score_lanelet_candidate,
)



def test_lanelet_match_prefers_closer_heading_compatible_candidate() -> None:
    """Verify match_state_to_lanelet selects the heading-compatible lanelet over an orthogonal one."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (10.0, 0.0))),
            LaneletRecord(2, ((0.0, 0.0), (0.0, 10.0))),
        ],
    )
    state = {"x": 2.0, "y": 0.5, "heading": 0.0}

    match = match_state_to_lanelet(state, graph)

    assert match is not None
    assert match.lanelet_id == 1
    straight_score = score_lanelet_candidate((2.0, 0.5), 0.0, graph.lanelets[1]).score
    cross_score = score_lanelet_candidate((2.0, 0.5), 0.0, graph.lanelets[2]).score
    assert straight_score < cross_score
    assert match.heading_error < math.pi / 4



def test_match_pair_with_reachability_returns_routable_pair() -> None:
    """Verify match_pair_with_reachability returns entry, exit, and shortest route for connected lanelets."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )

    result = match_pair_with_reachability(
        {"x": 0.0, "y": 0.0, "heading": 0.0},
        {"x": 4.0, "y": 0.0, "heading": 0.0},
        graph,
    )

    assert result is not None
    entry_match, exit_match, route = result
    assert entry_match.lanelet_id == 1
    assert exit_match.lanelet_id == 2
    assert route == [1, 2]



def test_match_pair_with_reachability_prefers_routable_over_geometric_best() -> None:
    """Verify joint matching prefers a reachable exit lanelet over a closer unreachable one."""
    # Lanelet 3 sits geometrically closer to the exit observation but is
    # unreachable from lanelet 1. The joint matcher must skip the
    # geometric winner and return (1, 2) instead.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (5.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((5.0, 0.0), (10.0, 0.0)), successors=()),
            LaneletRecord(3, ((5.0, 0.5), (10.0, 0.5)), successors=()),
        ],
    )

    result = match_pair_with_reachability(
        {"x": 0.0, "y": 0.0, "heading": 0.0},
        {"x": 10.0, "y": 0.3, "heading": 0.0},
        graph,
    )

    assert result is not None
    entry_match, exit_match, route = result
    assert entry_match.lanelet_id == 1
    # Lanelet 3 is closer to the exit observation point (0.2 m vs 0.3 m),
    # but only lanelet 2 is reachable from lanelet 1, so the joint matcher
    # must pick lanelet 2.
    assert exit_match.lanelet_id == 2
    assert route == [1, 2]



def test_match_pair_with_reachability_returns_none_when_no_routable_pair() -> None:
    """Verify match_pair_with_reachability returns None when no candidate pair is connected."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((5.0, 0.0), (7.0, 0.0)), successors=()),
        ],
    )

    result = match_pair_with_reachability(
        {"x": 0.0, "y": 0.0, "heading": 0.0},
        {"x": 7.0, "y": 0.0, "heading": 0.0},
        graph,
    )

    assert result is None



def test_match_pair_with_reachability_uses_supplied_route_computer() -> None:
    """Verify match_pair_with_reachability delegates path lookup to a custom route_computer."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )
    seen: list[tuple[int, int]] = []

    def route_computer(entry_id: int, exit_id: int) -> list[int]:
        """Record a queried lanelet pair and return a direct two-node route.

        Args:
            entry_id: Candidate entry lanelet ID.
            exit_id: Candidate exit lanelet ID.

        Returns:
            Two-element list ``[entry_id, exit_id]``.
        """
        seen.append((entry_id, exit_id))
        return [entry_id, exit_id]

    result = match_pair_with_reachability(
        {"x": 0.0, "y": 0.0, "heading": 0.0},
        {"x": 4.0, "y": 0.0, "heading": 0.0},
        graph,
        route_computer=route_computer,
    )

    assert result is not None
    assert seen  # the supplied route_computer was actually invoked
