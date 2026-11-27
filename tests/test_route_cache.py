# TRAC: Unit tests for route cache.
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
from typing import Any

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.priors.lanelet_graph import LaneletRecord, build_lanelet_graph
from trac.priors.route_cache import RouteCache



def test_route_cache_reuses_computed_route() -> None:
    """Verify that RouteCache caches and reuses shortest-path queries."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (1.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((1.0, 0.0), (2.0, 0.0))),
        ],
    )
    calls = {"count": 0}

    def compute(graph: Any, start: int, end: int) -> list[int]:
        """Compute shortest path while counting cache-miss invocations.

        Args:
            graph: Lanelet graph supporting ``shortest_path``.
            start: Starting lanelet identifier.
            end: Target lanelet identifier.

        Returns:
            List of lanelet identifiers along the shortest route.
        """
        calls["count"] += 1
        return graph.shortest_path(start, end)

    cache = RouteCache(route_computer=compute)
    first_route, first_hit = cache.get_route(graph, 1, 2)
    second_route, second_hit = cache.get_route(graph, 1, 2)

    assert first_route == [1, 2]
    assert second_route == [1, 2]
    assert first_hit is False
    assert second_hit is True
    assert calls["count"] == 1
    assert cache.stats() == {"hits": 1, "misses": 1, "size": 1}
