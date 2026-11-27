# TRAC: Module for route cache (src/trac/priors/route_cache.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .lanelet_graph import LaneletGraphData


RouteKey = tuple[str, int, int]
RouteComputer = Callable[[LaneletGraphData, int, int], list[int] | None]


@dataclass
class RouteCache:
    route_computer: RouteComputer | None = None
    _routes: dict[RouteKey, list[int]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get_route(
        self,
        graph: LaneletGraphData,
        entry_lanelet_id: int,
        exit_lanelet_id: int,
    ) -> tuple[list[int] | None, bool]:
        """Look up or compute the shortest lanelet route between entry and exit lanelets.

        Args:
            graph: Lanelet routing graph.
            entry_lanelet_id: Entry lanelet identifier.
            exit_lanelet_id: Exit lanelet identifier.

        Returns:
            Tuple ``(route_ids, cache_hit)`` where ``route_ids`` is the ordered list
            of lanelet IDs (or None if unreachable) and ``cache_hit`` indicates whether
            the entry was served from cache.
        """
        key = (graph.map_id, int(entry_lanelet_id), int(exit_lanelet_id))
        if key in self._routes:
            self.hits += 1
            return list(self._routes[key]), True

        self.misses += 1
        route = self._compute(graph, int(entry_lanelet_id), int(exit_lanelet_id))
        if route is None:
            return None, False
        self._routes[key] = list(route)
        return list(route), False

    def stats(self) -> dict[str, int]:
        """Return cache hit, miss, and entry counts.

        Returns:
            Dictionary with keys ``hits``, ``misses``, and ``size``.
        """
        return {"hits": self.hits, "misses": self.misses, "size": len(self._routes)}

    def _compute(self, graph: LaneletGraphData, entry_lanelet_id: int, exit_lanelet_id: int) -> list[int] | None:
        """Compute a lanelet route using the configured callback or graph shortest path.

        Args:
            graph: Lanelet routing graph.
            entry_lanelet_id: Entry lanelet identifier.
            exit_lanelet_id: Exit lanelet identifier.

        Returns:
            List of lanelet IDs forming the route, or None if unreachable.
        """
        if self.route_computer is not None:
            return self.route_computer(graph, entry_lanelet_id, exit_lanelet_id)
        return graph.shortest_path(entry_lanelet_id, exit_lanelet_id)
