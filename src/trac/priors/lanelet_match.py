# TRAC: Module for lanelet match (src/trac/priors/lanelet_match.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .lanelet_graph import LaneletGraphData, LaneletRecord


@dataclass(frozen=True)
class LaneletMatch:
    lanelet_id: int
    distance: float
    heading_error: float
    score: float



def match_state_to_lanelet(
    state: Mapping[str, Any],
    graph: LaneletGraphData,
    *,
    max_distance: float = 25.0,
    max_heading_error: float = math.pi / 2,
    heading_weight: float = 5.0,
) -> LaneletMatch | None:
    """Find the lowest-scoring lanelet matching an observed boundary state.

    Args:
        state: Mapping containing ``x``, ``y``, and optional ``heading`` in radians.
        graph: Lanelet routing graph to search.
        max_distance: Maximum Euclidean distance to lanelet centerline in metres.
        max_heading_error: Maximum angular heading error in radians.
        heading_weight: Multiplier weighting heading error relative to distance.

    Returns:
        Best ``LaneletMatch`` within thresholds, or None if no lanelet qualifies.
    """
    x = float(state["x"])
    y = float(state["y"])
    heading = float(state.get("heading", 0.0))

    best: LaneletMatch | None = None
    for lanelet in graph.lanelets.values():
        score = score_lanelet_candidate((x, y), heading, lanelet, heading_weight=heading_weight)
        if score.distance > max_distance or score.heading_error > max_heading_error:
            continue
        if best is None or score.score < best.score:
            best = score
    return best



def score_lanelet_candidate(
    point_xy: tuple[float, float],
    heading: float,
    lanelet: LaneletRecord,
    *,
    heading_weight: float = 5.0,
) -> LaneletMatch:
    """Score a single candidate lanelet by distance plus weighted heading error.

    Args:
        point_xy: Query 2D position ``(x, y)``.
        heading: Query heading angle in radians.
        lanelet: Candidate ``LaneletRecord``.
        heading_weight: Weight applied to heading error in radians.

    Returns:
        ``LaneletMatch`` containing distance, heading error, and combined score.
    """
    distance, segment_heading = distance_and_heading_to_lanelet(point_xy, lanelet)
    heading_error = abs(wrap_to_pi(heading - segment_heading))
    score = distance + heading_weight * heading_error
    return LaneletMatch(
        lanelet_id=lanelet.lanelet_id,
        distance=distance,
        heading_error=heading_error,
        score=score,
    )



def distance_and_heading_to_lanelet(point_xy: tuple[float, float], lanelet: LaneletRecord) -> tuple[float, float]:
    """Compute shortest distance and local segment heading from a point to a lanelet.

    Args:
        point_xy: Query 2D position ``(x, y)``.
        lanelet: Target ``LaneletRecord``.

    Returns:
        Tuple ``(distance_m, segment_heading_rad)`` for the closest centerline segment.
    """
    if len(lanelet.centerline) < 2:
        centroid = lanelet.centroid
        return math.dist(point_xy, centroid), 0.0

    best_distance = float("inf")
    best_heading = 0.0
    for start, end in zip(lanelet.centerline[:-1], lanelet.centerline[1:]):
        distance = _point_to_segment_distance(point_xy, start, end)
        if distance < best_distance:
            best_distance = distance
            best_heading = math.atan2(end[1] - start[1], end[0] - start[0])
    return best_distance, best_heading



def wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians to ``[-pi, pi)``.

    Args:
        angle: Angle in radians.

    Returns:
        Wrapped angle in radians.
    """
    return (angle + math.pi) % (2 * math.pi) - math.pi



def match_pair_with_reachability(
    entry_state: Mapping[str, Any],
    exit_state: Mapping[str, Any],
    graph: LaneletGraphData,
    *,
    route_computer: Callable[[int, int], list[int] | None] | None = None,
    top_k: int = 6,
    max_distance: float = 25.0,
    max_heading_error: float = math.pi / 2,
    heading_weight: float = 5.0,
) -> tuple[LaneletMatch, LaneletMatch, list[int]] | None:
    """Jointly match entry and exit states to lanelets that are mutually routable.

    Enumerate the top-``top_k`` matcher candidates for the entry observation and
    the top-``top_k`` for the exit observation, then return the (entry, exit)
    pair with the smallest combined matcher score for which a directed route
    exists from entry to exit. The returned tuple is
    ``(entry_match, exit_match, route_lanelet_ids)``; the function returns
    ``None`` if no candidate pair in the top-K grid is routable.

    ``route_computer(entry_id, exit_id) -> list[int] | None`` lets callers plug
    in a cached route resolver (e.g. ``RouteCache.get_route``-derived). When
    omitted, the joint matcher falls back to ``graph.shortest_path``.

    The single-endpoint matcher (``match_state_to_lanelet``) is the special case
    of this function with ``top_k=1`` and no route check. This function is the
    preferred entry point whenever the caller has access to the routing graph
    and wants to avoid the multi-lane-intersection pitfall where the
    geometrically-closest exit lanelet sits on a directed-graph branch that the
    entry lanelet cannot reach.

    Args:
        entry_state: Entry boundary state mapping with ``x``, ``y``, and optional ``heading``.
        exit_state: Exit boundary state mapping with ``x``, ``y``, and optional ``heading``.
        graph: Lanelet routing graph.
        route_computer: Optional callback returning a route list for ``(entry_id, exit_id)``.
        top_k: Maximum number of top lanelet candidates considered per endpoint.
        max_distance: Maximum Euclidean distance threshold in metres.
        max_heading_error: Maximum heading discrepancy threshold in radians.
        heading_weight: Weight applied to heading error in the match score.

    Returns:
        Tuple ``(entry_match, exit_match, route_lanelet_ids)``, or None if no pair is routable.
    """
    if route_computer is None:
        def route_computer(entry_id: int, exit_id: int) -> list[int] | None:
            """Compute the shortest path directly on ``graph``.

            Args:
                entry_id: Entry lanelet ID.
                exit_id: Exit lanelet ID.

            Returns:
                List of lanelet IDs forming the route, or None if unreachable.
            """
            return graph.shortest_path(entry_id, exit_id)

    entry_candidates = _top_candidates(
        entry_state, graph,
        top_k=top_k, max_distance=max_distance,
        max_heading_error=max_heading_error, heading_weight=heading_weight,
    )
    exit_candidates = _top_candidates(
        exit_state, graph,
        top_k=top_k, max_distance=max_distance,
        max_heading_error=max_heading_error, heading_weight=heading_weight,
    )
    if not entry_candidates or not exit_candidates:
        return None

    pair_options = sorted(
        (
            (entry_cand.score + exit_cand.score, entry_cand, exit_cand)
            for entry_cand in entry_candidates
            for exit_cand in exit_candidates
            if entry_cand.lanelet_id != exit_cand.lanelet_id
        ),
        key=lambda triple: triple[0],
    )
    for _, entry_cand, exit_cand in pair_options:
        route = route_computer(entry_cand.lanelet_id, exit_cand.lanelet_id)
        if route:
            return entry_cand, exit_cand, list(route)
    return None



def _top_candidates(
    state: Mapping[str, Any],
    graph: LaneletGraphData,
    *,
    top_k: int,
    max_distance: float,
    max_heading_error: float,
    heading_weight: float,
) -> list[LaneletMatch]:
    """Return up to ``top_k`` qualifying lanelet matches sorted by ascending score.

    Args:
        state: Boundary state mapping with ``x``, ``y``, and optional ``heading``.
        graph: Lanelet routing graph.
        top_k: Maximum number of matches to return.
        max_distance: Maximum Euclidean distance threshold in metres.
        max_heading_error: Maximum heading discrepancy threshold in radians.
        heading_weight: Weight applied to heading error in the score.

    Returns:
        List of up to ``top_k`` best-scoring ``LaneletMatch`` objects.
    """
    x = float(state["x"])
    y = float(state["y"])
    heading = float(state.get("heading", 0.0))
    options: list[LaneletMatch] = []
    for lanelet in graph.lanelets.values():
        candidate = score_lanelet_candidate(
            (x, y), heading, lanelet, heading_weight=heading_weight,
        )
        if candidate.distance > max_distance or candidate.heading_error > max_heading_error:
            continue
        options.append(candidate)
    options.sort(key=lambda c: c.score)
    return options[:top_k]



def _point_to_segment_distance(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    """Compute Euclidean distance from a 2D point to a finite line segment.

    Args:
        point: Query point ``(x, y)``.
        start: Segment start point ``(x, y)``.
        end: Segment end point ``(x, y)``.

    Returns:
        Shortest Euclidean distance in metres.
    """
    vx = end[0] - start[0]
    vy = end[1] - start[1]
    length_sq = vx * vx + vy * vy
    if length_sq <= 1e-12:
        return math.dist(point, start)
    t = ((point[0] - start[0]) * vx + (point[1] - start[1]) * vy) / length_sq
    t = max(0.0, min(1.0, t))
    projection = (start[0] + t * vx, start[1] + t * vy)
    return math.dist(point, projection)
