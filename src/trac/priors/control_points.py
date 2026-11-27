# TRAC: Module for control points (src/trac/priors/control_points.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math
from typing import Iterable

from .lanelet_graph import LaneletGraphData


Point = tuple[float, float]



def route_to_control_points(graph: LaneletGraphData, route_lanelet_ids: Iterable[int]) -> list[Point]:
    """Concatenate lanelet centerlines along a route into deduplicated 2D control points.

    Args:
        graph: Lanelet routing graph containing lanelet geometry.
        route_lanelet_ids: Ordered sequence of lanelet IDs along the route.

    Returns:
        Deduplicated list of ``(x, y)`` control points.
    """
    points: list[Point] = []
    for lanelet_id in route_lanelet_ids:
        lanelet = graph.lanelets[lanelet_id]
        source = list(lanelet.centerline) if lanelet.centerline else [lanelet.centroid]
        for point in source:
            if not points or point != points[-1]:
                points.append(point)
    return points



def project_point_onto_polyline(point: Point, polyline: list[Point]) -> tuple[Point, int, float]:
    """Project ``point`` onto the closest point of ``polyline``.

    Returns ``(projection_xy, segment_idx, t)`` where ``segment_idx`` is the
    index of the segment containing the projection (i.e. the segment from
    ``polyline[segment_idx]`` to ``polyline[segment_idx + 1]``) and ``t`` is
    the parameter in ``[0, 1]`` along that segment. ``t = 0`` means the
    projection coincides with the segment's start vertex; ``t = 1`` with its
    end vertex. The endpoints of the polyline are valid clamped projections.

    Args:
        point: Query 2D coordinates ``(x, y)``.
        polyline: Non-empty sequence of 2D polyline vertices.

    Returns:
        Tuple ``(projection_xy, segment_idx, t)`` locating the closest point.
    """
    if not polyline:
        raise ValueError("polyline must contain at least one point")
    if len(polyline) == 1:
        return polyline[0], 0, 0.0
    best_distance_sq = float("inf")
    best_projection: Point = polyline[0]
    best_segment_idx = 0
    best_t = 0.0
    for segment_idx in range(len(polyline) - 1):
        start = polyline[segment_idx]
        end = polyline[segment_idx + 1]
        vx = end[0] - start[0]
        vy = end[1] - start[1]
        length_sq = vx * vx + vy * vy
        if length_sq <= 1e-12:
            projection = start
            t = 0.0
        else:
            t = ((point[0] - start[0]) * vx + (point[1] - start[1]) * vy) / length_sq
            t = max(0.0, min(1.0, t))
            projection = (start[0] + t * vx, start[1] + t * vy)
        dx = point[0] - projection[0]
        dy = point[1] - projection[1]
        distance_sq = dx * dx + dy * dy
        if distance_sq < best_distance_sq:
            best_distance_sq = distance_sq
            best_projection = projection
            best_segment_idx = segment_idx
            best_t = t
    return best_projection, best_segment_idx, best_t



def _segment_point(polyline: list[Point], segment_idx: int, t: float) -> Point:
    """Linearly interpolate a point along ``polyline[segment_idx : segment_idx + 2]``.

    Args:
        polyline: Polyline vertices.
        segment_idx: Index of the segment start vertex.
        t: Interpolation fraction in ``[0, 1]``.

    Returns:
        Interpolated ``(x, y)`` point.
    """
    start = polyline[segment_idx]
    end = polyline[segment_idx + 1]
    return (
        start[0] + t * (end[0] - start[0]),
        start[1] + t * (end[1] - start[1]),
    )



def _slice_polyline_from(polyline: list[Point], segment_idx: int, t: float) -> list[Point]:
    """Return the sub-polyline that begins at ``(segment_idx, t)`` and ends at
    the original polyline's last vertex.

    Args:
        polyline: Source polyline vertices.
        segment_idx: Segment index of the start cut.
        t: Interpolation parameter along ``segment_idx``.

    Returns:
        Sliced polyline from the projected start to the polyline end.
    """
    projection = _segment_point(polyline, segment_idx, t)
    tail = list(polyline[segment_idx + 1:])
    if tail and math.dist(projection, tail[0]) < 1e-9:
        return tail
    return [projection, *tail]



def _slice_polyline_to(polyline: list[Point], segment_idx: int, t: float) -> list[Point]:
    """Return the sub-polyline that begins at the original polyline's first
    vertex and ends at ``(segment_idx, t)``.

    Args:
        polyline: Source polyline vertices.
        segment_idx: Segment index of the end cut.
        t: Interpolation parameter along ``segment_idx``.

    Returns:
        Sliced polyline from the polyline start to the projected end.
    """
    projection = _segment_point(polyline, segment_idx, t)
    head = list(polyline[: segment_idx + 1])
    if head and math.dist(head[-1], projection) < 1e-9:
        return head
    return [*head, projection]



def _slice_polyline_between(
    polyline: list[Point], start_idx: int, start_t: float, end_idx: int, end_t: float,
) -> list[Point]:
    """Slice the polyline between two projections. Falls back to a degenerate
    two-point line if the projections are out of order (e.g. exit ahead of entry
    on the same lanelet, which can happen in noisy data).

    Args:
        polyline: Source polyline vertices.
        start_idx: Segment index of the entry projection.
        start_t: Interpolation parameter along ``start_idx``.
        end_idx: Segment index of the exit projection.
        end_t: Interpolation parameter along ``end_idx``.

    Returns:
        Deduplicated sub-polyline between the two projected points.
    """
    proj_start = _segment_point(polyline, start_idx, start_t)
    proj_end = _segment_point(polyline, end_idx, end_t)
    if start_idx > end_idx or (start_idx == end_idx and start_t > end_t):
        return [proj_start, proj_end]
    middle = list(polyline[start_idx + 1 : end_idx + 1])
    combined: list[Point] = [proj_start, *middle, proj_end]
    return _dedup_adjacent(combined)



def _dedup_adjacent(points: list[Point]) -> list[Point]:
    """Drop consecutive points within ``1e-9`` Euclidean distance of the previous kept point.

    Args:
        points: Input sequence of 2D points.

    Returns:
        List of 2D points with near-duplicate adjacent entries removed.
    """
    if not points:
        return []
    deduped: list[Point] = [points[0]]
    for point in points[1:]:
        if math.dist(deduped[-1], point) > 1e-9:
            deduped.append(point)
    return deduped



def clip_route_centerline(
    graph: LaneletGraphData,
    route_lanelet_ids: Iterable[int],
    entry_xy: Point,
    exit_xy: Point,
) -> list[Point]:
    """Return the route polyline clipped to the sub-arc the agent actually
    traversed.

    Dijkstra returns a sequence of *lanelet IDs*, but each lanelet's centerline
    extends over the full geometric extent of the lanelet — including portions
    upstream of the entry observation on the first lanelet and downstream of
    the exit observation on the last lanelet. This helper projects
    ``entry_xy`` onto the first lanelet's centerline and ``exit_xy`` onto the
    last lanelet's centerline, then slices each so the returned polyline starts
    exactly at the entry projection and ends exactly at the exit projection.

    Middle lanelets keep their full centerlines (the agent traversed them in
    full by definition of the route). When the route consists of a single
    lanelet, both projections are taken on that lanelet's centerline and the
    polyline is sliced between them.

    Args:
        graph: Lanelet routing graph containing lanelet centerlines.
        route_lanelet_ids: Ordered lanelet IDs forming the route.
        entry_xy: Agent entry position ``(x, y)``.
        exit_xy: Agent exit position ``(x, y)``.

    Returns:
        Clipped and deduplicated route centerline polyline.
    """
    ids = list(route_lanelet_ids)
    if not ids:
        return []

    if len(ids) == 1:
        lanelet = graph.lanelets[ids[0]]
        if not lanelet.centerline or len(lanelet.centerline) < 2:
            source = list(lanelet.centerline) if lanelet.centerline else [lanelet.centroid]
            return _dedup_adjacent(source)
        cl = list(lanelet.centerline)
        _, entry_idx, entry_t = project_point_onto_polyline(entry_xy, cl)
        _, exit_idx, exit_t = project_point_onto_polyline(exit_xy, cl)
        return _slice_polyline_between(cl, entry_idx, entry_t, exit_idx, exit_t)

    first_lanelet = graph.lanelets[ids[0]]
    if first_lanelet.centerline and len(first_lanelet.centerline) >= 2:
        first_cl = list(first_lanelet.centerline)
        _, entry_idx, entry_t = project_point_onto_polyline(entry_xy, first_cl)
        first_part = _slice_polyline_from(first_cl, entry_idx, entry_t)
    else:
        first_part = list(first_lanelet.centerline) or [first_lanelet.centroid]

    middle_parts: list[Point] = []
    for lanelet_id in ids[1:-1]:
        lanelet = graph.lanelets[lanelet_id]
        if lanelet.centerline:
            middle_parts.extend(lanelet.centerline)
        else:
            middle_parts.append(lanelet.centroid)

    last_lanelet = graph.lanelets[ids[-1]]
    if last_lanelet.centerline and len(last_lanelet.centerline) >= 2:
        last_cl = list(last_lanelet.centerline)
        _, exit_idx, exit_t = project_point_onto_polyline(exit_xy, last_cl)
        last_part = _slice_polyline_to(last_cl, exit_idx, exit_t)
    else:
        last_part = list(last_lanelet.centerline) or [last_lanelet.centroid]

    combined: list[Point] = [*first_part, *middle_parts, *last_part]
    return _dedup_adjacent(combined)



def downsample_control_points(points: list[Point], *, max_points: int = 8) -> list[Point]:
    """Uniformly subsample polyline control points by index while preserving endpoints.

    Args:
        points: Input polyline control points.
        max_points: Maximum number of control points to retain.

    Returns:
        Subsampled list of control points including both endpoints.
    """
    if len(points) <= max_points:
        return list(points)
    keep_indices = {0, len(points) - 1}
    if max_points > 2:
        step = (len(points) - 1) / (max_points - 1)
        for idx in range(1, max_points - 1):
            keep_indices.add(round(step * idx))
    return [points[idx] for idx in sorted(keep_indices)]



def downsample_control_points_by_arc_length(
    points: list[Point],
    *,
    target_spacing_m: float = 5.0,
    min_points: int = 3,
    max_points: int = 32,
) -> list[Point]:
    """Pick a subset of the input polyline whose pairwise distances are roughly
    equal to ``target_spacing_m``. The number of selected points scales with the
    total arc length of the polyline (longer routes -> more control points),
    clamped to ``[min_points, max_points]``.

    The first and last input points are always kept. Adjacent duplicates that
    fall out of the rounding are deduplicated so downstream spline samplers
    can rely on strict monotonicity.

    Args:
        points: Input polyline vertices.
        target_spacing_m: Desired arc-length spacing between consecutive points in metres.
        min_points: Minimum number of output control points.
        max_points: Maximum number of output control points.

    Returns:
        Arc-length downsampled polyline preserving the first and last points.
    """
    if len(points) <= max(2, min_points):
        return list(points)
    cumulative = [0.0]
    for prev, curr in zip(points[:-1], points[1:]):
        cumulative.append(cumulative[-1] + math.dist(prev, curr))
    total_length = cumulative[-1]
    if total_length <= 0.0:
        return [points[0], points[-1]]

    n_points = int(round(total_length / max(target_spacing_m, 1e-6))) + 1
    n_points = max(min_points, min(max_points, n_points))
    n_points = min(n_points, len(points))
    if n_points <= 2:
        return [points[0], points[-1]]

    targets = [total_length * i / (n_points - 1) for i in range(n_points)]
    selected: list[int] = []
    cursor = 0
    for target in targets:
        while cursor < len(cumulative) - 1 and cumulative[cursor + 1] < target:
            cursor += 1
        if (cursor + 1 < len(cumulative)
                and abs(cumulative[cursor + 1] - target) < abs(cumulative[cursor] - target)):
            idx = cursor + 1
        else:
            idx = cursor
        if not selected or idx != selected[-1]:
            selected.append(idx)
    if selected[0] != 0:
        selected.insert(0, 0)
    if selected[-1] != len(points) - 1:
        selected.append(len(points) - 1)
    return [points[i] for i in selected]
