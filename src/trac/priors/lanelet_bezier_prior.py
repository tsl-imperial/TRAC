# TRAC: Module for lanelet bezier prior (src/trac/priors/lanelet_bezier_prior.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from trac.data.class_taxonomy import is_motorised_class_id, is_motorised_raw

from .control_points import (
    clip_route_centerline,
    downsample_control_points,
    downsample_control_points_by_arc_length,
)
from .lanelet_graph import LaneletGraphData
from .lanelet_match import match_pair_with_reachability, match_state_to_lanelet
from .route_cache import RouteCache

@dataclass
class PriorGenerationResult:
    prior_xy: list[list[float]]
    timestamps: list[float]
    heading: list[float]
    speed: list[float]
    prior_type: str
    lanelet_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this prior generation result to a plain dictionary.

        Returns:
            Dictionary containing prior trajectory arrays, type, and metadata.
        """
        payload = asdict(self)
        payload["lanelet_metadata"] = dict(self.lanelet_metadata)
        return payload


_SUPPORTED_CURVE_TYPES = ("bezier", "catmull_rom")
_SUPPORTED_DOWNSAMPLE_MODES = ("none", "index", "arc_length")
ROUTED_PRIOR_TYPES = frozenset({"bezier", "catmull_rom"})


class LaneletBezierPriorGenerator:
    def __init__(
        self,
        lanelet_graphs: Mapping[str, LaneletGraphData] | None = None,
        route_cache: RouteCache | None = None,
        *,
        curve_type: str = "catmull_rom",
        downsample_mode: str = "arc_length",
        max_control_points: int = 32,
        target_spacing_m: float = 5.0,
        min_arc_length_points: int = 3,
        apply_geometric_stitching: bool = True,
        stitch_max_gap_m: float = 5.0,
        stitch_heading_err_tiers_deg: tuple[float, ...] = (60.0, 90.0),
        stitch_per_node: int = 3,
        match_top_k: int = 6,
    ) -> None:
        """Initialize the map-aware route prior generator.

        Args:
            lanelet_graphs: Optional mapping from ``map_id`` to ``LaneletGraphData``.
            route_cache: Optional shared ``RouteCache`` used when a single graph tier is active.
            curve_type: Curve sampler type (``"catmull_rom"`` or ``"bezier"``).
            downsample_mode: Control-point downsampling mode (``"none"``, ``"index"``, or ``"arc_length"``).
            max_control_points: Upper bound on retained control points.
            target_spacing_m: Target arc-length spacing in metres for ``arc_length`` downsampling.
            min_arc_length_points: Minimum control point count for ``arc_length`` downsampling.
            apply_geometric_stitching: Whether to augment lanelet successors from geometry.
            stitch_max_gap_m: Maximum endpoint gap in metres for geometric successor stitching.
            stitch_heading_err_tiers_deg: Ordered heading-error thresholds in degrees tried per tier.
            stitch_per_node: Maximum geometric successors added per lanelet.
            match_top_k: Top-K candidate lanelets checked per endpoint during joint matching.
        """
        if curve_type not in _SUPPORTED_CURVE_TYPES:
            raise ValueError(
                f"unknown curve_type {curve_type!r}; expected one of {_SUPPORTED_CURVE_TYPES}"
            )
        if downsample_mode not in _SUPPORTED_DOWNSAMPLE_MODES:
            raise ValueError(
                f"unknown downsample_mode {downsample_mode!r}; expected one of {_SUPPORTED_DOWNSAMPLE_MODES}"
            )
        if not stitch_heading_err_tiers_deg:
            raise ValueError("stitch_heading_err_tiers_deg must contain at least one value")
        # Always try tight thresholds first, only expand if no route is found.
        self.stitch_heading_err_tiers_deg = tuple(sorted(stitch_heading_err_tiers_deg))
        self.route_cache = route_cache or RouteCache()
        self.curve_type = curve_type
        self.downsample_mode = downsample_mode
        self.max_control_points = max_control_points
        self.target_spacing_m = target_spacing_m
        self.min_arc_length_points = min_arc_length_points
        self.apply_geometric_stitching = apply_geometric_stitching
        self.stitch_max_gap_m = stitch_max_gap_m
        self.stitch_per_node = stitch_per_node
        self.match_top_k = match_top_k
        self.lanelet_graphs: dict[str, LaneletGraphData] = {}
        self._stitched_tiers: dict[str, tuple[LaneletGraphData, ...]] = {}
        self._tier_route_caches: dict[str, tuple[RouteCache, ...]] = {}
        for map_id, graph in (lanelet_graphs or {}).items():
            self._install_graph(graph)

    def _build_tiers(self, graph: LaneletGraphData) -> tuple[LaneletGraphData, ...]:
        """Return the tiered stitched-graph variants for `graph`, tightest first.

        When stitching is disabled, returns a single-element tuple containing the
        original graph; the rest of the pipeline iterates the tuple identically
        in either case.

        Args:
            graph: Base lanelet routing graph.

        Returns:
            Tuple of ``LaneletGraphData`` tiers ordered from tightest to loosest stitching.
        """
        if not self.apply_geometric_stitching:
            return (graph,)
        return tuple(
            graph.with_geometric_successors(
                max_gap_m=self.stitch_max_gap_m,
                max_heading_err_deg=h,
                per_node=self.stitch_per_node,
            )
            for h in self.stitch_heading_err_tiers_deg
        )

    def _install_graph(self, graph: LaneletGraphData) -> None:
        """Build stitched tiers and per-tier route caches for a lanelet graph.

        Args:
            graph: Base ``LaneletGraphData`` to register under ``graph.map_id``.
        """
        tiers = self._build_tiers(graph)
        self._stitched_tiers[graph.map_id] = tiers
        # Use the externally-supplied route_cache when there is only one tier
        # (no stitching, or a single tier was configured); otherwise give each
        # tier its own RouteCache so routes computed at one tightness do not
        # leak into the cache key-space of another.
        if len(tiers) == 1:
            self._tier_route_caches[graph.map_id] = (self.route_cache,)
        else:
            self._tier_route_caches[graph.map_id] = tuple(RouteCache() for _ in tiers)
        # Expose the loosest tier through `lanelet_graphs` for legacy callers and
        # diagnostics that expect a single LaneletGraphData per map_id.
        self.lanelet_graphs[graph.map_id] = tiers[-1]

    def register_graph(self, graph: LaneletGraphData) -> None:
        """Register or replace the lanelet routing graph for ``graph.map_id``.

        Args:
            graph: ``LaneletGraphData`` instance to install.
        """
        self._install_graph(graph)

    def __call__(self, **kwargs: Any) -> PriorGenerationResult:
        """Forward keyword arguments to ``generate_single``.

        Args:
            **kwargs: Keyword arguments accepted by ``generate_single``.

        Returns:
            Generated ``PriorGenerationResult``.
        """
        return self.generate_single(**kwargs)

    def generate_batch(self, agents: Iterable[Mapping[str, Any]]) -> list[PriorGenerationResult]:
        """Generate route priors for a sequence of agent payload mappings.

        Args:
            agents: Iterable of keyword-argument mappings for ``generate_single``.

        Returns:
            List of ``PriorGenerationResult`` objects in input order.
        """
        return [self.generate_single(**dict(agent)) for agent in agents]

    def generate_single(
        self,
        *,
        map_id: str,
        positions_xy: Sequence[Sequence[float]],
        timestamps: Sequence[float] | None,
        entry_state: Mapping[str, Any],
        exit_state: Mapping[str, Any],
        class_id: int | None = None,
        class_name: str | None = None,
    ) -> PriorGenerationResult:
        """Generate a map-aware or linear fallback prior trajectory for one agent.

        Args:
            map_id: Map identifier selecting the registered lanelet graph.
            positions_xy: Reference position sequence whose length and endpoints define the horizon.
            timestamps: Optional per-step timestamps in seconds.
            entry_state: Observed entry boundary state mapping.
            exit_state: Observed exit boundary state mapping.
            class_id: Optional canonical class identifier.
            class_name: Optional raw or canonical class name string.

        Returns:
            ``PriorGenerationResult`` with sampled positions, kinematics, and metadata.
        """
        seq_length = len(positions_xy)
        if seq_length == 0:
            return PriorGenerationResult(
                prior_xy=[],
                timestamps=[],
                heading=[],
                speed=[],
                prior_type="failed",
                lanelet_metadata={"reason": "empty_sequence", "map_id": map_id},
            )

        normalized_timestamps = normalize_timestamps(seq_length=seq_length, timestamps=timestamps)
        start_xy = tuple(float(v) for v in positions_xy[0])
        end_xy = tuple(float(v) for v in positions_xy[-1])

        if not is_vehicle_agent(class_id=class_id, class_name=class_name):
            return linear_prior_result(
                start_xy=start_xy,
                end_xy=end_xy,
                seq_length=seq_length,
                timestamps=normalized_timestamps,
                prior_type="linear",
                lanelet_metadata={"reason": "non_vehicle", "map_id": map_id},
            )

        tiers = self._stitched_tiers.get(map_id)
        tier_caches = self._tier_route_caches.get(map_id)
        if not tiers:
            return linear_prior_result(
                start_xy=start_xy,
                end_xy=end_xy,
                seq_length=seq_length,
                timestamps=normalized_timestamps,
                prior_type="linear",
                lanelet_metadata={"reason": "missing_map", "map_id": map_id},
            )

        # Tiered stitching + joint matching with reachability: walk the
        # stitched-graph tiers from tightest to loosest. At each tier, enumerate
        # the top-K (entry, exit) candidate pairs and pick the lowest-combined-
        # matcher-score pair for which a Dijkstra route exists. Stop at the
        # first tier that yields a routable pair so that scenes routable under
        # tight stitching are not given the looser graph's extra detour edges
        # (which Dijkstra can prefer when their centroid distances are short
        # but the corresponding centerline geometry is wiggly).
        joint: tuple[Any, Any, list[int]] | None = None
        graph: LaneletGraphData = tiers[-1]
        cache_hit = False

        for tier_idx, tier_graph in enumerate(tiers):
            tier_cache = tier_caches[tier_idx]
            tier_hits: list[bool] = []

            def _route_via_cache(
                entry_id: int, exit_id: int,
                _cache: RouteCache = tier_cache,
                _graph: LaneletGraphData = tier_graph,
                _hits: list[bool] = tier_hits,
            ) -> list[int] | None:
                """Resolve a lanelet route through the tier's ``RouteCache`` and record hits.

                Args:
                    entry_id: Entry lanelet ID.
                    exit_id: Exit lanelet ID.
                    _cache: Bound tier ``RouteCache`` instance.
                    _graph: Bound tier ``LaneletGraphData`` instance.
                    _hits: Bound accumulator list recording cache-hit booleans.

                Returns:
                    List of route lanelet IDs, or None if unreachable.
                """
                route, was_hit = _cache.get_route(_graph, entry_id, exit_id)
                if route is not None:
                    _hits.append(was_hit)
                return route

            candidate = match_pair_with_reachability(
                entry_state, exit_state, tier_graph,
                route_computer=_route_via_cache,
                top_k=self.match_top_k,
            )
            if candidate is not None:
                joint = candidate
                graph = tier_graph
                cache_hit = tier_hits[-1] if tier_hits else False
                break

        if joint is not None:
            entry_match, exit_match, route_lanelet_ids = joint
        else:
            # Fall back to single-endpoint matching on the loosest tier purely
            # to classify the failure reason (lanelet_match_failed vs
            # route_not_found) in the metadata. The prior itself is linear in
            # either case.
            loosest = tiers[-1]
            entry_match = match_state_to_lanelet(entry_state, loosest)
            exit_match = match_state_to_lanelet(exit_state, loosest)
            if entry_match is None or exit_match is None:
                return linear_prior_result(
                    start_xy=start_xy,
                    end_xy=end_xy,
                    seq_length=seq_length,
                    timestamps=normalized_timestamps,
                    prior_type="linear",
                    lanelet_metadata={
                        "reason": "lanelet_match_failed",
                        "map_id": map_id,
                        "entry_lanelet_id": None if entry_match is None else entry_match.lanelet_id,
                        "exit_lanelet_id": None if exit_match is None else exit_match.lanelet_id,
                    },
                )
            return linear_prior_result(
                start_xy=start_xy,
                end_xy=end_xy,
                seq_length=seq_length,
                timestamps=normalized_timestamps,
                prior_type="linear",
                lanelet_metadata={
                    "reason": "route_not_found",
                    "map_id": map_id,
                    "entry_lanelet_id": entry_match.lanelet_id,
                    "exit_lanelet_id": exit_match.lanelet_id,
                },
            )

        raw_centerline_points = clip_route_centerline(
            graph, route_lanelet_ids, start_xy, end_xy,
        )
        if self.downsample_mode == "index":
            centerline_control_points = downsample_control_points(
                raw_centerline_points, max_points=self.max_control_points,
            )
        elif self.downsample_mode == "arc_length":
            centerline_control_points = downsample_control_points_by_arc_length(
                raw_centerline_points,
                target_spacing_m=self.target_spacing_m,
                min_points=self.min_arc_length_points,
                max_points=self.max_control_points,
            )
        else:
            centerline_control_points = list(raw_centerline_points)
        if len(centerline_control_points) < 2:
            return linear_prior_result(
                start_xy=start_xy,
                end_xy=end_xy,
                seq_length=seq_length,
                timestamps=normalized_timestamps,
                prior_type="linear",
                lanelet_metadata={
                    "reason": "insufficient_control_points",
                    "map_id": map_id,
                    "route_lanelet_ids": route_lanelet_ids,
                },
            )

        # Anchor the Bezier endpoints to the observed boundary positions. The Bezier
        # curve passes exactly through its first and last control points, so this
        # makes the prior start at the actual entry observation and end at the actual
        # exit observation. Interior control points (from Dijkstra-routed lanelet
        # centerlines) shape the curve's interior. Without anchoring, long entry/exit
        # lanelets put the curve's endpoints at the centerline's lateral boundary,
        # which can be many metres from where the agent actually entered/exited.
        control_points = (start_xy, *centerline_control_points[1:-1], end_xy)

        if self.curve_type == "catmull_rom":
            curve_positions = sample_catmull_rom_spline(control_points, seq_length=seq_length)
            prior_type = "catmull_rom"
        else:
            curve_positions = sample_bezier_curve(control_points, seq_length=seq_length)
            prior_type = "bezier"
        headings, speeds = derive_heading_and_speed(curve_positions, normalized_timestamps)
        return PriorGenerationResult(
            prior_xy=[[float(x), float(y)] for x, y in curve_positions],
            timestamps=normalized_timestamps,
            heading=headings,
            speed=speeds,
            prior_type=prior_type,
            lanelet_metadata={
                "map_id": map_id,
                "entry_lanelet_id": entry_match.lanelet_id,
                "exit_lanelet_id": exit_match.lanelet_id,
                "entry_match_distance": entry_match.distance,
                "exit_match_distance": exit_match.distance,
                "entry_heading_error": entry_match.heading_error,
                "exit_heading_error": exit_match.heading_error,
                "route_lanelet_ids": list(route_lanelet_ids),
                "control_points": [[float(x), float(y)] for x, y in control_points],
                "route_cache_hit": cache_hit,
                "curve_type": prior_type,
                "downsample_mode": self.downsample_mode,
            },
        )



def is_vehicle_agent(*, class_id: int | None, class_name: str | None) -> bool:
    """Return whether an agent belongs to a motorised vehicle class.

    Args:
        class_id: Optional integer class identifier.
        class_name: Optional raw or canonical class name string.

    Returns:
        True if the agent is a motorised vehicle eligible for lanelet routing.
    """
    if class_id is not None:
        try:
            return is_motorised_class_id(int(class_id))
        except ValueError:
            pass
    if class_name is None:
        return False
    try:
        return is_motorised_raw(str(class_name).strip().lower())
    except ValueError:
        return False



def normalize_timestamps(*, seq_length: int, timestamps: Sequence[float] | None, dt: float = 0.04) -> list[float]:
    """Validate provided timestamps or synthesize a uniform grid at spacing ``dt``.

    Args:
        seq_length: Expected number of timesteps.
        timestamps: Optional non-decreasing sequence of timestamps in seconds.
        dt: Default timestep spacing in seconds when ``timestamps`` is None.

    Returns:
        List of ``seq_length`` float timestamps.
    """
    if timestamps is None:
        return [idx * dt for idx in range(seq_length)]
    values = [float(value) for value in timestamps]
    if len(values) != seq_length:
        raise ValueError("timestamps length must equal seq_length")
    if any(curr < prev for prev, curr in zip(values[:-1], values[1:])):
        raise ValueError("timestamps must be monotonic non-decreasing")
    return values



def linear_prior_result(
    *,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    seq_length: int,
    timestamps: Sequence[float],
    prior_type: str,
    lanelet_metadata: Mapping[str, Any],
) -> PriorGenerationResult:
    """Construct a straight-line fallback ``PriorGenerationResult``.

    Args:
        start_xy: Entry position ``(x, y)``.
        end_xy: Exit position ``(x, y)``.
        seq_length: Number of output timesteps.
        timestamps: Per-step timestamps in seconds.
        prior_type: Prior type tag recorded in the result.
        lanelet_metadata: Metadata dictionary explaining the fallback reason.

    Returns:
        Linearly interpolated ``PriorGenerationResult``.
    """
    positions = linear_interpolation(start_xy, end_xy, seq_length)
    headings, speeds = derive_heading_and_speed(positions, timestamps)
    return PriorGenerationResult(
        prior_xy=[[float(x), float(y)] for x, y in positions],
        timestamps=[float(value) for value in timestamps],
        heading=headings,
        speed=speeds,
        prior_type=prior_type,
        lanelet_metadata=dict(lanelet_metadata),
    )



def linear_interpolation(start_xy: tuple[float, float], end_xy: tuple[float, float], seq_length: int) -> list[tuple[float, float]]:
    """Linearly interpolate ``seq_length`` 2D points between ``start_xy`` and ``end_xy``.

    Args:
        start_xy: Starting 2D coordinates.
        end_xy: Ending 2D coordinates.
        seq_length: Number of sampled points.

    Returns:
        List of ``(x, y)`` tuples along the straight segment.
    """
    if seq_length <= 1:
        return [tuple(float(v) for v in start_xy)]
    positions: list[tuple[float, float]] = []
    for idx in range(seq_length):
        tau = idx / (seq_length - 1)
        x = (1.0 - tau) * start_xy[0] + tau * end_xy[0]
        y = (1.0 - tau) * start_xy[1] + tau * end_xy[1]
        positions.append((x, y))
    return positions



def sample_bezier_curve(control_points: Sequence[tuple[float, float]], *, seq_length: int) -> list[tuple[float, float]]:
    """Uniformly sample a Bezier curve defined by ``control_points``.

    Args:
        control_points: Ordered sequence of 2D Bezier control points.
        seq_length: Number of output samples in ``[0, 1]``.

    Returns:
        List of ``seq_length`` sampled ``(x, y)`` curve points.
    """
    if seq_length <= 1:
        return [tuple(float(v) for v in control_points[0])]
    if len(control_points) == 2:
        return linear_interpolation(tuple(control_points[0]), tuple(control_points[1]), seq_length)

    sampled: list[tuple[float, float]] = []
    for idx in range(seq_length):
        tau = idx / (seq_length - 1)
        sampled.append(_de_casteljau(control_points, tau))
    return sampled



def sample_catmull_rom_spline(
    control_points: Sequence[tuple[float, float]],
    *,
    seq_length: int,
    alpha: float = 0.5,
) -> list[tuple[float, float]]:
    """Centripetal Catmull-Rom spline through the given control points.

    Unlike a Bezier curve (whose interior control points only pull the curve),
    Catmull-Rom interpolates every control point — each CP lies on the spline
    by construction. Phantom endpoints are added by reflection so the curve also
    passes exactly through the first and last control points.

    Falls back to a constant value for 1 CP and to linear interpolation for 2 CPs.
    Centripetal parameterization (alpha=0.5) avoids cusps and self-intersections.

    Args:
        control_points: Ordered sequence of 2D control points to interpolate.
        seq_length: Number of uniformly parameterized output samples.
        alpha: Knot parameterization exponent (0.5 for centripetal).

    Returns:
        List of sampled ``(x, y)`` spline coordinates.
    """
    if seq_length <= 0:
        return []
    if len(control_points) == 0:
        return []
    if seq_length == 1 or len(control_points) == 1:
        return [tuple(float(v) for v in control_points[0])]
    if len(control_points) == 2:
        return linear_interpolation(tuple(control_points[0]), tuple(control_points[1]), seq_length)

    pts = [(float(p[0]), float(p[1])) for p in control_points]
    phantom_before = (2.0 * pts[0][0] - pts[1][0], 2.0 * pts[0][1] - pts[1][1])
    phantom_after = (2.0 * pts[-1][0] - pts[-2][0], 2.0 * pts[-1][1] - pts[-2][1])
    extended = [phantom_before, *pts, phantom_after]

    knots = [0.0]
    for i in range(len(extended) - 1):
        d = math.dist(extended[i], extended[i + 1])
        knots.append(knots[-1] + max(d**alpha, 1e-9))

    t_min = knots[1]
    t_max = knots[-2]
    num_segments = len(extended) - 3

    sampled: list[tuple[float, float]] = []
    seg_idx = 0
    for sample_idx in range(seq_length):
        tau = sample_idx / (seq_length - 1)
        t = t_min + tau * (t_max - t_min)
        while seg_idx < num_segments - 1 and t > knots[seg_idx + 2]:
            seg_idx += 1
        sampled.append(
            _catmull_rom_segment(
                extended[seg_idx], extended[seg_idx + 1],
                extended[seg_idx + 2], extended[seg_idx + 3],
                knots[seg_idx], knots[seg_idx + 1],
                knots[seg_idx + 2], knots[seg_idx + 3],
                t,
            )
        )
    return sampled



def _catmull_rom_segment(
    p0: tuple[float, float], p1: tuple[float, float],
    p2: tuple[float, float], p3: tuple[float, float],
    t0: float, t1: float, t2: float, t3: float,
    t: float,
) -> tuple[float, float]:
    """Barry-Goldman pyramidal evaluation of one Catmull-Rom segment.

    The returned point lies on the curve segment that connects p1 (at t1) to
    p2 (at t2). p0 and p3 act as tangent shoulders.

    Args:
        p0: Leading shoulder control point.
        p1: Segment start control point.
        p2: Segment end control point.
        p3: Trailing shoulder control point.
        t0: Knot value at ``p0``.
        t1: Knot value at ``p1``.
        t2: Knot value at ``p2``.
        t3: Knot value at ``p3``.
        t: Evaluation parameter in ``[t1, t2]``.

    Returns:
        Evaluated ``(x, y)`` spline point at parameter ``t``.
    """
    def _lerp(a: tuple[float, float], b: tuple[float, float],
              ta: float, tb: float, ti: float) -> tuple[float, float]:
        """Linearly interpolate between points ``a`` and ``b`` across knots ``[ta, tb]``.

        Args:
            a: Start 2D point.
            b: End 2D point.
            ta: Start knot value.
            tb: End knot value.
            ti: Evaluation parameter.

        Returns:
            Interpolated ``(x, y)`` point.
        """
        denom = tb - ta
        if abs(denom) < 1e-12:
            return a
        w = (ti - ta) / denom
        return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)

    a1 = _lerp(p0, p1, t0, t1, t)
    a2 = _lerp(p1, p2, t1, t2, t)
    a3 = _lerp(p2, p3, t2, t3, t)
    b1 = _lerp(a1, a2, t0, t2, t)
    b2 = _lerp(a2, a3, t1, t3, t)
    return _lerp(b1, b2, t1, t2, t)



def derive_heading_and_speed(
    positions_xy: Sequence[Sequence[float]],
    timestamps: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Estimate per-step heading (radians) and speed (m/s) via finite differences.

    Args:
        positions_xy: Sequence of 2D positions ``[x, y]``.
        timestamps: Matching sequence of timestamps in seconds.

    Returns:
        Tuple ``(headings, speeds)`` of lists matching the input length.
    """
    if len(positions_xy) != len(timestamps):
        raise ValueError("positions and timestamps must have matching lengths")
    if not positions_xy:
        return [], []

    headings: list[float] = []
    speeds: list[float] = []
    for idx, point in enumerate(positions_xy):
        prev_idx = max(0, idx - 1)
        next_idx = min(len(positions_xy) - 1, idx + 1)
        if next_idx == prev_idx:
            headings.append(0.0)
            speeds.append(0.0)
            continue
        prev_point = positions_xy[prev_idx]
        next_point = positions_xy[next_idx]
        dt = timestamps[next_idx] - timestamps[prev_idx]
        if abs(dt) < 1e-12:
            headings.append(0.0)
            speeds.append(0.0)
            continue
        dx = float(next_point[0]) - float(prev_point[0])
        dy = float(next_point[1]) - float(prev_point[1])
        headings.append(math.atan2(dy, dx))
        speeds.append(math.hypot(dx, dy) / abs(dt))
    return headings, speeds



def _de_casteljau(control_points: Sequence[tuple[float, float]], tau: float) -> tuple[float, float]:
    """Evaluate a Bezier curve at parameter ``tau`` using De Casteljau's algorithm.

    Args:
        control_points: Non-empty sequence of 2D Bezier control points.
        tau: Curve parameter in ``[0, 1]``.

    Returns:
        Evaluated ``(x, y)`` point on the Bezier curve.
    """
    working = [(float(x), float(y)) for x, y in control_points]
    while len(working) > 1:
        next_level: list[tuple[float, float]] = []
        for start, end in zip(working[:-1], working[1:]):
            x = (1.0 - tau) * start[0] + tau * end[0]
            y = (1.0 - tau) * start[1] + tau * end[1]
            next_level.append((x, y))
        working = next_level
    return working[0]



def audit_scene_records(
    scene_record_dir: Path,
    *,
    track_store_dir: Path | None = None,
) -> dict[str, Any]:
    """Summarize prior types, fallback reasons, class coverage, and prior ADE over scene JSONs.

    Args:
        scene_record_dir: Directory containing serialized scene record JSON files.
        track_store_dir: Optional directory of HDF5 track stores for joining slim scene indices.

    Returns:
        Audit summary dictionary with counts, cache hit rate, prior ADE, and sanity bounds.
    """
    prior_type_counts: Counter[str] = Counter()
    linear_reason_counts: Counter[str] = Counter()
    map_id_counts: Counter[str] = Counter()
    ego_class_counts: Counter[str] = Counter()
    ego_raw_class_counts: Counter[str] = Counter()
    class_id_counts: Counter[str] = Counter()
    route_cache_hits = 0
    route_cache_total = 0
    ego_ade_values: list[float] = []
    ego_ade_by_prior_type: dict[str, list[float]] = {}
    ego_length_zero_count = 0
    ego_width_zero_count = 0
    context_length_zero_count = 0
    context_width_zero_count = 0
    heading_min: float | None = None
    heading_max: float | None = None
    heading_record_count = 0

    track_handles: dict[str, Any] = {}
    try:
        for path in sorted(scene_record_dir.glob("*.json")):
            # Skip audit-output siblings that may live in the same dir on rerun.
            if path.name in {"prior_audit.json", "context_prior_summary.json"}:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "ego_track_id" not in payload and "ego_seq_length" not in payload:
                continue  # not a scene index / scene record
            lanelet_metadata = payload.get("lanelet_metadata", {})
            prior_type = lanelet_metadata.get("prior_type") or lanelet_metadata.get("reason") or "unknown"
            prior_type_counts[prior_type] += 1
            if prior_type == "linear":
                linear_reason_counts[str(lanelet_metadata.get("reason", "unknown"))] += 1
            map_id_counts[str(payload.get("map_id", "unknown"))] += 1
            ego_class_counts[str(payload.get("ego_class_name", "unknown"))] += 1
            ego_raw_class_counts[str(payload.get("ego_class_name_raw", payload.get("ego_class_name", "unknown")))] += 1
            class_id_counts[str(payload.get("ego_class_id", -1))] += 1

            if "route_cache_hit" in lanelet_metadata:
                route_cache_total += 1
                route_cache_hits += int(bool(lanelet_metadata.get("route_cache_hit")))

            ego_positions = payload.get("ego_positions_xy", [])
            ego_heading_list = payload.get("ego_heading", [])
            if not ego_positions and track_store_dir is not None:
                ego_positions, ego_heading_list = _read_ego_window_from_track_store(
                    payload, track_store_dir=track_store_dir, track_handles=track_handles,
                )

            ego_prior = payload.get("ego_prior_xy", [])
            if ego_positions and len(ego_positions) == len(ego_prior):
                per_timestep = [
                    math.dist((float(gt[0]), float(gt[1])), (float(prior[0]), float(prior[1])))
                    for gt, prior in zip(ego_positions, ego_prior)
                ]
                if per_timestep:
                    ade_value = sum(per_timestep) / len(per_timestep)
                    ego_ade_values.append(ade_value)
                    ego_ade_by_prior_type.setdefault(prior_type, []).append(ade_value)

            ego_static = payload.get("ego_static_features", [0.0, 0.0, -1.0])
            if len(ego_static) >= 2:
                ego_length_zero_count += int(float(ego_static[0]) <= 0.0 or math.isnan(float(ego_static[0])))
                ego_width_zero_count += int(float(ego_static[1]) <= 0.0 or math.isnan(float(ego_static[1])))
            for static in payload.get("context_static_features", []):
                if len(static) < 2:
                    continue
                context_length_zero_count += int(float(static[0]) <= 0.0 or math.isnan(float(static[0])))
                context_width_zero_count += int(float(static[1]) <= 0.0 or math.isnan(float(static[1])))

            for heading in ego_heading_list:
                heading_value = float(heading)
                heading_min = heading_value if heading_min is None else min(heading_min, heading_value)
                heading_max = heading_value if heading_max is None else max(heading_max, heading_value)
                heading_record_count += 1
    finally:
        for handle in track_handles.values():
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

    mean_ade_by_prior_type = {
        prior_type: sum(values) / len(values)
        for prior_type, values in sorted(ego_ade_by_prior_type.items())
        if values
    }

    return {
        "records": sum(prior_type_counts.values()),
        "map_id_counts": dict(sorted(map_id_counts.items())),
        "ego_class_counts": dict(sorted(ego_class_counts.items())),
        "ego_raw_class_counts": dict(sorted(ego_raw_class_counts.items())),
        "class_id_distribution": dict(sorted(class_id_counts.items())),
        "prior_type_counts": dict(sorted(prior_type_counts.items())),
        "linear_reason_counts": dict(sorted(linear_reason_counts.items())),
        "route_cache_hit_rate": 0.0 if route_cache_total == 0 else route_cache_hits / route_cache_total,
        "mean_ego_prior_ade": 0.0 if not ego_ade_values else sum(ego_ade_values) / len(ego_ade_values),
        "mean_ego_prior_ade_by_prior_type": mean_ade_by_prior_type,
        "ego_prior_ade_record_count": len(ego_ade_values),
        "static_feature_coverage": {
            "ego_length_zero_or_nan": ego_length_zero_count,
            "ego_width_zero_or_nan": ego_width_zero_count,
            "context_length_zero_or_nan": context_length_zero_count,
            "context_width_zero_or_nan": context_width_zero_count,
        },
        "heading_wrap_sanity": {
            "min": heading_min,
            "max": heading_max,
            "record_count": heading_record_count,
        },
    }


def _read_ego_window_from_track_store(
    payload: Mapping[str, Any],
    *,
    track_store_dir: Path,
    track_handles: dict[str, Any],
) -> tuple[list[list[float]], list[float]]:
    """Read scene-window ego positions (origin-relative) and heading from the track store.

    Returns ([], []) on any join failure so the caller can skip the record silently.
    The slim scene-index sidecar does not embed ego_positions_xy / ego_heading; this
    helper joins on recording_id (file) and ego_track_id (group), then slices by the
    scene's absolute entry/exit timestamps.

    Args:
        payload: Deserialized scene-index JSON record.
        track_store_dir: Directory containing per-recording ``.h5`` track stores.
        track_handles: Mutable cache mapping ``recording_id`` to open HDF5 store handles.

    Returns:
        Tuple ``(positions_rel, headings)`` for the ego window, or ``([], [])`` on miss.
    """
    from trac.data.track_store import open_store, read_track

    recording_id = str(payload.get("recording_id", ""))
    ego_track_id = str(payload.get("ego_track_id", ""))
    if not recording_id or not ego_track_id:
        return [], []

    ego_origin = payload.get("ego_origin_xy_abs", [0.0, 0.0])
    if len(ego_origin) != 2:
        return [], []
    origin_x, origin_y = float(ego_origin[0]), float(ego_origin[1])
    entry_t = float(payload.get("ego_entry_timestamp_abs", 0.0))
    exit_t = float(payload.get("ego_exit_timestamp_abs", 0.0))

    if recording_id not in track_handles:
        h5_path = track_store_dir / f"{recording_id}.h5"
        if not h5_path.exists():
            track_handles[recording_id] = None
        else:
            try:
                track_handles[recording_id] = open_store(h5_path)
            except Exception:
                track_handles[recording_id] = None
    handle = track_handles[recording_id]
    if handle is None:
        return [], []

    try:
        record = read_track(handle, ego_track_id)
    except (KeyError, ValueError):
        return [], []

    tolerance = 1e-3
    timestamps_abs = record.timestamps_abs
    mask = (timestamps_abs >= entry_t - tolerance) & (timestamps_abs <= exit_t + tolerance)
    positions_abs = record.positions_xy_abs[mask]
    heading_slice = record.heading[mask]
    if positions_abs.shape[0] == 0:
        return [], []
    positions_rel = [[float(p[0]) - origin_x, float(p[1]) - origin_y] for p in positions_abs]
    return positions_rel, [float(h) for h in heading_slice]



def _cli() -> int:
    """Run the command-line interface for auditing scene records or generating a prior.

    Returns:
        Process exit status code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Generate and audit lanelet Bezier priors.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="Audit already-serialized scene records.")
    audit_parser.add_argument("scene_record_dir", type=Path)

    generate_parser = subparsers.add_parser("generate", help="Generate a prior from a JSON payload.")
    generate_parser.add_argument("graph_json", type=Path)
    generate_parser.add_argument("agent_json", type=Path)

    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit_scene_records(args.scene_record_dir), indent=2, sort_keys=True))
        return 0

    graph = LaneletGraphData.load_json(args.graph_json)
    agent_payload = json.loads(args.agent_json.read_text(encoding="utf-8"))
    generator = LaneletBezierPriorGenerator({graph.map_id: graph})
    result = generator.generate_single(**agent_payload)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI smoke path
    raise SystemExit(_cli())
