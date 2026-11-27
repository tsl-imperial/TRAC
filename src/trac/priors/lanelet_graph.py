# TRAC: Module for lanelet graph (src/trac/priors/lanelet_graph.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from heapq import heappop, heappush
from pathlib import Path
from typing import Any, Iterable, Mapping


Point = tuple[float, float]


@dataclass(frozen=True)
class LaneletRecord:
    lanelet_id: int
    centerline: tuple[Point, ...]
    successors: tuple[int, ...] = ()
    lefts: tuple[int, ...] = ()
    rights: tuple[int, ...] = ()
    speed_limit: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def centroid(self) -> Point:
        """Return the arithmetic mean ``(x, y)`` of the lanelet centerline vertices.

        Returns:
            Centroid ``(x, y)`` coordinates, or ``(0.0, 0.0)`` when centerline is empty.
        """
        if not self.centerline:
            return (0.0, 0.0)
        xs = [point[0] for point in self.centerline]
        ys = [point[1] for point in self.centerline]
        return (sum(xs) / len(xs), sum(ys) / len(ys))


@dataclass
class LaneletGraphData:
    map_id: str
    lanelets: dict[int, LaneletRecord]

    def neighbors(self, lanelet_id: int) -> tuple[int, ...]:
        """Return deduplicated in-graph neighbor lanelet IDs (successors, lefts, rights).

        Args:
            lanelet_id: Source lanelet identifier.

        Returns:
            Ordered tuple of adjacent lanelet IDs present in ``self.lanelets``.
        """
        lanelet = self.lanelets[lanelet_id]
        ordered = []
        for neighbor in (*lanelet.successors, *lanelet.lefts, *lanelet.rights):
            if neighbor in self.lanelets and neighbor not in ordered:
                ordered.append(neighbor)
        return tuple(ordered)

    def edge_weight(self, source_lanelet_id: int, target_lanelet_id: int) -> float:
        """Compute Euclidean distance between source and target lanelet centroids.

        Args:
            source_lanelet_id: Source lanelet identifier.
            target_lanelet_id: Target lanelet identifier.

        Returns:
            Centroid-to-centroid Euclidean distance in metres.
        """
        source = self.lanelets[source_lanelet_id].centroid
        target = self.lanelets[target_lanelet_id].centroid
        return math.dist(source, target)

    def shortest_path(self, entry_lanelet_id: int, exit_lanelet_id: int) -> list[int] | None:
        """Compute the minimum-weight lanelet sequence via Dijkstra's algorithm.

        Args:
            entry_lanelet_id: Starting lanelet identifier.
            exit_lanelet_id: Destination lanelet identifier.

        Returns:
            Ordered list of lanelet IDs from entry to exit, or None if unreachable.
        """
        if entry_lanelet_id not in self.lanelets or exit_lanelet_id not in self.lanelets:
            return None
        if entry_lanelet_id == exit_lanelet_id:
            return [entry_lanelet_id]

        distances: dict[int, float] = {entry_lanelet_id: 0.0}
        parents: dict[int, int | None] = {entry_lanelet_id: None}
        heap: list[tuple[float, int]] = [(0.0, entry_lanelet_id)]

        while heap:
            current_distance, lanelet_id = heappop(heap)
            if current_distance > distances.get(lanelet_id, float("inf")):
                continue
            if lanelet_id == exit_lanelet_id:
                return _reconstruct_path(parents, exit_lanelet_id)
            for neighbor in self.neighbors(lanelet_id):
                candidate_distance = current_distance + self.edge_weight(lanelet_id, neighbor)
                if candidate_distance < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate_distance
                    parents[neighbor] = lanelet_id
                    heappush(heap, (candidate_distance, neighbor))
        return None

    def with_geometric_successors(
        self,
        *,
        max_gap_m: float = 5.0,
        max_heading_err_deg: float = 90.0,
        per_node: int = 3,
    ) -> "LaneletGraphData":
        """Return a new graph with successors augmented from lanelet geometry.

        For each source lanelet, find up to ``per_node`` other lanelets whose
        start endpoint sits within ``max_gap_m`` of the source's end endpoint
        and whose start-heading agrees with the source's end-heading within
        ``max_heading_err_deg`` degrees. Append them as additional successors.
        Existing successors / lefts / rights are preserved unchanged; only new
        successor edges are added (closest gap first, ties broken by smaller
        heading error).

        The default ``max_heading_err_deg=90.0`` is the principled cut-off
        between a turn (≤90°) and an oncoming-direction lanelet (>90°, up to
        the 180° wrap-around for direct head-on). Empirically this is what's
        needed to catch turn-onset connectors at intersections — e.g. the
        left-turn-curve lanelet whose centerline starts already curving away
        from the through-lane's end-heading by 60–80°.

        This is a pure post-process. The original graph is not mutated and the
        OSM source is not modified. It is intended to recover routing
        connections that exist in lanelet geometry (shared endpoint nodes) but
        are absent from the explicit ``routing_graph.following()`` output —
        notably the consecutive ring lanelets in roundabout maps and turn
        connectors at intersections that lack an explicit ``next`` relation.

        Args:
            max_gap_m: Maximum endpoint-to-startpoint gap in metres for adding a successor.
            max_heading_err_deg: Maximum heading discrepancy in degrees.
            per_node: Maximum number of geometric successors appended per lanelet.

        Returns:
            New ``LaneletGraphData`` containing the augmented successor edges.
        """
        max_herr = math.radians(max_heading_err_deg)
        new_lanelets: dict[int, LaneletRecord] = {}
        for lanelet_id, record in self.lanelets.items():
            existing_neighbors = set(self.neighbors(lanelet_id))
            new_successors = list(record.successors)
            if record.centerline and len(record.centerline) >= 2:
                end_point = record.centerline[-1]
                end_heading = math.atan2(
                    record.centerline[-1][1] - record.centerline[-2][1],
                    record.centerline[-1][0] - record.centerline[-2][0],
                )
                candidates: list[tuple[float, float, int]] = []
                for neighbor_id, neighbor_record in self.lanelets.items():
                    if neighbor_id == lanelet_id or neighbor_id in existing_neighbors:
                        continue
                    if not neighbor_record.centerline or len(neighbor_record.centerline) < 2:
                        continue
                    start_point = neighbor_record.centerline[0]
                    gap = math.dist(end_point, start_point)
                    if gap > max_gap_m:
                        continue
                    start_heading = math.atan2(
                        neighbor_record.centerline[1][1] - neighbor_record.centerline[0][1],
                        neighbor_record.centerline[1][0] - neighbor_record.centerline[0][0],
                    )
                    heading_err = abs(_wrap_to_pi(start_heading - end_heading))
                    if heading_err > max_herr:
                        continue
                    candidates.append((gap, heading_err, neighbor_id))
                candidates.sort()
                for _, _, neighbor_id in candidates[:per_node]:
                    new_successors.append(neighbor_id)
            new_lanelets[lanelet_id] = LaneletRecord(
                lanelet_id=record.lanelet_id,
                centerline=record.centerline,
                successors=tuple(new_successors),
                lefts=record.lefts,
                rights=record.rights,
                speed_limit=record.speed_limit,
                metadata=dict(record.metadata),
            )
        return LaneletGraphData(map_id=self.map_id, lanelets=new_lanelets)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the lanelet graph into a JSON-compatible dictionary.

        Returns:
            Dictionary containing ``map_id`` and serialized lanelet records.
        """
        return {
            "map_id": self.map_id,
            "lanelets": {
                str(lanelet_id): {
                    **asdict(lanelet),
                    "centerline": [list(point) for point in lanelet.centerline],
                    "successors": list(lanelet.successors),
                    "lefts": list(lanelet.lefts),
                    "rights": list(lanelet.rights),
                }
                for lanelet_id, lanelet in self.lanelets.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LaneletGraphData":
        """Deserialize a ``LaneletGraphData`` instance from a mapping payload.

        Args:
            payload: Dictionary containing ``map_id`` and ``lanelets`` entries.

        Returns:
            Reconstructed ``LaneletGraphData`` instance.
        """
        lanelets = {
            int(lanelet_id): LaneletRecord(
                lanelet_id=int(record.get("lanelet_id", lanelet_id)),
                centerline=tuple((float(x), float(y)) for x, y in record.get("centerline", [])),
                successors=tuple(int(value) for value in record.get("successors", [])),
                lefts=tuple(int(value) for value in record.get("lefts", [])),
                rights=tuple(int(value) for value in record.get("rights", [])),
                speed_limit=float(record.get("speed_limit", 0.0)),
                metadata=dict(record.get("metadata", {})),
            )
            for lanelet_id, record in payload.get("lanelets", {}).items()
        }
        return cls(map_id=str(payload["map_id"]), lanelets=lanelets)

    def save_json(self, path: str | Path) -> Path:
        """Write this lanelet graph as formatted JSON to ``path``.

        Args:
            path: Destination file path (parent directories created automatically).

        Returns:
            Resolved ``Path`` written on disk.
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return output_path

    @classmethod
    def load_json(cls, path: str | Path) -> "LaneletGraphData":
        """Load a ``LaneletGraphData`` instance from a JSON file.

        Args:
            path: Path to the serialized JSON lanelet graph.

        Returns:
            Loaded ``LaneletGraphData`` instance.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def to_networkx(self) -> Any:
        """Convert this lanelet graph into a ``networkx.DiGraph`` view.

        Returns:
            Directed NetworkX graph populated with node attributes and edge lengths.
        """
        try:
            import networkx as nx
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
            raise ModuleNotFoundError("networkx is required to materialize a DiGraph view") from exc

        graph = nx.DiGraph()
        for lanelet_id, lanelet in self.lanelets.items():
            centroid_x, centroid_y = lanelet.centroid
            graph.add_node(
                lanelet_id,
                length=_polyline_length(lanelet.centerline),
                speed_limit=lanelet.speed_limit,
                centroid_x=centroid_x,
                centroid_y=centroid_y,
            )
            for neighbor in self.neighbors(lanelet_id):
                graph.add_edge(lanelet_id, neighbor, length=self.edge_weight(lanelet_id, neighbor))
        return graph



def build_lanelet_graph(map_id: str, lanelets: Iterable[LaneletRecord]) -> LaneletGraphData:
    """Build a ``LaneletGraphData`` indexed by ``lanelet_id``.

    Args:
        map_id: Unique map identifier string.
        lanelets: Iterable of ``LaneletRecord`` objects.

    Returns:
        Constructed ``LaneletGraphData`` instance.
    """
    return LaneletGraphData(map_id=map_id, lanelets={lanelet.lanelet_id: lanelet for lanelet in lanelets})



def load_osm_to_lanelet_graph_data(
    osm_path: str | Path,
    *,
    lat_location: float,
    lon_location: float,
    x_utm: float,
    y_utm: float,
    map_id: str,
) -> LaneletGraphData:
    """Load an OpenStreetMap lanelet2 file and project it into local UTM coordinates.

    Args:
        osm_path: Path to the ``.osm`` lanelet2 map file.
        lat_location: Recording latitude used to determine the UTM zone.
        lon_location: Recording longitude used to determine the UTM zone.
        x_utm: Recording local UTM x-origin in metres.
        y_utm: Recording local UTM y-origin in metres.
        map_id: Identifier assigned to the resulting graph.

    Returns:
        ``LaneletGraphData`` built from the lanelet2 routing graph.
    """
    try:
        import lanelet2
        import lanelet2.geometry as geom
        import lanelet2.traffic_rules as tr
        import utm
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ModuleNotFoundError(
            "lanelet2 and utm are required for OSM-to-lanelet graph loading. "
            "On Linux, install project dependencies with `uv sync` (lanelet2 wheels are on PyPI); "
            "on macOS, install lanelet2 separately. "
            "Use JSON fixtures in tests when those system dependencies are unavailable."
        ) from exc

    _, _, zone_number, zone_letter = utm.from_latlon(float(lat_location), float(lon_location))
    origin_lat, origin_lon = utm.to_latlon(float(x_utm), float(y_utm), zone_number, zone_letter)

    origin = lanelet2.io.Origin(origin_lat, origin_lon)
    projector = lanelet2.projection.UtmProjector(origin)
    ll_map = lanelet2.io.load(str(osm_path), projector)

    traffic_rules = tr.create(tr.Locations.Germany, tr.Participants.Vehicle)
    routing_graph = lanelet2.routing.RoutingGraph(ll_map, traffic_rules)

    lanelets: dict[int, LaneletRecord] = {}
    for lanelet in ll_map.laneletLayer:
        lanelet_id = int(lanelet.id)
        centerline = tuple((float(point.x), float(point.y)) for point in lanelet.centerline)
        lanelets[lanelet_id] = LaneletRecord(
            lanelet_id=lanelet_id,
            centerline=centerline,
            successors=tuple(int(item.id) for item in routing_graph.following(lanelet, withLaneChanges=True)),
            lefts=tuple(int(item.id) for item in routing_graph.lefts(lanelet)),
            rights=tuple(int(item.id) for item in routing_graph.rights(lanelet)),
            speed_limit=_extract_speed_limit(lanelet, lanelet2),
            metadata={
                "length": float(geom.length2d(lanelet)),
                "source_osm": str(osm_path),
                "latLocation": float(lat_location),
                "lonLocation": float(lon_location),
                "xUtmOrigin": float(x_utm),
                "yUtmOrigin": float(y_utm),
            },
        )
    return LaneletGraphData(map_id=str(map_id), lanelets=lanelets)


def load_lanelet2_graph(*args: Any, **kwargs: Any) -> LaneletGraphData:
    """Alias forwarding to ``load_osm_to_lanelet_graph_data``.

    Args:
        *args: Positional arguments forwarded to ``load_osm_to_lanelet_graph_data``.
        **kwargs: Keyword arguments forwarded to ``load_osm_to_lanelet_graph_data``.

    Returns:
        Loaded ``LaneletGraphData`` instance.
    """
    return load_osm_to_lanelet_graph_data(*args, **kwargs)



def _wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians to the interval ``[-pi, pi)``.

    Args:
        angle: Angle in radians.

    Returns:
        Wrapped angle in radians.
    """
    return (angle + math.pi) % (2 * math.pi) - math.pi



def _reconstruct_path(parents: Mapping[int, int | None], lanelet_id: int) -> list[int]:
    """Reconstruct a forward lanelet ID path from Dijkstra parent pointers.

    Args:
        parents: Mapping from lanelet ID to predecessor lanelet ID (or None at root).
        lanelet_id: Terminal destination lanelet ID.

    Returns:
        Ordered list of lanelet IDs from root to ``lanelet_id``.
    """
    route: list[int] = [lanelet_id]
    cursor = lanelet_id
    while parents.get(cursor) is not None:
        cursor = int(parents[cursor])
        route.append(cursor)
    route.reverse()
    return route



def _polyline_length(points: Iterable[Point]) -> float:
    """Compute cumulative Euclidean arc length of a 2D polyline.

    Args:
        points: Iterable of ``(x, y)`` coordinates.

    Returns:
        Total polyline length in metres.
    """
    total = 0.0
    previous: Point | None = None
    for point in points:
        if previous is not None:
            total += math.dist(previous, point)
        previous = point
    return total


def _extract_speed_limit(lanelet: Any, lanelet2_module: Any) -> float:
    """Extract numeric speed limit from a lanelet2 lanelet's regulatory elements.

    Args:
        lanelet: Lanelet2 lanelet object.
        lanelet2_module: Imported ``lanelet2`` module reference.

    Returns:
        Numeric speed limit value, or ``0.0`` when none is declared.
    """
    for element in getattr(lanelet, "regulatoryElements", []):
        if isinstance(element, lanelet2_module.core.SpeedLimit):
            speed_limit = getattr(element, "speedLimit", 0.0)
            try:
                return float(speed_limit)
            except TypeError:
                return float(getattr(speed_limit, "value", 0.0))
    return 0.0
