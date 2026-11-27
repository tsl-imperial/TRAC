# TRAC: Module for preprocess ind round (src/trac/data/preprocess_ind_round.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from trac.data.class_taxonomy import (
    all_canonical_class_names,
    canonical_class_name,
    collapsed_class_id,
    default_ego_canonical_classes,
    normalize_class_label,
)
from trac.data.scene_record import BoundaryState, ContextMetadata, SceneIndex
from trac.data.track_store import build_track_store, records_from_rows, track_key
from trac.priors.lanelet_bezier_prior import LaneletBezierPriorGenerator


FRAME_RATE_HZ = 25.0
DEFAULT_DT = 1.0 / FRAME_RATE_HZ


@dataclass(frozen=True)
class NormalizedTrackRow:
    agent_id: str
    class_name: str
    class_id: int
    timestamp: float
    x: float
    y: float
    vx: float | None
    vy: float | None
    heading: float | None
    map_id: str
    scene_key: str
    recording_id: str = ""
    location_id: str = ""
    frame_rate: float = FRAME_RATE_HZ
    length: float = 0.0
    width: float = 0.0
    class_name_raw: str | None = None
    ax: float | None = None
    ay: float | None = None
    kinematics_source: str = "finite_diff"
    dataset_name: str = ""


def load_track_rows_csv(path: str | Path, *, dataset_name: str, dt: float = DEFAULT_DT) -> list[NormalizedTrackRow]:
    """Load and normalize track rows from a raw CSV file.

    Args:
        path: Path to the input track CSV file.
        dataset_name: Dataset identifier such as "ind" or "round".
        dt: Default time step in seconds when frame rate is not present.

    Returns:
        Sorted list of NormalizedTrackRow records.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return normalize_track_rows(reader, dataset_name=dataset_name, dt=dt)


def normalize_track_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    dataset_name: str,
    dt: float = DEFAULT_DT,
) -> list[NormalizedTrackRow]:
    """Normalize heterogeneous raw track row mappings into canonical records.

    Args:
        rows: Iterable of raw track row dictionaries.
        dataset_name: Dataset identifier attached to each normalized row.
        dt: Default time step in seconds when frame rate is omitted.

    Returns:
        List of NormalizedTrackRow sorted by (scene_key, agent_id, timestamp).
    """
    normalized: list[NormalizedTrackRow] = []
    for row in rows:
        agent_id = str(_pick_value(row, ["trackId", "track_id", "vehicle_id", "agent_id"]))
        class_name_raw = normalize_class_label(
            _pick_value(
                row,
                ["class_name_raw", "class", "class_name", "agent_type"],
                default="car",
            )
        )
        class_name, class_id = _resolve_class_fields(class_name_raw, row)
        frame_rate = float(_pick_value(row, ["frameRate", "frame_rate"], default=1.0 / dt if dt > 0 else FRAME_RATE_HZ))
        timestamp = _resolve_timestamp(row, dt=1.0 / frame_rate if frame_rate > 0 else dt)
        recording_id = str(
            _pick_value(
                row,
                ["recordingId", "recording_id", "scene_id"],
                default=_pick_value(row, ["locationId", "location_id", "map_id"], default="unknown-recording"),
            )
        )
        location_id = str(_pick_value(row, ["locationId", "location_id", "map_id"], default=recording_id))
        normalized.append(
            NormalizedTrackRow(
                agent_id=agent_id,
                class_name=class_name,
                class_name_raw=class_name_raw,
                class_id=class_id,
                timestamp=timestamp,
                x=float(_pick_value(row, ["xCenter", "x_center", "x", "center_x"])),
                y=float(_pick_value(row, ["yCenter", "y_center", "y", "center_y"])),
                vx=_optional_float(row, ["xVelocity", "vx", "velocity_x"]),
                vy=_optional_float(row, ["yVelocity", "vy", "velocity_y"]),
                heading=_optional_heading(row, ["heading", "yaw", "psi"]),
                map_id=location_id,
                scene_key=f"{dataset_name}:{recording_id}",
                recording_id=recording_id,
                location_id=location_id,
                frame_rate=frame_rate,
                length=float(_pick_value(row, ["length"], default=0.0)),
                width=float(_pick_value(row, ["width"], default=0.0)),
                ax=_optional_float(row, ["xAcceleration", "ax", "acceleration_x"]),
                ay=_optional_float(row, ["yAcceleration", "ay", "acceleration_y"]),
                kinematics_source=_kinematics_source_from_values(
                    vx=_optional_float(row, ["xVelocity", "vx", "velocity_x"]),
                    vy=_optional_float(row, ["yVelocity", "vy", "velocity_y"]),
                    ax=_optional_float(row, ["xAcceleration", "ax", "acceleration_x"]),
                    ay=_optional_float(row, ["yAcceleration", "ay", "acceleration_y"]),
                ),
                dataset_name=dataset_name,
            )
        )
    normalized.sort(key=lambda row: (row.scene_key, row.agent_id, row.timestamp))
    return normalized


def _materialize_agent(
    rows: Sequence[NormalizedTrackRow],
    *,
    prior_generator: LaneletBezierPriorGenerator,
    ego_origin_xy: tuple[float, float],
    ego_origin_time: float,
) -> dict[str, Any]:
    """Generate a map-aware prior and ego-relative kinematics for one agent track.

    Args:
        rows: Time-ordered NormalizedTrackRow sequence for a single agent.
        prior_generator: Map-aware prior generator instance.
        ego_origin_xy: Ego entry position (x, y) in absolute coordinates.
        ego_origin_time: Ego entry timestamp in seconds.

    Returns:
        Dictionary of ego-relative positions, prior, mask, kinematics, boundary
        states, and lanelet metadata.
    """
    absolute_positions = [[row.x, row.y] for row in rows]
    absolute_timestamps = [row.timestamp for row in rows]
    entry_state_abs = boundary_state_from_rows(rows, index=0)
    exit_state_abs = boundary_state_from_rows(rows, index=-1)
    prior_result = prior_generator.generate_single(
        map_id=rows[0].map_id,
        positions_xy=absolute_positions,
        timestamps=absolute_timestamps,
        entry_state=entry_state_abs.__dict__,
        exit_state=exit_state_abs.__dict__,
        class_id=rows[0].class_id,
        class_name=rows[0].class_name,
    )

    positions_xy = [[row.x - ego_origin_xy[0], row.y - ego_origin_xy[1]] for row in rows]
    prior_xy = [[point[0] - ego_origin_xy[0], point[1] - ego_origin_xy[1]] for point in prior_result.prior_xy]
    timestamps = [timestamp - ego_origin_time for timestamp in absolute_timestamps]

    velocity_xy = derive_velocity_xy(
        positions_xy,
        timestamps,
        fallback_vx=[row.vx for row in rows],
        fallback_vy=[row.vy for row in rows],
    )
    heading = derive_heading(positions_xy, velocity_xy, fallback_heading=[row.heading for row in rows])
    acceleration_xy = derive_acceleration_xy(velocity_xy, timestamps)
    entry_state = BoundaryState(
        x=positions_xy[0][0],
        y=positions_xy[0][1],
        speed=_vector_norm(velocity_xy[0]),
        heading=heading[0],
        timestamp=timestamps[0],
    )
    exit_state = BoundaryState(
        x=positions_xy[-1][0],
        y=positions_xy[-1][1],
        speed=_vector_norm(velocity_xy[-1]),
        heading=heading[-1],
        timestamp=timestamps[-1],
    )
    return {
        "positions_xy": positions_xy,
        "prior_xy": prior_xy,
        "mask": [True] * len(rows),
        "seq_length": len(rows),
        "dt": _infer_dt(timestamps, default=1.0 / rows[0].frame_rate if rows[0].frame_rate > 0 else DEFAULT_DT),
        "timestamps": timestamps,
        "heading": heading,
        "velocity_xy": velocity_xy,
        "acceleration_xy": acceleration_xy,
        "entry_state": entry_state,
        "exit_state": exit_state,
        "prior_type": prior_result.prior_type,
        "lanelet_metadata": dict(prior_result.lanelet_metadata),
    }


def boundary_state_from_rows(rows: Sequence[NormalizedTrackRow], *, index: int) -> BoundaryState:
    """Extract a BoundaryState at the given frame index of a track.

    Args:
        rows: Time-ordered NormalizedTrackRow sequence for one agent.
        index: Frame index (supports negative indexing such as -1 for exit).

    Returns:
        BoundaryState containing position, speed, heading, and timestamp.
    """
    velocity_xy = derive_velocity_xy(
        [[item.x, item.y] for item in rows],
        [item.timestamp for item in rows],
        fallback_vx=[item.vx for item in rows],
        fallback_vy=[item.vy for item in rows],
    )
    heading = derive_heading([[item.x, item.y] for item in rows], velocity_xy, fallback_heading=[item.heading for item in rows])
    velocity_index = index if index >= 0 else len(rows) + index
    row = rows[index]
    return BoundaryState(
        x=row.x,
        y=row.y,
        speed=_vector_norm(velocity_xy[velocity_index]),
        heading=heading[velocity_index],
        timestamp=row.timestamp,
    )


def derive_velocity_xy(
    positions_xy: Sequence[Sequence[float]],
    timestamps: Sequence[float],
    *,
    fallback_vx: Sequence[float | None] | None = None,
    fallback_vy: Sequence[float | None] | None = None,
) -> list[list[float]]:
    """Compute 2D velocities from provided fallbacks or finite differences of positions.

    Args:
        positions_xy: Sequence of [x, y] positions.
        timestamps: Sequence of timestamps in seconds.
        fallback_vx: Optional sequence of pre-measured x velocities.
        fallback_vy: Optional sequence of pre-measured y velocities.

    Returns:
        List of [vx, vy] velocity pairs for each frame.
    """
    velocities: list[list[float]] = []
    for idx in range(len(positions_xy)):
        if fallback_vx is not None and fallback_vy is not None and fallback_vx[idx] is not None and fallback_vy[idx] is not None:
            velocities.append([float(fallback_vx[idx]), float(fallback_vy[idx])])
            continue
        prev_idx = max(0, idx - 1)
        next_idx = min(len(positions_xy) - 1, idx + 1)
        dt = timestamps[next_idx] - timestamps[prev_idx]
        if abs(dt) < 1e-12:
            velocities.append([0.0, 0.0])
            continue
        dx = float(positions_xy[next_idx][0]) - float(positions_xy[prev_idx][0])
        dy = float(positions_xy[next_idx][1]) - float(positions_xy[prev_idx][1])
        velocities.append([dx / dt, dy / dt])
    return velocities


def derive_heading(
    positions_xy: Sequence[Sequence[float]],
    velocity_xy: Sequence[Sequence[float]],
    *,
    fallback_heading: Sequence[float | None] | None = None,
) -> list[float]:
    """Derive wrapped headings in radians from fallbacks or velocity vectors.

    Args:
        positions_xy: Sequence of [x, y] positions.
        velocity_xy: Sequence of [vx, vy] velocities aligned with positions_xy.
        fallback_heading: Optional sequence of measured headings in radians.

    Returns:
        List of heading angles in radians wrapped to [-pi, pi).
    """
    headings: list[float] = []
    for idx, velocity in enumerate(velocity_xy):
        if fallback_heading is not None and fallback_heading[idx] is not None:
            headings.append(_wrap_to_pi(float(fallback_heading[idx])))
            continue
        vx, vy = float(velocity[0]), float(velocity[1])
        if abs(vx) < 1e-12 and abs(vy) < 1e-12 and idx > 0:
            headings.append(headings[-1])
            continue
        headings.append(math.atan2(vy, vx))
    return headings


def derive_acceleration_xy(velocity_xy: Sequence[Sequence[float]], timestamps: Sequence[float]) -> list[list[float]]:
    """Compute 2D accelerations via centered finite differences of velocity.

    Args:
        velocity_xy: Sequence of [vx, vy] velocities.
        timestamps: Sequence of timestamps in seconds.

    Returns:
        List of [ax, ay] acceleration pairs for each frame.
    """
    accelerations: list[list[float]] = []
    for idx in range(len(velocity_xy)):
        prev_idx = max(0, idx - 1)
        next_idx = min(len(velocity_xy) - 1, idx + 1)
        dt = timestamps[next_idx] - timestamps[prev_idx]
        if abs(dt) < 1e-12:
            accelerations.append([0.0, 0.0])
            continue
        dvx = float(velocity_xy[next_idx][0]) - float(velocity_xy[prev_idx][0])
        dvy = float(velocity_xy[next_idx][1]) - float(velocity_xy[prev_idx][1])
        accelerations.append([dvx / dt, dvy / dt])
    return accelerations


def intervals_overlap(interval_a: tuple[float, float], interval_b: tuple[float, float]) -> bool:
    """Check whether two closed scalar intervals overlap.

    Args:
        interval_a: First closed interval (start, end).
        interval_b: Second closed interval (start, end).

    Returns:
        True if the intervals share at least one point, False otherwise.
    """
    return max(interval_a[0], interval_b[0]) <= min(interval_a[1], interval_b[1])


def _group_rows_by_scene(rows: Sequence[NormalizedTrackRow]) -> dict[str, list[NormalizedTrackRow]]:
    """Group normalized track rows by their scene_key.

    Args:
        rows: Sequence of normalized track rows.

    Returns:
        Dictionary mapping scene_key to lists of rows.
    """
    grouped: dict[str, list[NormalizedTrackRow]] = defaultdict(list)
    for row in rows:
        grouped[row.scene_key].append(row)
    return grouped


def _coerce_normalized_rows(
    rows: Iterable[Mapping[str, Any]] | Iterable[NormalizedTrackRow],
    *,
    dataset_name: str,
    dt: float,
) -> list[NormalizedTrackRow]:
    """Return rows as NormalizedTrackRow objects, normalizing raw mappings if needed.

    Args:
        rows: Iterable of raw mappings or already-normalized track rows.
        dataset_name: Dataset identifier passed to normalize_track_rows.
        dt: Default time step in seconds passed to normalize_track_rows.

    Returns:
        List of NormalizedTrackRow records.
    """
    row_list = list(rows)
    if row_list and all(isinstance(row, NormalizedTrackRow) for row in row_list):
        return list(row_list)
    return normalize_track_rows(row_list, dataset_name=dataset_name, dt=dt)  # type: ignore[arg-type]


def _group_rows_by_agent(rows: Sequence[NormalizedTrackRow]) -> dict[str, list[NormalizedTrackRow]]:
    """Group normalized track rows by agent_id and sort each group by timestamp.

    Args:
        rows: Sequence of normalized track rows.

    Returns:
        Dictionary mapping agent_id to time-sorted lists of rows.
    """
    grouped: dict[str, list[NormalizedTrackRow]] = defaultdict(list)
    for row in rows:
        grouped[row.agent_id].append(row)
    for group in grouped.values():
        group.sort(key=lambda row: row.timestamp)
    return grouped


def _resolve_timestamp(row: Mapping[str, Any], *, dt: float) -> float:
    """Resolve a frame timestamp in seconds from explicit time or frame columns.

    Args:
        row: Raw track row mapping.
        dt: Frame period in seconds used when converting frame indices.

    Returns:
        Timestamp in seconds.
    """
    if any(key in row for key in ("timestamp", "time", "t")):
        return float(_pick_value(row, ["timestamp", "time", "t"]))
    if any(key in row for key in ("frame", "frame_id")):
        return float(_pick_value(row, ["frame", "frame_id"])) * dt
    raise KeyError("row is missing a timestamp/frame column")


def _resolve_class_fields(raw_name: str, row: Mapping[str, Any]) -> tuple[str, int]:
    """Resolve canonical class name and collapsed class ID for a raw class label.

    Args:
        raw_name: Normalized raw class label string.
        row: Raw track row mapping used as fallback if class is unrecognized.

    Returns:
        Tuple of (canonical_class_name, class_id), with class_id=-1 if unknown.
    """
    try:
        return canonical_class_name(raw_name), collapsed_class_id(raw_name)
    except ValueError:
        if "class_id" in row and row["class_id"] not in (None, ""):
            warnings.warn(f"Unknown raw class {raw_name!r}; preserving provided class_id", stacklevel=2)
            fallback_name = normalize_class_label(_pick_value(row, ["class_name"], default=raw_name))
            return fallback_name, int(row["class_id"])
        warnings.warn(f"Unknown raw class {raw_name!r}; dropping during preprocessing", stacklevel=2)
        return normalize_class_label(raw_name), -1


def _normalize_allowed_classes(values: set[str]) -> set[str]:
    """Normalize a set of class filter names to canonical taxonomy labels.

    Args:
        values: Set of raw or canonical class name strings.

    Returns:
        Set of canonical (or normalized fallback) class names.
    """
    normalized: set[str] = set()
    for value in values:
        try:
            normalized.add(canonical_class_name(value))
        except ValueError:
            normalized.add(normalize_class_label(value))
    return normalized


def _optional_float(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    """Extract the first non-empty key from a row as a float, or return None.

    Args:
        row: Raw track row mapping.
        keys: Candidate key names checked in order.

    Returns:
        Parsed float value, or None if no candidate key has a value.
    """
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return float(row[key])
    return None


def _kinematics_source_from_values(*, vx: float | None, vy: float | None, ax: float | None, ay: float | None) -> str:
    """Classify kinematics provenance from the presence of velocity and acceleration.

    Args:
        vx: Optional x velocity.
        vy: Optional y velocity.
        ax: Optional x acceleration.
        ay: Optional y acceleration.

    Returns:
        "csv" if all are present, "finite_diff" if both pairs are missing, else "mixed".
    """
    velocity_missing = vx is None or vy is None
    acceleration_missing = ax is None or ay is None
    if not velocity_missing and not acceleration_missing:
        return "csv"
    if velocity_missing and acceleration_missing:
        return "finite_diff"
    return "mixed"


def _optional_heading(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    """Extract an optional heading angle and normalize it into [-pi, pi).

    Args:
        row: Raw track row mapping.
        keys: Candidate heading key names checked in order.

    Returns:
        Wrapped heading in radians (converting from degrees if magnitude exceeds pi),
        or None if no heading is present.
    """
    value = _optional_float(row, keys)
    if value is None:
        return None
    if abs(value) > math.pi + 1e-6:
        value = math.radians(value)
    value = _wrap_to_pi(value)
    if abs(value) > math.pi + 1e-6:
        raise AssertionError(f"heading {value} is not wrapped to [-pi, pi]")
    return value


def _pick_value(row: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    """Return the first non-empty value for a list of candidate keys.

    Args:
        row: Input mapping.
        keys: Candidate key names checked in order.
        default: Optional default value returned if no key matches.

    Returns:
        Matched value or default.
    """
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    if default is not None:
        return default
    raise KeyError(f"missing required keys {keys}")


def _vector_norm(vector: Sequence[float]) -> float:
    """Compute the Euclidean norm of a 2D vector.

    Args:
        vector: Two-element numeric sequence [x, y].

    Returns:
        Euclidean length sqrt(x^2 + y^2).
    """
    return math.hypot(float(vector[0]), float(vector[1]))


def _infer_dt(timestamps: Sequence[float], default: float = DEFAULT_DT) -> float:
    """Estimate the mean positive frame interval from a timestamp sequence.

    Args:
        timestamps: Sequence of timestamps in seconds.
        default: Fallback interval when fewer than two increasing timestamps exist.

    Returns:
        Mean positive delta in seconds, or default.
    """
    if len(timestamps) < 2:
        return default
    deltas = [curr - prev for prev, curr in zip(timestamps[:-1], timestamps[1:]) if curr - prev > 1e-12]
    if not deltas:
        return default
    return sum(deltas) / len(deltas)


def _wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians into [-pi, pi).

    Args:
        angle: Angle in radians.

    Returns:
        Wrapped angle in radians.
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _trim_track_rows(rows: Sequence[NormalizedTrackRow], trim_seconds: float) -> list[NormalizedTrackRow]:
    """Trim a fixed duration in seconds from both ends of a track.

    Args:
        rows: Time-ordered track rows for one agent.
        trim_seconds: Seconds to remove from start and end. No-op when non-positive.

    Returns:
        Trimmed list of NormalizedTrackRow records.
    """
    if trim_seconds <= 0.0:
        return list(rows)
    start_time = rows[0].timestamp + trim_seconds
    end_time = rows[-1].timestamp - trim_seconds
    return [row for row in rows if start_time <= row.timestamp <= end_time]


def _is_stationary_agent(
    rows: Sequence[NormalizedTrackRow],
    *,
    displacement_threshold: float,
    speed_threshold: float,
) -> bool:
    """Check whether an agent track is stationary based on displacement and peak speed.

    Args:
        rows: Time-ordered track rows for one agent.
        displacement_threshold: Maximum net start-to-end displacement in meters.
        speed_threshold: Maximum peak speed in m/s.

    Returns:
        True if the track has fewer than two frames or falls within both thresholds.
    """
    if len(rows) < 2:
        return True
    displacement = math.dist((rows[0].x, rows[0].y), (rows[-1].x, rows[-1].y))
    velocity_xy = derive_velocity_xy(
        [[row.x, row.y] for row in rows],
        [row.timestamp for row in rows],
        fallback_vx=[row.vx for row in rows],
        fallback_vy=[row.vy for row in rows],
    )
    max_speed = max((_vector_norm(vector) for vector in velocity_xy), default=0.0)
    return displacement <= displacement_threshold and max_speed <= speed_threshold


def _is_loitering_agent(
    rows: Sequence[NormalizedTrackRow],
    *,
    mean_path_speed_threshold: float,
    min_duration_s: float,
) -> bool:
    """Drop ego that wanders over large displacement with a long low-mean-path-speed dwell.

    The existing _is_stationary_agent AND gate misses this case: a vehicle that
    travels 100+ m total path length (displacement clause is False) while spending
    hundreds of seconds at pedestrian-level mean speed (e.g. round-14-14: 107 m /
    641 s = 0.17 m/s). The min_duration_s guard keeps short slow junction maneuvers.
    Population note: calibration stats are computed on the post-stationary-filter
    population (agents that survived _is_stationary_agent), not raw unfiltered data.

    Args:
        rows: Time-ordered track rows for one agent.
        mean_path_speed_threshold: Minimum mean path speed in m/s required to keep the track.
        min_duration_s: Minimum track duration in seconds before the filter activates.

    Returns:
        True if the track qualifies as loitering and should be removed, else False.
    """
    if len(rows) < 2:
        return False
    duration = rows[-1].timestamp - rows[0].timestamp
    if duration < min_duration_s:
        return False
    path_length = sum(
        math.dist((rows[i].x, rows[i].y), (rows[i + 1].x, rows[i + 1].y))
        for i in range(len(rows) - 1)
    )
    mean_path_speed = path_length / duration
    return mean_path_speed < mean_path_speed_threshold


# class_id -> (length_m, width_m) fallbacks for agents with missing/zero dimensions in source data
_CLASS_DEFAULT_DIMENSIONS: dict[int, tuple[float, float]] = {
    0: (4.5, 1.8),   # car
    1: (8.0, 2.5),   # truck_bus
    2: (5.5, 2.0),   # medium_vehicle
    3: (2.0, 0.8),   # motorcycle
    4: (1.8, 0.5),   # bicycle
    5: (0.5, 0.5),   # pedestrian
}


def _static_features_from_rows(rows: Sequence[NormalizedTrackRow]) -> list[float]:
    """Extract [length, width, class_id] static features, substituting class defaults if missing.

    Args:
        rows: Non-empty sequence of normalized track rows for one agent.

    Returns:
        Three-element float list [length_m, width_m, class_id].
    """
    first = rows[0]
    length = float(first.length)
    width = float(first.width)
    if length <= 0.0 or width <= 0.0:
        default_l, default_w = _CLASS_DEFAULT_DIMENSIONS.get(first.class_id, (1.0, 1.0))
        warnings.warn(
            f"Zero/missing length or width for track {first.agent_id} "
            f"(class_id={first.class_id}); using class default {default_l}x{default_w}m",
            stacklevel=2,
        )
        length = default_l if length <= 0.0 else length
        width = default_w if width <= 0.0 else width
    return [length, width, float(first.class_id)]



def build_track_store_for_recording(
    rows: Iterable[Mapping[str, Any]] | Iterable[NormalizedTrackRow],
    *,
    dataset_name: str,
    output_h5_path: str | Path,
    compression: str = "lzf",
    dt: float = DEFAULT_DT,
) -> dict[str, Any]:
    """Normalize track rows for one recording and write its HDF5 track store.

    Args:
        rows: Iterable of raw mappings or normalized rows for a single recording.
        dataset_name: Dataset identifier string.
        output_h5_path: Destination HDF5 file path.
        compression: HDF5 dataset compression filter name.
        dt: Default time step in seconds when normalizing raw rows.

    Returns:
        Summary dictionary returned by build_track_store.
    """
    normalized = _coerce_normalized_rows(rows, dataset_name=dataset_name, dt=dt)
    return build_track_store(output_h5_path, records_from_rows(normalized), dataset_name=dataset_name, compression=compression)


def build_scene_indexes(
    rows: Iterable[Mapping[str, Any]] | Iterable[NormalizedTrackRow],
    *,
    dataset_name: str,
    prior_generator: LaneletBezierPriorGenerator | None = None,
    dt: float = DEFAULT_DT,
    ego_class_filter: set[str] | None = None,
    allowed_context_class_names: set[str] | None = None,
    trim_seconds: float = 1.0,
    drop_stationary_pos: float = 0.5,
    drop_stationary_speed: float = 0.5,
    loitering_mean_path_speed_threshold: float = 0.5,
    loitering_min_duration_s: float = 60.0,
    context_prior_dir: str | Path | None = None,
    context_prior_mode: str = "sidecar",
) -> tuple[list[SceneIndex], dict[str, int]]:
    """Build ego-centric SceneIndex records and optional context-prior sidecars.

    Args:
        rows: Iterable of raw mappings or normalized track rows.
        dataset_name: Dataset identifier string.
        prior_generator: Optional map-aware prior generator. Instantiates default if None.
        dt: Default time step in seconds when normalizing raw rows.
        ego_class_filter: Optional set of allowed canonical ego class names.
        allowed_context_class_names: Optional set of allowed canonical context class names.
        trim_seconds: Seconds trimmed from both ends of each track.
        drop_stationary_pos: Stationary filter displacement threshold in meters.
        drop_stationary_speed: Stationary filter peak speed threshold in m/s.
        loitering_mean_path_speed_threshold: Loitering filter mean speed threshold in m/s.
        loitering_min_duration_s: Minimum duration in seconds for the loitering filter.
        context_prior_dir: Optional root directory for writing context-prior HDF5 sidecars.
        context_prior_mode: Context prior storage mode ("sidecar" writes HDF5 files).

    Returns:
        Tuple of built SceneIndex list and a removal_counts dict tracking stationary
        and loitering ego removals.
    """
    normalized = _coerce_normalized_rows(rows, dataset_name=dataset_name, dt=dt)

    grouped_by_scene = _group_rows_by_scene(normalized)
    generator = prior_generator or LaneletBezierPriorGenerator()
    ego_classes = _normalize_allowed_classes(ego_class_filter or default_ego_canonical_classes())
    context_classes = _normalize_allowed_classes(allowed_context_class_names or all_canonical_class_names())

    scene_indexes: list[SceneIndex] = []
    removal_counts: dict[str, int] = {"stationary_removed": 0, "loitering_removed": 0}
    for scene_rows in grouped_by_scene.values():
        by_agent = _group_rows_by_agent(scene_rows)
        trimmed_by_agent = {
            agent_id: trimmed_rows
            for agent_id, agent_rows in by_agent.items()
            if len(trimmed_rows := _trim_track_rows(agent_rows, trim_seconds)) >= 2
        }
        for _, ego_rows in sorted(trimmed_by_agent.items()):
            if ego_rows[0].class_id < 0 or ego_rows[0].class_name not in ego_classes:
                continue
            if _is_stationary_agent(ego_rows, displacement_threshold=drop_stationary_pos, speed_threshold=drop_stationary_speed):
                removal_counts["stationary_removed"] += 1
                continue
            if _is_loitering_agent(ego_rows, mean_path_speed_threshold=loitering_mean_path_speed_threshold, min_duration_s=loitering_min_duration_s):
                removal_counts["loitering_removed"] += 1
                continue
            scene_index, context_priors = _build_scene_index(
                ego_rows,
                trimmed_by_agent,
                dataset_name=dataset_name,
                prior_generator=generator,
                allowed_context_class_names=context_classes,
            )
            if context_prior_mode == "sidecar" and context_prior_dir is not None:
                _write_context_prior_sidecar(Path(context_prior_dir), dataset_name, scene_index.scene_id, context_priors)
            scene_indexes.append(scene_index)
    return scene_indexes, removal_counts


def write_scene_indexes(indexes: Sequence[SceneIndex], output_dir: str | Path) -> list[Path]:
    """Serialize a sequence of SceneIndex objects to individual JSON files.

    Args:
        indexes: SceneIndex objects to write.
        output_dir: Destination directory created if needed.

    Returns:
        List of written JSON file paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in indexes:
        path = output_path / f"{index.scene_id}.json"
        index.save_json(path)
        paths.append(path)
    return paths


def preprocess_to_two_layer_store(
    rows: Iterable[Mapping[str, Any]] | Iterable[NormalizedTrackRow],
    *,
    dataset_name: str,
    prior_generator: LaneletBezierPriorGenerator | None = None,
    track_store_dir: str | Path,
    scene_index_dir: str | Path,
    context_prior_dir: str | Path | None = None,
    context_prior_mode: str = "sidecar",
    dt: float = DEFAULT_DT,
    trim_seconds: float = 1.0,
    drop_stationary_pos: float = 0.5,
    drop_stationary_speed: float = 0.5,
    loitering_mean_path_speed_threshold: float = 0.5,
    loitering_min_duration_s: float = 60.0,
    ego_class_filter: set[str] | None = None,
    allowed_context_class_names: set[str] | None = None,
    compression: str = "lzf",
) -> dict[str, Any]:
    """Build deduplicated HDF5 track stores, scene-index JSONs, and build summary.

    Args:
        rows: Iterable of raw mappings or normalized track rows.
        dataset_name: Dataset identifier string.
        prior_generator: Optional map-aware prior generator.
        track_store_dir: Output directory for per-recording HDF5 track stores.
        scene_index_dir: Output directory for per-scene JSON index files.
        context_prior_dir: Optional root directory for context-prior HDF5 sidecars.
        context_prior_mode: Context prior storage mode ("sidecar" or "lazy_regen").
        dt: Default time step in seconds when normalizing raw rows.
        trim_seconds: Seconds trimmed from both ends of each track.
        drop_stationary_pos: Stationary filter displacement threshold in meters.
        drop_stationary_speed: Stationary filter peak speed threshold in m/s.
        loitering_mean_path_speed_threshold: Loitering filter mean speed threshold in m/s.
        loitering_min_duration_s: Minimum duration in seconds for the loitering filter.
        ego_class_filter: Optional set of allowed canonical ego class names.
        allowed_context_class_names: Optional set of allowed canonical context class names.
        compression: HDF5 dataset compression filter name.

    Returns:
        Dictionary summarizing written stores, scene indexes, removals, and audit stats.
    """
    normalized = _coerce_normalized_rows(rows, dataset_name=dataset_name, dt=dt)

    by_recording = _group_rows_by_recording(normalized)
    track_store_summaries: list[dict[str, Any]] = []
    track_store_root = Path(track_store_dir)
    track_store_root.mkdir(parents=True, exist_ok=True)
    if context_prior_dir is not None:
        Path(context_prior_dir).mkdir(parents=True, exist_ok=True)

    for recording_id, recording_rows in sorted(by_recording.items()):
        summary = build_track_store_for_recording(
            recording_rows,
            dataset_name=dataset_name,
            output_h5_path=track_store_root / f"{recording_id}.h5",
            compression=compression,
            dt=dt,
        )
        track_store_summaries.append(summary)

    scene_indexes, removal_counts = build_scene_indexes(
        normalized,
        dataset_name=dataset_name,
        prior_generator=prior_generator,
        dt=dt,
        ego_class_filter=ego_class_filter,
        allowed_context_class_names=allowed_context_class_names,
        trim_seconds=trim_seconds,
        drop_stationary_pos=drop_stationary_pos,
        drop_stationary_speed=drop_stationary_speed,
        loitering_mean_path_speed_threshold=loitering_mean_path_speed_threshold,
        loitering_min_duration_s=loitering_min_duration_s,
        context_prior_dir=context_prior_dir,
        context_prior_mode=context_prior_mode,
    )
    scene_index_paths = write_scene_indexes(scene_indexes, scene_index_dir)

    context_counts = [len(index.context_track_ids) for index in scene_indexes]
    mean_context_count = statistics.mean(context_counts) if context_counts else 0.0
    build_summary = {
        "dataset_name": dataset_name,
        "track_stores": track_store_summaries,
        "scene_indexes_written": len(scene_index_paths),
        "mean_context_count": mean_context_count,
        "context_prior_mode": context_prior_mode,
        "stationary_removed": removal_counts["stationary_removed"],
        "loitering_removed": removal_counts["loitering_removed"],
    }
    build_summary_path = track_store_root.parent / "build_summary.json"
    build_summary_path.write_text(
        json.dumps(build_summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {
        "track_stores_written": len(track_store_summaries),
        "scene_indexes_written": len(scene_index_paths),
        "mean_context_count": mean_context_count,
        "stationary_removed": removal_counts["stationary_removed"],
        "loitering_removed": removal_counts["loitering_removed"],
        "build_summary": build_summary,
        "build_summary_path": str(build_summary_path),
        "dataset_audit_summary": summarize_scene_indexes(scene_indexes),
    }



def summarize_scene_indexes(indexes: Sequence[SceneIndex]) -> dict[str, Any]:
    """Compute aggregate counts and duration/context distributions for scene indexes.

    Args:
        indexes: Sequence of SceneIndex objects to summarize.

    Returns:
        Dictionary of record counts, per-class/location breakdowns, and min/median/max stats.
    """
    if not indexes:
        return {"records": 0}

    durations = [float(index.ego_exit_timestamp_abs - index.ego_entry_timestamp_abs) for index in indexes]
    context_counts = [len(index.context_track_ids) for index in indexes]
    by_dataset = Counter(index.dataset_name for index in indexes)
    by_location = Counter(index.location_id for index in indexes)
    by_class = Counter(index.ego_class_name or "unknown" for index in indexes)
    by_raw_class = Counter(index.ego_class_name_raw or index.ego_class_name or "unknown" for index in indexes)
    by_prior_type = Counter(index.ego_prior_type for index in indexes)

    return {
        "records": len(indexes),
        "dataset_counts": dict(sorted(by_dataset.items())),
        "location_id_counts": dict(sorted(by_location.items())),
        "ego_class_counts": dict(sorted(by_class.items())),
        "ego_raw_class_counts": dict(sorted(by_raw_class.items())),
        "prior_type_counts": dict(sorted(by_prior_type.items())),
        "duration_seconds": {
            "min": min(durations),
            "median": statistics.median(durations),
            "max": max(durations),
        },
        "context_count": {
            "min": min(context_counts),
            "median": statistics.median(context_counts),
            "max": max(context_counts),
        },
    }

def _build_scene_index(
    ego_rows: Sequence[NormalizedTrackRow],
    by_agent: Mapping[str, Sequence[NormalizedTrackRow]],
    *,
    dataset_name: str,
    prior_generator: LaneletBezierPriorGenerator,
    allowed_context_class_names: set[str],
) -> tuple[SceneIndex, dict[str, list[list[float]]]]:
    """Construct a SceneIndex and ego-relative context priors for one ego agent.

    Args:
        ego_rows: Trimmed, time-ordered rows for the ego vehicle.
        by_agent: Mapping of all trimmed agent tracks in the same recording.
        dataset_name: Dataset identifier string.
        prior_generator: Map-aware prior generator for ego and context agents.
        allowed_context_class_names: Set of canonical class names allowed as context.

    Returns:
        Tuple of the constructed SceneIndex and a dict mapping context track keys
        to ego-relative prior coordinate sequences.
    """
    ego_origin_xy = [float(ego_rows[0].x), float(ego_rows[0].y)]
    ego_origin_time = float(ego_rows[0].timestamp)
    ego_info = _materialize_agent(
        ego_rows,
        prior_generator=prior_generator,
        ego_origin_xy=(ego_origin_xy[0], ego_origin_xy[1]),
        ego_origin_time=ego_origin_time,
    )
    ego_interval = (ego_rows[0].timestamp, ego_rows[-1].timestamp)

    context_track_ids: list[str] = []
    context_t_entry_ego_relative: list[float] = []
    context_metadata: list[ContextMetadata] = []
    context_priors: dict[str, list[list[float]]] = {}

    for agent_id, rows in sorted(by_agent.items()):
        if agent_id == ego_rows[0].agent_id:
            continue
        if rows[0].class_id < 0 or rows[0].class_name not in allowed_context_class_names:
            continue
        interval = (rows[0].timestamp, rows[-1].timestamp)
        if not intervals_overlap(ego_interval, interval):
            continue
        context_info = _materialize_agent(
            rows,
            prior_generator=prior_generator,
            ego_origin_xy=(ego_origin_xy[0], ego_origin_xy[1]),
            ego_origin_time=ego_origin_time,
        )
        namespaced_track_id = track_key(rows[0].recording_id, rows[0].agent_id)
        context_track_ids.append(namespaced_track_id)
        context_t_entry_ego_relative.append(float(rows[0].timestamp - ego_origin_time))
        context_metadata.append(
            ContextMetadata(
                agent_id=str(rows[0].agent_id),
                class_id=int(rows[0].class_id),
                prior_type=str(context_info["prior_type"]),
                present_any=bool(any(context_info["mask"])),
                class_name=rows[0].class_name,
                class_name_raw=rows[0].class_name_raw or rows[0].class_name,
                length=float(rows[0].length),
                width=float(rows[0].width),
                t_entry_ego_relative=float(rows[0].timestamp - ego_origin_time),
                seq_length=int(context_info["seq_length"]),
            )
        )
        context_priors[namespaced_track_id] = context_info["prior_xy"]

    scene_index = SceneIndex(
        scene_id=f"{dataset_name}-{ego_rows[0].recording_id}-{ego_rows[0].agent_id}",
        dataset_name=dataset_name,
        recording_id=ego_rows[0].recording_id,
        location_id=ego_rows[0].location_id or ego_rows[0].map_id,
        map_id=ego_rows[0].map_id,
        frame_rate=float(ego_rows[0].frame_rate),
        ego_track_id=track_key(ego_rows[0].recording_id, ego_rows[0].agent_id),
        ego_class_id=int(ego_rows[0].class_id),
        ego_class_name=ego_rows[0].class_name,
        ego_class_name_raw=ego_rows[0].class_name_raw or ego_rows[0].class_name,
        ego_seq_length=int(ego_info["seq_length"]),
        ego_entry_state=ego_info["entry_state"],
        ego_exit_state=ego_info["exit_state"],
        ego_entry_timestamp_abs=ego_origin_time,
        ego_exit_timestamp_abs=float(ego_rows[-1].timestamp),
        ego_origin_xy_abs=ego_origin_xy,
        ego_static_features=_static_features_from_rows(ego_rows),
        ego_prior_xy=ego_info["prior_xy"],
        ego_prior_type=str(ego_info["prior_type"]),
        context_track_ids=context_track_ids,
        context_t_entry_ego_relative=context_t_entry_ego_relative,
        context_metadata=context_metadata,
        lanelet_metadata={
            **dict(ego_info["lanelet_metadata"]),
            "prior_type": ego_info["prior_type"],
            "context_prior_types": [metadata.prior_type for metadata in context_metadata],
        },
    )
    return scene_index, context_priors


def _write_context_prior_sidecar(
    context_prior_dir: Path,
    dataset_name: str,
    scene_id: str,
    context_priors: Mapping[str, Sequence[Sequence[float]]],
) -> Path:
    """Write a scene's context-agent priors into its canonical HDF5 sidecar file.

    Args:
        context_prior_dir: Root context-priors directory.
        dataset_name: Dataset subdirectory name.
        scene_id: Scene identifier used as the filename stem.
        context_priors: Mapping from context track key to ego-relative prior coordinates.

    Returns:
        Path to the written HDF5 sidecar file.
    """
    output_dir = context_prior_dir / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{scene_id}.h5"
    h5py = _import_h5py()
    with h5py.File(output_path, "w", libver="latest") as handle:
        group = handle.create_group("context_priors")
        for key, prior_xy in sorted(context_priors.items()):
            group.create_dataset(key, data=prior_xy)
    return output_path


def _group_rows_by_recording(rows: Sequence[NormalizedTrackRow]) -> dict[str, list[NormalizedTrackRow]]:
    """Group normalized track rows by their recording_id.

    Args:
        rows: Sequence of normalized track rows.

    Returns:
        Dictionary mapping recording_id to lists of rows.
    """
    grouped: dict[str, list[NormalizedTrackRow]] = defaultdict(list)
    for row in rows:
        grouped[row.recording_id].append(row)
    return grouped


def _import_h5py() -> Any:
    """Import and return the h5py module lazily.

    Returns:
        Imported h5py module.
    """
    try:
        import h5py
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError("h5py is required for storage-dedup preprocessing") from exc
    return h5py

def _cli() -> int:
    """Run the command-line interface to build scene indexes from a track CSV.

    Returns:
        Exit status code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Build entry-to-exit scene records from a raw track CSV.")
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--lanelet-graph-json", action="append", default=[])
    parser.add_argument("--trim-seconds", type=float, default=1.0)
    parser.add_argument("--drop-stationary-pos", type=float, default=0.5)
    parser.add_argument("--drop-stationary-speed", type=float, default=0.5)
    parser.add_argument("--loitering-mean-path-speed", type=float, default=0.5,
                        help="Drop ego with mean path-speed below this threshold (m/s) if duration >= --loitering-min-duration")
    parser.add_argument("--loitering-min-duration", type=float, default=60.0,
                        help="Minimum duration (s) for loitering filter to activate")
    parser.add_argument("--ego-class", action="append", dest="ego_class_filter", default=None)
    parser.add_argument("--context-class", action="append", dest="context_class_filter", default=None)
    args = parser.parse_args()

    generator = LaneletBezierPriorGenerator()
    for graph_path in args.lanelet_graph_json:
        from trac.priors.lanelet_graph import LaneletGraphData

        generator.register_graph(LaneletGraphData.load_json(graph_path))

    rows = load_track_rows_csv(args.input_csv, dataset_name=args.dataset_name)
    indexes, _ = build_scene_indexes(
        rows,
        dataset_name=args.dataset_name,
        prior_generator=generator,
        trim_seconds=float(args.trim_seconds),
        drop_stationary_pos=float(args.drop_stationary_pos),
        drop_stationary_speed=float(args.drop_stationary_speed),
        loitering_mean_path_speed_threshold=float(args.loitering_mean_path_speed),
        loitering_min_duration_s=float(args.loitering_min_duration),
        ego_class_filter=None if not args.ego_class_filter else set(args.ego_class_filter),
        allowed_context_class_names=None if not args.context_class_filter else set(args.context_class_filter),
    )
    write_scene_indexes(indexes, args.output_dir)
    print(json.dumps(summarize_scene_indexes(indexes), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI smoke path
    raise SystemExit(_cli())
