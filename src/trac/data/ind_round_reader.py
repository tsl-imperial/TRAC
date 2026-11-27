# TRAC: Module for ind round reader (src/trac/data/ind_round_reader.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from trac.data.class_taxonomy import (
    canonical_class_name,
    collapsed_class_id,
    normalize_class_label,
    validate_class_coverage,
)
from trac.data.preprocess_ind_round import NormalizedTrackRow

REQUIRED_TRACK_COLUMNS = {
    "trackId",
    "frame",
    "xCenter",
    "yCenter",
    "heading",
    "xVelocity",
    "yVelocity",
    "xAcceleration",
    "yAcceleration",
}


@dataclass(frozen=True)
class IngestedRecording:
    dataset_name: str
    recording_id: str
    location_id: str
    frame_rate: float
    lat_location: float
    lon_location: float
    x_utm_origin: float
    y_utm_origin: float
    rows: list[NormalizedTrackRow]
    osm_path: Path | None


def read_recording(
    dataset_name: str,
    recording_idx: int | str,
    data_dir: str | Path,
    maps_dir: str | Path,
) -> IngestedRecording:
    """Read and normalize a single inD or rounD recording from CSV files.

    Args:
        dataset_name: Dataset identifier such as "ind" or "round".
        recording_idx: Numeric recording index or string identifier.
        data_dir: Directory containing the recording CSV files.
        maps_dir: Directory containing Lanelet2 OSM map files.

    Returns:
        IngestedRecording with sorted, kinematics-hydrated track rows and map path.
    """
    recording_id = str(int(recording_idx))
    data_root = Path(data_dir)
    tracks_path = _resolve_recording_file(data_root, recording_id, "tracks")
    tracks_meta_path = _resolve_recording_file(data_root, recording_id, "tracksMeta")
    recording_meta_path = _resolve_recording_file(data_root, recording_id, "recordingMeta")

    track_meta_rows = {
        str(row["trackId"]): row
        for row in _read_csv_rows(tracks_meta_path)
    }
    unknown_class_names = validate_class_coverage(
        normalize_class_label(row.get("class", "")) for row in track_meta_rows.values()
    )
    if unknown_class_names:
        raise ValueError(
            f"Unsupported raw class labels in {tracks_meta_path}: {', '.join(unknown_class_names)}"
        )
    recording_meta_rows = _read_csv_rows(recording_meta_path)
    if len(recording_meta_rows) != 1:
        raise ValueError(f"Expected one recording-meta row in {recording_meta_path}")
    recording_meta = recording_meta_rows[0]
    location_id = str(recording_meta["locationId"])
    frame_rate = float(recording_meta["frameRate"])
    dt = 1.0 / frame_rate

    track_rows, track_fieldnames = _read_csv_rows_with_fieldnames(tracks_path)
    missing_columns = sorted(REQUIRED_TRACK_COLUMNS.difference(track_fieldnames))
    if missing_columns:
        raise ValueError(
            f"Tracks CSV {tracks_path} is missing required columns: {', '.join(missing_columns)}"
        )

    raw_rows: list[NormalizedTrackRow] = []
    for row in track_rows:
        track_id = str(row["trackId"])
        track_meta = track_meta_rows.get(track_id)
        if track_meta is None:
            raise KeyError(f"Missing track metadata for trackId={track_id} in {tracks_meta_path}")
        class_name_raw = normalize_class_label(track_meta["class"])
        raw_rows.append(
            NormalizedTrackRow(
                agent_id=track_id,
                class_name=canonical_class_name(class_name_raw),
                class_name_raw=class_name_raw,
                class_id=collapsed_class_id(class_name_raw),
                timestamp=float(row["frame"]) * dt,
                x=float(row["xCenter"]),
                y=float(row["yCenter"]),
                vx=_optional_float(row.get("xVelocity")),
                vy=_optional_float(row.get("yVelocity")),
                ax=_optional_float(row.get("xAcceleration")),
                ay=_optional_float(row.get("yAcceleration")),
                heading=_heading_degrees_to_radians(row.get("heading")),
                map_id=location_id,
                scene_key=f"{dataset_name}:{recording_id}",
                recording_id=recording_id,
                location_id=location_id,
                frame_rate=frame_rate,
                length=float(track_meta.get("length") or row.get("length") or 0.0),
                width=float(track_meta.get("width") or row.get("width") or 0.0),
                dataset_name=dataset_name,
            )
        )

    rows = _fill_missing_kinematics(raw_rows)
    rows.sort(key=lambda item: (item.agent_id, item.timestamp))
    return IngestedRecording(
        dataset_name=dataset_name,
        recording_id=recording_id,
        location_id=location_id,
        frame_rate=frame_rate,
        lat_location=float(recording_meta["latLocation"]),
        lon_location=float(recording_meta["lonLocation"]),
        x_utm_origin=float(recording_meta["xUtmOrigin"]),
        y_utm_origin=float(recording_meta["yUtmOrigin"]),
        rows=rows,
        osm_path=_resolve_osm_path(Path(maps_dir), location_id),
    )


def _resolve_recording_file(data_dir: Path, recording_id: str, suffix: str) -> Path:
    """Resolve a recording CSV path across supported naming conventions.

    Args:
        data_dir: Root directory containing recording CSVs.
        recording_id: String recording identifier.
        suffix: File suffix such as "tracks", "tracksMeta", or "recordingMeta".

    Returns:
        Path to the first matching CSV file.
    """
    candidates = [
        data_dir / f"{int(recording_id):02d}_{suffix}.csv",
        data_dir / f"recording_{int(recording_id):02d}_{suffix}.csv",
        data_dir / f"{recording_id}_{suffix}.csv",
        data_dir / f"recording_{recording_id}_{suffix}.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve {suffix} CSV for recording {recording_id} under {data_dir}")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read all rows from a CSV file as dictionaries.

    Args:
        path: Path to the CSV file.

    Returns:
        List of row dictionaries keyed by column name.
    """
    return _read_csv_rows_with_fieldnames(path)[0]


def _read_csv_rows_with_fieldnames(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read all rows and header fieldnames from a CSV file.

    Args:
        path: Path to the CSV file.

    Returns:
        Tuple of row dictionaries and ordered header column names.
    """
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return rows, fieldnames


def _optional_float(value: Any) -> float | None:
    """Convert a CSV value to float, returning None for empty or missing entries.

    Args:
        value: Raw field value.

    Returns:
        Parsed float, or None when value is None or empty string.
    """
    if value in (None, ""):
        return None
    return float(value)


def _heading_degrees_to_radians(value: Any) -> float | None:
    """Convert a heading value in degrees to wrapped radians in [-pi, pi).

    Args:
        value: Raw heading value in degrees, or None/empty string.

    Returns:
        Wrapped heading in radians, or None if missing.
    """
    if value in (None, ""):
        return None
    radians = math.radians(float(value))
    return _wrap_to_pi(radians)


def _fill_missing_kinematics(rows: Iterable[NormalizedTrackRow]) -> list[NormalizedTrackRow]:
    """Backfill missing velocities, accelerations, and headings via finite differences.

    Args:
        rows: Iterable of normalized track rows from a recording.

    Returns:
        List of track rows with complete kinematics and kinematics_source metadata.
    """
    grouped: dict[str, list[NormalizedTrackRow]] = defaultdict(list)
    for row in rows:
        grouped[row.agent_id].append(row)

    hydrated: list[NormalizedTrackRow] = []
    for track_rows in grouped.values():
        ordered = sorted(track_rows, key=lambda item: item.timestamp)
        velocity_fallback = _finite_difference_xy(
            xs=[row.x for row in ordered],
            ys=[row.y for row in ordered],
            timestamps=[row.timestamp for row in ordered],
        )
        acceleration_fallback = _finite_difference_xy(
            xs=[value[0] for value in velocity_fallback],
            ys=[value[1] for value in velocity_fallback],
            timestamps=[row.timestamp for row in ordered],
        )
        velocity_missing = any(row.vx is None or row.vy is None for row in ordered)
        acceleration_missing = any(row.ax is None or row.ay is None for row in ordered)
        if velocity_missing and acceleration_missing:
            source = "finite_diff"
        elif velocity_missing or acceleration_missing:
            source = "mixed"
        else:
            source = "csv"
        for idx, row in enumerate(ordered):
            vx = velocity_fallback[idx][0] if row.vx is None else float(row.vx)
            vy = velocity_fallback[idx][1] if row.vy is None else float(row.vy)
            ax = acceleration_fallback[idx][0] if row.ax is None else float(row.ax)
            ay = acceleration_fallback[idx][1] if row.ay is None else float(row.ay)
            heading = row.heading
            if heading is None:
                heading = 0.0 if abs(vx) < 1e-12 and abs(vy) < 1e-12 else math.atan2(vy, vx)
            hydrated.append(
                NormalizedTrackRow(
                    agent_id=row.agent_id,
                    class_name=row.class_name,
                    class_name_raw=row.class_name_raw,
                    class_id=row.class_id,
                    timestamp=row.timestamp,
                    x=row.x,
                    y=row.y,
                    vx=vx,
                    vy=vy,
                    ax=ax,
                    ay=ay,
                    heading=_wrap_to_pi(heading),
                    map_id=row.map_id,
                    scene_key=row.scene_key,
                    recording_id=row.recording_id,
                    location_id=row.location_id,
                    frame_rate=row.frame_rate,
                    length=row.length,
                    width=row.width,
                    kinematics_source=source,
                    dataset_name=row.dataset_name,
                )
            )
    return hydrated


def _finite_difference_xy(*, xs: Sequence[float], ys: Sequence[float], timestamps: Sequence[float]) -> list[tuple[float, float]]:
    """Compute centered finite-difference time derivatives for 2D sequences.

    Args:
        xs: Sequence of x values.
        ys: Sequence of y values.
        timestamps: Monotonic timestamps in seconds matching xs and ys.

    Returns:
        List of (dx/dt, dy/dt) pairs for each index.
    """
    values: list[tuple[float, float]] = []
    for idx in range(len(xs)):
        prev_idx = max(0, idx - 1)
        next_idx = min(len(xs) - 1, idx + 1)
        dt = timestamps[next_idx] - timestamps[prev_idx]
        if abs(dt) < 1e-12:
            values.append((0.0, 0.0))
            continue
        values.append(((xs[next_idx] - xs[prev_idx]) / dt, (ys[next_idx] - ys[prev_idx]) / dt))
    return values


def _wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians into [-pi, pi).

    Args:
        angle: Angle in radians.

    Returns:
        Wrapped angle in radians.
    """
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _resolve_osm_path(maps_dir: Path, location_id: str) -> Path | None:
    """Locate the Lanelet2 OSM map file for a dataset location ID.

    Args:
        maps_dir: Root directory containing OSM map files.
        location_id: Numeric location identifier string.

    Returns:
        Path to the matched OSM file, or None if not found.
    """
    primary = sorted(maps_dir.glob(f"**/location{int(location_id)}.osm"))
    if primary:
        return primary[0]
    fallback = sorted(maps_dir.glob(f"**/location{int(location_id)}_construction.osm"))
    if fallback:
        return fallback[0]
    return None
