# TRAC: Module for track store (src/trac/data/track_store.py).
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from trac.data.preprocess_ind_round import NormalizedTrackRow

SCHEMA_VERSION = 2
TRACKS_GROUP = "tracks"
KINEMATICS_SOURCES = {"csv", "mixed", "finite_diff"}


@dataclass(frozen=True)
class TrackStoreRecord:
    track_key: str
    dataset_name: str
    recording_id: str
    class_id: int
    class_name: str
    class_name_raw: str
    length: float
    width: float
    seq_length: int
    frame_rate: float
    kinematics_source: str
    positions_xy_abs: np.ndarray
    timestamps_abs: np.ndarray
    heading: np.ndarray
    velocity_xy: np.ndarray
    acceleration_xy: np.ndarray

    def to_summary(self) -> dict[str, Any]:
        """Return scalar metadata for this track without trajectory arrays.

        Returns:
            Dictionary of scalar track attributes.
        """
        return {
            "track_key": self.track_key,
            "dataset_name": self.dataset_name,
            "recording_id": self.recording_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "class_name_raw": self.class_name_raw,
            "length": self.length,
            "width": self.width,
            "seq_length": self.seq_length,
            "frame_rate": self.frame_rate,
            "kinematics_source": self.kinematics_source,
        }


def track_key(recording_id: str, agent_id: str) -> str:
    """Format the namespaced HDF5 group key for a track in a recording.

    Args:
        recording_id: Recording identifier string.
        agent_id: Agent track identifier within the recording.

    Returns:
        Namespaced key formatted as "{recording_id}-{agent_id}".
    """
    return f"{recording_id}-{agent_id}"


def records_from_rows(rows: Iterable[NormalizedTrackRow]) -> list[TrackStoreRecord]:
    """Group normalized track rows into sorted TrackStoreRecord objects.

    Args:
        rows: Iterable of normalized per-frame track rows.

    Returns:
        List of TrackStoreRecord objects sorted by track key.
    """
    grouped: dict[str, list[NormalizedTrackRow]] = {}
    for row in rows:
        grouped.setdefault(track_key(row.recording_id, row.agent_id), []).append(row)

    records: list[TrackStoreRecord] = []
    for key, track_rows in sorted(grouped.items()):
        ordered = sorted(track_rows, key=lambda item: item.timestamp)
        if not ordered:
            continue
        heading = np.asarray([_resolve_heading(row) for row in ordered], dtype=np.float32)
        if np.any(np.abs(heading) > math.pi + 1e-6):
            raise AssertionError(f"Heading out of range for track {key}")
        velocity_xy = np.asarray([[_resolve_component(row.vx), _resolve_component(row.vy)] for row in ordered], dtype=np.float32)
        acceleration_xy = np.asarray([[_resolve_component(row.ax), _resolve_component(row.ay)] for row in ordered], dtype=np.float32)
        first = ordered[0]
        source = _track_kinematics_source(ordered)
        records.append(
            TrackStoreRecord(
                track_key=key,
                dataset_name=str(first.dataset_name),
                recording_id=str(first.recording_id),
                class_id=int(first.class_id),
                class_name=str(first.class_name),
                class_name_raw=str(first.class_name_raw or first.class_name),
                length=float(first.length),
                width=float(first.width),
                seq_length=len(ordered),
                frame_rate=float(first.frame_rate),
                kinematics_source=source,
                positions_xy_abs=np.asarray([[row.x, row.y] for row in ordered], dtype=np.float32),
                timestamps_abs=np.asarray([row.timestamp for row in ordered], dtype=np.float32),
                heading=heading,
                velocity_xy=velocity_xy,
                acceleration_xy=acceleration_xy,
            )
        )
    return records


def build_track_store(
    h5_path: str | Path,
    tracks: Iterable[TrackStoreRecord],
    *,
    dataset_name: str | None = None,
    recording_id: str | None = None,
    compression: str = "lzf",
) -> dict[str, Any]:
    """Write a collection of TrackStoreRecord objects to an HDF5 track store.

    Args:
        h5_path: Output HDF5 file path.
        tracks: Iterable of TrackStoreRecord objects to store.
        dataset_name: Optional dataset name override. Inferred from tracks if None.
        recording_id: Optional recording ID override. Inferred from tracks if None.
        compression: HDF5 dataset compression filter name.

    Returns:
        Summary dictionary with output path, metadata, track count, and byte size.
    """
    h5py = _import_h5py()
    output_path = Path(h5_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    track_list = list(tracks)
    inferred_dataset = dataset_name or _infer_single("dataset_name", [track.dataset_name for track in track_list])
    inferred_recording = recording_id or _infer_single("recording_id", [track.recording_id for track in track_list])

    with h5py.File(output_path, "w", libver="latest") as handle:
        handle.attrs["schema_version"] = SCHEMA_VERSION
        handle.attrs["dataset_name"] = inferred_dataset
        handle.attrs["recording_id"] = inferred_recording
        handle.attrs["compression"] = compression
        handle.attrs["build_timestamp"] = datetime.now(timezone.utc).isoformat()
        tracks_group = handle.create_group(TRACKS_GROUP)
        for track in track_list:
            _write_track_group(tracks_group, track, compression=compression)

    bytes_written = output_path.stat().st_size
    return {
        "path": str(output_path),
        "dataset_name": inferred_dataset,
        "recording_id": inferred_recording,
        "schema_version": SCHEMA_VERSION,
        "n_tracks": len(track_list),
        "bytes_written": bytes_written,
        "compression": compression,
    }


def open_store(h5_path: str | Path) -> Any:
    """Open an HDF5 track store in read-only mode and validate its schema.

    Args:
        h5_path: Path to the HDF5 track-store file.

    Returns:
        Open h5py.File handle.
    """
    h5py = _import_h5py()
    handle = h5py.File(Path(h5_path), "r", libver="latest", swmr=False)
    schema_version = int(handle.attrs.get("schema_version", 0))
    if schema_version != SCHEMA_VERSION:
        handle.close()
        raise ValueError(f"Unsupported track-store schema_version={schema_version}; expected {SCHEMA_VERSION}")
    if TRACKS_GROUP not in handle:
        handle.close()
        raise ValueError(f"Track store {h5_path} is missing root group {TRACKS_GROUP!r}")
    return handle


def read_track(handle: Any, track_key_value: str) -> TrackStoreRecord:
    """Read and validate a single track record from an open HDF5 store handle.

    Args:
        handle: Open h5py.File handle returned by open_store.
        track_key_value: Namespaced key of the track under the tracks group.

    Returns:
        Populated TrackStoreRecord with float32 trajectory arrays.
    """
    group = handle[TRACKS_GROUP][track_key_value]
    positions_xy_abs = np.asarray(group["positions_xy_abs"], dtype=np.float32)
    timestamps_abs = np.asarray(group["timestamps_abs"], dtype=np.float32)
    heading = np.asarray(group["heading"], dtype=np.float32)
    velocity_xy = np.asarray(group["velocity_xy"], dtype=np.float32)
    acceleration_xy = np.asarray(group["acceleration_xy"], dtype=np.float32)
    if positions_xy_abs.shape[0] != timestamps_abs.shape[0]:
        raise ValueError(f"Track {track_key_value} has mismatched positions/timestamps length")
    if np.any(np.abs(heading) > math.pi + 1e-6):
        raise ValueError(f"Track {track_key_value} contains out-of-range headings")
    return TrackStoreRecord(
        track_key=track_key_value,
        dataset_name=_decode_attr(group.attrs["dataset_name"]),
        recording_id=_decode_attr(group.attrs["recording_id"]),
        class_id=int(group.attrs["class_id"]),
        class_name=_decode_attr(group.attrs["class_name"]),
        class_name_raw=_decode_attr(group.attrs["class_name_raw"]),
        length=float(group.attrs["length"]),
        width=float(group.attrs["width"]),
        seq_length=int(group.attrs["seq_length"]),
        frame_rate=float(group.attrs["frame_rate"]),
        kinematics_source=_decode_attr(group.attrs["kinematics_source"]),
        positions_xy_abs=positions_xy_abs,
        timestamps_abs=timestamps_abs,
        heading=heading,
        velocity_xy=velocity_xy,
        acceleration_xy=acceleration_xy,
    )


def verify_store(h5_path: str | Path) -> dict[str, Any]:
    """Verify every track in an HDF5 store for valid shapes and metadata.

    Args:
        h5_path: Path to the HDF5 track-store file.

    Returns:
        Summary dictionary with schema version, track count, total frames, and
        average bytes per frame.
    """
    checked = 0
    total_frames = 0
    bytes_per_frame = 0.0
    path = Path(h5_path)
    with open_store(path) as handle:
        tracks_group = handle[TRACKS_GROUP]
        for key in sorted(tracks_group.keys()):
            record = read_track(handle, key)
            checked += 1
            total_frames += record.seq_length
            if record.kinematics_source not in KINEMATICS_SOURCES:
                raise ValueError(f"Track {key} has unsupported kinematics_source={record.kinematics_source!r}")
            if record.positions_xy_abs.shape != (record.seq_length, 2):
                raise ValueError(f"Track {key} has invalid positions_xy_abs shape {record.positions_xy_abs.shape}")
            if record.velocity_xy.shape != (record.seq_length, 2):
                raise ValueError(f"Track {key} has invalid velocity_xy shape {record.velocity_xy.shape}")
            if record.acceleration_xy.shape != (record.seq_length, 2):
                raise ValueError(f"Track {key} has invalid acceleration_xy shape {record.acceleration_xy.shape}")
    if total_frames > 0:
        bytes_per_frame = path.stat().st_size / float(total_frames)
    return {
        "path": str(path),
        "schema_version": SCHEMA_VERSION,
        "track_count": checked,
        "total_frames": total_frames,
        "bytes_per_frame": bytes_per_frame,
    }


def _write_track_group(tracks_group: Any, track: TrackStoreRecord, *, compression: str) -> None:
    """Create and populate an HDF5 subgroup for a single track record.

    Args:
        tracks_group: Parent HDF5 tracks group.
        track: TrackStoreRecord to serialize.
        compression: HDF5 compression filter name.
    """
    if track.kinematics_source not in KINEMATICS_SOURCES:
        raise ValueError(f"Unsupported kinematics_source {track.kinematics_source!r}")
    if np.any(np.abs(track.heading) > math.pi + 1e-6):
        raise AssertionError(f"Heading out of range for track {track.track_key}")
    group = tracks_group.create_group(track.track_key)
    chunk_len = max(1, min(256, int(track.seq_length)))
    group.create_dataset(
        "positions_xy_abs",
        data=np.asarray(track.positions_xy_abs, dtype=np.float32),
        compression=compression,
        chunks=(chunk_len, 2),
    )
    group.create_dataset(
        "timestamps_abs",
        data=np.asarray(track.timestamps_abs, dtype=np.float32),
        compression=compression,
        chunks=(chunk_len,),
    )
    group.create_dataset(
        "heading",
        data=np.asarray(track.heading, dtype=np.float32),
        compression=compression,
        chunks=(chunk_len,),
    )
    group.create_dataset(
        "velocity_xy",
        data=np.asarray(track.velocity_xy, dtype=np.float32),
        compression=compression,
        chunks=(chunk_len, 2),
    )
    group.create_dataset(
        "acceleration_xy",
        data=np.asarray(track.acceleration_xy, dtype=np.float32),
        compression=compression,
        chunks=(chunk_len, 2),
    )
    group.attrs["class_id"] = int(track.class_id)
    group.attrs["class_name"] = track.class_name
    group.attrs["class_name_raw"] = track.class_name_raw
    group.attrs["length"] = float(track.length)
    group.attrs["width"] = float(track.width)
    group.attrs["seq_length"] = int(track.seq_length)
    group.attrs["recording_id"] = track.recording_id
    group.attrs["dataset_name"] = track.dataset_name
    group.attrs["frame_rate"] = float(track.frame_rate)
    group.attrs["kinematics_source"] = track.kinematics_source


def _track_kinematics_source(rows: Sequence[NormalizedTrackRow]) -> str:
    """Summarize the kinematics provenance across all rows of a track.

    Args:
        rows: Sequence of normalized rows belonging to a single track.

    Returns:
        One of "csv", "finite_diff", or "mixed".
    """
    sources = {str(row.kinematics_source or "finite_diff") for row in rows}
    if sources == {"csv"}:
        return "csv"
    if sources <= {"finite_diff"}:
        return "finite_diff"
    return "mixed"


def _infer_single(name: str, values: Sequence[str]) -> str:
    """Extract the unique non-empty string value from a sequence or raise ValueError.

    Args:
        name: Field label used in error messages.
        values: Sequence of candidate string values.

    Returns:
        The single unique non-empty value.
    """
    unique = {str(value) for value in values if str(value)}
    if len(unique) != 1:
        raise ValueError(f"Expected one {name}, got {sorted(unique)!r}")
    return next(iter(unique))


def _resolve_heading(row: NormalizedTrackRow) -> float:
    """Resolve a row's heading in radians, falling back to velocity direction.

    Args:
        row: Normalized track row.

    Returns:
        Heading angle in radians, or 0.0 when heading and velocity are absent.
    """
    if row.heading is None:
        vx = _resolve_component(row.vx)
        vy = _resolve_component(row.vy)
        if abs(vx) < 1e-12 and abs(vy) < 1e-12:
            return 0.0
        return float(math.atan2(vy, vx))
    return float(row.heading)


def _resolve_component(value: float | None) -> float:
    """Return a kinematic component as float, defaulting None to 0.0.

    Args:
        value: Optional numeric component.

    Returns:
        Float value, or 0.0 when value is None.
    """
    return 0.0 if value is None else float(value)


def _decode_attr(value: Any) -> str:
    """Decode an HDF5 attribute value into a UTF-8 string.

    Args:
        value: Raw HDF5 attribute value (bytes or scalar).

    Returns:
        Decoded string representation.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _import_h5py() -> Any:
    """Import and return the h5py module lazily.

    Returns:
        Imported h5py module.
    """
    try:
        import h5py
    except ModuleNotFoundError as exc:  # pragma: no cover - env dependent
        raise ModuleNotFoundError("h5py is required for track-store operations") from exc
    return h5py


def _cli() -> int:
    """Run the command-line interface for verifying HDF5 track stores.

    Returns:
        Exit status code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Track-store helpers")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("path", type=Path)
    args = parser.parse_args()

    if args.command == "verify":
        print(json.dumps(verify_store(args.path), indent=2, sort_keys=True))
        return 0
    raise AssertionError(f"Unhandled command {args.command!r}")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(_cli())
