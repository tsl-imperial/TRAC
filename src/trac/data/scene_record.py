# TRAC: Module for scene record (src/trac/data/scene_record.py).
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class BoundaryState:
    x: float
    y: float
    speed: float
    heading: float
    timestamp: float

    def to_dict(self) -> dict[str, float]:
        """Serialize the boundary state to a plain float dictionary.

        Returns:
            Dictionary with x, y, speed, heading, and timestamp keys.
        """
        return {
            "x": float(self.x),
            "y": float(self.y),
            "speed": float(self.speed),
            "heading": float(self.heading),
            "timestamp": float(self.timestamp),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BoundaryState":
        """Construct a BoundaryState from a serialized mapping.

        Args:
            payload: Mapping containing x, y, speed, heading, and timestamp fields.

        Returns:
            Parsed BoundaryState instance.
        """
        return cls(
            x=float(payload["x"]),
            y=float(payload["y"]),
            speed=float(payload["speed"]),
            heading=float(payload["heading"]),
            timestamp=float(payload["timestamp"]),
        )


@dataclass(frozen=True)
class ContextMetadata:
    agent_id: str
    class_id: int
    prior_type: str
    present_any: bool
    class_name: str | None = None
    class_name_raw: str | None = None
    length: float = 0.0
    width: float = 0.0
    t_entry_ego_relative: float | None = None
    seq_length: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize context agent metadata to a JSON-compatible dictionary.

        Returns:
            Dictionary of context agent attributes.
        """
        payload: dict[str, Any] = {
            "agent_id": self.agent_id,
            "class_id": int(self.class_id),
            "prior_type": self.prior_type,
            "present_any": bool(self.present_any),
            "class_name": self.class_name,
            "class_name_raw": self.class_name_raw,
            "length": float(self.length),
            "width": float(self.width),
        }
        if self.t_entry_ego_relative is not None:
            payload["t_entry_ego_relative"] = float(self.t_entry_ego_relative)
        if self.seq_length is not None:
            payload["seq_length"] = int(self.seq_length)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ContextMetadata":
        """Construct ContextMetadata from a serialized mapping.

        Args:
            payload: Mapping containing context agent metadata fields.

        Returns:
            Parsed ContextMetadata instance.
        """
        return cls(
            agent_id=str(payload["agent_id"]),
            class_id=int(payload["class_id"]),
            prior_type=str(payload["prior_type"]),
            present_any=bool(payload["present_any"]),
            class_name=None if payload.get("class_name") is None else str(payload["class_name"]),
            class_name_raw=None if payload.get("class_name_raw") is None else str(payload["class_name_raw"]),
            length=float(payload.get("length", 0.0)),
            width=float(payload.get("width", 0.0)),
            t_entry_ego_relative=(
                None if payload.get("t_entry_ego_relative") is None else float(payload["t_entry_ego_relative"])
            ),
            seq_length=None if payload.get("seq_length") is None else int(payload["seq_length"]),
        )


@dataclass
class SceneIndex:
    scene_id: str
    dataset_name: str
    recording_id: str
    location_id: str
    map_id: str
    frame_rate: float
    ego_track_id: str
    ego_class_id: int
    ego_class_name: str | None
    ego_class_name_raw: str | None
    ego_seq_length: int
    ego_entry_state: BoundaryState
    ego_exit_state: BoundaryState
    ego_entry_timestamp_abs: float
    ego_exit_timestamp_abs: float
    ego_origin_xy_abs: list[float]
    ego_static_features: list[float]
    ego_prior_xy: list[list[float]]
    ego_prior_type: str
    context_track_ids: list[str] = field(default_factory=list)
    context_t_entry_ego_relative: list[float] = field(default_factory=list)
    context_metadata: list[ContextMetadata] = field(default_factory=list)
    lanelet_metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Coerce field types and validate schema version and array lengths."""
        self.schema_version = int(self.schema_version)
        self.frame_rate = float(self.frame_rate)
        self.ego_class_id = int(self.ego_class_id)
        self.ego_seq_length = int(self.ego_seq_length)
        self.ego_origin_xy_abs = [float(value) for value in self.ego_origin_xy_abs]
        self.ego_static_features = [float(value) for value in self.ego_static_features]
        self.ego_prior_xy = [_point_xy(point) for point in self.ego_prior_xy]
        self.context_track_ids = [str(value) for value in self.context_track_ids]
        self.context_t_entry_ego_relative = [float(value) for value in self.context_t_entry_ego_relative]
        self.context_metadata = [
            item if isinstance(item, ContextMetadata) else ContextMetadata.from_dict(item)
            for item in self.context_metadata
        ]
        self.lanelet_metadata = dict(self.lanelet_metadata)
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"SceneIndex schema_version must be {SCHEMA_VERSION}, got {self.schema_version}")
        if len(self.ego_origin_xy_abs) != 2:
            raise ValueError("ego_origin_xy_abs must have length 2")
        if len(self.ego_static_features) != 3:
            raise ValueError("ego_static_features must have length 3")
        if len(self.context_track_ids) != len(self.context_t_entry_ego_relative):
            raise ValueError("context_track_ids and context_t_entry_ego_relative length mismatch")
        if len(self.context_track_ids) != len(self.context_metadata):
            raise ValueError("context_track_ids and context_metadata length mismatch")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the scene index to a JSON-compatible dictionary.

        Returns:
            Dictionary representation of all SceneIndex fields.
        """
        return {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "dataset_name": self.dataset_name,
            "recording_id": self.recording_id,
            "location_id": self.location_id,
            "map_id": self.map_id,
            "frame_rate": self.frame_rate,
            "ego_track_id": self.ego_track_id,
            "ego_class_id": self.ego_class_id,
            "ego_class_name": self.ego_class_name,
            "ego_class_name_raw": self.ego_class_name_raw,
            "ego_seq_length": self.ego_seq_length,
            "ego_entry_state": self.ego_entry_state.to_dict(),
            "ego_exit_state": self.ego_exit_state.to_dict(),
            "ego_entry_timestamp_abs": float(self.ego_entry_timestamp_abs),
            "ego_exit_timestamp_abs": float(self.ego_exit_timestamp_abs),
            "ego_origin_xy_abs": list(self.ego_origin_xy_abs),
            "ego_static_features": list(self.ego_static_features),
            "ego_prior_xy": [list(point) for point in self.ego_prior_xy],
            "ego_prior_type": self.ego_prior_type,
            "context_track_ids": list(self.context_track_ids),
            "context_t_entry_ego_relative": list(self.context_t_entry_ego_relative),
            "context_metadata": [item.to_dict() for item in self.context_metadata],
            "lanelet_metadata": dict(self.lanelet_metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SceneIndex":
        """Construct and validate a SceneIndex from a serialized mapping.

        Args:
            payload: Mapping parsed from a schema_version=2 scene-index JSON.

        Returns:
            Validated SceneIndex instance.
        """
        schema_version = int(payload.get("schema_version", 0))
        if schema_version != SCHEMA_VERSION:
            raise ValueError(_migration_error_message(schema_version))
        return cls(
            schema_version=schema_version,
            scene_id=str(payload["scene_id"]),
            dataset_name=str(payload["dataset_name"]),
            recording_id=str(payload["recording_id"]),
            location_id=str(payload["location_id"]),
            map_id=str(payload["map_id"]),
            frame_rate=float(payload["frame_rate"]),
            ego_track_id=str(payload["ego_track_id"]),
            ego_class_id=int(payload["ego_class_id"]),
            ego_class_name=None if payload.get("ego_class_name") is None else str(payload["ego_class_name"]),
            ego_class_name_raw=(
                None if payload.get("ego_class_name_raw") is None else str(payload["ego_class_name_raw"])
            ),
            ego_seq_length=int(payload["ego_seq_length"]),
            ego_entry_state=BoundaryState.from_dict(payload["ego_entry_state"]),
            ego_exit_state=BoundaryState.from_dict(payload["ego_exit_state"]),
            ego_entry_timestamp_abs=float(payload["ego_entry_timestamp_abs"]),
            ego_exit_timestamp_abs=float(payload["ego_exit_timestamp_abs"]),
            ego_origin_xy_abs=[float(value) for value in payload["ego_origin_xy_abs"]],
            ego_static_features=[float(value) for value in payload["ego_static_features"]],
            ego_prior_xy=[_point_xy(point) for point in payload["ego_prior_xy"]],
            ego_prior_type=str(payload["ego_prior_type"]),
            context_track_ids=[str(value) for value in payload.get("context_track_ids", [])],
            context_t_entry_ego_relative=[
                float(value) for value in payload.get("context_t_entry_ego_relative", [])
            ],
            context_metadata=[
                ContextMetadata.from_dict(item) for item in payload.get("context_metadata", [])
            ],
            lanelet_metadata=dict(payload.get("lanelet_metadata", {})),
        )

    def save_json(self, path: str | Path) -> Path:
        """Write the scene index to a compact JSON file.

        Args:
            path: Destination file path. Parent directories are created if needed.

        Returns:
            Resolved output Path that was written.
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), separators=(",", ":")),
            encoding="utf-8",
        )
        return output_path

    @classmethod
    def load_json(cls, path: str | Path) -> "SceneIndex":
        """Load a SceneIndex from a JSON file on disk.

        Args:
            path: Path to the scene-index JSON file.

        Returns:
            Parsed and validated SceneIndex instance.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def verify_scene_index_dir(
    path: str | Path,
    *,
    track_store_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate scene-index JSON files and optionally check track-store references.

    Args:
        path: Single scene-index JSON file or directory to search recursively.
        track_store_dir: Optional root directory of HDF5 track stores to verify
            ego and context track references against.

    Returns:
        Summary dictionary with checked counts and any missing track references.
    """
    scene_root = Path(path)
    scene_paths = [scene_root] if scene_root.is_file() else sorted(scene_root.rglob("*.json"))
    checked = 0
    context_refs = 0
    missing_track_refs: list[str] = []
    for scene_path in scene_paths:
        scene = SceneIndex.load_json(scene_path)
        checked += 1
        context_refs += len(scene.context_track_ids)
        if track_store_dir is None:
            continue
        from trac.data.track_store import open_store

        store_path = _resolve_track_store_path(Path(track_store_dir), scene.dataset_name, scene.recording_id)
        with open_store(store_path) as handle:
            track_group = handle["tracks"]
            if scene.ego_track_id not in track_group:
                missing_track_refs.append(f"{scene.scene_id}:missing ego {scene.ego_track_id}")
            for track_id in scene.context_track_ids:
                if track_id not in track_group:
                    missing_track_refs.append(f"{scene.scene_id}:missing context {track_id}")
    return {
        "schema_version": SCHEMA_VERSION,
        "checked_scene_indexes": checked,
        "context_track_refs": context_refs,
        "missing_track_refs": missing_track_refs,
    }



def _resolve_track_store_path(track_store_dir: Path, dataset_name: str, recording_id: str) -> Path:
    """Resolve the HDF5 track-store path in flat or dataset-nested layouts.

    Args:
        track_store_dir: Root directory containing HDF5 track stores.
        dataset_name: Dataset name subdirectory used in nested layouts.
        recording_id: Recording identifier used as the HDF5 filename stem.

    Returns:
        Path to the matching track-store file, defaulting to the flat path.
    """
    direct = track_store_dir / f"{recording_id}.h5"
    if direct.exists():
        return direct
    nested = track_store_dir / dataset_name / f"{recording_id}.h5"
    if nested.exists():
        return nested
    return direct

def _point_xy(point: Sequence[Any]) -> list[float]:
    """Validate and convert a 2D coordinate sequence to a list of two floats.

    Args:
        point: Two-element sequence representing [x, y].

    Returns:
        Two-element float list [x, y].
    """
    if len(point) != 2:
        raise ValueError(f"Expected [x, y] pair, got {point!r}")
    return [float(point[0]), float(point[1])]


def _migration_error_message(schema_version: int) -> str:
    """Build an error message for unsupported scene-index schema versions.

    Args:
        schema_version: Schema version integer found in a JSON payload.

    Returns:
        Human-readable error message describing the mismatch.
    """
    if schema_version == 1:
        return (
            "Unsupported legacy scene-record JSON (schema_version=1). "
            f"Rebuild dataset artifacts as schema_version={SCHEMA_VERSION} SceneIndex files."
        )
    return f"Unsupported scene index schema_version={schema_version}; expected {SCHEMA_VERSION}"


def _cli() -> int:
    """Run the command-line interface for verifying scene-index JSON files.

    Returns:
        Exit status code (0 on success, 1 if missing track references exist).
    """
    parser = argparse.ArgumentParser(description="Verify scene-index JSON artifacts.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("path", type=Path)
    verify_parser.add_argument("--track-store-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.command == "verify":
        result = verify_scene_index_dir(args.path, track_store_dir=args.track_store_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        if result["missing_track_refs"]:
            return 1
        return 0
    raise AssertionError(f"Unhandled command {args.command!r}")


__all__ = [
    "BoundaryState",
    "ContextMetadata",
    "SCHEMA_VERSION",
    "SceneIndex",
    "verify_scene_index_dir",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(_cli())
