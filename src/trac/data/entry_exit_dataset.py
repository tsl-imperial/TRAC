# TRAC: Module for entry exit dataset (src/trac/data/entry_exit_dataset.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import atexit
import json
import os
import time

import numpy as np
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .scene_record import SceneIndex
from .track_store import TrackStoreRecord, read_track

# Canonical reconstruction-horizon cap in seconds (modeling-scope decision, see
# CLAUDE.md Conventions). The dataset itself defaults to None (no cap) so library
# and test callers opt in explicitly, but the training and evaluation entry points
# apply this value by default so the cap is impossible to forget across phases.
DEFAULT_EGO_HORIZON_S = 60.0


class EntryExitDataset:
    def __init__(
        self,
        source: str | Path | Sequence[str | Path | SceneIndex],
        track_store_dir: str | Path | None = None,
        *,
        load_context: bool = True,
        context_prior_dir: str | Path | None = None,
        context_prior_mode: str = "sidecar",
        prior_generator: Any | None = None,
        split: str | None = None,
        splits_dir: str | Path | None = None,
        max_ego_duration_s: float | None = None,
    ) -> None:
        """Initialize the entry-to-exit dataset from scene indexes and track stores.

        Args:
            source: Scene-index file, directory, or sequence of paths or SceneIndex objects.
            track_store_dir: Root directory containing HDF5 track stores.
            load_context: Whether to load overlapping context agents for each scene.
            context_prior_dir: Root directory containing precomputed context-prior sidecars.
            context_prior_mode: Context prior resolution mode ("sidecar" or "lazy_regen").
            prior_generator: Optional prior generator used when context_prior_mode is "lazy_regen".
            split: Optional split name (e.g. "train", "val", "test") to filter scenes.
            splits_dir: Directory containing split JSON files when split is specified.
            max_ego_duration_s: Optional maximum ego traversal duration in seconds.
        """
        self._load_context = bool(load_context)
        self._track_store_dir = None if track_store_dir is None else Path(track_store_dir)
        self._context_prior_dir = None if context_prior_dir is None else Path(context_prior_dir)
        self._context_prior_mode = context_prior_mode
        self._prior_generator = prior_generator
        self._split = split
        self._splits_dir = None if splits_dir is None else Path(splits_dir)
        self._max_ego_duration_s = None if max_ego_duration_s is None else float(max_ego_duration_s)
        self._handle_pid: int | None = None
        self._handles: dict[str, Any] = {}
        self._scene_indexes = self._load_source(source)
        self._apply_split_filter()
        self._apply_horizon_cap()
        if self._scene_indexes and self._track_store_dir is None:
            raise ValueError("track_store_dir is required when loading schema_version=2 scene indexes")
        if self._load_context and self._context_prior_dir is not None and self._scene_indexes:
            self._validate_context_prior_layout()
        atexit.register(self._close_all_handles)


    def _validate_context_prior_layout(self) -> None:
        """Verify that context-prior sidecars follow the canonical per-dataset directory layout."""
        # lazy_regen rebuilds priors on the fly and never reads sidecars, so the
        # on-disk layout is irrelevant and must not be required.
        if self._context_prior_mode == "lazy_regen":
            return
        # Checking only that the per-dataset directory exists is not enough. A
        # doubled or mis-rooted context_prior_dir (e.g. passing
        # .../context_priors/ind where the root .../context_priors is expected)
        # leaves the directory present but every sidecar one level too deep. That
        # slips past a directory-only check and then silently falls back to raw
        # oracle positions at __getitem__ time. So we also probe that at least one
        # real sidecar resolves at the canonical path for each dataset.
        samples: dict[str, list[SceneIndex]] = {}
        for scene in self._scene_indexes:
            bucket = samples.setdefault(scene.dataset_name, [])
            if len(bucket) < 5:
                bucket.append(scene)
        for ds_name, scenes in samples.items():
            expected_dir = self._context_prior_dir / ds_name
            if not expected_dir.is_dir():
                raise FileNotFoundError(
                    f"context_prior_dir layout mismatch: expected {expected_dir!r} to be a directory. "
                    f"Canonical layout is context_prior_dir/{{dataset}}/{{scene_id}}.h5. "
                    f"Check that context_prior_dir points to the artifact root's context_priors dir."
                )
            probes = [_resolve_context_prior_path(self._context_prior_dir, ds_name, s.scene_id) for s in scenes]
            if not any(p.exists() for p in probes):
                raise FileNotFoundError(
                    f"context_prior_dir layout mismatch: {expected_dir!r} exists but no context-prior "
                    f"sidecar resolved for {len(probes)} sampled {ds_name!r} scenes (e.g. {probes[0]!r}). "
                    f"Canonical layout is context_prior_dir/{{dataset}}/{{scene_id}}.h5, so context_prior_dir "
                    f"must be the artifact root's context_priors dir, not a per-dataset subdir. If the build "
                    f"used a doubled --context-prior-dir, re-point it or move the sidecars up one level."
                )

    def _apply_split_filter(self) -> None:
        """Restrict loaded scene indexes to scene IDs listed in the configured split file."""
        if not self._split:
            return
        if self._splits_dir is None:
            raise ValueError("splits_dir is required when split is provided")
        split_path = self._splits_dir / f"{self._split}.json"
        if not split_path.exists():
            raise FileNotFoundError(f"Split file not found: {split_path}")
        payload = json.loads(split_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            scene_ids = payload
        elif isinstance(payload, dict):
            scene_ids = payload.get("scene_ids", [])
        else:
            scene_ids = []
        allowed = {str(scene_id) for scene_id in scene_ids}
        self._scene_indexes = [s for s in self._scene_indexes if str(s.scene_id) in allowed]

    def _apply_horizon_cap(self) -> None:
        """Drop scenes whose ego duration exceeds max_ego_duration_s."""
        # Modeling-scope reconstruction-horizon cap, applied at load. This is not a
        # quality filter and is unrelated to the speed-based loitering filter in
        # preprocessing: it bounds the padded dense time dimension so context
        # collation stays memory-tractable, dropping only the thin tail of
        # unusually long traversals. Duration is the ego frame count over the frame
        # rate; scenes strictly longer than the cap are removed.
        if self._max_ego_duration_s is None:
            return
        cap = float(self._max_ego_duration_s)

        def _within(seq_length: float, frame_rate: float) -> bool:
            """Check whether a trajectory length at frame_rate stays within the duration cap.

            Args:
                seq_length: Number of frames in the ego trajectory.
                frame_rate: Recording frame rate in Hz.

            Returns:
                True if frame_rate is non-positive or duration does not exceed cap.
            """
            if frame_rate <= 0.0:
                return True
            return (float(seq_length) / float(frame_rate)) <= cap

        self._scene_indexes = [s for s in self._scene_indexes if _within(s.ego_seq_length, s.frame_rate)]

    def __len__(self) -> int:
        """Return the number of scenes in the dataset.

        Returns:
            Count of loaded scene indexes.
        """
        return len(self._scene_indexes)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over materialized scene samples in dataset order.

        Yields:
            Tensorized sample dictionary for each scene.
        """
        for idx in range(len(self)):
            yield self[idx]

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Materialize and return the sample dictionary at the given index.

        Args:
            index: Integer index into the scene list.

        Returns:
            Tensorized sample dictionary for the requested scene.
        """
        return self._scene_index_to_sample(self._scene_indexes[index])

    def _load_source(
        self,
        source: str | Path | Sequence[str | Path | SceneIndex],
    ) -> list[SceneIndex]:
        """Load schema_version=2 SceneIndex records from a path or sequence.

        Args:
            source: File path, directory path, or sequence of paths or SceneIndex objects.

        Returns:
            List of loaded SceneIndex instances.
        """
        # Directory rglob silently skips non-scene JSONs (audit, metadata, etc.);
        # explicit Sequence input is strict — every path must be a schema_version=2 SceneIndex.
        scene_indexes: list[SceneIndex] = []
        if isinstance(source, (str, Path)):
            source_path = Path(source)
            paths = sorted(source_path.rglob("*.json")) if source_path.is_dir() else [source_path]
            for path in paths:
                if _classify_scene_payload(path) == "v2":
                    scene_indexes.append(SceneIndex.load_json(path))
                # else: not a v2 scene index (e.g. prior_audit.json, metadata.json) — skip silently
        else:
            for item in source:
                if isinstance(item, SceneIndex):
                    scene_indexes.append(item)
                else:
                    if _classify_scene_payload(Path(item)) == "v2":
                        scene_indexes.append(SceneIndex.load_json(item))
                    else:
                        raise ValueError(f"Path {item!r} is not a recognizable schema_version=2 scene index")
        return scene_indexes

    def _scene_index_to_sample(self, scene: SceneIndex) -> dict[str, Any]:
        """Materialize ego and context trajectories for a SceneIndex into a sample dict.

        Args:
            scene: SceneIndex describing the ego trajectory and overlapping context agents.

        Returns:
            Tensorized sample dictionary ready for model input or collation.
        """
        prior_t0 = time.perf_counter()
        self._ensure_handles()
        ego_track = self._load_track(scene.recording_id, scene.dataset_name, scene.ego_track_id)
        ego_slice = _slice_track_arrays(
            ego_track,
            start_abs=scene.ego_entry_timestamp_abs,
            end_abs=scene.ego_exit_timestamp_abs,
            origin_xy=scene.ego_origin_xy_abs,
            origin_time=scene.ego_entry_timestamp_abs,
            expected_seq_length=int(scene.ego_seq_length),
        )

        context_positions_xy: list[Any] = []
        context_priors_xy: list[Any] = []
        context_masks: list[Any] = []
        context_seq_lengths: list[int] = []
        context_metadata: list[dict[str, Any]] = []
        context_static_features: list[Any] = []
        context_timestamps: list[Any] = []
        context_heading: list[Any] = []
        context_velocity_xy: list[Any] = []
        context_acceleration_xy: list[Any] = []

        if self._load_context:
            scene_priors = self._load_scene_context_priors(scene)  # Fix 6: one open per scene
            for track_id, metadata in zip(scene.context_track_ids, scene.context_metadata):
                context_track = self._load_track(scene.recording_id, scene.dataset_name, track_id)
                context_slice = _slice_track_arrays(  # Fix 5: clip to ego-overlap window (no expected_seq_length)
                    context_track,
                    start_abs=scene.ego_entry_timestamp_abs,
                    end_abs=scene.ego_exit_timestamp_abs,
                    origin_xy=scene.ego_origin_xy_abs,
                    origin_time=scene.ego_entry_timestamp_abs,
                )
                context_positions_xy.append(context_slice["positions_xy"])
                context_masks.append(context_slice["mask"])
                context_seq_lengths.append(int(context_slice["seq_length"]))
                context_timestamps.append(context_slice["timestamps"])
                context_heading.append(context_slice["heading"])
                context_velocity_xy.append(context_slice["velocity_xy"])
                context_acceleration_xy.append(context_slice["acceleration_xy"])
                context_priors_xy.append(
                    self._lookup_context_prior(  # Fix 4+5+6: correct path, sliced to ego window
                        scene=scene,
                        scene_priors=scene_priors,
                        track_id=track_id,
                        metadata=metadata.to_dict(),
                        fallback_positions=context_slice["positions_xy"],
                        start_idx=context_slice["_start_idx"],
                        end_idx=context_slice["_end_idx"],
                    )
                )
                context_metadata.append(metadata.to_dict())
                context_static_features.append([float(metadata.length), float(metadata.width), float(metadata.class_id)])

        dt = _infer_dt_from_timestamps(ego_slice["timestamps"], default=1.0 / float(scene.frame_rate))
        return _tensorize_sample_payload(
            {
                "scene_id": scene.scene_id,
                "dataset_name": scene.dataset_name,
                "map_id": scene.map_id,
                "recording_id": scene.recording_id,
                "location_id": scene.location_id,
                "frame_rate": float(scene.frame_rate),
                "ego_class_id": int(scene.ego_class_id),
                "ego_class_name": scene.ego_class_name,
                "ego_class_name_raw": scene.ego_class_name_raw,
                "ego_positions_xy": ego_slice["positions_xy"],
                "ego_prior_xy": scene.ego_prior_xy,
                "prior_construction_time_s": max(time.perf_counter() - prior_t0, 1e-12),
                "ego_mask": ego_slice["mask"],
                "ego_seq_length": int(ego_slice["seq_length"]),
                "ego_entry_state": scene.ego_entry_state.to_dict(),
                "ego_exit_state": scene.ego_exit_state.to_dict(),
                "dt": dt,
                "ego_static_features": list(scene.ego_static_features),
                "context_priors_xy": context_priors_xy,
                "context_positions_xy": context_positions_xy,
                "context_masks": context_masks,
                "context_seq_lengths": context_seq_lengths,
                "context_metadata": context_metadata,
                "context_static_features": context_static_features,
                "lanelet_metadata": dict(scene.lanelet_metadata),
                "ego_timestamps": ego_slice["timestamps"],
                "ego_heading": ego_slice["heading"],
                "ego_velocity_xy": ego_slice["velocity_xy"],
                "ego_acceleration_xy": ego_slice["acceleration_xy"],
                "context_timestamps": context_timestamps,
                "context_heading": context_heading,
                "context_velocity_xy": context_velocity_xy,
                "context_acceleration_xy": context_acceleration_xy,
            }
        )

    def _load_scene_context_priors(self, scene: SceneIndex) -> dict[str, Any] | None:
        """Open the scene's context-prior sidecar once and load all agent arrays.

        Args:
            scene: SceneIndex identifying the dataset and scene ID.

        Returns:
            Mapping from track key to NumPy prior array, or None if unavailable.
        """
        if self._context_prior_mode == "lazy_regen":
            return None
        if self._context_prior_dir is None:
            return None
        prior_path = _resolve_context_prior_path(self._context_prior_dir, scene.dataset_name, scene.scene_id)
        if not prior_path.exists():
            return None
        h5py = _import_h5py()
        result: dict[str, Any] = {}
        # Short-lived with-block: fork-safe by construction, no long-lived handle.
        with h5py.File(prior_path, "r") as handle:
            if "context_priors" in handle:
                group = handle["context_priors"]
                for key in group:
                    result[key] = group[key][...]
        return result if result else None

    def _lookup_context_prior(
        self,
        *,
        scene: SceneIndex,
        scene_priors: dict[str, Any] | None,
        track_id: str,
        metadata: dict[str, Any],
        fallback_positions: Any,
        start_idx: int,
        end_idx: int,
    ) -> Any:
        """Look up a context agent's prior sliced to the ego-overlap window.

        Args:
            scene: Parent SceneIndex.
            scene_priors: Pre-loaded mapping of scene context priors, or None.
            track_id: Namespaced track ID of the context agent.
            metadata: Context agent metadata dictionary.
            fallback_positions: Raw ego-relative positions used if no prior matches.
            start_idx: Inclusive start frame index in the context track.
            end_idx: Exclusive end frame index in the context track.

        Returns:
            Context prior trajectory array or list aligned to [start_idx, end_idx).
        """
        if self._context_prior_mode == "lazy_regen":
            return self._regenerate_context_prior(scene=scene, metadata=metadata, fallback_positions=fallback_positions)
        if scene_priors is None:
            return fallback_positions
        for key in (track_id, metadata.get("agent_id", "")):
            if key and key in scene_priors:
                full_prior = scene_priors[key]
                # The sidecar stores the prior for the first len(full_prior) frames of the
                # agent's track (index-for-index from frame 0). If the ego-overlap window
                # extends past the sidecar's coverage, the prior has no data for those frames
                # and we fall back to raw positions for the whole agent.
                if end_idx > len(full_prior):
                    return fallback_positions
                return full_prior[start_idx:end_idx]
        return fallback_positions

    def _regenerate_context_prior(
        self,
        *,
        scene: SceneIndex,
        metadata: dict[str, Any],
        fallback_positions: list[list[float]],
    ) -> list[list[float]]:
        """Regenerate a context agent prior on the fly in lazy_regen mode.

        Args:
            scene: Parent SceneIndex providing map ID, origin, and frame rate.
            metadata: Context agent metadata dictionary.
            fallback_positions: Ego-relative positions used as input and fallback.

        Returns:
            Regenerated ego-relative prior coordinates, or fallback_positions on failure.
        """
        if self._prior_generator is None:
            return fallback_positions
        try:
            result = self._prior_generator.generate_single(
                map_id=scene.map_id,
                positions_xy=[[point[0] + scene.ego_origin_xy_abs[0], point[1] + scene.ego_origin_xy_abs[1]] for point in fallback_positions],
                timestamps=[scene.ego_entry_timestamp_abs + idx / scene.frame_rate for idx in range(len(fallback_positions))],
                entry_state=metadata,
                exit_state=metadata,
                class_id=int(metadata.get("class_id", -1)),
                class_name=str(metadata.get("class_name") or metadata.get("class_name_raw") or "unknown"),
            )
        except Exception:
            return fallback_positions
        return [[float(point[0] - scene.ego_origin_xy_abs[0]), float(point[1] - scene.ego_origin_xy_abs[1])] for point in result.prior_xy]

    def _ensure_handles(self) -> None:
        """Reset cached HDF5 handles if the current process ID changed after a fork."""
        pid = os.getpid()
        if self._handle_pid != pid:
            self._close_all_handles()
            self._handle_pid = pid

    def _load_track(self, recording_id: str, dataset_name: str, track_id: str) -> TrackStoreRecord:
        """Load a track record from the cached HDF5 track store for a recording.

        Args:
            recording_id: Recording identifier string.
            dataset_name: Dataset identifier string.
            track_id: Namespaced track key within the HDF5 store.

        Returns:
            Loaded TrackStoreRecord.
        """
        # Cache key must include dataset_name: ind and rounD share recording_ids
        # (0, 10..18, ...), so keying by recording_id alone returns the wrong h5
        # file once the loader iterates a mixed-dataset split.
        self._ensure_handles()
        cache_key = f"{dataset_name}/{recording_id}"
        handle = self._handles.get(cache_key)
        if handle is None:
            from .track_store import open_store

            handle = open_store(_resolve_track_store_path(self._track_store_dir, dataset_name, recording_id))
            self._handles[cache_key] = handle
        return read_track(handle, track_id)

    def _close_all_handles(self) -> None:
        """Close all open HDF5 track-store handles and clear the handle cache."""
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


def _tensorize_sample_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert raw NumPy and Python fields in a sample payload into PyTorch tensors.

    Args:
        payload: Raw sample dictionary assembled from scene and track arrays.

    Returns:
        Sample dictionary with float32 and bool PyTorch tensors.
    """
    torch = _import_torch()
    return {
        "scene_id": payload["scene_id"],
        "dataset_name": payload["dataset_name"],
        "map_id": payload["map_id"],
        "recording_id": payload["recording_id"],
        "location_id": payload["location_id"],
        "frame_rate": float(payload["frame_rate"]),
        "ego_class_id": int(payload["ego_class_id"]),
        "ego_class_name": payload["ego_class_name"],
        "ego_class_name_raw": payload["ego_class_name_raw"],
        "ego_positions_xy": torch.as_tensor(payload["ego_positions_xy"], dtype=torch.float32),
        "ego_prior_xy": torch.as_tensor(payload["ego_prior_xy"], dtype=torch.float32),
        "prior_construction_time_s": float(payload.get("prior_construction_time_s", 0.0)),
        "ego_mask": torch.as_tensor(payload["ego_mask"], dtype=torch.bool),
        "ego_seq_length": int(payload["ego_seq_length"]),
        "ego_entry_state": dict(payload["ego_entry_state"]),
        "ego_exit_state": dict(payload["ego_exit_state"]),
        "dt": float(payload["dt"]),
        "ego_static_features": torch.as_tensor(payload["ego_static_features"], dtype=torch.float32),
        "context_priors_xy": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_priors_xy"]],
        "context_positions_xy": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_positions_xy"]],
        "context_masks": [torch.as_tensor(item, dtype=torch.bool) for item in payload["context_masks"]],
        "context_seq_lengths": list(payload["context_seq_lengths"]),
        "context_metadata": [dict(item) for item in payload["context_metadata"]],
        "context_static_features": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_static_features"]],
        "lanelet_metadata": dict(payload["lanelet_metadata"]),
        "ego_timestamps": torch.as_tensor(payload["ego_timestamps"], dtype=torch.float32),
        "ego_heading": torch.as_tensor(payload["ego_heading"], dtype=torch.float32),
        "ego_velocity_xy": torch.as_tensor(payload["ego_velocity_xy"], dtype=torch.float32),
        "ego_acceleration_xy": torch.as_tensor(payload["ego_acceleration_xy"], dtype=torch.float32),
        "context_timestamps": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_timestamps"]],
        "context_heading": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_heading"]],
        "context_velocity_xy": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_velocity_xy"]],
        "context_acceleration_xy": [torch.as_tensor(item, dtype=torch.float32) for item in payload["context_acceleration_xy"]],
    }


def _slice_track_arrays(
    track: Any,
    *,
    start_abs: float,
    end_abs: float,
    origin_xy: Sequence[float],
    origin_time: float,
    expected_seq_length: int | None = None,
) -> dict[str, Any]:
    """Slice a track record to a time window and shift positions and times to the ego frame.

    Args:
        track: TrackStoreRecord containing absolute trajectory arrays.
        start_abs: Inclusive window start timestamp in seconds.
        end_abs: Inclusive window end timestamp in seconds.
        origin_xy: Ego spatial origin [x, y] to subtract from positions.
        origin_time: Ego temporal origin in seconds to subtract from timestamps.
        expected_seq_length: Optional exact frame count to slice from the resolved start.

    Returns:
        Dictionary of sliced ego-relative arrays, mask, sequence length, and slice bounds.
    """
    # Boundary tolerance: scene_index stores timestamps as float64, but track_store
    # stores them as float32, so the entry sample's float32 value can land slightly
    # below the scene's float64 start_abs, making searchsorted skip it. Snap
    # start_idx to whichever side (left vs right of the searchsorted result) is
    # closer in absolute time to start_abs.
    timestamps_abs = track.timestamps_abs
    raw_start = int(timestamps_abs.searchsorted(start_abs, side="left"))
    start_idx = raw_start
    if raw_start > 0:
        prev_delta = abs(float(timestamps_abs[raw_start - 1]) - float(start_abs))
        curr_delta = (
            abs(float(timestamps_abs[raw_start]) - float(start_abs))
            if raw_start < len(timestamps_abs)
            else float("inf")
        )
        if prev_delta < curr_delta:
            start_idx = raw_start - 1
    # If caller knows the canonical seq_length (true for ego and stored context),
    # take exactly that many samples from start_idx so downstream tensors match
    # the cached ego_prior_xy / context_prior_xy shapes.
    if expected_seq_length is not None:
        end_idx = min(start_idx + int(expected_seq_length), len(timestamps_abs))
    else:
        end_idx = int(timestamps_abs.searchsorted(end_abs, side="right"))
    if end_idx <= start_idx:
        end_idx = min(len(timestamps_abs), start_idx + 1)
    positions_xy = track.positions_xy_abs[start_idx:end_idx].copy()
    positions_xy[:, 0] -= float(origin_xy[0])
    positions_xy[:, 1] -= float(origin_xy[1])
    timestamps = track.timestamps_abs[start_idx:end_idx].copy() - float(origin_time)
    n = int(end_idx - start_idx)
    return {
        "positions_xy": positions_xy,
        "timestamps": timestamps,
        "heading": track.heading[start_idx:end_idx].copy(),
        "velocity_xy": track.velocity_xy[start_idx:end_idx].copy(),
        "acceleration_xy": track.acceleration_xy[start_idx:end_idx].copy(),
        "mask": np.ones(n, dtype=bool),
        "seq_length": n,
        "_start_idx": start_idx,
        "_end_idx": end_idx,
    }


def _infer_dt_from_timestamps(timestamps: Sequence[float], *, default: float) -> float:
    """Compute the mean positive time step from a timestamp sequence.

    Args:
        timestamps: Sequence of timestamps in seconds.
        default: Fallback time step when fewer than two strictly increasing stamps exist.

    Returns:
        Mean time delta in seconds, or default.
    """
    if len(timestamps) < 2:
        return float(default)
    deltas = [float(curr) - float(prev) for prev, curr in zip(timestamps[:-1], timestamps[1:]) if float(curr) > float(prev)]
    if not deltas:
        return float(default)
    return sum(deltas) / len(deltas)


def _resolve_track_store_path(track_store_dir: Path | None, dataset_name: str, recording_id: str) -> Path:
    """Resolve an HDF5 track-store file path across flat and nested layouts.

    Args:
        track_store_dir: Root track-store directory.
        dataset_name: Dataset subdirectory name for nested layouts.
        recording_id: Recording identifier used as the filename stem.

    Returns:
        Resolved path to the recording HDF5 store.
    """
    if track_store_dir is None:
        raise ValueError("track_store_dir is required for schema_version=2 scene indexes")
    direct = track_store_dir / f"{recording_id}.h5"
    if direct.exists():
        return direct
    nested = track_store_dir / dataset_name / f"{recording_id}.h5"
    if nested.exists():
        return nested
    return direct


def _resolve_context_prior_path(context_prior_dir: Path, dataset_name: str, scene_id: str) -> Path:
    """Build the canonical HDF5 path for a scene's context-prior sidecar.

    Args:
        context_prior_dir: Root context-priors directory.
        dataset_name: Dataset subdirectory name.
        scene_id: Scene identifier used as the filename stem.

    Returns:
        Path to context_prior_dir/{dataset_name}/{scene_id}.h5.
    """
    # Canonical layout produced by build_entry_exit_dataset.py:
    #   context_prior_dir / {dataset_name} / {scene_id}.h5
    return context_prior_dir / dataset_name / f"{scene_id}.h5"


def resolve_artifact_root(data_root: str | Path) -> tuple[Path, Path | None, Path | None]:
    """Detect a canonical dataset artifact tree and return its sub-directories.

    Args:
        data_root: Either an artifact root containing scene_index/ or a direct scene path.

    Returns:
        Tuple of (scene_index_path, track_store_dir, context_prior_dir), where the
        latter two elements are None if not present under a canonical root.
    """
    # If data_root looks like the canonical artifact tree (contains scene_index/),
    # return (scene_index, track_store, context_priors) sub-paths so the loader
    # finds the nested layout produced by build_entry_exit_dataset.py. Otherwise
    # return the original path with no sibling hints, preserving explicit semantics.
    root = Path(data_root)
    scene_index = root / "scene_index"
    if scene_index.is_dir():
        track_store = root / "track_store"
        context_priors = root / "context_priors"
        return (
            scene_index,
            track_store if track_store.is_dir() else None,
            context_priors if context_priors.is_dir() else None,
        )
    return root, None, None


def _classify_scene_payload(path: Path) -> str | None:
    """Inspect a JSON file and determine whether it is a schema_version=2 scene index.

    Args:
        path: Candidate JSON file path.

    Returns:
        "v2" if the file parses as a schema_version=2 scene index, else None.
    """
    # Returns "v2" for a SceneIndex JSON, or None for anything else (e.g.
    # prior_audit.json, splits/metadata.json) that may sit next to scene
    # indexes once the loader globs recursively. A corrupted or non-JSON
    # sibling also yields None so a single bad file doesn't poison the whole
    # dataset construction.
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if int(payload.get("schema_version", 0)) == 2:
        return "v2"
    return None


def _import_torch() -> Any:
    """Import and return the PyTorch module lazily.

    Returns:
        Imported torch module.
    """
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError("PyTorch is required to materialize dataset samples") from exc
    return torch


def _import_h5py() -> Any:
    """Import and return the h5py module lazily.

    Returns:
        Imported h5py module.
    """
    try:
        import h5py
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError("h5py is required to load context-prior sidecars") from exc
    return h5py
