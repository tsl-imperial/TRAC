# TRAC: Unit tests for entry exit dataset context.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import h5py

from trac.data.entry_exit_dataset import EntryExitDataset
from trac.data.preprocess_ind_round import NormalizedTrackRow
from trac.data.scene_record import BoundaryState, ContextMetadata, SceneIndex
from trac.data.track_store import build_track_store, records_from_rows


def _make_rows() -> list[NormalizedTrackRow]:
    """Create synthetic ego and context track rows for a single recording.

    Returns:
        List of NormalizedTrackRow objects for ego and one context vehicle.
    """
    base = dict(
        class_name="car", class_id=0, vx=1.0, vy=0.0, heading=0.0,
        map_id="4", scene_key="ind:rec-1", recording_id="rec-1",
        location_id="4", frame_rate=25.0, length=4.2, width=1.8,
        class_name_raw="car", ax=0.0, ay=0.0, kinematics_source="csv", dataset_name="ind",
    )
    ego = [
        NormalizedTrackRow(agent_id="ego", timestamp=t, x=10.0 + t * 25, y=5.0, **base)
        for t in (0.0, 0.04, 0.08)
    ]
    ctx = [
        NormalizedTrackRow(agent_id="ctx", timestamp=t, x=11.0, y=6.0, **base)
        for t in (0.0, 0.04)
    ]
    return ego + ctx


def _build_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    """Write a temporary track store and matching single-scene index fixture.

    Args:
        tmp_path: Temporary directory in which to create fixture files.

    Returns:
        Tuple of (track_store_dir, scene_dir) paths.
    """
    rows = _make_rows()
    track_store_dir = tmp_path / "track_store"
    build_track_store(
        track_store_dir / "rec-1.h5",
        records_from_rows(rows),
        dataset_name="ind",
        recording_id="rec-1",
    )
    scene = SceneIndex(
        scene_id="ind-rec-1-ego",
        dataset_name="ind",
        recording_id="rec-1",
        location_id="4",
        map_id="4",
        frame_rate=25.0,
        ego_track_id="rec-1-ego",
        ego_class_id=0,
        ego_class_name="car",
        ego_class_name_raw="car",
        ego_seq_length=3,
        ego_entry_state=BoundaryState(0.0, 0.0, 1.0, 0.0, 0.0),
        ego_exit_state=BoundaryState(2.0, 0.0, 1.0, 0.0, 0.08),
        ego_entry_timestamp_abs=0.0,
        ego_exit_timestamp_abs=0.08,
        ego_origin_xy_abs=[10.0, 5.0],
        ego_static_features=[4.2, 1.8, 0.0],
        ego_prior_xy=[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        ego_prior_type="linear",
        context_track_ids=["rec-1-ctx"],
        context_t_entry_ego_relative=[0.0],
        context_metadata=[
            ContextMetadata(
                agent_id="ctx", class_id=0, prior_type="linear",
                present_any=True, class_name="car", class_name_raw="car",
                length=4.2, width=1.8, t_entry_ego_relative=0.0, seq_length=2,
            )
        ],
        lanelet_metadata={},
    )
    scene_dir = tmp_path / "scene_index"
    scene.save_json(scene_dir / "ind-rec-1-ego.json")
    return track_store_dir, scene_dir


def test_load_context_false_yields_empty_context_arrays(tmp_path: Path) -> None:
    """Setting load_context=False keeps ego arrays intact and empties all context lists."""
    track_store_dir, scene_dir = _build_fixtures(tmp_path)
    dataset = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, load_context=False)
    sample = dataset[0]

    # Ego fields must be populated.
    assert sample["scene_id"] == "ind-rec-1-ego"
    assert sample["ego_seq_length"] == 3
    assert tuple(sample["ego_positions_xy"].shape) == (3, 2)
    assert tuple(sample["ego_static_features"].shape) == (3,)

    # All context arrays must be empty.
    assert sample["context_positions_xy"] == []
    assert sample["context_priors_xy"] == []
    assert sample["context_masks"] == []
    assert sample["context_seq_lengths"] == []
    assert sample["context_metadata"] == []
    assert sample["context_static_features"] == []
    assert sample["context_timestamps"] == []
    assert sample["context_heading"] == []
    assert sample["context_velocity_xy"] == []
    assert sample["context_acceleration_xy"] == []


def test_load_context_true_vs_false_ego_fields_match(tmp_path: Path) -> None:
    """Ego trajectory and metadata fields match identically for load_context True and False."""
    track_store_dir, scene_dir = _build_fixtures(tmp_path)
    full = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, load_context=True)
    lean = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, load_context=False)

    full_sample = full[0]
    lean_sample = lean[0]

    # Ego trajectory and metadata must be identical regardless of load_context.
    assert full_sample["ego_positions_xy"].tolist() == lean_sample["ego_positions_xy"].tolist()
    assert full_sample["ego_seq_length"] == lean_sample["ego_seq_length"]
    assert full_sample["ego_static_features"].tolist() == lean_sample["ego_static_features"].tolist()
    assert full_sample["scene_id"] == lean_sample["scene_id"]
    assert full_sample["dataset_name"] == lean_sample["dataset_name"]
    assert full_sample["recording_id"] == lean_sample["recording_id"]
