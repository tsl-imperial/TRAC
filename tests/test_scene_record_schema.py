# TRAC: Unit tests for scene record schema.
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
from trac.data.scene_record import BoundaryState, ContextMetadata, SceneIndex
from trac.data.track_store import build_track_store, records_from_rows
from trac.data.preprocess_ind_round import NormalizedTrackRow


def _build_rows() -> list[NormalizedTrackRow]:
    """Create synthetic normalised track rows for one ego and one context agent.

    Returns:
        List of ``NormalizedTrackRow`` instances for recording-7.
    """
    return [
        NormalizedTrackRow(
            agent_id="ego",
            class_name="car",
            class_id=0,
            timestamp=0.0,
            x=10.0,
            y=5.0,
            vx=1.0,
            vy=0.0,
            heading=0.0,
            map_id="4",
            scene_key="ind:recording-7",
            recording_id="recording-7",
            location_id="4",
            frame_rate=25.0,
            length=4.2,
            width=1.8,
            class_name_raw="car",
            ax=0.0,
            ay=0.0,
            kinematics_source="csv",
            dataset_name="ind",
        ),
        NormalizedTrackRow(
            agent_id="ego",
            class_name="car",
            class_id=0,
            timestamp=0.04,
            x=11.0,
            y=5.0,
            vx=1.0,
            vy=0.0,
            heading=0.0,
            map_id="4",
            scene_key="ind:recording-7",
            recording_id="recording-7",
            location_id="4",
            frame_rate=25.0,
            length=4.2,
            width=1.8,
            class_name_raw="car",
            ax=0.0,
            ay=0.0,
            kinematics_source="csv",
            dataset_name="ind",
        ),
        NormalizedTrackRow(
            agent_id="ego",
            class_name="car",
            class_id=0,
            timestamp=0.08,
            x=12.0,
            y=5.0,
            vx=1.0,
            vy=0.0,
            heading=0.0,
            map_id="4",
            scene_key="ind:recording-7",
            recording_id="recording-7",
            location_id="4",
            frame_rate=25.0,
            length=4.2,
            width=1.8,
            class_name_raw="car",
            ax=0.0,
            ay=0.0,
            kinematics_source="csv",
            dataset_name="ind",
        ),
        NormalizedTrackRow(
            agent_id="ctx",
            class_name="pedestrian",
            class_id=5,
            timestamp=0.0,
            x=10.0,
            y=6.0,
            vx=0.5,
            vy=0.0,
            heading=0.0,
            map_id="4",
            scene_key="ind:recording-7",
            recording_id="recording-7",
            location_id="4",
            frame_rate=25.0,
            length=0.6,
            width=0.6,
            class_name_raw="pedestrian",
            ax=0.0,
            ay=0.0,
            kinematics_source="csv",
            dataset_name="ind",
        ),
        NormalizedTrackRow(
            agent_id="ctx",
            class_name="pedestrian",
            class_id=5,
            timestamp=0.04,
            x=10.5,
            y=6.0,
            vx=0.5,
            vy=0.0,
            heading=0.0,
            map_id="4",
            scene_key="ind:recording-7",
            recording_id="recording-7",
            location_id="4",
            frame_rate=25.0,
            length=0.6,
            width=0.6,
            class_name_raw="pedestrian",
            ax=0.0,
            ay=0.0,
            kinematics_source="csv",
            dataset_name="ind",
        ),
    ]


def test_scene_index_round_trip_and_dataset_loader(tmp_path: Path) -> None:
    """Verify SceneIndex JSON round-trip and EntryExitDataset tensor loading."""
    rows = _build_rows()
    track_store_dir = tmp_path / "track_store"
    build_track_store(track_store_dir / "recording-7.h5", records_from_rows(rows), dataset_name="ind", recording_id="recording-7")

    scene = SceneIndex(
        scene_id="ind-recording-7-ego",
        dataset_name="ind",
        recording_id="recording-7",
        location_id="4",
        map_id="4",
        frame_rate=25.0,
        ego_track_id="recording-7-ego",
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
        context_track_ids=["recording-7-ctx"],
        context_t_entry_ego_relative=[0.0],
        context_metadata=[
            ContextMetadata(
                agent_id="ctx",
                class_id=5,
                prior_type="linear",
                present_any=True,
                class_name="pedestrian",
                class_name_raw="pedestrian",
                length=0.6,
                width=0.6,
                t_entry_ego_relative=0.0,
                seq_length=2,
            )
        ],
        lanelet_metadata={"prior_type": "linear"},
    )
    scene_dir = tmp_path / "scene_index"
    scene.save_json(scene_dir / "ind-recording-7-ego.json")

    context_prior_dir = tmp_path / "context_priors" / "ind"
    context_prior_dir.mkdir(parents=True)
    with h5py.File(context_prior_dir / "ind-recording-7-ego.h5", "w") as handle:
        group = handle.create_group("context_priors")
        group.create_dataset("recording-7-ctx", data=[[0.0, 1.0], [0.5, 1.0]])

    dataset = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, context_prior_dir=tmp_path / "context_priors")
    sample = dataset[0]
    assert sample["scene_id"] == "ind-recording-7-ego"
    assert tuple(sample["ego_positions_xy"].shape) == (3, 2)
    assert tuple(sample["ego_static_features"].shape) == (3,)
    assert tuple(sample["context_positions_xy"][0].shape) == (2, 2)
    assert tuple(sample["context_static_features"][0].shape) == (3,)
    assert sample["ego_positions_xy"].tolist() == [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    assert sample["context_priors_xy"][0].tolist() == [[0.0, 1.0], [0.5, 1.0]]
