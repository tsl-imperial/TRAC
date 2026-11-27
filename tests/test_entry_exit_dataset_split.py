# TRAC: Unit tests for entry exit dataset split.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.data.entry_exit_dataset import EntryExitDataset
from trac.data.preprocess_ind_round import NormalizedTrackRow
from trac.data.scene_record import BoundaryState, ContextMetadata, SceneIndex
from trac.data.track_store import build_track_store, records_from_rows


def _make_rows(ego_id: str) -> list[NormalizedTrackRow]:
    """Create a 3-frame synthetic ego track for split-filtering tests.

    Args:
        ego_id: Agent identifier string for the ego vehicle.

    Returns:
        List of three NormalizedTrackRow entries.
    """
    base = dict(
        class_name="car", class_id=0, vx=1.0, vy=0.0, heading=0.0,
        map_id="4", scene_key=f"ind:{ego_id}", recording_id="rec-1",
        location_id="4", frame_rate=25.0, length=4.2, width=1.8,
        class_name_raw="car", ax=0.0, ay=0.0, kinematics_source="csv", dataset_name="ind",
    )
    return [
        NormalizedTrackRow(agent_id=ego_id, timestamp=t, x=10.0 + t * 25, y=5.0, **base)
        for t in (0.0, 0.04, 0.08)
    ]


def _make_scene(scene_id: str, ego_track_id: str) -> SceneIndex:
    """Build a minimal v2 SceneIndex record for split-filtering tests.

    Args:
        scene_id: Unique scene identifier.
        ego_track_id: Track ID corresponding to the ego entry in the track store.

    Returns:
        Populated SceneIndex dataclass instance.
    """
    return SceneIndex(
        scene_id=scene_id,
        dataset_name="ind",
        recording_id="rec-1",
        location_id="4",
        map_id="4",
        frame_rate=25.0,
        ego_track_id=ego_track_id,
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
        context_track_ids=[],
        context_t_entry_ego_relative=[],
        context_metadata=[],
        lanelet_metadata={},
    )


def _build_four_scene_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write four scenes, a track store, and train/val/test split manifests.

    Args:
        tmp_path: Temporary directory in which to create the fixture files.

    Returns:
        Tuple of (scene_dir, track_store_dir, splits_dir) paths.
    """
    track_store_dir = tmp_path / "track_store"
    scene_dir = tmp_path / "scene_index"
    splits_dir = tmp_path / "splits"

    letters = ["a", "b", "c", "d"]
    scene_ids = [f"ind-rec-1-{lt}" for lt in letters]
    rows: list[NormalizedTrackRow] = []
    for letter, sid in zip(letters, scene_ids):
        rows.extend(_make_rows(letter))
        _make_scene(sid, f"rec-1-{letter}").save_json(scene_dir / f"{sid}.json")
    build_track_store(
        track_store_dir / "rec-1.h5",
        records_from_rows(rows),
        dataset_name="ind",
        recording_id="rec-1",
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "train.json").write_text(
        json.dumps({"split": "train", "scene_ids": [scene_ids[0], scene_ids[1]]})
    )
    (splits_dir / "val.json").write_text(
        json.dumps({"split": "val", "scene_ids": [scene_ids[2]]})
    )
    (splits_dir / "test.json").write_text(
        json.dumps({"split": "test", "scene_ids": [scene_ids[3]]})
    )

    return scene_dir, track_store_dir, splits_dir


def test_split_filter_restricts_to_named_partition(tmp_path: Path) -> None:
    """Passing split and splits_dir restricts EntryExitDataset to that partition's scenes."""
    scene_dir, track_store_dir, splits_dir = _build_four_scene_fixture(tmp_path)

    val = EntryExitDataset(scene_dir, track_store_dir=track_store_dir,
                           split="val", splits_dir=splits_dir, load_context=False)
    assert len(val) == 1
    assert val[0]["scene_id"] == "ind-rec-1-c"

    train = EntryExitDataset(scene_dir, track_store_dir=track_store_dir,
                             split="train", splits_dir=splits_dir, load_context=False)
    assert len(train) == 2
    assert sorted(train[i]["scene_id"] for i in range(len(train))) == ["ind-rec-1-a", "ind-rec-1-b"]


def test_no_split_yields_all_scenes(tmp_path: Path) -> None:
    """Omitting split loads all scenes present in the scene index directory."""
    scene_dir, track_store_dir, _ = _build_four_scene_fixture(tmp_path)
    dataset = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, load_context=False)
    assert len(dataset) == 4


def test_missing_split_file_raises(tmp_path: Path) -> None:
    """Requesting a split name with no corresponding manifest raises FileNotFoundError."""
    scene_dir, track_store_dir, splits_dir = _build_four_scene_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        EntryExitDataset(scene_dir, track_store_dir=track_store_dir,
                        split="nonexistent", splits_dir=splits_dir, load_context=False)


def test_split_without_splits_dir_raises(tmp_path: Path) -> None:
    """Providing split without splits_dir raises ValueError."""
    scene_dir, track_store_dir, _ = _build_four_scene_fixture(tmp_path)
    with pytest.raises(ValueError):
        EntryExitDataset(scene_dir, track_store_dir=track_store_dir,
                        split="val", splits_dir=None, load_context=False)
