# TRAC: Unit tests for preprocess ind round.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.data.preprocess_ind_round import build_scene_indexes
from trac.priors.lanelet_bezier_prior import LaneletBezierPriorGenerator
from trac.priors.lanelet_graph import LaneletRecord, build_lanelet_graph



def build_generator() -> LaneletBezierPriorGenerator:
    """Build a minimal two-lanelet prior generator for preprocessing tests.

    Returns:
        Configured ``LaneletBezierPriorGenerator`` with map ``"1"``.
    """
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (4.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((4.0, 0.0), (8.0, 0.0))),
        ],
    )
    return LaneletBezierPriorGenerator({"1": graph})



def make_rows(*, recording_id: int = 0, location_id: int = 1) -> list[dict[str, object]]:
    """Build synthetic raw inD/rounD track rows covering all six agent classes.

    Args:
        recording_id: Recording identifier assigned to all generated rows.
        location_id: Location identifier assigned to all generated rows.

    Returns:
        List of raw track row dictionaries spanning three frames per agent.
    """
    rows: list[dict[str, object]] = []
    agent_specs = [
        (10, "car", 4.2, 1.8, 0.0),
        (11, "truck", 6.5, 2.6, 1.0),
        (12, "van", 5.1, 2.1, 2.0),
        (13, "motorcycle", 2.2, 0.8, 3.0),
        (14, "bicycle", 1.8, 0.7, 4.0),
        (15, "pedestrian", 0.6, 0.6, 5.0),
    ]
    headings = {
        10: [0.0, 0.0, 0.0],
        11: [0.0, 1.0, 2.0],
        12: [359.0, 0.0, 1.0],
        13: [5.0, 5.0, 5.0],
        14: [90.0, 90.0, 90.0],
        15: [180.0, 180.0, 180.0],
    }
    for agent_id, raw_class, length, width, y in agent_specs:
        for frame in range(3):
            rows.append(
                {
                    "recordingId": recording_id,
                    "locationId": location_id,
                    "frameRate": 25.0,
                    "trackId": agent_id,
                    "frame": frame,
                    "xCenter": float(frame * 2.0),
                    "yCenter": y,
                    "heading": headings[agent_id][frame],
                    "xVelocity": 2.0,
                    "yVelocity": 0.0,
                    "length": length,
                    "width": width,
                    "class": raw_class,
                }
            )
    return rows



def test_preprocess_ind_uses_motorised_default_ego_filter_and_static_features() -> None:
    """Verify build_scene_indexes keeps all motorised egos, normalises classes, and packs static features."""
    records, _ = build_scene_indexes(
        make_rows(),
        dataset_name="ind",
        prior_generator=build_generator(),
        trim_seconds=0.0,
    )

    assert {record.scene_id for record in records} == {"ind-0-10", "ind-0-11", "ind-0-12", "ind-0-13"}
    assert {record.ego_class_name for record in records} == {"car", "truck_bus", "medium_vehicle", "motorcycle"}
    assert {record.map_id for record in records} == {"1"}
    assert {record.location_id for record in records} == {"1"}
    assert {record.recording_id for record in records} == {"0"}
    assert {record.frame_rate for record in records} == {25.0}

    car_record = next(record for record in records if record.ego_class_name == "car")
    assert car_record.ego_static_features == [4.2, 1.8, 0.0]
    metadata_by_agent = {metadata.agent_id: metadata for metadata in car_record.context_metadata}
    assert metadata_by_agent["11"].class_name == "truck_bus"
    assert metadata_by_agent["11"].class_name_raw == "truck"
    assert metadata_by_agent["11"].class_id == 1
    assert [metadata_by_agent["11"].length, metadata_by_agent["11"].width, float(metadata_by_agent["11"].class_id)] == [6.5, 2.6, 1.0]
    assert metadata_by_agent["12"].class_name == "medium_vehicle"
    assert metadata_by_agent["12"].class_name_raw == "van"
    assert metadata_by_agent["12"].class_id == 2
    assert [metadata_by_agent["12"].length, metadata_by_agent["12"].width, float(metadata_by_agent["12"].class_id)] == [5.1, 2.1, 2.0]
    assert metadata_by_agent["14"].class_name == "bicycle"
    assert metadata_by_agent["15"].class_name == "pedestrian"
    assert -math.pi <= car_record.ego_entry_state.heading <= math.pi
    assert -math.pi <= car_record.ego_exit_state.heading <= math.pi

    van_record = next(record for record in records if record.ego_class_name == "medium_vehicle")
    assert math.isclose(van_record.ego_entry_state.heading, -math.pi / 180.0, rel_tol=0.0, abs_tol=1e-6)



def test_preprocess_supports_explicit_ego_and_context_class_overrides() -> None:
    """Verify explicit ego_class_filter and allowed_context_class_names restrict emitted scenes and context."""
    rows = make_rows()
    records, _ = build_scene_indexes(
        rows,
        dataset_name="ind",
        prior_generator=build_generator(),
        ego_class_filter={"car"},
        allowed_context_class_names={"truck_bus", "medium_vehicle"},
        trim_seconds=0.0,
    )

    assert [record.scene_id for record in records] == ["ind-0-10"]
    record = records[0]
    assert [metadata.class_name for metadata in record.context_metadata] == ["truck_bus", "medium_vehicle"]



def test_preprocess_scene_ids_stay_unique_across_recordings_that_share_a_location() -> None:
    """Verify scene IDs remain unique across distinct recordings sharing the same map location."""
    rows = make_rows(recording_id=0, location_id=1) + make_rows(recording_id=1, location_id=1)
    car_only_rows = [row for row in rows if row["trackId"] in {10, 14, 15}]

    records, _ = build_scene_indexes(
        car_only_rows,
        dataset_name="ind",
        prior_generator=build_generator(),
        ego_class_filter={"car"},
        trim_seconds=0.0,
    )

    assert {record.scene_id for record in records} == {"ind-0-10", "ind-1-10"}
    assert {record.map_id for record in records} == {"1"}


def test_preprocess_to_two_layer_store_writes_track_store_scene_index_and_summary(tmp_path: Path) -> None:
    """Verify two-layer preprocessing writes HDF5 track stores, JSON scene indexes, priors, and summary."""
    from trac.data.preprocess_ind_round import preprocess_to_two_layer_store
    from trac.data.scene_record import SceneIndex
    from trac.data.track_store import verify_store

    summary = preprocess_to_two_layer_store(
        make_rows(),
        dataset_name="ind",
        prior_generator=build_generator(),
        track_store_dir=tmp_path / "track_store",
        scene_index_dir=tmp_path / "scene_index",
        context_prior_dir=tmp_path / "context_priors",
        trim_seconds=0.0,
    )

    assert summary["track_stores_written"] == 1
    assert summary["scene_indexes_written"] == 4
    assert (tmp_path / "track_store" / "0.h5").exists()
    assert verify_store(tmp_path / "track_store" / "0.h5")["track_count"] == 6

    scene_paths = sorted((tmp_path / "scene_index").glob("*.json"))
    assert len(scene_paths) == 4
    scene = SceneIndex.load_json(scene_paths[0])
    assert scene.schema_version == 2
    assert scene.ego_track_id.startswith("0-")
    assert (tmp_path / "context_priors" / "ind" / f"{scene.scene_id}.h5").exists()
    assert Path(summary["build_summary_path"]).exists()
