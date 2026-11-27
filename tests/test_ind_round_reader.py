# TRAC: Unit tests for ind round reader.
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

from trac.data.ind_round_reader import read_recording


FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


def test_read_recording_joins_three_file_layout_and_normalizes_fields() -> None:
    """Verify read_recording joins tracks, tracksMeta, and recordingMeta and normalises fields."""
    recording = read_recording(
        dataset_name="ind",
        recording_idx=0,
        data_dir=FIXTURE_ROOT / "ind_round",
        maps_dir=FIXTURE_ROOT / "maps",
    )

    assert recording.recording_id == "0"
    assert recording.location_id == "4"
    assert recording.frame_rate == 25.0
    assert recording.osm_path is not None
    assert recording.osm_path.name == "location4.osm"
    assert len(recording.rows) == 9

    car_row = next(row for row in recording.rows if row.agent_id == "10")
    truck_row = next(row for row in recording.rows if row.agent_id == "11")
    bicycle_row = next(row for row in recording.rows if row.agent_id == "12")

    assert car_row.recording_id == "0"
    assert car_row.location_id == "4"
    assert car_row.map_id == "4"
    assert car_row.frame_rate == 25.0
    assert car_row.length == 4.2
    assert car_row.width == 1.8
    assert car_row.class_name_raw == "car"
    assert car_row.class_name == "car"
    assert car_row.class_id == 0

    assert truck_row.class_name_raw == "truck"
    assert truck_row.class_name == "truck_bus"
    assert truck_row.class_id == 1
    assert math.isclose(truck_row.heading or 0.0, -math.pi / 180.0, rel_tol=0.0, abs_tol=1e-6)

    assert bicycle_row.class_name_raw == "bicycle"
    assert bicycle_row.class_name == "bicycle"
    assert bicycle_row.class_id == 4
    assert math.isclose(bicycle_row.heading or 0.0, math.pi / 2.0, rel_tol=0.0, abs_tol=1e-6)
