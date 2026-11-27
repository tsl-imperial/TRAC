# TRAC: Unit tests for build data scripts.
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

import pytest

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scripts.build_entry_exit_dataset import (
    build_rows,
    update_dataset_audit_markdown,
)


FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


def test_build_rows_uses_joined_recording_ingest_for_tracks_csv_fixture() -> None:
    """build_rows loads joined recording metadata and normalizes raw vehicle classes."""
    rows = build_rows(
        input_path=FIXTURE_ROOT / "ind_round" / "recording_00_tracks.csv",
        dataset_name="ind",
        recording_idx="0",
        maps_dir=str(FIXTURE_ROOT / "maps"),
        dt=0.04,
    )

    assert rows
    assert {row.location_id for row in rows} == {"4"}
    assert {row.recording_id for row in rows} == {"0"}
    assert any(row.class_name_raw == "truck" and row.class_name == "truck_bus" for row in rows)


def test_build_rows_requires_explicit_legacy_single_csv_fallback(tmp_path: Path) -> None:
    """build_rows rejects standalone tracks CSVs unless legacy fallback is explicitly enabled."""
    tracks_path = tmp_path / "recording_77_tracks.csv"
    tracks_path.write_text(
        "\n".join(
            [
                "trackId,class,frame,xCenter,yCenter,heading,width,length,xVelocity,yVelocity",
                "1,car,0,0.0,0.0,0.0,1.8,4.2,1.0,0.0",
                "1,car,1,1.0,0.0,0.0,1.8,4.2,1.0,0.0",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        build_rows(
            input_path=tracks_path,
            dataset_name="ind",
            recording_idx=None,
            maps_dir=str(tmp_path / "maps"),
            dt=0.04,
        )

    with pytest.warns(UserWarning, match="Falling back to legacy single-CSV ingest"):
        rows = build_rows(
            input_path=tracks_path,
            dataset_name="ind",
            recording_idx=None,
            maps_dir=str(tmp_path / "maps"),
            dt=0.04,
            allow_legacy_single_csv=True,
        )
    assert len(rows) == 2
    assert rows[0].class_name == "car"


def test_update_dataset_audit_markdown_replaces_generated_sections(tmp_path: Path) -> None:
    """update_dataset_audit_markdown writes and updates per-dataset summary sections."""
    audit_path = tmp_path / "dataset_audit.md"

    update_dataset_audit_markdown(
        {
            "records": 4,
            "ego_class_counts": {"car": 3, "truck_bus": 1},
            "ego_raw_class_counts": {"car": 3, "truck": 1},
            "location_id_counts": {"4": 4},
            "prior_type_counts": {"bezier": 4},
            "duration_seconds": {"min": 1.0, "median": 1.5, "max": 2.0},
            "context_count": {"min": 0, "median": 1, "max": 2},
        },
        dataset_name="ind",
        output_path=audit_path,
    )
    update_dataset_audit_markdown(
        {
            "records": 2,
            "ego_class_counts": {"motorcycle": 2},
            "ego_raw_class_counts": {"motorcycle": 2},
            "location_id_counts": {"1": 2},
            "prior_type_counts": {"bezier": 1, "linear": 1},
            "duration_seconds": {"min": 0.5, "median": 0.5, "max": 0.5},
            "context_count": {"min": 0, "median": 0, "max": 1},
        },
        dataset_name="round",
        output_path=audit_path,
    )

    text = audit_path.read_text(encoding="utf-8")
    assert "### inD" in text
    assert "### rounD" in text
    assert '"truck": 1' in text
    assert '"motorcycle": 2' in text
    assert "Human confirmation still required: yes" in text
