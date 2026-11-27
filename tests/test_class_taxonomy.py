# TRAC: Unit tests for class taxonomy.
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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.data.class_taxonomy import (
    NUM_CLASSES,
    canonical_class_name,
    collapsed_class_id,
    default_ego_canonical_classes,
    is_motorised_class_id,
    is_motorised_raw,
    validate_class_coverage,
)


@pytest.mark.parametrize(
    ("raw_name", "expected_name", "expected_id", "expected_motorised"),
    [
        ("car", "car", 0, True),
        ("truck_bus", "truck_bus", 1, True),
        ("truck", "truck_bus", 1, True),
        ("bus", "truck_bus", 1, True),
        ("van", "medium_vehicle", 2, True),
        ("trailer", "medium_vehicle", 2, True),
        ("motorcycle", "motorcycle", 3, True),
        ("bicycle", "bicycle", 4, False),
        ("cyclist", "bicycle", 4, False),
        ("pedestrian", "pedestrian", 5, False),
        ("animal", "pedestrian", 5, False),
    ],
)
def test_class_taxonomy_maps_all_known_raw_names(
    raw_name: str,
    expected_name: str,
    expected_id: int,
    expected_motorised: bool,
) -> None:
    """All raw dataset class labels map to the expected canonical name, ID, and motorised flag."""
    assert canonical_class_name(raw_name) == expected_name
    assert collapsed_class_id(raw_name) == expected_id
    assert is_motorised_raw(raw_name) is expected_motorised


def test_class_taxonomy_defaults_and_coverage_validation() -> None:
    """Default ego classes, motorised ID checks, and coverage validation match the 6-class taxonomy."""
    assert NUM_CLASSES == 6
    assert default_ego_canonical_classes() == {"car", "truck_bus", "medium_vehicle", "motorcycle"}
    assert is_motorised_class_id(0) is True
    assert is_motorised_class_id(4) is False
    assert validate_class_coverage(["car", "truck", "van", "unknown_label"]) == ["unknown_label"]


def test_class_taxonomy_rejects_unknown_labels() -> None:
    """Unknown class labels raise ValueError in canonical name and ID lookups."""
    with pytest.raises(ValueError):
        canonical_class_name("hovercraft")
    with pytest.raises(ValueError):
        collapsed_class_id("hovercraft")
