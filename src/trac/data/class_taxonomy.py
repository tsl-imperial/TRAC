# TRAC: Module for class taxonomy (src/trac/data/class_taxonomy.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ClassInfo:
    canonical_name: str
    class_id: int
    motorised: bool


RAW_TO_CANONICAL: dict[str, ClassInfo] = {
    "car": ClassInfo("car", 0, True),
    "truck_bus": ClassInfo("truck_bus", 1, True),
    "truck": ClassInfo("truck_bus", 1, True),
    "bus": ClassInfo("truck_bus", 1, True),
    "medium_vehicle": ClassInfo("medium_vehicle", 2, True),
    "van": ClassInfo("medium_vehicle", 2, True),
    "trailer": ClassInfo("medium_vehicle", 2, True),
    "motorcycle": ClassInfo("motorcycle", 3, True),
    "bicycle": ClassInfo("bicycle", 4, False),
    "cyclist": ClassInfo("bicycle", 4, False),
    "pedestrian": ClassInfo("pedestrian", 5, False),
    "animal": ClassInfo("pedestrian", 5, False),
}

NUM_CLASSES = 6


def normalize_class_label(value: str) -> str:
    """Normalize a raw class label by stripping whitespace, lowercasing, and replacing spaces.

    Args:
        value: Raw class label string.

    Returns:
        Normalized snake-case class label.
    """
    return str(value).strip().lower().replace(" ", "_")


CLASS_ID_TO_INFO: dict[int, ClassInfo] = {
    0: RAW_TO_CANONICAL["car"],
    1: RAW_TO_CANONICAL["truck_bus"],
    2: RAW_TO_CANONICAL["medium_vehicle"],
    3: RAW_TO_CANONICAL["motorcycle"],
    4: RAW_TO_CANONICAL["bicycle"],
    5: RAW_TO_CANONICAL["pedestrian"],
}


def resolve_class_info(raw_name: str) -> ClassInfo:
    """Look up canonical taxonomy metadata for a raw class label.

    Args:
        raw_name: Raw class label from dataset metadata.

    Returns:
        Matching ClassInfo record.
    """
    normalized = normalize_class_label(raw_name)
    try:
        return RAW_TO_CANONICAL[normalized]
    except KeyError as exc:
        raise ValueError(f"Unknown raw class label: {raw_name}") from exc


def canonical_class_name(raw: str) -> str:
    """Map a raw class label to its canonical taxonomy name.

    Args:
        raw: Raw class label string.

    Returns:
        Canonical class name string.
    """
    return resolve_class_info(raw).canonical_name


def collapsed_class_id(raw: str) -> int:
    """Map a raw class label to its collapsed integer class ID.

    Args:
        raw: Raw class label string.

    Returns:
        Integer class ID in the 6-class taxonomy.
    """
    return resolve_class_info(raw).class_id


def resolve_class_id_info(class_id: int) -> ClassInfo:
    """Look up canonical taxonomy metadata for an integer class ID.

    Args:
        class_id: Collapsed integer class ID.

    Returns:
        Matching ClassInfo record.
    """
    try:
        return CLASS_ID_TO_INFO[int(class_id)]
    except KeyError as exc:
        raise ValueError(f"Unknown class id: {class_id}") from exc


def is_motorised_raw(raw: str) -> bool:
    """Check whether a raw class label corresponds to a motorised vehicle.

    Args:
        raw: Raw class label string.

    Returns:
        True if the class is motorised, False otherwise.
    """
    return resolve_class_info(raw).motorised


def is_motorised_class_id(class_id: int) -> bool:
    """Check whether a collapsed class ID corresponds to a motorised vehicle.

    Args:
        class_id: Collapsed integer class ID.

    Returns:
        True if the class is motorised, False otherwise.
    """
    return resolve_class_id_info(class_id).motorised


def default_ego_canonical_classes() -> set[str]:
    """Return the default set of canonical class names eligible as ego agents.

    Returns:
        Set of motorised canonical class names.
    """
    return {"car", "truck_bus", "medium_vehicle", "motorcycle"}


def all_canonical_class_names() -> set[str]:
    """Return all canonical class names defined in the taxonomy.

    Returns:
        Set of all canonical class name strings.
    """
    return {info.canonical_name for info in RAW_TO_CANONICAL.values()}


def validate_class_coverage(raw_names: Iterable[str]) -> list[str]:
    """Find normalized raw class labels not present in the canonical taxonomy.

    Args:
        raw_names: Iterable of raw class label strings to validate.

    Returns:
        Sorted list of unrecognized normalized class labels.
    """
    missing = {
        normalize_class_label(raw_name)
        for raw_name in raw_names
        if normalize_class_label(raw_name) not in RAW_TO_CANONICAL
    }
    return sorted(missing)
