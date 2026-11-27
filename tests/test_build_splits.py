# TRAC: Unit tests for build splits.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_splits import build_splits


def _scene(path: Path, scene_id: str, cls: int) -> None:
    """Write a minimal v2 scene JSON stub for split-building tests.

    Args:
        path: Output path for the scene JSON file.
        scene_id: Unique scene identifier string.
        cls: Integer ego vehicle class ID.
    """
    path.write_text(json.dumps({"schema_version": 2, "scene_id": scene_id, "ego_class_id": cls}), encoding="utf-8")


def test_build_splits_is_deterministic_and_complete(tmp_path: Path) -> None:
    """build_splits deterministically partitions every scene across train, val, and test."""
    src = tmp_path / "scene_index" / "round"
    src.mkdir(parents=True)
    for idx in range(20):
        _scene(src / f"s{idx}.json", f"s{idx}", idx % 2)
    out = tmp_path / "splits"
    meta1 = build_splits(tmp_path / "scene_index", out, seed=7)
    first = (out / "train.json").read_text()
    meta2 = build_splits(tmp_path / "scene_index", out, seed=7)
    assert meta1 == meta2
    assert (out / "train.json").read_text() == first
    assert meta1["total"] == 20
    ids = []
    for split in ["train", "val", "test"]:
        ids.extend(json.loads((out / f"{split}.json").read_text())["scene_ids"])
    assert set(ids) == {f"s{i}" for i in range(20)}
