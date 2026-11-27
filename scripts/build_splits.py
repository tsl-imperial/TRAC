# TRAC: Module for build splits (scripts/build_splits.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_scene(path: Path) -> dict[str, Any]:
    """Load a scene index JSON file from disk.

    Args:
        path: Path to the scene JSON file.

    Returns:
        Parsed JSON payload dictionary.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def build_splits(scene_index_dir: Path, output_dir: Path, *, seed: int = 7) -> dict[str, Any]:
    """Create stratified deterministic train/val/test scene split files.

    Args:
        scene_index_dir: Directory containing scene index JSON files.
        output_dir: Destination directory for ``train.json``, ``val.json``,
            ``test.json``, and ``metadata.json``.
        seed: Random seed controlling per-class shuffling.

    Returns:
        Split metadata summary dictionary written to ``metadata.json``.
    """
    paths = sorted(scene_index_dir.glob("*/*.json")) if any(p.is_dir() for p in scene_index_dir.iterdir()) else sorted(scene_index_dir.glob("*.json"))
    by_class: dict[int, list[str]] = defaultdict(list)
    digest = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        digest.update(path.relative_to(scene_index_dir).as_posix().encode("utf-8"))
        digest.update(raw)
        payload = json.loads(raw.decode("utf-8"))
        by_class[int(payload["ego_class_id"])].append(str(payload["scene_id"]))

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for class_id in sorted(by_class):
        ids = sorted(by_class[class_id])
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        splits["train"].extend(ids[:n_train])
        splits["val"].extend(ids[n_train:n_train + n_val])
        splits["test"].extend(ids[n_train + n_val:])

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        ids = sorted(ids)
        (output_dir / f"{name}.json").write_text(json.dumps({"split": name, "scene_ids": ids}, indent=2), encoding="utf-8")
        splits[name] = ids
    metadata = {
        "seed": seed,
        "total": sum(len(v) for v in splits.values()),
        "counts": {k: len(v) for k, v in splits.items()},
        "per_class_counts": {str(k): len(v) for k, v in sorted(by_class.items())},
        "stratify_by": "ego_class_id",
        "source_scene_index_dir": str(scene_index_dir),
        "scene_index_sha256": digest.hexdigest(),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    """Parse CLI arguments, build scene splits, and print the metadata JSON."""
    parser = argparse.ArgumentParser(description="Build deterministic train/val/test scene sidecar splits")
    parser.add_argument("--scene-index-dir", default="artifacts/scene_index")
    parser.add_argument("--output-dir", default="artifacts/splits")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    metadata = build_splits(Path(args.scene_index_dir), Path(args.output_dir), seed=args.seed)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
