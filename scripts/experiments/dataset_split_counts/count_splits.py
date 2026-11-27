# TRAC: Per-dataset per-split entry-to-exit sequence counts for the paper's dataset table.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Per-dataset per-split entry-to-exit sequence counts for the paper's dataset table.

Counts scenes exactly as `EntryExitDataset` does at load time: read the scene index,
keep only the scene ids named by the split file, then drop scenes whose ego duration
exceeds the 60 s reconstruction-horizon cap. See
`src/trac/data/entry_exit_dataset.py` `_apply_split_filter` then
`_apply_horizon_cap`, in that order.

The stationary and loitering filters do NOT run here, and do not need to: they are
preprocessing-stage filters and the scene index on disk is already their output. A
scene sidecar exists only for an ego that survived them, so counting sidecars counts
the post-filter population.

The cap predicate mirrors the dataset byte for byte: duration is `ego_seq_length /
frame_rate`, and a scene is kept when that is `<= 60.0`. It is NOT the difference of
the absolute entry and exit timestamps, which is one frame shorter and would keep a
handful of scenes the loader drops.

Also verifies the split manifest against the scene index it was built from, since
`artifacts/splits/metadata.json` records a `scene_index_sha256` and `build_splits.py`
recomputes it from the same walk.

Writes artifacts/analysis/dataset_split_counts/split_counts.json and .txt.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

WS = Path(__file__).resolve().parents[3]
SCENE_INDEX = WS / "artifacts" / "scene_index"
SPLITS = WS / "artifacts" / "splits"
OUT = WS / "artifacts" / "analysis" / "dataset_split_counts"

HORIZON_S = 60.0
DATASETS = ("ind", "round")
SPLIT_NAMES = ("train", "val", "test")
LABEL = {"ind": "inD", "round": "rounD"}


def scene_paths() -> list[Path]:
    """List sorted scene-index JSON files matching ``build_splits.py``.

    Returns:
        Sorted list of ``*/*.json`` paths under ``SCENE_INDEX``.
    """
    return sorted(SCENE_INDEX.glob("*/*.json"))


def load_index() -> tuple[dict[str, dict], str, list[str]]:
    """Load scene-index metadata, compute its SHA-256 digest, and list non-scene files.

    The digest reproduces `build_splits.py`: relative posix path then raw bytes, in
    sorted order. Files without a `scene_id` (e.g. `prior_audit.json`) are reported
    separately rather than silently skipped, because whether they were present when
    the splits were built changes the digest.

    Returns:
        Tuple ``(scenes, sha256_hex, non_scene_files)`` containing the scene metadata
        mapping, the hex digest over the walk, and relative paths lacking ``scene_id``.
    """
    digest = hashlib.sha256()
    scenes: dict[str, dict] = {}
    non_scene: list[str] = []
    for path in scene_paths():
        raw = path.read_bytes()
        digest.update(path.relative_to(SCENE_INDEX).as_posix().encode("utf-8"))
        digest.update(raw)
        payload = json.loads(raw.decode("utf-8"))
        scene_id = payload.get("scene_id")
        if scene_id is None:
            non_scene.append(path.relative_to(SCENE_INDEX).as_posix())
            continue
        scenes[str(scene_id)] = {
            "dataset_name": payload["dataset_name"],
            "ego_seq_length": payload["ego_seq_length"],
            "frame_rate": payload["frame_rate"],
        }
    return scenes, digest.hexdigest(), non_scene


def within_cap(scene: dict) -> bool:
    """Evaluate the dataset loader's 60-second horizon-cap predicate on a scene record.

    Args:
        scene: Scene metadata dictionary with ``ego_seq_length`` and ``frame_rate``.

    Returns:
        ``True`` if the scene duration is within ``HORIZON_S`` (or frame rate is non-positive).
    """
    frame_rate = float(scene["frame_rate"])
    if frame_rate <= 0.0:
        return True
    return (float(scene["ego_seq_length"]) / frame_rate) <= HORIZON_S


def main() -> None:
    """Count per-dataset per-split sequences, verify the split manifest, and write outputs."""
    scenes, sha, non_scene = load_index()
    meta = json.loads((SPLITS / "metadata.json").read_text())

    pre = Counter()          # (dataset, split) before the cap
    post = Counter()         # after the cap
    dropped_ids: dict[str, list[str]] = {}
    dangling: dict[str, list[str]] = {}   # split ids with no sidecar on disk

    for split in SPLIT_NAMES:
        payload = json.loads((SPLITS / f"{split}.json").read_text())
        ids = payload["scene_ids"] if isinstance(payload, dict) else payload
        for scene_id in ids:
            scene = scenes.get(str(scene_id))
            if scene is None:
                dangling.setdefault(split, []).append(str(scene_id))
                continue
            ds = scene["dataset_name"]
            pre[(ds, split)] += 1
            if within_cap(scene):
                post[(ds, split)] += 1
            else:
                dropped_ids.setdefault(split, []).append(str(scene_id))

    orphans = sorted(set(scenes) - {
        str(s) for split in SPLIT_NAMES
        for s in (lambda p: p["scene_ids"] if isinstance(p, dict) else p)(
            json.loads((SPLITS / f"{split}.json").read_text()))
    })

    payload = {
        "horizon_cap_s": HORIZON_S,
        "scene_index_dir": str(SCENE_INDEX.relative_to(WS)),
        "splits_dir": str(SPLITS.relative_to(WS)),
        "n_scene_sidecars_on_disk": len(scenes),
        "non_scene_files_in_index": non_scene,
        "manifest_scene_index_sha256": meta.get("scene_index_sha256"),
        "recomputed_scene_index_sha256": sha,
        "sha_matches": meta.get("scene_index_sha256") == sha,
        "manifest_counts_precap": meta.get("counts"),
        "manifest_total_precap": meta.get("total"),
        "split_ids_with_no_sidecar": {k: len(v) for k, v in dangling.items()},
        "sidecars_in_no_split": len(orphans),
        "precap": {f"{d}/{s}": pre[(d, s)] for d in DATASETS for s in SPLIT_NAMES},
        "postcap": {f"{d}/{s}": post[(d, s)] for d in DATASETS for s in SPLIT_NAMES},
        "precap_totals": {d: sum(pre[(d, s)] for s in SPLIT_NAMES) for d in DATASETS},
        "postcap_totals": {d: sum(post[(d, s)] for s in SPLIT_NAMES) for d in DATASETS},
        "postcap_split_totals": {s: sum(post[(d, s)] for d in DATASETS) for s in SPLIT_NAMES},
        "precap_grand_total": sum(pre.values()),
        "postcap_grand_total": sum(post.values()),
        "n_dropped_by_cap": {k: len(v) for k, v in dropped_ids.items()},
        "dropped_by_cap_ids": dropped_ids,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split_counts.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "Entry-to-exit sequence counts, per dataset per split",
        "",
        f"Scene index : {payload['scene_index_dir']}  ({len(scenes)} scene sidecars)",
        f"Splits      : {payload['splits_dir']}/{{train,val,test}}.json",
        f"Cap         : ego_seq_length / frame_rate <= {HORIZON_S:.0f} s, applied at load",
        "",
        "Stationary and loitering filters are already baked into the scene index: a",
        "sidecar exists only for an ego that survived them.",
        "",
        f"{'':<10}{'train':>10}{'val':>10}{'test':>10}{'total':>10}",
        "-" * 50,
    ]
    for d in DATASETS:
        row = "".join(f"{post[(d, s)]:>10d}" for s in SPLIT_NAMES)
        lines.append(f"{LABEL[d]:<10}{row}{payload['postcap_totals'][d]:>10d}")
    tot = "".join(f"{payload['postcap_split_totals'][s]:>10d}" for s in SPLIT_NAMES)
    lines += ["-" * 50, f"{'total':<10}{tot}{payload['postcap_grand_total']:>10d}", ""]

    lines += ["Before the cap, same table:", ""]
    for d in DATASETS:
        row = "".join(f"{pre[(d, s)]:>10d}" for s in SPLIT_NAMES)
        lines.append(f"{LABEL[d]:<10}{row}{payload['precap_totals'][d]:>10d}")
    lines += ["", f"dropped by the cap: {payload['n_dropped_by_cap']} "
                  f"(total {payload['precap_grand_total'] - payload['postcap_grand_total']})"]

    text = "\n".join(lines) + "\n"
    (OUT / "split_counts.txt").write_text(text)
    print(text)
    print(json.dumps({k: payload[k] for k in (
        "sha_matches", "manifest_total_precap", "precap_grand_total",
        "split_ids_with_no_sidecar", "sidecars_in_no_split",
        "non_scene_files_in_index")}, indent=2))


if __name__ == "__main__":
    main()
