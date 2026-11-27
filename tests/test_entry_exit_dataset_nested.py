# TRAC: Regression tests for the recursive scene-index discovery + artifact-root.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Regression tests for the recursive scene-index discovery + artifact-root
auto-resolution that unblock evaluate.py / train.py against `--data-root artifacts/`.

Pre-fix behaviour: ``EntryExitDataset._load_source`` used a non-recursive
``Path.glob("*.json")``, so pointing the loader at the canonical
``artifacts/scene_index`` directory found zero JSONs (the real files live
one level deeper under ``ind/`` and ``round/``). Every ``evaluate.py`` /
``train.py`` run silently hit the ``n_batches == 0`` scaffold path.

These tests pin three invariants:

* ``EntryExitDataset`` walks nested dataset subdirectories via ``rglob``.
* ``resolve_artifact_root`` recognises the canonical artifact tree and
  yields ``(scene_index, track_store, context_priors)`` sub-paths, while
  passing through unknown layouts unchanged.
* Flat-layout fixtures still work (the rglob change is a superset of glob
  for flat dirs).
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.data.entry_exit_dataset import (  # noqa: E402
    EntryExitDataset,
    resolve_artifact_root,
)
from trac.data.preprocess_ind_round import NormalizedTrackRow  # noqa: E402
from trac.data.scene_record import BoundaryState, SceneIndex  # noqa: E402
from trac.data.track_store import build_track_store, records_from_rows  # noqa: E402


def _make_rows(dataset_name: str, ego_id: str) -> list[NormalizedTrackRow]:
    """Create a 3-frame synthetic ego track for the given dataset and agent ID.

    Args:
        dataset_name: Dataset identifier (e.g., 'ind' or 'round').
        ego_id: Agent identifier string for the ego vehicle.

    Returns:
        List of three NormalizedTrackRow entries.
    """
    base = dict(
        class_name="car", class_id=0, vx=1.0, vy=0.0, heading=0.0,
        map_id="4", scene_key=f"{dataset_name}:{ego_id}", recording_id="rec-1",
        location_id="4", frame_rate=25.0, length=4.2, width=1.8,
        class_name_raw="car", ax=0.0, ay=0.0, kinematics_source="csv",
        dataset_name=dataset_name,
    )
    return [
        NormalizedTrackRow(agent_id=ego_id, timestamp=t, x=10.0 + t * 25, y=5.0, **base)
        for t in (0.0, 0.04, 0.08)
    ]


def _make_scene(dataset_name: str, scene_id: str, ego_track_id: str) -> SceneIndex:
    """Construct a minimal v2 SceneIndex record for nested-layout tests.

    Args:
        dataset_name: Dataset identifier (e.g., 'ind' or 'round').
        scene_id: Unique scene identifier.
        ego_track_id: Track ID corresponding to the ego entry in the track store.

    Returns:
        Populated SceneIndex dataclass instance.
    """
    return SceneIndex(
        scene_id=scene_id,
        dataset_name=dataset_name,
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


def _build_canonical_artifact_tree(root: Path) -> Path:
    """Create a nested ind/round scene_index and track_store tree under root.

    Args:
        root: Temporary directory root in which to build the artifact layout.

    Returns:
        The populated artifact root path.
    """
    # Mirrors the layout produced by `scripts/build_entry_exit_dataset.py`:
    # <root>/scene_index/{ind,round}/<scene_id>.json
    # <root>/track_store/{ind,round}/<recording_id>.h5
    scene_index = root / "scene_index"
    track_store = root / "track_store"
    for dataset_name, ego_id in [("ind", "a"), ("round", "b")]:
        scene_id = f"{dataset_name}-rec-1-{ego_id}"
        ego_track_id = f"rec-1-{ego_id}"
        (scene_index / dataset_name).mkdir(parents=True, exist_ok=True)
        _make_scene(dataset_name, scene_id, ego_track_id).save_json(
            scene_index / dataset_name / f"{scene_id}.json"
        )
        build_track_store(
            track_store / dataset_name / "rec-1.h5",
            records_from_rows(_make_rows(dataset_name, ego_id)),
            dataset_name=dataset_name,
            recording_id="rec-1",
        )
    return root


def test_dataset_walks_nested_dataset_subdirs(tmp_path: Path) -> None:
    """rglob finds scene_index/{ind,round}/*.json; flat glob would miss them."""
    root = _build_canonical_artifact_tree(tmp_path)
    dataset = EntryExitDataset(
        root / "scene_index",
        track_store_dir=root / "track_store",
        load_context=False,
    )
    assert len(dataset) == 2
    scene_ids = sorted(dataset[i]["scene_id"] for i in range(len(dataset)))
    assert scene_ids == ["ind-rec-1-a", "round-rec-1-b"]


def test_artifact_root_convention_resolves_siblings(tmp_path: Path) -> None:
    """Passing the artifact root auto-infers scene_index + track_store + context_priors."""
    root = _build_canonical_artifact_tree(tmp_path)
    (root / "context_priors").mkdir(parents=True, exist_ok=True)

    source, ts, cp = resolve_artifact_root(root)

    assert source == root / "scene_index"
    assert ts == root / "track_store"
    assert cp == root / "context_priors"

    # And the loader actually works when fed those resolutions.
    dataset = EntryExitDataset(source, track_store_dir=ts, load_context=False)
    assert len(dataset) == 2


def test_artifact_root_skips_missing_siblings(tmp_path: Path) -> None:
    """When scene_index/ exists but track_store/ or context_priors/ doesn't, return None for the missing sibling."""
    (tmp_path / "scene_index" / "ind").mkdir(parents=True)

    source, ts, cp = resolve_artifact_root(tmp_path)

    assert source == tmp_path / "scene_index"
    assert ts is None
    assert cp is None


def test_artifact_root_passthrough_for_non_artifact_dir(tmp_path: Path) -> None:
    """A directory that doesn't contain scene_index/ is returned unchanged."""
    (tmp_path / "some_other_layout").mkdir()

    source, ts, cp = resolve_artifact_root(tmp_path)

    assert source == tmp_path
    assert ts is None
    assert cp is None


def test_non_scene_json_siblings_are_ignored(tmp_path: Path) -> None:
    """prior_audit.json and metadata.json sit next to scene-index files in the real
    artifact tree. rglob picks them up, so the loader must skip anything that is
    not a v2 SceneIndex."""
    import json as _json

    root = _build_canonical_artifact_tree(tmp_path)
    (root / "scene_index" / "ind" / "prior_audit.json").write_text(
        _json.dumps({"records": 1, "map_id_counts": {}})
    )
    (root / "scene_index" / "round" / "prior_audit.json").write_text(
        _json.dumps({"records": 1, "map_id_counts": {}})
    )
    (root / "scene_index" / "metadata.json").write_text(_json.dumps({"unrelated": True}))

    dataset = EntryExitDataset(
        root / "scene_index",
        track_store_dir=root / "track_store",
        load_context=False,
    )
    assert len(dataset) == 2  # only the two real scene indexes; audit JSONs skipped


def test_dataset_name_disambiguates_recording_id_cache(tmp_path: Path) -> None:
    """ind and rounD share recording_ids (0, 10..18, ...). The handle cache must
    key by (dataset_name, recording_id) so cross-dataset iteration reads from
    the correct h5 file."""
    scene_index = tmp_path / "scene_index"
    track_store = tmp_path / "track_store"

    from dataclasses import replace

    # Both scenes share recording_id="rec-collision" but live in different datasets.
    for dataset_name, ego_id in [("ind", "a"), ("round", "b")]:
        scene_id = f"{dataset_name}-rec-collision-{ego_id}"
        (scene_index / dataset_name).mkdir(parents=True, exist_ok=True)
        rows = [
            replace(r, recording_id="rec-collision", scene_key=f"{dataset_name}:{ego_id}")
            for r in _make_rows(dataset_name, ego_id)
        ]
        scene = replace(
            _make_scene(dataset_name, scene_id, f"rec-collision-{ego_id}"),
            recording_id="rec-collision",
        )
        scene.save_json(scene_index / dataset_name / f"{scene_id}.json")
        build_track_store(
            track_store / dataset_name / "rec-collision.h5",
            records_from_rows(rows),
            dataset_name=dataset_name,
            recording_id="rec-collision",
        )

    dataset = EntryExitDataset(scene_index, track_store_dir=track_store, load_context=False)
    assert len(dataset) == 2
    # Iterating must not raise: if the cache keyed by recording_id alone, the
    # second scene would read from the first scene's h5 (wrong dataset) and the
    # ego_track_id lookup would KeyError.
    for i in range(len(dataset)):
        sample = dataset[i]
        assert sample["dataset_name"] in {"ind", "round"}


def test_ego_slice_length_matches_cached_seq_length_under_fp_boundary_noise(tmp_path: Path) -> None:
    """The scene stores entry/exit timestamps as float64; the track store stores
    them as float32. The boundary sample's float32 value can land just below the
    scene's float64 start_abs, making a naive searchsorted skip it.

    Regression target: pre-fix `_slice_track_arrays` returned ego_positions with
    shape (seq_length - 1, 2) for ~70% of real scenes, which the collate function
    then rejected with `RuntimeError: expanded size (N) must match (N+1)`.
    """
    from trac.data.entry_exit_dataset import (
        EntryExitDataset, _slice_track_arrays,
    )
    import numpy as np

    # Build a tiny track whose 25 Hz timestamps include FP noise so the float32
    # representation of the entry sample falls just below the float64 start_abs.
    scene_dir = tmp_path / "scene_index"
    track_store_dir = tmp_path / "track_store"
    scene_dir.mkdir()

    # Use a timestamp that round-trips imperfectly through float32: 305.28 is the
    # canonical real-world case (ind-0-111). Float32(305.28) ~ 305.27999...
    seq_length = 161  # matches the ind-0-111 trace exactly
    start_abs_f64 = 305.28 + 3e-15  # 305.28000000000003 as the scene's stored value
    rows = []
    for i in range(seq_length + 1):  # extra padding sample so start_idx might land at index 1
        ts = start_abs_f64 - 0.04 + i * 0.04  # one sample before start_abs, then the seq
        rows.append(NormalizedTrackRow(
            agent_id="ego", timestamp=ts, x=float(i), y=0.0,
            class_name="car", class_id=0, vx=1.0, vy=0.0, heading=0.0,
            map_id="4", scene_key="ind:ego", recording_id="rec",
            location_id="4", frame_rate=25.0, length=4.2, width=1.8,
            class_name_raw="car", ax=0.0, ay=0.0, kinematics_source="csv",
            dataset_name="ind",
        ))
    build_track_store(
        track_store_dir / "rec.h5",
        records_from_rows(rows),
        dataset_name="ind",
        recording_id="rec",
    )

    end_abs_f64 = start_abs_f64 + (seq_length - 1) * 0.04
    scene = SceneIndex(
        scene_id="ind-rec-ego", dataset_name="ind", recording_id="rec",
        location_id="4", map_id="4", frame_rate=25.0,
        ego_track_id="rec-ego", ego_class_id=0,
        ego_class_name="car", ego_class_name_raw="car",
        ego_seq_length=seq_length,
        ego_entry_state=BoundaryState(0.0, 0.0, 1.0, 0.0, 0.0),
        ego_exit_state=BoundaryState(float(seq_length - 1), 0.0, 1.0, 0.0, (seq_length - 1) * 0.04),
        ego_entry_timestamp_abs=start_abs_f64,
        ego_exit_timestamp_abs=end_abs_f64,
        ego_origin_xy_abs=[0.0, 0.0],
        ego_static_features=[4.2, 1.8, 0.0],
        ego_prior_xy=[[float(i), 0.0] for i in range(seq_length)],
        ego_prior_type="linear",
        context_track_ids=[], context_t_entry_ego_relative=[], context_metadata=[],
        lanelet_metadata={},
    )
    scene.save_json(scene_dir / "ind-rec-ego.json")

    dataset = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, load_context=False)
    sample = dataset[0]

    # The exact shape match is what the collate function depends on.
    assert sample["ego_positions_xy"].shape[0] == seq_length, (
        f"ego_positions_xy length {sample['ego_positions_xy'].shape[0]} must match "
        f"cached seq_length {seq_length}"
    )
    assert sample["ego_prior_xy"].shape[0] == seq_length
    assert sample["ego_mask"].shape[0] == seq_length


def test_flat_layout_still_loads(tmp_path: Path) -> None:
    """Existing flat-fixture path (scene_index/*.json, track_store/*.h5) still works."""
    scene_dir = tmp_path / "scene_index"
    scene_dir.mkdir()
    track_store_dir = tmp_path / "track_store"
    _make_scene("ind", "ind-rec-1-a", "rec-1-a").save_json(scene_dir / "ind-rec-1-a.json")
    build_track_store(
        track_store_dir / "rec-1.h5",
        records_from_rows(_make_rows("ind", "a")),
        dataset_name="ind",
        recording_id="rec-1",
    )
    dataset = EntryExitDataset(scene_dir, track_store_dir=track_store_dir, load_context=False)
    assert len(dataset) == 1
    assert dataset[0]["scene_id"] == "ind-rec-1-a"
