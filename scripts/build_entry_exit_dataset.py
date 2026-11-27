# TRAC: Module for build entry exit dataset (scripts/build_entry_exit_dataset.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import importlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trac.data.ind_round_reader import read_recording
from trac.data.preprocess_ind_round import DEFAULT_DT, load_track_rows_csv
from trac.priors.lanelet_bezier_prior import LaneletBezierPriorGenerator
from trac.priors.lanelet_graph import LaneletGraphData

DEFAULT_DATASET_AUDIT_MD = Path("docs/dataset_audit.md")
DATASET_DISPLAY_NAMES = {"ind": "inD", "round": "rounD"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building entry/exit dataset artifacts.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(
        description="Build two-layer entry/exit dataset artifacts (track store + scene index + optional context priors)"
    )
    parser.add_argument(
        "input_path",
        type=str,
        help="Either a raw tracks CSV or a data directory containing *_tracks*.csv files",
    )
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Artifact root used to derive default track-store / scene-index / context-prior directories",
    )
    parser.add_argument("--track-store-dir", default=None)
    parser.add_argument("--scene-index-dir", default=None)
    parser.add_argument("--context-prior-dir", default=None)
    parser.add_argument(
        "--context-prior-mode",
        choices=("sidecar", "lazy_regen"),
        default="sidecar",
    )
    parser.add_argument(
        "--recording-idx",
        default=None,
        help="Recording index when input_path is a dataset data directory",
    )
    parser.add_argument(
        "--maps-dir",
        default=None,
        help="Lanelet OSM directory when reading three-file inD/rounD recordings",
    )
    parser.add_argument(
        "--graph-dir",
        default=None,
        help="Directory containing processed map JSON files",
    )
    parser.add_argument(
        "--lanelet-graph-json",
        action="append",
        default=[],
        help="Additional graph JSON files to register",
    )
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--trim-seconds", type=float, default=1.0)
    parser.add_argument("--drop-stationary-pos", type=float, default=0.5)
    parser.add_argument("--drop-stationary-speed", type=float, default=0.2)
    parser.add_argument(
        "--ego-class",
        action="append",
        dest="ego_class_filter",
        default=None,
        help="Override default motorised ego canonical classes",
    )
    parser.add_argument(
        "--context-class",
        action="append",
        dest="context_class_filter",
        default=None,
        help="Restrict allowed canonical context classes",
    )
    parser.add_argument(
        "--allow-legacy-single-csv",
        action="store_true",
        help="Fall back to legacy single-CSV ingest when three-file recording ingest fails",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path for the emitted build summary JSON",
    )
    return parser.parse_args()


def main() -> None:
    """Build dataset artifacts from CLI arguments and emit the build summary JSON."""
    args = parse_args()
    summary = build_dataset_artifacts(args)

    summary_json = args.summary_json
    if summary_json:
        output_path = Path(summary_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))


def build_dataset_artifacts(args: argparse.Namespace) -> dict[str, Any]:
    """Run two-layer preprocessing for a recording or tracks CSV and return a summary.

    Args:
        args: Parsed CLI namespace containing input, map, and output options.

    Returns:
        Summary dictionary describing generated artifact directories and statistics.
    """
    generator = LaneletBezierPriorGenerator()
    for graph in load_registered_graphs(
        graph_dir=args.graph_dir,
        explicit_graphs=args.lanelet_graph_json,
    ):
        generator.register_graph(graph)

    input_path = Path(args.input_path)
    rows = build_rows(
        input_path=input_path,
        dataset_name=args.dataset_name,
        recording_idx=args.recording_idx,
        maps_dir=args.maps_dir,
        dt=float(args.dt),
        allow_legacy_single_csv=bool(args.allow_legacy_single_csv),
    )
    paths = resolve_output_dirs(
        dataset_name=args.dataset_name,
        artifacts_dir=args.artifacts_dir,
        track_store_dir=args.track_store_dir,
        scene_index_dir=args.scene_index_dir,
        context_prior_dir=args.context_prior_dir,
    )

    result = run_two_layer_build(
        rows,
        dataset_name=args.dataset_name,
        prior_generator=generator,
        track_store_dir=paths["track_store_dir"],
        scene_index_dir=paths["scene_index_dir"],
        context_prior_dir=paths["context_prior_dir"],
        context_prior_mode=args.context_prior_mode,
        dt=float(args.dt),
        trim_seconds=float(args.trim_seconds),
        drop_stationary_pos=float(args.drop_stationary_pos),
        drop_stationary_speed=float(args.drop_stationary_speed),
        ego_class_filter=_normalized_optional_set(args.ego_class_filter),
        allowed_context_class_names=_normalized_optional_set(args.context_class_filter),
    )
    mode = "two_layer"

    summary = {
        "mode": mode,
        "dataset_name": args.dataset_name,
        "input_path": str(input_path),
        "recording_idx": None if args.recording_idx is None else str(args.recording_idx),
        "track_store_dir": str(paths["track_store_dir"]),
        "scene_index_dir": str(paths["scene_index_dir"]),
        "context_prior_dir": str(paths["context_prior_dir"]),
        "context_prior_mode": args.context_prior_mode,
        "build_summary_path": str(default_build_summary_path(paths["track_store_dir"])),
    }
    if isinstance(result, dict):
        summary.update(result)
    elif result is not None:
        summary["result"] = result
    return summary


def build_rows(
    *,
    input_path: Path,
    dataset_name: str,
    recording_idx: str | None,
    maps_dir: str | None,
    dt: float,
    allow_legacy_single_csv: bool = False,
) -> list[Any]:
    """Load raw track rows from a recording directory or tracks CSV file.

    Args:
        input_path: Path to a dataset directory or a single tracks CSV file.
        dataset_name: Dataset identifier (e.g. ``"ind"`` or ``"round"``).
        recording_idx: Optional recording index string.
        maps_dir: Optional directory containing lanelet OSM files.
        dt: Sampling timestep in seconds for legacy single-CSV loading.
        allow_legacy_single_csv: Whether to fall back to single-CSV ingest on error.

    Returns:
        List of parsed track row objects.
    """
    if input_path.is_dir():
        if recording_idx is None:
            raise ValueError("--recording-idx is required when input_path is a data directory")
        inferred_maps_dir = Path(maps_dir) if maps_dir else input_path.parent / "maps" / "lanelets"
        return read_recording(
            dataset_name=dataset_name,
            recording_idx=recording_idx,
            data_dir=input_path,
            maps_dir=inferred_maps_dir,
        ).rows

    if input_path.name.endswith("_tracks.csv"):
        recording_id = recording_idx or infer_recording_id_from_tracks_filename(input_path.name)
        inferred_maps_dir = Path(maps_dir) if maps_dir else input_path.parent.parent / "maps" / "lanelets"
        if not allow_legacy_single_csv:
            return read_recording(
                dataset_name=dataset_name,
                recording_idx=recording_id,
                data_dir=input_path.parent,
                maps_dir=inferred_maps_dir,
            ).rows
        try:
            return read_recording(
                dataset_name=dataset_name,
                recording_idx=recording_id,
                data_dir=input_path.parent,
                maps_dir=inferred_maps_dir,
            ).rows
        except Exception as exc:
            warnings.warn(
                f"Falling back to legacy single-CSV ingest for {input_path}: {exc}",
                stacklevel=2,
            )
    return load_track_rows_csv(input_path, dataset_name=dataset_name, dt=dt)


def resolve_output_dirs(
    *,
    dataset_name: str,
    artifacts_dir: str | Path,
    track_store_dir: str | Path | None,
    scene_index_dir: str | Path | None,
    context_prior_dir: str | Path | None,
) -> dict[str, Path]:
    """Resolve output directories for track store, scene index, and context priors.

    Args:
        dataset_name: Dataset identifier used as subdirectory segment.
        artifacts_dir: Root artifacts directory.
        track_store_dir: Optional explicit track-store directory override.
        scene_index_dir: Optional explicit scene-index directory override.
        context_prior_dir: Optional explicit context-prior directory override.

    Returns:
        Dictionary mapping directory role keys to resolved ``Path`` objects.
    """
    artifacts_root = Path(artifacts_dir)
    dataset_segment = dataset_name.strip().lower()
    resolved_track_store_dir = Path(track_store_dir) if track_store_dir else artifacts_root / "track_store" / dataset_segment
    resolved_scene_index_dir = Path(scene_index_dir) if scene_index_dir else artifacts_root / "scene_index" / dataset_segment
    resolved_context_prior_dir = Path(context_prior_dir) if context_prior_dir else artifacts_root / "context_priors"
    return {
        "artifacts_dir": artifacts_root,
        "track_store_dir": resolved_track_store_dir,
        "scene_index_dir": resolved_scene_index_dir,
        "context_prior_dir": resolved_context_prior_dir,
    }


def default_build_summary_path(track_store_dir: str | Path) -> Path:
    """Derive the default ``build_summary.json`` path from the track-store directory.

    Args:
        track_store_dir: Directory containing per-recording track store files.

    Returns:
        Path to ``build_summary.json`` in the parent of ``track_store_dir``.
    """
    return Path(track_store_dir).parent / "build_summary.json"


def run_two_layer_build(
    rows: Any,
    *,
    dataset_name: str,
    prior_generator: LaneletBezierPriorGenerator,
    track_store_dir: Path,
    scene_index_dir: Path,
    context_prior_dir: Path,
    context_prior_mode: str,
    dt: float,
    trim_seconds: float,
    drop_stationary_pos: float,
    drop_stationary_speed: float,
    ego_class_filter: set[str] | None,
    allowed_context_class_names: set[str] | None,
) -> Any:
    """Invoke ``preprocess_to_two_layer_store`` with the configured preprocessing arguments.

    Args:
        rows: Loaded track row records.
        dataset_name: Dataset identifier.
        prior_generator: Map-aware prior generator with registered lanelet graphs.
        track_store_dir: Destination directory for track store artifacts.
        scene_index_dir: Destination directory for scene index JSON files.
        context_prior_dir: Destination directory for context prior sidecars.
        context_prior_mode: Context prior storage mode (``"sidecar"`` or ``"lazy_regen"``).
        dt: Sampling interval in seconds.
        trim_seconds: Duration in seconds trimmed from trajectory boundaries.
        drop_stationary_pos: Minimum displacement threshold for stationary filtering.
        drop_stationary_speed: Minimum peak speed threshold for stationary filtering.
        ego_class_filter: Optional set of allowed canonical ego class names.
        allowed_context_class_names: Optional set of allowed canonical context class names.

    Returns:
        Result dictionary or object returned by ``preprocess_to_two_layer_store``.
    """
    preprocess_module = importlib.import_module("trac.data.preprocess_ind_round")
    preprocess_to_two_layer_store = getattr(preprocess_module, "preprocess_to_two_layer_store", None)
    if preprocess_to_two_layer_store is None:
        raise RuntimeError(
            "Default two-layer storage build is unavailable: expected "
            "trac.data.preprocess_ind_round.preprocess_to_two_layer_store()."
        )
    return preprocess_to_two_layer_store(
        rows,
        dataset_name=dataset_name,
        prior_generator=prior_generator,
        track_store_dir=track_store_dir,
        scene_index_dir=scene_index_dir,
        context_prior_dir=context_prior_dir,
        context_prior_mode=context_prior_mode,
        dt=dt,
        trim_seconds=trim_seconds,
        drop_stationary_pos=drop_stationary_pos,
        drop_stationary_speed=drop_stationary_speed,
        ego_class_filter=ego_class_filter,
        allowed_context_class_names=allowed_context_class_names,
    )


def load_registered_graphs(*, graph_dir: str | None, explicit_graphs: list[str]) -> list[LaneletGraphData]:
    """Load lanelet graph JSON files from a directory and explicit path list.

    Args:
        graph_dir: Optional directory containing ``*.json`` lanelet graph files.
        explicit_graphs: Additional explicit lanelet graph JSON file paths.

    Returns:
        List of loaded ``LaneletGraphData`` objects.
    """
    graphs: list[LaneletGraphData] = []
    if graph_dir:
        for path in sorted(Path(graph_dir).glob("*.json")):
            graphs.append(LaneletGraphData.load_json(path))
    for graph_path in explicit_graphs:
        graphs.append(LaneletGraphData.load_json(graph_path))
    return graphs


def infer_recording_id_from_tracks_filename(filename: str) -> str:
    """Extract the numeric recording ID string from a ``*_tracks.csv`` filename.

    Args:
        filename: Basename of the tracks CSV file.

    Returns:
        Normalized integer recording ID as a string.
    """
    stem = filename.removesuffix("_tracks.csv")
    if stem.startswith("recording_"):
        stem = stem[len("recording_") :]
    return str(int(stem))


def _normalized_optional_set(values: list[str] | None) -> set[str] | None:
    """Strip whitespace from an optional list of strings and return a set.

    Args:
        values: Optional list of raw string values.

    Returns:
        Set of non-empty stripped strings, or ``None`` if ``values`` is empty/None.
    """
    if not values:
        return None
    return {value.strip() for value in values if value.strip()}


if __name__ == "__main__":
    main()


def update_dataset_audit_markdown(
    summary: dict[str, Any],
    *,
    dataset_name: str,
    output_path: Path,
) -> Path:
    """Update or append a generated dataset summary block in the audit Markdown file.

    Args:
        summary: Build summary dictionary produced by dataset preprocessing.
        dataset_name: Dataset identifier whose generated block should be updated.
        output_path: Path to the Markdown audit file.

    Returns:
        Path to the written Markdown file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = output_path.read_text(encoding="utf-8") if output_path.exists() else _default_dataset_audit_document()
    display_name = _dataset_display_name(dataset_name)
    replacement = _render_dataset_audit_block(summary, dataset_name=dataset_name, display_name=display_name)
    updated = _replace_or_append_dataset_block(existing, dataset_name=dataset_name, replacement=replacement)
    output_path.write_text(updated, encoding="utf-8")
    return output_path


def _dataset_display_name(dataset_name: str) -> str:
    """Map a dataset key to its canonical display name.

    Args:
        dataset_name: Raw dataset name string.

    Returns:
        Display name (e.g. ``"inD"`` or ``"rounD"``), or ``dataset_name`` if unknown.
    """
    return DATASET_DISPLAY_NAMES.get(dataset_name.strip().lower(), dataset_name)


def _render_dataset_audit_block(
    summary: dict[str, Any],
    *,
    dataset_name: str,
    display_name: str,
) -> str:
    """Render the Markdown summary block delimited by generated markers for a dataset.

    Args:
        summary: Build summary dictionary containing counts and ranges.
        dataset_name: Canonical lowercase dataset key for HTML markers.
        display_name: Human-readable dataset heading.

    Returns:
        Rendered Markdown block string.
    """
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    maps_covered = ", ".join(sorted(summary.get("location_id_counts", {}).keys())) or "(none)"
    duration = summary.get("duration_seconds", {})
    context = summary.get("context_count", {})
    return "\n".join(
        [
            f"<!-- GENERATED:{dataset_name}:START -->",
            f"### {display_name}",
            "",
            f"- Last generated summary: {generated_at}",
            f"- Retained ego samples: {summary.get('records', 0)}",
            f"- Retained canonical ego class counts: {json.dumps(summary.get('ego_class_counts', {}), sort_keys=True)}",
            f"- Retained raw ego class counts: {json.dumps(summary.get('ego_raw_class_counts', {}), sort_keys=True)}",
            f"- Duration range (s): min={duration.get('min', 0.0)}, median={duration.get('median', 0.0)}, max={duration.get('max', 0.0)}",
            f"- Context-agent count range: min={context.get('min', 0)}, median={context.get('median', 0)}, max={context.get('max', 0)}",
            f"- Maps covered: {maps_covered}",
            f"- Prior-type counts: {json.dumps(summary.get('prior_type_counts', {}), sort_keys=True)}",
            f"- Human confirmation still required: yes",
            f"<!-- GENERATED:{dataset_name}:END -->",
        ]
    )


def _replace_or_append_dataset_block(existing: str, *, dataset_name: str, replacement: str) -> str:
    """Replace an existing generated dataset block or append it if markers are absent.

    Args:
        existing: Existing Markdown document contents.
        dataset_name: Dataset key identifying the start/end HTML comment markers.
        replacement: Rendered Markdown block to insert.

    Returns:
        Updated Markdown document text.
    """
    start_marker = f"<!-- GENERATED:{dataset_name}:START -->"
    end_marker = f"<!-- GENERATED:{dataset_name}:END -->"
    if start_marker in existing and end_marker in existing:
        start = existing.index(start_marker)
        end = existing.index(end_marker) + len(end_marker)
        return f"{existing[:start].rstrip()}\n{replacement}\n{existing[end:].lstrip()}"
    existing = existing.rstrip()
    return f"{existing}\n\n{replacement}\n"


def _default_dataset_audit_document() -> str:
    """Return the initial template for ``docs/dataset_audit.md``.

    Returns:
        Default Markdown audit document string with placeholder markers.
    """
    return """# Dataset Audit

This audit file is partially generated by `scripts/build_entry_exit_dataset.py`.
Review the generated summary blocks after real-data runs and keep the manual confirmation notes current.

## Generated summaries

<!-- GENERATED:ind:START -->
### inD

- Last generated summary: pending
- Retained ego samples:
- Retained canonical ego class counts:
- Retained raw ego class counts:
- Duration range (s):
- Context-agent count range:
- Maps covered:
- Prior-type counts:
- Human confirmation still required: yes
<!-- GENERATED:ind:END -->

<!-- GENERATED:round:START -->
### rounD

- Last generated summary: pending
- Retained ego samples:
- Retained canonical ego class counts:
- Retained raw ego class counts:
- Duration range (s):
- Context-agent count range:
- Maps covered:
- Prior-type counts:
- Human confirmation still required: yes
<!-- GENERATED:round:END -->
"""
