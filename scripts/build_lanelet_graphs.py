# TRAC: Module for build lanelet graphs (scripts/build_lanelet_graphs.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from trac.priors.lanelet_graph import load_osm_to_lanelet_graph_data


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for building lanelet graphs.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Build JSON lanelet graphs from OSM maps and recording metadata")
    parser.add_argument("data_dir", type=str, help="Directory containing *_recordingMeta.csv files")
    parser.add_argument("maps_dir", type=str, help="Directory containing location*.osm files")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-dir", default="data/processed_maps")
    parser.add_argument("--prefer-construction", choices=["auto", "always", "never"], default="auto")
    return parser.parse_args()


def main() -> None:
    """Build and save JSON lanelet graphs for each location in the dataset."""
    args = parse_args()
    metadata_by_location = collect_location_metadata(Path(args.data_dir))
    output_root = Path(args.output_dir) / args.dataset_name
    output_root.mkdir(parents=True, exist_ok=True)

    for location_id, rows in sorted(metadata_by_location.items(), key=lambda item: int(item[0])):
        reference = rows[0]
        for candidate in rows[1:]:
            x_delta = abs(float(reference["xUtmOrigin"]) - float(candidate["xUtmOrigin"]))
            y_delta = abs(float(reference["yUtmOrigin"]) - float(candidate["yUtmOrigin"]))
            if x_delta > 0.01 or y_delta > 0.01:
                raise ValueError(
                    "UTM origin mismatch across recordings for location "
                    f"{location_id}: Δx={x_delta:.6f}, Δy={y_delta:.6f}"
                )

        osm_path = resolve_osm_path(Path(args.maps_dir), location_id, prefer_construction=args.prefer_construction)
        graph = load_osm_to_lanelet_graph_data(
            osm_path,
            lat_location=float(reference["latLocation"]),
            lon_location=float(reference["lonLocation"]),
            x_utm=float(reference["xUtmOrigin"]),
            y_utm=float(reference["yUtmOrigin"]),
            map_id=str(location_id),
        )
        graph.save_json(output_root / f"{location_id}.json")


def collect_location_metadata(data_dir: Path) -> dict[str, list[dict[str, str]]]:
    """Group recording metadata CSV rows by location ID.

    Args:
        data_dir: Directory containing ``*_recordingMeta.csv`` files.

    Returns:
        Mapping from location ID string to the list of metadata row dicts.
    """
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in sorted(data_dir.glob("*_recordingMeta.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1:
            raise ValueError(f"Expected one row in {path}")
        grouped[str(rows[0]["locationId"])].append(rows[0])
    return grouped


def resolve_osm_path(maps_dir: Path, location_id: str, *, prefer_construction: str) -> Path:
    """Locate the OSM file for a location ID under the maps directory.

    Args:
        maps_dir: Root directory containing ``location*.osm`` files.
        location_id: Numeric location identifier as a string.
        prefer_construction: Policy for selecting construction maps (``"auto"``,
            ``"always"``, or ``"never"``).

    Returns:
        Resolved path to the selected OSM map file.
    """
    plain = sorted(maps_dir.glob(f"**/location{int(location_id)}.osm"))
    construction = sorted(maps_dir.glob(f"**/location{int(location_id)}_construction.osm"))
    if prefer_construction == "always":
        if construction:
            return construction[0]
        raise FileNotFoundError(f"No construction OSM file found for location {location_id}")
    if prefer_construction == "never":
        if plain:
            return plain[0]
        raise FileNotFoundError(f"No default OSM file found for location {location_id}")
    if plain:
        return plain[0]
    if construction:
        return construction[0]
    raise FileNotFoundError(f"No OSM file found for location {location_id}")


if __name__ == "__main__":
    main()
