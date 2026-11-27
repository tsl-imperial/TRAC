#!/usr/bin/env python3
# TRAC: Calibrate the loitering-filter threshold from the preprocessed scene-index population.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Calibrate the loitering-filter threshold from the preprocessed scene-index population.

IMPORTANT: The data this script scans is ALREADY post-stationary-filter.  The
existing _is_stationary_agent AND gate (displacement <= pos_thresh AND max_speed <=
speed_thresh) has already removed truly parked agents from the scene index set.
The population visible here is the surviving tail — agents the AND gate kept.
Choose the loitering mean-path-speed cutoff from THIS population, not raw unfiltered
data.  The loitering predicate targets the case where a vehicle wanders over a large
displacement at very low mean path-speed (e.g. round-14-14: 107 m / 641 s = 0.17 m/s),
which evades the AND gate because displacement >> pos_thresh.

Usage:
  python3 scripts/calibrate_loitering_filter.py \\
      --scene-index-dir artifacts/scene_indexes \\
      --output artifacts/calibration/loitering_stats.json \\
      [--plot]                    # save joint-distribution plots
      [--datasets inD rounD]      # default: inD rounD
      [--splits train val test]   # default: train val
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _path_length_and_duration(
    xs: list[float], ys: list[float], timestamps: list[float]
) -> tuple[float, float]:
    """Compute cumulative Euclidean path length and total elapsed duration.

    Args:
        xs: Sequence of x-coordinates in meters.
        ys: Sequence of y-coordinates in meters.
        timestamps: Sequence of timestamps in seconds.

    Returns:
        Tuple of ``(path_length, duration)`` in meters and seconds.
    """
    path_length = sum(
        math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1]))
        for i in range(len(xs) - 1)
    )
    duration = timestamps[-1] - timestamps[0]
    return path_length, duration


def _stationary_dwell(speeds: list[float], speed_threshold: float) -> float:
    """Compute the longest contiguous run of timesteps with speed at or below threshold.

    Args:
        speeds: Per-step speeds in m/s.
        speed_threshold: Maximum speed (m/s) counted as stationary.

    Returns:
        Maximum contiguous stationary dwell length in steps as a float.
    """
    max_run = 0
    run = 0
    for s in speeds:
        if s <= speed_threshold:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    return float(max_run)


def compute_stats_for_scene_index(scene_index: Any) -> dict[str, float]:
    """Extract per-trajectory motion statistics from a ``SceneIndex``.

    Args:
        scene_index: Loaded ``SceneIndex`` object containing ``ego_prior`` states.

    Returns:
        Dictionary of trajectory statistics, or an empty dict if fewer than 2 steps exist.
    """
    xs = [s.x for s in scene_index.ego_prior]
    ys = [s.y for s in scene_index.ego_prior]
    timestamps = [s.timestamp for s in scene_index.ego_prior]

    T = len(xs)
    if T < 2:
        return {}

    path_length, duration = _path_length_and_duration(xs, ys, timestamps)
    mean_path_speed = path_length / duration if duration > 0 else 0.0

    net_displacement = math.dist((xs[0], ys[0]), (xs[-1], ys[-1]))

    speeds = [
        math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1])) / max((timestamps[i + 1] - timestamps[i]), 1e-6)
        for i in range(T - 1)
    ]
    max_speed = max(speeds) if speeds else 0.0
    stationary_dwell = _stationary_dwell(speeds, speed_threshold=0.5)

    return {
        "scene_id": scene_index.scene_id,
        "T": T,
        "duration_s": round(duration, 3),
        "path_length_m": round(path_length, 3),
        "mean_path_speed_mps": round(mean_path_speed, 4),
        "net_displacement_m": round(net_displacement, 3),
        "max_speed_mps": round(max_speed, 4),
        "stationary_dwell_steps": int(stationary_dwell),
    }


def load_scene_indexes_for_split(
    scene_index_dir: Path,
    dataset: str,
    split: str,
) -> list[Any]:
    """Load all ``SceneIndex`` JSON files for a given dataset and split.

    Args:
        scene_index_dir: Root directory containing per-dataset scene index folders.
        dataset: Dataset name subdirectory (e.g. ``"inD"`` or ``"rounD"``).
        split: Split subdirectory name (e.g. ``"train"``, ``"val"``, ``"test"``).

    Returns:
        List of successfully loaded ``SceneIndex`` instances.
    """
    from trac.data.preprocess_ind_round import SceneIndex

    split_dir = scene_index_dir / dataset / split
    if not split_dir.exists():
        return []

    indexes = []
    for p in sorted(split_dir.glob("*.json")):
        try:
            idx = SceneIndex.load_json(p)
            indexes.append(idx)
        except Exception as e:
            print(f"  [warn] could not load {p}: {e}", flush=True)
    return indexes


def main() -> int:
    """Compute loitering calibration statistics across splits and optionally save plots.

    Returns:
        Process exit status code (0 on success).
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--scene-index-dir", required=True, type=Path,
                        help="Root dir containing scene indexes, e.g. artifacts/scene_indexes")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output JSON path for per-trajectory stats")
    parser.add_argument("--datasets", nargs="+", default=["inD", "rounD"])
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--plot", action="store_true",
                        help="Save joint-distribution plots alongside the output JSON")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(
        "\n[calibrate_loitering_filter] POPULATION CAVEAT:\n"
        "  The scene indexes scanned here are ALREADY post-stationary-filter.\n"
        "  True parked agents (displacement <= 0.5 m AND max_speed <= 0.5 m/s)\n"
        "  have been removed.  Choose the loitering cutoff from THIS population.\n",
        flush=True,
    )

    all_records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for dataset in args.datasets:
        for split in args.splits:
            indexes = load_scene_indexes_for_split(args.scene_index_dir, dataset, split)
            if not indexes:
                print(f"  [{dataset}/{split}] no scene indexes found — skipping", flush=True)
                continue

            records: list[dict[str, Any]] = []
            for idx in indexes:
                stats = compute_stats_for_scene_index(idx)
                if stats:
                    stats["dataset"] = dataset
                    stats["split"] = split
                    records.append(stats)

            n = len(records)
            if n == 0:
                continue

            mps_values = [r["mean_path_speed_mps"] for r in records]
            dur_values = [r["duration_s"] for r in records]
            T_values = [r["T"] for r in records]

            mps_sorted = sorted(mps_values)
            p50 = mps_sorted[int(0.50 * n)]
            p90 = mps_sorted[int(0.90 * n)]
            p95 = mps_sorted[int(0.95 * n)]
            p99 = mps_sorted[int(0.99 * n)]

            low_speed_count = sum(1 for v in mps_values if v < 1.0)
            long_dur_count = sum(1 for v in dur_values if v >= 30.0)
            both_count = sum(
                1 for r in records
                if r["mean_path_speed_mps"] < 1.0 and r["duration_s"] >= 30.0
            )

            key = f"{dataset}/{split}"
            summary[key] = {
                "n_scenes": n,
                "mean_path_speed_p50": round(p50, 4),
                "mean_path_speed_p90": round(p90, 4),
                "mean_path_speed_p95": round(p95, 4),
                "mean_path_speed_p99": round(p99, 4),
                "T_max": max(T_values),
                "T_p99": T_values[int(0.99 * n)],
                "count_mps_lt_1mps": low_speed_count,
                "count_duration_ge_30s": long_dur_count,
                "count_loitering_candidate_mps_lt_1_dur_ge_30s": both_count,
            }

            print(
                f"  [{key}] n={n}  T_max={max(T_values)}  "
                f"mps_p99={p99:.3f} m/s  "
                f"loitering_candidates(mps<1,dur>=30s)={both_count}",
                flush=True,
            )

            all_records.extend(records)

    output = {"summary": summary, "per_trajectory": all_records}
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nStats written to {args.output}", flush=True)

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            mps = [r["mean_path_speed_mps"] for r in all_records]
            dur = [r["duration_s"] for r in all_records]

            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            axes[0].hist(mps, bins=50)
            axes[0].axvline(0.5, color="r", linestyle="--", label="0.5 m/s candidate cutoff")
            axes[0].set_xlabel("mean path-speed (m/s)")
            axes[0].set_title("Mean path-speed distribution (post-stationary-filter)")
            axes[0].legend()

            axes[1].hist(dur, bins=50)
            axes[1].axvline(60.0, color="r", linestyle="--", label="60 s candidate cutoff")
            axes[1].set_xlabel("duration (s)")
            axes[1].set_title("Duration distribution")
            axes[1].legend()

            axes[2].scatter(dur, mps, alpha=0.3, s=5)
            axes[2].axvline(60.0, color="r", linestyle="--")
            axes[2].axhline(0.5, color="b", linestyle="--")
            axes[2].set_xlabel("duration (s)")
            axes[2].set_ylabel("mean path-speed (m/s)")
            axes[2].set_title("Duration vs mean path-speed")

            plot_path = args.output.with_suffix(".png")
            fig.tight_layout()
            fig.savefig(plot_path, dpi=120)
            plt.close(fig)
            print(f"Plot saved to {plot_path}", flush=True)

        except ImportError:
            print("[warn] matplotlib not available — skipping plot", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
