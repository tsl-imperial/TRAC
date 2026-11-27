#!/usr/bin/env python3
# TRAC: One-shot minimum-jerk tuning sweep (spec training-hyperparameter-sweep.md section 9).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""One-shot minimum-jerk tuning sweep (spec training-hyperparameter-sweep.md section 9).

minimum_jerk is deterministic and eval-only, so tuning is a cheap sweep over the
``tracking_weight`` (how strongly the minimum-jerk fit tracks the map prior) on
the validation split. This script evaluates each ``tracking_weight`` value, prints
a table, picks the minimiser of the chosen metric, writes the sweep evidence as
JSON, and (with ``--write``) locks the winning value into the minimum_jerk config
family. Direct analog of ``scripts/tune_kalman.py``.

Endpoints are pinned by construction (the boundary envelope), so the selection
reduces to validation ``ade_xy``.

Usage:
  PYTHONPATH=src python3 scripts/tune_minimum_jerk.py --data-root artifacts/
  PYTHONPATH=src python3 scripts/tune_minimum_jerk.py --data-root artifacts/ --write
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

# Import run_evaluation from the sibling evaluate.py script (mirrors tune_kalman.py).
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import run_evaluation  # noqa: E402

from trac.utils import dump_json, load_yaml  # noqa: E402

# Config family that carries the tuning constant in its model: block.
_CONFIG_FAMILY = [
    "configs/experiments/minimum_jerk.yaml",
    "configs/experiments/minimum_jerk_val.yaml",
    "configs/experiments/minimum_jerk_test.yaml",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the minimum-jerk ``tracking_weight`` sweep.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Sweep minimum_jerk tracking_weight on the val split")
    parser.add_argument("--data-root", required=True, help="Dataset root (e.g. artifacts/)")
    parser.add_argument(
        "--config",
        default="configs/experiments/minimum_jerk_val.yaml",
        help="Base config to sweep from (val split). Its checkpoint_path is ignored.",
    )
    parser.add_argument(
        "--tracking-weights",
        nargs="+",
        type=float,
        default=[1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
        help="tracking_weight values to sweep (log-spaced around the current 1e-2)",
    )
    parser.add_argument("--metric", default="ade_xy", help="Selection metric (minimised)")
    parser.add_argument("--device", default=None, help="Device override (e.g. cpu, cuda:0)")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers per eval (default 0: single-process, avoids /dev/shm leak across the sweep)",
    )
    parser.add_argument("--output-dir", default="artifacts/eval", help="Per-weight eval JSON directory")
    parser.add_argument(
        "--summary",
        default="artifacts/calibration/minimum_jerk_tuning.json",
        help="Where to write the sweep evidence JSON",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Lock the winning tracking_weight into the minimum_jerk config family",
    )
    return parser.parse_args()


def _eval_one(base: dict, tracking_weight: float, args: argparse.Namespace) -> float:
    """Evaluate a single ``tracking_weight`` candidate on the validation split.

    Args:
        base: Base minimum-jerk experiment configuration dictionary.
        tracking_weight: Candidate prior tracking weight.
        args: Parsed CLI namespace containing evaluation paths and options.

    Returns:
        Scalar value of ``args.metric`` (or NaN if missing).
    """
    cfg = copy.deepcopy(base)
    model = dict(cfg.get("model") or {})
    model["tracking_weight"] = tracking_weight
    cfg["model"] = model
    cfg.pop("checkpoint_path", None)  # deterministic baseline, no checkpoint to load
    # Force single-process loading for the sweep. minimum_jerk eval is light and the
    # sweep re-launches DataLoader workers per value; with num_workers > 0 the
    # file_system sharing strategy leaks /dev/shm handles across iterations and
    # eventually fails with "unable to mmap ... Cannot allocate memory".
    cfg["num_workers"] = args.num_workers
    cfg["pin_memory"] = False
    out_path = Path(args.output_dir) / f"minimum_jerk_val_tw{tracking_weight}.json"
    record = run_evaluation(
        cfg,
        output_path=out_path,
        device=args.device,
        dataset_root=args.data_root,
    )
    return float(record.metrics.get(args.metric, float("nan")))


def _lock_value(tracking_weight: float) -> list[str]:
    """Write the tuned ``tracking_weight`` into all existing configs in ``_CONFIG_FAMILY``.

    Args:
        tracking_weight: Selected prior tracking weight to lock.

    Returns:
        List of relative config file paths that were updated.
    """
    written: list[str] = []
    for rel in _CONFIG_FAMILY:
        path = Path(rel)
        if not path.exists():
            print(f"[warn] {rel} missing, skipping write")
            continue
        cfg = load_yaml(path)
        model = dict(cfg.get("model") or {})
        model["tracking_weight"] = tracking_weight
        cfg["model"] = model
        import yaml

        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        written.append(rel)
    return written


def main() -> None:
    """Run the minimum-jerk sweep, optionally lock the best weight, and save JSON evidence."""
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    base = load_yaml(args.config)
    base["_config_path"] = str(args.config)

    results: list[dict] = []
    for tracking_weight in args.tracking_weights:
        banner = f"[minjerk-tune] tracking_weight={tracking_weight}"
        print("\n" + "=" * len(banner))
        print(banner)
        print("=" * len(banner), flush=True)
        value = _eval_one(base, tracking_weight, args)
        results.append({"tracking_weight": tracking_weight, args.metric: value})

    # Pick the minimiser over finite metric values.
    finite = [r for r in results if r[args.metric] == r[args.metric]]
    best = min(finite, key=lambda r: r[args.metric]) if finite else None

    # Print the table.
    print("\n" + "-" * 40)
    print(f"{'tracking_weight':>16}  {args.metric}")
    print("-" * 40)
    for r in results:
        marker = "  <- best" if best is not None and r is best else ""
        print(f"{r['tracking_weight']:>16}  {r[args.metric]:.6f}{marker}")
    print("-" * 40)

    summary = {
        "metric": args.metric,
        "split": str(base.get("split", "val")),
        "sweep": results,
        "best": best,
    }

    if best is None:
        # No tuned value to lock, so write evidence (advisory) and stop.
        dump_json(Path(args.summary), summary)
        print(f"\n[minjerk-tune] sweep evidence written to {args.summary}")
        print("[minjerk-tune] no finite metric values; nothing to recommend.")
        return

    best_tw = best["tracking_weight"]
    print(f"[minjerk-tune] best tracking_weight={best_tw} ({args.metric}={best[args.metric]:.6f})")

    if args.write:
        written = _lock_value(best_tw)
        print(f"[minjerk-tune] locked tracking_weight={best_tw} into: {', '.join(written)}")
        print("[minjerk-tune] record the sweep table above in paper-revision/decision_log.md")
    else:
        print("[minjerk-tune] re-run with --write to lock this value into the minimum_jerk config family,")
        print("[minjerk-tune] then record the sweep table in paper-revision/decision_log.md")

    # Crash-safety: write evidence LAST so its presence implies the lock (if any) already succeeded.
    dump_json(Path(args.summary), summary)
    print(f"\n[minjerk-tune] sweep evidence written to {args.summary}")


if __name__ == "__main__":
    main()
