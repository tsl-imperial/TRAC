#!/usr/bin/env python3
# TRAC: One-shot Kalman tuning sweep (spec transformer-kalman-baselines.md section 4.6).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""One-shot Kalman tuning sweep (spec transformer-kalman-baselines.md section 4.6).

Kalman is deterministic and eval-only, so tuning is a cheap sweep over the
process-noise scale on the validation split. This script evaluates each
``Q_scale_vehicle`` value, prints a table, picks the minimiser of the chosen
metric, writes the sweep evidence as JSON, and (with ``--write``) locks the
winning value into the kalman config family.

Endpoints are pinned by construction (strong endpoint measurements + explicit
pinning), so the selection reduces to validation ``ade_xy``.

Usage:
  PYTHONPATH=src python3 scripts/tune_kalman.py --data-root artifacts/
  PYTHONPATH=src python3 scripts/tune_kalman.py --data-root artifacts/ --write
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

# Import run_evaluation from the sibling evaluate.py script (mirrors run_baseline_suite.py).
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import run_evaluation  # noqa: E402

from trac.utils import dump_json, load_yaml  # noqa: E402

# Config family that carries the tuning constants in its model: block.
_CONFIG_FAMILY = [
    "configs/experiments/kalman.yaml",
    "configs/experiments/kalman_val.yaml",
    "configs/experiments/kalman_test.yaml",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Kalman ``Q_scale_vehicle`` sweep.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Sweep Kalman Q_scale_vehicle on the val split")
    parser.add_argument("--data-root", required=True, help="Dataset root (e.g. artifacts/)")
    parser.add_argument(
        "--config",
        default="configs/experiments/kalman_val.yaml",
        help="Base config to sweep from (val split). Its checkpoint_path is ignored.",
    )
    parser.add_argument(
        "--q-values",
        nargs="+",
        type=float,
        default=[0.01, 0.05, 0.1, 0.5],
        help="Q_scale_vehicle values to sweep",
    )
    parser.add_argument("--r-endpoint", type=float, default=1e-6, help="Fixed R_endpoint")
    parser.add_argument("--p-init-scale", type=float, default=1.0, help="Fixed P_init_scale")
    parser.add_argument("--metric", default="ade_xy", help="Selection metric (minimised)")
    parser.add_argument("--device", default=None, help="Device override (e.g. cpu, cuda:0)")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers per eval (default 0: single-process, avoids /dev/shm leak across the sweep)",
    )
    parser.add_argument("--output-dir", default="artifacts/eval", help="Per-Q eval JSON directory")
    parser.add_argument(
        "--summary",
        default="artifacts/calibration/kalman_tuning.json",
        help="Where to write the sweep evidence JSON",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Lock the winning Q_scale_vehicle into the kalman config family",
    )
    return parser.parse_args()


def _eval_one(base: dict, q: float, args: argparse.Namespace) -> float:
    """Evaluate a single ``Q_scale_vehicle`` candidate on the validation split.

    Args:
        base: Base Kalman experiment configuration dictionary.
        q: Candidate ``Q_scale_vehicle`` value.
        args: Parsed CLI namespace containing evaluation paths and fixed parameters.

    Returns:
        Scalar value of ``args.metric`` (or NaN if missing).
    """
    cfg = copy.deepcopy(base)
    model = dict(cfg.get("model") or {})
    model["Q_scale_vehicle"] = q
    model["R_endpoint"] = args.r_endpoint
    model["P_init_scale"] = args.p_init_scale
    cfg["model"] = model
    cfg.pop("checkpoint_path", None)  # deterministic baseline, no checkpoint to load
    # Force single-process loading for the sweep. Kalman eval is light and the
    # sweep re-launches DataLoader workers per Q value; with num_workers > 0 the
    # file_system sharing strategy leaks /dev/shm handles across iterations and
    # eventually fails with "unable to mmap ... Cannot allocate memory".
    cfg["num_workers"] = args.num_workers
    cfg["pin_memory"] = False
    out_path = Path(args.output_dir) / f"kalman_val_q{q}.json"
    record = run_evaluation(
        cfg,
        output_path=out_path,
        device=args.device,
        dataset_root=args.data_root,
    )
    return float(record.metrics.get(args.metric, float("nan")))


def _lock_value(q: float, r_endpoint: float, p_init_scale: float) -> list[str]:
    """Write tuned Kalman parameters into all existing configs in ``_CONFIG_FAMILY``.

    Args:
        q: Selected ``Q_scale_vehicle`` value.
        r_endpoint: Fixed ``R_endpoint`` observation noise variance.
        p_init_scale: Fixed ``P_init_scale`` initial covariance scale.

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
        model["Q_scale_vehicle"] = q
        model["R_endpoint"] = r_endpoint
        model["P_init_scale"] = p_init_scale
        cfg["model"] = model
        import yaml

        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        written.append(rel)
    return written


def main() -> None:
    """Run the Kalman parameter sweep, optionally lock the best value, and save JSON evidence."""
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    base = load_yaml(args.config)
    base["_config_path"] = str(args.config)

    results: list[dict] = []
    for q in args.q_values:
        banner = f"[kalman-tune] Q_scale_vehicle={q} (R_endpoint={args.r_endpoint})"
        print("\n" + "=" * len(banner))
        print(banner)
        print("=" * len(banner), flush=True)
        value = _eval_one(base, q, args)
        results.append({"Q_scale_vehicle": q, args.metric: value})

    # Pick the minimiser over finite metric values.
    finite = [r for r in results if r[args.metric] == r[args.metric]]
    best = min(finite, key=lambda r: r[args.metric]) if finite else None

    # Print the table.
    print("\n" + "-" * 40)
    print(f"{'Q_scale_vehicle':>16}  {args.metric}")
    print("-" * 40)
    for r in results:
        marker = "  <- best" if best is not None and r is best else ""
        print(f"{r['Q_scale_vehicle']:>16}  {r[args.metric]:.6f}{marker}")
    print("-" * 40)

    summary = {
        "metric": args.metric,
        "r_endpoint": args.r_endpoint,
        "p_init_scale": args.p_init_scale,
        "split": str(base.get("split", "val")),
        "sweep": results,
        "best": best,
    }

    if best is None:
        # No tuned value to lock, so write evidence (advisory) and stop.
        dump_json(Path(args.summary), summary)
        print(f"\n[kalman-tune] sweep evidence written to {args.summary}")
        print("[kalman-tune] no finite metric values; nothing to recommend.")
        return

    best_q = best["Q_scale_vehicle"]
    print(f"[kalman-tune] best Q_scale_vehicle={best_q} ({args.metric}={best[args.metric]:.6f})")

    if args.write:
        written = _lock_value(best_q, args.r_endpoint, args.p_init_scale)
        print(f"[kalman-tune] locked Q_scale_vehicle={best_q} into: {', '.join(written)}")
        print("[kalman-tune] record the sweep table above in paper-revision/decision_log.md")
    else:
        print("[kalman-tune] re-run with --write to lock this value into the kalman config family,")
        print("[kalman-tune] then record the sweep table in paper-revision/decision_log.md")

    # Crash-safety: write evidence LAST so its presence implies the lock (if any) already succeeded.
    dump_json(Path(args.summary), summary)
    print(f"\n[kalman-tune] sweep evidence written to {args.summary}")


if __name__ == "__main__":
    main()
