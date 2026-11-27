# TRAC: Run train.py once per seed for a baseline config.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="Run train.py once per seed")
    parser.add_argument("--config", required=True, help="Path to base experiment YAML")
    parser.add_argument("--seeds", nargs="+", type=int, required=True, metavar="SEED")
    parser.add_argument("--data-root", required=True, help="Dataset root directory")
    parser.add_argument("--output-root", default="artifacts/train", help="Root under which per-seed dirs are created")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    parser.add_argument(
        "--use-saturation-budget",
        action="store_true",
        help="Set use_saturation_budget=True in each per-seed config (satbudget training path)",
    )
    parser.add_argument(
        "--model-dir-suffix",
        default="",
        metavar="SUFFIX",
        help="Appended to model_name when constructing the output dir (e.g. _satbudget)",
    )
    return parser.parse_args()


def main() -> None:
    """Write a per-seed config and invoke ``scripts/train.py`` once per seed."""
    args = parse_args()
    base_config_path = Path(args.config)
    with base_config_path.open() as fh:
        base_config = yaml.safe_load(fh)

    model_name: str = base_config["model_name"]
    output_root = Path(args.output_root)

    total = len(args.seeds)
    for idx, seed in enumerate(args.seeds, start=1):
        output_dir = output_root / f"{model_name}{args.model_dir_suffix}" / f"seed_{seed}"

        if not args.dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)

        seed_config = copy.copy(base_config)
        seed_config["seed"] = seed
        if args.use_saturation_budget:
            seed_config["use_saturation_budget"] = True

        seed_config_path = output_dir / "config.yaml"
        if not args.dry_run:
            with seed_config_path.open("w") as fh:
                yaml.safe_dump(seed_config, fh)

        argv = [
            sys.executable,
            "scripts/train.py",
            "--config", str(seed_config_path),
            "--data-root", args.data_root,
            "--output-dir", str(output_dir),
        ]

        banner = f"[seed-sweep {model_name}] {idx}/{total} seed={seed} -> {output_dir}"
        print("\n" + "=" * len(banner))
        print(banner)
        print("=" * len(banner), flush=True)

        if args.dry_run:
            print("[dry-run]", " ".join(argv))
        else:
            subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
