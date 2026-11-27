#!/usr/bin/env python3
# TRAC: Promote a per-seed training checkpoint to a stable canonical path (deliverable D8).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Promote a per-seed training checkpoint to a stable canonical path (deliverable D8).

The module dispatchers train into ``artifacts/train/<stage>/seed_<N>/checkpoint.pt``, but
downstream stages warm-start via ``init_modules`` from a SINGLE canonical path that does not
depend on the seed-dir layout. This helper copies the chosen seed (default seed 0) checkpoint
to ``artifacts/train/<stage>/checkpoint.pt``, guarded by the same epoch-key gate the
dispatchers use to detect a real (non-crashed) checkpoint, failing loud if the source is
missing or was never trained.

Usage:
  promote_checkpoint.py <stage_dir> [--seed N] [--dest-name checkpoint.pt]

Example:
  promote_checkpoint.py artifacts/train/module1_stage1 --seed 0
  -> copies artifacts/train/module1_stage1/seed_0/checkpoint.pt
          to artifacts/train/module1_stage1/checkpoint.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch


def is_trained(ckpt_path: Path) -> bool:
    """Return whether a checkpoint exists and contains an ``epoch`` key.

    A crashed cell never reaches the final checkpoint write, so it has no epoch-bearing
    checkpoint. This mirrors the ``_is_trained`` gate in the shell dispatchers so the promote
    step cannot publish a stale init-masquerade checkpoint.

    Args:
        ckpt_path: Path to the candidate checkpoint file.

    Returns:
        True if the checkpoint exists, loads cleanly, and is a dict with an ``epoch`` key.
    """
    if not ckpt_path.exists():
        return False
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(payload, dict) and "epoch" in payload


def promote(stage_dir: Path, seed: int = 0, dest_name: str = "checkpoint.pt") -> Path:
    """Copy ``<stage_dir>/seed_<seed>/checkpoint.pt`` to ``<stage_dir>/<dest_name>``.

    Raises ``SystemExit`` if the source checkpoint is missing or untrained.

    Args:
        stage_dir: Stage training directory containing ``seed_<seed>/checkpoint.pt``.
        seed: Seed index whose checkpoint should be promoted.
        dest_name: Canonical destination filename under ``stage_dir``.

    Returns:
        Path to the promoted destination checkpoint.
    """
    stage_dir = Path(stage_dir)
    src = stage_dir / f"seed_{seed}" / "checkpoint.pt"
    if not is_trained(src):
        raise SystemExit(
            f"[promote] REFUSE: {src} is missing or is not an epoch-bearing checkpoint. The "
            f"chosen seed produced no trained checkpoint to promote. Train seed {seed} for "
            f"this stage first, then re-run the promote step."
        )
    dest = stage_dir / dest_name
    shutil.copyfile(src, dest)
    print(f"[promote] {src} -> {dest}", flush=True)
    return dest


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and promote the chosen seed checkpoint.

    Args:
        argv: Optional command-line argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Promote a per-seed checkpoint to a canonical path")
    parser.add_argument("stage_dir", help="Training dir for the stage, e.g. artifacts/train/module1_stage1")
    parser.add_argument("--seed", type=int, default=0, help="Seed to promote (default 0)")
    parser.add_argument("--dest-name", default="checkpoint.pt", help="Canonical filename (default checkpoint.pt)")
    args = parser.parse_args(argv)
    promote(Path(args.stage_dir), seed=args.seed, dest_name=args.dest_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
