# TRAC: Warm the shared geometric-adjacency L2 cache in one pass.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Warm the shared geometric-adjacency L2 cache in one pass.

The geometric_static interaction graph gates message passing by whether two agents' route
priors cross. That crossing test is O(N^2 L^2) per scene and, while it is memoized per process
at training time, every fresh process (each sweep cell, each seed) otherwise pays it again on
its first epoch. The crossing result depends only on the dataset priors and masks, not on the
model weights, learning rate, batch size, or seed, so it can be computed once and shared.

This script iterates the chosen splits once and writes each scene's crossing result to the
on-disk cache under the data root. After it finishes, every later sweep and training run reads
the result from disk instead of recomputing it, so only this single pass is slow. Running it is
optional: training auto-fills the same cache on a miss, this just front-loads the cost into one
clean pass with no redundant recomputation across concurrent cells.

Usage:
    PYTHONPATH=src:scripts python scripts/precompute_geometric_adjacency.py \
        --config configs/experiments/module12_stage2_geometric.yaml \
        --data-root artifacts/ --splits train,val --device cuda:0
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import torch

from trac.models.spatiotemporal_interaction import (
    InteractionGraphConfig,
    SpatioTemporalInteractionBlock,
)
from trac.utils import load_yaml

# _build_dataloader lives in the sibling train module (scripts/ is on the path at runtime).
from train import _build_dataloader


def _context_is_present(context_priors_xy: object) -> bool:
    """Return whether the batch contains at least one context agent trajectory.

    Args:
        context_priors_xy: Candidate context prior tensor from a collated batch.

    Returns:
        True if ``context_priors_xy`` is a 4D tensor with non-zero agent count.
    """
    return (
        isinstance(context_priors_xy, torch.Tensor)
        and context_priors_xy.ndim == 4
        and context_priors_xy.shape[1] > 0
    )


def main() -> None:
    """Populate the on-disk geometric-adjacency L2 cache for the selected splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="A geometric_static stage-2 experiment YAML.")
    parser.add_argument("--data-root", required=True, help="Artifact root (same as training --data-root).")
    parser.add_argument("--splits", default="train,val", help="Comma-separated splits to warm.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the config batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override the config worker count.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    if not bool(config.get("inputs", {}).get("use_context", True)):
        raise SystemExit("[precompute] config has use_context:false, so there are no crossings to cache.")
    if args.batch_size is not None:
        config["batch_size"] = int(args.batch_size)

    device = torch.device(args.device)
    cache_dir = os.path.join(args.data_root, "cache", "geometric_adjacency")
    block = SpatioTemporalInteractionBlock(InteractionGraphConfig(graph_mode="geometric_static")).to(device)
    block.eval()
    block.enable_disk_cache(cache_dir)
    print(f"[precompute] device={device} cache_dir={cache_dir}")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    # Unplaceable-context warnings are expected for some agents at scale and are not errors here.
    warnings.filterwarnings("ignore", message="context time alignment placed no frames.*")
    overall_start = time.perf_counter()
    for split in splits:
        loader = _build_dataloader(
            config, args.data_root, device, split=split, shuffle=False,
            num_workers=args.num_workers, persistent_workers=False,
        )
        split_start = time.perf_counter()
        batches = 0
        with torch.no_grad():
            for batch in loader:
                ego_prior_xy = batch["ego_prior_xy"].to(device)
                ego_mask = batch["ego_mask"].to(device=device, dtype=torch.bool)
                scene_ids = batch.get("scene_id")
                context_priors_xy = batch.get("context_priors_xy")
                if not _context_is_present(context_priors_xy):
                    # No context agents means no crossings; nothing to cache for this batch.
                    batches += 1
                    continue
                context_priors_xy = context_priors_xy.to(device)
                context_masks = batch["context_masks"].to(device=device, dtype=torch.bool)
                t_entry = batch["context_t_entry_ego_relative"].to(device)
                dt = float(batch["dt"].float().mean().item())
                steps = int(ego_prior_xy.shape[1])

                # Mirror SpatioTemporalInteractionBlock.forward: align context onto the ego
                # timeline, then build (and cache) the static crossing adjacency. The alignment
                # masks depend only on context_masks and the entry offsets, and the crossing uses
                # the raw priors, so this reproduces the exact entries training hits.
                _aligned_ctx, aligned_ctx_mask = block._prepare_context(
                    context_priors_xy, context_masks, t_entry,
                    batch_size=ego_prior_xy.shape[0], steps=steps, device=device,
                    dtype=ego_prior_xy.dtype, dt=dt, scene_ids=scene_ids,
                )
                aligned_masks = torch.cat([ego_mask.unsqueeze(1), aligned_ctx_mask], dim=1)
                block._geometric_static_adjacency(
                    ego_prior_xy, context_priors_xy, aligned_masks, device, scene_ids
                )
                batches += 1
        elapsed = time.perf_counter() - split_start
        print(f"[precompute] split={split} batches={batches} cached_scenes={len(block._geo_adjacency_cache)} {elapsed:.1f}s")

    print(f"[precompute] done, {len(block._geo_adjacency_cache)} scenes memoized in {time.perf_counter() - overall_start:.1f}s")


if __name__ == "__main__":
    main()
