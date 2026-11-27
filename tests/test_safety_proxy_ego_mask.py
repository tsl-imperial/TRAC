# TRAC: The safety proxies must not see padded ego timesteps.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""The safety proxies must not see padded ego timesteps.

Before 2026-08-11 `compute_safety_proxies` took no ego mask, so it scored the prediction
across the whole padded horizon. The padded region holds unmasked model output, not
zeros, so the metrics depended on how long the longest sequence in the collated batch
happened to be. Changing the evaluation batch size from 256 to 32 moved baseline
harsh-event counts by up to 38%.

The property that matters is padding invariance: a trajectory scored on its own and the
same trajectory scored inside a longer padded tensor must agree exactly.
"""
from __future__ import annotations

import torch

from trac.eval.safety_proxies import (
    _harsh_events,
    compute_safety_proxies,
    pairwise_min_distance,
)

DT = 0.04


def _real_track(steps: int = 40) -> torch.Tensor:
    """A smooth constant-speed run, so it contains no harsh events of its own.

    Args:
        steps: Number of timesteps to generate.

    Returns:
        Position tensor of shape ``(1, steps, 2)``.
    """
    t = torch.arange(steps, dtype=torch.float32) * DT
    return torch.stack([10.0 * t, torch.zeros_like(t)], dim=-1).unsqueeze(0)


def _pad_with_garbage(xy: torch.Tensor, extra: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Append violent padding, of the kind an unmasked model emits past its sequence.

    Args:
        xy: Valid trajectory positions of shape ``(1, T, 2)``.
        extra: Number of synthetic padded timesteps to append.

    Returns:
        Tuple of ``(padded_xy, valid_mask)`` tensors.
    """
    steps = xy.shape[1]
    torch.manual_seed(0)
    garbage = torch.randn(1, extra, 2) * 50.0
    padded = torch.cat([xy, garbage], dim=1)
    mask = torch.zeros(1, steps + extra, dtype=torch.bool)
    mask[:, :steps] = True
    return padded, mask


def test_harsh_events_ignore_padded_steps() -> None:
    """Verify that masked harsh-event counts match the unpadded trajectory."""
    xy = _real_track()
    clean_brake, clean_accel = _harsh_events(xy, DT)
    padded, mask = _pad_with_garbage(xy, extra=120)

    unmasked_brake, unmasked_accel = _harsh_events(padded, DT)
    masked_brake, masked_accel = _harsh_events(padded, DT, mask)

    # The premise: padding really does manufacture events when it is not excluded.
    assert unmasked_accel.item() > clean_accel.item()
    # The fix: masked padding reproduces the standalone trajectory exactly.
    assert torch.equal(masked_brake, clean_brake)
    assert torch.equal(masked_accel, clean_accel)


def test_harsh_events_drop_the_valid_to_pad_boundary_spike() -> None:
    """The jump from the last real sample into padding must not count as an event."""
    xy = _real_track(steps=10)
    padded, mask = _pad_with_garbage(xy, extra=5)
    brake, accel = _harsh_events(padded, DT, mask)
    clean_brake, clean_accel = _harsh_events(xy, DT)
    assert torch.equal(brake, clean_brake)
    assert torch.equal(accel, clean_accel)


def test_full_proxy_block_is_padding_invariant() -> None:
    """Verify that all safety proxies are invariant to masked trailing padding."""
    ego = _real_track()
    ctx = ego + torch.tensor([0.0, 3.0])
    ctx_mask = torch.ones(1, ego.shape[1], dtype=torch.bool)

    reference = compute_safety_proxies(
        ego, [ctx], context_masks=[ctx_mask], dt=DT,
        ego_mask=torch.ones(1, ego.shape[1], dtype=torch.bool))

    padded_ego, ego_mask = _pad_with_garbage(ego, extra=90)
    padded_ctx = torch.cat([ctx, torch.zeros(1, 90, 2)], dim=1)
    padded_ctx_mask = torch.zeros(1, padded_ctx.shape[1], dtype=torch.bool)
    padded_ctx_mask[:, : ego.shape[1]] = True

    padded = compute_safety_proxies(
        padded_ego, [padded_ctx], context_masks=[padded_ctx_mask], dt=DT,
        ego_mask=ego_mask)

    for key, want in reference.items():
        assert torch.allclose(padded[key], want, equal_nan=True), key


def test_pairwise_min_distance_excludes_padded_ego_steps() -> None:
    """Verify that pairwise_min_distance ignores padded ego timesteps."""
    ego = _real_track(steps=20)
    ctx = ego + torch.tensor([0.0, 5.0])
    baseline = pairwise_min_distance(ego, ctx)

    # Padding that passes very close to the context would win the min if it counted.
    padded_ego = torch.cat([ego, ctx[:, :6] + 0.01], dim=1)
    padded_ctx = torch.cat([ctx, torch.zeros(1, 6, 2)], dim=1)
    ego_mask = torch.zeros(1, padded_ego.shape[1], dtype=torch.bool)
    ego_mask[:, : ego.shape[1]] = True
    ctx_mask = torch.zeros(1, padded_ctx.shape[1], dtype=torch.bool)
    ctx_mask[:, : ego.shape[1]] = True

    masked = pairwise_min_distance(padded_ego, padded_ctx, ctx_mask, ego_mask)
    assert torch.allclose(masked, baseline)


def test_omitting_the_mask_preserves_legacy_behaviour() -> None:
    """Callers that pass no mask must be byte-identical to the pre-fix implementation.

    Several analysis scripts still call without a mask, and this module is imported by
    the val control-effort sweep whose selection is already locked.
    """
    xy = _real_track()
    padded, _ = _pad_with_garbage(xy, extra=30)
    brake_a, accel_a = _harsh_events(padded, DT)
    brake_b, accel_b = _harsh_events(padded, DT, None)
    assert torch.equal(brake_a, brake_b)
    assert torch.equal(accel_a, accel_b)


def test_evaluate_passes_the_ego_mask() -> None:
    """Guard the wiring, not just the function. The bug was a missing argument."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    calls = [line for line in src.read_text().splitlines()
             if "compute_safety_proxies(" in line and "def " not in line]
    assert calls, "no compute_safety_proxies call found in evaluate.py"
    for line in calls:
        assert "ego_mask=" in line, f"unmasked safety proxy call: {line.strip()}"
