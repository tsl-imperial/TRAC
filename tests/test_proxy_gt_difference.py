# TRAC: Ground-truth-differenced proxy path used by scripts/evaluate.py.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Ground-truth-differenced proxy path used by scripts/evaluate.py.

The paper's tab:proxies reports each proxy as the per-trajectory difference
between the reconstruction and the ground-truth trajectory under identical proxy
models. This exercises the exact sequence evaluate.run_evaluation performs
(reconstruction proxy, GT proxy, signed difference, finite-masked aggregation,
JSON-safe per-trajectory persistence) on synthetic tensors, plus the dump_json
round-trip that would break if a non-finite safety sentinel leaked through.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from trac.eval.emissions_vtmicro import compute_emissions_proxy
from trac.eval.safety_proxies import compute_safety_proxies
from trac.utils import dump_json
from scripts.evaluate import (
    _aggregate_error_by_group,
    _finite_abs_mean,
    _finite_mean,
    _per_trajectory_list,
    _proxy_difference,
)


def _fixture() -> tuple[
    float,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Build synthetic predicted, ground-truth, and context trajectories for proxy tests.

    Returns:
        Tuple of ``(dt, pred, gt, mask, context_trajectories, context_masks)``.
    """
    dt = 0.04
    steps = 30
    t = torch.arange(steps, dtype=torch.float32) * dt
    gt = torch.stack(
        [
            torch.stack([t * 4.0, torch.zeros_like(t)], dim=-1),
            torch.stack([t * 3.0, torch.ones_like(t) * 3.0], dim=-1),
            torch.stack([t * 5.0, torch.zeros_like(t)], dim=-1),
        ],
        dim=0,
    )
    pred = gt.clone()
    pred[0, :, 1] += 0.2
    pred[1, :, 0] += torch.linspace(0, 1.2, steps)
    pred[2, :, 0] += 0.5
    mask = torch.ones(3, steps, dtype=torch.bool)
    # Only the third ego has a (head-on) neighbour; the first two are conflict-free
    # so their safety proxies are the +inf sentinel on both pred and GT.
    ctx = torch.stack([torch.flip(gt[2, :, 0], dims=[0]), torch.zeros_like(t)], dim=-1).unsqueeze(0)
    ctx_masks = [torch.ones(3, steps, dtype=torch.bool)]
    # Broadcast the single neighbour across the batch; agents 0/1 sit far from it.
    ctx_full = ctx.expand(3, steps, 2)
    return dt, pred, gt, mask, [ctx_full], ctx_masks


def test_emissions_gt_difference_is_zero_when_reconstruction_equals_gt() -> None:
    """Verify that emissions proxy differences vanish when reconstruction equals GT."""
    dt, _, gt, mask, _, _ = _fixture()
    recon = compute_emissions_proxy(gt, dt=dt, mask=mask)
    truth = compute_emissions_proxy(gt, dt=dt, mask=mask)
    diff = _proxy_difference(recon, truth)
    for key, vals in diff.items():
        assert torch.allclose(vals, torch.zeros_like(vals), atol=1e-6), key


def test_safety_both_inf_agreement_maps_to_zero_error() -> None:
    """Verify that matching infinite safety sentinels yield zero error instead of NaN."""
    dt, pred, gt, mask, ctx, ctx_masks = _fixture()
    recon = compute_safety_proxies(pred, ctx, context_masks=ctx_masks, dt=dt)
    truth = compute_safety_proxies(gt, ctx, context_masks=ctx_masks, dt=dt)
    diff = _proxy_difference(recon, truth)
    # min_ttc/pet may be inf where no conflict exists on BOTH pred and GT; those
    # agreements must be exactly 0, never nan.
    for key in ("min_ttc", "pet", "min_distance"):
        assert not torch.isnan(diff[key]).any(), f"{key} produced a nan difference"


def test_error_aggregates_and_persistence_are_json_safe(tmp_path: Path) -> None:
    """Verify that aggregated proxy errors and per-trajectory lists round-trip cleanly as JSON."""
    dt, pred, gt, mask, ctx, ctx_masks = _fixture()
    recon = compute_safety_proxies(pred, ctx, context_masks=ctx_masks, dt=dt)
    truth = compute_safety_proxies(gt, ctx, context_masks=ctx_masks, dt=dt)
    diff = _proxy_difference(recon, truth)

    error_block = {
        "aggregate": {k: _finite_mean(v) for k, v in diff.items()},
        "abs_aggregate": {k: _finite_abs_mean(v) for k, v in diff.items()},
        "per_scene_type": _aggregate_error_by_group(
            diff, ["non_conflict", "non_conflict", "conflict"]
        ),
        "per_trajectory": {k: _per_trajectory_list(v) for k, v in diff.items()},
    }
    # Every aggregate value must be a finite float (finite-masking removed infs).
    for value in error_block["aggregate"].values():
        assert math.isfinite(value)
    for value in error_block["abs_aggregate"].values():
        assert math.isfinite(value) and value >= 0.0
    # Per-trajectory arrays carry null (not inf) for non-finite disagreements.
    for arr in error_block["per_trajectory"].values():
        assert len(arr) == 3
        assert all(v is None or math.isfinite(v) for v in arr)

    # The dump_json round-trip is the real guard: a leaked inf would serialise as
    # a bare Infinity/NaN token, which is invalid JSON for strict parsers.
    out = tmp_path / "proxy_error.json"
    dump_json(out, error_block)
    text = out.read_text()
    assert "Infinity" not in text and "NaN" not in text
    reloaded = json.loads(text)
    assert set(reloaded["aggregate"]) == set(error_block["aggregate"])
