# TRAC: Module for safety proxies (src/trac/eval/safety_proxies.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

"""Safety proxy metrics for reconstructed trajectories.

Returned scalars are per ego sample: minimum distance (m), number of context
agents within the conflict-candidate distance, minimum time-to-collision (s),
post-encroachment time (s; inf when no shared encroachment zone is observed),
and harsh brake/accel event counts from speed finite differences.

EGO MASKING. Every function here takes an optional ``ego_mask`` and, when given,
excludes padded ego timesteps. Without it these metrics score the prediction over the
whole PADDED horizon, whose length is the longest sequence in the collated batch, so the
same trajectory scores differently depending on what it was batched with. The event
counters are the worst affected because they are sums rather than means. This was live
until 2026-08-11: `scripts/evaluate.py` passed `mask=ego_mask` to the emissions proxy and
nothing to this module, and baseline harsh-event counts moved by up to 38% purely from
changing the evaluation batch size from 256 to 32.

Masks are applied AFTER differencing, never before, so a finite difference is dropped
when any sample it reads is padded rather than being computed against a zero.
"""

import torch


def _ego_step_mask(ego_mask: torch.Tensor | None, steps: int, order: int) -> torch.Tensor | None:
    """Compute validity of a length-``order`` finite-difference stencil at each output index.

    ``order`` is how many consecutive input samples the output at index i reads, so a
    first difference is order 2 and a second difference is order 3. Returns None when no
    mask was supplied, which preserves the pre-2026-08-11 unmasked behaviour for callers
    that have not been updated.

    Args:
        ego_mask: Optional boolean validity mask of shape ``[B, T]``.
        steps: Number of leading timesteps considered.
        order: Stencil width (number of consecutive valid samples required).

    Returns:
        Boolean tensor of shape ``[B, steps - order + 1]``, or ``None`` if ``ego_mask`` is ``None``.
    """
    if ego_mask is None:
        return None
    m = ego_mask[:, :steps].to(dtype=torch.bool)
    out = m[:, : m.shape[1] - order + 1]
    for k in range(1, order):
        out = out & m[:, k : m.shape[1] - order + 1 + k]
    return out


def pairwise_min_distance(
    ego_xy: torch.Tensor,
    ctx_xy: torch.Tensor,
    ctx_mask: torch.Tensor | None = None,
    ego_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute minimum Euclidean distance across all valid ego-context timestep pairs.

    Args:
        ego_xy: Ego trajectory positions of shape ``[B, T_e, 2]``.
        ctx_xy: Context trajectory positions of shape ``[B, T_c, 2]``.
        ctx_mask: Optional boolean presence mask for context of shape ``[B, T_c]``.
        ego_mask: Optional boolean validity mask for ego of shape ``[B, T_e]``.

    Returns:
        Per-sample minimum distance tensor of shape ``[B]`` in metres.
    """
    diff = ego_xy.unsqueeze(-2) - ctx_xy.unsqueeze(-3)
    distances = torch.linalg.norm(diff, dim=-1)
    if ctx_mask is not None:
        distances = distances.masked_fill(~ctx_mask.unsqueeze(-2), float("inf"))
    if ego_mask is not None:
        distances = distances.masked_fill(
            ~ego_mask[:, : distances.shape[-2]].to(dtype=torch.bool).unsqueeze(-1),
            float("inf"),
        )
    return distances.min(dim=-1).values.min(dim=-1).values


def _aligned(
    ego_xy: torch.Tensor,
    ctx_xy: torch.Tensor,
    ctx_mask: torch.Tensor | None = None,
    ego_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Truncate ego and context trajectories and masks to their common time length.

    Args:
        ego_xy: Ego positions of shape ``[B, T_e, 2]``.
        ctx_xy: Context positions of shape ``[B, T_c, 2]``.
        ctx_mask: Optional context boolean mask of shape ``[B, T_c]``.
        ego_mask: Optional ego boolean mask of shape ``[B, T_e]``.

    Returns:
        Tuple ``(ego_xy, ctx_xy, ctx_mask, ego_mask)`` sliced to ``min(T_e, T_c)``.
    """
    steps = min(ego_xy.shape[1], ctx_xy.shape[1])
    return (
        ego_xy[:, :steps],
        ctx_xy[:, :steps],
        None if ctx_mask is None else ctx_mask[:, :steps],
        None if ego_mask is None else ego_mask[:, :steps],
    )


def _min_ttc(
    ego_xy: torch.Tensor,
    ctx_xy: torch.Tensor,
    ctx_mask: torch.Tensor | None,
    dt: float,
    ego_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample minimum time-to-collision against one context agent.

    Args:
        ego_xy: Ego positions of shape ``[B, T_e, 2]``.
        ctx_xy: Context positions of shape ``[B, T_c, 2]``.
        ctx_mask: Optional context boolean presence mask of shape ``[B, T_c]``.
        dt: Time step duration in seconds.
        ego_mask: Optional ego boolean validity mask of shape ``[B, T_e]``.

    Returns:
        Per-sample minimum TTC tensor of shape ``[B]`` in seconds (``inf`` if none).
    """
    ego, ctx, mask, emask = _aligned(ego_xy, ctx_xy, ctx_mask, ego_mask)
    if ego.shape[1] < 2:
        return torch.full((ego.shape[0],), float("inf"), device=ego.device, dtype=ego.dtype)
    rel_pos = ctx[:, :-1] - ego[:, :-1]
    rel_vel = (ctx[:, 1:] - ctx[:, :-1] - (ego[:, 1:] - ego[:, :-1])) / dt
    rel_speed_sq = rel_vel.square().sum(dim=-1).clamp_min(1e-9)
    # Closing means distance is shrinking: projection of relative position onto
    # relative velocity is negative when ctx approaches ego.
    ttc = -((rel_pos * rel_vel).sum(dim=-1)) / rel_speed_sq
    closest = rel_pos + ttc.unsqueeze(-1) * rel_vel
    closing = ttc > 0
    collision_course = torch.linalg.norm(closest, dim=-1) <= 2.0
    valid_mask = torch.ones_like(closing, dtype=torch.bool) if mask is None else (mask[:, :-1] & mask[:, 1:])
    # The relative velocity reads ego at i and i+1, so both must be real.
    ego_valid = _ego_step_mask(emask, ego.shape[1], 2)
    if ego_valid is not None:
        valid_mask = valid_mask & ego_valid
    ttc = torch.where(closing & collision_course & valid_mask, ttc, torch.full_like(ttc, float("inf")))
    return ttc.min(dim=1).values


def _pet(
    ego_xy: torch.Tensor,
    ctx_xy: torch.Tensor,
    ctx_mask: torch.Tensor | None,
    dt: float,
    radius_m: float = 2.0,
    ego_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample post-encroachment time against one context agent.

    Args:
        ego_xy: Ego positions of shape ``[B, T_e, 2]``.
        ctx_xy: Context positions of shape ``[B, T_c, 2]``.
        ctx_mask: Optional context boolean presence mask of shape ``[B, T_c]``.
        dt: Time step duration in seconds.
        radius_m: Spatial encroachment zone radius in metres.
        ego_mask: Optional ego boolean validity mask of shape ``[B, T_e]``.

    Returns:
        Per-sample minimum PET tensor of shape ``[B]`` in seconds (``inf`` if no encroachment).
    """
    ego, ctx, mask, emask = _aligned(ego_xy, ctx_xy, ctx_mask, ego_mask)
    # PET proxy: minimum time gap between ego and context occupying the same
    # conflict zone, allowing different timesteps rather than same-frame overlap.
    pairwise_dist = torch.linalg.norm(ego.unsqueeze(2) - ctx.unsqueeze(1), dim=-1)
    if mask is not None:
        pairwise_dist = pairwise_dist.masked_fill(~mask.unsqueeze(1), float("inf"))
    if emask is not None:
        pairwise_dist = pairwise_dist.masked_fill(
            ~emask.to(dtype=torch.bool).unsqueeze(2), float("inf"))
    near = pairwise_dist <= radius_m
    values = torch.full((ego.shape[0],), float("inf"), device=ego.device, dtype=ego.dtype)
    time_idx = torch.arange(ego.shape[1], device=ego.device, dtype=ego.dtype)
    gaps = (time_idx[:, None] - time_idx[None, :]).abs() * dt
    for b in range(ego.shape[0]):
        if near[b].any():
            values[b] = gaps.masked_fill(~near[b], float("inf")).min()
    return values


def _harsh_events(
    ego_xy: torch.Tensor,
    dt: float,
    ego_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count per-sample harsh braking and harsh acceleration timesteps.

    Args:
        ego_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        dt: Time step duration in seconds.
        ego_mask: Optional boolean validity mask of shape ``[B, T]``.

    Returns:
        Tuple ``(harsh_brake, harsh_accel)`` of per-sample count tensors ``[B]``.
    """
    batch = ego_xy.shape[0]
    if ego_xy.shape[1] < 3:
        zeros = torch.zeros(batch, device=ego_xy.device, dtype=ego_xy.dtype)
        return zeros, zeros
    velocity = torch.diff(ego_xy, dim=1) / dt
    speed = torch.linalg.norm(velocity, dim=-1)
    accel = torch.diff(speed, dim=1) / dt
    brake_hits = accel <= -3.0
    accel_hits = accel >= 2.5
    # accel[i] reads xy at i, i+1 and i+2, so all three must be real. Applied AFTER the
    # differencing so the valid-to-pad boundary spike is dropped rather than counted.
    valid = _ego_step_mask(ego_mask, ego_xy.shape[1], 3)
    if valid is not None:
        brake_hits = brake_hits & valid
        accel_hits = accel_hits & valid
    harsh_brake = brake_hits.sum(dim=1).to(dtype=ego_xy.dtype)
    harsh_accel = accel_hits.sum(dim=1).to(dtype=ego_xy.dtype)
    return harsh_brake, harsh_accel


def compute_safety_proxies(
    ego_xy: torch.Tensor,
    context_xy: list[torch.Tensor],
    *,
    context_masks: list[torch.Tensor] | None = None,
    dt: float = 0.04,
    ego_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute per-sample trajectory safety proxies against context agents.

    Args:
        ego_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        context_xy: List of context-agent position tensors of shape ``[B, T_c, 2]``.
        context_masks: Optional list of boolean presence masks ``[B, T_c]`` per context agent.
        dt: Time step duration in seconds.
        ego_mask: Optional boolean validity mask for ego of shape ``[B, T]``.

    Returns:
        Dictionary of per-sample ``[B]`` tensors: ``min_distance``,
        ``num_conflict_candidates``, ``min_ttc``, ``pet``, ``harsh_brake_events``,
        and ``harsh_accel_events``.
    """
    batch = ego_xy.shape[0]
    large = torch.full((batch,), float("inf"), device=ego_xy.device, dtype=ego_xy.dtype)
    if ego_mask is not None:
        ego_mask = ego_mask.to(device=ego_xy.device, dtype=torch.bool)
    harsh_brake, harsh_accel = _harsh_events(ego_xy, dt, ego_mask)
    if not context_xy:
        return {
            "min_distance": large,
            "num_conflict_candidates": torch.zeros(batch, device=ego_xy.device, dtype=ego_xy.dtype),
            "min_ttc": large.clone(),
            "pet": large.clone(),
            "harsh_brake_events": harsh_brake,
            "harsh_accel_events": harsh_accel,
        }

    mins = []
    conflicts = []
    ttcs = []
    pets = []
    for index, ctx in enumerate(context_xy):
        ctx = ctx.to(device=ego_xy.device, dtype=ego_xy.dtype)
        ctx_mask = None
        if context_masks is not None and index < len(context_masks):
            ctx_mask = context_masks[index].to(device=ego_xy.device, dtype=torch.bool)
        min_dist = pairwise_min_distance(ego_xy, ctx, ctx_mask, ego_mask)
        mins.append(min_dist)
        conflicts.append((min_dist < 10.0).to(dtype=ego_xy.dtype))
        ttcs.append(_min_ttc(ego_xy, ctx, ctx_mask, dt, ego_mask))
        pets.append(_pet(ego_xy, ctx, ctx_mask, dt, ego_mask=ego_mask))
    stacked_mins = torch.stack(mins, dim=0)
    stacked_conflicts = torch.stack(conflicts, dim=0)
    stacked_ttcs = torch.stack(ttcs, dim=0)
    stacked_pets = torch.stack(pets, dim=0)
    return {
        "min_distance": stacked_mins.min(dim=0).values,
        "num_conflict_candidates": stacked_conflicts.sum(dim=0),
        "min_ttc": stacked_ttcs.min(dim=0).values,
        "pet": stacked_pets.min(dim=0).values,
        "harsh_brake_events": harsh_brake,
        "harsh_accel_events": harsh_accel,
    }
