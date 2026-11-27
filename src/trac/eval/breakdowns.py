# TRAC: Module for breakdowns (src/trac/eval/breakdowns.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from .emissions_vtmicro import compute_emissions_proxy
from .safety_proxies import compute_safety_proxies

TTC_CONFLICT_THRESHOLD_S = 3.0


def aggregate_by_class(
    metric_values: dict[str, torch.Tensor],
    class_ids: torch.Tensor,
) -> dict[int, dict[str, float]]:
    """Aggregate per-sample metric tensors ``[B]`` by integer class ID.

    Args:
        metric_values: Mapping from metric name to per-sample tensor of shape ``[B]``.
        class_ids: Integer tensor of class IDs of shape ``[B]``.

    Returns:
        Dictionary keyed by integer class ID mapping to mean metric dictionaries.
    """
    result: dict[int, dict[str, float]] = {}
    for cls_id in class_ids.unique():
        mask = class_ids == cls_id
        result[int(cls_id.item())] = {
            key: float(vals[mask].mean().detach().cpu())
            for key, vals in metric_values.items()
        }
    return result


def aggregate_by_scene_type(
    metric_values: dict[str, torch.Tensor],
    scene_types: list[str],
) -> dict[str, dict[str, float]]:
    """Aggregate per-sample metric tensors ``[B]`` by scene-type string label.

    Args:
        metric_values: Mapping from metric name to per-sample tensor of shape ``[B]``.
        scene_types: List of scene-type labels of length ``B``.

    Returns:
        Dictionary keyed by scene type mapping to mean metric dictionaries.
    """
    unique_types = set(scene_types)
    result: dict[str, dict[str, float]] = {}
    for stype in unique_types:
        indices = [i for i, s in enumerate(scene_types) if s == stype]
        idx_tensor = torch.tensor(indices, dtype=torch.long)
        result[stype] = {
            key: float(vals[idx_tensor].mean().detach().cpu())
            for key, vals in metric_values.items()
        }
    return result


def compute_scene_types(
    ego_positions_xy: torch.Tensor,
    context_positions_xy: list[torch.Tensor],
    ego_mask: torch.Tensor,
    *,
    dt: float = 0.04,
    ttc_threshold: float = TTC_CONFLICT_THRESHOLD_S,
    context_masks: list[torch.Tensor] | None = None,
) -> list[str]:
    """Classify each sample in a batch as ``"conflict"`` or ``"non_conflict"``.

    A scene is ``"conflict"`` if any context agent has estimated TTC < ``ttc_threshold``
    at any timestep. TTC = distance / closing_speed (when positive/closing).

    When ``context_masks`` is supplied (one ``[B, T]`` bool tensor per context agent),
    frames where the agent is absent are excluded. This matters for time-aligned
    context: agents placed at a nonzero ego-relative offset are zero-padded outside
    their occupancy window, and the pad-to-real boundary would otherwise fabricate a
    huge closing speed and a spurious conflict. Pairs are only evaluated where both
    endpoints are present.

    Args:
        ego_positions_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        context_positions_xy: List of per-context-agent position tensors ``[B, T_c, 2]``.
        ego_mask: Boolean validity mask for ego timesteps of shape ``[B, T]``.
        dt: Time step duration in seconds.
        ttc_threshold: Time-to-collision threshold in seconds defining a conflict.
        context_masks: Optional list of boolean presence masks ``[B, T_c]`` per context agent.

    Returns:
        List of ``B`` labels, each ``"conflict"`` or ``"non_conflict"``.
    """
    B = ego_positions_xy.shape[0]
    labels = ["non_conflict"] * B

    if not context_positions_xy:
        return labels

    for idx, ctx in enumerate(context_positions_xy):
        # ctx: [B, T_c, 2], ego: [B, T, 2]
        # Use min time length to align
        T_ego = ego_positions_xy.shape[1]
        T_ctx = ctx.shape[1]
        T = min(T_ego, T_ctx)
        ego = ego_positions_xy[:, :T, :]
        c = ctx[:, :T, :]

        diff = ego - c
        dist = torch.linalg.norm(diff, dim=-1)  # [B, T]

        agent_mask = None
        if context_masks is not None and idx < len(context_masks) and isinstance(context_masks[idx], torch.Tensor):
            agent_mask = context_masks[idx][:, :T].to(dtype=torch.bool, device=dist.device)
            # Absent frames carry no real position; exclude them from distance.
            dist = dist.masked_fill(~agent_mask, float("inf"))

        # closing_speed = -d(dist)/dt
        dist_diff = torch.diff(dist, dim=-1)  # [B, T-1]
        closing_speed = -dist_diff / dt  # [B, T-1]

        # TTC = dist[:-1] / closing_speed when closing_speed > 0
        dist_prev = dist[:, :-1]  # [B, T-1]
        ttc = torch.where(
            closing_speed > 0,
            dist_prev / closing_speed,
            torch.full_like(closing_speed, float("inf")),
        )

        if agent_mask is not None:
            # Only consecutive pairs where the agent is present at both ends give a
            # meaningful closing speed; everything else is pushed beyond threshold.
            pair_valid = agent_mask[:, :-1] & agent_mask[:, 1:]
            ttc = ttc.masked_fill(~pair_valid, float("inf"))

        conflict = (ttc < ttc_threshold).any(dim=-1)  # [B]
        for b in range(B):
            if conflict[b].item():
                labels[b] = "conflict"

    return labels


def aggregate_emissions_by_class(
    positions_xy: torch.Tensor,
    class_ids: torch.Tensor,
    *,
    dt: float = 0.04,
) -> dict[int, dict[str, float]]:
    """Compute per-sample VT-Micro emissions proxies and aggregate by class ID.

    Args:
        positions_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        class_ids: Integer class ID tensor of shape ``[B]``.
        dt: Time step duration in seconds.

    Returns:
        Dictionary mapping integer class IDs to mean emissions proxy dicts.
    """
    metric_values = compute_emissions_proxy(positions_xy, dt=dt)
    return aggregate_by_class(metric_values, class_ids)


def aggregate_emissions_by_scene_type(
    positions_xy: torch.Tensor,
    scene_types: list[str],
    *,
    dt: float = 0.04,
) -> dict[str, dict[str, float]]:
    """Compute per-sample VT-Micro emissions proxies and aggregate by scene type.

    Args:
        positions_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        scene_types: List of scene-type labels of length ``B``.
        dt: Time step duration in seconds.

    Returns:
        Dictionary mapping scene-type labels to mean emissions proxy dicts.
    """
    metric_values = compute_emissions_proxy(positions_xy, dt=dt)
    return aggregate_by_scene_type(metric_values, scene_types)


def aggregate_safety_by_class(
    ego_xy: torch.Tensor,
    context_xy: list[torch.Tensor],
    class_ids: torch.Tensor,
    *,
    dt: float = 0.04,
    ego_mask: torch.Tensor | None = None,
) -> dict[int, dict[str, float]]:
    """Compute per-sample safety proxies and aggregate by class ID.

    Args:
        ego_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        context_xy: List of per-context-agent position tensors ``[B, T_c, 2]``.
        class_ids: Integer class ID tensor of shape ``[B]``.
        dt: Time step duration in seconds.
        ego_mask: Optional boolean ego validity mask of shape ``[B, T]``.

    Returns:
        Dictionary mapping integer class IDs to mean safety proxy dicts.
    """
    metric_values = compute_safety_proxies(ego_xy, context_xy, dt=dt, ego_mask=ego_mask)
    return aggregate_by_class(metric_values, class_ids)


def aggregate_safety_by_scene_type(
    ego_xy: torch.Tensor,
    context_xy: list[torch.Tensor],
    scene_types: list[str],
    *,
    dt: float = 0.04,
    ego_mask: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-sample safety proxies and aggregate by scene type.

    Args:
        ego_xy: Ego trajectory positions of shape ``[B, T, 2]``.
        context_xy: List of per-context-agent position tensors ``[B, T_c, 2]``.
        scene_types: List of scene-type labels of length ``B``.
        dt: Time step duration in seconds.
        ego_mask: Optional boolean ego validity mask of shape ``[B, T]``.

    Returns:
        Dictionary mapping scene-type labels to mean safety proxy dicts.
    """
    metric_values = compute_safety_proxies(ego_xy, context_xy, dt=dt, ego_mask=ego_mask)
    return aggregate_by_scene_type(metric_values, scene_types)
