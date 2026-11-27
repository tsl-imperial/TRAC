# TRAC: Module for diagnostics (src/trac/eval/diagnostics.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from trac.losses.physics_regularization import compute_constraint_diagnostics
from trac.models.state_derivation import derive_4d_state_from_positions, derive_kinematic_state
from trac.utils import wrap_to_pi_torch


@dataclass(slots=True)
class TimingRecord:
    module1_s: float
    module2_s: float | None
    module3_s: float | None
    projection_s: float | None
    total_neural_s: float


def _sync_if_cuda(device: torch.device) -> None:
    """Synchronise CUDA kernels when ``device`` is a CUDA device.

    Args:
        device: PyTorch device to synchronise if CUDA.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()


def _timed_call(
    fn: Callable[..., Any],
    *args: Any,
    device: torch.device,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Execute ``fn(*args, **kwargs)`` with CUDA synchronisation and wall-clock timing.

    Args:
        fn: Callable to time.
        *args: Positional arguments forwarded to ``fn``.
        device: PyTorch device used for pre/post CUDA synchronisation.
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        Tuple ``(result, elapsed_seconds)``.
    """
    _sync_if_cuda(device)
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    _sync_if_cuda(device)
    return result, time.perf_counter() - t0


def time_forward_pass(model: torch.nn.Module, batch: dict[str, torch.Tensor], *, n_repeats: int = 10) -> TimingRecord:
    """Run the forward pass multiple times and return average per-module timings.

    Supports EndpointResidualModel (Module 1 only), Module12Cascade, and
    Module123Cascade.  Uses torch.cuda.synchronize() before timing on GPU.

    Args:
        model: Neural module or cascade to benchmark.
        batch: Collated input batch containing at minimum ``ego_prior_xy``.
        n_repeats: Number of timed forward passes to average over.

    Returns:
        ``TimingRecord`` containing mean per-module and total neural durations in seconds.
    """
    from trac.models.endpoint_residual_model import EndpointResidualModel, Module12Cascade
    from trac.models.kinematic_regularizer import Module123Cascade

    device = next(model.parameters(), torch.tensor(0.0)).device

    ego_prior_xy = batch["ego_prior_xy"]
    ego_mask = batch.get("ego_mask")
    context_priors_xy = batch.get("context_priors_xy")
    context_masks = batch.get("context_masks")

    m1_total = 0.0
    m2_total = 0.0
    m3_total = 0.0

    with torch.no_grad():
        if isinstance(model, Module123Cascade):
            for _ in range(n_repeats):
                _, t1 = _timed_call(
                    model.module1,
                    ego_prior_xy,
                    device=device,
                    ego_mask=ego_mask,
                    context_priors_xy=context_priors_xy,
                    context_masks=context_masks,
                )
                m1_out = model.module1(
                    ego_prior_xy,
                    ego_mask=ego_mask,
                    context_priors_xy=context_priors_xy,
                    context_masks=context_masks,
                )
                _, t2 = _timed_call(
                    model.module2,
                    device=device,
                    ego_positions_xy=m1_out["corrected_ego_xy"],
                    ego_mask=m1_out["ego_mask"],
                    context_positions_xy=m1_out["corrected_context_xy"],
                    context_masks=m1_out["context_masks"],
                )
                m1_total += t1
                m2_total += t2
            # module3 timing: needs derived state from module1+2 output
            for _ in range(n_repeats):
                m12_out = model.module1(
                    ego_prior_xy,
                    ego_mask=ego_mask,
                    context_priors_xy=context_priors_xy,
                    context_masks=context_masks,
                )
                m2_out = model.module2(
                    ego_positions_xy=m12_out["corrected_ego_xy"],
                    ego_mask=m12_out["ego_mask"],
                    context_positions_xy=m12_out["corrected_context_xy"],
                    context_masks=m12_out["context_masks"],
                )
                corrected_xy = m12_out.get("corrected_ego_xy")
                state_4d = derive_4d_state_from_positions(
                    corrected_xy,
                    mask=m12_out["ego_mask"],
                    dt=batch.get("dt", 0.04),
                )
                _, t3 = _timed_call(model.module3, state_4d, device=device, mask=m12_out["ego_mask"])
                m3_total += t3

            m1_s = m1_total / n_repeats
            m2_s = m2_total / n_repeats
            m3_s = m3_total / n_repeats
            return TimingRecord(
                module1_s=m1_s,
                module2_s=m2_s,
                module3_s=m3_s,
                projection_s=None,
                total_neural_s=m1_s + m2_s + m3_s,
            )

        elif isinstance(model, Module12Cascade):
            for _ in range(n_repeats):
                _, t1 = _timed_call(
                    model.module1,
                    ego_prior_xy,
                    device=device,
                    ego_mask=ego_mask,
                    context_priors_xy=context_priors_xy,
                    context_masks=context_masks,
                )
                m1_out = model.module1(
                    ego_prior_xy,
                    ego_mask=ego_mask,
                    context_priors_xy=context_priors_xy,
                    context_masks=context_masks,
                )
                _, t2 = _timed_call(
                    model.module2,
                    device=device,
                    ego_positions_xy=m1_out["corrected_ego_xy"],
                    ego_mask=m1_out["ego_mask"],
                    context_positions_xy=m1_out["corrected_context_xy"],
                    context_masks=m1_out["context_masks"],
                )
                m1_total += t1
                m2_total += t2

            m1_s = m1_total / n_repeats
            m2_s = m2_total / n_repeats
            return TimingRecord(
                module1_s=m1_s,
                module2_s=m2_s,
                module3_s=None,
                projection_s=None,
                total_neural_s=m1_s + m2_s,
            )

        else:
            # EndpointResidualModel or any single-module model
            for _ in range(n_repeats):
                _, t1 = _timed_call(
                    model,
                    ego_prior_xy,
                    device=device,
                    ego_mask=ego_mask,
                    context_priors_xy=context_priors_xy,
                    context_masks=context_masks,
                )
                m1_total += t1

            m1_s = m1_total / n_repeats
            return TimingRecord(
                module1_s=m1_s,
                module2_s=None,
                module3_s=None,
                projection_s=None,
                total_neural_s=m1_s,
            )


def residual_magnitude_summary(residual_xy: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Summarise residual magnitudes over valid timesteps.

    Args:
        residual_xy: ``[B, T, 2]`` residual tensor.
        mask: ``[B, T]`` boolean validity mask.

    Returns:
        Dict with mean/max/p95 L2 residual and fraction of near-zero timesteps.
    """
    if residual_xy.ndim != 3 or residual_xy.shape[-1] != 2:
        raise ValueError("residual_xy must have shape [B, T, 2].")
    if mask.ndim != 2 or mask.shape != residual_xy.shape[:2]:
        raise ValueError("mask must have shape [B, T] matching residual_xy.")

    l2 = torch.linalg.norm(residual_xy, dim=-1)  # [B, T]
    mask_bool = mask.to(dtype=torch.bool)
    valid_l2 = l2[mask_bool]

    if valid_l2.numel() == 0:
        return {
            "mean_l2_residual": 0.0,
            "max_l2_residual": 0.0,
            "p95_l2_residual": 0.0,
            "frac_near_zero": 1.0,
        }

    mean_l2 = float(valid_l2.mean().item())
    max_l2 = float(valid_l2.max().item())
    p95_l2 = float(torch.quantile(valid_l2.float(), 0.95).item())
    frac_near_zero = float((valid_l2 < 0.01).float().mean().item())

    return {
        "mean_l2_residual": mean_l2,
        "max_l2_residual": max_l2,
        "p95_l2_residual": p95_l2,
        "frac_near_zero": frac_near_zero,
    }


def unicycle_heading_residual(state_7d: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Compare stored heading in 7D state against heading inferred from velocities.

    At stationary timesteps (speed < 0.1 m/s), heading is filled in by
    ``derive_kinematic_state`` so residuals are expected to be larger there.
    Those timesteps are counted separately via ``frac_stationary_timesteps``.

    Args:
        state_7d: ``[B, T, 7]`` derived kinematic state.
        mask: ``[B, T]`` boolean validity mask.

    Returns:
        Dict with mean/max heading residual and fraction of stationary timesteps.
    """
    if state_7d.ndim != 3 or state_7d.shape[-1] != 7:
        raise ValueError("state_7d must have shape [B, T, 7].")
    if mask.ndim != 2 or mask.shape != state_7d.shape[:2]:
        raise ValueError("mask must have shape [B, T] matching state_7d.")

    mask_bool = mask.to(dtype=torch.bool)

    vx = state_7d[..., 3]
    vy = state_7d[..., 4]
    stored_heading = state_7d[..., 2]

    inferred_heading = torch.atan2(vy, vx)
    residual = wrap_to_pi_torch(stored_heading - inferred_heading).abs()

    speed = torch.linalg.norm(state_7d[..., 3:5], dim=-1)
    stationary = speed < 0.1

    valid_residual = residual[mask_bool]
    valid_stationary = stationary[mask_bool]

    if valid_residual.numel() == 0:
        return {
            "mean_heading_residual_rad": 0.0,
            "max_heading_residual_rad": 0.0,
            "frac_stationary_timesteps": 0.0,
        }

    mean_res = float(valid_residual.mean().item())
    max_res = float(valid_residual.max().item())
    frac_stationary = float(valid_stationary.float().mean().item())

    return {
        "mean_heading_residual_rad": mean_res,
        "max_heading_residual_rad": max_res,
        "frac_stationary_timesteps": frac_stationary,
    }


def derived_label_recovery_diagnostics(
    positions_xy: torch.Tensor,
    mask: torch.Tensor,
    *,
    dt: float = 0.04,
) -> dict[str, float]:
    """Check how well derived kinematic labels are internally consistent.

    Derives the 7D state from ``positions_xy``, then checks:

    - Position recovery: integrate ``[vx, vy]`` forward and compare to original.
    - Heading consistency: compare stored heading against ``atan2(vy, vx)`` at
      non-stationary timesteps (speed > 0.1 m/s).
    - Acceleration consistency: compare stored ``[ax, ay]`` against finite
      differences of ``[vx, vy]``.

    Args:
        positions_xy: ``[B, T, 2]`` ground-truth positions.
        mask: ``[B, T]`` boolean validity mask.
        dt: Timestep in seconds.

    Returns:
        Dict with MAE metrics for each consistency check.
    """
    if positions_xy.ndim != 3 or positions_xy.shape[-1] != 2:
        raise ValueError("positions_xy must have shape [B, T, 2].")
    if mask.ndim != 2 or mask.shape != positions_xy.shape[:2]:
        raise ValueError("mask must have shape [B, T] matching positions_xy.")

    mask_bool = mask.to(dtype=torch.bool)
    state_7d = derive_kinematic_state(positions_xy, mask=mask_bool, dt=dt)

    vx = state_7d[..., 3]
    vy = state_7d[..., 4]
    ax = state_7d[..., 5]
    ay = state_7d[..., 6]
    stored_heading = state_7d[..., 2]

    # Position recovery: cumulative sum of velocities starting from first valid position.
    B, T, _ = positions_xy.shape
    integrated_xy = torch.zeros_like(positions_xy)
    for b in range(B):
        valid_indices = torch.nonzero(mask_bool[b], as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            continue
        t0 = int(valid_indices[0].item())
        integrated_xy[b, t0] = positions_xy[b, t0]
        for i in range(1, valid_indices.numel()):
            t_prev = int(valid_indices[i - 1].item())
            t_curr = int(valid_indices[i].item())
            # Use trapezoid rule consistent with masked_first_derivative
            step_dt = (t_curr - t_prev) * dt
            integrated_xy[b, t_curr] = integrated_xy[b, t_prev] + step_dt * 0.5 * (
                torch.stack([vx[b, t_prev], vy[b, t_prev]])
                + torch.stack([vx[b, t_curr], vy[b, t_curr]])
            )

    pos_error = (integrated_xy - positions_xy).abs()
    valid_pos_error = pos_error[mask_bool]
    position_recovery_mae = float(valid_pos_error.mean().item()) if valid_pos_error.numel() > 0 else 0.0

    # Heading consistency at non-stationary timesteps
    speed = torch.linalg.norm(state_7d[..., 3:5], dim=-1)
    moving_mask = mask_bool & (speed > 0.1)
    inferred_heading = torch.atan2(vy, vx)
    heading_error = wrap_to_pi_torch(stored_heading - inferred_heading).abs()
    valid_heading_error = heading_error[moving_mask]
    heading_consistency_mae = float(valid_heading_error.mean().item()) if valid_heading_error.numel() > 0 else 0.0

    # Acceleration consistency: compare stored ax/ay vs finite differences of vx/vy
    # Use simple forward difference: (vx[t+1] - vx[t]) / dt
    vx_diff = torch.zeros_like(vx)
    vy_diff = torch.zeros_like(vy)
    valid_pairs = mask_bool[:, 1:] & mask_bool[:, :-1]
    vx_diff[:, :-1] = torch.where(valid_pairs, (vx[:, 1:] - vx[:, :-1]) / dt, torch.zeros_like(vx[:, :-1]))
    vy_diff[:, :-1] = torch.where(valid_pairs, (vy[:, 1:] - vy[:, :-1]) / dt, torch.zeros_like(vy[:, :-1]))

    accel_error_x = (ax[:, :-1] - vx_diff[:, :-1]).abs()
    accel_error_y = (ay[:, :-1] - vy_diff[:, :-1]).abs()
    accel_error = (accel_error_x + accel_error_y) / 2.0
    valid_accel_error = accel_error[valid_pairs]
    accel_consistency_mae = float(valid_accel_error.mean().item()) if valid_accel_error.numel() > 0 else 0.0

    return {
        "position_recovery_mae": position_recovery_mae,
        "heading_consistency_mae_rad": heading_consistency_mae,
        "accel_consistency_mae": accel_consistency_mae,
    }


def run_diagnostics(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    dt: float = 0.04,
    k_boundary_exclusion: int = 2,
) -> dict[str, Any]:
    """High-level diagnostic combining timing, residuals, and constraint metrics.

    Args:
        model: Neural network model (EndpointResidualModel, Module12Cascade, or
            Module123Cascade).
        batch: Dict containing at minimum ``ego_prior_xy`` and ``ego_mask``.
        dt: Timestep in seconds.
        k_boundary_exclusion: Boundary steps to exclude from constraint diagnostics.

    Returns:
        Nested dict suitable for JSON serialisation.
    """
    timing = time_forward_pass(model, batch)

    with torch.no_grad():
        out = model(
            batch["ego_prior_xy"],
            ego_mask=batch.get("ego_mask"),
            context_priors_xy=batch.get("context_priors_xy"),
            context_masks=batch.get("context_masks"),
        )

    ego_mask = out.get("ego_mask", batch.get("ego_mask"))
    if ego_mask is None:
        B, T = batch["ego_prior_xy"].shape[:2]
        ego_mask = torch.ones(B, T, dtype=torch.bool, device=batch["ego_prior_xy"].device)

    corrected_ego_xy = out["corrected_ego_xy"]
    ego_residual_xy = out.get("ego_residual_xy")

    # 4D state for model-feeding paths (constraint diagnostics)
    state_4d = derive_4d_state_from_positions(corrected_ego_xy, mask=ego_mask, dt=dt)
    # 7D state for dataset-audit paths (heading residual, label recovery)
    state_7d = derive_kinematic_state(corrected_ego_xy, mask=ego_mask, dt=dt)

    residual_summary: dict[str, float] = {}
    if ego_residual_xy is not None:
        residual_summary = residual_magnitude_summary(ego_residual_xy, ego_mask)

    heading_diag = unicycle_heading_residual(state_7d, ego_mask)

    recovery_diag = derived_label_recovery_diagnostics(corrected_ego_xy, ego_mask, dt=dt)

    constraint_diag = compute_constraint_diagnostics(
        state_4d,
        mask=ego_mask,
        k_boundary_exclusion=k_boundary_exclusion,
        dt=dt,
    )

    return {
        "timing": {
            "module1_s": timing.module1_s,
            "module2_s": timing.module2_s,
            "module3_s": timing.module3_s,
            "projection_s": timing.projection_s,
            "total_neural_s": timing.total_neural_s,
        },
        "residual_magnitude": residual_summary,
        "unicycle_heading": heading_diag,
        "label_recovery": recovery_diag,
        "constraint_diagnostics": constraint_diag,
    }
