# TRAC: Module for state derivation (src/trac/models/state_derivation.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.utils import wrap_to_pi_torch


STATE_DIM = 4
STATE_DIM_7 = 7
POSITION_SLICE = slice(0, 2)
HEADING_INDEX = 2
SPEED_INDEX = 3

SEVEN_CHANNEL_POSITION_SLICE = slice(0, 2)
SEVEN_CHANNEL_HEADING_INDEX = 2
SEVEN_CHANNEL_VELOCITY_SLICE = slice(3, 5)
SEVEN_CHANNEL_ACCELERATION_SLICE = slice(5, 7)

# Back-compat aliases (deprecated: use SEVEN_CHANNEL_* names)
VELOCITY_SLICE = SEVEN_CHANNEL_VELOCITY_SLICE
ACCELERATION_SLICE = SEVEN_CHANNEL_ACCELERATION_SLICE


def _ensure_batch(values: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Ensure ``values`` and ``mask`` have a leading batch dimension.

    Args:
        values: Trajectory tensor of shape ``[steps, dims]`` or ``[batch, steps, dims]``.
        mask: Optional validity mask of shape ``[steps]`` or ``[batch, steps]``.

    Returns:
        Tuple ``(values, mask, squeeze)`` where ``squeeze`` is True if a batch
        dimension was added.
    """
    squeeze = values.ndim == 2
    if squeeze:
        values = values.unsqueeze(0)
    if mask is not None and mask.ndim == 1:
        mask = mask.unsqueeze(0)
    return values, mask, squeeze



def _build_time_grid(dt: float | torch.Tensor, batch_size: int, steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build a ``[batch_size, steps]`` relative timestamp grid from ``dt``.

    Args:
        dt: Scalar timestep, 1D/2D per-step increments of length ``steps - 1``,
            or 1D/2D timestamps of length ``steps``.
        batch_size: Number of trajectories in the batch.
        steps: Temporal length of each sequence.
        device: Target tensor device.
        dtype: Target floating-point dtype.

    Returns:
        Relative timestamp tensor of shape ``[batch_size, steps]``.
    """
    if isinstance(dt, (float, int)):
        return torch.arange(steps, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1) * float(dt)
    dt_tensor = dt.to(device=device, dtype=dtype)
    if dt_tensor.ndim == 0:
        return torch.arange(steps, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1) * float(dt_tensor)
    if dt_tensor.ndim == 1:
        if dt_tensor.numel() == steps - 1:
            increments = torch.cat([torch.zeros(1, device=device, dtype=dtype), dt_tensor], dim=0)
            return increments.cumsum(dim=0, dtype=dtype).unsqueeze(0).expand(batch_size, -1)
        if dt_tensor.numel() == steps:
            base = dt_tensor - dt_tensor[..., :1]
            return base.unsqueeze(0).expand(batch_size, -1)
    if dt_tensor.ndim == 2:
        if dt_tensor.shape == (batch_size, steps - 1):
            zeros = torch.zeros(batch_size, 1, device=device, dtype=dtype)
            return torch.cat([zeros, dt_tensor], dim=-1).cumsum(dim=-1, dtype=dtype)
        if dt_tensor.shape == (batch_size, steps):
            return dt_tensor - dt_tensor[:, :1]
    raise ValueError(f"Unsupported dt shape {tuple(dt_tensor.shape)} for sequence length {steps}.")



def _masked_first_derivative_reference(
    values: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    dt: float | torch.Tensor = 0.04,
) -> torch.Tensor:
    """Loop reference implementation retained for equivalence tests only.

    Semantics are identical to the public masked_first_derivative. Do not call
    from production code.

    Args:
        values: Input sequence of shape ``[steps, dims]`` or ``[batch, steps, dims]``.
        mask: Optional boolean validity mask of shape ``[steps]`` or ``[batch, steps]``.
        dt: Scalar timestep, increment tensor, or timestamp tensor in seconds.

    Returns:
        First time-derivative tensor with the same shape as ``values``.
    """
    values, mask, squeeze = _ensure_batch(values, mask)
    batch_size, steps, dims = values.shape
    if mask is None:
        mask = torch.ones(batch_size, steps, device=values.device, dtype=torch.bool)
    else:
        mask = mask.to(device=values.device, dtype=torch.bool)

    times = _build_time_grid(dt, batch_size, steps, values.device, values.dtype)
    derivatives = torch.zeros_like(values)

    for batch_index in range(batch_size):
        valid_indices = torch.nonzero(mask[batch_index], as_tuple=False).flatten().tolist()
        if not valid_indices:
            continue
        for local_index, time_index in enumerate(valid_indices):
            prev_index = valid_indices[local_index - 1] if local_index > 0 else None
            next_index = valid_indices[local_index + 1] if local_index + 1 < len(valid_indices) else None
            if prev_index is not None and next_index is not None:
                delta = values[batch_index, next_index] - values[batch_index, prev_index]
                delta_t = times[batch_index, next_index] - times[batch_index, prev_index]
            elif next_index is not None:
                delta = values[batch_index, next_index] - values[batch_index, time_index]
                delta_t = times[batch_index, next_index] - times[batch_index, time_index]
            elif prev_index is not None:
                delta = values[batch_index, time_index] - values[batch_index, prev_index]
                delta_t = times[batch_index, time_index] - times[batch_index, prev_index]
            else:
                delta = torch.zeros(dims, device=values.device, dtype=values.dtype)
                delta_t = torch.tensor(1.0, device=values.device, dtype=values.dtype)
            derivatives[batch_index, time_index] = delta / delta_t.clamp_min(torch.finfo(values.dtype).eps)

    if squeeze:
        return derivatives.squeeze(0)
    return derivatives


def masked_first_derivative(
    values: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    dt: float | torch.Tensor = 0.04,
) -> torch.Tensor:
    """Differentiate along time using valid neighbors only.

    Interior valid points use the central difference over their nearest valid neighbors.
    The first valid point uses a one-sided forward difference to its single valid neighbor.
    The last valid point uses a one-sided backward difference from its single valid neighbor.
    An isolated single valid point yields zero. Invalid timesteps are set to zero.

    Vectorized via cummax-style prev-valid and cummin-style next-valid index construction,
    gather, and elementwise case selection. Semantics are bit-exact to the loop reference.

    Args:
        values: Input sequence of shape ``[steps, dims]`` or ``[batch, steps, dims]``.
        mask: Optional boolean validity mask of shape ``[steps]`` or ``[batch, steps]``.
        dt: Scalar timestep, increment tensor, or timestamp tensor in seconds.

    Returns:
        First time-derivative tensor with the same shape as ``values``.
    """
    values, mask, squeeze = _ensure_batch(values, mask)
    batch_size, steps, dims = values.shape
    if mask is None:
        mask = torch.ones(batch_size, steps, device=values.device, dtype=torch.bool)
    else:
        mask = mask.to(device=values.device, dtype=torch.bool)

    times = _build_time_grid(dt, batch_size, steps, values.device, values.dtype)
    device = values.device

    idx = torch.arange(steps, device=device)  # [T]

    # prev_valid[b, t] = index of nearest preceding valid timestep, sentinel -1 if none.
    # Build by cummax of (idx where valid else -1), then shift right by one position so the
    # result is strictly before t (not including t itself).
    prev_src = torch.where(
        mask,
        idx.unsqueeze(0).expand(batch_size, steps),
        torch.full((batch_size, steps), -1, device=device, dtype=torch.long),
    )
    prev_cummax = torch.cummax(prev_src, dim=-1).values  # [B, T]
    prev_valid = torch.cat(
        [
            torch.full((batch_size, 1), -1, device=device, dtype=torch.long),
            prev_cummax[:, :-1],
        ],
        dim=-1,
    )  # [B, T], prev_valid[b, t] = last valid index in [0, t-1] or -1

    # next_valid[b, t] = index of nearest following valid timestep, sentinel steps if none.
    # Build by cummin of (idx where valid else steps) in flipped time, shift, then flip back
    # so the result is strictly after t.
    next_src = torch.where(
        mask,
        idx.unsqueeze(0).expand(batch_size, steps),
        torch.full((batch_size, steps), steps, device=device, dtype=torch.long),
    )
    next_cummin_flip = torch.cummin(next_src.flip(-1), dim=-1).values  # [B, T] in flipped order
    next_valid = torch.cat(
        [
            torch.full((batch_size, 1), steps, device=device, dtype=torch.long),
            next_cummin_flip[:, :-1],
        ],
        dim=-1,
    ).flip(-1)  # [B, T], next_valid[b, t] = first valid index in [t+1, T-1] or steps

    has_prev = prev_valid >= 0       # [B, T]
    has_next = next_valid < steps    # [B, T]

    eps_val = torch.finfo(values.dtype).eps

    # Clamp indices to valid range for safe gather at out-of-sentinel positions.
    safe_prev = prev_valid.clamp(min=0)
    safe_next = next_valid.clamp(max=steps - 1)

    safe_prev_exp = safe_prev.unsqueeze(-1).expand(batch_size, steps, dims)
    safe_next_exp = safe_next.unsqueeze(-1).expand(batch_size, steps, dims)

    vals_prev = values.gather(1, safe_prev_exp)   # [B, T, D]
    vals_next = values.gather(1, safe_next_exp)   # [B, T, D]
    t_prev = times.gather(1, safe_prev)           # [B, T]
    t_next = times.gather(1, safe_next)           # [B, T]

    # Three difference forms, computed for all positions and then selected.
    # Central diff: nearest prev and next valid neighbors (interior valid points).
    deriv_central = (vals_next - vals_prev) / (t_next - t_prev).clamp_min(eps_val).unsqueeze(-1)

    # Forward diff: self and next valid neighbor (first valid point, no prev).
    deriv_fwd = (vals_next - values) / (t_next - times).clamp_min(eps_val).unsqueeze(-1)

    # Backward diff: prev valid neighbor and self (last valid point, no next).
    deriv_bwd = (values - vals_prev) / (times - t_prev).clamp_min(eps_val).unsqueeze(-1)

    zeros = torch.zeros_like(values)

    # Select per timestep, then zero invalid positions.
    derivatives = torch.where(
        (has_prev & has_next).unsqueeze(-1),
        deriv_central,
        torch.where(
            (~has_prev & has_next).unsqueeze(-1),
            deriv_fwd,
            torch.where(
                (has_prev & ~has_next).unsqueeze(-1),
                deriv_bwd,
                zeros,
            ),
        ),
    )
    derivatives = torch.where(mask.unsqueeze(-1), derivatives, zeros)

    if squeeze:
        return derivatives.squeeze(0)
    return derivatives



def _fill_stationary_heading_reference(
    heading: torch.Tensor,
    speed: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Loop reference implementation retained for equivalence tests only.

    Semantics are identical to the public _fill_stationary_heading. Do not call
    from production code.

    Args:
        heading: Raw heading angles in radians of shape ``[batch, steps]``.
        speed: Speed magnitudes in m/s of shape ``[batch, steps]``.
        mask: Boolean validity mask of shape ``[batch, steps]``.
        eps: Speed threshold below or equal to which a step is treated as stationary.

    Returns:
        Wrapped heading angles in ``[-pi, pi]`` of shape ``[batch, steps]``.
    """
    filled = heading.clone()
    batch_size = heading.shape[0]
    for batch_index in range(batch_size):
        previous_heading = torch.tensor(0.0, device=heading.device, dtype=heading.dtype)
        for time_index in range(heading.shape[1]):
            if not mask[batch_index, time_index]:
                continue
            if speed[batch_index, time_index] > eps:
                previous_heading = filled[batch_index, time_index]
            else:
                filled[batch_index, time_index] = previous_heading
        next_heading = previous_heading
        for time_index in range(heading.shape[1] - 1, -1, -1):
            if not mask[batch_index, time_index]:
                continue
            if speed[batch_index, time_index] > eps:
                next_heading = filled[batch_index, time_index]
            else:
                filled[batch_index, time_index] = next_heading
    return wrap_to_pi_torch(filled)


def _fill_stationary_heading(
    heading: torch.Tensor,
    speed: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fill stationary headings with the nearest next moving heading then wrap.

    A masked stationary point (speed <= eps) takes the heading of the nearest masked
    moving point strictly later in time when one exists. If no such point exists, it
    falls back to the last masked moving heading in the sequence overall, then 0.0 if
    there are no moving points. Masked moving points keep their heading. Unmasked points
    are untouched before the final wrap. The final wrap_to_pi_torch call is applied.

    Vectorized via a flipped cummin scan for next-moving index and a forward cummax scan
    for the last-moving fallback. Semantics are bit-exact to the loop reference.

    Args:
        heading: Raw heading angles in radians of shape ``[batch, steps]``.
        speed: Speed magnitudes in m/s of shape ``[batch, steps]``.
        mask: Boolean validity mask of shape ``[batch, steps]``.
        eps: Speed threshold below or equal to which a step is treated as stationary.

    Returns:
        Wrapped heading angles in ``[-pi, pi]`` of shape ``[batch, steps]``.
    """
    batch_size, steps = heading.shape
    device = heading.device
    dtype = heading.dtype

    moving = mask & (speed > eps)  # [B, T] masked points that are moving
    idx = torch.arange(steps, device=device)  # [T]

    # next_moving_idx[b, t] = smallest t' >= t where moving[b, t'] is True, or steps if none.
    # For stationary t this is strictly greater than t (the sentinel steps is placed there).
    # For moving t this equals t itself (the index is placed there), which is harmless since
    # stationary_masked excludes moving points from the fill step below.
    next_moving_src = torch.where(
        moving,
        idx.unsqueeze(0).expand(batch_size, steps),
        torch.full((batch_size, steps), steps, device=device, dtype=torch.long),
    )
    next_moving_idx = torch.cummin(next_moving_src.flip(-1), dim=-1).values.flip(-1)  # [B, T]

    has_next_moving = next_moving_idx < steps  # [B, T]

    # Gather the heading at each next moving position for the fill target.
    safe_next_moving = next_moving_idx.clamp(max=steps - 1)
    next_moving_heading = heading.gather(1, safe_next_moving)  # [B, T]

    # last_moving_idx_global[b] = index of the last moving point in batch b, or -1 if none.
    last_moving_src = torch.where(
        moving,
        idx.unsqueeze(0).expand(batch_size, steps),
        torch.full((batch_size, steps), -1, device=device, dtype=torch.long),
    )
    last_moving_idx_global = torch.cummax(last_moving_src, dim=-1).values[:, -1]  # [B]
    has_any_moving = last_moving_idx_global >= 0  # [B]

    # Gather heading of the global last moving point per batch row.
    safe_last = last_moving_idx_global.clamp(min=0)
    last_moving_heading = heading[torch.arange(batch_size, device=device), safe_last]  # [B]

    # Fallback: last moving heading if any exists, else 0.0 per batch row.
    fallback = torch.where(
        has_any_moving,
        last_moving_heading,
        torch.zeros(batch_size, device=device, dtype=dtype),
    )  # [B]

    # Per-timestep target for stationary masked points.
    target = torch.where(
        has_next_moving,
        next_moving_heading,
        fallback.unsqueeze(1).expand(batch_size, steps),
    )  # [B, T]

    # Apply fill only to masked stationary points, all others keep original heading.
    stationary_masked = mask & ~moving  # [B, T]
    filled = torch.where(stationary_masked, target, heading)

    return wrap_to_pi_torch(filled)



def derive_kinematic_state(
    positions_xy: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    dt: float | torch.Tensor = 0.04,
    stationary_heading_epsilon: float = 1e-6,
) -> torch.Tensor:
    """Dataset-side helper: convert [x, y] trajectories into the 7D dataset-aligned state.

    Produces [x, y, theta, vx, vy, ax, ay] matching the dataset's published per-axis
    channels. Not part of the model state — use derive_4d_state_from_positions for the
    model's internal 4D unicycle state [x, y, heading, speed].

    Args:
        positions_xy: Position sequence of shape ``[steps, 2]`` or ``[batch, steps, 2]``.
        mask: Optional boolean validity mask of shape ``[steps]`` or ``[batch, steps]``.
        dt: Scalar timestep, increment tensor, or timestamp tensor in seconds.
        stationary_heading_epsilon: Speed threshold for filling stationary headings.

    Returns:
        7D kinematic state tensor ``[x, y, theta, vx, vy, ax, ay]`` matching input batch rank.
    """
    positions_xy, mask, squeeze = _ensure_batch(positions_xy, mask)
    if positions_xy.shape[-1] != 2:
        raise ValueError("derive_kinematic_state expects final dimension [x, y].")
    if mask is None:
        mask = torch.ones(positions_xy.shape[:2], device=positions_xy.device, dtype=torch.bool)
    else:
        mask = mask.to(device=positions_xy.device, dtype=torch.bool)

    velocity_xy = masked_first_derivative(positions_xy, mask=mask, dt=dt)
    acceleration_xy = masked_first_derivative(velocity_xy, mask=mask, dt=dt)
    speed = torch.linalg.norm(velocity_xy, dim=-1)
    heading = torch.atan2(velocity_xy[..., 1], velocity_xy[..., 0])
    heading = _fill_stationary_heading(heading, speed, mask, stationary_heading_epsilon)

    state = torch.cat(
        [positions_xy, heading.unsqueeze(-1), velocity_xy, acceleration_xy],
        dim=-1,
    )
    state = state * mask.unsqueeze(-1).to(dtype=state.dtype)
    if squeeze:
        return state.squeeze(0)
    return state



def derive_4d_state_from_positions(
    positions_xy: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    dt: float | torch.Tensor = 0.04,
    stationary_heading_epsilon: float = 1e-6,
) -> torch.Tensor:
    """Derive the model's 4D unicycle state [x, y, heading, speed] from positions.

    This is the internal model state used by Module 3 and the constraint losses.
    For the dataset-aligned 7D view, use map_4d_to_seven_channel().

    Args:
        positions_xy: Position sequence of shape ``[steps, 2]`` or ``[batch, steps, 2]``.
        mask: Optional boolean validity mask of shape ``[steps]`` or ``[batch, steps]``.
        dt: Scalar timestep, increment tensor, or timestamp tensor in seconds.
        stationary_heading_epsilon: Speed threshold for filling stationary headings.

    Returns:
        4D unicycle state tensor ``[x, y, heading, speed]`` matching input batch rank.
    """
    positions_xy, mask, squeeze = _ensure_batch(positions_xy, mask)
    if positions_xy.shape[-1] != 2:
        raise ValueError("derive_4d_state_from_positions expects final dimension [x, y].")
    if mask is None:
        mask = torch.ones(positions_xy.shape[:2], device=positions_xy.device, dtype=torch.bool)
    else:
        mask = mask.to(device=positions_xy.device, dtype=torch.bool)

    velocity_xy = masked_first_derivative(positions_xy, mask=mask, dt=dt)
    speed = torch.linalg.norm(velocity_xy, dim=-1)
    heading = torch.atan2(velocity_xy[..., 1], velocity_xy[..., 0])
    heading = _fill_stationary_heading(heading, speed, mask, stationary_heading_epsilon)

    state = torch.cat(
        [positions_xy, heading.unsqueeze(-1), speed.unsqueeze(-1)],
        dim=-1,
    )
    state = state * mask.unsqueeze(-1).to(dtype=state.dtype)
    if squeeze:
        return state.squeeze(0)
    return state



def map_4d_to_seven_channel(
    state_4d: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    dt: float | torch.Tensor = 0.04,
) -> torch.Tensor:
    """Map the 4D unicycle state [x, y, heading, speed] to the 7D dataset-aligned view.

    The 7D view [x, y, theta, vx, vy, ax, ay] is produced at the pipeline boundary
    for evaluation and optional Stage 4 auxiliary supervision. The mapping is
    deterministic and not inverted inside the model.

    Args:
        state_4d: 4D unicycle state ``[x, y, heading, speed]`` of shape
            ``[steps, 4]`` or ``[batch, steps, 4]``.
        mask: Optional boolean validity mask of shape ``[steps]`` or ``[batch, steps]``.
        dt: Scalar timestep, increment tensor, or timestamp tensor in seconds.

    Returns:
        7D kinematic state tensor ``[x, y, theta, vx, vy, ax, ay]`` matching input batch rank.
    """
    state_4d, mask, squeeze = _ensure_batch(state_4d, mask)
    if state_4d.shape[-1] != 4:
        raise ValueError("map_4d_to_seven_channel expects final dimension 4 [x, y, heading, speed].")
    if mask is None:
        mask = torch.ones(state_4d.shape[:2], device=state_4d.device, dtype=torch.bool)
    else:
        mask = mask.to(device=state_4d.device, dtype=torch.bool)

    positions = state_4d[..., :2]
    theta = state_4d[..., 2]
    v = state_4d[..., 3]

    vx = v * torch.cos(theta)
    vy = v * torch.sin(theta)
    velocity_xy = torch.stack([vx, vy], dim=-1)
    acceleration_xy = masked_first_derivative(velocity_xy, mask=mask, dt=dt)

    state_7d = torch.cat(
        [positions, theta.unsqueeze(-1), velocity_xy, acceleration_xy],
        dim=-1,
    )
    state_7d = state_7d * mask.unsqueeze(-1).to(dtype=state_4d.dtype)
    if squeeze:
        return state_7d.squeeze(0)
    return state_7d
