# TRAC: Module for physics regularization (src/trac/losses/physics_regularization.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass

import torch

from trac.utils import wrap_to_pi_torch


@dataclass(slots=True)
class ConstraintWeights:
    equality: float = 1.0
    inequality: float = 1.0
    deviation: float = 1.0
    smoothness: float = 0.0
    constraint_multiplier: float = 1.0
    # Stage-4 data-anchor weight on final_ade_xy (post-envelope M3 output vs GT). Stage 3
    # has no ade term (deviation_from_input_loss anchors it instead), so this defaults to
    # 1.0 and is inert everywhere except stage4_objective.
    ade: float = 1.0



def boundary_exclusion_mask(mask: torch.Tensor, *, k_boundary_exclusion: int) -> torch.Tensor:
    """Trim ``k_boundary_exclusion`` valid timesteps from both ends of each sequence.

    Args:
        mask: Boolean validity mask of shape ``[B, T]``.
        k_boundary_exclusion: Non-negative number of valid boundary steps to exclude at each end.

    Returns:
        Cloned boolean mask of shape ``[B, T]`` with boundary steps set to ``False``.
    """
    if k_boundary_exclusion < 0:
        raise ValueError("k_boundary_exclusion must be non-negative.")
    mask = mask.to(dtype=torch.bool)
    trimmed = mask.clone()
    if k_boundary_exclusion == 0:
        return trimmed
    for batch_index in range(mask.shape[0]):
        valid = torch.nonzero(mask[batch_index], as_tuple=False).flatten()
        if valid.numel() == 0:
            continue
        trimmed[batch_index, valid[:k_boundary_exclusion]] = False
        trimmed[batch_index, valid[-k_boundary_exclusion:]] = False
    return trimmed



def equality_constraint_loss(
    state: torch.Tensor,
    *,
    mask: torch.Tensor,
    dt: float = 0.04,
    k_boundary_exclusion: int,
) -> torch.Tensor:
    """Compute mean squared forward-unicycle integrator equality residuals.

    Args:
        state: 4D kinematic state tensor ``[x, y, theta, v]`` of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        dt: Time step duration in seconds.
        k_boundary_exclusion: Number of boundary steps excluded at each sequence end.

    Returns:
        Scalar equality constraint loss tensor averaged over valid interior pairs.
    """
    if state.ndim != 3 or state.shape[-1] != 4:
        raise ValueError("Expected state shape [batch, steps, 4].")
    mask = boundary_exclusion_mask(mask, k_boundary_exclusion=k_boundary_exclusion)
    valid_pairs = mask[:, 1:] & mask[:, :-1]
    if not torch.any(valid_pairs):
        return torch.zeros((), device=state.device, dtype=state.dtype)

    # Unicycle integrator residuals
    p = state[..., :2]   # [B, T, 2]
    theta = state[..., 2]  # [B, T]
    v = state[..., 3]      # [B, T]

    dx_res = p[:, 1:, 0] - p[:, :-1, 0] - dt * v[:, :-1] * torch.cos(theta[:, :-1])
    dy_res = p[:, 1:, 1] - p[:, :-1, 1] - dt * v[:, :-1] * torch.sin(theta[:, :-1])
    dtheta_res = wrap_to_pi_torch(theta[:, 1:] - theta[:, :-1])

    residuals = torch.stack([dx_res, dy_res, dtheta_res], dim=-1)
    pair_mask = valid_pairs.unsqueeze(-1).to(dtype=state.dtype)
    total = (residuals.square() * pair_mask).sum()
    denom = pair_mask.sum().clamp_min(1.0)
    return total / denom



def inequality_constraint_loss(
    state: torch.Tensor,
    *,
    mask: torch.Tensor,
    k_boundary_exclusion: int,
    v_min: float = 0.0,
    v_max: float = 30.0,
    a_max: float = 5.0,
    omega_max: float = float(torch.pi / 4),
    stationary_heading_epsilon: float = 1e-6,
    dt: float = 0.04,
) -> torch.Tensor:
    """Compute squared hinge penalties for speed, acceleration, and yaw-rate bounds.

    Args:
        state: 4D kinematic state tensor ``[x, y, theta, v]`` of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        k_boundary_exclusion: Number of boundary steps excluded at each sequence end.
        v_min: Minimum allowed speed in m/s.
        v_max: Maximum allowed speed in m/s.
        a_max: Maximum allowed longitudinal acceleration magnitude in m/s^2.
        omega_max: Maximum allowed yaw-rate magnitude in rad/s.
        stationary_heading_epsilon: Speed threshold below which yaw-rate penalties are gated off.
        dt: Time step duration in seconds.

    Returns:
        Scalar mean inequality constraint penalty tensor over valid interior steps.
    """
    mask = boundary_exclusion_mask(mask, k_boundary_exclusion=k_boundary_exclusion)
    if not torch.any(mask):
        return torch.zeros((), device=state.device, dtype=state.dtype)

    v = state[..., 3]  # [B, T]
    # Forward differences for acceleration along v
    accel = torch.zeros_like(v)
    accel[:, 1:] = (v[:, 1:] - v[:, :-1]) / dt

    speed_penalty = torch.relu(v_min - v).square() + torch.relu(v - v_max).square()
    accel_penalty = torch.relu(accel.abs() - a_max).square()

    # Omega penalty: gates on speed > eps at both pair endpoints
    theta = state[..., 2]
    dtheta = wrap_to_pi_torch(theta[:, 1:] - theta[:, :-1])
    omega = dtheta / dt
    moving_pairs = (v[:, 1:].abs() > stationary_heading_epsilon) & (v[:, :-1].abs() > stationary_heading_epsilon)
    omega_penalty_pairs = torch.relu(omega.abs() - omega_max).square() * moving_pairs.to(dtype=state.dtype)
    # Pad omega_penalty to full [B, T] with zero at index 0
    omega_penalty = torch.zeros_like(v)
    omega_penalty[:, 1:] = omega_penalty_pairs

    penalty = speed_penalty + accel_penalty + omega_penalty
    mask_float = mask.to(dtype=state.dtype)
    return (penalty * mask_float).sum() / mask_float.sum().clamp_min(1.0)



def deviation_from_input_loss(
    smoothed_state: torch.Tensor,
    reference_state: torch.Tensor,
    *,
    mask: torch.Tensor,
    k_boundary_exclusion: int,
    weight: float = 1.0,
) -> torch.Tensor:
    """Compute weighted mean squared deviation between smoothed and reference states.

    Args:
        smoothed_state: Regularised 4D state tensor of shape ``[B, T, 4]``.
        reference_state: Input reference 4D state tensor of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        k_boundary_exclusion: Number of boundary steps excluded at each sequence end.
        weight: Scalar multiplier applied to the mean squared deviation.

    Returns:
        Scalar weighted deviation loss tensor.
    """
    mask = boundary_exclusion_mask(mask, k_boundary_exclusion=k_boundary_exclusion)
    residual = (smoothed_state - reference_state).square().sum(dim=-1)
    return weight * (residual * mask.to(dtype=smoothed_state.dtype)).sum() / mask.sum().clamp_min(1).to(dtype=smoothed_state.dtype)



def compute_max_diagnostics_per_sequence(
    state: torch.Tensor,
    *,
    mask: torch.Tensor,
    dt: float = 0.04,
    stationary_epsilon: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Compute per-sequence ``[B]`` maxima of bounded kinematics and ambiguous unwrap count.

    ``compute_constraint_diagnostics`` takes its scalar maxima from exactly these
    tensors, so the aggregate reported in a results record can never drift from a
    per-sequence dump written alongside it. That matters here: the aggregate is a
    max over roughly 1.6 million timesteps, so a single anomalous step sets the
    headline number, and localising it requires the two views to agree by
    construction rather than by two parallel implementations staying in sync.

    Sequences with no valid step (or, for yaw, no step where the heading is
    defined) score 0.0 rather than -inf.

    ``n_ambiguous_yaw_unwrap_steps`` is a per-sequence COUNT, not a bounded
    quantity, and must not be reduced with the same max/mean convention as the
    other three keys -- see `_central_yaw_rate`.

    ``stationary_epsilon`` is forwarded to `_central_yaw_rate` -- see there for
    what it gates and why 0.05 is the default. A caller computing both this and
    `compute_constraint_diagnostics` for the same batch MUST pass the identical
    value to both, or the scalar record and the per-sequence dump can disagree.

    Args:
        state: 4D kinematic state tensor ``[x, y, theta, v]`` of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        dt: Time step duration in seconds.
        stationary_epsilon: Minimum speed in m/s for yaw-rate evaluation.

    Returns:
        Dictionary of ``[B]`` tensors: ``max_speed_mps``, ``max_acceleration_mps2``,
        ``max_yaw_rate_radps``, and ``n_ambiguous_yaw_unwrap_steps``.
    """
    speed = state[..., 3]
    accel = _central_derivative(speed, mask=mask, dt=dt)
    yaw_rate, yaw_valid, n_ambiguous_yaw = _central_yaw_rate(
        state[..., 2], speed, mask=mask, dt=dt, stationary_epsilon=stationary_epsilon
    )

    def _row_max(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Return per-row maximum absolute value over valid entries, or 0 if empty.

        Args:
            values: Per-timestep scalar tensor of shape ``[B, T]``.
            valid: Boolean validity mask of shape ``[B, T]``.

        Returns:
            Per-sequence maximum magnitude tensor of shape ``[B]``.
        """
        magnitudes = values.abs().masked_fill(~valid, float("-inf"))
        row = magnitudes.max(dim=1).values
        return torch.where(valid.any(dim=1), row, torch.zeros_like(row))

    return {
        "max_speed_mps": _row_max(speed, mask),
        "max_acceleration_mps2": _row_max(accel, mask),
        "max_yaw_rate_radps": _row_max(yaw_rate, yaw_valid),
        # A per-sequence COUNT, not a bounded quantity -- do not `max` or `mean`
        # this across sequences the way the three rows above are reduced. See
        # `_central_yaw_rate` for what it counts and why.
        "n_ambiguous_yaw_unwrap_steps": n_ambiguous_yaw,
    }


def compute_constraint_diagnostics(
    state: torch.Tensor,
    *,
    mask: torch.Tensor,
    k_boundary_exclusion: int,
    dt: float = 0.04,
    stationary_epsilon: float = 0.05,
) -> dict[str, float]:
    """Compute scalar batch-level constraint loss terms and kinematic extreme diagnostics.

    Args:
        state: 4D kinematic state tensor ``[x, y, theta, v]`` of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        k_boundary_exclusion: Number of boundary steps excluded from loss terms.
        dt: Time step duration in seconds.
        stationary_epsilon: Minimum speed in m/s for yaw-rate evaluation.

    Returns:
        Dictionary of scalar floats for equality/inequality losses, global maxima of
        speed/acceleration/yaw-rate, and total ambiguous yaw-unwrap step count.
    """
    equality = equality_constraint_loss(state, mask=mask, dt=dt, k_boundary_exclusion=k_boundary_exclusion)
    inequality = inequality_constraint_loss(state, mask=mask, dt=dt, k_boundary_exclusion=k_boundary_exclusion)

    # Reduced from the per-sequence tensors rather than recomputed, so the scalar
    # and per-sequence views are the same numbers by construction.
    per_sequence = compute_max_diagnostics_per_sequence(
        state, mask=mask, dt=dt, stationary_epsilon=stationary_epsilon
    )

    def _global(key: str) -> float:
        """Reduce a per-sequence diagnostic tensor to its scalar batch maximum.

        Args:
            key: Key in ``per_sequence`` to reduce.

        Returns:
            Global maximum as a Python float, or ``0.0`` for empty batches.
        """
        values = per_sequence[key]
        return float(values.max().detach().cpu()) if values.numel() else 0.0

    n_ambiguous = per_sequence["n_ambiguous_yaw_unwrap_steps"]

    return {
        # NOT a feasibility measure. This is the value of the training loss's equality
        # term, which -- because the 4D state is DERIVED from positions by central
        # differences while this residual is written forward -- reduces algebraically
        # to half the second difference of position. It therefore measures path
        # curvature, is nonzero for any turning trajectory, and scores 0.044 on real
        # ground truth rather than 0. Reported for continuity with the training
        # objective; do not present it as constraint violation.
        "equality_constraint": float(equality.detach().cpu()),
        "inequality_constraint": float(inequality.detach().cpu()),
        "max_speed_mps": _global("max_speed_mps"),
        # Central differences throughout, matching how speed and heading are derived
        # from positions in the first place. The projector enforces these same
        # quantities, so a projected trajectory satisfies what is reported here.
        "max_acceleration_mps2": _global("max_acceleration_mps2"),
        "max_yaw_rate_radps": _global("max_yaw_rate_radps"),
        # How many one-step heading increments in this batch were too large to trust
        # the unwrap on (see `_central_yaw_rate`). A SUM over sequences and, at the
        # caller, a sum over batches -- never a mean or a max, because it is a count
        # of ambiguous steps, not a bounded physical quantity. `scripts/evaluate.py`
        # accumulates this across the whole run and raises if it is ever nonzero, so
        # a run affected by the defect fails loudly instead of printing a spike.
        "n_ambiguous_yaw_unwrap_steps": float(n_ambiguous.sum().detach().cpu()) if n_ambiguous.numel() else 0.0,
    }


def _central_derivative(values: torch.Tensor, *, mask: torch.Tensor, dt: float) -> torch.Tensor:
    """Compute central time derivative via the masked first-derivative helper.

    Must NOT be hand-rolled as ``values[:, 2:] - values[:, :-2]``: at the last valid
    step that differences against zeroed padding and reports roughly ``v / (2*dt)``,
    e.g. 225 m/s^2 for a 20 m/s crossing, which looks exactly like a catastrophic
    constraint violation. ``masked_first_derivative`` picks the nearest VALID
    neighbours and falls back to one-sided differences at the ends of the run.

    Args:
        values: Scalar sequence tensor of shape ``[B, T]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        dt: Time step duration in seconds.

    Returns:
        Masked time derivative tensor of shape ``[B, T]``.
    """
    from trac.models.state_derivation import masked_first_derivative

    return masked_first_derivative(values.unsqueeze(-1), mask=mask, dt=dt).squeeze(-1)


def _central_yaw_rate(
    theta: torch.Tensor,
    speed: torch.Tensor,
    *,
    mask: torch.Tensor,
    dt: float,
    stationary_epsilon: float = 0.05,
    # A genuine one-step heading change past this is physically impossible at 25 Hz
    # (90 degrees in 40 ms), so any wrapped increment past it means `wrap_to_pi_torch`
    # took an undecidable guess at which branch the true rotation was on -- see the
    # docstring below.
    ambiguous_unwrap_threshold: float = float(torch.pi / 2),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute yaw rate by central difference, plus a validity mask and ambiguity count.

    Heading comes from ``atan2`` and is therefore wrapped, so it is unwrapped along
    the valid run before differencing. Out-of-mask steps contribute no increment, so
    padding cannot inject a spurious jump at the boundary of the run.

    A stopped vehicle has no defined heading, and near ``v = 0`` the heading read
    back from positions is numerical noise rather than a direction. Those steps are
    excluded via the returned mask rather than reported as enormous yaw rates.
    ``stationary_epsilon`` is NOT the 1e-6 used inside the state derivation: this
    is a physical "is the vehicle really moving" gate, not a numerical-noise floor.

    Default 0.05 m/s, matching the projector's ``v_min`` (consistency argument:
    below that speed the projector itself no longer treats the vehicle as free to
    stop, so gating heading statistics at the same threshold is not an arbitrary
    second number). Below roughly this speed the per-step displacement falls under
    tracking noise and the ``atan2``-derived heading is undefined, which is the
    physical justification. Measured on GROUND-TRUTH val trajectories (independent
    of this method's own numbers; see the decision-log entry for the full table by
    gate): raising the gate from 1e-2 to 0.05 fixes the BULK of the
    distribution (p99 9.02 -> 1.16 rad/s, percent of steps over the 0.7854 rad/s
    bound 6.00% -> 1.65%), but it does NOT clean the extreme tail -- ground truth
    itself still reaches 38.92 rad/s (2230 deg/s) at this gate, which is residual
    heading noise from differenced drone tracking, not a real violation. That tail
    only collapses at a gate of 0.50, which discards far more low-speed data. The
    consequence: 0.05 is adequate for satisfaction-rate and percentile reporting
    but NOT for any max-based statistic, because ground truth would itself report
    a spurious "violation" under a max at this gate.

    Branch-slip guard. ``wrap_to_pi_torch`` picks the shortest-path branch for every
    increment, which is correct only when the true one-step rotation is under pi. If
    a true increment ever exceeds pi -- which should not happen physically but can
    from a corrupted or wildly infeasible input -- the wrapped value is the WRONG
    branch, and because the unwrapped heading is a running ``cumsum`` of these
    increments, that one wrong guess offsets every later sample by a constant ~2*pi,
    turning one bad step into a corrupted rest-of-sequence. Rather than trust or
    silently propagate that guess, increments whose wrapped magnitude exceeds
    ``ambiguous_unwrap_threshold`` contribute ZERO to the cumulative sum (so the
    offset cannot propagate) and the derivative samples that would have read across
    them are excluded from the returned validity mask, matching how stationary steps
    are already excluded rather than reported as noise. The count of such increments
    is returned so a caller can decide whether the run is trustworthy.

    Args:
        theta: Wrapped heading tensor of shape ``[B, T]`` in radians.
        speed: Speed tensor of shape ``[B, T]`` in m/s.
        mask: Boolean validity mask of shape ``[B, T]``.
        dt: Time step duration in seconds.
        stationary_epsilon: Minimum speed in m/s for valid heading windows.
        ambiguous_unwrap_threshold: Maximum trustworthy wrapped heading step in radians.

    Returns:
        Tuple ``(yaw_rate, valid, n_ambiguous)`` of yaw-rate tensor ``[B, T]``,
        boolean validity mask ``[B, T]``, and per-sequence ambiguous step counts ``[B]``.
    """
    valid_pairs = mask[:, 1:] & mask[:, :-1]
    raw_dtheta = theta[:, 1:] - theta[:, :-1]
    wrapped_dtheta = wrap_to_pi_torch(raw_dtheta)
    ambiguous_pairs = valid_pairs & (wrapped_dtheta.abs() > ambiguous_unwrap_threshold)

    dtheta = torch.where(ambiguous_pairs, torch.zeros_like(wrapped_dtheta), wrapped_dtheta)
    dtheta = dtheta * valid_pairs.to(dtype=theta.dtype)
    unwrapped = torch.cat(
        [torch.zeros_like(theta[:, :1]), torch.cumsum(dtheta, dim=1)], dim=1
    )
    yaw_rate = _central_derivative(unwrapped, mask=mask, dt=dt)

    # A central difference reads its neighbours, so require the whole local window to
    # be both valid and moving. Padding is already excluded by `mask`; this drops the
    # steps where heading is undefined because the vehicle is essentially stopped.
    moving = mask & (speed.abs() > stationary_epsilon)
    valid = moving.clone()
    if moving.shape[1] > 2:
        valid[:, 1:-1] = moving[:, 1:-1] & moving[:, 2:] & moving[:, :-2]
        valid[:, 0] = moving[:, 0] & moving[:, 1]
        valid[:, -1] = moving[:, -1] & moving[:, -2]

    # Exclude the derivative samples on either side of an ambiguous increment: their
    # central window reads across it, and zero-filling above hides the offset but
    # not the fact that the true increment at that step is unknown.
    ambiguous_step = torch.zeros_like(mask)
    ambiguous_step[:, :-1] = ambiguous_step[:, :-1] | ambiguous_pairs
    ambiguous_step[:, 1:] = ambiguous_step[:, 1:] | ambiguous_pairs
    valid = valid & ~ambiguous_step

    n_ambiguous = ambiguous_pairs.sum(dim=1)
    return yaw_rate, valid, n_ambiguous



def stage3_objective(
    smoothed_state: torch.Tensor,
    reference_state: torch.Tensor,
    *,
    mask: torch.Tensor,
    k_boundary_exclusion: int,
    dt: float = 0.04,
    weights: ConstraintWeights | None = None,
    bounds: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the Stage 3 physics regularisation loss and its components.

    Args:
        smoothed_state: Module 3 regularised 4D state tensor of shape ``[B, T, 4]``.
        reference_state: Reference 4D state tensor from Module 1/2 of shape ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        k_boundary_exclusion: Number of boundary steps excluded at each sequence end.
        dt: Time step duration in seconds.
        weights: Optional ``ConstraintWeights`` instance; defaults to unit weights.
        bounds: Optional keyword overrides forwarded to ``inequality_constraint_loss``.

    Returns:
        Dictionary of scalar loss tensors: ``total``, ``equality``, ``inequality``,
        and ``deviation``.
    """
    weights = weights or ConstraintWeights()
    bounds = bounds or {}
    equality = equality_constraint_loss(smoothed_state, mask=mask, dt=dt, k_boundary_exclusion=k_boundary_exclusion)
    inequality = inequality_constraint_loss(smoothed_state, mask=mask, dt=dt, k_boundary_exclusion=k_boundary_exclusion, **bounds)
    deviation = deviation_from_input_loss(
        smoothed_state,
        reference_state,
        mask=mask,
        k_boundary_exclusion=k_boundary_exclusion,
        weight=weights.deviation,
    )
    total = weights.equality * equality + weights.inequality * inequality + deviation
    return {
        "total": total,
        "equality": equality,
        "inequality": inequality,
        "deviation": deviation,
    }



def stage4_objective(
    final_ade_xy: torch.Tensor,
    regularized_state: torch.Tensor,
    *,
    mask: torch.Tensor,
    k_boundary_exclusion: int,
    dt: float = 0.04,
    weights: ConstraintWeights | None = None,
    bounds: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the Stage 4 joint fine-tune objective (deliverable C1, 2026-07-22 decision).

    ``final_ade_xy`` is the ADE of the FINAL cascade output (post-envelope Module 3
    xy) against ground truth, replacing the retired deviation-from-input term now
    that Module 3 also applies the boundary envelope (2026-07-20). No deviation
    term: total = weights.ade * final_ade_xy + weights.constraint_multiplier *
    (weights.equality * equality + weights.inequality * inequality).

    Args:
        final_ade_xy: Scalar ADE tensor of the post-envelope Module 3 positions vs ground truth.
        regularized_state: Derived 4D state tensor of the regularised trajectory ``[B, T, 4]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        k_boundary_exclusion: Number of boundary steps excluded at each sequence end.
        dt: Time step duration in seconds.
        weights: Optional ``ConstraintWeights`` instance; defaults to unit weights.
        bounds: Optional keyword overrides forwarded to ``inequality_constraint_loss``.

    Returns:
        Dictionary of scalar loss tensors: ``total``, ``final_ade_xy``, ``equality``,
        and ``inequality``.
    """
    weights = weights or ConstraintWeights()
    bounds = bounds or {}
    equality = equality_constraint_loss(regularized_state, mask=mask, dt=dt, k_boundary_exclusion=k_boundary_exclusion)
    inequality = inequality_constraint_loss(regularized_state, mask=mask, dt=dt, k_boundary_exclusion=k_boundary_exclusion, **bounds)
    total_constraints = weights.constraint_multiplier * (
        weights.equality * equality + weights.inequality * inequality
    )
    return {
        "total": weights.ade * final_ade_xy + total_constraints,
        "final_ade_xy": final_ade_xy,
        "equality": equality,
        "inequality": inequality,
    }
