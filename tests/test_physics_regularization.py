# TRAC: Unit tests for physics regularization.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math
import warnings

import pytest
import torch

from trac.losses.physics_regularization import (
    ConstraintWeights,
    boundary_exclusion_mask,
    compute_constraint_diagnostics,
    compute_max_diagnostics_per_sequence,
    equality_constraint_loss,
    inequality_constraint_loss,
    stage3_objective,
    stage4_objective,
)



def _zeros_4d(B: int = 1, T: int = 5) -> torch.Tensor:
    """Create a zero-filled 4D unicycle state tensor.

    Args:
        B: Batch size.
        T: Sequence length.

    Returns:
        Zero tensor of shape ``(B, T, 4)``.
    """
    return torch.zeros(B, T, 4)



def test_boundary_exclusion_mask_removes_configured_edges() -> None:
    """Verify boundary_exclusion_mask trims k steps from each valid sequence edge."""
    mask = torch.tensor([[True, True, True, True, True]])
    trimmed = boundary_exclusion_mask(mask, k_boundary_exclusion=1)
    assert trimmed.tolist() == [[False, True, True, True, False]]
    assert torch.equal(boundary_exclusion_mask(mask, k_boundary_exclusion=0), mask)



def test_equality_constraint_loss_rejects_wrong_state_dim() -> None:
    """Verify equality_constraint_loss raises ValueError on non-4D state tensors."""
    state = torch.zeros(1, 5, 7)
    mask = torch.ones(1, 5, dtype=torch.bool)
    try:
        equality_constraint_loss(state, mask=mask, k_boundary_exclusion=0)
        assert False, "Expected ValueError"
    except ValueError:
        pass



def test_equality_constraint_loss_zero_for_zero_state() -> None:
    """Verify equality_constraint_loss is zero for an all-zero stationary state."""
    state = _zeros_4d()
    mask = torch.ones(1, 5, dtype=torch.bool)
    loss = equality_constraint_loss(state, mask=mask, k_boundary_exclusion=0)
    assert torch.isclose(loss, torch.zeros(()))



def test_equality_constraint_loss_unicycle_residual() -> None:
    """Verify equality_constraint_loss vanishes on an exact constant-velocity unicycle trajectory."""
    # Build a straight-line trajectory that satisfies unicycle exactly
    T = 5
    dt = 1.0
    v, theta = 1.0, 0.0
    state = torch.zeros(1, T, 4)
    for t in range(T):
        state[0, t, 0] = v * math.cos(theta) * t
        state[0, t, 1] = v * math.sin(theta) * t
        state[0, t, 2] = theta
        state[0, t, 3] = v
    mask = torch.ones(1, T, dtype=torch.bool)
    loss = equality_constraint_loss(state, mask=mask, dt=dt, k_boundary_exclusion=0)
    assert loss.item() < 1e-8



def test_inequality_constraint_loss_rejects_high_speed() -> None:
    """Verify inequality_constraint_loss penalises speeds exceeding v_max."""
    state = _zeros_4d()
    state[..., 3] = 100.0  # way over v_max=30
    mask = torch.ones(1, 5, dtype=torch.bool)
    loss = inequality_constraint_loss(state, mask=mask, k_boundary_exclusion=0, v_max=30.0)
    assert loss.item() > 0.0



def test_inequality_constraint_loss_zero_for_valid_state() -> None:
    """Verify inequality_constraint_loss is zero when speed, acceleration, and yaw rate are within bounds."""
    # Constant speed within limits, zero omega
    state = _zeros_4d()
    state[..., 3] = 5.0  # within [0, 30]
    mask = torch.ones(1, 5, dtype=torch.bool)
    loss = inequality_constraint_loss(state, mask=mask, k_boundary_exclusion=0)
    assert loss.item() == 0.0



def test_inequality_omega_skips_stationary_transition() -> None:
    """Verify yaw-rate inequality penalties gate out stationary-to-moving transitions."""
    # First 3 steps stationary (v=0), then motion with heading change.
    # The omega penalty must not spike at the stationary→motion boundary.
    T = 6
    dt = 0.04
    state = torch.zeros(1, T, 4)
    # Steps 0-2: stationary
    state[0, :3, 3] = 0.0
    state[0, :3, 2] = 0.0
    # Steps 3-5: moving with some heading
    state[0, 3:, 3] = 2.0
    state[0, 3, 2] = 0.0
    state[0, 4, 2] = 0.1
    state[0, 5, 2] = 0.2
    # Set omega_max tightly so moving pairs might trigger, but stationary pair must not
    mask = torch.ones(1, T, dtype=torch.bool)

    # The transition pair (t=2, t=3): v[2]=0 → should be skipped by stationary gate
    # If it weren't gated, omega = (0.0 - 0.0)/dt = 0 anyway here, but let's make
    # a bigger heading jump at transition to truly test gating:
    state[0, 3, 2] = math.pi / 2  # large heading at first moving step
    omega_at_transition = abs(math.pi / 2 - 0.0) / dt  # would be huge if not gated

    loss = inequality_constraint_loss(
        state, mask=mask, k_boundary_exclusion=0,
        omega_max=0.5, dt=dt,  # tight omega_max to catch un-gated penalties
    )
    # If the stationary→motion pair were NOT gated, loss would be very large
    # (omega_at_transition >> 0.5). The loss should be non-infinite and
    # only reflect moving-pair violations.
    assert torch.isfinite(loss)
    # Moving pairs (3,4) and (4,5): omega = (0.1-pi/2)/dt and (0.2-0.1)/dt
    # Check that the result is not dominated by the stationary transition
    # by computing an upper bound from the two moving pairs only
    omega_34 = abs(0.1 - math.pi / 2) / dt
    omega_45 = abs(0.2 - 0.1) / dt
    expected_upper = (
        max(0, omega_34 - 0.5) ** 2 + max(0, omega_45 - 0.5) ** 2
    ) / T * 10  # generous upper bound
    assert loss.item() <= expected_upper + 1e-3



def test_stage3_objective_contains_required_loss_terms() -> None:
    """Verify stage3_objective returns total, equality, inequality, and deviation losses."""
    state = _zeros_4d()
    mask = torch.tensor([[True, True, True, True, True]])
    losses = stage3_objective(state, state, mask=mask, k_boundary_exclusion=1)
    assert set(losses) == {"total", "equality", "inequality", "deviation"}



def test_stage4_objective_contains_only_ego_ade_and_constraint_terms() -> None:
    """Verify stage4_objective returns total, final_ade_xy, equality, and inequality losses."""
    state = _zeros_4d()
    mask = torch.tensor([[True, True, True, True, True]])
    ego_ade = torch.tensor(1.5)
    losses = stage4_objective(ego_ade, state, mask=mask, k_boundary_exclusion=1)
    assert set(losses) == {"total", "final_ade_xy", "equality", "inequality"}
    assert torch.isclose(losses["final_ade_xy"], ego_ade)



def test_compute_constraint_diagnostics_keys() -> None:
    """Verify compute_constraint_diagnostics includes constraint losses and kinematic maxima."""
    state = _zeros_4d()
    mask = torch.ones(1, 5, dtype=torch.bool)
    diag = compute_constraint_diagnostics(state, mask=mask, k_boundary_exclusion=1)
    assert {
        "equality_constraint",
        "inequality_constraint",
        "max_speed_mps",
        "max_acceleration_mps2",
        # Yaw rate is bounded in the training loss and enforced by the projector, so
        # it has to be reportable too; it was previously computed nowhere.
        "max_yaw_rate_radps",
    }.issubset(diag)


def test_diagnostics_ignore_padding_beyond_the_valid_run() -> None:
    """Padded steps must not manufacture a constraint violation.

    A central difference taken at the last valid step against zeroed padding reports
    roughly v/(2*dt) -- about 225 m/s^2 for a 20 m/s crossing -- which is
    indistinguishable from a catastrophic violation. This is a regression guard: the
    bug reached a projected evaluation run and made a converged, bounded solve look
    like it had failed.
    """
    steps, dt, speed_val = 12, 0.04, 18.0
    state = torch.zeros(1, steps, 4)
    mask = torch.zeros(1, steps, dtype=torch.bool)
    mask[0, :7] = True  # valid run is strictly shorter than the padded length

    # Straight-line motion at constant speed: zero acceleration, zero yaw rate.
    state[0, :7, 0] = torch.arange(7, dtype=torch.float32) * speed_val * dt
    state[0, :7, 2] = 0.0
    state[0, :7, 3] = speed_val

    diag = compute_constraint_diagnostics(state, mask=mask, k_boundary_exclusion=0, dt=dt)
    assert diag["max_speed_mps"] == pytest.approx(speed_val, abs=1e-4)
    assert diag["max_acceleration_mps2"] < 1e-3, (
        f"padding leaked into the acceleration diagnostic: {diag['max_acceleration_mps2']}"
    )
    assert diag["max_yaw_rate_radps"] < 1e-3


def test_yaw_rate_excludes_stationary_steps() -> None:
    """Heading is undefined for a stopped vehicle, so its yaw rate must not be reported."""
    steps, dt = 10, 0.04
    state = torch.zeros(1, steps, 4)
    mask = torch.ones(1, steps, dtype=torch.bool)
    state[0, :, 3] = 0.0            # stationary throughout
    state[0, :, 2] = torch.linspace(0.0, 3.0, steps)  # nonsense heading, as atan2 would give
    diag = compute_constraint_diagnostics(state, mask=mask, k_boundary_exclusion=0, dt=dt)
    assert diag["max_yaw_rate_radps"] == 0.0


# --- Branch-slip guard (yaw-one-step-bound-plan.md section 5) ---------------

def _branch_slip_state(steps: int = 6, dt: float = 0.04, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a heading signal with one true one-step increment above pi.

    ``theta[1]`` is the atan2-wrapped reading after a true rotation of
    ``-(pi + eps)`` starting from ``theta[0] = 0``: physically impossible at 25 Hz,
    but exactly the kind of corrupted/absurd input ``wrap_to_pi_torch`` cannot
    correctly unwrap from a single step, because a raw one-step delta with
    magnitude near pi is indistinguishable from its 2*pi-shifted alternative.
    Flat afterward, so any spike that survives is attributable to the slip alone.

    Args:
        steps: Number of timesteps in the synthetic sequence.
        dt: Timestep spacing in seconds.
        eps: Margin below pi for the wrapped heading jump.

    Returns:
        Tuple of ``(state, mask)`` tensors with shapes ``(1, steps, 4)`` and ``(1, steps)``.
    """
    theta = torch.zeros(1, steps)
    theta[0, 1:] = math.pi - eps  # wrap of a true rotation of -(pi + eps)
    speed = torch.full((1, steps), 5.0)
    mask = torch.ones(1, steps, dtype=torch.bool)
    state = torch.zeros(1, steps, 4)
    state[..., 2] = theta
    state[..., 3] = speed
    return state, mask


def test_two_pi_branch_slip_is_reported_not_swallowed() -> None:
    """The ambiguous increment must be counted, and the count must reach evaluate.py.

    Defect 3 in the plan's diagnosis: a true one-step rotation past pi takes the
    wrong wrap_to_pi branch and every later cumsum sample carries a constant ~2*pi
    offset. The fix does not guess; it counts and excludes instead.
    """
    state, mask = _branch_slip_state()
    diag = compute_constraint_diagnostics(state, mask=mask, k_boundary_exclusion=0, dt=0.04)
    assert diag["n_ambiguous_yaw_unwrap_steps"] >= 1

    per_sequence = compute_max_diagnostics_per_sequence(state, mask=mask, dt=0.04)
    assert int(per_sequence["n_ambiguous_yaw_unwrap_steps"][0]) >= 1

    # The evaluation aggregation level: WARNS rather than raising. Ambiguous
    # increments are normal on this data (one ordinary val sequence carries 100), so
    # raising would make every val evaluation exit non-zero and the dispatcher shells
    # that gate on exit code would read a successful run as a failure.
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate import _check_no_ambiguous_yaw_unwrap

    with pytest.warns(UserWarning, match="ambiguous"):
        _check_no_ambiguous_yaw_unwrap(
            diag["n_ambiguous_yaw_unwrap_steps"], model_name="m", split="val"
        )
    # A clean run must be silent, not merely non-fatal.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_no_ambiguous_yaw_unwrap(0, model_name="m", split="val")


def test_stationary_epsilon_gates_which_steps_count_toward_yaw_stats() -> None:
    """A step below the gate must be excluded from the yaw statistics, one above
    must be included, and the gate itself must be a real, configurable parameter
    -- not a hardcoded constant. Default is 0.05 m/s, matching the projector's
    v_min (see `_central_yaw_rate`).
    """
    from trac.losses.physics_regularization import _central_yaw_rate

    dt, n = 0.04, 6
    theta = torch.zeros(1, n)
    theta[0, 1:] = 0.3  # a real turn, well under the ambiguous-unwrap threshold
    speed = torch.zeros(1, n)
    speed[0, :3] = 0.03  # below the 0.05 default gate
    speed[0, 3:] = 0.07  # above the 0.05 default gate
    mask = torch.ones(1, n, dtype=torch.bool)

    _, valid_default, _ = _central_yaw_rate(theta, speed, mask=mask, dt=dt)
    assert not bool(valid_default[0, 1]), "a step below the gate must be excluded"
    assert bool(valid_default[0, 4]), "a step above the gate must be included"

    # And it must actually be a parameter: tightening it past 0.07 excludes the
    # step that the default gate had included.
    _, valid_tight, _ = _central_yaw_rate(theta, speed, mask=mask, dt=dt, stationary_epsilon=0.08)
    assert not bool(valid_tight[0, 4])


def test_stationary_epsilon_threads_through_diagnostics_functions() -> None:
    """The record and the per-sequence dump are two independent call sites
    (scripts/evaluate.py); both must accept and honour the same parameter or they
    can silently disagree.
    """
    dt, n = 0.04, 6
    state = torch.zeros(1, n, 4)
    state[0, 1:, 2] = 0.3
    state[0, :3, 3] = 0.03
    state[0, 3:, 3] = 0.07
    mask = torch.ones(1, n, dtype=torch.bool)

    per_sequence = compute_max_diagnostics_per_sequence(state, mask=mask, dt=dt, stationary_epsilon=0.08)
    diag = compute_constraint_diagnostics(
        state, mask=mask, k_boundary_exclusion=0, dt=dt, stationary_epsilon=0.08
    )
    # At stationary_epsilon=0.08 both regions are gated out, so no step is valid
    # and max_yaw_rate_radps must be the "no valid step" sentinel, 0.0 -- and the
    # scalar and per-sequence views must agree, as always.
    assert float(per_sequence["max_yaw_rate_radps"][0]) == 0.0
    assert diag["max_yaw_rate_radps"] == 0.0


def test_branch_slip_produces_the_characteristic_78_5_spike() -> None:
    """Forensic, characterisation test: documents the mechanism the fix guards against.

    Reproduces the PRE-FIX arithmetic directly (wrap, cumsum, central difference,
    with no ambiguity guard) rather than calling the now-guarded
    `_central_yaw_rate`, so the historical 78.5398 rad/s spike stays an executable
    fact even though the production code no longer produces it.
    """
    from trac.losses.physics_regularization import _central_derivative
    from trac.utils import wrap_to_pi_torch

    state, mask = _branch_slip_state()
    theta = state[..., 2]
    dt = 0.04

    raw = theta[:, 1:] - theta[:, :-1]
    wrapped = wrap_to_pi_torch(raw)
    unwrapped_naive = torch.cat(
        [torch.zeros_like(theta[:, :1]), torch.cumsum(wrapped, dim=1)], dim=1
    )
    naive_rate = _central_derivative(unwrapped_naive, mask=mask, dt=dt)

    expected_spike = 2 * math.pi / (2 * dt)
    assert expected_spike == pytest.approx(78.5398, abs=1e-3)
    assert float(naive_rate.abs().max()) == pytest.approx(expected_spike, abs=1e-2), (
        "the unguarded mechanism no longer reproduces the diagnosed spike -- either "
        "the forensic construction or the diagnosis itself needs revisiting"
    )
