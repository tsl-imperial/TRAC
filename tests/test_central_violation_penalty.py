# TRAC: `violation_terms` must be `inequality_constraint_loss` with the stencil swapped out.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""`violation_terms` must be `inequality_constraint_loss` with the stencil swapped out.

The constraints table's new violation column is only defensible if its penalty differs
from the shipped training loss in the DERIVATIVE STENCIL and in nothing else -- not the
relu-squared form, not the speed term, not the omega gate's placement, not the masked-mean
normalisation. That is asserted directly here: feed `violation_terms` the one-step stencil
and the 1e-6 gate, reduce under the same mask, and the result must equal
`inequality_constraint_loss` to floating-point exactness.

If someone later changes v_max, the relu power, or the denominator in either place, this
fails.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts" / "experiments"))
sys.path.insert(0, str(WS / "src"))

from trac.losses.physics_regularization import (  # noqa: E402
    boundary_exclusion_mask, inequality_constraint_loss)


@pytest.fixture(scope="module")
def cvs() -> ModuleType:
    """Imported lazily: the module pulls in per_step_control_quantiles at import time."""
    import central_violation_stats as m
    return m


def _random_batch(
    seed: int, batch: int = 4, steps: int = 40, ragged: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """States with speeds and headings well past every bound, so relu is actually live.

    Ragged lengths matter: the boundary-exclusion mask trims the first and last k VALID
    steps of each row, which only differs from trimming fixed columns when rows differ
    in length.

    Args:
        seed: Random seed for the PyTorch generator.
        batch: Number of trajectories in the batch.
        steps: Maximum sequence length in timesteps.
        ragged: Whether to mask trailing steps with varying lengths per row.

    Returns:
        Tuple of (state, mask) tensors with shapes (batch, steps, 4) and (batch, steps).
    """
    g = torch.Generator().manual_seed(seed)
    xy = torch.randn(batch, steps, 2, generator=g, dtype=torch.float64) * 3.0
    theta = torch.randn(batch, steps, generator=g, dtype=torch.float64) * 2.0
    # Speeds spanning below v_min and well above v_max, so both speed relus fire.
    v = torch.randn(batch, steps, generator=g, dtype=torch.float64) * 18.0 + 10.0
    state = torch.stack([xy[..., 0], xy[..., 1], theta, v], dim=-1)
    mask = torch.ones(batch, steps, dtype=torch.bool)
    if ragged:
        for i in range(batch):
            mask[i, steps - i * 3:] = False
    return state, mask


def _penalty_via_terms(
    cvs: ModuleType, state: torch.Tensor, mask: torch.Tensor, dt: float, k: int
) -> torch.Tensor:
    """Reduce `violation_terms` the way the accumulator does, on the one-step stencil.

    Args:
        cvs: Imported central_violation_stats module.
        state: 4D state tensor of shape (batch, steps, 4).
        mask: Boolean validity mask of shape (batch, steps).
        dt: Sampling interval in seconds.
        k: Number of boundary steps to exclude on each end.

    Returns:
        Scalar mean constraint violation penalty tensor.
    """
    a_abs, w_abs, moving = cvs._onestep_state_controls(state, mask, dt)
    trim = boundary_exclusion_mask(mask, k_boundary_exclusion=k)
    speed, accel, omega = cvs.violation_terms(state, a_abs, w_abs, moving, trim)
    total = (speed + accel + omega).sum()
    return total / trim.to(dtype=state.dtype).sum().clamp_min(1.0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("k", [0, 2])
def test_matches_inequality_constraint_loss(cvs: ModuleType, seed: int, k: int) -> None:
    """violation_terms reduced on the one-step stencil matches inequality_constraint_loss exactly."""
    state, mask = _random_batch(seed)
    dt = 0.04
    got = _penalty_via_terms(cvs, state, mask, dt, k)
    want = inequality_constraint_loss(
        state, mask=mask, k_boundary_exclusion=k,
        v_min=cvs.V_MIN, v_max=cvs.V_MAX, a_max=cvs.A_BOUND, omega_max=cvs.W_BOUND,
        stationary_heading_epsilon=1e-6, dt=dt)
    assert torch.allclose(got, want, rtol=0, atol=1e-12), f"{got.item()} != {want.item()}"


def test_penalty_is_live_not_trivially_zero(cvs: ModuleType) -> None:
    """Guard against the test passing because both sides are 0."""
    state, mask = _random_batch(0)
    assert _penalty_via_terms(cvs, state, mask, 0.04, 2).item() > 1.0


def test_speed_term_fires_on_both_sides(cvs: ModuleType) -> None:
    """v_min and v_max relus are both exercised, so neither can silently vanish."""
    state, mask = _random_batch(0)
    v = state[..., 3]
    assert (v < cvs.V_MIN).any() and (v > cvs.V_MAX).any()


def test_omega_gate_excludes_stationary_steps(cvs: ModuleType) -> None:
    """A step gated out by yaw validity must contribute nothing, even if it violates."""
    state, mask = _random_batch(0, batch=1, steps=8, ragged=False)
    a_abs = torch.zeros(1, 8, dtype=torch.float64)
    w_abs = torch.full((1, 8), 50.0, dtype=torch.float64)   # far over the bound
    trim = torch.ones(1, 8, dtype=torch.bool)
    valid = torch.zeros(1, 8, dtype=torch.bool)
    _, _, omega_off = cvs.violation_terms(state, a_abs, w_abs, valid, trim)
    assert float(omega_off.sum()) == 0.0
    valid[:, 3] = True
    _, _, omega_on = cvs.violation_terms(state, a_abs, w_abs, valid, trim)
    assert float(omega_on.sum()) == pytest.approx((50.0 - cvs.W_BOUND) ** 2)


def test_boundary_exclusion_zeroes_trimmed_steps(cvs: ModuleType) -> None:
    """Trimming is a selection mask applied AFTER differencing, never before."""
    state, mask = _random_batch(1)
    a_abs, w_abs, moving = cvs._onestep_state_controls(state, mask, 0.04)
    trim = boundary_exclusion_mask(mask, k_boundary_exclusion=2)
    terms = cvs.violation_terms(state, a_abs, w_abs, moving, trim)
    for t in terms:
        assert float(t[~trim].abs().sum()) == 0.0
