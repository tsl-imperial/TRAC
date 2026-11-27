# TRAC: Guards for the per-sequence dump and the control-effort objective term.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Guards for the per-sequence dump and the control-effort objective term.

Two specific hazards are pinned here.

1. The record's scalar feasibility numbers and the per-sequence dump must be the
   same numbers. They are reported side by side in the paper, so two parallel
   implementations drifting apart would produce a table that contradicts its own
   supporting artifact. `compute_constraint_diagnostics` reduces over
   `compute_max_diagnostics_per_sequence` for exactly this reason.

2. `control_effort_weight` must participate in the compiled-solver cache key. It
   changes the objective, so serving a solver compiled at a different weight would
   silently optimise the wrong thing while every diagnostic still reported success.
   That failure is invisible end to end, which is what makes it worth a test.
"""
from __future__ import annotations

import pytest
import torch

from trac.losses.physics_regularization import (
    compute_constraint_diagnostics,
    compute_max_diagnostics_per_sequence,
)

MAX_KEYS = ("max_speed_mps", "max_acceleration_mps2", "max_yaw_rate_radps")


def _ragged_state(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a deterministic ragged 4D unicycle state batch with variable valid lengths.

    Args:
        seed: Random seed for reproducible state generation.

    Returns:
        Tuple of ``(state, mask)`` tensors with shapes ``(6, 48, 4)`` and ``(6, 48)``.
    """
    torch.manual_seed(seed)
    batch, steps = 6, 48
    state = torch.randn(batch, steps, 4)
    state[..., 3] = state[..., 3].abs() + 1.0
    mask = torch.ones(batch, steps, dtype=torch.bool)
    mask[2, 30:] = False
    mask[4, 12:] = False
    return state, mask


def test_scalar_diagnostics_are_the_max_of_the_per_sequence_tensors() -> None:
    """Verify scalar constraint diagnostics equal the maxima of per-sequence diagnostics."""
    state, mask = _ragged_state()
    scalar = compute_constraint_diagnostics(state, mask=mask, k_boundary_exclusion=0)
    per_sequence = compute_max_diagnostics_per_sequence(state, mask=mask)
    for key in MAX_KEYS:
        assert per_sequence[key].shape == (state.shape[0],)
        assert scalar[key] == pytest.approx(float(per_sequence[key].max()), abs=1e-9), (
            f"{key}: the record and the per-sequence dump disagree, so the paper's "
            "feasibility row would contradict its own artifact"
        )


def test_fully_padded_sequence_scores_zero_not_negative_infinity() -> None:
    """A masked-out row must not poison the dump with -inf."""
    state, mask = _ragged_state()
    mask[5] = False
    per_sequence = compute_max_diagnostics_per_sequence(state, mask=mask)
    for key in MAX_KEYS:
        assert float(per_sequence[key][5]) == 0.0


def test_padding_cannot_inflate_the_per_sequence_maximum() -> None:
    """The padded tail must not be differenced against, which reads as a huge spike."""
    torch.manual_seed(1)
    state = torch.zeros(1, 40, 4)
    state[..., 3] = 20.0  # constant 20 m/s: zero acceleration everywhere
    mask = torch.ones(1, 40, dtype=torch.bool)
    mask[0, 20:] = False
    per_sequence = compute_max_diagnostics_per_sequence(state, mask=mask)
    assert float(per_sequence["max_acceleration_mps2"][0]) == pytest.approx(0.0, abs=1e-6), (
        "differencing against zeroed padding reports ~v/(2*dt), which looks exactly "
        "like a catastrophic constraint violation"
    )


# --- Control-effort objective term -----------------------------------------

casadi = pytest.importorskip("casadi", reason="CasADi is required for the projector")

from trac.optim.unicycle_projector import CasADiUnicycleProjector  # noqa: E402


def _built_cache_key(
    projector: CasADiUnicycleProjector, n: int = 10, dt: float = 0.04
) -> tuple[object, ...]:
    """Build a solver once and return the actual cache key inserted into the projector cache.

    Args:
        projector: Unicycle projector instance whose solver cache is queried.
        n: Sequence length used to trigger solver construction.
        dt: Timestep size in seconds.

    Returns:
        Cache key tuple recorded by ``projector._solver_cache``.
    """
    projector._get_or_build_solver(n, dt)
    return list(projector._solver_cache)[0]


def test_control_effort_weight_is_part_of_the_solver_cache_key() -> None:
    """Two weights must not share a compiled NLP."""
    a = CasADiUnicycleProjector(control_effort_weight=0.0, n_workers=0)
    b = CasADiUnicycleProjector(control_effort_weight=0.5, n_workers=0)
    key_a, key_b = _built_cache_key(a), _built_cache_key(b)
    assert key_a != key_b
    assert 0.5 in key_b, "the weight itself must appear in the key"
    a._get_or_build_solver(10, 0.04)
    assert list(a._solver_cache)[0] == key_a


def test_one_step_bounds_is_part_of_the_solver_cache_key() -> None:
    """Two one_step_bounds settings must not share a compiled NLP.

    Mirrors test_control_effort_weight_is_part_of_the_solver_cache_key above --
    the same silent-reuse hazard, now for the flag that changes the constraint
    set rather than the objective.
    """
    a = CasADiUnicycleProjector(one_step_bounds="none", n_workers=0)
    b = CasADiUnicycleProjector(one_step_bounds="yaw", n_workers=0)
    key_a, key_b = _built_cache_key(a), _built_cache_key(b)
    assert key_a != key_b
    assert "none" in key_a and "yaw" in key_b


def test_negative_control_effort_weight_is_rejected() -> None:
    """Verify CasADiUnicycleProjector rejects negative control_effort_weight values."""
    with pytest.raises(ValueError, match="control_effort_weight must be >= 0"):
        CasADiUnicycleProjector(control_effort_weight=-1.0, n_workers=0)


def test_zero_weight_reproduces_the_pure_tracking_objective() -> None:
    """The default must be a no-op, so existing results stay reproducible."""
    import numpy as np

    dt, steps = 0.04, 40
    t = np.linspace(0, 1, steps)
    base = np.stack([10 * t, 3 * np.sin(np.pi * t)], 1)
    rng = np.random.default_rng(0)
    target = base + rng.normal(0, 0.2, base.shape)
    target[0], target[-1] = base[0], base[-1]

    def to_4d(xy: np.ndarray) -> torch.Tensor:
        """Convert a 2D position polyline into a batched 4D unicycle state tensor.

        Args:
            xy: Position array of shape ``(steps, 2)``.

        Returns:
            Batched 4D state tensor of shape ``(1, steps, 4)``.
        """
        vel = np.zeros_like(xy)
        vel[0] = (xy[1] - xy[0]) / dt
        vel[-1] = (xy[-1] - xy[-2]) / dt
        vel[1:-1] = (xy[2:] - xy[:-2]) / (2 * dt)
        speed = np.linalg.norm(vel, axis=-1)
        heading = np.arctan2(vel[:, 1], vel[:, 0])
        return torch.tensor(
            np.stack([xy[:, 0], xy[:, 1], heading, speed], -1)
        ).unsqueeze(0)

    pred = to_4d(target)
    mask = torch.ones(1, steps, dtype=torch.bool)
    kwargs = dict(mask=mask, start_state=pred[:, 0], end_state=pred[:, -1], dt=dt)
    plain = CasADiUnicycleProjector(n_workers=0).project(pred, **kwargs)
    zero = CasADiUnicycleProjector(control_effort_weight=0.0, n_workers=0).project(pred, **kwargs)
    torch.testing.assert_close(plain.projected_state, zero.projected_state)


# --- Config plumbing --------------------------------------------------------

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import _projection_control_effort_weight  # noqa: E402


def test_missing_projection_config_means_zero_weight() -> None:
    """Absent config must reproduce the pure-tracking objective, not enable smoothing."""
    assert _projection_control_effort_weight({}) == 0.0
    assert _projection_control_effort_weight({"projection": {"enabled": True}}) == 0.0


def test_control_effort_weight_is_read_from_config() -> None:
    """Verify _projection_control_effort_weight parses a valid numeric weight from config."""
    assert _projection_control_effort_weight(
        {"projection": {"enabled": True, "control_effort_weight": 0.25}}
    ) == 0.25


def test_negative_config_weight_is_rejected() -> None:
    """Verify negative control_effort_weight in config raises ValueError."""
    with pytest.raises(ValueError, match="must be >= 0"):
        _projection_control_effort_weight({"projection": {"control_effort_weight": -0.1}})


def test_non_numeric_config_weight_is_rejected() -> None:
    """Verify non-numeric control_effort_weight in config raises ValueError."""
    with pytest.raises(ValueError, match="must be a number"):
        _projection_control_effort_weight({"projection": {"control_effort_weight": "smooth"}})


# --- one_step_bounds config plumbing (yaw-one-step-bound-plan.md section 4) --

from evaluate import (  # noqa: E402
    _build_stage_a_minjerk_projector,
    _projection_one_step_bounds,
)


def test_missing_one_step_bounds_config_defaults_to_none() -> None:
    """Absent config must reproduce the pre-existing central-only stencil, not
    opt in to a feasible-set change silently."""
    assert _projection_one_step_bounds({}) == "none"
    assert _projection_one_step_bounds({"projection": {"enabled": True}}) == "none"


def test_evaluate_reads_one_step_bounds_from_config() -> None:
    """Verify _projection_one_step_bounds reads a valid configured mode string."""
    assert _projection_one_step_bounds(
        {"projection": {"enabled": True, "one_step_bounds": "yaw_accel"}}
    ) == "yaw_accel"


def test_invalid_one_step_bounds_config_is_rejected() -> None:
    """A config typo must fail loudly rather than silently degrade to "none"."""
    with pytest.raises(ValueError, match="one_step_bounds must be one of"):
        _projection_one_step_bounds({"projection": {"one_step_bounds": "bogus"}})


# --- yaw_stationary_epsilon config plumbing ----------------------------------

from evaluate import _yaw_stationary_epsilon  # noqa: E402


def test_missing_yaw_stationary_epsilon_config_defaults_to_0_05() -> None:
    """Absent config must reproduce the documented default -- matches the
    projector's v_min, not an arbitrary number."""
    assert _yaw_stationary_epsilon({}) == 0.05
    assert _yaw_stationary_epsilon({"constraint_loss": {"a_max": 5.0}}) == 0.05


def test_yaw_stationary_epsilon_is_read_from_config() -> None:
    """Verify _yaw_stationary_epsilon reads positive and explicit zero values from config."""
    assert _yaw_stationary_epsilon({"constraint_loss": {"yaw_stationary_epsilon": 0.1}}) == 0.1
    # An explicit 0.0 must be honoured, not silently replaced by the default.
    assert _yaw_stationary_epsilon({"constraint_loss": {"yaw_stationary_epsilon": 0.0}}) == 0.0


def test_negative_yaw_stationary_epsilon_is_rejected() -> None:
    """Verify negative yaw_stationary_epsilon in config raises ValueError."""
    with pytest.raises(ValueError, match="must be >= 0"):
        _yaw_stationary_epsilon({"constraint_loss": {"yaw_stationary_epsilon": -0.01}})


def test_non_numeric_yaw_stationary_epsilon_is_rejected() -> None:
    """Verify non-numeric yaw_stationary_epsilon in config raises ValueError."""
    with pytest.raises(ValueError, match="must be a number"):
        _yaw_stationary_epsilon({"constraint_loss": {"yaw_stationary_epsilon": "fast"}})


def test_minjerk_stage_a_projector_receives_one_step_bounds() -> None:
    """Pins the second construction site (plan test 12): the two-stage `minjerk`
    regime's Stage A projector must receive the SAME one_step_bounds as the main
    projector, or Stage A's seed can violate the bound Stage B is about to
    enforce, wasting the seed.
    """
    projector = _build_stage_a_minjerk_projector({"projection": {"one_step_bounds": "yaw"}})
    try:
        assert projector.one_step_bounds == "yaw"
        assert projector.objective == "jerk"  # Stage A must still minimise jerk, not distance
    finally:
        projector.close()


# --- Per-channel control-effort weights -------------------------------------
#
# A single shared weight cannot satisfy both channels: against ground truth on val the
# acceleration crossing sits between w=1 and w=5 while the yaw crossing sits between
# w=0 and w=0.5, so at the best shared value acceleration is still too rough and yaw is
# already over-smoothed.

def test_unset_channel_weights_inherit_the_shared_weight() -> None:
    """The split must be a no-op unless a channel is explicitly overridden."""
    p = CasADiUnicycleProjector(control_effort_weight=0.7, n_workers=0)
    assert p.control_effort_weight_accel == 0.7
    assert p.control_effort_weight_yaw == 0.7


def test_channel_weights_override_the_shared_weight() -> None:
    """Verify explicit acceleration and yaw effort weights override the shared default."""
    p = CasADiUnicycleProjector(
        control_effort_weight=1.0,
        control_effort_weight_accel=3.0,
        control_effort_weight_yaw=0.3,
        n_workers=0,
    )
    assert p.control_effort_weight_accel == 3.0
    assert p.control_effort_weight_yaw == 0.3


def test_explicit_zero_channel_weight_disables_that_channel_only() -> None:
    """0.0 must mean "off", not "inherit" -- the classic falsy-fallback bug."""
    p = CasADiUnicycleProjector(
        control_effort_weight=2.0, control_effort_weight_yaw=0.0, n_workers=0
    )
    assert p.control_effort_weight_accel == 2.0
    assert p.control_effort_weight_yaw == 0.0


def test_negative_channel_weight_is_rejected() -> None:
    """Verify negative per-channel control-effort weights raise ValueError."""
    with pytest.raises(ValueError, match="control_effort_weight_accel must be >= 0"):
        CasADiUnicycleProjector(control_effort_weight_accel=-1.0, n_workers=0)
    with pytest.raises(ValueError, match="control_effort_weight_yaw must be >= 0"):
        CasADiUnicycleProjector(control_effort_weight_yaw=-1.0, n_workers=0)


def test_channel_weights_are_part_of_the_solver_cache_key() -> None:
    """Two different channel splits must not share a compiled NLP."""
    a = CasADiUnicycleProjector(
        control_effort_weight_accel=3.0, control_effort_weight_yaw=0.3, n_workers=0
    )
    b = CasADiUnicycleProjector(
        control_effort_weight_accel=1.0, control_effort_weight_yaw=0.5, n_workers=0
    )
    a._get_or_build_solver(10, 0.04)
    b._get_or_build_solver(10, 0.04)
    assert list(a._solver_cache)[0] != list(b._solver_cache)[0]


def test_resolved_channel_weights_reach_spawn_workers() -> None:
    """Workers rebuild the objective; unresolved Nones there would silently differ."""
    p = CasADiUnicycleProjector(
        control_effort_weight=1.0, control_effort_weight_accel=3.0, n_workers=0
    )
    assert p._pool_kwargs["control_effort_weight_accel"] == 3.0
    assert p._pool_kwargs["control_effort_weight_yaw"] == 1.0


def test_channel_weight_config_reader() -> None:
    """Verify _projection_channel_effort_weight parses, preserves zero, and validates channel weights."""
    from evaluate import _projection_channel_effort_weight as read

    assert read({}, "accel") is None
    assert read({"projection": {"enabled": True}}, "yaw") is None
    assert read({"projection": {"control_effort_weight_accel": 3.0}}, "accel") == 3.0
    # explicit zero must survive as 0.0, not collapse to None
    assert read({"projection": {"control_effort_weight_yaw": 0.0}}, "yaw") == 0.0
    with pytest.raises(ValueError, match="must be >= 0"):
        read({"projection": {"control_effort_weight_accel": -0.5}}, "accel")
    with pytest.raises(ValueError, match="must be a number"):
        read({"projection": {"control_effort_weight_yaw": "smooth"}}, "yaw")
