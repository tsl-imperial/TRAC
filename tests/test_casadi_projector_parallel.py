# TRAC: Parallel CasADi projection must be numerically identical to the serial path.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Parallel CasADi projection must be numerically identical to the serial path.

The projection produces paper-reported numbers, so the process-pool fast path is
only trustworthy if it is indistinguishable from the original serial loop. These
tests assert exact-to-floating-point agreement on the projected states AND on the
per-sample diagnostics, not merely "close enough" aggregate metrics.

Threading is deliberately not tested: CasADi solver objects are not thread-safe
and sharing one across threads segfaults the interpreter. Parallelism here is by
process, each worker owning its own solver cache.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("casadi")

from trac.optim.unicycle_projector import (  # noqa: E402
    CasADiUnicycleProjector,
    _resolve_worker_count,
)


def _batch(
    batch_size: int = 6, horizon: int = 40, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a synthetic batch with varied valid spans to exercise order handling.

    Args:
        batch_size: Number of trajectories in the batch.
        horizon: Number of timesteps per trajectory.
        seed: Random seed for generating trajectories.

    Returns:
        Tuple of (state, mask, start_state, end_state) tensors.
    """
    rng = np.random.RandomState(seed)
    xy = np.cumsum(rng.randn(batch_size, horizon, 2) * 0.2, axis=1)
    state = np.zeros((batch_size, horizon, 4), dtype=np.float64)
    state[..., :2] = xy
    mask = np.ones((batch_size, horizon), dtype=bool)
    # Ragged tails, plus one fully-empty row to cover the empty-mask branch.
    mask[1, 30:] = False
    mask[2, 25:] = False
    mask[3, :] = False
    start = np.zeros((batch_size, 4))
    end = np.zeros((batch_size, 4))
    for b in range(batch_size):
        valid = np.where(mask[b])[0]
        if len(valid) == 0:
            continue
        start[b, :2] = xy[b, valid[0]] + 0.05
        end[b, :2] = xy[b, valid[-1]] - 0.05
    return (
        torch.tensor(state, dtype=torch.float32),
        torch.tensor(mask),
        torch.tensor(start, dtype=torch.float32),
        torch.tensor(end, dtype=torch.float32),
    )


def _project(n_workers: int) -> Any:
    """Run CasADiUnicycleProjector on the default synthetic batch.

    Args:
        n_workers: Number of worker processes (0 for serial execution).

    Returns:
        Projection result object from CasADiUnicycleProjector.project.
    """
    state, mask, start, end = _batch()
    projector = CasADiUnicycleProjector(n_workers=n_workers)
    try:
        return projector.project(state, mask=mask, start_state=start, end_state=end, dt=0.04)
    finally:
        projector.close()


def test_parallel_projection_matches_serial_exactly() -> None:
    """Parallel process-pool projection matches serial projection bit-for-bit."""
    serial = _project(0)
    parallel = _project(3)

    torch.testing.assert_close(
        parallel.projected_state, serial.projected_state, rtol=0.0, atol=0.0
    )


def test_parallel_projection_preserves_per_sample_diagnostics() -> None:
    """Order matters: diagnostics are positional, and workers finish out of order."""
    serial = _project(0).diagnostics
    parallel = _project(3).diagnostics

    for key in ("n_samples_total", "n_samples_success", "iterations"):
        assert parallel[key] == serial[key], f"diagnostic {key!r} diverged under parallelism"
    assert parallel["solver_success_rate"] == pytest.approx(serial["solver_success_rate"])


def test_empty_mask_row_does_not_shift_later_rows() -> None:
    """A fully-masked row must stay zeroed and not shift later rows in the batch."""
    state, mask, start, end = _batch()
    projector = CasADiUnicycleProjector(n_workers=0)
    try:
        res = projector.project(state, mask=mask, start_state=start, end_state=end, dt=0.04)
    finally:
        projector.close()
    assert res.diagnostics["n_samples_total"] == state.shape[0] - 1
    assert torch.all(res.projected_state[3] == 0.0)
    for b in (4, 5):
        torch.testing.assert_close(res.projected_state[b, 0, :2], start[b, :2], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(res.projected_state[b, -1, :2], end[b, :2], rtol=1e-4, atol=1e-4)


def test_init_state_defaults_to_the_target() -> None:
    """Omitting init_state must reproduce the original single-argument behaviour."""
    state, mask, start, end = _batch()
    projector = CasADiUnicycleProjector(n_workers=0)
    try:
        implicit = projector.project(
            state, mask=mask, start_state=start, end_state=end, dt=0.04
        )
        explicit = projector.project(
            state, mask=mask, start_state=start, end_state=end, dt=0.04, init_state=state
        )
    finally:
        projector.close()
    torch.testing.assert_close(
        explicit.projected_state, implicit.projected_state, rtol=0.0, atol=0.0
    )


def test_init_state_shape_mismatch_is_rejected() -> None:
    """A mis-shaped initial guess must fail loudly, not broadcast silently."""
    state, mask, start, end = _batch()
    projector = CasADiUnicycleProjector(n_workers=0)
    try:
        with pytest.raises(ValueError, match="init_state xy shape"):
            projector.project(
                state, mask=mask, start_state=start, end_state=end, dt=0.04,
                init_state=state[:, :10],
            )
    finally:
        projector.close()


def test_worker_count_defaults_to_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker count resolves to 0 when no projection worker env vars are set."""
    monkeypatch.delenv("TRAC_PROJECTION_WORKERS", raising=False)
    monkeypatch.delenv("LOT_PROJECTION_WORKERS", raising=False)
    assert _resolve_worker_count(None) == 0


def test_worker_count_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker count reads TRAC_PROJECTION_WORKERS when explicitly unset."""
    monkeypatch.delenv("LOT_PROJECTION_WORKERS", raising=False)
    monkeypatch.setenv("TRAC_PROJECTION_WORKERS", "8")
    assert _resolve_worker_count(None) == 8


def test_worker_count_falls_back_to_legacy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker count falls back to legacy LOT_PROJECTION_WORKERS when TRAC var is absent."""
    monkeypatch.delenv("TRAC_PROJECTION_WORKERS", raising=False)
    monkeypatch.setenv("LOT_PROJECTION_WORKERS", "4")
    assert _resolve_worker_count(None) == 4


def test_explicit_worker_count_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit n_workers argument takes precedence over environment variables."""
    monkeypatch.setenv("TRAC_PROJECTION_WORKERS", "8")
    assert _resolve_worker_count(2) == 2


def test_malformed_env_falls_back_to_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo in the env var must not silently disable projection or crash a run."""
    monkeypatch.delenv("LOT_PROJECTION_WORKERS", raising=False)
    monkeypatch.setenv("TRAC_PROJECTION_WORKERS", "notanumber")
    assert _resolve_worker_count(None) == 0


def test_bound_excess_is_zero_for_a_feasible_trajectory() -> None:
    """The comparison metric must call a compliant trajectory compliant."""
    projector = CasADiUnicycleProjector(n_workers=0)
    # Straight line at constant, in-bounds speed: no excess on any axis.
    n, dt, speed = 40, 0.04, 8.0
    xy = np.stack([np.arange(n) * speed * dt, np.zeros(n)], axis=1)
    assert projector._bound_excess(xy, dt) == pytest.approx(0.0, abs=1e-9)


def test_bound_excess_grows_with_violation() -> None:
    """A jagged trajectory must score strictly worse than a smooth one.

    This ordering is what decides whether a failed solve returns its last iterate or
    the raw input, so if it inverts the fallback picks the worse trajectory.
    """
    projector = CasADiUnicycleProjector(n_workers=0)
    n, dt = 60, 0.04
    smooth = np.stack([np.arange(n) * 8.0 * dt, np.zeros(n)], axis=1)
    jagged = smooth.copy()
    jagged[1:-1:2, 1] += 0.05  # sawtooth: huge second difference at 25 Hz
    assert projector._bound_excess(jagged, dt) > projector._bound_excess(smooth, dt)


def test_failed_solve_prefers_the_less_violating_candidate() -> None:
    """Regression guard for the fallback that discarded the solver's work.

    Forcing max_iter=1 guarantees non-convergence, so every sequence takes the
    fallback path. Whatever is returned must be no worse, by the bound-excess
    measure, than the raw target it would previously have fallen back to.
    """
    state, mask, start, end = _batch()
    projector = CasADiUnicycleProjector(n_workers=0, ipopt_max_iter=1)
    try:
        res = projector.project(
            state, mask=mask, start_state=start, end_state=end, dt=0.04
        )
    finally:
        projector.close()

    assert res.diagnostics["solver_success_rate"] < 1.0, "expected forced non-convergence"
    used = res.diagnostics["n_fallback_last_iterate"] + res.diagnostics["n_fallback_unprojected"]
    assert used > 0, "fallback counters must record which branch each failure took"

    dt = 0.04
    out = res.projected_state[..., :2].numpy()
    raw = state[..., :2].numpy()
    start_xy = start[:, :2].numpy()
    end_xy = end[:, :2].numpy()
    mk = mask.numpy().astype(bool)
    for b in range(out.shape[0]):
        idx = np.where(mk[b])[0]
        if idx.size < 5:
            continue
        sl = slice(idx[0], idx[-1] + 1)
        # The reference must be the raw target WITH ENDPOINTS PINNED -- that is what
        # the projector would return and therefore what it compares against. Pinning
        # is not free: it displaces the boundary point, which at 25 Hz shows up as a
        # large second difference, so an unpinned reference understates the baseline.
        reference = raw[b, sl].copy()
        reference[0] = start_xy[b]
        reference[-1] = end_xy[b]
        assert projector._bound_excess(out[b, sl], dt) <= projector._bound_excess(reference, dt) + 1e-6, (
            f"sequence {b}: the fallback returned a MORE violating trajectory than the "
            f"pinned-target fallback it is supposed to beat"
        )


# =============================================================================
# One-step yaw/accel bound 
#
# The central stencil bounding (th[t+1]-th[t-1])/(2dt) has an EXACT null space:
# `theta[t] += (-1)**t * c` leaves every central difference unchanged for any c,
# so a pure period-2 alternation is invisible to the central bound at any
# amplitude (plan section 9.1). The tests below build that alternation directly
# to demonstrate the blind spot and to pin the one-step bound that closes it.
# =============================================================================


def _null_space_yaw_path(n: int = 50, dt: float = 0.04, speed: float = 5.0,
                          amplitude: float = 0.5) -> np.ndarray:
    """A path whose heading alternates by +/- amplitude every step, exactly.

    Central difference at any interior t: theta[t+1] - theta[t-1] = 0 exactly,
    because t+1 and t-1 share parity and therefore sign. The one-step change is
    2*amplitude, unconstrained by any central bound. Only the two indices nearest
    each end (where the coupling equality and the re-derivation both fall back to
    a one-sided, not central, formula) see a different, boundary-specific value --
    tests below measure the INTERIOR (``[2:-2]``) for this reason.

    Args:
        n: Number of trajectory timesteps.
        dt: Sampling interval in seconds.
        speed: Constant travel speed in meters per second.
        amplitude: Alternating heading offset amplitude in radians.

    Returns:
        Array of shape (n, 2) containing 2D trajectory positions.
    """
    t = np.arange(n)
    theta = amplitude * ((-1.0) ** t)
    xy = np.zeros((n, 2), dtype=np.float64)
    for i in range(1, n):
        xy[i, 0] = xy[i - 1, 0] + speed * dt * np.cos(theta[i - 1])
        xy[i, 1] = xy[i - 1, 1] + speed * dt * np.sin(theta[i - 1])
    return xy


def _null_space_accel_path(n: int = 50, dt: float = 0.04, base_speed: float = 5.0,
                            amplitude: float = 2.0) -> np.ndarray:
    """Straight-line analogue of `_null_space_yaw_path` for speed/acceleration.

    Speed alternates by +/- amplitude every step; the central second difference of
    position (equivalently, the central difference of speed) cancels it exactly at
    every interior point, for the identical reason (plan section 2).

    Args:
        n: Number of trajectory timesteps.
        dt: Sampling interval in seconds.
        base_speed: Mean travel speed in meters per second.
        amplitude: Alternating speed perturbation in meters per second.

    Returns:
        Array of shape (n, 2) containing 2D trajectory positions.
    """
    t = np.arange(n)
    speed = base_speed + amplitude * ((-1.0) ** t)
    xy = np.zeros((n, 2), dtype=np.float64)
    for i in range(1, n):
        xy[i, 0] = xy[i - 1, 0] + speed[i - 1] * dt
    return xy


def _central_feasible_one_step_violating_path(n: int = 80, dt: float = 0.04,
                                                speed: float = 5.0, amplitude: float = 1.3) -> np.ndarray:
    """A path that is central-feasible EVERYWHERE (including the boundary) yet
    one-step-violating, for `_bound_excess`.

    `_null_space_yaw_path` is not usable here: `_bound_excess` takes a plain
    ``max`` over every index with no interior/boundary distinction, and the
    boundary's one-sided formula turns a hard alternation on/off at full
    amplitude into its own (unrelated) central violation right at the edges. A
    smooth ``sin^2`` envelope, zero at both ends with zero derivative there too,
    ramps the alternation's amplitude in gently enough that the boundary rows
    stay feasible, isolating the one-step-only violation the test is about.

    Args:
        n: Number of trajectory timesteps.
        dt: Sampling interval in seconds.
        speed: Constant travel speed in meters per second.
        amplitude: Peak heading alternation amplitude in radians.

    Returns:
        Array of shape (n, 2) containing 2D trajectory positions.
    """
    t = np.arange(n)
    envelope = amplitude * np.sin(np.pi * t / (n - 1)) ** 2
    theta = envelope * ((-1.0) ** t)
    xy = np.zeros((n, 2), dtype=np.float64)
    for i in range(1, n):
        xy[i, 0] = xy[i - 1, 0] + speed * dt * np.cos(theta[i - 1])
        xy[i, 1] = xy[i - 1, 1] + speed * dt * np.sin(theta[i - 1])
    return xy


def _pin_and_project(projector: CasADiUnicycleProjector, xy: np.ndarray, dt: float) -> Any:
    """Pin endpoints to xy[0] and xy[-1] and project a single trajectory.

    Args:
        projector: Configured CasADiUnicycleProjector instance.
        xy: Input 2D positions of shape (n, 2).
        dt: Sampling interval in seconds.

    Returns:
        Projection result object from projector.project.
    """
    n = xy.shape[0]
    mask = torch.ones(1, n, dtype=torch.bool)
    start = torch.zeros(1, 4, dtype=torch.float64)
    end = torch.zeros(1, 4, dtype=torch.float64)
    start[0, :2] = torch.tensor(xy[0])
    end[0, :2] = torch.tensor(xy[-1])
    state = torch.zeros(1, n, 4, dtype=torch.float64)
    state[0, :, :2] = torch.tensor(xy)
    return projector.project(state, mask=mask, start_state=start, end_state=end, dt=dt)


def test_one_step_yaw_change_is_bounded_when_enabled() -> None:
    """Defect 1: with the flag on, no adjacent pair may exceed omega_max*dt.

    Measured on the heading RE-DERIVED from the projected positions, not the
    lifted `th` -- `project()` discards `th` and calls
    `derive_4d_state_from_positions`, so the re-derived heading is what the
    evaluation actually sees (plan test 1).
    """
    dt = 0.04
    xy = _null_space_yaw_path(dt=dt)
    projector = CasADiUnicycleProjector(n_workers=0, one_step_bounds="yaw")
    try:
        result = _pin_and_project(projector, xy, dt)
    finally:
        projector.close()
    assert result.diagnostics["success"]
    theta = result.projected_state[0, :, 2].numpy()
    one_step = np.abs(np.diff(theta))[2:-2]  # exclude the boundary's one-sided rows
    assert one_step.max() <= projector.omega_max * dt + 1e-3


def test_central_bound_alone_admits_a_six_x_one_step_change() -> None:
    """Regression witness for the current defect: with the flag off (the
    default), the central-only stencil admits a one-step change several times
    omega_max*dt even though the solve converges (plan test 2).
    """
    dt = 0.04
    xy = _null_space_yaw_path(dt=dt)
    projector = CasADiUnicycleProjector(n_workers=0, one_step_bounds="none")
    try:
        result = _pin_and_project(projector, xy, dt)
    finally:
        projector.close()
    assert result.diagnostics["success"]
    theta = result.projected_state[0, :, 2].numpy()
    one_step = np.abs(np.diff(theta))[2:-2]
    assert one_step.max() > 3 * projector.omega_max * dt


def test_one_step_accel_change_is_bounded_when_enabled() -> None:
    """Section 2 equivalent of the yaw test: "yaw" alone leaves the acceleration
    one-step blind spot open, "yaw_accel" closes it too (plan test 13).
    """
    dt = 0.04
    xy = _null_space_accel_path(dt=dt)

    yaw_only = CasADiUnicycleProjector(n_workers=0, one_step_bounds="yaw")
    yaw_accel = CasADiUnicycleProjector(n_workers=0, one_step_bounds="yaw_accel")
    try:
        r_yaw = _pin_and_project(yaw_only, xy, dt)
        r_yaw_accel = _pin_and_project(yaw_accel, xy, dt)
    finally:
        yaw_only.close()
        yaw_accel.close()
    assert r_yaw.diagnostics["success"] and r_yaw_accel.diagnostics["success"]

    def _interior_one_step_accel(result: Any) -> float:
        """Compute maximum interior one-step acceleration magnitude from a projection result.

        Args:
            result: Projection result containing projected_state.

        Returns:
            Maximum absolute one-step acceleration across interior timesteps.
        """
        v = result.projected_state[0, :, 3].numpy()
        return float((np.abs(np.diff(v)) / dt)[2:-2].max())

    assert _interior_one_step_accel(r_yaw) > 3 * yaw_only.a_max, (
        "'yaw' alone must still leave a large one-step acceleration change admitted"
    )
    assert _interior_one_step_accel(r_yaw_accel) <= yaw_accel.a_max + 1e-2


def test_one_step_yaw_bound_implies_the_central_bound() -> None:
    """The redundancy proof that justifies dropping the now-implied central row
    when the flag is on (plan test 8, pure numpy, no solver).

    The central rate at an interior point is the mean of its two flanking
    one-step rates, and the mean of two numbers each in [-w, w] is in [-w, w].
    """
    rng = np.random.RandomState(0)
    omega_max, dt, n = math.pi / 4, 0.04, 200
    one_step = rng.uniform(-omega_max, omega_max, size=n - 1) * dt
    theta = np.concatenate([[0.0], np.cumsum(one_step)])
    central = (theta[2:] - theta[:-2]) / (2 * dt)
    assert np.all(np.abs(central) <= omega_max + 1e-9)


def test_bound_excess_counts_one_step_violations_when_enabled() -> None:
    """Pins the failed-solve fallback mismatch (plan test 7, plan section 4's
    `_bound_excess` row): a trajectory that is central-feasible everywhere but
    one-step-violating must score zero excess at "none" and nonzero at "yaw".
    Without this, a last iterate that is central-feasible but one-step-wild
    would be judged the better fallback candidate purely because central excess
    cannot see the defect.
    """
    dt = 0.04
    xy = _central_feasible_one_step_violating_path(dt=dt)
    plain = CasADiUnicycleProjector(n_workers=0, one_step_bounds="none")
    guarded = CasADiUnicycleProjector(n_workers=0, one_step_bounds="yaw")
    assert plain._bound_excess(xy, dt) == pytest.approx(0.0, abs=1e-6)
    assert guarded._bound_excess(xy, dt) > 0.0


def test_invalid_one_step_bounds_is_rejected() -> None:
    """Construction-time ValueError, so a config typo cannot degrade to the
    default (plan test 6)."""
    with pytest.raises(ValueError, match="one_step_bounds must be one of"):
        CasADiUnicycleProjector(one_step_bounds="bogus", n_workers=0)


def test_disabled_one_step_bounds_reproduces_byte_identical_output() -> None:
    """`one_step_bounds="none"` (the default) must reproduce the pre-existing
    central-only stencil EXACTLY (plan test 3).

    The golden array was captured on the PRE-CHANGE commit -- see
    tests/data/golden_unicycle_projection_disabled_one_step_bounds.npz and
    the one-step bound regression plan. Regenerating it after
    the patch would only pin self-consistency and prove nothing about the
    change, so it must never be regenerated from a post-patch run.
    """
    golden_path = Path(__file__).resolve().parent / "data" / "golden_unicycle_projection_disabled_one_step_bounds.npz"
    golden = np.load(golden_path)

    n, dt = 40, 0.04
    t = np.arange(n)
    theta = 0.05 * t * dt + 0.095 * ((-1.0) ** t)
    theta = theta.astype(np.float64)
    xy = np.zeros((n, 2), dtype=np.float64)
    for i in range(1, n):
        xy[i, 0] = xy[i - 1, 0] + 5.0 * dt * np.cos(theta[i - 1])
        xy[i, 1] = xy[i - 1, 1] + 5.0 * dt * np.sin(theta[i - 1])
    # The input generator must not have drifted from what produced the golden file.
    np.testing.assert_array_equal(xy, golden["input_xy"])

    state = np.zeros((1, n, 4), dtype=np.float64)
    state[0, :, :2] = xy
    mask = torch.ones(1, n, dtype=torch.bool)
    start = torch.zeros(1, 4, dtype=torch.float64)
    end = torch.zeros(1, 4, dtype=torch.float64)
    start[0, :2] = torch.tensor(xy[0])
    end[0, :2] = torch.tensor(xy[-1])
    state_t = torch.tensor(state, dtype=torch.float64)

    projector = CasADiUnicycleProjector(n_workers=0)  # default one_step_bounds="none"
    try:
        result = projector.project(state_t, mask=mask, start_state=start, end_state=end, dt=dt)
    finally:
        projector.close()

    projected_xy = result.projected_state[..., :2].numpy()
    np.testing.assert_allclose(projected_xy, golden["projected_xy"], rtol=0.0, atol=1e-12)
    assert result.diagnostics["iterations"] == pytest.approx(float(golden["iterations"]))


def test_one_step_bounds_propagates_to_spawn_workers() -> None:
    """Pins the `_pool_kwargs` omission hazard (plan test 5): workers build a
    projector from this dict only, so omitting the flag would silently solve an
    unconstrained problem in the parallel path while the serial path solves the
    constrained one, with no error.
    """
    projector = CasADiUnicycleProjector(n_workers=0, one_step_bounds="yaw", one_step_yaw_max=0.5)
    assert projector._pool_kwargs["one_step_bounds"] == projector.one_step_bounds == "yaw"
    assert projector._pool_kwargs["one_step_yaw_max"] == projector.one_step_yaw_max == 0.5


def _unicycle_project(n_workers: int, one_step_bounds: str) -> Any:
    """Run CasADiUnicycleProjector with a given worker count and one-step bound mode.

    Args:
        n_workers: Number of worker processes (0 for serial execution).
        one_step_bounds: One-step bound configuration mode.

    Returns:
        Projection result object from CasADiUnicycleProjector.project.
    """
    state, mask, start, end = _batch()
    projector = CasADiUnicycleProjector(n_workers=n_workers, one_step_bounds=one_step_bounds)
    try:
        return projector.project(state, mask=mask, start_state=start, end_state=end, dt=0.04)
    finally:
        projector.close()


@pytest.mark.parametrize("one_step_bounds", ["none", "yaw"])
def test_unicycle_parallel_projection_matches_serial_exactly(one_step_bounds: str) -> None:
    """Parallel and serial projection must agree bit-for-bit across `one_step_bounds` modes."""
    serial = _unicycle_project(0, one_step_bounds)
    parallel = _unicycle_project(3, one_step_bounds)
    torch.testing.assert_close(
        parallel.projected_state, serial.projected_state, rtol=0.0, atol=0.0
    )
