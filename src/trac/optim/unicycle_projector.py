# TRAC: Feasibility projection over the lifted 4D unicycle state, central differences.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Feasibility projection over the lifted 4D unicycle state, central differences.

Three design choices make IPOPT converge reliably on real trajectories:

**Lifted variables.** Heading and speed become explicit decision variables rather
than quantities recomputed after the solve. The bounds on speed, acceleration and
yaw rate are then LINEAR in the decision variables, and all the nonlinearity is
confined to the 2N coupling equalities, whose Jacobian is banded. That is the
direct-transcription structure IPOPT is built for, as opposed to the previous
formulation where every constraint was quadratic in positions with no structure to
exploit.

**Central differences throughout.** The coupling equalities reproduce
``masked_first_derivative`` exactly -- central over the interior, one-sided at the
two ends -- so the state this projector optimises is the same state
``derive_4d_state_from_positions`` recovers from the projected positions. Without
that the solver could satisfy every constraint and the evaluation could still
report a violation, because it would be measuring a different quantity.

**Yaw rate is enforced.** The previous projector bounded speed and total
acceleration only. ``omega_max`` was declared in ``ProjectionBounds`` and never
referenced anywhere, so "feasibility projection" left yaw feasibility entirely to
the learned model.

On what this does NOT constrain. The unicycle equality is a change of coordinates,
not a restriction: given positions, ``(theta, v)`` are determined, and given
``(theta, v)`` plus a start point, positions are determined. A unicycle with
unbounded controls can follow any path, so the coupling equalities reject nothing.
Every physical claim this projector supports rests on the three INEQUALITY bounds.
A bicycle model would add real content via a speed-coupled turning limit
(``|omega| <= v * tan(delta_max) / L``), which is deliberately out of scope.

Heading is kept UNWRAPPED inside the solver. Wrapping to [-pi, pi] is
discontinuous and would break the derivative-based solver; at ``omega_max = pi/4``
and ``dt = 0.04`` a single step turns at most 0.0314 rad, so an unwrapped heading
initialised by ``np.unwrap`` never accumulates an ambiguity.
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from trac.models.state_derivation import derive_4d_state_from_positions

from .problem_builder import ProjectionBounds, ProjectionResult

if TYPE_CHECKING:
    from concurrent.futures import ProcessPoolExecutor


@dataclass(slots=True)
class _UnicycleSolverData:
    solver: object  # ca.Function
    lbg: list[float]
    ubg: list[float]
    lbx: list[float]
    ubx: list[float]


# Process-level parallelism: CasADi solver objects are not thread-safe (sharing one
# across threads segfaults), and the evaluation process has CUDA initialised so the
# pool must use "spawn" rather than fork. Each worker owns its own solver cache.
def build_prior_cold_start_xy(
    ego_prior_xy: torch.Tensor,
    ego_mask: torch.Tensor,
    start_xy: torch.Tensor,
    end_xy: torch.Tensor,
) -> torch.Tensor:
    """Return a route-prior cold-start trajectory for the NLP's ``x0``.

    Uses ``ego_prior_xy`` where it is non-zero, falling back to linear interpolation
    between the boundary endpoints when the prior slice is all-zero (synthetic
    fixtures, and scenes where routing failed).

    Lives here rather than in a script because both the projected evaluation path
    and the standalone projection comparison need it, and the comparison script
    already imports from ``scripts/evaluate.py`` -- defining it in either script
    would create an import cycle.

    Args:
        ego_prior_xy: Route prior positions of shape ``[batch, steps, 2]``.
        ego_mask: Boolean validity mask of shape ``[batch, steps]``.
        start_xy: Entry boundary positions of shape ``[batch, 2]``.
        end_xy: Exit boundary positions of shape ``[batch, 2]``.

    Returns:
        Cold-start position tensor of shape ``[batch, steps, 2]``.
    """
    cold = ego_prior_xy.clone()
    for b in range(ego_prior_xy.shape[0]):
        valid = torch.nonzero(ego_mask[b], as_tuple=False).flatten()
        if valid.numel() == 0:
            continue
        first_t = int(valid[0].item())
        last_t = int(valid[-1].item())
        prior_slice = ego_prior_xy[b, first_t : last_t + 1]
        if not prior_slice.abs().gt(1e-8).any():
            n_valid = last_t - first_t + 1
            tau = torch.linspace(
                0.0, 1.0, n_valid, device=ego_prior_xy.device, dtype=ego_prior_xy.dtype
            )
            cold[b, first_t : last_t + 1] = (
                start_xy[b].unsqueeze(0) * (1.0 - tau.unsqueeze(-1))
                + end_xy[b].unsqueeze(0) * tau.unsqueeze(-1)
            )
    return cold


def _resolve_worker_count(explicit: int | None) -> int:
    """Resolve the worker count: explicit arg > TRAC_PROJECTION_WORKERS env > serial.

    Falls back to ``LOT_PROJECTION_WORKERS`` if ``TRAC_PROJECTION_WORKERS`` is unset.
    Returns 0 or 1 to mean "run serially". Defaulting to serial keeps existing
    callers, and every test that does not opt in, on the original code path.

    Args:
        explicit: Explicitly requested worker count, or None to read from environment.

    Returns:
        Non-negative worker count (0 or 1 runs serially).
    """
    if explicit is not None:
        return max(0, int(explicit))
    raw = (
        os.environ.get("TRAC_PROJECTION_WORKERS", "").strip()
        or os.environ.get("LOT_PROJECTION_WORKERS", "").strip()
    )
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def build_smoothed_init_xy(
    xy: torch.Tensor,
    mask: torch.Tensor,
    *,
    dt: float,
    a_max: float,
    max_passes: int = 64,
) -> torch.Tensor:
    """Low-pass the trajectory until it is (nearly) inside the acceleration bound.

    A middle ground between the two initialisations that already exist. Warm-starting
    from the raw cascade output begins deep outside the feasible set -- median |a| of
    77 m/s^2 against a bound of 5 -- which is exactly the condition an interior-point
    method handles worst. Cold-starting from the route prior begins smooth and nearly
    feasible but discards everything the cascade learned. Smoothing the cascade output
    keeps its shape while starting the solver near, or inside, the feasible set.

    Repeated binomial [1,2,1]/4 passes, endpoints held fixed, stopping as soon as the
    central second difference respects ``a_max``. Each pass is O(n), unlike the
    closed-form min-jerk smoother whose dense solve is O(n^3) and would dominate the
    projection itself on long crossings.

    NOTE this bounds TOTAL acceleration (the second difference of position), which is
    a conservative proxy for the longitudinal bound the projector enforces. It only
    has to produce a good starting point, not a feasible answer -- the solver still
    owns feasibility.

    Args:
        xy: Input position trajectories of shape ``[batch, steps, 2]``.
        mask: Boolean validity mask of shape ``[batch, steps]``.
        dt: Timestep duration in seconds.
        a_max: Target acceleration ceiling in m/s^2.
        max_passes: Maximum number of binomial smoothing passes per sequence.

    Returns:
        Smoothed position tensor of shape ``[batch, steps, 2]`` with endpoints preserved.
    """
    out = xy.clone()
    mask_np = mask.detach().cpu().numpy().astype(bool)
    limit = a_max * dt * dt
    for b in range(xy.shape[0]):
        idx = np.where(mask_np[b])[0]
        if idx.size < 5:
            continue
        first_t, last_t = int(idx[0]), int(idx[-1])
        seg = out[b, first_t : last_t + 1].clone()
        start, end = seg[0].clone(), seg[-1].clone()
        for _ in range(max_passes):
            second = (seg[2:] - 2.0 * seg[1:-1] + seg[:-2]).norm(dim=-1)
            if float(second.max()) <= limit:
                break
            seg[1:-1] = 0.25 * seg[:-2] + 0.5 * seg[1:-1] + 0.25 * seg[2:]
            seg[0], seg[-1] = start, end
        out[b, first_t : last_t + 1] = seg
    return out


_WORKER_PROJECTOR: dict[str, "CasADiUnicycleProjector"] = {}


def _worker_init(init_kwargs: dict) -> None:
    """Initialize a process-local ``CasADiUnicycleProjector`` inside a pool worker.

    Args:
        init_kwargs: Keyword arguments passed to ``CasADiUnicycleProjector``.
    """
    _WORKER_PROJECTOR["instance"] = CasADiUnicycleProjector(**init_kwargs)


def _worker_solve(payload: tuple) -> tuple:
    """Project one trajectory payload using the process-local worker projector.

    Args:
        payload: Tuple ``(index, target, init, start_xy, end_xy, dt)``.

    Returns:
        Tuple ``(index, projected_xy, stats)`` for the solved trajectory.
    """
    index, target, init, start_xy, end_xy, dt = payload
    projector = _WORKER_PROJECTOR["instance"]
    projected, stats = projector._project_single(
        target, init_xy=init, start_xy=start_xy, end_xy=end_xy, dt=dt
    )
    return index, projected, stats


def _solve_serial(projector: "CasADiUnicycleProjector", payload: tuple) -> tuple:
    """Project one trajectory payload serially on the provided projector instance.

    Args:
        projector: ``CasADiUnicycleProjector`` used to run the solve.
        payload: Tuple ``(index, target, init, start_xy, end_xy, dt)``.

    Returns:
        Tuple ``(index, projected_xy, stats)`` for the solved trajectory.
    """
    index, target, init, start_xy, end_xy, dt = payload
    projected, stats = projector._project_single(
        target, init_xy=init, start_xy=start_xy, end_xy=end_xy, dt=dt
    )
    return index, projected, stats


class CasADiUnicycleProjector:
    """Project a trajectory onto the kinematically feasible set of a unicycle.

    Decision variables per valid slice of length ``N``::

        p_0 .. p_{N-1}      positions, 2N scalars
        theta_0 .. theta_N-1  heading, unwrapped
        v_0 .. v_{N-1}      speed

    Objective: ``sum_t ||p_t - p_hat_t||^2`` -- stay as close as possible to the
    cascade output, in position space only, so the objective is directly comparable
    to the ADE the paper reports.

    Subject to:

    * coupling equalities reproducing ``masked_first_derivative`` (central interior,
      forward at the first step, backward at the last)
    * hard endpoint equality on position
    * ``v_min <= v_t <= v_max`` as simple variable bounds
    * ``|a_t| <= a_max`` where ``a_t`` is the same-convention derivative of ``v``
    * ``|omega_t| <= omega_max`` likewise for ``theta``
    * optionally, ``one_step_bounds`` additionally bounds every ADJACENT pair
      ``(t, t-1)`` directly, closing the central stencil's exact null space (see the
      constructor docstring); default off

    Solvers are cached by ``(N, dt, objective, control_effort_weight,
    control_effort_weight_accel, control_effort_weight_yaw,
    one_step_bounds, one_step_yaw_max)``.
    """

    def __init__(
        self,
        *,
        method_name: str = "casadi_unicycle_projection",
        bounds: ProjectionBounds | None = None,
        # Strictly positive by default. At v = 0 the coupling equality degenerates to
        # p_{t+1} = p_{t-1} and leaves theta_t free, and the heading read back from
        # positions becomes atan2 of a displacement at solver-tolerance scale, i.e.
        # noise. Measured effect on a 16-sequence batch: max recovered yaw rate fell
        # from 38.77 to 0.836 rad/s against a 0.785 bound. The cost is a stopped
        # vehicle creeping at 5 cm/s, about 60 cm over a 12 s stop.
        v_min: float = 0.05,
        # 500 was not enough for long sequences: an N=314 crossing needed 844
        # iterations, and failing meant falling back to the unprojected trajectory.
        # Most sequences converge in ~100, so the raised ceiling is paid only by the
        # hard ones.
        ipopt_max_iter: int = 3000,
        ipopt_print_level: int = 0,
        ipopt_tol: float = 1e-6,
        n_workers: int | None = None,
        # "distance" projects onto the feasible set nearest the target. "jerk"
        # minimises squared third differences instead, under the IDENTICAL constraint
        # set, producing a smooth feasible trajectory that can seed a second solve.
        # Bounds the compiled-solver cache PER PROJECTOR (and therefore per worker).
        # 48 keeps the common lengths hot while capping worker RSS.
        solver_cache_size: int = 48,
        objective: str = "distance",
        # Weight on the tracking term retained in jerk mode. Small but nonzero: it
        # keeps the problem strictly convex in directions the jerk stencil does not
        # constrain, without materially competing with smoothness.
        jerk_tracking_weight: float = 1e-3,
        # Adds `w * sum_t [(a_t/a_max)^2 + (omega_t/omega_max)^2]` to the objective.
        # Both quantities are LINEAR in the lifted variables, so this stays a convex
        # quadratic and the only nonlinearity remains the coupling equalities -- the
        # problem class and solve cost are unchanged.
        #
        # Normalised by the bounds on purpose. Raw `a` runs to 5 m/s^2 and raw `omega`
        # to 0.785 rad/s, so an unnormalised sum is ~40x more sensitive to
        # acceleration and the yaw term would be decorative. Dividing each by its own
        # bound makes both terms dimensionless and O(1) at the constraint boundary, so
        # a single scalar weight trades against tracking in interpretable units.
        #
        # Default 0.0 reproduces the pure-tracking objective exactly.
        #
        # This is the SHARED default for both channels. Leave the two overrides below
        # unset to get the old single-weight behaviour byte for byte.
        control_effort_weight: float = 0.0,
        # Per-channel overrides. `None` falls back to `control_effort_weight`.
        #
        # Split out on 2026-08-06 because one scalar provably cannot satisfy both
        # channels: measured against ground truth on val, the acceleration crossing
        # (where mean |a| passes GT's 0.704) sits between w=1 and w=5, while the yaw
        # crossing (mean |omega| vs GT's 0.212) sits between w=0 and w=0.5. At the best
        # shared value, w=1, acceleration is still too rough at 0.925 and yaw is already
        # over-smoothed at 0.169.
        control_effort_weight_accel: float | None = None,
        control_effort_weight_yaw: float | None = None,
        # The central stencils above bound (th[t+1]-th[t-1])/(2dt) and
        # (v[t+1]-v[t-1])/(2dt), which has an EXACT null space: adding (-1)^t * c to
        # every heading (or speed) leaves every central difference unchanged for any
        # c, so the central rows exert literally zero control over an alternating
        # mode. "yaw" adds -one_step_yaw_max <= (th[t]-th[t-1])/dt <= one_step_yaw_max
        # for every adjacent pair, closing that null space for heading; "yaw_accel"
        # adds the same for speed against a_max too. "none" reproduces the pre-existing
        # central-only stencil exactly -- see
        # test_disabled_one_step_bounds_reproduces_byte_identical_output.
        #
        # Default "none": this changes the feasible set of every projected
        # trajectory, so it is a modelling change opted into and compared, not a
        # correctness fix switched on underneath existing artifacts.
        one_step_bounds: str = "none",
        # The one-step yaw bound is a SEPARATE float from omega_max rather than a
        # reuse of it, so a looser ablation (e.g. 2*omega_max, which still closes the
        # branch-slip null space while distorting turns less) is cheap: one more
        # cache-key slot, no new constraint-building code. None means "use
        # omega_max", the tightest defensible choice and the recommended default
        # once one_step_bounds is enabled. Only meaningful when one_step_bounds !=
        # "none"; the acceleration one-step row always reuses a_max directly, there
        # is no separate ablation knob for it.
        one_step_yaw_max: float | None = None,
    ) -> None:
        """Initialize the CasADi/IPOPT lifted-unicycle feasibility projector.

        Args:
            method_name: Method label recorded in projection diagnostics.
            bounds: Optional ``ProjectionBounds`` specifying speed, acceleration,
                and yaw-rate ceilings.
            v_min: Positive lower bound on speed in m/s to avoid heading degeneracy.
            ipopt_max_iter: Maximum IPOPT iterations per trajectory solve.
            ipopt_print_level: IPOPT verbosity level (0 suppresses stdout).
            ipopt_tol: IPOPT convergence tolerance.
            n_workers: Optional worker process count (None reads env, 0/1 is serial).
            solver_cache_size: Maximum number of compiled solvers cached per projector.
            objective: Projection objective mode (``"distance"`` or ``"jerk"``).
            jerk_tracking_weight: Small position-tracking weight used when ``objective="jerk"``.
            control_effort_weight: Shared dimensionless control-effort penalty weight.
            control_effort_weight_accel: Optional acceleration-channel effort weight override.
            control_effort_weight_yaw: Optional yaw-rate-channel effort weight override.
            one_step_bounds: Adjacent-step bound mode (``"none"``, ``"yaw"``, or ``"yaw_accel"``).
            one_step_yaw_max: Optional adjacent-step yaw-rate ceiling in rad/s.
        """
        try:
            import casadi  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "CasADi is required for CasADiUnicycleProjector. "
                "Install project dependencies with `uv sync` (casadi is a core dependency)."
            ) from exc

        self.method_name = method_name
        self._bounds = bounds or ProjectionBounds()
        self.v_min = float(v_min)
        self.v_max = float(self._bounds.max_speed_mps)
        self.a_max = float(self._bounds.max_acceleration_mps2)
        self.omega_max = float(self._bounds.max_yaw_rate_radps)
        self.ipopt_max_iter = int(ipopt_max_iter)
        self.ipopt_print_level = int(ipopt_print_level)
        self.ipopt_tol = float(ipopt_tol)
        if objective not in ("distance", "jerk"):
            raise ValueError(f"objective must be 'distance' or 'jerk', got {objective!r}")
        self.objective = objective
        self.jerk_tracking_weight = float(jerk_tracking_weight)
        if control_effort_weight < 0.0:
            raise ValueError(
                f"control_effort_weight must be >= 0, got {control_effort_weight!r}"
            )
        self.control_effort_weight = float(control_effort_weight)
        for _name, _value in (
            ("control_effort_weight_accel", control_effort_weight_accel),
            ("control_effort_weight_yaw", control_effort_weight_yaw),
        ):
            if _value is not None and _value < 0.0:
                raise ValueError(f"{_name} must be >= 0, got {_value!r}")
        # `None` means "inherit the shared weight", so an unset override reproduces the
        # single-weight behaviour exactly rather than silently disabling a channel.
        self.control_effort_weight_accel = float(
            self.control_effort_weight if control_effort_weight_accel is None
            else control_effort_weight_accel
        )
        self.control_effort_weight_yaw = float(
            self.control_effort_weight if control_effort_weight_yaw is None
            else control_effort_weight_yaw
        )
        valid_one_step_bounds = ("none", "yaw", "yaw_accel")
        if one_step_bounds not in valid_one_step_bounds:
            raise ValueError(
                f"one_step_bounds must be one of {valid_one_step_bounds}, got {one_step_bounds!r}"
            )
        self.one_step_bounds = one_step_bounds
        if one_step_yaw_max is not None and one_step_yaw_max <= 0.0:
            raise ValueError(f"one_step_yaw_max must be > 0, got {one_step_yaw_max!r}")
        self.one_step_yaw_max = float(one_step_yaw_max) if one_step_yaw_max is not None else self.omega_max
        # Keyed by objective, control-effort weight, AND the one-step-bounds knobs:
        # each combination compiles a different NLP and must not share a cached
        # solver. Omitting any of these from the key would silently serve a solver
        # built for a different constraint set, and the run would look successful
        # while enforcing the wrong thing.
        # LRU-bounded. A compiled IPOPT NLP is specific to the trajectory length N, and
        # crossings run from ~50 to ~1500 steps, so an unbounded cache accumulates
        # hundreds of compiled solvers PER WORKER. Measured on the test split: ~1.13 GB
        # of growth per batch at 16 workers, ~2.26 GB at 32, on top of a ~2 GB/worker
        # floor. That reached the box's 251 GB ceiling around batch 50 and the run was
        # SIGKILLed with no traceback -- which looks exactly like an external kill and
        # cost two misdiagnoses before the memory trace settled it.
        self._solver_cache: "OrderedDict[tuple[int, float, str, float, str, float], _UnicycleSolverData]" = OrderedDict()
        self.solver_cache_size = max(1, int(solver_cache_size))

        self._n_workers = _resolve_worker_count(n_workers)
        self._pool = None
        self._pool_kwargs = {
            "method_name": method_name,
            "bounds": self._bounds,
            "v_min": self.v_min,
            "ipopt_max_iter": self.ipopt_max_iter,
            "ipopt_print_level": self.ipopt_print_level,
            "ipopt_tol": self.ipopt_tol,
            "solver_cache_size": self.solver_cache_size,
            "objective": self.objective,
            "jerk_tracking_weight": self.jerk_tracking_weight,
            "control_effort_weight": self.control_effort_weight,
            # Pass the RESOLVED per-channel values, not the raw Nones: the worker must
            # rebuild the identical objective, and re-resolving from a shared default
            # would be a second place for the two to drift apart.
            "control_effort_weight_accel": self.control_effort_weight_accel,
            "control_effort_weight_yaw": self.control_effort_weight_yaw,
            "one_step_bounds": self.one_step_bounds,
            "one_step_yaw_max": self.one_step_yaw_max,
            "n_workers": 0,  # workers never build pools of their own
        }

    def _get_pool(self) -> ProcessPoolExecutor:
        """Lazily create and return the spawn-context worker process pool.

        Returns:
            Initialized ``ProcessPoolExecutor`` instance.
        """
        if self._pool is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            self._pool = ProcessPoolExecutor(
                max_workers=self._n_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_worker_init,
                initargs=(self._pool_kwargs,),
            )
        return self._pool

    def close(self) -> None:
        """Shut the worker pool down. Safe to call repeatedly."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        """Best-effort shutdown of the worker pool on garbage collection."""
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def project(
        self,
        predicted_state: torch.Tensor,
        *,
        mask: torch.Tensor,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        dt: float = 0.04,
        init_state: torch.Tensor | None = None,
    ) -> ProjectionResult:
        """Project a batch of predicted 4D states. Returns positions plus derived state.

        ``init_state`` optionally supplies the solver's starting point independently
        of the objective target, for the warm-start ablation. When ``None`` the
        target doubles as the initial guess.

        Args:
            predicted_state: Predicted 4D unicycle states ``[batch, steps, 4]``.
            mask: Boolean validity mask ``[batch, steps]``.
            start_state: Entry boundary states ``[batch, >=2]``.
            end_state: Exit boundary states ``[batch, >=2]``.
            dt: Timestep duration in seconds.
            init_state: Optional 4D warm-start trajectory ``[batch, steps, 4]``.

        Returns:
            ``ProjectionResult`` holding the projected 4D state tensor and solver diagnostics.
        """
        if predicted_state.ndim != 3 or predicted_state.shape[-1] != 4:
            raise ValueError("predicted_state must have shape [batch, steps, 4].")

        target_xy = predicted_state[..., :2].detach().cpu().numpy().astype(float)
        init_source = predicted_state if init_state is None else init_state
        init_xy = init_source[..., :2].detach().cpu().numpy().astype(float)
        if init_xy.shape != target_xy.shape:
            raise ValueError(
                f"init_state xy shape {init_xy.shape} must match predicted_state xy "
                f"shape {target_xy.shape}"
            )
        mask_np = mask.detach().cpu().numpy().astype(bool)
        start_xy = start_state[:, :2].detach().cpu().numpy().astype(float)
        end_xy = end_state[:, :2].detach().cpu().numpy().astype(float)

        batch_size = target_xy.shape[0]
        result_xy = target_xy.copy()
        # Indexed by b so parallel completion order cannot permute the diagnostics.
        per_sample: list[dict | None] = [None] * batch_size

        spans: dict[int, slice] = {}
        for b in range(batch_size):
            valid = np.where(mask_np[b])[0]
            if valid.size == 0:
                per_sample[b] = {"success": False, "iterations": 0, "return_status": "empty_mask"}
                continue
            spans[b] = slice(int(valid[0]), int(valid[-1]) + 1)

        payloads = [
            (b, target_xy[b, sl], init_xy[b, sl], start_xy[b], end_xy[b], dt)
            for b, sl in spans.items()
        ]

        t0 = time.perf_counter()
        if self._n_workers > 1 and len(payloads) > 1:
            # chunksize=1: solve cost scales with sequence length, so larger chunks
            # would leave workers idle behind one long crossing.
            solved = list(self._get_pool().map(_worker_solve, payloads, chunksize=1))
        else:
            solved = [_solve_serial(self, payload) for payload in payloads]
        runtime = time.perf_counter() - t0

        for b, projected, stats in solved:
            result_xy[b, spans[b]] = projected
            per_sample[b] = stats

        if any(s is None for s in per_sample):
            missing = [i for i, s in enumerate(per_sample) if s is None]
            raise RuntimeError(
                f"projection lost results for batch indices {missing}; refusing to "
                "return a partially-projected batch"
            )
        per_sample = [s for s in per_sample if s is not None]

        projected_t = torch.from_numpy(result_xy).to(
            dtype=predicted_state.dtype, device=predicted_state.device
        )
        mask_t = mask.to(device=predicted_state.device, dtype=torch.bool)
        projected_state = derive_4d_state_from_positions(projected_t, mask=mask_t, dt=dt)
        projected_state = projected_state * mask_t.unsqueeze(-1).to(dtype=projected_state.dtype)

        return ProjectionResult(
            projected_state=projected_state,
            diagnostics=self._diagnostics(
                projected_state, mask_t, start_state, end_state, runtime, per_sample
            ),
        )

    # ------------------------------------------------------------------
    # Single-sequence solve
    # ------------------------------------------------------------------

    def _project_single(
        self,
        target_xy: np.ndarray,
        *,
        init_xy: np.ndarray,
        start_xy: np.ndarray,
        end_xy: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, dict]:
        """Solve the feasibility NLP for a single unpadded 2D trajectory slice.

        Args:
            target_xy: Target positions of shape ``[n, 2]``.
            init_xy: Initial-guess positions of shape ``[n, 2]``.
            start_xy: Entry boundary position ``[>=2]``.
            end_xy: Exit boundary position ``[>=2]``.
            dt: Timestep duration in seconds.

        Returns:
            Tuple ``(projected_xy, stats)`` with projected positions ``[n, 2]`` and
            per-sequence IPOPT status metadata.
        """
        n = target_xy.shape[0]
        if n < 3:
            # Too short for a central difference; pin the endpoints and return.
            out = target_xy.copy()
            out[0] = start_xy[:2]
            if n > 1:
                out[-1] = end_xy[:2]
            return out, {"success": True, "iterations": 0, "return_status": "trivial"}

        data = self._get_or_build_solver(n, dt)
        z0 = self._initial_guess(init_xy, dt)
        p_val = np.concatenate([target_xy.reshape(-1), start_xy[:2], end_xy[:2]])

        sol = data.solver(x0=z0, p=p_val, lbg=data.lbg, ubg=data.ubg,
                          lbx=data.lbx, ubx=data.ubx)
        stats = data.solver.stats()
        success = bool(stats.get("success", False))
        z = np.array(sol["x"].full()).flatten()
        out = z[: 2 * n].reshape(n, 2)

        fallback = "none"
        if not success:
            # A non-converged run still returns its LAST ITERATE, which after
            # thousands of iterations is normally far closer to feasible than the raw
            # input. Discarding it and returning the unprojected trajectory (the
            # original behaviour) hands back the MOST infeasible answer available, and
            # because `max` is a worst-case statistic a handful of such fallbacks
            # single-handedly set the reported max acceleration for a whole split.
            #
            # The iterate is not guaranteed better though -- a restoration failure can
            # leave a wild point -- so take it only when it actually violates the
            # bounds less. Endpoints are pinned on both candidates first, so the
            # comparison is made on what would really be returned.
            candidate = out.copy()  # `out` still holds IPOPT's last iterate here
            candidate[0] = start_xy[:2]
            candidate[-1] = end_xy[:2]
            raw = target_xy.copy()
            raw[0] = start_xy[:2]
            raw[-1] = end_xy[:2]
            if self._bound_excess(candidate, dt) <= self._bound_excess(raw, dt):
                out, fallback = candidate, "last_iterate"
            else:
                out, fallback = raw, "unprojected"

        return out, {
            "success": success,
            "iterations": int(stats.get("iter_count", 0)),
            "return_status": str(stats.get("return_status", "unknown")),
            "fallback": fallback,
        }

    def _bound_excess(self, xy: np.ndarray, dt: float) -> float:
        """Total amount by which a trajectory exceeds the speed/accel/yaw bounds.

        Same central-difference convention the solver constrains and the evaluation
        reports, so "less violating" here means less violating in the reported table
        too. Zero means fully feasible.

        Args:
            xy: Candidate 2D trajectory positions of shape ``[n, 2]``.
            dt: Timestep duration in seconds.

        Returns:
            Non-negative sum of bound violations across active constraints.
        """
        n = xy.shape[0]
        if n < 3:
            return 0.0
        vel = np.zeros_like(xy)
        vel[0] = (xy[1] - xy[0]) / dt
        vel[-1] = (xy[-1] - xy[-2]) / dt
        vel[1:-1] = (xy[2:] - xy[:-2]) / (2.0 * dt)
        speed = np.linalg.norm(vel, axis=1)
        heading = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))

        def derivative(u: np.ndarray) -> np.ndarray:
            """Compute central/one-sided finite time derivative of a 1D array.

            Args:
                u: 1D signal array of length ``n``.

            Returns:
                Finite-difference derivative array of length ``n``.
            """
            out = np.zeros(n)
            out[0] = (u[1] - u[0]) / dt
            out[-1] = (u[-1] - u[-2]) / dt
            out[1:-1] = (u[2:] - u[:-2]) / (2.0 * dt)
            return out

        accel = np.abs(derivative(speed))
        yaw = np.abs(derivative(heading))
        # Heading is meaningless where the vehicle is essentially stopped.
        moving = speed > max(self.v_min, 1e-2)
        excess = max(0.0, float(speed.max()) - self.v_max)
        excess += max(0.0, float(accel.max()) - self.a_max)
        if moving.any():
            excess += max(0.0, float(yaw[moving].max()) - self.omega_max)
        if self.one_step_bounds != "none" and n >= 2:
            # Measure the SAME set the solver was asked to enforce. Without this, a
            # last iterate that is central-feasible but one-step-wild would be judged
            # the better fallback candidate purely because central excess is blind to
            # it -- see plan section 4, the _bound_excess row.
            one_step_omega = np.abs(np.diff(heading)) / dt
            moving_pairs = moving[1:] & moving[:-1]
            if moving_pairs.any():
                excess += max(
                    0.0, float(one_step_omega[moving_pairs].max()) - self.one_step_yaw_max
                )
            if self.one_step_bounds == "yaw_accel":
                one_step_accel = np.abs(np.diff(speed)) / dt
                excess += max(0.0, float(one_step_accel.max()) - self.a_max)
        return excess

    def _initial_guess(self, init_xy: np.ndarray, dt: float) -> np.ndarray:
        """Derive (theta, v) from the initial positions the same way the metric does.

        The guess therefore satisfies the coupling equalities exactly and violates
        only the inequality bounds, which is the easiest starting point to give an
        interior-point method.

        Args:
            init_xy: Initial 2D positions of shape ``[n, 2]``.
            dt: Timestep duration in seconds.

        Returns:
            Flat lifted decision vector ``[pos_flat, unwrapped_heading, speed]`` of length ``4 * n``.
        """
        n = init_xy.shape[0]
        vel = np.zeros((n, 2), dtype=float)
        vel[0] = (init_xy[1] - init_xy[0]) / dt
        vel[-1] = (init_xy[-1] - init_xy[-2]) / dt
        if n > 2:
            vel[1:-1] = (init_xy[2:] - init_xy[:-2]) / (2.0 * dt)
        speed = np.linalg.norm(vel, axis=1)
        heading = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
        return np.concatenate([init_xy.reshape(-1), heading, speed])

    # ------------------------------------------------------------------
    # Solver construction
    # ------------------------------------------------------------------

    def _get_or_build_solver(self, n: int, dt: float) -> _UnicycleSolverData:
        """Retrieve a compiled solver from the LRU cache or build and cache a new one.

        Args:
            n: Trajectory length in timesteps.
            dt: Timestep duration in seconds.

        Returns:
            Cached or newly compiled ``_UnicycleSolverData`` bundle.
        """
        # The per-channel weights are the values that actually enter the compiled
        # objective, so they are the ones that must key the cache. `control_effort_weight`
        # is kept in the key too: it is a distinct construction input, and dropping it
        # would let two projectors with different shared defaults but identical resolved
        # channels collide in a way that is hard to reason about later.
        key = (
            n, round(dt, 8), self.objective, self.control_effort_weight,
            self.control_effort_weight_accel, self.control_effort_weight_yaw,
            self.one_step_bounds, self.one_step_yaw_max,
        )
        cached = self._solver_cache.get(key)
        if cached is not None:
            self._solver_cache.move_to_end(key)
            return cached
        data = self._build_solver(n, dt)
        self._solver_cache[key] = data
        while len(self._solver_cache) > self.solver_cache_size:
            # Evicting costs a recompile if that length recurs (0.3 s at N=100, 1.5 s
            # at N=1000, against solves of 1.3 s and 12.8 s), which is a far better
            # trade than an unbounded cache that kills the process outright.
            self._solver_cache.popitem(last=False)
        return data

    def _build_solver(self, n: int, dt: float) -> _UnicycleSolverData:
        """Assemble and compile the CasADi/IPOPT NLP for a fixed trajectory length.

        Args:
            n: Trajectory length in timesteps.
            dt: Timestep duration in seconds.

        Returns:
            Compiled ``_UnicycleSolverData`` holding the solver and variable/constraint bounds.
        """
        import casadi as ca

        z = ca.MX.sym("z", 4 * n)
        par = ca.MX.sym("p", 2 * n + 4)

        pos = z[0 : 2 * n]
        th = z[2 * n : 3 * n]
        v = z[3 * n : 4 * n]
        target = par[0 : 2 * n]
        start_xy = par[2 * n : 2 * n + 2]
        end_xy = par[2 * n + 2 : 2 * n + 4]

        def px(t: int) -> Any:
            """Return the symbolic x-position variable at timestep ``t``.

            Args:
                t: Timestep index in ``[0, n - 1]``.

            Returns:
                Scalar CasADi MX symbol for ``x[t]``.
            """
            return pos[2 * t]

        def py(t: int) -> Any:
            """Return the symbolic y-position variable at timestep ``t``.

            Args:
                t: Timestep index in ``[0, n - 1]``.

            Returns:
                Scalar CasADi MX symbol for ``y[t]``.
            """
            return pos[2 * t + 1]

        if self.objective == "jerk":
            # Minimum jerk: sum of squared THIRD differences of position, under the
            # identical constraint set. The result is smooth and feasible by
            # construction, which makes it a starting point for a second solve rather
            # than an answer in itself -- it ignores the cascade output entirely.
            #
            # The target parameter is still declared (the solver signature is shared)
            # but carries zero weight here; a tiny tracking term keeps the problem
            # strictly convex in the otherwise-unconstrained directions and stops the
            # solution drifting arbitrarily far from the initial guess.
            jerk = []
            for t in range(n - 3):
                jerk.append(px(t + 3) - 3.0 * px(t + 2) + 3.0 * px(t + 1) - px(t))
                jerk.append(py(t + 3) - 3.0 * py(t + 2) + 3.0 * py(t + 1) - py(t))
            obj = ca.sumsqr(ca.vertcat(*jerk)) if jerk else ca.MX(0.0)
            obj = obj + self.jerk_tracking_weight * ca.sumsqr(pos - target)
        else:
            obj = ca.sumsqr(pos - target)

        g: list = []
        lbg: list[float] = []
        ubg: list[float] = []

        # --- Coupling equalities, mirroring masked_first_derivative exactly. ---
        # Interior points use the central difference over their neighbours; the two
        # ends use one-sided differences. Any deviation here means the projector
        # optimises a different state than the evaluation recomputes.
        for t in range(n):
            if t == 0:
                span, i_next, i_prev = dt, 1, 0
            elif t == n - 1:
                span, i_next, i_prev = dt, n - 1, n - 2
            else:
                span, i_next, i_prev = 2.0 * dt, t + 1, t - 1
            g.append(px(i_next) - px(i_prev) - span * v[t] * ca.cos(th[t]))
            g.append(py(i_next) - py(i_prev) - span * v[t] * ca.sin(th[t]))
            lbg += [0.0, 0.0]
            ubg += [0.0, 0.0]

        # --- Hard endpoint equality on position. ---
        g += [px(0) - start_xy[0], py(0) - start_xy[1],
              px(n - 1) - end_xy[0], py(n - 1) - end_xy[1]]
        lbg += [0.0] * 4
        ubg += [0.0] * 4

        # --- Acceleration and yaw rate: LINEAR in the lifted variables. ---
        # Same difference convention as the coupling above, so the quantities bounded
        # here are exactly the ones compute_constraint_diagnostics reports.
        #
        # When one_step_bounds replaces a central row below with the one-step rows
        # (which are a strict superset -- the central rate at an interior point is
        # the mean of its two flanking one-step rates, and the mean of two numbers
        # each in [-w, w] is in [-w, w]), the corresponding `g.append` here is
        # skipped. `accel_terms`/`omega_terms` are still built UNCONDITIONALLY: the
        # control-effort objective below consumes them, and control_effort_weight
        # must stay numerically identical regardless of this flag.
        skip_central_omega = self.one_step_bounds in ("yaw", "yaw_accel")
        skip_central_accel = self.one_step_bounds == "yaw_accel"
        accel_terms: list = []
        omega_terms: list = []
        for t in range(n):
            if t == 0:
                span, i_next, i_prev = dt, 1, 0
            elif t == n - 1:
                span, i_next, i_prev = dt, n - 1, n - 2
            else:
                span, i_next, i_prev = 2.0 * dt, t + 1, t - 1
            accel = (v[i_next] - v[i_prev]) / span
            omega = (th[i_next] - th[i_prev]) / span
            accel_terms.append(accel)
            omega_terms.append(omega)
            if not skip_central_accel:
                g.append(accel)
                lbg.append(-self.a_max)
                ubg.append(self.a_max)
            if not skip_central_omega:
                g.append(omega)
                lbg.append(-self.omega_max)
                ubg.append(self.omega_max)

        # --- One-step bound: closes the central stencil's exact null space. ---
        # Adding (-1)^t * c to every heading (or speed) leaves EVERY central
        # difference above unchanged for any c -- the alternating mode lies exactly
        # in the null space of a central-difference operator, so the rows above
        # exert zero control over its amplitude, at any amplitude (plan section 9.1).
        # This loop bounds every adjacent pair directly, which no central stencil
        # can be made to do.
        if self.one_step_bounds != "none" and n >= 2:
            for t in range(1, n):
                omega_step = (th[t] - th[t - 1]) / dt
                g.append(omega_step)
                lbg.append(-self.one_step_yaw_max)
                ubg.append(self.one_step_yaw_max)
                if self.one_step_bounds == "yaw_accel":
                    accel_step = (v[t] - v[t - 1]) / dt
                    g.append(accel_step)
                    lbg.append(-self.a_max)
                    ubg.append(self.a_max)

        # --- Optional control-effort regularisation. ---
        # The bounds above only stop `a` and `omega` leaving the feasible box; nothing
        # in the pure-tracking objective discourages high-frequency content INSIDE it.
        # That is why a warm-started solve can sit exactly at the acceleration bound
        # and still carry ~45x the ground-truth VT-Micro CO2 rate, while a
        # prior-started solve at the same bound carries ~2.5x: the max statistic is
        # identical and the profile energy is not.
        #
        # Each term is divided by its own bound so both are dimensionless and O(1) at
        # the constraint boundary, letting the weights trade against tracking.
        #
        # SEPARATE weights per channel (2026-08-06). A single shared weight cannot sit
        # where both channels want it: measured against ground truth on val, a shared
        # w=1 leaves acceleration still too rough (mean |a| 0.925 vs GT 0.704) while
        # already over-smoothing yaw (mean |omega| 0.169 vs GT 0.212, and only 8.8% of
        # steps above omega_max/2 vs GT's 9.5%). The acceleration crossing sits between
        # w=1 and w=5, the yaw crossing between w=0 and w=0.5, so one scalar is
        # structurally unable to match both.
        if accel_terms and self.control_effort_weight_accel > 0.0:
            obj = obj + self.control_effort_weight_accel * ca.sumsqr(
                ca.vertcat(*accel_terms) / self.a_max
            )
        if omega_terms and self.control_effort_weight_yaw > 0.0:
            obj = obj + self.control_effort_weight_yaw * ca.sumsqr(
                ca.vertcat(*omega_terms) / self.omega_max
            )

        # --- Simple variable bounds: speed only; positions and heading are free. ---
        big = 1e9
        lbx = [-big] * (2 * n) + [-big] * n + [self.v_min] * n
        ubx = [big] * (2 * n) + [big] * n + [self.v_max] * n

        nlp = {"x": z, "f": obj, "g": ca.vertcat(*g), "p": par}
        opts = {
            "ipopt.max_iter": self.ipopt_max_iter,
            "ipopt.print_level": self.ipopt_print_level,
            "ipopt.tol": self.ipopt_tol,
            "ipopt.sb": "yes",
            "print_time": 0,
        }
        solver = ca.nlpsol("unicycle_proj", "ipopt", nlp, opts)
        return _UnicycleSolverData(solver=solver, lbg=lbg, ubg=ubg, lbx=lbx, ubx=ubx)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _diagnostics(
        self,
        projected_state: torch.Tensor,
        mask: torch.Tensor,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        runtime: float,
        per_sample: list[dict],
    ) -> dict:
        """Aggregate batch endpoint errors, runtime, and solver status counts.

        Args:
            projected_state: Projected 4D trajectory tensor ``[batch, steps, 4]``.
            mask: Boolean validity mask ``[batch, steps]``.
            start_state: Entry boundary states ``[batch, >=2]``.
            end_state: Exit boundary states ``[batch, >=2]``.
            runtime: Total wall-clock projection runtime in seconds.
            per_sample: List of per-sequence IPOPT solve stat dictionaries.

        Returns:
            Summary diagnostics dictionary for the projected batch.
        """
        batch = projected_state.shape[0]
        idx = torch.arange(batch, device=projected_state.device)
        last = mask.long().sum(dim=1).clamp_min(1) - 1
        start_err = torch.linalg.norm(
            projected_state[idx, 0, :2] - start_state[:, :2].to(projected_state.device), dim=-1
        ).mean()
        end_err = torch.linalg.norm(
            projected_state[idx, last, :2] - end_state[:, :2].to(projected_state.device), dim=-1
        ).mean()
        solved = [s for s in per_sample if s.get("return_status") != "empty_mask"]
        n_total = max(len(solved), 1)
        n_success = sum(1 for s in solved if s.get("success"))
        return {
            "method": self.method_name,
            "projection_runtime_sec": runtime,
            "start_endpoint_error": float(start_err.detach().cpu()),
            "end_endpoint_error": float(end_err.detach().cpu()),
            "iterations": float(sum(s.get("iterations", 0) for s in solved)),
            "n_samples_success": float(n_success),
            "n_samples_total": float(len(solved)),
            "solver_success_rate": n_success / n_total,
            # What non-converged sequences actually returned. `max` over a split is a
            # worst-case statistic that a few fallbacks can dominate, so a reader needs
            # to know how many there were and which branch they took.
            "n_fallback_last_iterate": float(
                sum(1 for s in solved if s.get("fallback") == "last_iterate")
            ),
            "n_fallback_unprojected": float(
                sum(1 for s in solved if s.get("fallback") == "unprojected")
            ),
            "success": n_success == len(solved),
        }
