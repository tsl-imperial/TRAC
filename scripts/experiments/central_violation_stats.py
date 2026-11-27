# TRAC: Central-difference bound-violation statistics on TEST, for the constraints table.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Central-difference bound-violation statistics on TEST, for the constraints table.

WHY THIS EXISTS. `physics_metrics.inequality_constraint` cannot serve as the table's
violation column. `inequality_constraint_loss` uses the TRAINING stencil -- a forward
difference for acceleration and a one-step wrapped increment for omega -- and the
projection deliberately does not bound those quantities. It bounds the CENTRAL
difference. So the shipped column measures a quantity the projected rows were never
asked to satisfy, and reads as a violation that is not there.

This computes the central-stencil analogue instead, under exactly the `central_k2`
conventions of `per_step_control_quantiles.py`, from which every model-construction and
data path here is IMPORTED rather than reimplemented. There is one definition of "how to
build row X" and the two artifacts cannot drift apart.

TWO STATISTICS.

1. `violation_penalty`. The central-stencil analogue of `inequality_constraint_loss`:
   same relu-squared form, same speed / accel / omega terms, same masked-mean
   normalisation over the boundary-excluded mask. Only the derivative stencil and the
   omega validity gate change. `test_central_violation_penalty.py` asserts that feeding
   this function the ONE-STEP stencil reproduces `inequality_constraint_loss` bit-exactly
   on random batches, which is what pins the form down.

2. `exceedance`. Fraction of included steps over each enforced bound, at relative
   tolerances of 0, 0.1% and 1% of the bound.

   THE TOLERANCES ARE THE POINT. A projected solution rails ON its constraint, so the
   raw `> bound` fraction is railing-degenerate: it counts steps that miss by 1e-4 the
   same as steps that miss by 40. The projected rows sit at p99 = 5.0013 with roughly a
   quarter of their steps epsilon-crossing, which prints as a large violation rate for a
   solution that is feasible to solver tolerance. The toleranced variants let the paper
   disclose a threshold with the data in hand rather than picking one blind. Whichever is
   chosen must be stated in the caption.

TAIL DOMINATION, and why the penalty is decomposed. A mean of squares is set by its
tail. Ground truth itself reaches 38.92 rad/s of yaw rate at the 0.05 gate -- residual
heading noise from differenced drone tracking, documented in `_central_yaw_rate` -- and a
single such step contributes relu(38.92 - 0.785)^2 = 1454 to a mean over ~1.5e6 steps.
So every row reports its penalty split by channel, plus the share of each channel's total
carried by its single worst step and by its worst 0.1% of steps. A row whose penalty is
90% one step is not describing the same phenomenon as a row whose penalty is spread, and
the table must not present them as one number without that context.

COST. This re-runs the split for all 25 rows, and the six projected rows each re-solve
the CasADi NLP over 3214 sequences. It is an OPERATOR run: one projector is alive at a
time (the 2026-08-06 OOM), and projections go on GPU 1, serially.

RESUME. Every row writes rows/<key>.json as it finishes and is skipped on re-invocation,
so a crash costs one row. `--assemble-only` rebuilds the deliverable from whatever exists.

Usage:
    python scripts/experiments/central_violation_stats.py                  # all rows
    python scripts/experiments/central_violation_stats.py --rows ground_truth kalman
    python scripts/experiments/central_violation_stats.py --limit-batches 2   # smoke
    python scripts/experiments/central_violation_stats.py --assemble-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Single source of truth for the row set, the bounds, the conventions and every model
# construction path. Importing rather than copying is deliberate: these two artifacts
# describe the same population under the same stencil and must not be able to disagree.
import per_step_control_quantiles as q  # noqa: E402

OUT = WS / "artifacts" / "analysis" / "central_violation"
ROWDIR = OUT / "rows"
SPLIT = q.SPLIT
SEEDS = q.SEEDS
A_BOUND = q.A_BOUND
W_BOUND = q.W_BOUND
K_BOUNDARY_EXCLUSION = q.K_BOUNDARY_EXCLUSION
YAW_EPS = q.YAW_EPS

# `inequality_constraint_loss` defaults, carried over unchanged.
V_MIN = 0.0
V_MAX = 30.0

# Relative tolerances on each bound. 0 is the raw fraction; the others admit steps that
# exceed by up to 0.1% and 1% of the bound, i.e. 5.005 and 5.05 m/s^2.
TOLERANCES = (0.0, 0.001, 0.01)

# Share of a channel's total penalty carried by its worst steps, as a tail-domination
# diagnostic. See the module docstring.
TAIL_FRACTIONS = (0.001,)


# ---------------------------------------------------------------------------
# The statistics
# ---------------------------------------------------------------------------

def violation_terms(
    state: torch.Tensor,
    accel_abs: torch.Tensor,
    yaw_abs: torch.Tensor,
    yaw_valid: torch.Tensor,
    trim: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-step relu-squared penalties for the three bounded channels.

    Returns ``(speed, accel, omega)``, each ``[B, T]`` and already zeroed outside its own
    validity gate, but NOT yet reduced under ``trim``. Splitting reduction from the
    per-step form is what lets the caller pool a masked mean across the whole split
    instead of averaging per-batch means.

    The omega term is gated by ``yaw_valid`` exactly as ``inequality_constraint_loss`` gates
    its own by ``moving_pairs``: an excluded step contributes 0 to the numerator while
    still counting in the denominator, so the two normalisations agree.

    Args:
        state: Derived 4D state tensor ``[B, T, 4]`` with speed in channel 3.
        accel_abs: Absolute acceleration tensor ``[B, T]`` in m/s^2.
        yaw_abs: Absolute yaw-rate tensor ``[B, T]`` in rad/s.
        yaw_valid: Boolean validity mask ``[B, T]`` for yaw-rate steps.
        trim: Boolean boundary-exclusion mask ``[B, T]`` selecting included steps.

    Returns:
        Tuple ``(speed, accel, omega)`` of masked per-step squared violation tensors ``[B, T]``.
    """
    v = state[..., 3]
    speed = torch.relu(V_MIN - v).square() + torch.relu(v - V_MAX).square()
    accel = torch.relu(accel_abs - A_BOUND).square()
    omega = torch.relu(yaw_abs - W_BOUND).square() * yaw_valid.to(dtype=state.dtype)
    trim_f = trim.to(dtype=state.dtype)
    return speed * trim_f, accel * trim_f, omega * trim_f


def _onestep_state_controls(
    state: torch.Tensor,
    mask: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the literal ``inequality_constraint_loss`` one-step stencil controls.

    Only used by the equivalence test. Kept here rather than in the test so the thing
    under test and its reference live side by side.

    Args:
        state: Derived 4D state tensor ``[B, T, 4]`` with heading in channel 2 and speed in 3.
        mask: Boolean validity mask ``[B, T]``.
        dt: Timestep duration in seconds.

    Returns:
        Tuple ``(accel_abs, omega_abs, moving)`` of absolute acceleration, absolute yaw rate,
        and moving-pair boolean mask, each of shape ``[B, T]``.
    """
    from trac.utils import wrap_to_pi_torch

    v, theta = state[..., 3], state[..., 2]
    accel = torch.zeros_like(v)
    accel[:, 1:] = (v[:, 1:] - v[:, :-1]) / dt
    omega = torch.zeros_like(v)
    omega[:, 1:] = wrap_to_pi_torch(theta[:, 1:] - theta[:, :-1]) / dt
    moving = torch.zeros_like(mask, dtype=torch.bool)
    moving[:, 1:] = ((v[:, 1:].abs() > 1e-6) & (v[:, :-1].abs() > 1e-6))
    return accel.abs(), omega.abs(), moving


class Acc:
    """Split-level accumulator.

    Sums and step counts are carried, never per-batch means, so the reported figure is
    a masked mean over EVERY included step of the split. `physics_metrics` divides its
    accumulator by n_batches instead, which is neither a mean nor a max over the split;
    `mean_of_batch_means` is recorded alongside purely so a reader comparing against
    that column knows which convention each number uses.
    """

    def __init__(self) -> None:
        """Initialise empty split-level accumulators for penalties and exceedances."""
        self.sums = {"speed": 0.0, "accel": 0.0, "omega": 0.0}
        self.n_included = 0
        self.n_seq = 0
        self.n_amb = 0
        self.batch_means = []
        # Per-step penalty values above zero, per channel, for the tail diagnostic.
        # Only nonzero entries are kept: a violation-free row stores nothing.
        self.nz = {"speed": [], "accel": [], "omega": []}
        # Included-step control magnitudes, for the toleranced exceedance fractions.
        self.a_vals = []
        self.w_vals = []

    def add(
        self,
        terms: dict[str, torch.Tensor],
        trim: torch.Tensor,
        a_incl: torch.Tensor,
        w_incl: torch.Tensor,
        n_amb: int,
        bsz: int,
    ) -> None:
        """Accumulate one batch of violation terms and included control magnitudes.

        Args:
            terms: Mapping from channel name to per-step penalty tensor ``[B, T]``.
            trim: Boolean mask ``[B, T]`` of included interior steps.
            a_incl: 1D tensor of included absolute acceleration magnitudes.
            w_incl: 1D tensor of included absolute yaw-rate magnitudes.
            n_amb: Count of ambiguous yaw-unwrap steps in this batch.
            bsz: Number of sequences in this batch.
        """
        n = int(trim.sum().item())
        total = 0.0
        for key, t in terms.items():
            s = float(t.sum().item())
            self.sums[key] += s
            total += s
            vals = t[t > 0]
            if vals.numel():
                self.nz[key].append(vals.detach().cpu().numpy().astype(np.float64))
        self.n_included += n
        self.n_seq += bsz
        self.n_amb += n_amb
        if n:
            self.batch_means.append(total / n)
        self.a_vals.append(a_incl.detach().cpu().numpy().astype(np.float32))
        self.w_vals.append(w_incl.detach().cpu().numpy().astype(np.float32))

    # -- reporting -------------------------------------------------------

    def _tail(self, key: str) -> dict[str, Any]:
        """Measure how concentrated a channel's penalty is in its worst steps.

        Args:
            key: Channel key (``"speed"``, ``"accel"``, or ``"omega"``).

        Returns:
            Dictionary with violating step count, maximum step penalty, and worst-step
            and tail-fraction shares of the channel total.
        """
        if not self.nz[key]:
            return {"n_violating_steps": 0}
        v = np.concatenate(self.nz[key])
        tot = float(v.sum())
        out = {"n_violating_steps": int(v.size),
               "max_step_penalty": float(v.max()),
               "share_of_channel_from_worst_step": (float(v.max()) / tot) if tot else 0.0}
        order = np.sort(v)[::-1]
        for f in TAIL_FRACTIONS:
            k = max(1, int(round(f * self.n_included))) if self.n_included else 1
            k = min(k, order.size)
            out[f"share_of_channel_from_worst_{f:g}_of_steps"] = (
                float(order[:k].sum()) / tot) if tot else 0.0
        return out

    def _exceedance(self, vals: Sequence[np.ndarray], bound: float) -> dict[str, Any]:
        """Compute p99, max, and toleranced bound-exceedance rates over pooled samples.

        Args:
            vals: Sequence of 1D numpy arrays of control magnitudes collected across batches.
            bound: Nominal upper bound for the control channel.

        Returns:
            Dictionary containing step count, bound, p99, max, and per-tolerance exceedances.
        """
        v = np.concatenate(vals) if vals else np.zeros(0, np.float32)
        v = v[np.isfinite(v)].astype(np.float64)
        rec = {"n_steps": int(v.size), "bound": float(bound)}
        if v.size == 0:
            return rec
        rec["p99"] = float(np.percentile(v, 99.0))
        rec["max"] = float(v.max())
        rec["by_tolerance"] = {}
        for tol in TOLERANCES:
            thr = bound * (1.0 + tol)
            n = int((v > thr).sum())
            rec["by_tolerance"][f"{tol:g}"] = {
                "relative_tolerance": tol, "threshold": float(thr),
                "n_exceeding": n, "frac_exceeding": n / v.size,
            }
        return rec

    def result(self, key: str, meta: dict[str, Any]) -> dict[str, Any]:
        """Finalise accumulated statistics into a serialisable row payload.

        Args:
            key: Row identifier key (e.g. ``"ground_truth"`` or ``"method|seed0"``).
            meta: Additional metadata fields merged into the top-level result dictionary.

        Returns:
            Complete row summary dictionary with penalty, tail concentration, and exceedances.
        """
        denom = max(self.n_included, 1)
        per_channel = {k: v / denom for k, v in self.sums.items()}
        return {
            "key": key,
            "n_sequences": self.n_seq,
            "n_included_steps": self.n_included,
            "n_ambiguous_yaw_unwrap_steps": self.n_amb,
            **meta,
            "violation_penalty": {
                "total": sum(per_channel.values()),
                "by_channel": per_channel,
                "mean_of_batch_means": (float(np.mean(self.batch_means))
                                        if self.batch_means else 0.0),
                "tail_concentration": {k: self._tail(k) for k in self.sums},
            },
            "exceedance": {
                "accel_mps2": self._exceedance(self.a_vals, A_BOUND),
                "yaw_rate_radps": self._exceedance(self.w_vals, W_BOUND),
            },
        }


def batch_stats(
    xy: torch.Tensor,
    mask: torch.Tensor,
    dt: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute central-stencil per-step violation terms and included control magnitudes for one batch.

    Args:
        xy: Predicted or ground-truth position tensor ``[B, T, 2]``.
        mask: Boolean validity mask ``[B, T]``.
        dt: Timestep duration in seconds.

    Returns:
        Tuple ``(terms, trim, a_incl, w_incl, n_amb)`` with channel penalty dict, boundary-excluded
        mask, included absolute accelerations, included absolute yaw rates, and ambiguous unwrap count.
    """
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.losses.physics_regularization import boundary_exclusion_mask

    state = derive_4d_state_from_positions(xy, mask=mask, dt=dt)
    a_abs, w_abs, w_valid, n_amb = q._controls_central(xy, mask, dt)
    trim = boundary_exclusion_mask(mask, k_boundary_exclusion=K_BOUNDARY_EXCLUSION)
    speed, accel, omega = violation_terms(state, a_abs, w_abs, w_valid, trim)
    terms = {"speed": speed, "accel": accel, "omega": omega}
    # Selection matches `central_k2` exactly: |a| over the trimmed mask, |omega| over
    # the trimmed mask intersected with yaw validity.
    return terms, trim, a_abs[trim], w_abs[w_valid & trim], n_amb


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------

# Smoke runs write somewhere else entirely. A truncated row is indistinguishable from a
# real one once on disk, and the resume logic skips any row that exists, so sharing a
# directory would let a 2-batch row silently become part of a shipped artifact.
_rowdir = ROWDIR


def set_smoke_mode() -> None:
    """Redirect per-row JSON output to the isolated ``rows_smoke`` directory."""
    global _rowdir
    _rowdir = OUT / "rows_smoke"


def rowpath(key: str) -> Path:
    """Return the JSON file path for a given row key in the active row directory.

    Args:
        key: Row identifier key.

    Returns:
        Path to ``<rowdir>/<key>.json``.
    """
    return _rowdir / f"{key}.json"


def write_row(key: str, payload: dict[str, Any]) -> None:
    """Write a row result payload to disk and print a one-line progress summary.

    Args:
        key: Row identifier key.
        payload: Serialisable row statistics dictionary.
    """
    _rowdir.mkdir(parents=True, exist_ok=True)
    rowpath(key).write_text(json.dumps(payload, indent=2))
    p = payload["violation_penalty"]
    ex = payload["exceedance"]
    print("  -> %-52s penalty %11.5f  |a|>bound %6.2f%% (%6.2f%% @1%%)  "
          "|w|>bound %6.2f%% (%6.2f%% @1%%)" % (
              key, p["total"],
              100 * ex["accel_mps2"]["by_tolerance"]["0"]["frac_exceeding"],
              100 * ex["accel_mps2"]["by_tolerance"]["0.01"]["frac_exceeding"],
              100 * ex["yaw_rate_radps"]["by_tolerance"]["0"]["frac_exceeding"],
              100 * ex["yaw_rate_radps"]["by_tolerance"]["0.01"]["frac_exceeding"]),
          flush=True)


def pass_simple(
    key: str,
    loader: Any,
    dev: torch.device,
    forward: Callable[[dict[str, Any]], torch.Tensor] | None,
    meta: dict[str, Any],
    limit: int | None = None,
) -> None:
    """Run a single evaluation pass over ``loader`` for ground truth or a non-projected model.

    Args:
        key: Row identifier key.
        loader: Test-split DataLoader.
        dev: PyTorch device for batch tensors and inference.
        forward: Callable mapping a batch dict to predicted positions ``[B, T, 2]``, or ``None``
            to evaluate ground-truth positions directly.
        meta: Row metadata dictionary passed to ``Acc.result``.
        limit: Optional maximum number of batches to evaluate (smoke mode).
    """
    acc = Acc()
    with torch.no_grad():
        for bi, b in enumerate(loader):
            if limit is not None and bi >= limit:
                break
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            mask = b["ego_mask"]
            dt = float(b["dt"].mean().item())
            xy = b["ego_positions_xy"] if forward is None else forward(b)
            terms, trim, a_i, w_i, n_amb = batch_stats(xy, mask, dt)
            acc.add(terms, trim, a_i, w_i, n_amb, int(mask.shape[0]))
            if bi % 25 == 0:
                print(f"    batch {bi}", flush=True)
    write_row(key, acc.result(key, meta))


def pass_cascade_and_projections(
    seed: int,
    loader: Any,
    dev: torch.device,
    todo: set[str],
    limit: int | None = None,
    check_ade: bool = True,
) -> None:
    """Run the cascade forward once, then evaluate each requested projection variant serially.

    Structurally identical to ``per_step_control_quantiles.pass_cascade_and_projections``,
    including the endpoint-anchored cold start: ``build_prior_cold_start_xy``, NOT the raw
    prior, which is a different x0 and therefore potentially a different local optimum.

    Args:
        seed: Random seed index for the cascade checkpoint.
        loader: Test-split DataLoader.
        dev: PyTorch device for inference.
        todo: Set of row keys still to compute for this run.
        limit: Optional maximum number of batches to process (smoke mode).
        check_ade: Whether to compute projected-output ADE against ground truth as a sanity check.
    """
    import evaluate as ev
    import aggregate_stagewise as ag
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.optim.unicycle_projector import (
        CasADiUnicycleProjector,
        build_prior_cold_start_xy,
    )

    stages = {s.key: s for s in (ag.PROJECTED_COLD_STAGE, ag.PROJECTED_COLD_CE_STAGE)}
    model, cfg = q.build_cascade(seed, ag.PROJECTED_COLD_CE_STAGE, dev)
    print(f"  [cascade] {cfg['checkpoint_path']}", flush=True)

    casc_key = f"{q.CASCADE}|seed{seed}"
    want_casc = casc_key in todo
    acc = Acc()
    cache = []
    with torch.no_grad():
        for bi, b in enumerate(loader):
            if limit is not None and bi >= limit:
                break
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            mask, prior = b["ego_mask"], b["ego_prior_xy"]
            dt = float(b["dt"].mean().item())
            pred = ev._forward_batch(model, b, cfg["model_name"])
            if want_casc:
                terms, trim, a_i, w_i, n_amb = batch_stats(pred, mask, dt)
                acc.add(terms, trim, a_i, w_i, n_amb, int(mask.shape[0]))
            cache.append((pred.cpu(), prior.cpu(), mask.cpu(), dt,
                          b["ego_positions_xy"].cpu() if check_ade else None))
            if bi % 25 == 0:
                print(f"    batch {bi}", flush=True)
    if want_casc:
        write_row(casc_key, acc.result(
            casc_key, {"method": q.CASCADE, "seed": seed,
                       "checkpoint": cfg["checkpoint_path"]}))

    for name in q.PROJECTED:
        key = f"{name}|seed{seed}"
        if key not in todo:
            continue
        stage = stages[name]
        pcfg = ag.build_seed_eval_config(
            WS / f"artifacts/train/{q.CASCADE}/seed_{seed}", stage, SPLIT)
        print(f"  [{key}] weights a={stage.control_effort_weight_accel} "
              f"w={stage.control_effort_weight_yaw} init={stage.projection_init} "
              f"target={stage.projection_target}", flush=True)
        proj = CasADiUnicycleProjector(
            control_effort_weight=ev._projection_control_effort_weight(pcfg),
            control_effort_weight_accel=ev._projection_channel_effort_weight(pcfg, "accel"),
            control_effort_weight_yaw=ev._projection_channel_effort_weight(pcfg, "yaw"),
            one_step_bounds=ev._projection_one_step_bounds(pcfg),
        )
        pacc = Acc()
        # End-to-end guard: ADE of the PROJECTED output against ground truth. If this
        # row reproduces the shipping evaluation it must equal that record's
        # metrics.ade_xy. Nothing else here can catch a wrong x0, target or weight --
        # a violation statistic has no independent value to be checked against.
        ade_sum, ade_n = 0.0, 0
        try:
            with torch.no_grad():
                for bi, (pred_c, prior_c, mask_c, dt, gt_c) in enumerate(cache):
                    pred, prior = pred_c.to(dev), prior_c.to(dev)
                    mask = mask_c.to(dev)
                    pre = derive_4d_state_from_positions(pred, mask=mask, dt=dt)
                    idx = torch.arange(pred.shape[0], device=dev)
                    last = mask.long().sum(dim=1).clamp_min(1) - 1
                    start, end = pre[idx, 0], pre[idx, last]
                    cold_xy = build_prior_cold_start_xy(prior, mask, start[:, :2], end[:, :2])
                    target = pre
                    if stage.projection_target == "prior":
                        target = derive_4d_state_from_positions(cold_xy, mask=mask, dt=dt)
                    init = None
                    if stage.projection_init == "prior":
                        init = derive_4d_state_from_positions(cold_xy, mask=mask, dt=dt)
                    r = proj.project(target, mask=mask, start_state=start, end_state=end,
                                     dt=dt, init_state=init)
                    proj_xy = r.projected_state[..., :2].to(dev)
                    terms, trim, a_i, w_i, n_amb = batch_stats(proj_xy, mask, dt)
                    pacc.add(terms, trim, a_i, w_i, n_amb, int(mask.shape[0]))
                    if check_ade and gt_c is not None:
                        d = ev._displacement_metrics(proj_xy, gt_c.to(dev), mask)
                        ade_sum += float(d["per_sample_ade_xy"].sum())
                        ade_n += int(d["per_sample_ade_xy"].numel())
                    if bi % 25 == 0:
                        print(f"    batch {bi}", flush=True)
        finally:
            proj.close()
        meta = {"method": name, "seed": seed, "checkpoint": pcfg["checkpoint_path"],
                "projection": pcfg.get("projection")}
        if check_ade and ade_n:
            meta["ade_xy_check"] = ade_sum / ade_n
            print(f"    ade_xy_check {meta['ade_xy_check']:.6f}", flush=True)
        write_row(key, pacc.result(key, meta))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def assemble() -> Path:
    """Assemble per-row violation statistics into the final JSON deliverable and print a table.

    Returns:
        Path to the written ``central_violation_stats_test.json`` file.
    """
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=WS).stdout.strip() or "unknown"
    porcelain = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, cwd=WS).stdout
    dirty_paths = sorted(line[3:] for line in porcelain.splitlines() if line[3:].strip())

    rows, missing = {}, []
    for key in q.all_keys():
        p = rowpath(key)
        if not p.exists():
            missing.append(key)
            continue
        payload = json.loads(p.read_text())
        method, _, seedpart = key.partition("|")
        entry = rows.setdefault(
            method, {"seeded": bool(seedpart), "per_seed": {}, "single": None})
        if seedpart:
            entry["per_seed"][seedpart.removeprefix("seed")] = payload
        else:
            entry["single"] = payload

    # Across-seed mean and population sd (ddof=0), matching run_baseline_suite.
    for entry in rows.values():
        if not entry["seeded"] or len(entry["per_seed"]) < 2:
            continue
        recs = list(entry["per_seed"].values())

        def spread(vals: Sequence[float]) -> dict[str, Any]:
            """Compute across-seed mean, population standard deviation, and per-seed list.

            Args:
                vals: Sequence of scalar metric values across seeds.

            Returns:
                Dictionary containing ``mean``, ``sd`` (ddof=0), and ``per_seed``.
            """
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=0)),
                    "per_seed": [float(v) for v in vals]}

        agg = {"violation_penalty": {
            "total": spread([r["violation_penalty"]["total"] for r in recs]),
            "by_channel": {
                c: spread([r["violation_penalty"]["by_channel"][c] for r in recs])
                for c in ("speed", "accel", "omega")}}}
        ex = {}
        for ch, bound in (("accel_mps2", A_BOUND), ("yaw_rate_radps", W_BOUND)):
            ex[ch] = {"by_tolerance": {
                f"{t:g}": spread([r["exceedance"][ch]["by_tolerance"][f"{t:g}"]
                                  ["frac_exceeding"] for r in recs])
                for t in TOLERANCES}}
            ex[ch]["p99"] = spread([r["exceedance"][ch]["p99"] for r in recs
                                    if "p99" in r["exceedance"][ch]])
        agg["exceedance"] = ex
        agg["n_included_steps"] = spread([r["n_included_steps"] for r in recs])
        entry["across_seeds"] = agg

    payload = {
        "schema": "central_violation_stats/1.0.0",
        "split": SPLIT,
        "generated_by": {
            "script": "scripts/experiments/central_violation_stats.py",
            "commit": sha,
            "working_tree": "dirty" if dirty_paths else "clean",
            "working_tree_dirty_paths": dirty_paths,
            "working_tree_note": (
                "Operator-owned working-tree noise that no part of this computation "
                "reads. The script, scripts/evaluate.py, the projector and every "
                "checkpoint are at the recorded commit."),
            "command": "python scripts/experiments/central_violation_stats.py",
        },
        "supersedes": {
            "field": "physics_metrics.inequality_constraint",
            "why": "that field uses inequality_constraint_loss, whose stencil is a "
                   "FORWARD difference for acceleration and a ONE-STEP wrapped "
                   "increment for omega. The projection bounds the CENTRAL difference "
                   "and does not bound the one-step quantity, so the shipped field "
                   "measures something the projected rows were never asked to satisfy. "
                   "Do not print it as the constraints table's violation column.",
        },
        "bounds": {"a_max_mps2": A_BOUND, "omega_max_radps": W_BOUND,
                   "v_min_mps": V_MIN, "v_max_mps": V_MAX,
                   "note": "the enforced projection bounds; omega_max is pi/4, printed "
                           "as 0.785 in the paper"},
        "conventions": {
            "stencil": "central_k2, identical to per_step_control_quantiles.py's "
                       "headline cut: derive_4d_state_from_positions on each method's "
                       "FINAL output positions, _central_derivative for |a|, "
                       "_central_yaw_rate for |omega| with the unwrap-ambiguity guard",
            "state": "each method's final output positions (post-projection for the "
                     "projected rows); ground_truth is the tracked positions through "
                     "the identical path",
            "dt": "per-batch mean of the batch dt tensor, as evaluate.py does",
            "boundary_exclusion": f"k={K_BOUNDARY_EXCLUSION}, applied as a selection "
                                  "mask AFTER differencing, never before, matching "
                                  "inequality_constraint_loss",
            "yaw_stationary_epsilon": YAW_EPS,
            "violation_penalty": (
                "central-stencil analogue of inequality_constraint_loss: "
                "relu(v_min - v)^2 + relu(v - v_max)^2 + relu(|a| - a_max)^2 + "
                "relu(|omega| - omega_max)^2 * yaw_valid, summed over included steps "
                "and divided by the number of included steps. Pooled over the WHOLE "
                "split, not a mean of per-batch means; mean_of_batch_means is recorded "
                "separately because physics_metrics uses a per-batch convention."),
            "exceedance_tolerances": (
                "fraction of included steps with |x| > bound * (1 + tol). tol=0 is "
                "railing-degenerate for the projected rows, which sit ON the bound: "
                "they cross it by ~1e-3 on roughly a quarter of steps. The paper must "
                "disclose whichever tolerance it quotes."),
            "tail_concentration": (
                "share of a channel's total penalty carried by its single worst step "
                "and by its worst 0.1% of steps. A mean of squares is tail-set: ground "
                "truth's own yaw tail reaches 38.92 rad/s at this gate (residual "
                "heading noise from differenced tracking, see _central_yaw_rate), and "
                "one such step contributes ~1454. Read the penalty WITH this field."),
            "pooling": "all included steps of all sequences pooled",
        },
        "rows": rows,
    }
    if missing:
        payload["missing_rows"] = missing
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "central_violation_stats_test.json"
    p.write_text(json.dumps(payload, indent=2))

    print("\n=== central-stencil violations, test split ===")
    print("%-46s %12s | %8s %8s %8s | %8s %8s %8s" % (
        "row", "penalty", "a>b", "a>1.001b", "a>1.01b", "w>b", "w>1.001b", "w>1.01b"))
    for method, entry in rows.items():
        srcs = ([("", entry["single"])] if entry["single"]
                else sorted(entry["per_seed"].items()))
        for tag, rec in srcs:
            ex = rec["exceedance"]
            label = method + (f" (seed {tag})" if tag else "")

            def f(ch: str, t: str) -> float:
                """Return exceedance percentage for a channel at a tolerance key.

                Args:
                    ch: Exceedance channel key (``"accel_mps2"`` or ``"yaw_rate_radps"``).
                    t: Relative tolerance key string.

                Returns:
                    Percentage of included steps exceeding the toleranced bound.
                """
                return 100 * ex[ch]["by_tolerance"][t]["frac_exceeding"]

            print("%-46s %12.5f | %7.2f%% %7.2f%% %7.2f%% | %7.2f%% %7.2f%% %7.2f%%" % (
                label, rec["violation_penalty"]["total"],
                f("accel_mps2", "0"), f("accel_mps2", "0.001"), f("accel_mps2", "0.01"),
                f("yaw_rate_radps", "0"), f("yaw_rate_radps", "0.001"),
                f("yaw_rate_radps", "0.01")))
    if missing:
        print("\nMISSING rows (not computed yet):", missing)
    print(f"\nwrote {p} ({p.stat().st_size // 1024} KB)")
    return p


def main() -> None:
    """Parse CLI arguments, compute requested central-violation rows, and assemble the JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--no-check-ade", action="store_true",
                    help="skip the projected rows' ADE-against-ground-truth guard. It "
                         "is on by default because it is the only check that catches a "
                         "wrong cold start or objective weight, and it costs nothing "
                         "next to the solve.")
    ap.add_argument("--limit-batches", type=int, default=None,
                    help="stop each row after N batches. SMOKE ONLY -- the resulting "
                         "rows are not the split and must not be assembled into a "
                         "shipped artifact.")
    args = ap.parse_args()

    if args.limit_batches is not None:
        set_smoke_mode()
        print(f"SMOKE MODE: {args.limit_batches} batches/row, writing to "
              f"{_rowdir.relative_to(WS)}. No deliverable is assembled.\n", flush=True)

    if args.assemble_only:
        assemble()
        return

    keys = q.all_keys()
    want = args.rows if args.rows else keys
    unknown = [k for k in want if k not in keys]
    if unknown:
        raise SystemExit(f"unknown row keys: {unknown}\nvalid: {keys}")
    todo = [k for k in want if args.force or not rowpath(k).exists()]
    print(f"rows to compute ({len(todo)}): {todo}\n", flush=True)

    if todo:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"device: {dev}", flush=True)
        loader = q.make_loader()
        import evaluate as ev

        if "ground_truth" in todo:
            print("[ground_truth]", flush=True)
            pass_simple("ground_truth", loader, dev, None,
                        {"method": "ground_truth", "seed": None}, args.limit_batches)

        for name in q.DETERMINISTIC:
            if name not in todo:
                continue
            print(f"[{name}]", flush=True)
            model, cfg = q.build_baseline(name, None, dev)
            pass_simple(name, loader, dev,
                        lambda b, m=model, c=cfg: ev._forward_batch(m, b, c["model_name"]),
                        {"method": name, "seed": None, "checkpoint": None},
                        args.limit_batches)
            del model

        for name in q.SEEDED_BASELINES:
            for seed in SEEDS:
                key = f"{name}|seed{seed}"
                if key not in todo:
                    continue
                print(f"[{key}]", flush=True)
                model, cfg = q.build_baseline(name, seed, dev)
                pass_simple(key, loader, dev,
                            lambda b, m=model, c=cfg: ev._forward_batch(
                                m, b, c["model_name"]),
                            {"method": name, "seed": seed,
                             "checkpoint": cfg["checkpoint_path"]}, args.limit_batches)
                del model

        for seed in SEEDS:
            ks = [f"{n}|seed{seed}" for n in (q.CASCADE,) + q.PROJECTED]
            if not any(k in todo for k in ks):
                continue
            print(f"[cascade seed {seed}]", flush=True)
            pass_cascade_and_projections(seed, loader, dev, set(todo), args.limit_batches,
                                         check_ade=not args.no_check_ade)

    if args.limit_batches is not None:
        print("\nSmoke run complete. Deliverable NOT assembled: these rows cover "
              f"{args.limit_batches} batches, not the split.")
        return
    assemble()


if __name__ == "__main__":
    main()
