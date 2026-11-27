# TRAC: Per-step implied-control distributions on TEST, for every method and ground truth.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Per-step implied-control distributions on TEST, for every method and ground truth.

WHY THIS EXISTS. The constraints table stopped being a table of scalar violation
residuals. Once both projected configurations are near-feasible, a scalar equality or
inequality residual is degenerate -- two rows that differ enormously in behaviour print
as two near-zero numbers. What actually separates them is the SHAPE of the implied
control distribution: the unregularised projection rails at the enforced bound
(bang-bang), the control-effort one tracks ground truth. So the table now reports
quartiles of per-step |a| and |omega| plus the fraction of steps over each bound.

CONVENTION, and the one real ambiguity in it. The request asked for the differencing
"the inequality metric does it" AND for "the stationary-heading gating at the evaluation
epsilon". Those two are different code paths in physics_regularization.py and cannot both
be honoured by one number:

  * `inequality_constraint_loss` uses a FORWARD difference for acceleration and a ONE-STEP
    wrapped increment for omega, gated at `stationary_heading_epsilon=1e-6` (a numerical
    floor, not a physical gate).
  * `compute_max_diagnostics_per_sequence` -- the path behind every `max_*` field
    evaluate.py publishes, and the path Figure 4 already uses -- uses CENTRAL differences
    via `_central_derivative` / `_central_yaw_rate`, gated at `stationary_epsilon=0.05`,
    the "evaluation epsilon". This one also carries the unwrap-ambiguity guard.

Rather than pick silently, all three cuts are computed and shipped. `central_k2` is the
headline: it is the evaluation epsilon the request named, it is the stencil Figure 4
already draws, and it is the only one with the branch-slip guard that otherwise puts
spurious 78.5 rad/s spikes (2*pi/(2*dt)) in the ground-truth row.

  central_k2   central differences, eps 0.05, k_boundary_exclusion=2   <- HEADLINE
  central_k0   same, no boundary exclusion   -> reconciles exactly with Figure 4's curves
  onestep_k2   the literal inequality stencil, eps 0.05, k=2

Boundary exclusion is applied as a SELECTION mask after differencing, never before, which
is exactly what `inequality_constraint_loss` does (it trims the mask and reduces under it,
while the difference itself is taken over the full run).

PROJECTION EXACTNESS. The projected rows go through evaluate.py's own helpers, not a
re-derivation: the eval config comes from `aggregate_stagewise.build_seed_eval_config`, the
projector weights and one-step-bound regime come from `evaluate._projection_*`, and the
cold start is `build_prior_cold_start_xy` (the endpoint-anchored prior), NOT the raw prior.
An earlier extraction used the raw prior as x0, which is a different starting point and so
potentially a different local optimum.

MEMORY DISCIPLINE. Each CasADiUnicycleProjector lazily spawns its OWN process pool at a
~2 GB/worker floor. Building several in one process is what OOMed the box on 2026-08-06.
Exactly one projector is alive at any moment here, and each is closed before the next.

RESUME. Every row writes its own stats JSON under rows/ as soon as it finishes, and a
completed row is skipped on re-invocation. A crash costs one row, not the whole sweep.

Usage:
    python scripts/experiments/per_step_control_quantiles.py               # all rows
    python scripts/experiments/per_step_control_quantiles.py --rows gt kalman
    python scripts/experiments/per_step_control_quantiles.py --assemble-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))

OUT = WS / "artifacts" / "analysis" / "per_step_controls"
ROWDIR = OUT / "rows"
SPLIT = "test"
SEEDS = (0, 1, 2)
EVAL_BATCH_CAP = 32           # uncapped batches OOM at pad_packed_sequence
A_BOUND = 5.0
W_BOUND = float(np.pi / 4)    # 0.7853981633974483; the paper quotes it as 0.785
K_BOUNDARY_EXCLUSION = 2      # evaluate.py's default and every cascade config's value
YAW_EPS = 0.05                # the evaluation epsilon

# Deterministic, checkpoint-free (evaluate.CHECKPOINT_FREE_MODELS). One row each.
DETERMINISTIC = ("prior_only", "minimum_jerk", "kalman")
# Learned baselines, three seeds each. residual_mlp is capacity-EXEMPT and trains on its
# default path; the parametric ones train into {name}_satbudget and must be BUILT at the
# saturation budget or the strict state-dict load fails on a shape mismatch. This mirrors
# run_baseline_suite._aggregate_seeded rather than reimplementing the rule.
SEEDED_BASELINES = ("residual_mlp", "transformer_interp", "trajectron_pp_native",
                    "mtrajrec_strict")
PARAMETRIC = {"transformer_interp", "trajectron_pp_native", "mtrajrec_strict"}
# Cascade and its two projected variants, all three seeds, all driven off the same
# stage-4 checkpoint.
CASCADE = "full_cascade_finetune"
PROJECTED = ("full_cascade_finetune_projected_cold",
             "full_cascade_finetune_projected_ce_cold")


# ---------------------------------------------------------------------------
# Control extraction
# ---------------------------------------------------------------------------

def _controls_central(
    xy: torch.Tensor,
    mask: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute central-difference ``|a|``, ``|omega|``, and yaw validity mask under ``evaluate.py`` style.

    Imported primitives, not a reimplementation: hand-rolling ``v[:, 2:] - v[:, :-2]``
    differences against zeroed padding at the last valid step and reports ~v/(2*dt),
    which reads as a catastrophic violation that is not there.

    Args:
        xy: Trajectory position tensor ``[B, T, 2]``.
        mask: Boolean validity mask ``[B, T]``.
        dt: Timestep duration in seconds.

    Returns:
        Tuple ``(accel_abs, yaw_abs, yaw_valid, n_ambiguous)`` of per-step tensors ``[B, T]``
        and the ambiguous yaw-unwrap step count.
    """
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.losses.physics_regularization import (
        _central_derivative, _central_yaw_rate)

    st = derive_4d_state_from_positions(xy, mask=mask, dt=dt)
    speed = st[..., 3]
    accel = _central_derivative(speed, mask=mask, dt=dt)
    yaw, yaw_valid, n_amb = _central_yaw_rate(
        st[..., 2], speed, mask=mask, dt=dt, stationary_epsilon=YAW_EPS)
    return accel.abs(), yaw.abs(), yaw_valid, int(n_amb.sum().item())


def _controls_onestep(
    xy: torch.Tensor,
    mask: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute the one-step ``inequality_constraint_loss`` stencil: forward accel and one-step omega.

    Index 0 is zero-filled there and is zero-filled here, which is harmless under
    k_boundary_exclusion=2 because the first two valid steps are dropped anyway. The
    omega gate uses the evaluation epsilon rather than the loss's 1e-6 numerical floor,
    per the request; at 1e-6 essentially nothing is gated and the tail is heading noise.

    Args:
        xy: Trajectory position tensor ``[B, T, 2]``.
        mask: Boolean validity mask ``[B, T]``.
        dt: Timestep duration in seconds.

    Returns:
        Tuple ``(accel_abs, omega_abs, moving_mask, n_ambiguous)`` with tensors ``[B, T]``
        and zero ambiguous steps.
    """
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.utils import wrap_to_pi_torch

    st = derive_4d_state_from_positions(xy, mask=mask, dt=dt)
    v, theta = st[..., 3], st[..., 2]
    accel = torch.zeros_like(v)
    accel[:, 1:] = (v[:, 1:] - v[:, :-1]) / dt
    omega = torch.zeros_like(v)
    omega[:, 1:] = wrap_to_pi_torch(theta[:, 1:] - theta[:, :-1]) / dt
    moving = torch.zeros_like(mask)
    moving[:, 1:] = (v[:, 1:].abs() > YAW_EPS) & (v[:, :-1].abs() > YAW_EPS)
    return accel.abs(), omega.abs(), moving, 0


def batch_controls(
    xy: torch.Tensor,
    mask: torch.Tensor,
    dt: float,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """Extract all three control-distribution cuts for one batch as flat float32 numpy arrays.

    Args:
        xy: Trajectory position tensor ``[B, T, 2]``.
        mask: Boolean validity mask ``[B, T]``.
        dt: Timestep duration in seconds.

    Returns:
        Tuple ``(cuts_dict, n_ambiguous)`` mapping each cut name to ``(accel_flat, yaw_flat)``
        arrays and the central-stencil ambiguous unwrap count.
    """
    from trac.losses.physics_regularization import boundary_exclusion_mask

    trim = boundary_exclusion_mask(mask, k_boundary_exclusion=K_BOUNDARY_EXCLUSION)
    out = {}
    a_c, w_c, wv_c, n_amb = _controls_central(xy, mask, dt)
    a_o, w_o, wv_o, _ = _controls_onestep(xy, mask, dt)

    def take(t: torch.Tensor, m: torch.Tensor) -> np.ndarray:
        """Select masked entries from ``t`` and convert to a float32 numpy array.

        Args:
            t: Per-step control magnitude tensor ``[B, T]``.
            m: Boolean selection mask ``[B, T]``.

        Returns:
            1D float32 numpy array of selected values.
        """
        return t[m].detach().cpu().numpy().astype(np.float32)

    out["central_k2"] = (take(a_c, trim), take(w_c, wv_c & trim))
    out["central_k0"] = (take(a_c, mask), take(w_c, wv_c))
    out["onestep_k2"] = (take(a_o, trim), take(w_o, wv_o & trim))
    return out, n_amb


def summarise(values: np.ndarray, bound: float) -> dict[str, Any]:
    """Compute exact quantiles and exceedance rates off pooled per-step control values.

    Args:
        values: 1D array of pooled per-step control magnitudes.
        bound: Enforced upper bound for the control channel.

    Returns:
        Dictionary with step count, quartiles, IQR, mean, p90, p99, max, and exceedance counts.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n_steps": 0}
    q1, med, q3 = (float(x) for x in np.percentile(v, [25.0, 50.0, 75.0]))
    return {
        "n_steps": int(v.size),
        "q1": q1, "median": med, "q3": q3, "iqr": q3 - q1,
        "mean": float(v.mean()),
        "p90": float(np.percentile(v, 90.0)),
        "p99": float(np.percentile(v, 99.0)),
        "max": float(v.max()),
        "bound": float(bound),
        "frac_exceeding_bound": float((v > bound).mean()),
        "n_exceeding_bound": int((v > bound).sum()),
    }


# ---------------------------------------------------------------------------
# Model construction, mirroring the shipping eval paths
# ---------------------------------------------------------------------------

def build_baseline(name: str, seed: int | None, dev: torch.device) -> tuple[Any, dict[str, Any]]:
    """Build and load a baseline model and its eval config matching ``run_baseline_suite``.

    Args:
        name: Baseline identifier matching ``configs/experiments/<name>_test.yaml``.
        seed: Seed index for learned baselines, or ``None`` for deterministic baselines.
        dev: PyTorch device onto which neural baselines are moved.

    Returns:
        Tuple ``(model, cfg)`` with the eval-ready baseline object and its configuration dict.
    """
    import evaluate as ev
    from trac.utils import load_yaml

    cfg_path = WS / "configs/experiments" / f"{name}_{SPLIT}.yaml"
    cfg = load_yaml(str(cfg_path))
    cfg["_config_path"] = str(cfg_path)
    cfg["batch_size"] = EVAL_BATCH_CAP
    if seed is not None:
        suffix = "_satbudget" if name in PARAMETRIC else ""
        ckpt = WS / f"artifacts/train/{name}{suffix}/seed_{seed}/checkpoint.pt"
        if not ckpt.exists():
            raise SystemExit(f"missing {ckpt}")
        if name in PARAMETRIC:
            cfg["use_saturation_budget"] = True
        cfg["checkpoint_path"] = str(ckpt)
    model = ev._build_model(cfg)
    ev._load_checkpoint(model, cfg, dev)
    return _to_eval(model, dev), cfg


def _to_eval(model: Any, dev: torch.device) -> Any:
    """Move a model to ``dev`` and set eval mode when supported by the object.

    Some baselines (``prior_only``, ``minimum_jerk``, ``kalman``) are plain objects rather
    than ``torch.nn.Module`` instances.

    Args:
        model: Neural module or deterministic baseline object.
        dev: Target PyTorch device.

    Returns:
        Model placed on ``dev`` and switched to evaluation mode if applicable.
    """
    if hasattr(model, "to"):
        model = model.to(dev)
    if hasattr(model, "eval"):
        model.eval()
    return model


def build_cascade(seed: int, stage: Any, dev: torch.device) -> tuple[Any, dict[str, Any]]:
    """Build and load a Stage-4 cascade checkpoint from its seed training configuration.

    Args:
        seed: Random seed index identifying the Stage-4 checkpoint directory.
        stage: Stage specification object used to construct the evaluation config.
        dev: PyTorch device for evaluation.

    Returns:
        Tuple ``(model, cfg)`` with the eval-mode cascade model and its configuration dict.
    """
    import evaluate as ev
    import aggregate_stagewise as ag

    seed_dir = WS / f"artifacts/train/{CASCADE}/seed_{seed}"
    cfg = ag.build_seed_eval_config(seed_dir, stage, SPLIT)
    model = ev._build_model(cfg)
    ev._load_checkpoint(model, cfg, dev)
    return _to_eval(model, dev), cfg


# ---------------------------------------------------------------------------
# Row accumulation
# ---------------------------------------------------------------------------

class Acc:
    """Accumulator collecting per-step control arrays across batches for all stencil cuts."""

    def __init__(self) -> None:
        """Initialise empty per-cut lists and sequence/ambiguity counters."""
        self.cuts = {}
        self.n_amb = 0
        self.n_seq = 0

    def add(self, cuts: dict[str, tuple[np.ndarray, np.ndarray]], n_amb: int, bsz: int) -> None:
        """Append one batch's control arrays across all cuts.

        Args:
            cuts: Mapping from cut name to ``(accel_flat, yaw_flat)`` numpy arrays.
            n_amb: Count of ambiguous yaw-unwrap steps in this batch.
            bsz: Number of sequences in this batch.
        """
        for k, (a, w) in cuts.items():
            d = self.cuts.setdefault(k, {"a": [], "w": []})
            d["a"].append(a)
            d["w"].append(w)
        self.n_amb += n_amb
        self.n_seq += bsz

    def result(self, key: str, meta: dict[str, Any]) -> dict[str, Any]:
        """Summarise accumulated per-step control arrays into a row JSON payload.

        Args:
            key: Row identifier key.
            meta: Metadata fields merged into the top-level result dictionary.

        Returns:
            Complete row payload with quantile summaries for each stencil cut.
        """
        stats = {}
        for cut, d in self.cuts.items():
            a = np.concatenate(d["a"]) if d["a"] else np.zeros(0, np.float32)
            w = np.concatenate(d["w"]) if d["w"] else np.zeros(0, np.float32)
            stats[cut] = {"accel_mps2": summarise(a, A_BOUND),
                          "yaw_rate_radps": summarise(w, W_BOUND)}
        return {"key": key, "n_sequences": self.n_seq,
                "n_ambiguous_yaw_unwrap_steps": self.n_amb, **meta, "stats": stats}

    def perstep(self) -> dict[str, np.ndarray]:
        """Concatenate accumulated per-step control arrays into a flat ``npz`` mapping.

        Returns:
            Dictionary mapping ``"<cut>|a"`` and ``"<cut>|w"`` keys to float32 1D arrays.
        """
        out = {}
        for cut, d in self.cuts.items():
            for ch in ("a", "w"):
                out[f"{cut}|{ch}"] = (np.concatenate(d[ch]) if d[ch]
                                      else np.zeros(0, np.float32))
        return out


def rowpath(key: str) -> Path:
    """Return the per-row stats JSON path for ``key``.

    Args:
        key: Row identifier key.

    Returns:
        Path to ``ROWDIR/<key>.json``.
    """
    return ROWDIR / f"{key}.json"


def write_row(key: str, payload: dict[str, Any], acc: Acc, save_perstep: bool) -> None:
    """Write a row's summary JSON (and optional raw arrays) and print headline quartiles.

    Args:
        key: Row identifier key.
        payload: Serialisable row statistics dictionary.
        acc: Accumulator containing raw per-step arrays when ``save_perstep`` is enabled.
        save_perstep: Whether to also write compressed per-step arrays to ``<key>.npz``.
    """
    ROWDIR.mkdir(parents=True, exist_ok=True)
    rowpath(key).write_text(json.dumps(payload, indent=2))
    if save_perstep:
        np.savez_compressed(ROWDIR / f"{key}.npz", **acc.perstep())
    h = payload["stats"]["central_k2"]
    print("  -> %-52s |a| med %6.3f q3 %6.3f  over %5.2f%% | "
          "|w| med %6.4f q3 %6.4f  over %5.2f%%" % (
              key, h["accel_mps2"]["median"], h["accel_mps2"]["q3"],
              100 * h["accel_mps2"]["frac_exceeding_bound"],
              h["yaw_rate_radps"]["median"], h["yaw_rate_radps"]["q3"],
              100 * h["yaw_rate_radps"]["frac_exceeding_bound"]), flush=True)


def make_loader() -> Any:
    """Construct the deterministic test-split ``DataLoader`` with ``EVAL_BATCH_CAP`` batch size.

    Returns:
        PyTorch ``DataLoader`` over the test split of ``EntryExitDataset``.
    """
    from trac.data.entry_exit_dataset import (
        EntryExitDataset, resolve_artifact_root, DEFAULT_EGO_HORIZON_S)
    from trac.data.collate import collate_entry_exit_batch
    from torch.utils.data import DataLoader

    src, ts, cp = resolve_artifact_root("artifacts/")
    ds = EntryExitDataset(src, track_store_dir=ts, context_prior_dir=cp, split=SPLIT,
                          splits_dir="artifacts/splits",
                          max_ego_duration_s=DEFAULT_EGO_HORIZON_S)
    return DataLoader(ds, batch_size=EVAL_BATCH_CAP,
                      collate_fn=collate_entry_exit_batch, shuffle=False, num_workers=4)


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------

def pass_simple(
    key: str,
    loader: Any,
    dev: torch.device,
    forward: Callable[[dict[str, Any]], torch.Tensor] | None,
    meta: dict[str, Any],
    save_perstep: bool,
) -> None:
    """Run one pass over the split for ground truth or a non-projected model row.

    ``forward(batch) -> xy``, or ``None`` for the ground-truth row.

    Args:
        key: Row identifier key.
        loader: Test-split ``DataLoader``.
        dev: PyTorch device for inference.
        forward: Callable mapping a batch dict to predicted positions ``[B, T, 2]``, or ``None``.
        meta: Row metadata dictionary passed to ``Acc.result``.
        save_perstep: Whether to also save raw per-step control arrays to disk.
    """
    import evaluate as ev  # noqa: F401  (kept for symmetry with the projected pass)

    acc = Acc()
    with torch.no_grad():
        for bi, b in enumerate(loader):
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            mask = b["ego_mask"]
            dt = float(b["dt"].mean().item())
            xy = b["ego_positions_xy"] if forward is None else forward(b)
            cuts, n_amb = batch_controls(xy, mask, dt)
            acc.add(cuts, n_amb, int(mask.shape[0]))
            if bi % 25 == 0:
                print(f"    batch {bi}", flush=True)
    write_row(key, acc.result(key, meta), acc, save_perstep)


def pass_cascade_and_projections(
    seed: int,
    loader: Any,
    dev: torch.device,
    todo: set[str],
    save_perstep: bool,
    check_ade: bool = False,
) -> None:
    """Run the cascade forward once for a seed, then run each requested projection variant serially.

    The cascade predictions are cached so the two projections do not re-run the network,
    and so only ONE projector is ever alive.

    Args:
        seed: Random seed index for the Stage-4 cascade checkpoint.
        loader: Test-split ``DataLoader``.
        dev: PyTorch device for inference.
        todo: Set of row keys remaining to be computed.
        save_perstep: Whether to save raw per-step control arrays alongside each row JSON.
        check_ade: Whether to compute projected-output ADE against ground truth as a guard.
    """
    import evaluate as ev
    import aggregate_stagewise as ag
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.optim.unicycle_projector import (
        CasADiUnicycleProjector,
        build_prior_cold_start_xy,
    )

    stages = {s.key: s for s in (ag.PROJECTED_COLD_STAGE, ag.PROJECTED_COLD_CE_STAGE)}
    model, cfg = build_cascade(seed, ag.PROJECTED_COLD_CE_STAGE, dev)
    print(f"  [cascade] {cfg['checkpoint_path']}", flush=True)

    casc_key = f"{CASCADE}|seed{seed}"
    want_casc = casc_key in todo
    acc = Acc()
    cache = []
    with torch.no_grad():
        for bi, b in enumerate(loader):
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            mask, prior = b["ego_mask"], b["ego_prior_xy"]
            dt = float(b["dt"].mean().item())
            pred = ev._forward_batch(model, b, cfg["model_name"])
            if want_casc:
                cuts, n_amb = batch_controls(pred, mask, dt)
                acc.add(cuts, n_amb, int(mask.shape[0]))
            cache.append((pred.cpu(), prior.cpu(), mask.cpu(), dt,
                          b["ego_positions_xy"].cpu() if check_ade else None))
            if bi % 25 == 0:
                print(f"    batch {bi}", flush=True)
    if want_casc:
        write_row(casc_key, acc.result(
            casc_key, {"method": CASCADE, "seed": seed,
                       "checkpoint": cfg["checkpoint_path"]}), acc, save_perstep)

    for name in PROJECTED:
        key = f"{name}|seed{seed}"
        if key not in todo:
            continue
        stage = stages[name]
        pcfg = ag.build_seed_eval_config(
            WS / f"artifacts/train/{CASCADE}/seed_{seed}", stage, SPLIT)
        print(f"  [{key}] weights a={stage.control_effort_weight_accel} "
              f"w={stage.control_effort_weight_yaw} init={stage.projection_init} "
              f"target={stage.projection_target}", flush=True)
        # Built from the eval config through evaluate.py's own accessors, so the
        # projector this row measures is the projector the shipping eval builds.
        proj = CasADiUnicycleProjector(
            control_effort_weight=ev._projection_control_effort_weight(pcfg),
            control_effort_weight_accel=ev._projection_channel_effort_weight(pcfg, "accel"),
            control_effort_weight_yaw=ev._projection_channel_effort_weight(pcfg, "yaw"),
            one_step_bounds=ev._projection_one_step_bounds(pcfg),
        )
        pacc = Acc()
        # Optional end-to-end check: ADE of the PROJECTED output against ground truth.
        # If this row reproduces the shipping evaluation, it must equal that record's
        # metrics.ade_xy. It is the only cheap way to prove that x0, the objective target
        # and the weights here are the ones evaluate.py uses, since the control
        # distribution alone has nothing to be compared against.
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
                    # Endpoint-anchored prior, the same x0 the shipping cold-start eval
                    # uses. The raw prior is NOT the same starting point.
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
                    cuts, n_amb = batch_controls(proj_xy, mask, dt)
                    pacc.add(cuts, n_amb, int(mask.shape[0]))
                    if check_ade and gt_c is not None:
                        d = ev._displacement_metrics(proj_xy, gt_c.to(dev), mask)
                        ade_sum += float(d["per_sample_ade_xy"].sum())
                        ade_n += int(d["per_sample_ade_xy"].numel())
                    if bi % 25 == 0:
                        print(f"    batch {bi}", flush=True)
        finally:
            proj.close()
        meta = {"method": name, "seed": seed,
                "checkpoint": pcfg["checkpoint_path"],
                "projection": pcfg.get("projection")}
        if check_ade and ade_n:
            meta["ade_xy_check"] = ade_sum / ade_n
            print(f"    ade_xy_check {meta['ade_xy_check']:.6f}", flush=True)
        write_row(key, pacc.result(key, meta), pacc, save_perstep)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def all_keys() -> list[str]:
    """Return the complete ordered list of row keys across ground truth, baselines, and TRAC.

    Returns:
        List of row identifier strings (e.g. ``"ground_truth"``, ``"kalman"``, ``"method|seed0"``).
    """
    keys = ["ground_truth"] + list(DETERMINISTIC)
    for name in SEEDED_BASELINES:
        keys += [f"{name}|seed{s}" for s in SEEDS]
    for name in (CASCADE,) + PROJECTED:
        keys += [f"{name}|seed{s}" for s in SEEDS]
    return keys


def assemble() -> Path:
    """Assemble completed per-row quantile JSONs into the split summary deliverable and print a table.

    Returns:
        Path to the written ``per_step_control_quantiles_test.json`` file.
    """
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=WS).stdout.strip() or "unknown"
    # A bare "dirty" flag is not actionable: this repo always carries operator-owned
    # working-tree noise (configs/calibration/swept_hyperparams.yaml is written
    # concurrently, and planning/ scratch files are deliberately untracked). Recording
    # WHICH paths are dirty lets a reader confirm none of them feed this computation.
    # NOT .strip() on the whole output: porcelain status codes are two columns plus a
    # space, and an unstaged modification starts with a leading space, so stripping the
    # blob eats the first line's first path character.
    porcelain = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, cwd=WS).stdout
    dirty_paths = sorted(line[3:] for line in porcelain.splitlines() if line[3:].strip())
    dirty = bool(dirty_paths)
    rows, missing = {}, []
    for key in all_keys():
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

    # Across-seed mean and sd of every headline statistic, so the paper can quote a
    # method without re-deriving it from three JSON blobs. Population sd (ddof=0), the
    # same convention run_baseline_suite uses for its seed spreads.
    for method, entry in rows.items():
        if not entry["seeded"] or len(entry["per_seed"]) < 2:
            continue
        agg = {}
        cuts = next(iter(entry["per_seed"].values()))["stats"]
        for cut in cuts:
            agg[cut] = {}
            for ch in ("accel_mps2", "yaw_rate_radps"):
                agg[cut][ch] = {}
                for stat in ("q1", "median", "q3", "iqr", "mean", "p90", "p99", "max",
                             "frac_exceeding_bound"):
                    vals = [e["stats"][cut][ch][stat]
                            for e in entry["per_seed"].values()
                            if stat in e["stats"][cut][ch]]
                    if not vals:
                        continue
                    agg[cut][ch][stat] = {"mean": float(np.mean(vals)),
                                          "sd": float(np.std(vals, ddof=0)),
                                          "per_seed": [float(v) for v in vals]}
        entry["across_seeds"] = agg

    payload = {
        "schema": "per_step_control_quantiles/1.0.0",
        "split": SPLIT,
        "generated_by": {
            "script": "scripts/experiments/per_step_control_quantiles.py",
            "commit": sha,
            "working_tree": "dirty" if dirty else "clean",
            "working_tree_dirty_paths": dirty_paths,
            "working_tree_note": (
                "Every path listed above is operator-owned working-tree noise that no "
                "part of this computation reads. The script itself, scripts/evaluate.py, "
                "the projector and every checkpoint are at the recorded commit."),
            "command": "python scripts/experiments/per_step_control_quantiles.py",
        },
        "bounds": {"a_max_mps2": A_BOUND, "omega_max_radps": W_BOUND,
                   "note": "the enforced projection bounds; omega_max is pi/4, printed "
                           "as 0.785 in the paper"},
        "conventions": {
            "state": "derive_4d_state_from_positions applied to each method's FINAL "
                     "output positions (post-projection for the projected rows) and to "
                     "ground-truth positions for the ground_truth row",
            "dt": "per-batch mean of the batch dt tensor, as evaluate.py does; 0.04 s "
                  "throughout on this data",
            "cuts": {
                "central_k2": "HEADLINE. _central_derivative for |a| and _central_yaw_rate "
                              "for |omega| (the primitives behind evaluate.py's max_* "
                              "fields), stationary_epsilon=0.05, boundary-exclusion "
                              "selection at k=2. Carries the unwrap-ambiguity guard.",
                "central_k0": "same stencil with no boundary exclusion; reconciles "
                              "exactly with artifacts/analysis/constraint_satisfaction/"
                              "curves_test.json, i.e. with Figure 4",
                "onestep_k2": "the literal inequality_constraint_loss stencil (forward "
                              "difference for accel, one-step wrapped increment for "
                              "omega), boundary-exclusion at k=2, omega gated at the "
                              "evaluation epsilon 0.05 rather than the loss's 1e-6 "
                              "numerical floor. NO unwrap guard, so its omega tail "
                              "contains branch-slip artefacts at 2*pi/(2*dt) = 78.54 "
                              "rad/s, ground truth included.",
            },
            "boundary_exclusion": f"k={K_BOUNDARY_EXCLUSION}, applied as a selection mask "
                                  "AFTER differencing (never before), matching "
                                  "inequality_constraint_loss",
            "yaw_stationary_epsilon": YAW_EPS,
            "pooling": "all included steps of all sequences pooled, then exact "
                       "percentiles via numpy; NOT read off a sweep grid",
        },
        "rows": rows,
    }
    if missing:
        payload["missing_rows"] = missing
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "per_step_control_quantiles_test.json"
    p.write_text(json.dumps(payload, indent=2))

    print("\n=== central_k2 (headline), test split ===")
    print("%-46s %7s %7s %7s %7s | %7s %7s %7s %7s" % (
        "row", "aQ1", "aMed", "aQ3", "a>5.0", "wQ1", "wMed", "wQ3", "w>.785"))
    for method, entry in rows.items():
        srcs = ([("", entry["single"])] if entry["single"]
                else sorted(entry["per_seed"].items()))
        for tag, rec in srcs:
            s = rec["stats"]["central_k2"]
            a, w = s["accel_mps2"], s["yaw_rate_radps"]
            label = method + (f" (seed {tag})" if tag else "")
            print("%-46s %7.3f %7.3f %7.3f %6.2f%% | %7.4f %7.4f %7.4f %6.2f%%" % (
                label, a["q1"], a["median"], a["q3"],
                100 * a["frac_exceeding_bound"],
                w["q1"], w["median"], w["q3"], 100 * w["frac_exceeding_bound"]))
    if missing:
        print("\nMISSING rows (not computed yet):", missing)
    print(f"\nwrote {p} ({p.stat().st_size // 1024} KB)")
    return p


def main() -> None:
    """Parse CLI arguments, compute requested per-step control quantile rows, and assemble output."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="*", default=None,
                    help="row keys to compute; default is every missing row")
    ap.add_argument("--force", action="store_true", help="recompute rows that exist")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--save-perstep", action="store_true",
                    help="also dump the raw per-step arrays per row (~7 MB each)")
    ap.add_argument("--check-ade", action="store_true",
                    help="for projected rows, also compute ADE against ground truth and "
                         "store it as ade_xy_check; it must equal the shipping eval "
                         "record's metrics.ade_xy")
    args = ap.parse_args()

    if args.assemble_only:
        assemble()
        return

    want = args.rows if args.rows else all_keys()
    unknown = [k for k in want if k not in all_keys()]
    if unknown:
        raise SystemExit(f"unknown row keys: {unknown}\nvalid: {all_keys()}")
    todo = [k for k in want if args.force or not rowpath(k).exists()]
    print(f"rows to compute ({len(todo)}): {todo}\n", flush=True)

    if todo:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"device: {dev}", flush=True)
        loader = make_loader()
        import evaluate as ev

        if "ground_truth" in todo:
            print("[ground_truth]", flush=True)
            pass_simple("ground_truth", loader, dev, None,
                        {"method": "ground_truth", "seed": None}, args.save_perstep)

        for name in DETERMINISTIC:
            if name not in todo:
                continue
            print(f"[{name}]", flush=True)
            model, cfg = build_baseline(name, None, dev)
            pass_simple(name, loader, dev,
                        lambda b, m=model, c=cfg: ev._forward_batch(m, b, c["model_name"]),
                        {"method": name, "seed": None, "checkpoint": None},
                        args.save_perstep)
            del model

        for name in SEEDED_BASELINES:
            for seed in SEEDS:
                key = f"{name}|seed{seed}"
                if key not in todo:
                    continue
                print(f"[{key}]", flush=True)
                model, cfg = build_baseline(name, seed, dev)
                pass_simple(key, loader, dev,
                            lambda b, m=model, c=cfg: ev._forward_batch(m, b, c["model_name"]),
                            {"method": name, "seed": seed,
                             "checkpoint": cfg["checkpoint_path"]}, args.save_perstep)
                del model

        for seed in SEEDS:
            keys = [f"{n}|seed{seed}" for n in (CASCADE,) + PROJECTED]
            if not any(k in todo for k in keys):
                continue
            print(f"[cascade seed {seed}]", flush=True)
            pass_cascade_and_projections(seed, loader, dev, set(todo), args.save_perstep,
                                         check_ade=args.check_ade)

    assemble()


if __name__ == "__main__":
    main()
