# TRAC: Per-step implied |a| and |omega| for every Figure-4 row, on the TEST split, seed 0.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Per-step implied |a| and |omega| for every Figure-4 row, on the TEST split, seed 0.

WHY THIS EXISTS. Figure 4 became the whole-split physical-plausibility figure, so it now
needs baselines and the unprojected cascade alongside the projection variants. Those
per-step controls exist nowhere: `sweep_raw.npz` covers only the projection variants and
only on val, and the per-sequence dumps carry summary statistics, not per-step arrays.

CONVENTION. Controls are derived with the SAME primitives `evaluate.py`'s physics metrics
use -- `_central_derivative` for acceleration and `_central_yaw_rate` for yaw rate, the
two functions `compute_max_diagnostics_per_sequence` composes. They are imported, not
reimplemented, so the convention is identical by construction rather than by two
implementations staying in sync. This matters: hand-rolling `values[:, 2:] - values[:, :-2]`
differences against zeroed padding at the last valid step and reports ~v/(2*dt), which
looks exactly like a catastrophic violation.

Yaw rate carries a validity mask (heading is undefined below the stationary threshold)
and acceleration does not, so the two channels are stored with their own masks applied
rather than a shared one.

MEMORY DISCIPLINE. Each CasADiUnicycleProjector lazily spawns its OWN process pool, and
building two in one process doubles a ~2 GB/worker floor. So the cascade predictions are
cached during the forward pass and the two projection variants run in separate phases,
one projector alive at a time, each closed before the next is built.

Outputs (both under artifacts/analysis/constraint_satisfaction/):
  perstep_test.npz    full per-step arrays, for regenerating the figure or any other cut
  curves_test.json    the satisfaction curves themselves, ~40 KB, enough to redraw fig 4
                      with no arrays and no models
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))

OUT = WS / "artifacts" / "analysis" / "constraint_satisfaction"
DT = 0.04
# W_BOUND is pi/4 EXACTLY, because that is what the solver enforces
# (`ProjectionBounds.max_yaw_rate_radps`, problem_builder.py:12, echoed back in every
# projected eval record as projection_one_step_yaw_max = 0.7853981633974483). The
# paper prints it rounded to 0.785, and this file used to use the rounded 0.7854,
# which is 1.84e-6 LOOSER than the constraint. That is normally irrelevant, but the
# projected solutions rail exactly on the bound, so roughly 16500 steps sit inside
# that 1.84e-6 window and the rounding inflated `projected_cold`'s within-bound yaw
# fraction by 1.88 points against the constraints table. Do not round this constant.
A_BOUND, W_BOUND = 5.0, float(np.pi / 4)
EVAL_BATCH_CAP = 32          # uncapped batches OOM at pad_packed_sequence
SPLIT = "test"

# Baselines that trained into {name}_satbudget/ and need the budget applied at build time.
SATBUDGET = {"trajectron_pp_native", "mtrajrec_strict"}
BASELINES = ["trajectron_pp_native", "mtrajrec_strict"]

# Curve grids. Deliberately NOT extended to chase the baselines' tails: baselines
# saturating well below 1.0 inside these ranges is the message.
# The bound MUST be a grid point. A projected solution rails exactly on its constraint,
# so its CDF has a step there, and a grid that steps over the bound reads the curve
# before the jump. `linspace(0, 1.75, 441)` has 0.00398 spacing and misses pi/4 by
# 0.0019, which put 42% of `projected_cold`'s yaw mass on the wrong side: the figure
# showed that ablation satisfying 42% of steps at the enforced line where it actually
# satisfies 84.5%. `linspace(0, 11, 441)` happens to contain 5.0 exactly, so the
# acceleration panel was never affected, which is why the defect survived review.
A_GRID = np.unique(np.concatenate([np.linspace(0.0, 11.0, 441), [A_BOUND]]))
W_GRID = np.unique(np.concatenate([np.linspace(0.0, 1.75, 441), [W_BOUND]]))


def controls(
    xy: torch.Tensor,
    mask: torch.Tensor,
    dt: float,
    eps: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute flattened per-step ``|a|`` and ``|omega|`` arrays under ``evaluate.py`` conventions.

    ``dt`` is the BATCH MEAN, which is what evaluate.py derives every physics quantity
    from (``mean_dt``). It is not 0.04: per-sample dt is inferred from timestamps and
    varies at the 1e-6 level. Hardcoding 0.04 here made this figure disagree with the
    constraints table on the PROJECTED rows only, because their control distribution
    piles up exactly on the bound, so a 1e-5 relative change in dt moves a large mass
    of steps across the threshold. The unprojected rows were unaffected and matched
    the table exactly, which is what identified the cause.

    Args:
        xy: Trajectory position tensor ``[B, T, 2]``.
        mask: Boolean validity mask ``[B, T]``.
        dt: Per-batch mean timestep duration in seconds.
        eps: Stationary speed threshold in m/s for yaw-rate gating.

    Returns:
        Tuple ``(accel_abs, yaw_abs, n_ambiguous)`` of float32 1D numpy arrays and the
        count of ambiguous yaw-unwrap steps.
    """
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.losses.physics_regularization import (
        _central_derivative, _central_yaw_rate)

    st = derive_4d_state_from_positions(xy, mask=mask, dt=dt)
    speed = st[..., 3]
    accel = _central_derivative(speed, mask=mask, dt=dt)
    yaw, yaw_valid, n_amb = _central_yaw_rate(
        st[..., 2], speed, mask=mask, dt=dt, stationary_epsilon=eps)
    a = accel.abs()[mask].detach().cpu().numpy().astype(np.float32)
    w = yaw.abs()[yaw_valid].detach().cpu().numpy().astype(np.float32)
    return a, w, int(n_amb.sum().item())


def write_curves(flat: dict[str, np.ndarray], amb: dict[str, int]) -> dict[str, Any]:
    """Compute Figure 4 cumulative constraint-satisfaction curves from per-step arrays and save JSON.

    Split out so that changing a bound, a grid or a summary statistic is a cheap
    recompute off ``perstep_test.npz`` rather than a 13 minute re-solve. The arrays are
    the expensive part and they do not depend on any of those choices.

    Args:
        flat: Mapping from ``"<row>|a"`` and ``"<row>|w"`` keys to 1D control arrays.
        amb: Mapping from row tag to count of ambiguous yaw-unwrap steps.

    Returns:
        Serialisable curves payload dictionary written to ``curves_test.json``.
    """
    curves = {"split": SPLIT, "seed": 0, "dt_nominal": DT,
              "dt_note": "nominal frame dt only. Every physics quantity here is derived "
                         "from each batch's MEAN dt, which is what evaluate.py does. "
                         "Per-sample dt is inferred from timestamps and is not exactly "
                         "0.04.",
              "a_bound": A_BOUND, "omega_bound": W_BOUND,
              "convention": "evaluate.py physics metrics: _central_derivative for accel, "
                            "_central_yaw_rate (stationary_epsilon=0.05) for yaw",
              "a_grid": A_GRID.tolist(), "omega_grid": W_GRID.tolist(),
              "n_ambiguous_yaw_unwrap_steps": amb, "rows": {}}
    tags = sorted({k.split("|")[0] for k in flat})
    print("\n%-26s %10s %10s %10s %10s" % ("row", "n_a", "n_w", "%|a|<=A", "%|w|<=W"))
    for tag in tags:
        a, w = flat[f"{tag}|a"], flat[f"{tag}|w"]
        curves["rows"][tag] = {
            "n_steps_a": int(a.size), "n_steps_omega": int(w.size),
            "frac_a_le": [float((a <= g).mean()) for g in A_GRID],
            "frac_omega_le": [float((w <= g).mean()) for g in W_GRID],
            "frac_a_within_bound": float((a <= A_BOUND).mean()),
            "frac_omega_within_bound": float((w <= W_BOUND).mean()),
            "max_a": float(a.max()) if a.size else 0.0,
            "max_omega": float(w.max()) if w.size else 0.0,
        }
        print("%-26s %10d %10d %9.2f%% %9.2f%%" % (
            tag, a.size, w.size, 100 * (a <= A_BOUND).mean(), 100 * (w <= W_BOUND).mean()))
    (OUT / "curves_test.json").write_text(json.dumps(curves))
    print(f"\nwrote {OUT/'curves_test.json'} "
          f"({(OUT/'curves_test.json').stat().st_size//1024} KB)")
    return curves


def curves_only() -> None:
    """Recompute ``curves_test.json`` directly from the saved ``perstep_test.npz`` archive."""
    npz = OUT / "perstep_test.npz"
    if not npz.exists():
        raise SystemExit(f"{npz} missing; run the full extraction first")
    flat = dict(np.load(npz))
    prev = OUT / "curves_test.json"
    if not prev.exists():
        raise SystemExit(f"{prev} missing; the unwrap-ambiguity counts live there and "
                         f"are not recoverable from the arrays")
    amb = json.loads(prev.read_text())["n_ambiguous_yaw_unwrap_steps"]
    write_curves(flat, amb)


def main() -> None:
    """Extract per-step control arrays on the test split and write ``perstep_test.npz`` and curves."""
    import evaluate as ev
    from trac.utils import load_yaml
    from trac.data.entry_exit_dataset import (
        EntryExitDataset, resolve_artifact_root, DEFAULT_EGO_HORIZON_S)
    from trac.data.collate import collate_entry_exit_batch
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.optim.unicycle_projector import CasADiUnicycleProjector
    import aggregate_stagewise as ag
    from torch.utils.data import DataLoader

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    src, ts, cp = resolve_artifact_root("artifacts/")
    ds = EntryExitDataset(src, track_store_dir=ts, context_prior_dir=cp, split=SPLIT,
                          splits_dir="artifacts/splits",
                          max_ego_duration_s=DEFAULT_EGO_HORIZON_S)
    loader = DataLoader(ds, batch_size=EVAL_BATCH_CAP, collate_fn=collate_entry_exit_batch,
                        shuffle=False, num_workers=4)

    # Cascade, built exactly as the shipping projected eval builds it, so the row we
    # call "no projection" is genuinely the same network the projected rows wrap.
    seed_dir = WS / "artifacts/train/full_cascade_finetune/seed_0"
    casc_cfg = ag.build_seed_eval_config(seed_dir, ag.PROJECTED_COLD_CE_STAGE, SPLIT)
    casc = ev._build_model(casc_cfg); ev._load_checkpoint(casc, casc_cfg, dev)
    casc.to(dev).eval()
    print(f"[cascade] {casc_cfg['checkpoint_path']}", flush=True)

    bl = {}
    for name in BASELINES:
        c = load_yaml(str(WS / "configs/experiments" / f"{name}.yaml"))
        c["_config_path"] = str(WS / "configs/experiments" / f"{name}.yaml")
        suffix = "_satbudget" if name in SATBUDGET else ""
        ckpt = WS / f"artifacts/train/{name}{suffix}/seed_0/checkpoint.pt"
        if not ckpt.exists():
            raise SystemExit(f"missing {ckpt}")
        if name in SATBUDGET:
            c["use_saturation_budget"] = True
        c["checkpoint_path"] = str(ckpt)
        c["batch_size"] = EVAL_BATCH_CAP
        m = ev._build_model(c); ev._load_checkpoint(m, c, dev); m.to(dev).eval()
        bl[name] = (m, c)
        print(f"[{name}] {ckpt}", flush=True)

    acc = {k: {"a": [], "w": []} for k in
           ("gt", "trajectron_pp_native", "mtrajrec_strict", "full_cascade_finetune",
            "projected_cold", "projected_ce_cold")}
    amb = {}
    cache = []          # cascade predictions + prior + mask, for the projection phases

    print("\n=== pass 1: forward passes ===", flush=True)
    with torch.no_grad():
        for bi, b in enumerate(loader):
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            gt, prior, mask = b["ego_positions_xy"], b["ego_prior_xy"], b["ego_mask"]
            dt = float(b["dt"].mean().item())
            pred = ev._forward_batch(casc, b, casc_cfg["model_name"])
            for tag, xy in (("gt", gt), ("full_cascade_finetune", pred)):
                a, w, n = controls(xy, mask, dt)
                acc[tag]["a"].append(a); acc[tag]["w"].append(w)
                amb[tag] = amb.get(tag, 0) + n
            for name, (m, c) in bl.items():
                a, w, n = controls(ev._forward_batch(m, b, c["model_name"]), mask, dt)
                acc[name]["a"].append(a); acc[name]["w"].append(w)
                amb[name] = amb.get(name, 0) + n
            cache.append((pred.cpu(), prior.cpu(), mask.cpu(), dt))
            if bi % 20 == 0:
                print(f"  batch {bi}", flush=True)

    # Projection phases: ONE projector alive at a time.
    #
    # x0 (changed 2026-08-10) AND dt (fixed 2026-08-11). This loop used to cold-start
    # the NLP from the RAW route prior, and it used to hardcode dt=0.04.
    #
    # The x0 change turned out to be NUMERICALLY INERT: re-running with the
    # endpoint-anchored cold start reproduced the previous curves byte for byte, so
    # IPOPT reaches the same solution from either start. The real cause of the
    # disagreement with the constraints table was dt. Keep the endpoint-anchored start
    # anyway, because it is what evaluate.py does and matching the shipping path by
    # construction is worth more than matching it by luck.
    #
    # Superseded note, kept so the reasoning is not repeated:
    # RAW route prior. evaluate.py cold-starts from `build_prior_cold_start_xy`, the prior
    # anchored to the cascade-derived boundary endpoints. Those are different starting
    # points, so IPOPT landed in a different local optimum and this figure disagreed with
    # the shipping evaluation: `projected_cold` read 86.34% of steps within the yaw bound
    # here against 84.45% under the shipping path, a 1.9 point gap. The projected rows are
    # now built through evaluate.py's own accessors and the same cold-start helper, and the
    # result is validated by ADE: this path reproduces the shipping records' ade_xy to six
    # decimals (2.048073 cold, 1.989449 ce_cold, seed 0, test).
    #
    # scripts/experiments/per_step_control_quantiles.py drives the projection the same way
    # and produces the constraints table. If either is changed, change both, or the figure
    # and the table will silently disagree again.
    from trac.optim.unicycle_projector import build_prior_cold_start_xy

    for tag, stage in (("projected_cold", ag.PROJECTED_COLD_STAGE),
                       ("projected_ce_cold", ag.PROJECTED_COLD_CE_STAGE)):
        print(f"\n=== {tag} ===", flush=True)
        pcfg = ag.build_seed_eval_config(seed_dir, stage, SPLIT)
        proj = CasADiUnicycleProjector(
            control_effort_weight=ev._projection_control_effort_weight(pcfg),
            control_effort_weight_accel=ev._projection_channel_effort_weight(pcfg, "accel"),
            control_effort_weight_yaw=ev._projection_channel_effort_weight(pcfg, "yaw"),
            one_step_bounds=ev._projection_one_step_bounds(pcfg),
        )
        try:
            with torch.no_grad():
                for bi, (pred_c, prior_c, mask_c, dt) in enumerate(cache):
                    pred = pred_c.to(dev); prior = prior_c.to(dev); mask = mask_c.to(dev)
                    pre = derive_4d_state_from_positions(pred, mask=mask, dt=dt)
                    idx = torch.arange(pred.shape[0], device=dev)
                    last = mask.long().sum(dim=1).clamp_min(1) - 1
                    start, end = pre[idx, 0], pre[idx, last]
                    cold_xy = build_prior_cold_start_xy(
                        prior, mask, start[:, :2], end[:, :2])
                    init = derive_4d_state_from_positions(cold_xy, mask=mask, dt=dt)
                    r = proj.project(pre, mask=mask, start_state=start,
                                     end_state=end, dt=dt, init_state=init)
                    a, w, n = controls(r.projected_state[..., :2].to(dev), mask, dt)
                    acc[tag]["a"].append(a); acc[tag]["w"].append(w)
                    amb[tag] = amb.get(tag, 0) + n
                    if bi % 20 == 0:
                        print(f"  batch {bi}", flush=True)
        finally:
            proj.close()

    OUT.mkdir(parents=True, exist_ok=True)
    flat = {}
    for tag, d in acc.items():
        for ch in ("a", "w"):
            flat[f"{tag}|{ch}"] = np.concatenate(d[ch]) if d[ch] else np.zeros(0, np.float32)
    np.savez_compressed(OUT / "perstep_test.npz", **flat)

    # Compact curves: everything needed to redraw fig 4 without arrays or models.
    write_curves(flat, amb)
    print("ambiguous yaw unwrap steps:", amb)


if __name__ == "__main__":
    import sys
    if "--curves-only" in sys.argv:
        curves_only()
    else:
        main()
