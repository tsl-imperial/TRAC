# TRAC: Figures 1 and 2: qualitative overlay on the lanelet map, and control profiles.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Figures 1 and 2: qualitative overlay on the lanelet map, and control profiles.

CASE SELECTION IS THE WHOLE CREDIBILITY OF FIGURE 1. Cases are drawn at fixed
PERCENTILES of the proposed method's own per-sequence ADE distribution (p10, p30, p50,
p70, p90, plus the single worst), computed on the test split before any plotting. That
rule is stated in the caption. Hand-picking pretty cases, or picking by eye from a grid,
is the default failure mode of qualitative figures and a reviewer will assume it happened
unless the rule is explicit and includes cases the method does badly on. The worst case
is included deliberately.

Two passes, cached to an npz, so re-rendering never re-runs a model:
  stage 1  export the selected cases' trajectories from every method
  stage 2  draw

Fig 2 is the one that earns its place. The railing is asserted in every table as a
percentage; here it is visible as a square wave slamming between the bounds, next to a
ground-truth profile that does nothing of the kind. That claim only became literally
true on 2026-08-12, when `_profiles` was corrected to evaluate.py's speed stencil --
before then the figure differenced positions one step at a time, which smears a railing
solution off its own constraint. See `_profiles`.

Frame: ego-relative is TRANSLATION ONLY (origin = ego_origin_xy_abs), no rotation, so
lanelet centerlines enter the same frame by subtracting the origin.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))
import trac.visualization.paper_style as ps  # noqa: E402

PS = WS / "artifacts" / "per_sequence"
CACHE = WS / "artifacts" / "analysis" / "qualitative" / "cases.npz"
OUTDIR = WS / "artifacts" / "figures"
MAPS = WS / "data" / "processed_maps"
DT = 0.04
A_BOUND, W_BOUND = 5.0, 0.7854
REFERENCE = "full_cascade_finetune_projected_ce_cold"
PERCENTILES = (10, 30, 50, 70, 90)

SATBUDGET = {"mtrajrec_strict", "trajectron_pp_native"}

# Fig 2 layers, in DRAW ORDER, which is also the emphasis order.
#
# The acceleration row spans four decades on a symlog axis because the unbounded
# methods flip sign at nearly every timestep. Drawn at full opacity each one fills its
# panel with solid colour and buries ground truth, the full method and the bound lines
# underneath. They are therefore drawn FIRST, thin and at ~0.4 alpha: their message is
# "this is a dense band of violation", which a de-emphasised trace carries perfectly
# well, and the two traces a reader must actually follow stay legible on top.
#
# `cascade` is our own pipeline WITHOUT the projection, which is the comparison that
# matters: it isolates what the projection contributes, and shows the unphysical control
# profile is a property of position-only regression in general rather than of any one
# baseline. It takes the shared TRAC w/o projection colour (reddish purple), well apart
# from the TRAC vermillion.
#
# The three de-emphasised curves are separated by DASH PATTERN as well as hue, because
# at 0.4 alpha CVAE blue and GRU + Attn orange are the pair a deuteranope is most
# likely to confuse and hue alone should not have to carry them.
#
# Legend labels are ARCHITECTURE names, not system names: the manuscript presents
# these as architecture-named baselines inspired by Trajectron++ and MTrajRec and
# cites those systems in prose only. The config/checkpoint keys
# (trajectron_pp_native, mtrajrec_strict) are unchanged -- this is a display
# string change, so no model is re-run and no artifact is invalidated.
#
# Colours, linestyles and labels come from paper_style.METHODS (method id column).
#             key                    method id    lw    alpha  z
PROFILE_LAYERS = [
    ("trajectron_pp_native", "cvae", 0.7, 0.40, 2),
    ("mtrajrec_strict", "gru_attn", 0.7, 0.40, 2),
    ("cascade", "trac_noproj", 0.7, 0.40, 2),
    # Full opacity, so it reads as a result rather than as part of the violation band,
    # but THINNER than both traces above it: it chatters hard enough that at equal
    # weight the sheer inked area makes it the loudest thing in the panel.
    ("unreg", "trac_noce", 0.85, 1.0, 4),
    ("gt", "gt", 1.7, 1.0, 5),
    ("ours", "trac", 1.9, 1.0, 6),
]

# The bound lines are what every curve in the acceleration row is judged against, so
# they are drawn ABOVE the de-emphasised traces (z=3) rather than underneath everything.
BOUND_STYLE = dict(color="#333333", lw=1.0, linestyle=(0, (5, 2)), zorder=3)


def select_cases() -> list[tuple[str, float, str]]:
    """Select scene IDs at fixed ADE percentiles of the reference method, plus the worst case.

    Returns:
        List of ``(scene_id, ade_xy, tag)`` tuples for ``PERCENTILES`` and ``"worst"``.
    """
    col = json.loads((PS / f"{REFERENCE}_test.json").read_text())["columns"]
    ade = np.asarray(col["ade_xy"], float)
    sid = list(col["scene_id"])
    order = np.argsort(ade)
    picks = []
    for q in PERCENTILES:
        i = int(order[min(int(round(q / 100 * (len(order) - 1))), len(order) - 1)])
        picks.append((sid[i], float(ade[i]), f"p{q}"))
    picks.append((sid[int(order[-1])], float(ade[order[-1]]), "worst"))
    return picks


def _scene_meta(scene_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Look up ``map_id``, dataset name, and absolute ego origin for each scene ID.

    Args:
        scene_ids: Sequence of scene identifier strings to look up in the scene index.

    Returns:
        Dictionary mapping found scene IDs to metadata dicts with ``map_id``, ``dataset``,
        and ``origin``.
    """
    want, meta = set(scene_ids), {}
    for ds in ("ind", "round"):
        for p in sorted((WS / "artifacts" / "scene_index" / ds).glob("*.json")):
            try:
                recs = json.loads(p.read_text())
            except Exception:
                continue
            for r in (recs if isinstance(recs, list) else [recs]):
                if isinstance(r, dict) and r.get("scene_id") in want:
                    meta[r["scene_id"]] = {
                        "map_id": str(r.get("map_id")), "dataset": ds,
                        "origin": r.get("ego_origin_xy_abs"),
                    }
            if len(meta) == len(want):
                return meta
    return meta


def export(picks: Sequence[tuple[str, float, str]]) -> dict[str, dict[str, np.ndarray]]:
    """Run inference and projection for the selected cases and cache their trajectories to disk.

    Args:
        picks: Sequence of ``(scene_id, ade_xy, tag)`` tuples to capture from the test split.

    Returns:
        Nested dictionary ``store[scene_id][method_key]`` of ``[T, 2]`` trajectory arrays.
    """
    import evaluate as ev
    from trac.utils import load_yaml
    from trac.data.entry_exit_dataset import (
        EntryExitDataset, resolve_artifact_root, DEFAULT_EGO_HORIZON_S)
    from trac.data.collate import collate_entry_exit_batch
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.optim.unicycle_projector import CasADiUnicycleProjector
    import aggregate_stagewise as ag
    from torch.utils.data import DataLoader

    wanted = {s for s, _, _ in picks}
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    src, ts, cp = resolve_artifact_root("artifacts/")
    ds = EntryExitDataset(src, track_store_dir=ts, context_prior_dir=cp, split="test",
                          splits_dir="artifacts/splits",
                          max_ego_duration_s=DEFAULT_EGO_HORIZON_S)
    loader = DataLoader(ds, batch_size=32, collate_fn=collate_entry_exit_batch,
                        shuffle=False, num_workers=4)

    # Our cascade, built exactly as the shipping eval builds it.
    seed_dir = WS / "artifacts/train/full_cascade_finetune/seed_0"
    ours_cfg = ag.build_seed_eval_config(seed_dir, ag.PROJECTED_COLD_CE_STAGE, "test")
    ours = ev._build_model(ours_cfg); ev._load_checkpoint(ours, ours_cfg, dev)
    ours.to(dev).eval()

    baselines = {}
    for name in ("mtrajrec_strict", "trajectron_pp_native"):
        c = load_yaml(str(WS / "configs/experiments" / f"{name}.yaml"))
        c["_config_path"] = str(WS / "configs/experiments" / f"{name}.yaml")
        if name in SATBUDGET:
            c["use_saturation_budget"] = True
            c["checkpoint_path"] = str(WS / f"artifacts/train/{name}_satbudget/seed_0/checkpoint.pt")
        m = ev._build_model(c); ev._load_checkpoint(m, c, dev); m.to(dev).eval()
        baselines[name] = (m, c)

    proj = CasADiUnicycleProjector(control_effort_weight_accel=3.0,
                                   control_effort_weight_yaw=0.5, one_step_bounds="none")
    proj_raw = CasADiUnicycleProjector(control_effort_weight_accel=0.0,
                                       control_effort_weight_yaw=0.0, one_step_bounds="none")
    store, found = {}, set()
    try:
        with torch.no_grad():
            for b in loader:
                sids = list(b.get("scene_id") or [])
                hit = [i for i, s in enumerate(sids) if s in wanted and s not in found]
                if not hit:
                    continue
                b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                gt, prior, mask = b["ego_positions_xy"], b["ego_prior_xy"], b["ego_mask"]
                pred = ev._forward_batch(ours, b, ours_cfg["model_name"])
                pre = derive_4d_state_from_positions(pred, mask=mask, dt=DT)
                init = derive_4d_state_from_positions(prior, mask=mask, dt=DT)
                idx = torch.arange(pred.shape[0], device=dev); last = mask.sum(1) - 1
                pj = proj.project(pre, mask=mask, start_state=pre[idx, 0],
                                  end_state=pre[idx, last], dt=DT, init_state=init)
                pr = proj_raw.project(pre, mask=mask, start_state=pre[idx, 0],
                                      end_state=pre[idx, last], dt=DT, init_state=init)
                bl = {n: ev._forward_batch(m, b, c["model_name"])
                      for n, (m, c) in baselines.items()}
                for i in hit:
                    n = int(mask[i].sum())
                    store[sids[i]] = {
                        "gt": gt[i, :n].cpu().numpy(),
                        "prior": prior[i, :n].cpu().numpy(),
                        "cascade": pred[i, :n].cpu().numpy(),
                        "ours": pj.projected_state[i, :n, :2].cpu().numpy(),
                        "unreg": pr.projected_state[i, :n, :2].cpu().numpy(),
                        **{k: v[i, :n].cpu().numpy() for k, v in bl.items()},
                    }
                    found.add(sids[i])
                print(f"  captured {len(found)}/{len(wanted)}", flush=True)
                if len(found) == len(wanted):
                    break
    finally:
        proj.close(); proj_raw.close()

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"{s}|{k}": v for s, d in store.items() for k, v in d.items()}
    np.savez_compressed(CACHE, **flat)
    print(f"cached {len(store)} cases -> {CACHE}")
    return store


def _panel_title(tag: str) -> str:
    """Format a case selection tag as a manuscript panel title (e.g. ``p10`` -> ``10th percentile``).

    The tags themselves stay ``p10``/``worst`` because they are the case-selection keys
    printed to stdout and carried in the cache; only the drawn title changes.

    Args:
        tag: Case selection tag string (``"worst"`` or ``"p<int>"``).

    Returns:
        Human-readable panel title string.
    """
    if tag == "worst":
        return "Worst case"
    return f"{int(tag.lstrip('p'))}th percentile"


def _profiles_onestep(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive speed via one-step finite difference and acceleration via central difference.

    Kept only to reproduce the figure as it shipped before 2026-08-12. See
    ``_profiles`` for why it is no longer the default.

    Args:
        xy: Single-trajectory position array of shape ``[T, 2]``.

    Returns:
        Tuple ``(speed, accel)`` of 1D numpy arrays of length ``T``.
    """
    v = np.linalg.norm(np.diff(xy, axis=0), axis=1) / DT
    v = np.concatenate([v[:1], v])
    a = np.zeros(len(v))
    if len(v) > 2:
        a[1:-1] = (v[2:] - v[:-2]) / (2 * DT)
        a[0] = (v[1] - v[0]) / DT; a[-1] = (v[-1] - v[-2]) / DT
    return v, a


def _profiles(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive speed and acceleration profiles under ``evaluate.py``'s central-difference convention.

    THE STENCIL IS LOAD-BEARING, and this function used to get it wrong while its
    docstring claimed otherwise. ``derive_4d_state_from_positions`` takes a CENTRAL
    difference of position at interior steps (``masked_first_derivative``), and
    ``_central_derivative`` then differences the speed channel. The old code here took a
    ONE-STEP difference for speed instead. Acceleration was central in both, so the two
    agree on smooth traces and diverge badly on chattering ones -- exactly the traces
    this figure exists to show.

    It mattered most for the curve the figure is least able to afford being wrong
    about. ``TRAC w/o control effort`` rails on its acceleration constraint: under the
    metric stencil its |a| peaks at 5.0004-5.0011 m/s^2 across the three drawn cases,
    never above 5.01, with 73-83% of steps sitting within 1e-3 of the bound. Under the
    one-step stencil the same solution read 7.8-12.4 m/s^2 and appeared to blow through
    a bound it actually respects to solver tolerance. The unprojected rows moved too
    (the cascade's p50 peak falls 218 -> 143) but their message was never in doubt.

    Percentages still must not be read off this figure: ``dt`` here is the nominal 0.04,
    where evaluate.py uses each batch's mean, and the projected rows pile up ON the
    bound where a 1e-5 relative change in dt moves whole percent of the mass across it.
    Figure 4 and the constraints table are the quantitative statements.

    Args:
        xy: Single-trajectory position array of shape ``[T, 2]``.

    Returns:
        Tuple ``(speed, accel)`` of 1D numpy arrays of length ``T``.
    """
    t = torch.as_tensor(np.asarray(xy), dtype=torch.float64).unsqueeze(0)
    mask = torch.ones(t.shape[:2], dtype=torch.bool)
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.losses.physics_regularization import _central_derivative

    state = derive_4d_state_from_positions(t, mask=mask, dt=DT)
    speed = state[..., 3]
    accel = _central_derivative(speed, mask=mask, dt=DT)
    return speed[0].numpy(), accel[0].numpy()


def draw(
    picks: Sequence[tuple[str, float, str]],
    store: dict[str, dict[str, np.ndarray]],
    st: dict[str, Any],
    onestep: bool = False,
    suffix: str = "",
) -> tuple[Path, Path]:
    """Render Figure 1 (qualitative map overlays) and Figure 2 (speed and acceleration profiles).

    Args:
        picks: Ordered sequence of ``(scene_id, ade_xy, tag)`` tuples to plot.
        store: Cached trajectories keyed by ``store[scene_id][method_key]``.
        st: Figure styling dictionary loaded from ``configs/figure_style.yaml``.
        onestep: Whether to use the legacy one-step speed stencil for Figure 2.
        suffix: Optional filename suffix appended to output figure stems.

    Returns:
        Tuple ``(fig1_path, fig2_path)`` of output PDF paths returned by ``paper_style.save``.
    """
    meta = _scene_meta([s for s, _, _ in picks])
    from trac.priors.lanelet_graph import LaneletGraphData
    graphs = {}

    # Ground truth faint, thin and UNDER every method (D7 of figs-cb plan): it is the
    # reference, and drawn on top it hid the lines it is compared with.
    LAYERS = [("prior", "prior", 1.0, 1.0, 3),
              ("trajectron_pp_native", "cvae", 1.0, 1.0, 3),
              ("mtrajrec_strict", "gru_attn", 1.0, 1.0, 3),
              ("ours", "trac", 1.8, 1.0, 4),
              ("gt", "gt", 1.0, 0.5, 2)]

    n = len(picks); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axes = ps.new_figure(1.0, 370, nrows=nrow, ncols=ncol)
    for ax, (sid, ade, tag) in zip(np.ravel(axes), picks):
        d = store.get(sid)
        if d is None:
            ax.axis("off"); continue
        m = meta.get(sid)
        if m and m.get("origin"):
            key = (m["dataset"], m["map_id"])
            if key not in graphs:
                p = MAPS / m["dataset"] / f"{m['map_id']}.json"
                graphs[key] = LaneletGraphData.load_json(p) if p.exists() else None
            g = graphs[key]
            if g is not None:
                ox, oy = float(m["origin"][0]), float(m["origin"][1])
                xs = d["gt"][:, 0]; ys = d["gt"][:, 1]
                pad = 20.0
                xl, xh = xs.min() - pad, xs.max() + pad
                yl, yh = ys.min() - pad, ys.max() + pad
                for rec in g.lanelets.values():
                    if not rec.centerline:
                        continue
                    rel = np.asarray([[p[0] - ox, p[1] - oy] for p in rec.centerline])
                    if ((rel[:, 0] >= xl) & (rel[:, 0] <= xh) &
                            (rel[:, 1] >= yl) & (rel[:, 1] <= yh)).any():
                        ax.plot(rel[:, 0], rel[:, 1], color="#d8d8d8", lw=0.5, zorder=1)
                ax.set_xlim(xl, xh); ax.set_ylim(yl, yh)
        for k, mid, lw, alpha, z in LAYERS:
            if k not in d:
                continue
            ax.plot(d[k][:, 0], d[k][:, 1], color=ps.color(mid), linestyle=ps.linestyle(mid),
                    lw=lw, alpha=alpha, label=ps.label(mid), zorder=z)
        ax.scatter([d["gt"][0, 0]], [d["gt"][0, 1]], s=18, marker="o",
                   facecolor="white", edgecolor="#212121", lw=0.8, zorder=8)
        ax.scatter([d["gt"][-1, 0]], [d["gt"][-1, 1]], s=26, marker="X",
                   color="#212121", zorder=8)
        ax.set_title(f"{_panel_title(tag)}   ADE {ade:.2f} m", fontsize=ps.FONT_PT)
        ax.set_aspect("equal", adjustable="datalim")
        ax.locator_params(nbins=4)
        ax.tick_params(labelsize=ps.FONT_PT)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    h, l = np.ravel(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5)
    f1 = ps.save(fig, OUTDIR, f"fig1_qualitative_overlay{suffix}")

    # ---- Fig 2: speed and acceleration profiles ----
    show = picks[:3]
    fig, axes = ps.new_figure(1.00, 270, nrows=2, ncols=len(show), sharex="col")
    for j, (sid, ade, tag) in enumerate(show):
        d = store.get(sid)
        if d is None:
            continue
        t = np.arange(len(d["gt"])) * DT
        # Compare against the IMPLIED controls of the baselines and of our own
        # unprojected cascade. Every method here produces positions only;
        # differentiating them is what a downstream emissions or comfort model must do,
        # so this is the honest comparison and it shows the problem is not peculiar to
        # the projector. The unregularised projection (`unreg`) is drawn too: it is the
        # ablation that separates "the projection bounds its own state" from "the
        # projected POSITIONS imply bounded controls". Only the control-effort term
        # buys the second, which is the argument the figure has to carry.
        for k, mid, lw, alpha, z in PROFILE_LAYERS:
            if k not in d:
                continue
            v, a = (_profiles_onestep if onestep else _profiles)(d[k])
            # `linestyle` as a KEYWORD: a dash tuple passed positionally is parsed as a
            # format string and rejected.
            axes[0, j].plot(t, v, color=ps.color(mid), linestyle=ps.linestyle(mid), lw=lw,
                            alpha=alpha, zorder=z, label=ps.label(mid))
            axes[1, j].plot(t, a, color=ps.color(mid), linestyle=ps.linestyle(mid), lw=lw,
                            alpha=alpha, zorder=z)
        axes[1, j].axhline(A_BOUND, **BOUND_STYLE)
        axes[1, j].axhline(-A_BOUND, **BOUND_STYLE)
        axes[1, j].set_yscale("symlog", linthresh=A_BOUND, linscale=1.2)
        axes[1, j].set_yticks([-100, -10, 0, 10, 100])
        axes[1, j].set_yticklabels([r"$-10^2$", r"$-10^1$", "0", r"$10^1$", r"$10^2$"])
        axes[0, j].set_title(f"{_panel_title(tag)}  ADE {ade:.2f} m", fontsize=ps.FONT_PT)
        axes[1, j].set_xlabel("t (s)", fontsize=ps.FONT_PT)
        for r in (0, 1):
            axes[r, j].tick_params(labelsize=ps.FONT_PT)
    axes[0, 0].set_ylabel("speed (m/s)", fontsize=ps.FONT_PT)
    axes[1, 0].set_ylabel(r"accel (m/s$^2$)", fontsize=ps.FONT_PT)
    h, l = axes[0, 0].get_legend_handles_labels()
    # ncol=3 groups the six entries the way the figure reads: the de-emphasised
    # baselines on the top row, the emphasised curves below.
    fig.legend(h, l, loc="outside lower center", ncol=3)
    f2 = ps.save(fig, OUTDIR, f"fig2_control_profiles{suffix}")
    return f1, f2


def main() -> None:
    """Select qualitative test cases, load or export trajectories, and render Figures 1 and 2."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true",
                    help="draw from the cached npz without re-running any model")
    ap.add_argument("--onestep-stencil", action="store_true",
                    help="derive speed by one-step difference instead of evaluate.py's "
                         "central difference. Reproduces the figure as it shipped "
                         "before 2026-08-12; see _profiles for why this is wrong. "
                         "Writes to a `_onestep` suffix so it cannot overwrite the "
                         "shipping figures.")
    args = ap.parse_args()
    from trac.utils import load_yaml
    st = load_yaml(str(WS / "configs" / "figure_style.yaml"))
    ps.apply_rc()

    picks = select_cases()
    print("selected cases (percentiles of the reference method's own ADE):")
    for s, a, t in picks:
        print(f"  {t:<6} {s:<16} ADE {a:.3f}")

    if args.use_cache and CACHE.exists():
        z = np.load(CACHE)
        store = {}
        for k in z.files:
            s, f = k.split("|")
            store.setdefault(s, {})[f] = z[k]
    else:
        store = export(picks)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for f in draw(picks, store, st, onestep=args.onestep_stencil,
                  suffix="_onestep" if args.onestep_stencil else ""):
        print("wrote", f)


if __name__ == "__main__":
    main()
