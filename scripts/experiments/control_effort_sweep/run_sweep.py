# TRAC: Per-channel control-effort sweep on val. ONE projector alive at a time.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Per-channel control-effort sweep on val. ONE projector alive at a time.

Sweeps each channel independently, holding the other at zero, because the channels
were measured to be near-independent: w_accel=3 moves mean |omega| by ~1% and
w_yaw=3 moves mean |a| by ~0.6%. A full grid would spend 9 cells to learn what 6
already say.

MEMORY DISCIPLINE -- this is the whole reason the script is shaped this way.
An earlier version built all seven projectors up front and looped cells INSIDE the
batch loop, to reuse a single forward pass. Each CasADiUnicycleProjector lazily
spawns its own ProcessPoolExecutor, so that was 7 pools x 12 workers = 84 workers
against a documented ~2 GB/worker floor, roughly 168 GB before a single solve. It
took the box to 0 available and forced a restart. LIVING_MEMORY.md records that even
the CORRECT single-projector path peaks near 208 GB of a 251 GB ceiling at 32
workers, so there was never a worker count that made the 7-pool shape fit.

So: cells loop OUTER, one projector is built and close()d per cell, and the cost is
seven forward passes instead of one. The forward pass is minutes and projection
dominates, so that trade was worthless in the first place.

The MemAvailable guard below is a fail-fast, not a fix. It aborts cleanly with
partial results on disk instead of riding into the ceiling and taking the box down.

Stores SIGNED per-step a and omega, not magnitudes. The scoring is empirical histogram
JS, and the sign carries real information there: railing at +a_max and at -a_max are
different failures, and folding to magnitude would hide the asymmetry between them.

MUST keep the __main__ guard -- the projector uses a spawn pool and every worker
re-imports this module.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent          # scripts/experiments/control_effort_sweep
OUT = WS / "artifacts" / "analysis" / "control_effort_sweep"
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))

DT = 0.04
YAW_GATE = 0.05      # matches the metric default; below this heading is undefined
# Abort below this much MemAvailable. Set well UNDER the expected normal peak, not
# near it: LIVING_MEMORY.md records a 32-worker eval peaking at ~208 GB of 251, i.e.
# ~43 GB still available at the healthy peak. A floor of 40 would fire on a perfectly
# fine run. 20 GB sits clear of that peak and still leaves room to abort cleanly.
MEM_FLOOR_GB = 20.0
# (w_accel, w_yaw). The other channel is held at 0 so each sweep isolates one effect.
CELLS = {
    "ref":  (0.0, 0.0),
    "a1":   (1.0, 0.0), "a3": (3.0, 0.0), "a5": (5.0, 0.0),
    "w0.1": (0.0, 0.1), "w0.3": (0.0, 0.3), "w0.5": (0.0, 0.5),
    # Extended after the first pass. Selection is on JS, NOT on matching mean|omega|:
    # GT yaw still carries stationary-heading outliers up to 39.22 rad/s (against a
    # 0.7854 bound) which inflate its mean and sd but not the clipped-support JS, so
    # mean-matching would bias toward under-regularising. JS was still falling at 0.5
    # (0.0638 -> 0.0324 -> 0.0234), so probe further out.
    "w1": (0.0, 1.0),
    # JOINT confirmation of the selected pair. Every other cell varies ONE channel
    # with the other at zero, so this is the first cell that is actually the shipping
    # configuration. Independence measured strongly (w0.5 moves mean|a| by 0.8%,
    # a5 moves yaw JS by 8%) but the pair we ship should be measured, not inferred.
    "joint": (3.0, 0.5),
}


def mem_available_gb() -> float:
    """Read available system RAM in GiB from ``/proc/meminfo``.

    Returns:
        Available memory in GiB, or ``inf`` if ``MemAvailable`` is absent.
    """
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576
    return float("inf")


def check_mem(where: str) -> float:
    """Verify available RAM exceeds ``MEM_FLOOR_GB`` and abort early if not.

    Args:
        where: Context label describing the current cell and batch for error messages.

    Returns:
        Available memory in GiB when above the safety floor.
    """
    avail = mem_available_gb()
    if avail < MEM_FLOOR_GB:
        raise MemoryError(
            f"MemAvailable {avail:.1f} GB < floor {MEM_FLOOR_GB} GB at {where}. "
            "Aborting with partial results rather than exhausting the box."
        )
    return avail


def signed_profiles(
    xy: torch.Tensor,
    mask: torch.Tensor,
    dt: float = DT,
    gate: float = YAW_GATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute signed per-step acceleration (all valid steps) and yaw rate (moving steps only).

    Args:
        xy: Trajectory position tensor ``[B, T, 2]``.
        mask: Boolean validity mask ``[B, T]``.
        dt: Timestep duration in seconds.
        gate: Minimum speed threshold in m/s required to include yaw-rate samples.

    Returns:
        Tuple ``(accel, omega)`` of 1D numpy arrays of pooled signed control samples.
    """
    from trac.models.state_derivation import derive_4d_state_from_positions

    st = derive_4d_state_from_positions(xy, mask=mask, dt=dt)
    th = st[..., 2].detach().cpu().numpy()
    sp = st[..., 3].detach().cpu().numpy()
    mm = mask.detach().cpu().numpy()
    accs, omgs = [], []
    for i in range(xy.shape[0]):
        k = mm[i]
        if k.sum() < 3:
            continue
        s = sp[i][k]
        t = np.unwrap(th[i][k])
        a = np.zeros(len(s)); a[0] = (s[1] - s[0]) / dt; a[-1] = (s[-1] - s[-2]) / dt
        a[1:-1] = (s[2:] - s[:-2]) / (2 * dt)
        w = np.zeros(len(t)); w[0] = (t[1] - t[0]) / dt; w[-1] = (t[-1] - t[-2]) / dt
        w[1:-1] = (t[2:] - t[:-2]) / (2 * dt)
        accs.append(a)
        mv = s > gate
        if mv.any():
            omgs.append(w[mv])
    return (np.concatenate(accs) if accs else np.zeros(0),
            np.concatenate(omgs) if omgs else np.zeros(0))


def main() -> None:
    """Run the resumable validation-split per-channel control-effort sweep and save results."""
    import evaluate as ev
    from trac.utils import load_yaml
    from trac.data.entry_exit_dataset import (
        EntryExitDataset, resolve_artifact_root, DEFAULT_EGO_HORIZON_S)
    from trac.data.collate import collate_entry_exit_batch
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.optim.unicycle_projector import CasADiUnicycleProjector
    from trac.eval.emissions_vtmicro import compute_emissions_proxy
    from trac.eval.safety_proxies import compute_safety_proxies
    from torch.utils.data import DataLoader

    cfg = load_yaml(str(HERE / "base.yaml"))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    src, ts, cp = resolve_artifact_root("artifacts/")
    ds = EntryExitDataset(src, track_store_dir=ts, context_prior_dir=cp, split="val",
                          splits_dir="artifacts/splits",
                          max_ego_duration_s=DEFAULT_EGO_HORIZON_S)
    model = ev._build_model(cfg); ev._load_checkpoint(model, cfg, dev)
    model.to(dev).eval()

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "sweep_raw.npz"

    # RESUMABLE. Each cell is an independent projection over the same val set, so a
    # cell already present in the npz never needs recomputing. This exists because the
    # sweep is long enough that it will be interrupted, and re-running finished cells
    # is pure waste of a scarce resource (one projection job at a time, box-wide).
    flat, gt_done = {}, False
    if out.exists():
        with np.load(out) as prev:
            flat = {k: prev[k] for k in prev.files}
        done = sorted({k.split("|")[0] for k in flat})
        gt_done = "GT|a" in flat
        print(f"resuming: {len(flat)} arrays already present for {done}", flush=True)

    todo = [(c, w) for c, w in CELLS.items() if f"{c}|ade" not in flat]
    if not todo:
        print("all cells already present, nothing to do")
        return
    print("cells to run:", [c for c, _ in todo], flush=True)

    for ci, (cell, (wa, wy)) in enumerate(todo, 1):
        print(f"\n=== cell {ci}/{len(todo)}: {cell} (w_a={wa}, w_omega={wy}) "
              f"| MemAvailable {mem_available_gb():.0f} GB ===", flush=True)
        loader = DataLoader(ds, batch_size=32, collate_fn=collate_entry_exit_batch,
                            shuffle=False, num_workers=4)
        # ONE projector, ONE pool. Closed before the next cell is built.
        projector = CasADiUnicycleProjector(control_effort_weight_accel=wa,
                                            control_effort_weight_yaw=wy,
                                            one_step_bounds="none")
        acc = {n: [] for n in ("ade", "co2", "co2gt", "ttc", "ttcgt", "a", "w")}
        gt_acc = {n: [] for n in ("co2", "ttc", "a", "w")}
        try:
            with torch.no_grad():
                for bi, b in enumerate(loader):
                    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                    gt, prior, mask = b["ego_positions_xy"], b["ego_prior_xy"], b["ego_mask"]
                    pred = ev._forward_batch(model, b, cfg["model_name"])
                    pre = derive_4d_state_from_positions(pred, mask=mask, dt=DT)
                    init = derive_4d_state_from_positions(prior, mask=mask, dt=DT)
                    idx = torch.arange(pred.shape[0], device=dev); last = mask.sum(1) - 1
                    ctx, ctxm = ev._context_batch_tensors(
                        b, device=dev, dtype=pred.dtype, steps=pred.shape[1], dt=DT)

                    r = projector.project(pre, mask=mask, start_state=pre[idx, 0],
                                          end_state=pre[idx, last], dt=DT, init_state=init)
                    xy = r.projected_state[..., :2].to(dev)

                    acc["ade"].append((((xy - gt).norm(dim=-1) * mask).sum(1)
                                       / mask.sum(1).clamp_min(1)).cpu().numpy())
                    acc["co2"].append(compute_emissions_proxy(xy, dt=DT, mask=mask)["co2_proxy"].cpu().numpy())
                    acc["ttc"].append(compute_safety_proxies(xy, ctx, context_masks=ctxm, dt=DT)["min_ttc"].cpu().numpy())
                    a_, w_ = signed_profiles(xy, mask)
                    acc["a"].append(a_); acc["w"].append(w_)

                    if not gt_done:  # GT is cell-independent; compute it once
                        gt_acc["co2"].append(compute_emissions_proxy(gt, dt=DT, mask=mask)["co2_proxy"].cpu().numpy())
                        gt_acc["ttc"].append(compute_safety_proxies(gt, ctx, context_masks=ctxm, dt=DT)["min_ttc"].cpu().numpy())
                        ga, gw = signed_profiles(gt, mask)
                        gt_acc["a"].append(ga); gt_acc["w"].append(gw)

                    if bi % 10 == 0:
                        print(f"  batch {bi}  mem {check_mem(f'{cell} b{bi}'):.0f} GB", flush=True)
        finally:
            projector.close()   # tear the pool down before the next cell exists
            del projector, loader
            gc.collect()

        for n, chunks in acc.items():
            if chunks:
                flat[f"{cell}|{n}"] = np.concatenate(chunks)
        if not gt_done:
            for n, chunks in gt_acc.items():
                flat[f"GT|{n}"] = np.concatenate(chunks)
            gt_done = True
        # Write after every cell so a later failure still leaves usable results.
        np.savez_compressed(out, **flat)
        print(f"  [{cell}] done, ADE={float(np.mean(flat[f'{cell}|ade'])):.4f}, "
              f"saved {len(flat)} arrays, mem {mem_available_gb():.0f} GB", flush=True)

    print("done ->", out)


if __name__ == "__main__":
    main()
