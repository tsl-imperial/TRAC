# TRAC: Per-sequence ground-truth CO2 and acceleration diagnostics for a split.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Per-sequence ground-truth CO2 and acceleration diagnostics for a split.

GT-only: no model, no projection, so this is a few CPU-minutes and can be re-run freely.

WHY. `proxy_metrics.gt_aggregate` is a MEAN over sequences, and only per-trajectory
ERRORS are stored, never per-trajectory GT. So a consistent median-over-median proxy
percentage is not computable from the eval JSONs. This recovers per-sequence GT.

It also measures how much of GT is non-physical. The derived acceleration reaches
32 m/s^2 (3.3 g), which is a finite-differencing artifact on noisy tracked positions,
not vehicle behaviour. VT-Micro already clamps to the ORNL envelope [-1.5, +3.7] m/s^2,
so those steps do not explode the proxy, but they are pinned to the envelope EDGE, which
still inflates GT CO2 above what the vehicle actually did.

The envelope is NOT the physical cutoff. -1.5 m/s^2 is where ORNL's calibration stops,
and real braking passes it constantly, so filtering on the envelope would throw away
legitimate hard braking and bias GT low. The filter here is on a genuinely
non-physical magnitude, reported across candidate thresholds so the choice is evidence-led.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
OUT = WS / "artifacts" / "analysis" / "gt_co2"
DT = 0.04
THRESHOLDS = (5.0, 6.0, 8.0, 10.0, 15.0, 20.0)


def main() -> None:
    """Compute per-sequence ground-truth CO2, TTC, and peak acceleration diagnostics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(WS / "scripts"))
    sys.path.insert(0, str(WS / "src"))
    from trac.data.entry_exit_dataset import (
        EntryExitDataset, resolve_artifact_root, DEFAULT_EGO_HORIZON_S)
    from trac.data.collate import collate_entry_exit_batch
    from trac.models.state_derivation import derive_4d_state_from_positions
    from trac.eval.emissions_vtmicro import compute_emissions_proxy
    from trac.eval.safety_proxies import compute_safety_proxies
    import evaluate as ev
    from torch.utils.data import DataLoader

    src, ts, cp = resolve_artifact_root("artifacts/")
    ds = EntryExitDataset(src, track_store_dir=ts, context_prior_dir=cp, split=args.split,
                          splits_dir="artifacts/splits", max_ego_duration_s=DEFAULT_EGO_HORIZON_S)
    loader = DataLoader(ds, batch_size=32, collate_fn=collate_entry_exit_batch,
                        shuffle=False, num_workers=4)

    co2, peak_a, scene_ids, ttc = [], [], [], []
    with torch.no_grad():
        for bi, b in enumerate(loader):
            gt, mask = b["ego_positions_xy"], b["ego_mask"]
            co2.append(compute_emissions_proxy(gt, dt=DT, mask=mask)["co2_proxy"].cpu().numpy())
            # Same context tensors evaluate.py builds, so GT safety here is the identical
            # quantity the eval records compare against.
            ctx, ctxm = ev._context_batch_tensors(
                b, device=gt.device, dtype=gt.dtype, steps=gt.shape[1], dt=DT)
            ttc.append(compute_safety_proxies(
                gt, ctx, context_masks=ctxm, dt=DT)["min_ttc"].cpu().numpy())
            st = derive_4d_state_from_positions(gt, mask=mask, dt=DT)
            sp = st[..., 3].cpu().numpy()
            mm = mask.cpu().numpy()
            for i in range(gt.shape[0]):
                k = mm[i]
                if k.sum() < 3:
                    peak_a.append(0.0); continue
                s = sp[i][k]
                a = np.zeros(len(s)); a[0] = (s[1]-s[0])/DT; a[-1] = (s[-1]-s[-2])/DT
                a[1:-1] = (s[2:]-s[:-2])/(2*DT)
                peak_a.append(float(np.abs(a).max()))
            sid = b.get("scene_id")
            scene_ids.extend(list(sid) if sid is not None else [None]*gt.shape[0])
            if bi % 20 == 0:
                print(f"  batch {bi}", flush=True)

    co2 = np.concatenate(co2); peak_a = np.asarray(peak_a); ttc = np.concatenate(ttc)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"gt_{args.split}.npz", co2=co2, peak_a=peak_a, min_ttc=ttc)

    print(f"\n=== GT {args.split}: {len(co2)} sequences ===")
    print("CO2  mean=%.1f median=%.1f p99=%.1f max=%.4g" % (
        co2.mean(), np.median(co2), np.percentile(co2, 99), co2.max()))
    print("peak|a| per sequence: median=%.2f p99=%.2f max=%.2f" % (
        np.median(peak_a), np.percentile(peak_a, 99), peak_a.max()))
    print("\n%-10s %8s %8s %10s %10s %9s" % (
        "drop if", "n drop", "% drop", "CO2 mean", "CO2 med", "med shift"))
    print("-" * 60)
    base_med = np.median(co2)
    for t in THRESHOLDS:
        keep = peak_a <= t
        n = int((~keep).sum())
        m = co2[keep]
        print("%-10s %8d %7.2f%% %10.1f %10.1f %8.1f%%" % (
            f"peak|a|>{t}", n, 100*n/len(co2), m.mean(), np.median(m),
            100*(np.median(m)-base_med)/base_med))
    print("\nDropping is TRAJECTORY-level and must be applied to predictions too, so the")
    print("comparison stays paired on the same sequences.")


if __name__ == "__main__":
    main()
