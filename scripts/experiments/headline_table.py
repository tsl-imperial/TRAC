# TRAC: Assemble the full test-split comparison: baselines, cascade stages, projection rows.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Assemble the full test-split comparison: baselines, cascade stages, projection rows.

WHY THIS EXISTS. `artifacts/baselines/comparison_test.json` carries only mean/std of the
six displacement metrics, because `run_baseline_suite._aggregate_seeded` aggregates
`record.metrics` and nothing else. The proxy, physics, and per-trajectory blocks ARE
present on every per-seed eval JSON, they are simply dropped at that aggregation step.
So the downstream-proxy comparison needs no re-evaluation, only re-aggregation from the
per-seed files, which is what this does.

Proxy errors are reported against each row's OWN ground-truth aggregate from the same
record, never a shared constant, so a row can never be compared against another row's GT.

CO2 is reported as both mean and median error. VT-Micro is exp()-based and a single
pathological sequence can carry tens of percent of the total error, so the mean alone
misleads. Where per-trajectory data is present the median comes from it directly.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _roots() -> tuple[Path, Path, Path, Path | None]:
    """Resolve data root directories both in the repository and inside an exported pack.

    This script is the pack's core promise -- that every number in the table recomputes
    from the copied inputs -- so it must find them relative to itself. Detection is by
    content: if an ``eval/`` directory sits beside this script's parent, we are in a pack,
    where baseline and stage records share one flat ``eval/`` dir. Only this script is made
    portable; the figure scripts import the repo package and are not.

    Returns:
        Tuple ``(workspace_root, eval_dir, baselines_dir, pack_root_or_none)``.
    """
    here = Path(__file__).resolve().parent
    pack = here.parent
    if (pack / "eval").is_dir() and (pack / "per_sequence").is_dir():
        return pack, pack / "eval", pack / "eval", pack
    ws = here.parents[1]   # scripts/experiments -> repo root
    return ws, ws / "artifacts" / "eval", ws / "artifacts" / "baselines", None


WS, EVAL, BASE, _PACK = _roots()

# (label, kind, path-stem). kind picks the directory and the seed-glob convention.
BASELINES = [
    ("prior_only", "Prior only"), ("minimum_jerk", "Minimum jerk"),
    ("kalman", "Kalman"), ("residual_mlp", "Residual MLP"),
    ("trajectron_pp_strict", "Trajectron++ (strict)"),
    ("trajectron_pp_native", "Trajectron++ (native)"),
    ("mtrajrec_strict", "MTrajRec (strict)"),
    ("mtrajrec_native", "MTrajRec (native)"),
    ("transformer_interp", "Transformer interp"),
]
# Public-facing method labels. "Cascade" is internal prose for the learned
# Modules 1-3 only and no longer appears in figures or tables; the ablation ladder
# reads Ours / Ours w/o control effort / Ours w/o projection. Config and checkpoint
# names are unchanged -- display strings only, so nothing is re-run.
STAGES = [
    ("module1_stage1", "Module 1"),
    ("module12_stage2_geometric", "Module 1+2"),
    ("module123_stage3", "Module 1+2+3"),
    ("full_cascade_finetune", "Ours w/o projection"),
    ("full_cascade_finetune_projected_cold", "Ours w/o control effort"),
    ("full_cascade_finetune_projected_ce_cold", "Ours"),
]


def _load(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Load JSON payloads for all existing paths in ``paths``.

    Args:
        paths: Sequence of candidate JSON file paths.

    Returns:
        List of parsed JSON dictionaries for files that exist on disk.
    """
    return [json.loads(p.read_text()) for p in paths if p.exists()]


def _seed_records(name: str, directory: Path) -> list[dict[str, Any]]:
    """Load seeded test evaluation records for ``name``, falling back to an unseeded file.

    Args:
        name: Model or stage filename stem.
        directory: Directory containing evaluation JSON files.

    Returns:
        List of parsed evaluation record dictionaries.
    """
    seeded = sorted(directory.glob(f"{name}_seed_*_test.json"))
    if seeded:
        return _load(seeded)
    return _load([directory / f"{name}_test.json"])


def _mean(xs: Sequence[Any]) -> float | None:
    """Compute the arithmetic mean of finite numeric values in ``xs``.

    Args:
        xs: Sequence of candidate metric values.

    Returns:
        Mean value as a float, or ``None`` if no finite numbers are present.
    """
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def _std(xs: Sequence[Any]) -> float | None:
    """Compute the sample standard deviation (ddof=1) of finite numeric values in ``xs``.

    Args:
        xs: Sequence of candidate metric values.

    Returns:
        Sample standard deviation, ``0.0`` for a single value, or ``None`` if empty.
    """
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    if len(xs) < 2:
        return 0.0 if xs else None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _median(xs: Sequence[Any]) -> float | None:
    """Compute the median of finite numeric values in ``xs``.

    Args:
        xs: Sequence of candidate metric values.

    Returns:
        Median value as a float, or ``None`` if no finite numbers are present.
    """
    xs = sorted(x for x in xs if isinstance(x, (int, float)) and math.isfinite(x))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _proxy_pct(
    records: Sequence[dict[str, Any]],
    family: str,
    key: str,
    gt_per_seq: Sequence[float] | None,
    keep_mask: Sequence[bool],
) -> tuple[float | None, float | None]:
    """Compute consistent mean/mean and median/median percentage proxy error against GT.

    Both statistics use the SAME denominator statistic as their numerator: mean error
    over mean GT, median error over median GT. The earlier version divided a median
    error by ``gt_aggregate``, which is a MEAN, giving a mixed statistic that understated
    the median column by ~7% (GT CO2 is right-skewed, mean/median = 1.076). That did not
    change any ranking, because GT is identical across every row, but it is wrong to
    print. Requires per-sequence GT, which the eval JSONs do not store -- only
    per-trajectory ERRORS -- hence ``scripts/experiments/gt_co2_outliers.py``.

    ``keep_mask`` is applied to GT and to every row's errors alike, so the comparison
    stays paired on exactly the same sequences.

    Args:
        records: Per-seed evaluation JSON dictionaries.
        family: Proxy family key (``"emissions"`` or ``"safety"``).
        key: Metric key within the proxy family (e.g. ``"co2_proxy"`` or ``"min_ttc"``).
        gt_per_seq: Per-sequence ground-truth proxy values, or ``None`` if unavailable.
        keep_mask: Boolean mask indicating which sequences to retain.

    Returns:
        Tuple ``(mean_pct_error, median_pct_error)`` averaged across seeds, or ``None`` entries.
    """
    means, medians = [], []
    gt_arr = [g for g, k in zip(gt_per_seq, keep_mask) if k] if gt_per_seq is not None else None
    for d in records:
        fam = (d.get("proxy_metrics") or {}).get(family) or {}
        per_traj = (fam.get("error_per_trajectory") or {}).get(key)
        if not per_traj or gt_arr is None or len(per_traj) != len(keep_mask):
            # Fall back to the record's own aggregates; mean/mean stays valid, and the
            # median is reported as missing rather than as a mixed statistic.
            gt = (fam.get("gt_aggregate") or {}).get(key)
            err = ((fam.get("error") or {}).get("abs_aggregate") or {}).get(key)
            if gt not in (None, 0) and err is not None:
                means.append(100 * err / abs(gt))
            continue
        errs = [e for e, k in zip(per_traj, keep_mask) if k]
        # min_ttc is legitimately undefined (no conflicting agent) on either side. Drop
        # those PAIRWISE so numerator and denominator span the same sequences.
        pairs = [(abs(e), abs(g)) for e, g in zip(errs, gt_arr)
                 if isinstance(e, (int, float)) and math.isfinite(e)
                 and isinstance(g, (int, float)) and math.isfinite(g)]
        if not pairs:
            continue
        e_vals = [p[0] for p in pairs]
        g_vals = [p[1] for p in pairs]
        gm, gmed = _mean(g_vals), _median(g_vals)
        if gm:
            means.append(100 * _mean(e_vals) / gm)
        if gmed:
            medians.append(100 * _median(e_vals) / gmed)
    return _mean(means), _mean(medians)


def _row(
    label: str,
    records: Sequence[dict[str, Any]],
    gt: dict[str, Any],
    keep: Sequence[bool],
) -> dict[str, Any] | None:
    """Aggregate displacement, physics, and proxy metrics into a single table row dictionary.

    Args:
        label: Display label for the table row.
        records: List of per-seed evaluation JSON dictionaries.
        gt: Dictionary of per-sequence ground-truth arrays loaded from ``gt_<split>.npz``.
        keep: Boolean sequence retention mask applied consistently across metrics.

    Returns:
        Row summary dictionary, or ``None`` if ``records`` is empty.
    """
    if not records:
        return None
    met = [d.get("metrics") or {} for d in records]
    phys = [d.get("physics_metrics") or {} for d in records]
    co2_mean, co2_med = _proxy_pct(records, "emissions", "co2_proxy", gt.get("co2"), keep)
    ttc_mean, ttc_med = _proxy_pct(records, "safety", "min_ttc", gt.get("min_ttc"), keep)
    return {
        "label": label,
        "n": len(records),
        "ade": _mean([m.get("ade_xy") for m in met]),
        "ade_sd": _std([m.get("ade_xy") for m in met]),
        "rmse_v": _mean([m.get("rmse_v") for m in met]),
        "rmse_th": _mean([m.get("rmse_theta") for m in met]),
        "co2": co2_mean, "co2_med": co2_med,
        "ttc": ttc_mean, "ttc_med": ttc_med,
        "ineq": _mean([p.get("inequality_constraint") for p in phys]),
        "harsh": _mean([
            ((d.get("proxy_metrics") or {}).get("safety") or {}).get("aggregate", {}).get("harsh_brake_events")
            for d in records]),
    }


def main() -> None:
    """Parse CLI arguments, aggregate baseline and stage records, and print the headline table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--drop-peak-accel", type=float, default=None, metavar="MPS2",
                    help="Drop sequences whose GT peak |a| exceeds this (non-physical, "
                         "finite-differencing artifacts). Applied to GT and to every "
                         "row alike. Measured effect on GT CO2 is under 0.2%%.")
    ap.add_argument("--json-out", default=None, help="Also write the table as JSON")
    args = ap.parse_args()

    gt_path = ((_PACK / f"gt_{args.split}.npz") if _PACK
               else WS / "artifacts" / "analysis" / "gt_co2" / f"gt_{args.split}.npz")
    gt, keep, n_drop = {}, None, 0
    if gt_path.exists():
        z = np.load(gt_path)
        gt = {k: z[k].tolist() for k in z.files}
        n = len(gt["co2"])
        if args.drop_peak_accel is not None and "peak_a" in gt:
            keep = [a <= args.drop_peak_accel for a in gt["peak_a"]]
            n_drop = keep.count(False)
        else:
            keep = [True] * n
    else:
        raise SystemExit(f"missing {gt_path}; run gt_co2_outliers.py --split {args.split}")

    print(f"split={args.split}  sequences={len(keep)}  dropped={n_drop}"
          + (f" (GT peak|a| > {args.drop_peak_accel})" if args.drop_peak_accel else ""))
    print()
    rows = []
    for name, label in BASELINES:
        rows.append(_row(label, _seed_records(name, BASE), gt, keep))
    rows.append(None)  # separator
    for name, label in STAGES:
        rows.append(_row(label, _seed_records(name, EVAL), gt, keep))

    def f(v: float | None, n: int = 4) -> str:
        """Format an optional float to ``n`` decimal places or a missing-value placeholder.

        Args:
            v: Metric value to format, or ``None``.
            n: Number of decimal places.

        Returns:
            Formatted numeric string or ``"  --  "`` when ``v`` is ``None``.
        """
        return "  --  " if v is None else f"{v:.{n}f}"

    hdr = ("%-36s %2s %17s %8s %8s %10s %10s %9s %9s"
           % ("row", "n", "ADE", "rmse_v", "rmse_th", "CO2 mean%", "CO2 med%", "TTC mean%", "ineq"))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r is None:
            print("-" * len(hdr))
            continue
        ade = "  --  " if r["ade"] is None else (
            f"{r['ade']:.4f} +/-{r['ade_sd']:.4f}" if r["ade_sd"] else f"{r['ade']:.4f}")
        print("%-36s %2d %17s %8s %8s %10s %10s %9s %9s"
              % (r["label"], r["n"], ade, f(r["rmse_v"]), f(r["rmse_th"]),
                 f(r["co2"], 1), f(r["co2_med"], 1), f(r["ttc"], 1), f(r["ineq"])))
    print()
    print("CO2/TTC are |pred - GT| as a %% of each row's OWN ground-truth aggregate.")
    print("ineq = physics_metrics.inequality_constraint (bound-violation magnitude, 0 is clean).")
    print("NOTE: physics_metrics.max_* are excluded — evaluate.py divides the physics")
    print("accumulator by n_batches, so every max_* is a MEAN OVER BATCHES of per-batch")
    print("maxima, neither a max nor a per-sequence mean. Use the per-sequence dump instead.")


if __name__ == "__main__":
    main()
