# TRAC: Score the per-channel sweep against ground truth by distribution distance.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Score the per-channel sweep against ground truth by distribution distance.

EMPIRICAL, not parametric. An earlier version fitted normals; that was dropped
because a normal captures only location and spread and is therefore blind to the
heavy tail, which is precisely where the failure lives: the unregularised solution
rails at its bounds (65.2% of steps at a_max on val) without shifting its mean much,
so a fitted normal would barely notice the pathology it is meant to detect. Checked
directly -- two distributions with identical mean and sd but different tails score
JS = 0.1079 empirically and ~0 under a normal fit.

Reported per channel, on SIGNED per-step a and omega:

  * JS(GT, pred) -- Jensen-Shannon, in bits, 0 = identical. SYMMETRIC, so the
    GT-vs-pred ordering is moot for this number. Primary selection metric.
  * KL(GT || pred) -- directed, in bits. This is where the ordering earns its keep:
    it punishes the reconstruction for putting too little mass where ground truth
    has it, i.e. over-smoothing. Read alongside JS, not instead of it.

Histogram JS depends on binning, so each is reported at three bin counts. If a cell's
ranking changes across them, the difference is not real and should not decide the
weight. Bins are shared between GT and prediction and span their combined support;
counts are epsilon-smoothed so the directed KL stays finite where a bin is empty
(without that, KL is +inf the moment prediction misses any bin GT occupies).

Tolerates a partial npz: cells the run has not reached yet are skipped, so this can
be run against results while the sweep is still going.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[3]
OUT = WS / "artifacts" / "analysis" / "control_effort_sweep"
EPS = 1e-12
BIN_COUNTS = (100, 200, 400)


def _shared_hist(
    a: np.ndarray,
    b: np.ndarray,
    bins: int,
    q: float = 99.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalised, epsilon-smoothed histograms of ``a`` and ``b`` on shared bins.

    Support is the pooled q-th percentile range, NOT the pooled min/max, and values
    outside it are clipped into the edge bins rather than dropped (so both sides stay
    proper distributions and no mass is silently lost).

    Using min/max was actively misleading on the yaw channel. GT yaw still reaches
    39.22 rad/s after the 0.05 m/s gate, so a full-range support put ~all mass in two
    or three central bins and the resulting JS measured the width of the outlier range
    instead of the shape of the bulk. The symptom was JS@100=0.2293 vs JS@200=0.4261
    for the same cell, a near-doubling from binning alone. Acceleration was much less
    affected (max 32.1 but a far tighter bulk), which is why only yaw looked unstable.

    Args:
        a: First 1D sample array.
        b: Second 1D sample array.
        bins: Number of histogram bins spanning the shared support.
        q: Percentile of pooled absolute values used to cap the support.

    Returns:
        Tuple ``(P, Q)`` of normalised, epsilon-smoothed discrete probability distributions.
    """
    pooled = np.concatenate([a, b])
    hi = float(np.percentile(np.abs(pooled), q))
    lo = -hi if min(a.min(), b.min()) < 0 else 0.0
    a = np.clip(a, lo, hi)
    b = np.clip(b, lo, hi)
    edges = np.linspace(lo, hi, bins + 1)
    P = np.histogram(a, edges)[0].astype(float)
    Q = np.histogram(b, edges)[0].astype(float)
    P = P / P.sum() + EPS
    Q = Q / Q.sum() + EPS
    return P / P.sum(), Q / Q.sum()


def _kl(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute the discrete Kullback-Leibler divergence ``KL(P || Q)`` in bits.

    Args:
        P: Reference discrete probability distribution.
        Q: Approximating discrete probability distribution.

    Returns:
        Scalar KL divergence in bits.
    """
    return float(np.sum(P * np.log2(P / Q)))


def js(a: np.ndarray, b: np.ndarray, bins: int) -> float:
    """Compute Jensen-Shannon divergence in bits between two empirical distributions.

    Args:
        a: First 1D sample array.
        b: Second 1D sample array.
        bins: Number of shared histogram bins.

    Returns:
        Symmetric Jensen-Shannon divergence in bits, bounded in ``[0, 1]``.
    """
    P, Q = _shared_hist(a, b, bins)
    M = 0.5 * (P + Q)
    return 0.5 * _kl(P, M) + 0.5 * _kl(Q, M)


def kl_directed(gt: np.ndarray, pred: np.ndarray, bins: int) -> float:
    """Compute directed ``KL(GT || pred)`` in bits, penalising missing mass.

    Args:
        gt: Ground-truth 1D sample array.
        pred: Predicted 1D sample array.
        bins: Number of shared histogram bins.

    Returns:
        Directed KL divergence in bits.
    """
    P, Q = _shared_hist(gt, pred, bins)
    return _kl(P, Q)


def main() -> None:
    """Load the sweep archive and print empirical distribution and proxy score tables."""
    d = np.load(OUT / "sweep_raw.npz")
    # Derived from the npz, not hardcoded, so newly probed cells appear without an
    # edit here. Ordered: ref, then acceleration cells, then yaw cells by weight.
    present = {k.split("|")[0] for k in d.files} - {"GT"}

    def _order(r: str) -> tuple[int, float]:
        """Return a sort key ordering ref first, then accel cells, then yaw cells.

        Args:
            r: Sweep cell identifier string.

        Returns:
            Sort key tuple ``(group_index, numeric_weight)``.
        """
        if r == "ref": return (0, 0.0)
        return (1, float(r[1:])) if r.startswith("a") else (2, float(r[1:]))
    rows = sorted(present, key=_order)
    gt_a, gt_w = d["GT|a"], d["GT|w"]

    def describe(x: np.ndarray) -> str:
        """Format summary statistics for a 1D signed control array.

        Args:
            x: 1D array of signed control values.

        Returns:
            Formatted summary string with mean, standard deviation, p99, and max.
        """
        return "mean=%+.4f sd=%.4f p99=%.3f max=%.2f" % (
            np.mean(x), np.std(x), np.percentile(np.abs(x), 99), np.abs(x).max())

    print("GROUND TRUTH, signed per-step")
    print("  a      %s" % describe(gt_a))
    print("  omega  %s" % describe(gt_w))
    print("  n steps: a=%d  omega=%d\n" % (len(gt_a), len(gt_w)))

    for label, gt, key in (("ACCELERATION", gt_a, "a"), ("YAW RATE", gt_w, "w")):
        hdr = ("%-6s %8s | %8s %8s %8s | %8s %8s %8s | %9s %8s"
               % ("cell", "ADE", "JS@100", "JS@200", "JS@400",
                  "KL@100", "KL@200", "KL@400", "mean|.|", "sd"))
        print("=== %s ===" % label)
        print(hdr); print("-" * len(hdr))
        for r in rows:
            x = d[f"{r}|{key}"]
            print("%-6s %8.4f | %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f | %9.4f %8.4f"
                  % (r, float(np.mean(d[f"{r}|ade"])),
                     *[js(gt, x, b) for b in BIN_COUNTS],
                     *[kl_directed(gt, x, b) for b in BIN_COUNTS],
                     float(np.mean(np.abs(x))), float(np.std(x))))
        # GT row for reference: what we are trying to match.
        print("%-6s %8s | %8s %8s %8s | %8s %8s %8s | %9.4f %8.4f"
              % ("GT", "--", "--", "--", "--", "--", "--", "--",
                 float(np.mean(np.abs(gt))), float(np.std(gt))))
        if rows:
            best = min(rows, key=lambda r: js(gt, d[f"{r}|{key}"], 200))
            stable = all(min(rows, key=lambda r: js(gt, d[f"{r}|{key}"], b)) == best
                         for b in BIN_COUNTS)
            print("  best by JS@200: %s%s"
                  % (best, "" if stable else "  <-- WARNING: ranking changes with binning"))
        print()

    # Downstream proxies, as percentage error against GT on the same sequences.
    # Mean AND median, because the mean is not robust here. VT-Micro is exp(), so a
    # single pathological sequence can dominate: at w_yaw=0.3 one sequence carried 46%
    # of the total CO2 error with an absolute error of 2.5e7 against a GT max of 3e4,
    # dragging the mean to 462% while the median sat at 179.2%, indistinguishable from
    # its neighbours. Read the median unless you have checked the tail.
    print("=== DOWNSTREAM PROXIES (%% error vs GT) ===")
    print("%-6s %12s %12s %12s %12s %10s"
          % ("cell", "CO2 mean%", "CO2 med%", "TTC mean%", "TTC med%", "CO2 top1"))
    print("-" * 70)
    for r in rows:
        out, top1 = ["%-6s" % r], None
        for k in ("co2", "ttc"):
            if f"{r}|{k}" in d and f"GT|{k}" in d:
                p, g = d[f"{r}|{k}"], d[f"GT|{k}"]
                n = min(len(p), len(g))
                p, g = p[:n], g[:n]
                # min_ttc is +inf for sequences with no conflicting agent, which is a
                # legitimate value, not a failure. Averaging it unmasked gives nan for
                # the whole column, so drop those rows on BOTH sides together and keep
                # the comparison paired.
                ok = np.isfinite(p) & np.isfinite(g)
                if not ok.any():
                    out.append("%12s %12s" % ("--", "--"))
                    continue
                dd = np.abs(p[ok] - g[ok])
                gg = np.abs(g[ok])
                out.append("%12.1f" % (100 * dd.mean() / max(gg.mean(), 1e-9)))
                out.append("%12.1f" % (100 * np.median(dd) / max(np.median(gg), 1e-9)))
                if k == "co2":
                    # Share of the total error carried by the single worst sequence.
                    # Above ~10% the mean column is describing one trajectory.
                    top1 = 100 * dd.max() / max(dd.sum(), 1e-9)
            else:
                out.append("%12s %12s" % ("--", "--"))
        print(" ".join(out) + ("%10.1f%%" % top1 if top1 is not None else "%10s" % "--"))

    print("\nJS and KL in bits, 0 = identical, lower is better.")
    print("JS is symmetric; KL(GT||pred) is the directed read that penalises over-smoothing.")


if __name__ == "__main__":
    main()
