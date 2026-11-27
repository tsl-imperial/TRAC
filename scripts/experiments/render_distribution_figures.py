# TRAC: Figures 3 and 6: per-sequence ADE distribution, and ADE against manoeuvre duration.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Figures 3 and 6: per-sequence ADE distribution, and ADE against manoeuvre duration.

Both need per-sequence ADE, which no eval run produced until
`scripts/experiments/dump_per_sequence.py` was added -- `aggregate_stagewise` and
`run_baseline_suite` never pass `per_sequence_path`, so `case_ids` came out empty and
only aggregates existed.

Fig 3 replaces "mean +/- std" with the whole distribution. Mean ADE hides which method
fails and how badly: two methods with the same mean can have completely different tails,
and the tail is what a reviewer of a safety-adjacent reconstruction actually cares about.

Fig 6 is the honest scaling story. Reconstruction from boundary conditions alone must
get harder as the unobserved interval grows, and a paper that does not show this invites
the question. Binned medians with an interquartile band, not a scatter, because 3214
points overplot into a blob.

PDF is the deliverable (vector, for LaTeX). A PNG copy is written alongside purely so
the figure can be eyeballed without opening a viewer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = Path(__file__).resolve().parents[2]
PS = WS / "artifacts" / "per_sequence"
OUTDIR = WS / "artifacts" / "figures"
DT = 0.04
sys.path.insert(0, str(WS / "src"))
import trac.visualization.paper_style as ps  # noqa: E402

# (file stem, method id in paper_style.METHODS). Ordered worst-to-best so the legend
# reads down to the proposed method.
# Legend labels are ARCHITECTURE names, not system names: the manuscript presents
# these as architecture-named baselines inspired by Trajectron++ and MTrajRec and
# cites those systems in prose only. The config/checkpoint keys
# (trajectron_pp_native, mtrajrec_strict) are unchanged -- this is a display
# string change, so no model is re-run and no artifact is invalidated.
ROWS = [
    ("prior_only", "prior"),
    ("minimum_jerk", "min_jerk"),
    ("trajectron_pp_native", "cvae"),
    ("mtrajrec_strict", "gru_attn"),
    ("full_cascade_finetune", "trac_noproj"),
    ("full_cascade_finetune_projected_ce_cold", "trac"),
]


def _style() -> dict[str, Any]:
    """Load figure styling configuration from ``configs/figure_style.yaml``.

    Returns:
        Parsed YAML dictionary of marker, colour, and layout parameters.
    """
    from trac.utils import load_yaml
    return load_yaml(str(WS / "configs" / "figure_style.yaml"))


def _load(stem: str) -> dict[str, Any] | None:
    """Load the per-sequence column dictionary for a method on the test split.

    Args:
        stem: Method filename stem (without ``_test.json``).

    Returns:
        Parsed ``columns`` dictionary, or ``None`` if the dump file does not exist.
    """
    p = PS / f"{stem}_test.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["columns"]


def fig_ade_cdf(st: dict[str, Any]) -> Path:
    """Render Figure 3 showing the empirical CDF of per-sequence ADE across methods.

    Args:
        st: Figure styling dictionary loaded by ``_style``.

    Returns:
        Output path returned by ``paper_style.save``.
    """
    fig, ax = ps.new_figure(0.49, 273)
    n_missing = []
    for stem, m in ROWS:
        col = _load(stem)
        if col is None:
            n_missing.append(stem); continue
        a = np.sort(np.asarray(col["ade_xy"], dtype=float))
        a = a[np.isfinite(a)]
        ax.plot(a, np.arange(1, len(a) + 1) / len(a), color=ps.color(m),
                linestyle=ps.linestyle(m), lw=st["markers"]["linewidth"], label=ps.label(m))
    ax.set_xscale("log")
    ax.set_xlabel("per-sequence ADE (m, log)", fontsize=ps.FONT_PT)
    ax.set_ylabel("cumulative fraction", fontsize=ps.FONT_PT)
    ax.set_ylim(0, 1.02)
    ax.tick_params(labelsize=ps.FONT_PT)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, handlelength=1.5, columnspacing=1.0)
    ax.grid(alpha=0.25, lw=0.4)
    if n_missing:
        print("  fig3 missing rows:", n_missing)
    return ps.save(fig, OUTDIR, "fig3_ade_cdf")


def fig_ade_vs_duration(st: dict[str, Any]) -> Path:
    """Render Figure 6 showing binned median ADE and IQR bands versus manoeuvre duration.

    Args:
        st: Figure styling dictionary loaded by ``_style``.

    Returns:
        Output path returned by ``paper_style.save``.
    """
    fig, ax = ps.new_figure(0.49, 273)
    edges = np.array([0, 4, 8, 12, 16, 20, 30, 45, 60])
    centres = 0.5 * (edges[:-1] + edges[1:])
    # TRAC against the two learned baselines. "TRAC w/o projection" is deliberately NOT
    # here: its median tracks the projected one almost exactly in this view (projection
    # moves physical plausibility, not accuracy), so the curve added a line to the legend
    # without adding information. The unprojected row still appears in fig 3, where the
    # full distribution does separate them.
    SHOWN = ("trac", "cvae", "gru_attn")
    for stem, m in ROWS:
        if m not in SHOWN:
            continue
        col = _load(stem)
        if col is None:
            continue
        a = np.asarray(col["ade_xy"], dtype=float)
        dur = np.asarray(col["steps"], dtype=float) * DT
        med, lo, hi, xs = [], [], [], []
        for i in range(len(edges) - 1):
            mk = (dur >= edges[i]) & (dur < edges[i + 1]) & np.isfinite(a)
            if mk.sum() < 20:              # do not draw a median from a handful of cases
                continue
            med.append(np.median(a[mk])); lo.append(np.percentile(a[mk], 25))
            hi.append(np.percentile(a[mk], 75)); xs.append(centres[i])
        # Band for EVERY row, not just ours. Showing the spread for one method and bare
        # medians for the others invites the reading that only ours has variance. Low
        # alpha so three overlapping bands stay legible; explicit zorder so every median
        # line sits above every band rather than depending on ROWS order.
        ax.fill_between(xs, lo, hi, color=ps.color(m), alpha=0.15, lw=0, zorder=2)
        ax.plot(xs, med, color=ps.color(m), linestyle=ps.linestyle(m), marker=ps.marker(m),
                lw=st["markers"]["linewidth"], ms=st["markers"]["size"], label=ps.label(m),
                zorder=3)
    ax.set_xlabel("manoeuvre duration (s)", fontsize=ps.FONT_PT)
    ax.set_ylabel("median ADE (m)", fontsize=ps.FONT_PT)
    ax.tick_params(labelsize=ps.FONT_PT)
    ps.pick_legend_loc(ax)
    ax.grid(alpha=0.25, lw=0.4)
    return ps.save(fig, OUTDIR, "fig6_ade_vs_duration")


def main() -> None:
    """Generate Figures 3 and 6 and print per-sequence ADE percentile summaries."""
    st = _style()
    ps.apply_rc()
    for f in (fig_ade_cdf(st), fig_ade_vs_duration(st)):
        print("wrote", f)
    # Quote-able numbers so captions do not have to be read off the plot.
    print("\nper-sequence ADE percentiles (test):")
    print("  %-38s %8s %8s %8s %8s" % ("row", "p50", "p75", "p90", "p99"))
    for stem, m in ROWS:
        col = _load(stem)
        if col is None:
            continue
        a = np.asarray(col["ade_xy"], dtype=float); a = a[np.isfinite(a)]
        print("  %-38s %8.3f %8.3f %8.3f %8.3f" % (
            ps.label(m), *[np.percentile(a, q) for q in (50, 75, 90, 99)]))


if __name__ == "__main__":
    main()
