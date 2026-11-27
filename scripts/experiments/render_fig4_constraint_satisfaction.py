# TRAC: Figure 4: constraint satisfaction against swept bound, TEST split, all six rows.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Figure 4: constraint satisfaction against swept bound, TEST split, all six rows.

Figure 4's job changed. It used to compare ground truth against two projection variants
on val, as a companion to the (now dropped) weight-selection figure. It is now the
whole-split physical-plausibility figure, so it has to carry the actual claim: EVERY
position-only method produces kinematically infeasible implied controls, and the
control-effort projection is the one that matches ground truth.

Why a swept bound rather than a bar chart of violation rates. A single "fraction over
5 m/s^2" is a statement about one threshold, and a reader cannot tell whether a method
misses by a hair or by an order of magnitude. The curve shows the whole distribution and
makes two things visible that a table cannot: the baselines saturate far below 1.0 well
inside the plotted range, and GROUND TRUTH itself does not satisfy arbitrarily tight
bounds, so "violates the bound" is a threshold choice rather than a clean binary.

The unregularised projection is drawn thin on purpose. It is not a competitor;
it is there to show the bang-bang failure, a curve that is flat and low and then jumps
almost vertically at the enforced bound because the solver parks mass exactly on its own
constraint. That vertical jump IS the railing.

Reads only `artifacts/analysis/constraint_satisfaction/curves_test.json` (~40 KB), so the
figure regenerates with no per-step arrays and no models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "src"))
import trac.visualization.paper_style as ps  # noqa: E402

CURVES = WS / "artifacts" / "analysis" / "constraint_satisfaction" / "curves_test.json"
OUTDIR = WS / "artifacts" / "figures"

# (key in curves.json, method id in paper_style.METHODS, linewidth, zorder).
# Labels match render_qualitative_figures.py and render_distribution_figures.py verbatim
# so a reader moving between figures 1, 2, 3 and 4 sees one naming scheme.
# Legend labels are ARCHITECTURE names, not system names: the manuscript presents
# these as architecture-named baselines inspired by Trajectron++ and MTrajRec and
# cites those systems in prose only. The config/checkpoint keys
# (trajectron_pp_native, mtrajrec_strict) are unchanged -- this is a display
# string change, so no model is re-run and no artifact is invalidated.
ROWS = [
    ("trajectron_pp_native", "cvae", 1.0, 3),
    ("mtrajrec_strict", "gru_attn", 1.0, 3),
    ("full_cascade_finetune", "trac_noproj", 1.0, 3),
    # Thin: the bang-bang foil, drawn in the shared TRAC w/o control effort colour.
    ("projected_cold", "trac_noce", 1.1, 4),
    ("gt", "gt", 1.5, 6),
    ("projected_ce_cold", "trac", 1.8, 5),
]


def main() -> None:
    """Render Figure 4 constraint-satisfaction curves and print bound-compliance summary."""
    if not CURVES.exists():
        raise SystemExit(f"missing {CURVES}; run extract_control_distributions.py first")
    ps.apply_rc()
    c = json.loads(CURVES.read_text())
    ag = np.asarray(c["a_grid"]); wg = np.asarray(c["omega_grid"])

    fig, axes = ps.new_figure(0.85, 230, ncols=2)
    for ax, grid, fkey, bound, xlabel in (
            (axes[0], ag, "frac_a_le", c["a_bound"], r"acceleration bound (m/s$^2$)"),
            (axes[1], wg, "frac_omega_le", c["omega_bound"], "yaw-rate bound (rad/s)")):
        for key, m, lw, z in ROWS:
            row = c["rows"].get(key)
            if row is None:
                continue
            ax.plot(grid, row[fkey], color=ps.color(m), linestyle=ps.linestyle(m), lw=lw,
                    label=ps.label(m), zorder=z)
        ax.axvline(bound, color="0.35", lw=0.8, ls=":", zorder=1)
        ax.text(bound, 0.03, " enforced", fontsize=ps.FONT_PT, color="0.35")
        ax.set_xlabel(xlabel, fontsize=ps.FONT_PT)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, 1.02)
        ax.tick_params(labelsize=ps.FONT_PT)
        ax.grid(alpha=0.22, lw=0.4)
    axes[0].set_ylabel("fraction of steps satisfying", fontsize=ps.FONT_PT)

    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in
             [ps.label(m) for m in ("gt", "trac", "trac_noce", "trac_noproj", "gru_attn", "cvae")]
             if l in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncol=3)
    pdf = ps.save(fig, OUTDIR, "fig4_constraint_satisfaction")

    print("\nfraction satisfying the ENFORCED bound (%s split, seed %s):"
          % (c["split"], c["seed"]))
    print("  %-34s %12s %12s %10s %10s" % ("row", "|a|<=5.0", "|w|<=0.7854",
                                           "max|a|", "max|w|"))
    for key, m, *_ in ROWS:
        r = c["rows"].get(key)
        if r:
            print("  %-34s %11.2f%% %11.2f%% %10.2f %10.3f" % (
                ps.label(m), 100 * r["frac_a_within_bound"], 100 * r["frac_omega_within_bound"],
                r["max_a"], r["max_omega"]))


if __name__ == "__main__":
    main()
