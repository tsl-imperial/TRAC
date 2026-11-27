# TRAC: Shared style for the paper figures.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Shared style for the paper figures.

One place for the method -> (legend label, colour, linestyle, marker) mapping, so every
figure draws a method the same way. Colours are Okabe-Ito (colour-blind safe) and are read
from configs/figure_style.yaml, which stays the single colour source for every renderer.
Text is STIX at 10 pt, the manuscript body font and size, and every figure is drawn at its
exact on-page width and saved without a tight bbox, so LaTeX includes it unscaled.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import matplotlib as mpl

from trac.utils import load_yaml

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.legend import Legend

WS = Path(__file__).resolve().parents[3]
STYLE = load_yaml(str(WS / "configs" / "figure_style.yaml"))
FONT_PT = 10.0
LINEWIDTH_PT = 468.33   # \linewidth of the cas-sc manuscript
DPI = STYLE["figure"]["dpi"]

# method id -> (legend label, colour key in figure_style.yaml, linestyle, marker).
# Dash lengths are in points because lines.scale_dashes is off (see apply_rc), so a
# pattern looks the same at every line width. Labels match the manuscript tables.
METHODS = {
    "gt":          ("Ground truth",            "ground_truth",  "-",                           None),
    "trac":        ("TRAC",                    "projected",     "-",                           "o"),
    "trac_noproj": ("TRAC w/o projection",     "module123",     (0, (5, 1.5, 1, 1.5)),         "D"),
    "trac_noce":   ("TRAC w/o control effort", "unreg",         (0, (3, 1.5)),                 "v"),
    "cvae":        ("CVAE",                    "trajectron_pp", (0, (6, 2)),                   "s"),
    "gru_attn":    ("GRU + Attn",              "mtrajrec",      (0, (1, 1.5)),                 "^"),
    "prior":       ("Route prior",             "prior_only",    (0, (5, 1.5, 1, 1.5, 1, 1.5)), None),
    "min_jerk":    ("Minimum jerk",            "minimum_jerk",  (0, (1, 3)),                   None),
}


def label(m: str) -> str:
    """Return the manuscript legend label for method key ``m``.

    Args:
        m: Method identifier in ``METHODS``.

    Returns:
        Human-readable legend label string.
    """
    return METHODS[m][0]


def color(m: str) -> str:
    """Return the Okabe-Ito hex colour for method key ``m``.

    Args:
        m: Method identifier in ``METHODS``.

    Returns:
        Hex colour string looked up from ``configs/figure_style.yaml``.
    """
    return STYLE["colors"][METHODS[m][1]]


def linestyle(m: str) -> str | tuple[int, tuple[float, ...]]:
    """Return the matplotlib line style specification for method key ``m``.

    Args:
        m: Method identifier in ``METHODS``.

    Returns:
        Line style string or dash-pattern tuple.
    """
    return METHODS[m][2]


def marker(m: str) -> str | None:
    """Return the matplotlib marker symbol for method key ``m``.

    Args:
        m: Method identifier in ``METHODS``.

    Returns:
        Marker character string, or None when the method has no markers.
    """
    return METHODS[m][3]


def apply_rc() -> None:
    """Apply the shared STIX 10 pt matplotlib ``rcParams`` for manuscript figures."""
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": FONT_PT,
        "axes.titlesize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "lines.scale_dashes": False,
    })


def new_figure(
    width_frac: float,
    height_pt: float,
    nrows: int = 1,
    ncols: int = 1,
    **kw: Any,
) -> tuple[Figure, Any]:
    """Figure included at width_frac * \\linewidth, height in pt, constrained layout.

    Args:
        width_frac: Fraction of the manuscript ``\\linewidth`` to occupy.
        height_pt: Figure height in typographical points.
        nrows: Number of subplot rows.
        ncols: Number of subplot columns.
        **kw: Additional keyword arguments forwarded to ``matplotlib.pyplot.subplots``.

    Returns:
        Tuple ``(fig, axes)`` returned by ``matplotlib.pyplot.subplots``.
    """
    import matplotlib.pyplot as plt
    size = (width_frac * LINEWIDTH_PT / 72.0, height_pt / 72.0)
    return plt.subplots(nrows, ncols, figsize=size, layout="constrained", **kw)


def pick_legend_loc(
    ax: Axes,
    candidates: Sequence[str] = ("upper left", "lower right"),
    **kw: Any,
) -> Legend:
    """Axes legend at the first candidate location that covers no line vertex.

    Args:
        ax: Matplotlib axes containing plotted lines.
        candidates: Ordered sequence of legend location strings to evaluate.
        **kw: Additional keyword arguments forwarded to ``ax.legend``.

    Returns:
        Placed matplotlib ``Legend`` artist.
    """
    fig = ax.figure
    best = None
    for loc in candidates:
        leg = ax.legend(loc=loc, **kw)
        fig.canvas.draw()
        bb = leg.get_window_extent()
        hits = 0
        for line in ax.get_lines():
            xy = line.get_xydata()
            if len(xy) == 0:
                continue
            d = ax.transData.transform(xy)
            hits += int(((d[:, 0] >= bb.x0) & (d[:, 0] <= bb.x1)
                         & (d[:, 1] >= bb.y0) & (d[:, 1] <= bb.y1)).sum())
        print(f"legend {loc!r}: {hits} line vertices under it")
        if hits == 0:
            return leg
        if best is None or hits < best[1]:
            best = (loc, hits)
        leg.remove()
    print(f"legend WARNING: every candidate overlaps data, using {best[0]!r} ({best[1]} vertices)")
    return ax.legend(loc=best[0], **kw)


def save(fig: Figure, outdir: Path, name: str) -> Path:
    """Write <name>.pdf and <name>.png at the exact figure size (no tight bbox).

    Args:
        fig: Matplotlib figure to validate, save, and close.
        outdir: Destination directory (created if missing).
        name: Base filename stem without extension.

    Returns:
        Path to the written PDF file.
    """
    import matplotlib.pyplot as plt
    fig.canvas.draw()
    fb = fig.bbox
    legends = list(fig.legends) + [a.get_legend() for a in fig.axes if a.get_legend()]
    for leg in legends:
        lb = leg.get_window_extent()
        if lb.x0 < fb.x0 - 0.5 or lb.x1 > fb.x1 + 0.5 or lb.y0 < fb.y0 - 0.5 or lb.y1 > fb.y1 + 0.5:
            raise SystemExit(f"CHECK FAILED: a legend of {name} extends outside the figure")
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(outdir / f"{name}.png", dpi=DPI)
    w, h = fig.get_size_inches() * 72.0
    print(f"saved {name}: {w:.1f} x {h:.1f} pt")
    plt.close(fig)
    return pdf
