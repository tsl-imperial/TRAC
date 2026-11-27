# TRAC: Teaser figure: one rounD sequence, entry/exit observations, GT vs TRAC, speed inset.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Teaser figure: one rounD sequence, entry/exit observations, GT vs TRAC, speed inset.

MEDIAN: rounD sequence at the median per-sequence ADE of TRAC (rounD rows only).
CLEAR:  rounD car, 150-400 steps, ADE <= rounD median, left-turn movement
        (60 <= wrap(exit_heading - entry_heading) <= 120 deg); pick the candidate at
        the median ADE of that set.
Map: filled rounD Lanelet2 road surface, aligned to the processed centrelines (hard check).
Text: every label is FONT_PT (10 pt) in the paper body font (STIX), and the figure is
included unscaled, so on the page it matches the main text (hard checks on size and overlaps).
Stage 1 reuses render_qualitative_figures.export with its CACHE redirected, so the
inference path is the one that produced cases.npz. Stage 2 draws.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from matplotlib.font_manager import FontProperties, findfont
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import render_qualitative_figures as rqf   # same directory; inserts scripts/ and src/ on sys.path

WS = rqf.WS
TEASER_CACHE = WS / "artifacts" / "analysis" / "teaser" / "teaser_cases.npz"
CASES_NPZ = WS / "artifacts" / "analysis" / "qualitative" / "cases.npz"
CHECK_SCENE = "round-12-442"
CAR_CLASS_ID = 0
STEPS_RANGE = (150, 400)
LEFT_TURN_DEG = (60.0, 120.0)
TOL_M = 1e-3
INSET_BOX = (0.13, 0.115, 0.31, 0.155)  # axes fraction, fixed lower-left strip (r4: 10 pt text)
TAGS = ("median", "clear", "check")
# r3: filled Lanelet2 road surface (r4: the 'unobserved' label is removed)
ROAD_FILL = "#E3E3E3"
ROAD_EDGE = "#A6A6A6"
ROAD_EDGE_LW = 0.4
CENTRELINE_EXACT_TOL_M = 1e-6
MIDLINE_MAX_TOL_M = 1.0
MIDLINE_MEDIAN_TOL_M = 0.1
# r4: all text at the 10 pt body size, body font family, fixed page width
FONT_FAMILY = "STIXGeneral"   # cas-sc body text font (STIX), bundled with matplotlib
FONT_PT = 10.0
MAX_WIDTH_PT = 235.0          # wrapfigure width in main.tex, figure included unscaled
SAVE_PAD_IN = 0.02
STRIP_PAD_PT = 4.0            # clearance around the strip for points, markers, arrows
T_TICK_S = 5.0               # strip x ticks every 5 s from 0
V_TICK_MS = 5.0              # strip y ticks every 5 m/s from 0
LABELPAD = 1.0
LEG_HANDLELENGTH = 1.6
LEG_HANDLETEXTPAD = 0.5
LEG_COLSPACING = 1.2


def _scene_record(sid: str) -> dict[str, Any]:
    """Load the scene-index record for one rounD scene (file may hold a dict or a list).

    Args:
        sid: Scene identifier string (e.g. ``"round-12-442"``).

    Returns:
        Scene metadata dictionary matching ``sid``.
    """
    recs = json.loads((WS / "artifacts" / "scene_index" / "round" / f"{sid}.json").read_text())
    for r in (recs if isinstance(recs, list) else [recs]):
        if isinstance(r, dict) and r.get("scene_id") == sid:
            return r
    raise SystemExit(f"CHECK FAILED: scene {sid} not found in scene index")


def _dpsi_deg(rec: dict[str, Any]) -> float:
    """Compute wrapped heading change from entry to exit in degrees.

    Args:
        rec: Scene-index record containing ``ego_entry_state`` and ``ego_exit_state``.

    Returns:
        Signed heading change in ``[-180, 180)`` degrees.
    """
    d = float(rec["ego_exit_state"]["heading"]) - float(rec["ego_entry_state"]["heading"])
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(d))


def select_teaser_cases() -> dict[str, tuple[str, float, int]]:
    """Select the ``median``, ``clear``, and ``check`` rounD scenes for the teaser figure.

    Returns:
        Dictionary mapping each tag (``"median"``, ``"clear"``, ``"check"``) to a tuple
        ``(scene_id, ade_xy, num_steps)``.
    """
    col = json.loads((rqf.PS / f"{rqf.REFERENCE}_test.json").read_text())["columns"]
    ade = np.asarray(col["ade_xy"], float)
    cls = np.asarray(col["class_id"])
    steps = np.asarray(col["steps"])
    sid = list(col["scene_id"])
    is_round = np.array([s.startswith("round-") for s in sid])
    ridx = np.flatnonzero(is_round)
    order = ridx[np.argsort(ade[ridx], kind="stable")]
    n = len(order)
    i_med = int(order[int(round(0.5 * (n - 1)))])
    med_ade = float(ade[i_med])
    print(f"median {sid[i_med]} ADE {ade[i_med]:.4f} steps {int(steps[i_med])}  (rounD n={n})")

    cand = [int(i) for i in ridx
            if int(cls[i]) == CAR_CLASS_ID
            and STEPS_RANGE[0] <= int(steps[i]) <= STEPS_RANGE[1]
            and ade[i] <= med_ade]
    cand = [i for i in cand if LEFT_TURN_DEG[0] <= _dpsi_deg(_scene_record(sid[i])) <= LEFT_TURN_DEG[1]]
    cand.sort(key=lambda i: ade[i])
    m = len(cand)
    i_clr = cand[int(round(0.5 * (m - 1)))]
    print(f"clear {sid[i_clr]} ADE {ade[i_clr]:.4f} steps {int(steps[i_clr])} candidates {m}")

    i_chk = sid.index(CHECK_SCENE)
    print(f"check {CHECK_SCENE} ADE {ade[i_chk]:.4f} steps {int(steps[i_chk])}")
    return {
        "median": (sid[i_med], float(ade[i_med]), int(steps[i_med])),
        "clear": (sid[i_clr], float(ade[i_clr]), int(steps[i_clr])),
        "check": (CHECK_SCENE, float(ade[i_chk]), int(steps[i_chk])),
    }


def load_or_export(
    picks: Sequence[tuple[str, float, str]],
    use_cache: bool,
) -> dict[str, dict[str, np.ndarray]]:
    """Load cached teaser trajectories or export them via ``render_qualitative_figures.export``.

    Args:
        picks: Sequence of ``(scene_id, ade_xy, tag)`` tuples to fetch.
        use_cache: Whether to load directly from ``TEASER_CACHE`` when it exists.

    Returns:
        Nested dictionary ``store[scene_id][layer_key]`` of ``[T, 2]`` trajectory arrays.
    """
    store = {}
    if use_cache and TEASER_CACHE.exists():
        z = np.load(TEASER_CACHE)
        for k in z.files:
            s, f = k.split("|")
            store.setdefault(s, {})[f] = z[k]
        return store
    TEASER_CACHE.parent.mkdir(parents=True, exist_ok=True)
    rqf.CACHE = TEASER_CACHE
    return rqf.export(picks)


def _json_columns() -> dict[str, Any]:
    """Load the per-sequence test-split columns for the reference TRAC model.

    Returns:
        Dictionary of per-sequence column lists from ``<REFERENCE>_test.json``.
    """
    return json.loads((rqf.PS / f"{rqf.REFERENCE}_test.json").read_text())["columns"]


def run_checks(
    store: dict[str, dict[str, np.ndarray]],
    picks: Sequence[tuple[str, float, str]],
) -> None:
    """Verify exported teaser trajectories match per-sequence ADE JSON and ``cases.npz``.

    Args:
        store: Exported or cached trajectory arrays keyed by ``store[scene_id][layer_key]``.
        picks: Sequence of ``(scene_id, ade_xy, tag)`` tuples to validate.
    """
    cols = _json_columns()
    index = {s: i for i, s in enumerate(cols["scene_id"])}
    for sid, _, tag in picks:
        gt, ours = store[sid]["gt"], store[sid]["ours"]
        ade_re = float(np.linalg.norm(gt - ours, axis=1).mean())
        j = index[sid]
        ade_json = float(cols["ade_xy"][j])
        steps_json = int(cols["steps"][j])
        diff = abs(ade_re - ade_json)
        print(f"ADE {tag} {sid} recomputed {ade_re:.6f} json {ade_json:.6f} diff {diff:.2e}")
        if diff > TOL_M:
            raise SystemExit(f"CHECK FAILED: ADE mismatch for {sid}: {diff:.3e} m")
        if len(gt) != steps_json:
            raise SystemExit(f"CHECK FAILED: step mismatch for {sid}: {len(gt)} vs {steps_json}")
    with np.load(CASES_NPZ) as z:
        for sid in store:
            for layer in ("gt", "ours"):
                key = f"{sid}|{layer}"
                if key not in z.files:
                    continue
                ref = z[key]
                new = store[sid][layer]
                if ref.shape != new.shape:
                    raise SystemExit(f"CHECK FAILED: shape mismatch {sid} {layer}: {new.shape} vs {ref.shape}")
                d = float(np.abs(new - ref).max())
                print(f"cases.npz {sid} {layer} max|diff| {d:.2e}")
                if d > TOL_M:
                    raise SystemExit(f"CHECK FAILED: {sid} {layer} differs from cases.npz by {d:.3e} m")



def _resample(P: np.ndarray, n: int) -> np.ndarray:
    """Uniformly resample a 2D polyline by arc length to ``n`` points.

    Args:
        P: Input polyline coordinates of shape ``[M, 2]``.
        n: Target number of evenly spaced sample points.

    Returns:
        Resampled polyline array of shape ``[n, 2]``.
    """
    P = np.asarray(P, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])])


def _dist_to_polyline(q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Compute shortest Euclidean distance from each query point in ``q`` to polyline ``P``.

    Args:
        q: Query points array of shape ``[N, 2]``.
        P: Polyline vertex array of shape ``[M, 2]``.

    Returns:
        1D array of length ``N`` containing minimum distances to ``P``.
    """
    a, b = P[:-1], P[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(q[:, None, :] - proj, axis=2).min(1)


def load_road_surface(map_id: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load Lanelet2 road boundaries for a rounD map and verify alignment against processed centrelines.

    Args:
        map_id: rounD map identifier string.

    Returns:
        List of ``(left_bound, right_bound)`` polyline pairs as ``[K, 2]`` numpy arrays.
    """
    import lanelet2, utm
    from trac.priors.lanelet_graph import LaneletGraphData
    g = LaneletGraphData.load_json(rqf.MAPS / "round" / f"{map_id}.json")
    md = next(iter(g.lanelets.values())).metadata
    osm = WS / md["source_osm"]
    _, _, zn, zl = utm.from_latlon(float(md["latLocation"]), float(md["lonLocation"]))
    olat, olon = utm.to_latlon(float(md["xUtmOrigin"]), float(md["yUtmOrigin"]), zn, zl)
    ll_map = lanelet2.io.load(str(osm), lanelet2.projection.UtmProjector(lanelet2.io.Origin(olat, olon)))
    road, exact, dmax, dmed = [], 0.0, [], []
    ids = set()
    for ll in ll_map.laneletLayer:
        lid = int(ll.id); ids.add(lid)
        if lid not in g.lanelets:
            raise SystemExit(f"CHECK FAILED: lanelet {lid} in {osm.name} missing from processed map {map_id}")
        c = np.asarray(g.lanelets[lid].centerline, float)
        c2 = np.asarray([(p.x, p.y) for p in ll.centerline], float)
        if c.shape != c2.shape:
            raise SystemExit(f"CHECK FAILED: centreline shape mismatch lanelet {lid}")
        exact = max(exact, float(np.abs(c - c2).max()))
        left = np.asarray([(p.x, p.y) for p in ll.leftBound], float)
        right = np.asarray([(p.x, p.y) for p in ll.rightBound], float)
        n = max(len(left), len(right), 20)
        mid = 0.5 * (_resample(left, n) + _resample(right, n))
        d = _dist_to_polyline(mid, c)
        dmax.append(float(d.max())); dmed.append(float(np.median(d)))
        road.append((left, right))
    if ids != set(g.lanelets):
        raise SystemExit(f"CHECK FAILED: lanelet id sets differ for map {map_id}")
    worst, medmed = max(dmax), float(np.median(dmed))
    print(f"road map {map_id} {osm.relative_to(WS)}: {len(road)} lanelets, centreline exact max|diff| {exact:.2e}, "
          f"bounds midline vs centreline max {worst:.3f} m median {medmed:.3f} m")
    if exact > CENTRELINE_EXACT_TOL_M or worst > MIDLINE_MAX_TOL_M or medmed > MIDLINE_MEDIAN_TOL_M:
        raise SystemExit(f"CHECK FAILED: road surface misaligned for map {map_id}")
    return road


def check_font() -> None:
    """Verify that the configured STIXGeneral body font resolves via matplotlib's font manager."""
    path = findfont(FontProperties(family=FONT_FAMILY), fallback_to_default=False)
    print(f"font {FONT_FAMILY} {FONT_PT:g} pt -> {Path(path).name}")
    if "STIXGeneral" not in Path(path).name:
        raise SystemExit(f"CHECK FAILED: font {FONT_FAMILY} resolved to {path}")


def check_layout(
    fig: Any,
    ax: Any,
    gt: np.ndarray,
    ours: np.ndarray,
    arrow_tips: np.ndarray,
    ins: Any,
    sbar: Any,
    leg: Any,
    tag: str,
) -> None:
    """Check that the speed inset, scale bar, legend, and page width satisfy teaser layout rules.

    Strip clear of GT, TRAC, markers, arrows and scale bar; legend below the map; page width.

    Args:
        fig: Matplotlib figure instance.
        ax: Main map axes.
        gt: Ground-truth trajectory array ``[T, 2]``.
        ours: TRAC reconstructed trajectory array ``[T, 2]``.
        arrow_tips: Entry/exit heading arrow tip coordinates ``[K, 2]``.
        ins: Speed inset axes.
        sbar: Anchored scale bar artist.
        leg: Figure legend artist.
        tag: Teaser variant tag (``"median"`` or ``"clear"``).
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = STRIP_PAD_PT * fig.dpi / 72.0
    sb = ins.get_tightbbox(r)
    x0, y0, x1, y1 = sb.x0 - pad, sb.y0 - pad, sb.x1 + pad, sb.y1 + pad
    pts = ax.transData.transform(np.vstack([gt, ours, arrow_tips, gt[:1], gt[-1:]]))
    hit_pts = int(((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).sum())
    bar = sbar.get_window_extent(r)
    hit_bar = bool(sb.overlaps(bar))
    axb = ax.get_window_extent(r)
    lb = leg.get_window_extent(r)
    strip_in_axes = bool(sb.x0 >= axb.x0 and sb.y0 >= axb.y0)
    leg_below = bool(lb.y1 <= axb.y0)
    tb = fig.get_tightbbox(r)
    w_pt = (tb.width + 2 * SAVE_PAD_IN) * 72.0
    h_pt = (tb.height + 2 * SAVE_PAD_IN) * 72.0
    print(f"strip {tag}: overlapping points {hit_pts} scalebar {hit_bar} inside axes {strip_in_axes}; "
          f"legend below map {leg_below}; size {w_pt:.1f} x {h_pt:.1f} pt")
    if tag == "clear" and (hit_pts or hit_bar or not strip_in_axes or not leg_below or w_pt > MAX_WIDTH_PT):
        raise SystemExit(f"CHECK FAILED: layout of {tag} (strip overlap, legend or width > {MAX_WIDTH_PT} pt)")


def draw_teaser(
    sid: str,
    store: dict[str, dict[str, np.ndarray]],
    st: dict[str, Any],
    tag: str,
) -> list[Path]:
    """Render one rounD teaser figure with Lanelet2 road surface, trajectories, and speed inset.

    Args:
        sid: Scene identifier to render.
        store: Cached trajectory arrays keyed by ``store[scene_id][layer_key]``.
        st: Figure styling dictionary loaded from ``configs/figure_style.yaml``.
        tag: Variant tag used in output filenames (``"median"`` or ``"clear"``).

    Returns:
        Two-element list ``[pdf_path, png_path]`` of saved figure files.
    """
    plt.rcParams["font.family"] = FONT_FAMILY
    plt.rcParams["mathtext.fontset"] = "stix"
    rec = _scene_record(sid)
    d = store[sid]
    gt, ours = d["gt"], d["ours"]
    ox, oy = float(rec["ego_origin_xy_abs"][0]), float(rec["ego_origin_xy_abs"][1])

    pts = np.vstack([gt, ours])
    cx = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
    cy = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
    half = 0.5 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) + 15.0
    xl, xh, yl, yh = cx - half, cx + half, cy - half, cy + half

    road = load_road_surface(rec["map_id"])

    fig = plt.figure(figsize=(st["figure"]["width_col1_in"], 3.9))
    ax = fig.add_axes([0.02, 0.16, 0.96, 0.82])
    for left, right in road:
        poly = np.vstack([left, right[::-1]]) - (ox, oy)
        ax.fill(poly[:, 0], poly[:, 1], facecolor=ROAD_FILL, edgecolor="none", lw=0, zorder=1)
    for left, right in road:
        for b in (left, right):
            ax.plot(b[:, 0] - ox, b[:, 1] - oy, "-", color=ROAD_EDGE, lw=ROAD_EDGE_LW, zorder=2)
    ax.plot(ours[:, 0], ours[:, 1], "-", color=st["colors"]["projected"], lw=2.2, zorder=5)
    ax.plot(gt[:, 0], gt[:, 1], "-", color=st["colors"]["ground_truth"], lw=1.1, zorder=6)

    ax.scatter([gt[0, 0]], [gt[0, 1]], s=30, marker="o", facecolor="white",
               edgecolor="#212121", lw=0.9, zorder=8)
    ax.scatter([gt[-1, 0]], [gt[-1, 1]], s=40, marker="X", color="#212121", zorder=8)
    L = 0.07 * (2 * half)
    tips = []
    for p, psi in ((gt[0], rec["ego_entry_state"]["heading"]), (gt[-1], rec["ego_exit_state"]["heading"])):
        tips.append((p[0] + L * np.cos(psi), p[1] + L * np.sin(psi)))
        tips.append((p[0] + 0.5 * L * np.cos(psi), p[1] + 0.5 * L * np.sin(psi)))
        ax.annotate("", xy=(p[0] + L * np.cos(psi), p[1] + L * np.sin(psi)), xytext=(p[0], p[1]),
                    arrowprops=dict(arrowstyle="-|>", color="#212121", lw=1.0, mutation_scale=9,
                                    shrinkA=0, shrinkB=0), zorder=7)

    ax.set_xlim(xl, xh); ax.set_ylim(yl, yh)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#BDBDBD"); sp.set_linewidth(0.6)
    sbar = AnchoredSizeBar(ax.transData, 10, "10 m", "lower right", pad=0.3,
                                  frameon=False, size_vertical=0.4,
                                  fontproperties={"size": FONT_PT})
    ax.add_artist(sbar)

    ins = ax.inset_axes(list(INSET_BOX))
    ins.set_zorder(10)
    ins.patch.set_facecolor("white"); ins.patch.set_alpha(0.9)
    sg, _ = rqf._profiles(gt)
    so, _ = rqf._profiles(ours)
    t = np.arange(len(gt)) * rqf.DT
    ins.plot(t, so, "-", color=st["colors"]["projected"], lw=1.4)
    ins.plot(t, sg, "-", color=st["colors"]["ground_truth"], lw=0.9)
    ins.scatter([0.0], [rec["ego_entry_state"]["speed"]], s=14, marker="o", facecolor="white",
                edgecolor="#212121", lw=0.9, zorder=8)
    ins.scatter([t[-1]], [rec["ego_exit_state"]["speed"]], s=18, marker="X", color="#212121", zorder=8)
    ins.set_xlabel("t (s)", fontsize=FONT_PT, labelpad=LABELPAD)
    ins.set_ylabel("v (m/s)", fontsize=FONT_PT, labelpad=LABELPAD)
    ins.tick_params(labelsize=FONT_PT, length=2.5, pad=1.5)
    v_obs = (float(rec["ego_entry_state"]["speed"]), float(rec["ego_exit_state"]["speed"]))
    v_top = 1.1 * max(sg.max(), so.max(), *v_obs)   # 10 % headroom so the exit marker is not clipped
    ins.xaxis.set_major_locator(FixedLocator(np.arange(0.0, t[-1] + 1e-9, T_TICK_S)))
    ins.yaxis.set_major_locator(FixedLocator(np.arange(0.0, v_top + 1e-9, V_TICK_MS)))
    ins.set_ylim(0.0, v_top)

    handles = [
        Line2D([0], [0], color=st["colors"]["ground_truth"], lw=1.1),
        Line2D([0], [0], color=st["colors"]["projected"], lw=2.2),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor="#212121", markersize=5, mew=0.9),
        Line2D([0], [0], marker="X", linestyle="none", color="#212121", markersize=6),
    ]
    labels = ["Ground truth", "TRAC", "Entry observation", "Exit observation"]
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
                     fontsize=FONT_PT, frameon=False, handlelength=LEG_HANDLELENGTH,
                     handletextpad=LEG_HANDLETEXTPAD, columnspacing=LEG_COLSPACING)

    check_layout(fig, ax, gt, ours, np.asarray(tips), ins, sbar, leg, tag)

    rqf.OUTDIR.mkdir(parents=True, exist_ok=True)
    pdf = rqf.OUTDIR / f"teaser_{tag}.pdf"
    png = rqf.OUTDIR / f"teaser_{tag}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=SAVE_PAD_IN)
    fig.savefig(png, dpi=st["figure"]["dpi"], bbox_inches="tight", pad_inches=SAVE_PAD_IN)
    plt.close(fig)
    return [pdf, png]


def main() -> None:
    """Select rounD teaser cases, verify trajectories and typography, and draw teaser PDF/PNGs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true",
                    help="draw from teaser_cases.npz without running the model")
    ap.add_argument("--select-only", action="store_true",
                    help="print the selection and exit")
    args = ap.parse_args()
    from trac.utils import load_yaml
    st = load_yaml(str(WS / "configs" / "figure_style.yaml"))

    sel = select_teaser_cases()
    if args.select_only:
        return
    picks = [(sel[t][0], sel[t][1], t) for t in TAGS]
    store = load_or_export(picks, args.use_cache)
    run_checks(store, picks)
    check_font()
    for tag in ("median", "clear"):
        for f in draw_teaser(sel[tag][0], store, st, tag):
            print("wrote", f)


if __name__ == "__main__":
    main()
