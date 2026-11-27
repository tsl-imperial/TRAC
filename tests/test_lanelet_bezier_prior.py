# TRAC: Unit tests for lanelet bezier prior.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import math

import pytest

from trac.priors.lanelet_bezier_prior import (
    LaneletBezierPriorGenerator,
    sample_catmull_rom_spline,
)
from trac.priors.lanelet_graph import LaneletRecord, build_lanelet_graph



def build_generator() -> LaneletBezierPriorGenerator:
    """Build a minimal two-lanelet prior generator for unit tests.

    Returns:
        Configured ``LaneletBezierPriorGenerator`` with map ``"1"``.
    """
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 1.0))),
        ],
    )
    return LaneletBezierPriorGenerator({"1": graph})



def test_default_prior_returns_monotonic_timestamps_and_ordered_route_positions() -> None:
    """Verify the default Catmull-Rom prior preserves timestamps, route IDs, and endpoints."""
    generator = build_generator()
    result = generator.generate_single(
        map_id="1",
        positions_xy=[[0.0, 0.0], [2.0, 0.0], [4.0, 1.0]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 0.0, "y": 0.0, "heading": 0.0},
        exit_state={"x": 4.0, "y": 1.0, "heading": 0.2},
        class_id=0,
        class_name="car",
    )

    # The default generator now produces a Catmull-Rom spline through the
    # clipped sub-arc of the routed lanelets (see the paper # for the rationale and the 2026-05-20 viz comparison).
    assert result.prior_type == "catmull_rom"
    assert result.timestamps == [0.0, 0.04, 0.08]
    assert result.lanelet_metadata["route_lanelet_ids"] == [1, 2]
    assert result.prior_xy[0] == [0.0, 0.0]
    assert result.prior_xy[-1] == [4.0, 1.0]
    assert result.prior_xy[1][0] > result.prior_xy[0][0]



def test_prior_routes_motorcycle_bus_and_trailer_as_vehicle_agents() -> None:
    """Verify motorcycles, buses, and trailers all receive routed Catmull-Rom vehicle priors."""
    generator = build_generator()
    common = {
        "map_id": "1",
        "positions_xy": [[0.0, 0.0], [2.0, 0.0], [4.0, 1.0]],
        "timestamps": [0.0, 0.04, 0.08],
        "entry_state": {"x": 0.0, "y": 0.0, "heading": 0.0},
        "exit_state": {"x": 4.0, "y": 1.0, "heading": 0.2},
    }

    assert generator.generate_single(**common, class_id=3, class_name="motorcycle").prior_type == "catmull_rom"
    assert generator.generate_single(**common, class_id=None, class_name="bus").prior_type == "catmull_rom"
    assert generator.generate_single(**common, class_id=None, class_name="trailer").prior_type == "catmull_rom"



def test_prior_falls_back_to_linear_for_bicycles() -> None:
    """Verify non-vehicle bicycle agents fall back to linear interpolation priors."""
    generator = build_generator()
    result = generator.generate_single(
        map_id="1",
        positions_xy=[[0.0, 1.0], [1.0, 1.0]],
        timestamps=[0.0, 0.04],
        entry_state={"x": 0.0, "y": 1.0, "heading": 0.0},
        exit_state={"x": 1.0, "y": 1.0, "heading": 0.0},
        class_id=4,
        class_name="bicycle",
    )

    assert result.prior_type == "linear"
    assert result.lanelet_metadata["reason"] == "non_vehicle"
    assert result.prior_xy == [[0.0, 1.0], [1.0, 1.0]]



def test_catmull_rom_spline_interpolates_every_control_point() -> None:
    """Verify sampled Catmull-Rom splines pass through every interior and endpoint control point."""
    # Defining property of Catmull-Rom (vs Bezier): the curve passes exactly
    # through every control point, so at finely-spaced samples each CP has a
    # sample within half a sample-step.
    cps = [(0.0, 0.0), (10.0, 5.0), (20.0, -5.0), (30.0, 0.0), (40.0, 10.0)]
    samples = sample_catmull_rom_spline(cps, seq_length=2001)
    assert samples[0] == pytest.approx(cps[0], abs=1e-9)
    assert samples[-1] == pytest.approx(cps[-1], abs=1e-9)
    for cp in cps[1:-1]:
        nearest = min(math.dist(s, cp) for s in samples)
        # Half a sample-step at 2001 samples across ~60 m of curve is well below 0.05 m.
        assert nearest < 0.05, f"control point {cp} not on spline (min dist {nearest})"


def test_catmull_rom_spline_collinear_controls_yield_a_straight_line() -> None:
    """Verify collinear control points produce a straight line under Catmull-Rom sampling."""
    samples = sample_catmull_rom_spline(
        [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (15.0, 0.0)],
        seq_length=21,
    )
    assert max(abs(p[1]) for p in samples) == pytest.approx(0.0, abs=1e-9)
    assert samples[0] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert samples[-1] == pytest.approx((15.0, 0.0), abs=1e-9)


def test_catmull_rom_spline_falls_back_to_linear_for_two_control_points() -> None:
    """Verify Catmull-Rom sampling falls back to linear spacing with only two control points."""
    samples = sample_catmull_rom_spline([(0.0, 0.0), (4.0, 0.0)], seq_length=5)
    assert samples == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]


def test_generator_catmull_rom_mode_keeps_full_centerline_and_labels_prior_type() -> None:
    """Verify catmull_rom mode with downsample_mode='none' preserves full centerline endpoints."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 1.0))),
        ],
    )
    generator = LaneletBezierPriorGenerator(
        {"1": graph},
        curve_type="catmull_rom",
        downsample_mode="none",
    )
    result = generator.generate_single(
        map_id="1",
        positions_xy=[[0.0, 0.0], [2.0, 0.0], [4.0, 1.0]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 0.0, "y": 0.0, "heading": 0.0},
        exit_state={"x": 4.0, "y": 1.0, "heading": 0.2},
        class_id=0,
        class_name="car",
    )

    assert result.prior_type == "catmull_rom"
    assert result.lanelet_metadata["curve_type"] == "catmull_rom"
    assert result.lanelet_metadata["downsample_mode"] == "none"
    # First and last control points must coincide with observed entry / exit.
    assert result.lanelet_metadata["control_points"][0] == [0.0, 0.0]
    assert result.lanelet_metadata["control_points"][-1] == [4.0, 1.0]
    # Prior endpoints are anchored to entry / exit observations.
    assert result.prior_xy[0] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert result.prior_xy[-1] == pytest.approx([4.0, 1.0], abs=1e-9)


def test_generator_rejects_unknown_curve_type() -> None:
    """Verify LaneletBezierPriorGenerator rejects unsupported curve_type values."""
    with pytest.raises(ValueError, match="unknown curve_type"):
        LaneletBezierPriorGenerator(curve_type="quintic_hermite")


def test_generator_rejects_unknown_downsample_mode() -> None:
    """Verify LaneletBezierPriorGenerator rejects unsupported downsample_mode values."""
    with pytest.raises(ValueError, match="unknown downsample_mode"):
        LaneletBezierPriorGenerator(downsample_mode="lognormal")


def test_arc_length_downsampler_scales_with_total_length() -> None:
    """Verify arc-length downsampling scales point count with length within min and max bounds."""
    from trac.priors.control_points import downsample_control_points_by_arc_length

    # Polyline along the x-axis, evenly spaced at 1 m, total length 100 m.
    long_polyline = [(float(i), 0.0) for i in range(101)]
    # target_spacing_m=5.0, so we expect ~21 points (100/5 + 1) capped at max_points=32.
    long_pts = downsample_control_points_by_arc_length(
        long_polyline, target_spacing_m=5.0, min_points=3, max_points=32,
    )
    assert 19 <= len(long_pts) <= 22
    assert long_pts[0] == (0.0, 0.0)
    assert long_pts[-1] == (100.0, 0.0)

    # Short polyline (total length 4 m): should hit the min_points floor.
    short_polyline = [(float(i), 0.0) for i in range(5)]
    short_pts = downsample_control_points_by_arc_length(
        short_polyline, target_spacing_m=5.0, min_points=3, max_points=32,
    )
    assert len(short_pts) >= 3
    assert short_pts[0] == (0.0, 0.0)
    assert short_pts[-1] == (4.0, 0.0)

    # Very long polyline (total length 1000 m): must respect max_points.
    huge_polyline = [(float(i), 0.0) for i in range(1001)]
    huge_pts = downsample_control_points_by_arc_length(
        huge_polyline, target_spacing_m=5.0, min_points=3, max_points=16,
    )
    assert len(huge_pts) <= 16
    assert huge_pts[0] == (0.0, 0.0)
    assert huge_pts[-1] == (1000.0, 0.0)


def test_project_point_onto_polyline_finds_segment_and_t() -> None:
    """Verify point projection onto a polyline returns accurate foot, segment index, and t."""
    from trac.priors.control_points import project_point_onto_polyline

    polyline = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    # On the first segment, 4 m in.
    proj, seg_idx, t = project_point_onto_polyline((4.0, 3.0), polyline)
    assert proj == pytest.approx((4.0, 0.0), abs=1e-9)
    assert seg_idx == 0
    assert t == pytest.approx(0.4)

    # Beyond the polyline end → clamps to last vertex.
    proj, seg_idx, t = project_point_onto_polyline((20.0, 20.0), polyline)
    assert proj == pytest.approx((10.0, 10.0), abs=1e-9)
    assert seg_idx == 1
    assert t == pytest.approx(1.0)

    # Single-point polyline → trivial projection.
    proj, seg_idx, t = project_point_onto_polyline((7.0, 7.0), [(1.0, 2.0)])
    assert proj == (1.0, 2.0)
    assert (seg_idx, t) == (0, 0.0)


def test_clip_route_centerline_drops_tails_outside_scene_window() -> None:
    """Verify route centerline clipping trims upstream and downstream tails beyond entry and exit."""
    from trac.priors.control_points import clip_route_centerline

    # A three-lanelet route running along x with the entry observed mid-lanelet
    # 1 and the exit observed mid-lanelet 3.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (10.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((10.0, 0.0), (20.0, 0.0)), successors=(3,)),
            LaneletRecord(3, ((20.0, 0.0), (30.0, 0.0))),
        ],
    )

    clipped = clip_route_centerline(graph, [1, 2, 3], (4.0, 0.0), (24.0, 0.0))

    # The polyline starts at the entry projection and ends at the exit projection,
    # with the intermediate lanelet boundaries kept verbatim.
    assert clipped[0] == pytest.approx((4.0, 0.0), abs=1e-9)
    assert clipped[-1] == pytest.approx((24.0, 0.0), abs=1e-9)
    # The upstream (0..4) and downstream (24..30) tails must be gone.
    assert all(p[0] >= 4.0 - 1e-9 for p in clipped)
    assert all(p[0] <= 24.0 + 1e-9 for p in clipped)
    # Intermediate vertices (boundary between lanelets 1->2 and 2->3) are retained.
    intermediate_xs = [round(p[0], 6) for p in clipped]
    assert 10.0 in intermediate_xs
    assert 20.0 in intermediate_xs


def test_clip_route_centerline_handles_single_lanelet_route() -> None:
    """Verify centerline clipping works accurately when entry and exit lie on one lanelet."""
    from trac.priors.control_points import clip_route_centerline

    graph = build_lanelet_graph(
        "1",
        [LaneletRecord(1, ((0.0, 0.0), (5.0, 0.0), (10.0, 0.0)))],
    )

    clipped = clip_route_centerline(graph, [1], (2.0, 0.0), (8.0, 0.0))
    assert clipped[0] == pytest.approx((2.0, 0.0), abs=1e-9)
    assert clipped[-1] == pytest.approx((8.0, 0.0), abs=1e-9)
    assert all(2.0 - 1e-9 <= p[0] <= 8.0 + 1e-9 for p in clipped)


def test_clip_route_centerline_reversed_observations_degenerate_safely() -> None:
    """Verify reversed entry and exit projections degrade cleanly to a two-point chord."""
    from trac.priors.control_points import clip_route_centerline

    graph = build_lanelet_graph(
        "1",
        [LaneletRecord(1, ((0.0, 0.0), (10.0, 0.0)))],
    )

    clipped = clip_route_centerline(graph, [1], (8.0, 0.0), (2.0, 0.0))
    assert len(clipped) == 2
    assert clipped[0] == pytest.approx((8.0, 0.0), abs=1e-9)
    assert clipped[1] == pytest.approx((2.0, 0.0), abs=1e-9)


def test_generator_uses_joint_matcher_to_select_routable_exit_lanelet() -> None:
    """Verify prior generation uses joint reachability matching to select a routable exit lanelet."""
    # Lanelet 3 is geometrically closest to the exit observation, but
    # unreachable from lanelet 1. The joint matcher inside the generator
    # should prefer the routable pair (1, 2) over the geometric winner.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (5.0, 0.0)), successors=(2,)),
            LaneletRecord(2, ((5.0, 0.0), (10.0, 0.0)), successors=()),
            LaneletRecord(3, ((5.0, 0.5), (10.0, 0.5)), successors=()),
        ],
    )
    generator = LaneletBezierPriorGenerator(
        {"1": graph}, apply_geometric_stitching=False,
    )

    result = generator.generate_single(
        map_id="1",
        positions_xy=[[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 0.0, "y": 0.0, "heading": 0.0},
        exit_state={"x": 10.0, "y": 0.3, "heading": 0.0},
        class_id=0,
        class_name="car",
    )

    assert result.prior_type == "catmull_rom"
    assert result.lanelet_metadata["entry_lanelet_id"] == 1
    assert result.lanelet_metadata["exit_lanelet_id"] == 2
    assert result.lanelet_metadata["route_lanelet_ids"] == [1, 2]



def test_generator_applies_geometric_stitching_by_default() -> None:
    """Verify geometric successor stitching is enabled by default for contiguous lanelets."""
    # Two physically-continuous lanelets with NO explicit successor link.
    # With stitching enabled (the default) the generator should route
    # through them and emit a catmull_rom prior, not a linear fallback.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )
    generator = LaneletBezierPriorGenerator({"1": graph})

    result = generator.generate_single(
        map_id="1",
        positions_xy=[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 0.0, "y": 0.0, "heading": 0.0},
        exit_state={"x": 4.0, "y": 0.0, "heading": 0.0},
        class_id=0,
        class_name="car",
    )

    assert result.prior_type == "catmull_rom"
    assert result.lanelet_metadata["route_lanelet_ids"] == [1, 2]



def test_generator_falls_through_to_loose_tier_when_tight_cannot_route() -> None:
    """Verify tiered stitching falls through to looser heading tiers when tight tiers fail."""
    # Lanelet A ends going due-west; B is a left-turn-onset connector whose
    # start-heading differs from A's end-heading by 75°. A pure 60° tier
    # cannot stitch A->B, but the 90° fallback tier can.
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((2.0, 0.0), (0.0, 0.0)), successors=()),
            LaneletRecord(2, ((0.0, 0.0), (-0.3, -1.5)), successors=()),
        ],
    )

    only_tight = LaneletBezierPriorGenerator(
        {"1": graph}, stitch_heading_err_tiers_deg=(60.0,),
    )
    result_tight = only_tight.generate_single(
        map_id="1",
        positions_xy=[[2.0, 0.0], [0.0, 0.0], [-0.3, -1.5]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 2.0, "y": 0.0, "heading": math.pi},
        exit_state={"x": -0.3, "y": -1.5, "heading": -math.pi / 2},
        class_id=0, class_name="car",
    )
    assert result_tight.prior_type == "linear"
    assert result_tight.lanelet_metadata["reason"] == "route_not_found"

    tiered = LaneletBezierPriorGenerator(
        {"1": graph}, stitch_heading_err_tiers_deg=(60.0, 90.0),
    )
    result_tiered = tiered.generate_single(
        map_id="1",
        positions_xy=[[2.0, 0.0], [0.0, 0.0], [-0.3, -1.5]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 2.0, "y": 0.0, "heading": math.pi},
        exit_state={"x": -0.3, "y": -1.5, "heading": -math.pi / 2},
        class_id=0, class_name="car",
    )
    assert result_tiered.prior_type == "catmull_rom"
    assert result_tiered.lanelet_metadata["route_lanelet_ids"] == [1, 2]



def test_generator_rejects_empty_stitch_tier_list() -> None:
    """Verify passing an empty stitch_heading_err_tiers_deg tuple raises ValueError."""
    graph = build_lanelet_graph(
        "1",
        [LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)))],
    )
    with pytest.raises(ValueError, match="stitch_heading_err_tiers_deg"):
        LaneletBezierPriorGenerator({"1": graph}, stitch_heading_err_tiers_deg=())



def test_generator_sorts_stitch_tiers_ascending() -> None:
    """Verify stitch_heading_err_tiers_deg is normalised into ascending tight-first order."""
    # Caller supplies tiers in any order; the generator must sort tight-first
    # so the tightest-stitch route is always attempted before any looser one.
    graph = build_lanelet_graph(
        "1",
        [LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)))],
    )
    gen = LaneletBezierPriorGenerator(
        {"1": graph}, stitch_heading_err_tiers_deg=(90.0, 35.0, 60.0),
    )
    assert gen.stitch_heading_err_tiers_deg == (35.0, 60.0, 90.0)



def test_generator_can_disable_geometric_stitching() -> None:
    """Verify disabling geometric stitching falls back to linear when no explicit edge exists."""
    graph = build_lanelet_graph(
        "1",
        [
            LaneletRecord(1, ((0.0, 0.0), (2.0, 0.0)), successors=()),
            LaneletRecord(2, ((2.0, 0.0), (4.0, 0.0)), successors=()),
        ],
    )
    generator = LaneletBezierPriorGenerator(
        {"1": graph}, apply_geometric_stitching=False,
    )

    result = generator.generate_single(
        map_id="1",
        positions_xy=[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]],
        timestamps=[0.0, 0.04, 0.08],
        entry_state={"x": 0.0, "y": 0.0, "heading": 0.0},
        exit_state={"x": 4.0, "y": 0.0, "heading": 0.0},
        class_id=0,
        class_name="car",
    )

    # No stitching => no explicit successor between lanelets 1 and 2 =>
    # route_not_found => linear fallback.
    assert result.prior_type == "linear"
    assert result.lanelet_metadata["reason"] == "route_not_found"



def test_arc_length_downsampler_yields_roughly_uniform_spacing() -> None:
    """Verify arc-length downsampling yields nearly uniform segment spacing near the target."""
    from trac.priors.control_points import downsample_control_points_by_arc_length

    # Dense 0.5 m sampling along a 60 m line, ask for 5 m target spacing.
    polyline = [(i * 0.5, 0.0) for i in range(121)]
    out = downsample_control_points_by_arc_length(
        polyline, target_spacing_m=5.0, min_points=3, max_points=32,
    )
    gaps = [math.dist(out[i], out[i + 1]) for i in range(len(out) - 1)]
    mean_gap = sum(gaps) / len(gaps)
    # Should be tightly clustered around the 5 m target.
    assert 4.0 < mean_gap < 6.0
    # No gap should be wildly larger than the target.
    assert max(gaps) < 7.0
