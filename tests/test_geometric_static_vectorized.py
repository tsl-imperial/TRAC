# TRAC: Exactness gate for the vectorized geometric_static prior-crossing adjacency.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Exactness gate for the vectorized geometric_static prior-crossing adjacency.

The production `_geometric_static_adjacency` is a C-prime vectorized builder (batch loop,
all segment-pairs and agent-pairs vectorized per batch element, workspace-budgeted pair
chunking with a source-segment-axis tiling fallback, valid-segment-pair mask applied
before the any-reduction, no per-pair scalar sync). The Python reference helpers in
`InteractionGraphBuilder` (`_pairwise_edges_from_priors`, `_paths_cross`,
`_polyline_segments`, `_segments_intersect`, `_orientation`) are retained unchanged as the
equivalence anchor and these tests are the gate.

Pinned semantic invariants (mirrored from spatiotemporal_interaction.py):
  1. orientation = (b0-a0)*(c1-a1) - (b1-a1)*(c0-a0), this exact operand order (line 227).
  2. crossing predicate = (o1*o2 <= 0) and (o3*o4 <= 0), so collinear and touching count.
  3. segments are between CONSECUTIVE entries of the left-packed points[mask] per node.
  4. a node participates iff it has at least two present prior points.
  5. adjacency is symmetric (both directions) with node 0 = ego and no self-loops.
  6. the adjacency is boolean and structural, no gradient flows through it.
The present-node >= 2 filter is incidental: a node with fewer than two valid points yields
no segments in `_polyline_segments`, so it forms no edges whether filtered or not. This is
pinned by `test_present_filter_matches_all_nodes_reference`.

Run with: PYTHONPATH=src CUDA_VISIBLE_DEVICES="" python -m pytest \
    tests/test_geometric_static_vectorized.py -q
"""
from __future__ import annotations

import time

import pytest
import torch

from trac.models.spatiotemporal_interaction import (
    InteractionGraphConfig,
    SpatioTemporalInteractionBlock,
)


def _block(dtype: torch.dtype = torch.float64) -> SpatioTemporalInteractionBlock:
    """Create a geometric_static SpatioTemporalInteractionBlock in the requested dtype.

    Args:
        dtype: Floating-point dtype for module parameters and buffers.

    Returns:
        Configured SpatioTemporalInteractionBlock instance.
    """
    config = InteractionGraphConfig(graph_mode="geometric_static", hidden_dim=8, gat_heads=2,
                                    tcn_kernel_size=3)
    return SpatioTemporalInteractionBlock(config).to(dtype=dtype)


def _reference_adjacency(
    block: SpatioTemporalInteractionBlock,
    ego_prior: torch.Tensor,
    ctx_prior: torch.Tensor,
    masks: torch.Tensor,
    *,
    present_filter: bool = True,
) -> torch.Tensor:
    """Build [B, N, N] adjacency directly from the Python reference _pairwise_edges_from_priors.

    Args:
        block: Interaction block providing the reference graph builder.
        ego_prior: Ego prior positions of shape ``(B, L, 2)``.
        ctx_prior: Context prior positions of shape ``(B, N-1, L, 2)``.
        masks: Boolean presence masks of shape ``(B, N, L)``.
        present_filter: Whether to restrict candidate nodes to those with at least two valid points.

    Returns:
        Boolean adjacency tensor of shape ``(B, N, N)``.
    """
    builder = block.graph_builder
    batch, num_agents, _ = masks.shape
    adjacency = torch.zeros(batch, num_agents, num_agents, dtype=torch.bool)
    for b in range(batch):
        all_paths = torch.cat([ego_prior[b].unsqueeze(0), ctx_prior[b]], dim=0)
        all_masks = masks[b]
        if present_filter:
            nodes = [n for n in range(num_agents) if int(all_masks[n].sum()) >= 2]
        else:
            nodes = list(range(num_agents))
        for src, dst in builder._pairwise_edges_from_priors(all_paths, all_masks, nodes):
            adjacency[b, src, dst] = True
    return adjacency


def _walk(*shape: int, generator: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    """Generate a synthetic cumulative random walk trajectory tensor.

    Args:
        *shape: Target tensor dimensions with time at axis ``-2``.
        generator: PyTorch RNG for reproducible sampling.
        dtype: Floating-point dtype for the output tensor.

    Returns:
        Random walk tensor of the requested shape and dtype.
    """
    deltas = 0.5 * torch.randn(*shape, generator=generator, dtype=dtype)
    return torch.cumsum(deltas, dim=-2)


# --- 1a. boolean-adjacency equivalence on random long priors -----------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_vectorized_matches_reference_random_long_priors(seed: int) -> None:
    """Verify vectorized geometric_static adjacency matches the Python reference on random priors."""
    gen = torch.Generator().manual_seed(seed)
    block = _block()
    # L is moderate here because the comparison calls the pure-Python reference, which is the
    # O(L^2) path being replaced. Long-prior throughput is covered by the microbench instead.
    batch, agents, steps = 3, 5, 50
    ego = _walk(batch, steps, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(batch, agents - 1, steps, 2, generator=gen, dtype=torch.float64)
    # random masks, mostly present, with scattered interior gaps
    masks = torch.rand(batch, agents, steps, generator=gen) > 0.1
    masks[:, :, 0] = True  # keep at least a couple present so pairs exist
    masks[:, :, 1] = True
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref = _reference_adjacency(block, ego, ctx, masks)
    assert torch.equal(vec, ref)


# --- hand-built geometry edge cases -----------------------------------------

def _two_node_scene(path_a: list, path_b: list) -> tuple:
    """Construct a single-batch two-node scene from two equal-length coordinate lists.

    Args:
        path_a: Sequence of ``(x, y)`` coordinates for the ego agent.
        path_b: Sequence of ``(x, y)`` coordinates for the context agent.

    Returns:
        Tuple of ``(ego, ctx, masks)`` tensors for the two-node scene.
    """
    ego = torch.tensor([path_a], dtype=torch.float64)            # [1, L, 2]
    ctx = torch.tensor([[path_b]], dtype=torch.float64)          # [1, 1, L, 2]
    masks = torch.ones(1, 2, len(path_a), dtype=torch.bool)
    return ego, ctx, masks


@pytest.mark.parametrize(
    "name,path_a,path_b,expect_edge",
    [
        ("clear_cross", [(0.0, 0.0), (4.0, 4.0)], [(0.0, 4.0), (4.0, 0.0)], True),
        ("parallel_no_cross", [(0.0, 0.0), (4.0, 0.0)], [(0.0, 1.0), (4.0, 1.0)], False),
        ("collinear_overlap", [(0.0, 0.0), (4.0, 0.0)], [(2.0, 0.0), (6.0, 0.0)], True),
        ("endpoint_touch", [(0.0, 0.0), (2.0, 0.0)], [(2.0, 0.0), (2.0, 2.0)], True),
        ("t_junction_touch", [(0.0, 0.0), (4.0, 0.0)], [(2.0, 0.0), (2.0, 2.0)], True),
        ("disjoint", [(0.0, 0.0), (1.0, 0.0)], [(5.0, 5.0), (6.0, 6.0)], False),
    ],
)
def test_hand_built_geometry(name: str, path_a: list, path_b: list, expect_edge: bool) -> None:
    """Verify hand-crafted crossing, touching, collinear, and disjoint segment pairs."""
    block = _block()
    ego, ctx, masks = _two_node_scene(path_a, path_b)
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref = _reference_adjacency(block, ego, ctx, masks)
    assert torch.equal(vec, ref), name
    # symmetric edge between node 0 (ego) and node 1 (context)
    assert bool(vec[0, 0, 1]) == expect_edge, name
    assert bool(vec[0, 1, 0]) == expect_edge, name
    assert not bool(vec[0, 0, 0]) and not bool(vec[0, 1, 1]), name  # no self-loops


# --- mask / left-pack edge cases --------------------------------------------

def test_multi_gap_masked_interior() -> None:
    """Verify interior masked gaps are left-packed identically to the reference."""
    # Two non-adjacent interior points masked out; left-pack must bridge survivors so the
    # vectorized segmentation matches the reference's consecutive points[mask] pairing.
    block = _block()
    path_a = [(0.0, 0.0), (1.0, 5.0), (2.0, 0.0), (3.0, 5.0), (4.0, 0.0), (5.0, 5.0)]
    path_b = [(0.0, 2.0), (5.0, 2.0)] + [(0.0, 0.0)] * 4  # pad to equal length
    ego = torch.tensor([path_a], dtype=torch.float64)
    ctx = torch.tensor([[path_b]], dtype=torch.float64)
    masks = torch.ones(1, 2, 6, dtype=torch.bool)
    masks[0, 0, 2] = False  # mask two non-adjacent interior points of ego
    masks[0, 0, 4] = False
    masks[0, 1, 2:] = False  # context only first two points valid
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref = _reference_adjacency(block, ego, ctx, masks)
    assert torch.equal(vec, ref)


def test_double_masked_endpoints() -> None:
    """Verify masking both first and last points matches the Python reference."""
    block = _block()
    gen = torch.Generator().manual_seed(7)
    ego = _walk(1, 8, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(1, 1, 8, 2, generator=gen, dtype=torch.float64)
    masks = torch.ones(1, 2, 8, dtype=torch.bool)
    masks[0, 0, 0] = False   # mask first and last point of ego
    masks[0, 0, -1] = False
    masks[0, 1, 0] = False
    masks[0, 1, -1] = False
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref = _reference_adjacency(block, ego, ctx, masks)
    assert torch.equal(vec, ref)


def test_sub_two_point_node_excluded() -> None:
    """Verify a node with fewer than two valid points forms no edges."""
    # A node with a single valid point forms no segments and no edges.
    block = _block()
    gen = torch.Generator().manual_seed(3)
    ego = _walk(1, 10, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(1, 2, 10, 2, generator=gen, dtype=torch.float64)
    masks = torch.ones(1, 3, 10, dtype=torch.bool)
    masks[0, 2, 1:] = False  # node 2 has only one valid point
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref = _reference_adjacency(block, ego, ctx, masks)
    assert torch.equal(vec, ref)
    assert not bool(vec[0, 2].any()) and not bool(vec[0, :, 2].any())  # node 2 has no edges


def test_present_filter_matches_all_nodes_reference() -> None:
    """Verify the present-node filter agrees with the unfiltered all-nodes reference."""
    # The production >= 2 filter is incidental: filtered and all-nodes references agree, and
    # the vectorized output matches both.
    block = _block()
    gen = torch.Generator().manual_seed(9)
    ego = _walk(2, 12, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(2, 3, 12, 2, generator=gen, dtype=torch.float64)
    masks = torch.rand(2, 4, 12, generator=gen) > 0.2
    masks[0, 1, :] = False           # a fully-absent node
    masks[1, 2, 2:] = False          # a single-valid-point node
    masks[:, 0, :2] = True           # ensure ego has >= 2 valid
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref_filtered = _reference_adjacency(block, ego, ctx, masks, present_filter=True)
    ref_all = _reference_adjacency(block, ego, ctx, masks, present_filter=False)
    assert torch.equal(ref_filtered, ref_all)
    assert torch.equal(vec, ref_filtered)


def test_empty_context_and_single_agent() -> None:
    """Verify an ego-only scene with empty context produces an all-False 1x1 adjacency."""
    block = _block()
    gen = torch.Generator().manual_seed(1)
    ego = _walk(2, 20, 2, generator=gen, dtype=torch.float64)
    ctx = torch.zeros(2, 0, 20, 2, dtype=torch.float64)  # no context
    masks = torch.ones(2, 1, 20, dtype=torch.bool)
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    assert vec.shape == (2, 1, 1)
    assert not bool(vec.any())  # single agent, no edges


def test_padded_node_no_spurious_edges() -> None:
    """Verify ragged segment-count padding produces no spurious crossing edges."""
    # A long node (large segment count) next to a short node forces ragged S_max padding.
    # Padded zero-length segments must not register as crossings (valid-pair mask defends).
    block = _block()
    gen = torch.Generator().manual_seed(5)
    ego = _walk(1, 40, 2, generator=gen, dtype=torch.float64)      # 39 segments
    ctx = _walk(1, 1, 40, 2, generator=gen, dtype=torch.float64)
    masks = torch.ones(1, 2, 40, dtype=torch.bool)
    masks[0, 1, 3:] = False  # context node has only 2 valid points -> 1 segment
    vec = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    ref = _reference_adjacency(block, ego, ctx, masks)
    assert torch.equal(vec, ref)


# --- 1b. raw orientation sign equivalence on degenerate fixtures -------------

def test_orientation_sign_matches_reference() -> None:
    """Verify vectorized orientation values and signs match the scalar reference bit-for-bit."""
    builder = _block().graph_builder
    # degenerate-heavy triples (a, b, c): collinear, endpoint-coincident, near-degenerate,
    # zero-length base, plus clearly-signed cases.
    triples = [
        ((0.0, 0.0), (2.0, 0.0), (1.0, 0.0)),     # collinear -> 0
        ((0.0, 0.0), (2.0, 0.0), (1.0, 1e-12)),   # near-degenerate positive
        ((0.0, 0.0), (2.0, 0.0), (1.0, -1e-12)),  # near-degenerate negative
        ((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)),     # zero-length base -> 0
        ((0.0, 0.0), (1.0, 0.0), (0.0, 0.0)),     # c coincident with a -> 0
        ((0.0, 0.0), (3.0, 1.0), (1.0, 5.0)),     # clear positive
        ((0.0, 0.0), (3.0, 1.0), (1.0, -5.0)),    # clear negative
    ]
    a = torch.tensor([t[0] for t in triples], dtype=torch.float64)
    b = torch.tensor([t[1] for t in triples], dtype=torch.float64)
    c = torch.tensor([t[2] for t in triples], dtype=torch.float64)
    vec = SpatioTemporalInteractionBlock._orientation_vec(a, b, c)
    scalar = torch.tensor(
        [float(builder._orientation(a[i], b[i], c[i])) for i in range(len(triples))],
        dtype=torch.float64,
    )
    # bit-identical (same two products, one subtraction, same operand order)
    assert torch.equal(vec, scalar)
    assert torch.equal(torch.sign(vec), torch.sign(scalar))


# --- 1c. residual equivalence vs the loop reference on long priors -----------

def test_forward_residual_equivalence_long_priors() -> None:
    """Verify vectorized forward residual matches _forward_loop on long geometric_static priors."""
    gen = torch.Generator().manual_seed(2)
    block = _block()
    # Moderate L: _forward_loop runs the pure-Python reference builder internally.
    batch, agents, steps = 2, 4, 60
    ego = _walk(batch, steps, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(batch, agents - 1, steps, 2, generator=gen, dtype=torch.float64)
    kwargs = dict(
        ego_positions_xy=ego, ego_mask=torch.ones(batch, steps, dtype=torch.bool),
        ego_prior_xy=ego.clone(),
        context_positions_xy=ctx, context_masks=torch.ones(batch, agents - 1, steps, dtype=torch.bool),
        context_t_entry_ego_relative=torch.zeros(batch, agents - 1, dtype=torch.float64),
        context_prior_xy=ctx.clone(),
    )
    out_vec = block(graph_mode="geometric_static", dt=0.1, **kwargs)
    out_loop = block._forward_loop(graph_mode="geometric_static", dt=0.1, **kwargs)
    # Compare the residual tensor only. forward returns graph_frames=[] by default while
    # _forward_loop populates them (the 2026-06-03 contract), so the full dict differs there.
    torch.testing.assert_close(
        out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    )
    assert torch.equal(out_vec["aligned_context_mask"], out_loop["aligned_context_mask"])


# --- chunk-invariance: unchunked vs pair-chunked vs segment-axis-tiled -------

def test_chunk_invariance_pair_and_segment_tiling() -> None:
    """Verify unchunked, pair-chunked, and segment-tiled workspace budgets yield identical adjacency."""
    gen = torch.Generator().manual_seed(4)
    block = _block()
    batch, agents, steps = 2, 5, 120
    ego = _walk(batch, steps, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(batch, agents - 1, steps, 2, generator=gen, dtype=torch.float64)
    masks = torch.rand(batch, agents, steps, generator=gen) > 0.15
    masks[:, :, :2] = True

    block._geometric_workspace_budget = 10 ** 12  # unchunked
    full = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    block._geometric_workspace_budget = 50_000     # forces multiple pairs per chunk boundary
    pair_chunked = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    block._geometric_workspace_budget = 1          # forces one-pair chunks + segment tiling
    seg_tiled = block._geometric_static_adjacency(ego, ctx, masks, ego.device)

    assert torch.equal(full, pair_chunked)
    assert torch.equal(full, seg_tiled)


def test_adjacency_is_non_differentiable() -> None:
    """Verify geometric_static adjacency is boolean and detached from autograd."""
    block = _block()
    gen = torch.Generator().manual_seed(6)
    ego = _walk(1, 30, 2, generator=gen, dtype=torch.float64)
    ctx = _walk(1, 2, 30, 2, generator=gen, dtype=torch.float64)
    masks = torch.ones(1, 3, 30, dtype=torch.bool)
    adj = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    assert adj.dtype == torch.bool
    assert not adj.requires_grad  # structural, no gradient path


# --- observability: microbench (run with -k microbench -s) ------------------

def test_microbench_geometric_static_under_budget() -> None:
    """Verify batched vectorized geometric_static adjacency completes within the latency budget."""
    gen = torch.Generator().manual_seed(0)
    block = _block(dtype=torch.float32)
    batch, agents, steps = 8, 17, 600
    ego = _walk(batch, steps, 2, generator=gen, dtype=torch.float32)
    ctx = _walk(batch, agents - 1, steps, 2, generator=gen, dtype=torch.float32)
    masks = torch.ones(batch, agents, steps, dtype=torch.bool)
    start = time.perf_counter()
    adj = block._geometric_static_adjacency(ego, ctx, masks, ego.device)
    elapsed = time.perf_counter() - start
    print(f"\n[microbench] geometric_static B={batch} N={agents} L={steps}: {elapsed:.3f}s")
    assert adj.shape == (batch, agents, agents)
    # The pure-Python reference does not finish a single 600-point pair in 150s; the
    # vectorized build of the whole batch must complete in a small multiple of a second.
    assert elapsed < 20.0
