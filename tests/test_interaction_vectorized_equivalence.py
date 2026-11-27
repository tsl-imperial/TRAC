# TRAC: Equivalence + gradient gate for the vectorized SpatioTemporalInteractionBlock.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Equivalence + gradient gate for the vectorized SpatioTemporalInteractionBlock.

The block's production ``forward`` is a pure-torch batched rewrite of the per-frame
reference ``_forward_loop``. These tests are the safety gate the rewrite is allowed to
land behind. They:

* randomize the (otherwise zero-init) attention scores and other weights so a wrong
  softmax axis or head layout cannot pass silently;
* compare the ego interaction residual (the only production output) and the aligned
  context against the reference loop, exactly in fp64 and at allclose(1e-5) in fp32;
* check gradient parity through both paths;
* assert per-frame adjacency set-equality (distance mode) against the reference edge
  builder, and ego-invariance to a disconnected far cluster (pruning is unobservable);
* cover edge cases E1-E11 and verify time-chunking never changes the result;
* confirm checkpoints load strict=True (no new parameters).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from trac.models.spatiotemporal_interaction import (
    InteractionGraphBuilder,
    InteractionGraphConfig,
    SpatioTemporalInteractionBlock,
)

MODES = ("spatiotemporal_distance", "spatiotemporal_ttc", "geometric_static")
SEEDS = (0, 1, 2, 7, 13, 42)


def _randomize(block: SpatioTemporalInteractionBlock, generator: torch.Generator) -> None:
    """Perturb every learnable parameter, including the zero-init attention scores.

    Args:
        block: Interaction block whose parameters are randomised in place.
        generator: PyTorch RNG for reproducible parameter draws.
    """
    def fill(tensor: torch.Tensor) -> None:
        """Overwrite a parameter tensor with scaled Gaussian noise.

        Args:
            tensor: Parameter tensor to overwrite in place.
        """
        tensor.copy_(0.4 * torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype))

    with torch.no_grad():
        fill(block.input_proj.weight)
        fill(block.input_proj.bias)
        for gat in (block.gat1, block.gat2):
            fill(gat.proj.weight)
            fill(gat.proj.bias)
            fill(gat.skip.weight)
            fill(gat.skip.bias)
            fill(gat.src_score)
            fill(gat.dst_score)
        for tcn in (block.tcn1, block.tcn2):
            for module in tcn.net:
                if isinstance(module, nn.Conv1d):
                    fill(module.weight)
                    fill(module.bias)
        for module in block.readout:
            if isinstance(module, nn.Linear):
                fill(module.weight)
                fill(module.bias)


def _make_inputs(
    *,
    batch: int,
    context: int,
    steps: int,
    generator: torch.Generator,
    dtype: torch.dtype,
    ego_mask: torch.Tensor | None = None,
    context_mask: torch.Tensor | None = None,
) -> dict:
    """Generate random-walk ego and context inputs near the origin so all modes see edges.

    Args:
        batch: Number of scenes in the batch.
        context: Number of context agents per scene.
        steps: Number of timesteps per scene.
        generator: PyTorch RNG for reproducible trajectories.
        dtype: Floating-point dtype for coordinate tensors.
        ego_mask: Optional boolean ego validity mask of shape ``(batch, steps)``.
        context_mask: Optional boolean context validity mask of shape ``(batch, context, steps)``.

    Returns:
        Dictionary of keyword inputs for ``SpatioTemporalInteractionBlock``.
    """
    def walk(*shape: int) -> torch.Tensor:
        """Sample a cumulative random walk tensor of the given shape.

        Args:
            *shape: Tensor dimensions with time at axis ``-2``.

        Returns:
            Random walk coordinate tensor.
        """
        steps_dim = shape[-2]
        deltas = 0.5 * torch.randn(*shape, generator=generator, dtype=dtype)
        deltas[..., 0, :] = torch.randn(*shape[:-2], shape[-1], generator=generator, dtype=dtype)
        return torch.cumsum(deltas, dim=-2)

    ego = walk(batch, steps, 2)
    if ego_mask is None:
        ego_mask = torch.ones(batch, steps, dtype=torch.bool)
    inputs = {
        "ego_positions_xy": ego,
        "ego_mask": ego_mask,
        "ego_prior_xy": ego.clone(),
        "dt": 0.1,
    }
    if context > 0:
        ctx = walk(batch, context, steps, 2)
        if context_mask is None:
            context_mask = torch.ones(batch, context, steps, dtype=torch.bool)
        inputs.update(
            context_positions_xy=ctx,
            context_masks=context_mask,
            context_t_entry_ego_relative=torch.zeros(batch, context, dtype=dtype),
            context_prior_xy=ctx.clone(),
        )
    return inputs


def _build_block(mode: str, *, hidden: int, heads: int, kernel: int, dtype: torch.dtype,
                 time_chunk: int | None = None) -> SpatioTemporalInteractionBlock:
    """Construct a configured SpatioTemporalInteractionBlock for equivalence tests.

    Args:
        mode: Graph construction mode.
        hidden: Hidden feature dimension.
        heads: Number of GAT attention heads.
        kernel: Temporal convolution kernel size.
        dtype: Floating-point dtype for parameters.
        time_chunk: Optional temporal chunk size for chunked forward execution.

    Returns:
        Configured SpatioTemporalInteractionBlock instance.
    """
    config = InteractionGraphConfig(
        graph_mode=mode,
        hidden_dim=hidden,
        gat_heads=heads,
        tcn_kernel_size=kernel,
        distance_threshold_m=6.0,
        ttc_threshold=4.0,
        time_chunk=time_chunk,
    )
    block = SpatioTemporalInteractionBlock(config).to(dtype=dtype)
    return block


def _run_pair(block: SpatioTemporalInteractionBlock, mode: str, inputs: dict) -> tuple[dict, dict]:
    """Run both vectorized forward and reference _forward_loop on identical inputs.

    Args:
        block: Interaction block under test.
        mode: Graph construction mode.
        inputs: Input dictionary including ``dt``.

    Returns:
        Tuple of ``(vectorized_output, loop_output)`` dictionaries.
    """
    kwargs = dict(inputs)
    kwargs.pop("dt")
    out_vec = block(graph_mode=mode, dt=inputs["dt"], **kwargs)
    out_loop = block._forward_loop(graph_mode=mode, dt=inputs["dt"], **kwargs)
    return out_vec, out_loop


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", SEEDS)
def test_residual_equivalence_fp64(mode: str, seed: int) -> None:
    """Verify vectorized forward matches reference loop in float64 across modes and seeds."""
    generator = torch.Generator().manual_seed(seed)
    block = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=4, steps=6, generator=generator, dtype=torch.float64)
    out_vec, out_loop = _run_pair(block, mode, inputs)
    assert torch.allclose(
        out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    ), f"{mode} seed={seed} fp64 residual mismatch"
    assert torch.equal(out_vec["aligned_context_mask"], out_loop["aligned_context_mask"])
    assert torch.allclose(out_vec["aligned_context_xy"], out_loop["aligned_context_xy"])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", (0, 1, 42))
def test_residual_equivalence_fp32(mode: str, seed: int) -> None:
    """Verify vectorized forward matches reference loop in float32 within tolerance."""
    generator = torch.Generator().manual_seed(seed)
    block = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float32)
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=4, steps=6, generator=generator, dtype=torch.float32)
    out_vec, out_loop = _run_pair(block, mode, inputs)
    assert torch.allclose(
        out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-5, atol=1e-6,
    ), f"{mode} seed={seed} fp32 residual mismatch"


@pytest.mark.parametrize("mode", MODES)
def test_gradient_parity(mode: str) -> None:
    """Verify parameter gradients match between vectorized forward and reference loop."""
    generator = torch.Generator().manual_seed(3)
    block = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=3, steps=5, generator=generator, dtype=torch.float64)
    weight = torch.randn(2, 5, 2, generator=generator, dtype=torch.float64)

    def grads_for(use_vectorized: bool) -> dict[str, torch.Tensor]:
        """Compute parameter gradients for either the vectorized or loop path.

        Args:
            use_vectorized: If True run ``block.forward``; otherwise run ``block._forward_loop``.

        Returns:
            Mapping from parameter label to cloned gradient tensor.
        """
        block.zero_grad(set_to_none=True)
        kwargs = dict(inputs)
        kwargs.pop("dt")
        fn = block.forward if use_vectorized else block._forward_loop
        out = fn(graph_mode=mode, dt=inputs["dt"], **kwargs)
        loss = (out["ego_interaction_residual_xy"] * weight).sum()
        loss.backward()

        def grad(param: torch.Tensor) -> torch.Tensor:
            """Return a cloned gradient or a zero tensor when the gradient is None.

            Args:
                param: Parameter tensor to inspect.

            Returns:
                Cloned gradient tensor matching ``param`` shape.
            """
            # A param unused by a particular path (e.g. proj on an edgeless graph, where the
            # loop returns skip(x) only) gets a None grad; that is equivalent to a zero grad.
            return param.grad.clone() if param.grad is not None else torch.zeros_like(param)

        return {
            "gat1.proj": grad(block.gat1.proj.weight),
            "gat1.src_score": grad(block.gat1.src_score),
            "gat1.dst_score": grad(block.gat1.dst_score),
            "gat1.skip": grad(block.gat1.skip.weight),
            "gat2.proj": grad(block.gat2.proj.weight),
            "readout0": grad(block.readout[0].weight),
            "input_proj": grad(block.input_proj.weight),
        }

    grads_vec = grads_for(True)
    grads_loop = grads_for(False)
    for name, gvec in grads_vec.items():
        assert torch.allclose(gvec, grads_loop[name], rtol=1e-6, atol=1e-7), f"{mode} grad mismatch: {name}"


@pytest.mark.parametrize("mode", MODES)
def test_adjacency_matches_reference_frames(mode: str) -> None:
    """Per-frame pruned adjacency set-equals the reference builder's frame topology."""
    generator = torch.Generator().manual_seed(11)
    block = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float64)
    builder = block.graph_builder
    inputs = _make_inputs(batch=2, context=4, steps=5, generator=generator, dtype=torch.float64)

    ego = inputs["ego_positions_xy"]
    aligned_context_xy, aligned_context_mask = block._prepare_context(
        inputs["context_positions_xy"], inputs["context_masks"],
        inputs["context_t_entry_ego_relative"], batch_size=ego.shape[0], steps=ego.shape[1],
        device=ego.device, dtype=ego.dtype, dt=inputs["dt"],
    )
    aligned_all = torch.cat([ego.unsqueeze(1), aligned_context_xy], dim=1)
    aligned_masks = torch.cat([inputs["ego_mask"].unsqueeze(1), aligned_context_mask], dim=1)
    positions_bt = aligned_all.permute(0, 2, 1, 3).contiguous()
    presence_bt = aligned_masks.permute(0, 2, 1).contiguous()
    ego_present_bt = presence_bt[:, :, 0]
    num_agents = aligned_all.shape[1]
    no_self_loop = ~torch.eye(num_agents, dtype=torch.bool)

    velocity_bt = None
    if mode == "spatiotemporal_ttc":
        velocity = torch.zeros_like(aligned_all)
        velocity[:, :, 1:] = (aligned_all[:, :, 1:] - aligned_all[:, :, :-1]) / inputs["dt"]
        velocity_bt = velocity.permute(0, 2, 1, 3).contiguous()
    static_adjacency = None
    if mode == "geometric_static":
        static_adjacency = block._geometric_static_adjacency(
            inputs["ego_prior_xy"], inputs["context_prior_xy"], aligned_masks, ego.device,
        )

    adjacency, _ = block._build_adjacency_chunk(
        mode, positions_bt, velocity_bt, presence_bt, ego_present_bt, static_adjacency, no_self_loop,
    )  # [B,T,N,N], pruned to the ego component

    frames = builder.build_graph_frames(
        ego_positions_xy=ego, ego_mask=inputs["ego_mask"],
        context_positions_xy=aligned_context_xy, context_masks=aligned_context_mask,
        dt=inputs["dt"], graph_mode=mode,
        ego_prior_xy=inputs["ego_prior_xy"], context_prior_xy=inputs["context_prior_xy"],
    )
    ref = {}
    for frame in frames:
        nodes = frame.node_ids.tolist()
        edges = set()
        for k in range(frame.edge_index.shape[1]):
            src, dst = frame.edge_index[0, k].item(), frame.edge_index[1, k].item()
            edges.add((nodes[src], nodes[dst]))
        ref[(frame.batch_index, frame.time_index)] = edges

    batch_size, steps = ego.shape[0], ego.shape[1]
    for b in range(batch_size):
        for t in range(steps):
            got = {(i, j) for i in range(num_agents) for j in range(num_agents) if bool(adjacency[b, t, i, j])}
            assert got == ref.get((b, t), set()), f"{mode} adjacency mismatch at b={b} t={t}"


def test_disconnected_cluster_does_not_change_ego_residual() -> None:
    """E5: a far, ego-unreachable cluster with large features must not move the ego residual."""
    generator = torch.Generator().manual_seed(5)
    block = _build_block("spatiotemporal_distance", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    steps = 5
    ego = torch.zeros(1, steps, 2, dtype=torch.float64)
    ego[:, :, 0] = torch.linspace(0, 1, steps, dtype=torch.float64)
    # One near neighbour (connected to ego) and two far agents wired together but not to ego.
    near = ego + 0.2
    far_a = torch.full((1, steps, 2), 1000.0, dtype=torch.float64)
    far_b = far_a + 0.1
    context = torch.cat([near, far_a, far_b], dim=0).unsqueeze(0)
    context_mask = torch.ones(1, 3, steps, dtype=torch.bool)
    base = dict(
        ego_positions_xy=ego, ego_mask=torch.ones(1, steps, dtype=torch.bool),
        context_positions_xy=context, context_masks=context_mask,
        context_t_entry_ego_relative=torch.zeros(1, 3, dtype=torch.float64),
        ego_prior_xy=ego.clone(), context_prior_xy=context.clone(),
    )
    out_small = block(graph_mode="spatiotemporal_distance", dt=0.1, **base)
    base["context_positions_xy"] = context.clone()
    base["context_positions_xy"][0, 1:] += 5000.0  # blow up the far cluster's features
    base["context_prior_xy"] = base["context_positions_xy"].clone()
    out_big = block(graph_mode="spatiotemporal_distance", dt=0.1, **base)
    assert torch.allclose(
        out_small["ego_interaction_residual_xy"], out_big["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    )


@pytest.mark.parametrize("mode", MODES)
def test_chunking_matches_full(mode: str) -> None:
    """Verify time-chunked forward execution matches unchunked forward across all modes."""
    generator = torch.Generator().manual_seed(9)
    full = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float64, time_chunk=None)
    _randomize(full, generator)
    chunked = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float64, time_chunk=1)
    chunked.load_state_dict(full.state_dict())
    inputs = _make_inputs(batch=2, context=3, steps=7, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    kwargs = dict(inputs)
    kwargs.pop("dt")
    out_full = full(graph_mode=mode, dt=inputs["dt"], **kwargs)
    out_chunk = chunked(graph_mode=mode, dt=inputs["dt"], **kwargs)
    assert torch.allclose(
        out_full["ego_interaction_residual_xy"], out_chunk["ego_interaction_residual_xy"],
        rtol=1e-12, atol=1e-12,
    )


def test_empty_context_matches_loop() -> None:
    """E1: no context agents."""
    generator = torch.Generator().manual_seed(1)
    block = _build_block("spatiotemporal_distance", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=0, steps=5, generator=generator, dtype=torch.float64)
    out_vec, out_loop = _run_pair(block, "spatiotemporal_distance", inputs)
    assert torch.allclose(out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"])


@pytest.mark.parametrize("mode", ("spatiotemporal_distance", "geometric_static"))
def test_ego_absent_interior_matches_loop(mode: str) -> None:
    """E4: a static/geometric ego-absent interior frame is zeroed identically.

    TTC is excluded: with the project's contiguous-ego convention there are no interior ego
    gaps, and the reference loop's carry-prev-across-gaps behaviour is intentionally not
    reproduced (it would otherwise crash on the ego-only-then-multi transition it creates).
    """
    generator = torch.Generator().manual_seed(7)
    block = _build_block(mode, hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    ego_mask = torch.ones(2, 6, dtype=torch.bool)
    ego_mask[0, 3] = False
    inputs = _make_inputs(batch=2, context=3, steps=6, generator=generator, dtype=torch.float64, ego_mask=ego_mask)
    out_vec, out_loop = _run_pair(block, mode, inputs)
    assert torch.allclose(out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"])


def test_all_context_masked_frame_matches_loop() -> None:
    """E3: a frame where every context agent is absent collapses to ego-only."""
    generator = torch.Generator().manual_seed(2)
    block = _build_block("spatiotemporal_distance", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    context_mask = torch.ones(1, 2, 5, dtype=torch.bool)
    context_mask[0, :, 2] = False
    inputs = _make_inputs(
        batch=1, context=2, steps=5, generator=generator, dtype=torch.float64, context_mask=context_mask,
    )
    out_vec, out_loop = _run_pair(block, "spatiotemporal_distance", inputs)
    assert torch.allclose(out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"])


def test_ttc_first_frame_has_no_edges() -> None:
    """E (TTC): the first frame has no velocity, hence no edges."""
    generator = torch.Generator().manual_seed(4)
    block = _build_block("spatiotemporal_ttc", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    inputs = _make_inputs(batch=1, context=3, steps=4, generator=generator, dtype=torch.float64)
    ego = inputs["ego_positions_xy"]
    aligned_context_xy, aligned_context_mask = block._prepare_context(
        inputs["context_positions_xy"], inputs["context_masks"],
        inputs["context_t_entry_ego_relative"], batch_size=1, steps=4,
        device=ego.device, dtype=ego.dtype, dt=inputs["dt"],
    )
    aligned_all = torch.cat([ego.unsqueeze(1), aligned_context_xy], dim=1)
    aligned_masks = torch.cat([inputs["ego_mask"].unsqueeze(1), aligned_context_mask], dim=1)
    velocity = torch.zeros_like(aligned_all)
    velocity[:, :, 1:] = (aligned_all[:, :, 1:] - aligned_all[:, :, :-1]) / inputs["dt"]
    positions_bt = aligned_all.permute(0, 2, 1, 3).contiguous()
    velocity_bt = velocity.permute(0, 2, 1, 3).contiguous()
    presence_bt = aligned_masks.permute(0, 2, 1).contiguous()
    num_agents = aligned_all.shape[1]
    adjacency, _ = block._build_adjacency_chunk(
        "spatiotemporal_ttc", positions_bt, velocity_bt, presence_bt, presence_bt[:, :, 0],
        None, ~torch.eye(num_agents, dtype=torch.bool),
    )
    assert adjacency[:, 0].sum() == 0


def test_distance_threshold_boundary_is_inclusive() -> None:
    """E: an agent exactly at the threshold is an edge (<= is inclusive)."""
    block = _build_block("spatiotemporal_distance", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    block.config.distance_threshold_m = 2.0
    positions = torch.tensor([[[[0.0, 0.0], [2.0, 0.0]]]], dtype=torch.float64)  # [B=1,T=1,N=2,2]
    presence = torch.ones(1, 1, 2, dtype=torch.bool)
    adjacency, _ = block._build_adjacency_chunk(
        "spatiotemporal_distance", positions, None, presence, presence[:, :, 0],
        None, ~torch.eye(2, dtype=torch.bool),
    )
    assert bool(adjacency[0, 0, 0, 1]) and bool(adjacency[0, 0, 1, 0])


def test_geometric_static_equivalence_with_partial_presence() -> None:
    """Geometric equivalence on the case the reference loop previously crashed on.

    A 2-hop chain ego -- ctx0 -- ctx1 where the bridge agent ctx0 is absent at one frame.
    At that frame ctx1 must drop out of the ego component (its only link, ctx0, is gone),
    matching between the vectorized path and the (now-fixed) reference loop.
    """
    generator = torch.Generator().manual_seed(21)
    block = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0]]], dtype=torch.float64)
    ctx0 = torch.tensor([[2.0, -2.0], [2.0, -1.0], [2.0, 0.0], [2.0, 1.0], [2.0, 2.0], [2.0, 3.0]], dtype=torch.float64)
    ctx1 = torch.tensor([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [5.0, 1.0]], dtype=torch.float64)
    context = torch.stack([ctx0, ctx1], dim=0).unsqueeze(0)  # [1,2,6,2]
    context_mask = torch.ones(1, 2, 6, dtype=torch.bool)
    context_mask[0, 0, 3] = False  # bridge agent absent at frame 3
    kwargs = dict(
        ego_positions_xy=ego, ego_mask=torch.ones(1, 6, dtype=torch.bool),
        context_positions_xy=context, context_masks=context_mask,
        context_t_entry_ego_relative=torch.zeros(1, 2, dtype=torch.float64),
        ego_prior_xy=ego.clone(), context_prior_xy=context.clone(),
    )
    out_vec = block(graph_mode="geometric_static", dt=0.1, **kwargs)
    out_loop = block._forward_loop(graph_mode="geometric_static", dt=0.1, **kwargs)
    assert torch.allclose(
        out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    )


def test_geometric_static_equivalence_with_offsets_and_masks() -> None:
    """Geometric equivalence with non-zero entry offsets and partial masks (no reference crash)."""
    generator = torch.Generator().manual_seed(31)
    block = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=4, steps=8, generator=generator, dtype=torch.float64)
    inputs["context_t_entry_ego_relative"] = torch.tensor(
        [[0.0, 0.2, 0.4, 0.1], [0.3, 0.0, 0.2, 0.5]], dtype=torch.float64
    )
    inputs["context_masks"][0, 1, 5] = False
    inputs["context_masks"][1, 2, 2] = False
    kwargs = dict(inputs)
    kwargs.pop("dt")
    out_vec = block(graph_mode="geometric_static", dt=inputs["dt"], **kwargs)
    out_loop = block._forward_loop(graph_mode="geometric_static", dt=inputs["dt"], **kwargs)
    assert torch.allclose(
        out_vec["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    )


def test_geometric_static_cache_matches_uncached_and_reference() -> None:
    """scene_id-keyed crossing cache equals the uncached build and the reference loop.

    The cached static adjacency must equal the uncached build for every sample, the cached
    forward output must match both the uncached forward and the reference loop, and a second
    pass with the same scene ids must reuse the memo instead of rerunning the crossing test.
    """
    generator = torch.Generator().manual_seed(41)
    block = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    inputs = _make_inputs(batch=3, context=4, steps=10, generator=generator, dtype=torch.float64)
    inputs["context_t_entry_ego_relative"] = torch.tensor(
        [[0.0, 0.2, 0.4, 0.1], [0.3, 0.0, 0.2, 0.5], [0.1, 0.1, 0.0, 0.2]], dtype=torch.float64
    )
    inputs["context_masks"][0, 1, 5] = False
    inputs["context_masks"][2, 3, 4] = False
    kwargs = dict(inputs)
    kwargs.pop("dt")
    scene_ids = ["ind-0-1", "ind-0-2", "round-3-9"]

    # No scene ids -> cache bypassed, so these are the uncached reference outputs.
    out_uncached = block(graph_mode="geometric_static", dt=inputs["dt"], **kwargs)
    out_loop = block._forward_loop(graph_mode="geometric_static", dt=inputs["dt"], **kwargs)
    assert len(block._geo_adjacency_cache) == 0

    # Fresh block sharing weights, exercised through the cached scene-id path.
    cached_block = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    cached_block.load_state_dict(block.state_dict(), strict=True)
    calls = {"n": 0}
    original = cached_block._present_pair_crossings

    def counting(*args: Any, **kwargs_inner: Any) -> Any:
        """Increment call counter and delegate to the original crossing routine.

        Args:
            *args: Positional arguments forwarded to ``_present_pair_crossings``.
            **kwargs_inner: Keyword arguments forwarded to ``_present_pair_crossings``.

        Returns:
            Result returned by ``_present_pair_crossings``.
        """
        calls["n"] += 1
        return original(*args, **kwargs_inner)

    cached_block._present_pair_crossings = counting  # type: ignore[assignment]

    out_first = cached_block(graph_mode="geometric_static", dt=inputs["dt"], scene_ids=scene_ids, **kwargs)
    assert len(cached_block._geo_adjacency_cache) == 3  # one memo per unique scene
    cold_calls = calls["n"]
    assert cold_calls > 0  # the crossing test ran while the cache was cold

    out_second = cached_block(graph_mode="geometric_static", dt=inputs["dt"], scene_ids=scene_ids, **kwargs)
    assert calls["n"] == cold_calls  # warm cache, no further crossing computation

    for out in (out_first, out_second):
        assert torch.allclose(
            out["ego_interaction_residual_xy"], out_uncached["ego_interaction_residual_xy"],
            rtol=1e-12, atol=1e-12,
        )
        assert torch.allclose(
            out["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
            rtol=1e-9, atol=1e-9,
        )


def test_geometric_static_disk_cache_round_trip(tmp_path: Path) -> None:
    """A fresh block reads each crossing result from the shared disk cache, no recompute.

    The first block populates the on-disk L2 cache; a second block sharing weights and the same
    cache dir but an empty in-process cache must serve every scene from disk (zero crossing
    computation) and still match the reference loop.
    """
    generator = torch.Generator().manual_seed(53)
    block = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=3, steps=9, generator=generator, dtype=torch.float64)
    kwargs = dict(inputs)
    kwargs.pop("dt")
    scene_ids = ["ind-1-7", "round-2-4"]
    cache_dir = str(tmp_path / "geo")

    out_loop = block._forward_loop(graph_mode="geometric_static", dt=inputs["dt"], **kwargs)

    block.enable_disk_cache(cache_dir)
    block(graph_mode="geometric_static", dt=inputs["dt"], scene_ids=scene_ids, **kwargs)
    assert len(list((tmp_path / "geo").rglob("*.pt"))) == 2  # one file per scene with >=2 present nodes

    fresh = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    fresh.load_state_dict(block.state_dict(), strict=True)
    fresh.enable_disk_cache(cache_dir)
    calls = {"n": 0}
    original = fresh._present_pair_crossings

    def counting(*args: Any, **kwargs_inner: Any) -> Any:
        """Increment call counter and delegate to the original crossing routine.

        Args:
            *args: Positional arguments forwarded to ``_present_pair_crossings``.
            **kwargs_inner: Keyword arguments forwarded to ``_present_pair_crossings``.

        Returns:
            Result returned by ``_present_pair_crossings``.
        """
        calls["n"] += 1
        return original(*args, **kwargs_inner)

    fresh._present_pair_crossings = counting  # type: ignore[assignment]

    out_fresh = fresh(graph_mode="geometric_static", dt=inputs["dt"], scene_ids=scene_ids, **kwargs)
    assert calls["n"] == 0  # every scene served from disk, no crossing recomputation
    assert torch.allclose(
        out_fresh["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    )


def test_geometric_static_disk_cache_invalidates_on_changed_priors(tmp_path: Path) -> None:
    """A stale disk entry (same scene id, different priors) is detected and rebuilt.

    The content fingerprint guards against priors that change under a reused scene id, so the
    cache never serves an edge set that does not match the live priors.
    """
    generator = torch.Generator().manual_seed(61)
    block = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    _randomize(block, generator)
    cache_dir = str(tmp_path / "geo")
    scene_ids = ["ind-9-9", "ind-9-8"]

    first = _make_inputs(batch=2, context=3, steps=9, generator=generator, dtype=torch.float64)
    kwargs_first = dict(first)
    kwargs_first.pop("dt")
    block.enable_disk_cache(cache_dir)
    block(graph_mode="geometric_static", dt=first["dt"], scene_ids=scene_ids, **kwargs_first)

    # Different priors under the SAME scene ids; the reference is computed on the new priors.
    second = _make_inputs(batch=2, context=3, steps=9, generator=generator, dtype=torch.float64)
    kwargs_second = dict(second)
    kwargs_second.pop("dt")
    out_loop = block._forward_loop(graph_mode="geometric_static", dt=second["dt"], **kwargs_second)

    fresh = _build_block("geometric_static", hidden=8, heads=2, kernel=3, dtype=torch.float64)
    fresh.load_state_dict(block.state_dict(), strict=True)
    fresh.enable_disk_cache(cache_dir)
    calls = {"n": 0}
    original = fresh._present_pair_crossings

    def counting(*args: Any, **kwargs_inner: Any) -> Any:
        """Increment call counter and delegate to the original crossing routine.

        Args:
            *args: Positional arguments forwarded to ``_present_pair_crossings``.
            **kwargs_inner: Keyword arguments forwarded to ``_present_pair_crossings``.

        Returns:
            Result returned by ``_present_pair_crossings``.
        """
        calls["n"] += 1
        return original(*args, **kwargs_inner)

    fresh._present_pair_crossings = counting  # type: ignore[assignment]

    out_fresh = fresh(graph_mode="geometric_static", dt=second["dt"], scene_ids=scene_ids, **kwargs_second)
    assert calls["n"] > 0  # fingerprint mismatch forced a rebuild rather than a stale hit
    assert torch.allclose(
        out_fresh["ego_interaction_residual_xy"], out_loop["ego_interaction_residual_xy"],
        rtol=1e-9, atol=1e-9,
    )


def test_state_dict_loads_strict() -> None:
    """Acceptance #4: refactored module exposes no new parameters."""
    generator = torch.Generator().manual_seed(0)
    source = _build_block("spatiotemporal_distance", hidden=16, heads=2, kernel=3, dtype=torch.float32)
    _randomize(source, generator)
    fresh = _build_block("spatiotemporal_distance", hidden=16, heads=2, kernel=3, dtype=torch.float32)
    missing = fresh.load_state_dict(source.state_dict(), strict=True)
    assert missing.missing_keys == [] and missing.unexpected_keys == []


# ---------------------------------------------------------------------------
# align_context_to_ego vectorization tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_align_context_vec_equals_reference_random(dtype: torch.dtype, seed: int) -> None:
    """Randomized torch.equal check: vectorized vs reference across variable masks and offsets."""
    generator = torch.Generator().manual_seed(seed)
    B, N, T_ctx, ego_steps, dt = 3, 5, 12, 18, 0.04

    ctx_pos = torch.randn(B, N, T_ctx, 2, generator=generator, dtype=dtype)
    # Variable-length masks: randomly zero out some frames per agent.
    ctx_mask = torch.rand(B, N, T_ctx, generator=generator) > 0.25

    # Mix of negative, zero, positive, and partial horizon-exceeding offsets (in seconds).
    raw_offsets = torch.randint(-3, 10, (B, N), generator=generator).to(dtype=dtype) * dt

    # Suppress any unplaceable warnings that random offsets might trigger.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, raw_offsets, ego_steps=ego_steps, dt=dt,
        )
        aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
            ctx_pos, ctx_mask, raw_offsets, ego_steps=ego_steps, dt=dt,
        )

    assert torch.equal(aligned_v, aligned_r), f"position mismatch dtype={dtype} seed={seed}"
    assert torch.equal(mask_v, mask_r), f"mask mismatch dtype={dtype} seed={seed}"


def test_align_context_vec_empty_agents() -> None:
    """All context frames absent: outputs must be all-zero, identical to reference."""
    B, N, T_ctx, ego_steps = 2, 4, 6, 10
    ctx_pos = torch.randn(B, N, T_ctx, 2, dtype=torch.float64)
    ctx_mask = torch.zeros(B, N, T_ctx, dtype=torch.bool)
    offsets = torch.zeros(B, N, dtype=torch.float64)

    aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
        ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
    )
    aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
        ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
    )

    assert torch.equal(aligned_v, aligned_r)
    assert torch.equal(mask_v, mask_r)
    assert not mask_v.any()
    assert aligned_v.shape == (B, N, ego_steps, 2)


def test_align_context_vec_zero_context() -> None:
    """N=0: no context agents, None offset allowed, correct empty output shape."""
    B, ego_steps = 3, 8
    ctx_pos = torch.zeros(B, 0, 5, 2, dtype=torch.float64)
    ctx_mask = torch.zeros(B, 0, 5, dtype=torch.bool)

    aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
        ctx_pos, ctx_mask, None, ego_steps=ego_steps, dt=0.04,
    )
    aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
        ctx_pos, ctx_mask, None, ego_steps=ego_steps, dt=0.04,
    )

    assert torch.equal(aligned_v, aligned_r)
    assert torch.equal(mask_v, mask_r)
    assert aligned_v.shape == (B, 0, ego_steps, 2)
    assert mask_v.shape == (B, 0, ego_steps)


def test_align_context_vec_zero_ego_steps_still_flags_unplaceable() -> None:
    """ego_steps=0: present agents cannot be placed, both impls must warn identically."""
    B, N, T_ctx = 2, 3, 5
    ctx_pos = torch.randn(B, N, T_ctx, 2, dtype=torch.float64)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    offsets = torch.zeros(B, N, dtype=torch.float64)

    with pytest.warns(UserWarning, match="placed no frames within the ego horizon") as rec_v:
        aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, offsets, ego_steps=0, dt=0.04,
        )
    with pytest.warns(UserWarning, match="placed no frames within the ego horizon") as rec_r:
        aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
            ctx_pos, ctx_mask, offsets, ego_steps=0, dt=0.04,
        )

    assert str(rec_v[0].message) == str(rec_r[0].message)
    assert torch.equal(aligned_v, aligned_r)
    assert torch.equal(mask_v, mask_r)
    assert aligned_v.shape == (B, N, 0, 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_align_context_vec_negative_offsets(dtype: torch.dtype) -> None:
    """Negative offset: only local frames that map to global >= 0 are placed."""
    B, N, T_ctx, ego_steps = 1, 2, 8, 6
    ctx_pos = torch.arange(B * N * T_ctx * 2, dtype=dtype).view(B, N, T_ctx, 2)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    # Offset -3 frames, -1 frame.
    offsets = torch.tensor([[-3.0, -1.0]], dtype=dtype)

    aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
        ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
    )
    aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
        ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
    )

    assert torch.equal(aligned_v, aligned_r), f"position mismatch dtype={dtype}"
    assert torch.equal(mask_v, mask_r), f"mask mismatch dtype={dtype}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_align_context_vec_positive_offsets(dtype: torch.dtype) -> None:
    """Positive offset: context frames land at later ego timesteps."""
    B, N, T_ctx, ego_steps = 1, 2, 5, 10
    generator = torch.Generator().manual_seed(17)
    ctx_pos = torch.randn(B, N, T_ctx, 2, generator=generator, dtype=dtype)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    offsets = torch.tensor([[2.0, 4.0]], dtype=dtype)

    aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
        ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
    )
    aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
        ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
    )

    assert torch.equal(aligned_v, aligned_r), f"position mismatch dtype={dtype}"
    assert torch.equal(mask_v, mask_r), f"mask mismatch dtype={dtype}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_align_context_vec_horizon_exceeding_offsets(dtype: torch.dtype) -> None:
    """Offsets that push all frames outside the ego horizon trigger warning on both paths."""
    B, N, T_ctx, ego_steps = 2, 3, 4, 6
    ctx_pos = torch.ones(B, N, T_ctx, 2, dtype=dtype)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    # Agent (0,1) offset +50: all frames land past ego horizon.
    # Agent (1,2) offset -50: all frames land before ego start.
    offsets = torch.zeros(B, N, dtype=dtype)
    offsets[0, 1] = 50.0
    offsets[1, 2] = -50.0

    with warnings.catch_warnings(record=True) as w_vec:
        warnings.simplefilter("always")
        aligned_v, mask_v = InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
        )
    with warnings.catch_warnings(record=True) as w_ref:
        warnings.simplefilter("always")
        aligned_r, mask_r = InteractionGraphBuilder.align_context_to_ego_reference(
            ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
        )

    assert torch.equal(aligned_v, aligned_r), f"position mismatch dtype={dtype}"
    assert torch.equal(mask_v, mask_r), f"mask mismatch dtype={dtype}"
    assert len(w_vec) == 1 and len(w_ref) == 1
    assert str(w_vec[0].message) == str(w_ref[0].message)


def test_align_context_vec_valueerror_message() -> None:
    """ValueError is raised with the verbatim message when context present but offset is None."""
    expected = (
        "context_positions_xy carries context agents but context_t_entry_ego_relative "
        "is None. Refusing to silently co-start context at a zero offset; supply the "
        "true ego-relative entry offsets so neighbours are time-aligned."
    )
    ctx_pos = torch.zeros(1, 2, 3, 2)
    ctx_mask = torch.ones(1, 2, 3, dtype=torch.bool)

    with pytest.raises(ValueError) as exc_info:
        InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, None, ego_steps=5, dt=1.0,
        )
    assert str(exc_info.value) == expected


def test_align_context_vec_unplaceable_strict_raises() -> None:
    """strict=True raises ValueError when any agent has no frames in the ego horizon."""
    B, N, T_ctx, ego_steps = 1, 2, 3, 5
    ctx_pos = torch.ones(B, N, T_ctx, 2, dtype=torch.float64)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    # Both agents land entirely outside the horizon.
    offsets = torch.tensor([[100.0, -100.0]], dtype=torch.float64)
    scene_ids = ["scene-strict"]

    with pytest.raises(ValueError, match="placed no frames within the ego horizon"):
        InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
            scene_ids=scene_ids, strict=True,
        )


def test_align_context_vec_unplaceable_warns_not_raises() -> None:
    """strict=False emits a UserWarning instead of raising."""
    B, N, T_ctx, ego_steps = 1, 1, 3, 5
    ctx_pos = torch.ones(B, N, T_ctx, 2, dtype=torch.float64)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    offsets = torch.tensor([[100.0]], dtype=torch.float64)
    scene_ids = ["scene-warn"]

    with pytest.warns(UserWarning, match="placed no frames within the ego horizon"):
        InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
            scene_ids=scene_ids, strict=False,
        )


def test_align_context_vec_unplaceable_message_and_ordering() -> None:
    """Unplaceable entries listed in (batch, agent) order, message matches reference exactly."""
    B, N, T_ctx, ego_steps = 2, 3, 3, 5
    ctx_pos = torch.ones(B, N, T_ctx, 2, dtype=torch.float64)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    # Offenders: (0,0) offset=100, (0,2) offset=100, (1,1) offset=100.
    offsets = torch.zeros(B, N, dtype=torch.float64)
    offsets[0, 0] = 100.0
    offsets[0, 2] = 100.0
    offsets[1, 1] = 100.0
    scene_ids = ["batch0", "batch1"]

    msg_v = msg_r = ""
    with pytest.raises(ValueError) as exc_v:
        InteractionGraphBuilder.align_context_to_ego(
            ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
            scene_ids=scene_ids, strict=True,
        )
    msg_v = str(exc_v.value)

    with pytest.raises(ValueError) as exc_r:
        InteractionGraphBuilder.align_context_to_ego_reference(
            ctx_pos, ctx_mask, offsets, ego_steps=ego_steps, dt=1.0,
            scene_ids=scene_ids, strict=True,
        )
    msg_r = str(exc_r.value)

    assert msg_v == msg_r, "vectorized and reference produce different unplaceable messages"

    # Confirm (batch, agent) ordering: (0,0) < (0,2) < (1,1) in message order.
    pos_00 = msg_v.index("batch0[agent 0,")
    pos_02 = msg_v.index("batch0[agent 2,")
    pos_11 = msg_v.index("batch1[agent 1,")
    assert pos_00 < pos_02 < pos_11


def test_align_context_vec_grad_parity() -> None:
    """Input gradients through context positions are allclose fp64 for both paths."""
    B, N, T_ctx, ego_steps, dt = 2, 3, 8, 12, 0.1
    generator = torch.Generator().manual_seed(77)

    ctx_pos_base = torch.randn(B, N, T_ctx, 2, generator=generator, dtype=torch.float64)
    ctx_mask = torch.ones(B, N, T_ctx, dtype=torch.bool)
    ctx_mask[0, 1, 4] = False
    ctx_mask[1, 0, 0] = False
    # Mix of negative, zero, and positive offsets.
    offsets = torch.tensor(
        [[-0.2, 0.1, 0.3], [0.2, -0.1, 0.0]], dtype=torch.float64
    ) * dt

    def get_grad(use_vec: bool) -> torch.Tensor:
        """Compute input position gradient via the vectorized or reference alignment function.

        Args:
            use_vec: If True call ``align_context_to_ego``; otherwise call ``align_context_to_ego_reference``.

        Returns:
            Cloned gradient tensor with respect to ``ctx_pos_base``.
        """
        ctx = ctx_pos_base.clone().detach().requires_grad_(True)
        fn = (
            InteractionGraphBuilder.align_context_to_ego
            if use_vec
            else InteractionGraphBuilder.align_context_to_ego_reference
        )
        aligned, _ = fn(ctx, ctx_mask, offsets, ego_steps=ego_steps, dt=dt)
        aligned.sum().backward()
        return ctx.grad.clone()

    grad_vec = get_grad(True)
    grad_ref = get_grad(False)
    assert torch.allclose(grad_vec, grad_ref, rtol=1e-10, atol=1e-10), "gradient mismatch"
