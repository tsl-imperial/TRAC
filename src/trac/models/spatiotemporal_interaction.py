# TRAC: Module for spatiotemporal interaction (src/trac/models/spatiotemporal_interaction.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch
from torch import nn


@dataclass(slots=True)
class InteractionGraphConfig:
    graph_mode: str = "spatiotemporal_distance"
    hidden_dim: int = 32
    gat_heads: int = 2
    tcn_kernel_size: int = 3
    ttc_threshold: float = 2.0
    distance_threshold_m: float = 10.0
    # Time-chunk size for the vectorized forward. None auto-picks a chunk that keeps the
    # largest dense [batch, chunk, agents, agents, heads] intermediate within a memory
    # budget. Set explicitly to override. It only bounds peak memory and never changes the
    # numerical result (the per-frame computations are independent across time).
    time_chunk: int | None = None


@dataclass(slots=True)
class GraphFrame:
    batch_index: int
    time_index: int
    node_ids: torch.Tensor
    edge_index: torch.Tensor


class GraphAttentionLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, heads: int = 2) -> None:
        """Initialize the multi-head graph attention layer with a linear skip connection.

        Args:
            input_dim: Input node feature dimension.
            output_dim: Output node feature dimension (must be divisible by ``heads``).
            heads: Number of attention heads.
        """
        super().__init__()
        if output_dim % heads != 0:
            raise ValueError("output_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = output_dim // heads
        self.proj = nn.Linear(input_dim, output_dim)
        self.src_score = nn.Parameter(torch.zeros(heads, self.head_dim))
        self.dst_score = nn.Parameter(torch.zeros(heads, self.head_dim))
        self.skip = nn.Linear(input_dim, output_dim)
        self.activation = nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Apply multi-head graph attention over a sparse edge list.

        Args:
            node_features: Node features of shape ``[num_nodes, input_dim]``.
            edge_index: Directed edge index tensor ``[2, num_edges]`` as ``(src, dst)``.

        Returns:
            Updated node features of shape ``[num_nodes, output_dim]``.
        """
        if node_features.numel() == 0:
            return node_features
        projected = self.proj(node_features).view(node_features.shape[0], self.heads, self.head_dim)
        if edge_index.numel() == 0:
            return self.skip(node_features)

        src, dst = edge_index
        src_proj = projected[src]
        dst_proj = projected[dst]
        logits = self.activation((src_proj * self.src_score).sum(-1) + (dst_proj * self.dst_score).sum(-1))
        output = torch.zeros_like(projected)

        for head_index in range(self.heads):
            for destination in torch.unique(dst):
                edge_mask = dst == destination
                weights = torch.softmax(logits[edge_mask, head_index], dim=0)
                message = torch.sum(weights.unsqueeze(-1) * src_proj[edge_mask, head_index], dim=0)
                output[destination, head_index] = message

        return output.reshape(node_features.shape[0], -1) + self.skip(node_features)

    def forward_dense(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        node_active: torch.Tensor,
    ) -> torch.Tensor:
        """Batched equivalent of ``forward`` over a dense per-frame adjacency.

        Computes the same multi-head additive-attention update as the per-edge
        ``forward`` for every (batch, time, node) at once, reusing this layer's own
        parameters so it is numerically equivalent (up to float reassociation).

        Args:
            x: node features ``[batch, time, nodes, input_dim]``.
            adjacency: boolean ``[batch, time, nodes, nodes]`` where ``[..., i, j]`` is True
                when there is an edge from source ``i`` to destination ``j`` (messages flow
                source -> destination, matching ``edge_index = (src, dst)``). Self-loops and
                edges touching absent nodes must already be excluded by the caller.
            node_active: boolean ``[batch, time, nodes]`` marking nodes that participate in
                this frame (present and within a processed frame). Inactive nodes return 0,
                reproducing the per-edge path where unprocessed frames stay zero.

        Returns:
            ``[batch, time, nodes, output_dim]`` node features.
        """
        batch, time, nodes, _ = x.shape
        projected = self.proj(x).view(batch, time, nodes, self.heads, self.head_dim)
        # Per-node source and destination attention contributions, summed over head_dim.
        src_term = (projected * self.src_score).sum(-1)  # [B, T, N, heads]
        dst_term = (projected * self.dst_score).sum(-1)  # [B, T, N, heads]
        # logit[i, j] = LeakyReLU(src_term[i] + dst_term[j]) for edge i (src) -> j (dst).
        logits = self.activation(src_term.unsqueeze(3) + dst_term.unsqueeze(2))  # [B,T,i,j,heads]
        edge = adjacency.unsqueeze(-1)  # [B, T, i, j, 1] broadcast over heads
        neg = torch.finfo(logits.dtype).min
        masked = logits.masked_fill(~edge, neg)
        # Softmax over incoming edges per destination j: reduce over the source axis (dim=2).
        # Subtract the per-destination max for numerical stability, then hard-zero non-edges
        # so empty-in-degree destinations get exactly zero weight (no NaN gradient).
        max_per_dst = masked.amax(dim=2, keepdim=True)
        weights = torch.exp(masked - max_per_dst) * edge.to(logits.dtype)
        denom = weights.sum(dim=2, keepdim=True).clamp_min(torch.finfo(logits.dtype).tiny)
        weights = weights / denom  # [B, T, i, j, heads]
        # message to destination j = sum over sources i of weight[i, j] * proj[i].
        message = torch.einsum("btijh,btihd->btjhd", weights, projected)  # [B,T,j,heads,hd]
        out = message.reshape(batch, time, nodes, self.heads * self.head_dim)
        out = out + self.skip(x)
        return out * node_active.unsqueeze(-1).to(out.dtype)


class TemporalConvBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int = 3) -> None:
        """Initialize a two-layer residual 1D temporal convolution block.

        Args:
            hidden_dim: Number of input and output feature channels.
            kernel_size: Temporal convolution kernel width.
        """
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual temporal convolution to channel-first sequences.

        Args:
            x: Input tensor of shape ``[batch, hidden_dim, steps]``.

        Returns:
            Activated residual output tensor of shape ``[batch, hidden_dim, steps]``.
        """
        residual = x
        x = self.net(x)
        return self.activation(x + residual)


class InteractionGraphBuilder:
    def __init__(self, config: InteractionGraphConfig | None = None) -> None:
        """Initialize the interaction graph builder.

        Args:
            config: Optional ``InteractionGraphConfig`` controlling thresholds and mode.
        """
        self.config = config if config is not None else InteractionGraphConfig()

    @staticmethod
    def align_context_to_ego(
        context_positions_xy: torch.Tensor,
        context_masks: torch.Tensor,
        context_t_entry_ego_relative: torch.Tensor | None,
        *,
        ego_steps: int,
        dt: float,
        scene_ids: Sequence[str] | None = None,
        strict: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Align context agent trajectories onto the ego timeline via batched gather.

        Args:
            context_positions_xy: Context positions of shape ``[batch, num_context, T_ctx, 2]``.
            context_masks: Boolean context validity masks of shape ``[batch, num_context, T_ctx]``.
            context_t_entry_ego_relative: Context entry times in seconds relative to ego entry
                of shape ``[batch, num_context]``.
            ego_steps: Number of timesteps on the ego timeline.
            dt: Timestep duration in seconds.
            scene_ids: Optional scene identifiers used in diagnostic warnings/errors.
            strict: If True, raise ``ValueError`` instead of warning when an active context
                agent has no frames overlapping the ego horizon.

        Returns:
            Tuple ``(aligned_positions, aligned_masks)`` on the ego timeline with shapes
            ``[batch, num_context, ego_steps, 2]`` and ``[batch, num_context, ego_steps]``.
        """
        # Vectorized production path. Replaces the triple-nested Python loop with a
        # batched gather over the ego timeline. Numerically equivalent to
        # align_context_to_ego_reference (verified by
        # tests/test_interaction_vectorized_equivalence.py). Gradient flows through
        # the gather on context_positions_xy.
        #
        # There is deliberately no co-start fallback: if context agents are present
        # but no offset is supplied that is a wiring bug rather than a legitimate zero
        # offset, so we raise instead. An offset that places an otherwise-present
        # agent entirely outside the ego horizon is surfaced as a raised error under
        # strict (tests) or a warning at runtime, never absorbed silently.
        batch_size, num_context, T_ctx, _ = context_positions_xy.shape
        aligned_positions = torch.zeros(
            batch_size,
            num_context,
            ego_steps,
            2,
            device=context_positions_xy.device,
            dtype=context_positions_xy.dtype,
        )
        aligned_masks = torch.zeros(
            batch_size,
            num_context,
            ego_steps,
            device=context_positions_xy.device,
            dtype=torch.bool,
        )
        if num_context > 0 and context_t_entry_ego_relative is None:
            raise ValueError(
                "context_positions_xy carries context agents but context_t_entry_ego_relative "
                "is None. Refusing to silently co-start context at a zero offset; supply the "
                "true ego-relative entry offsets so neighbours are time-aligned."
            )
        if num_context == 0 or T_ctx == 0:
            # ego_steps == 0 deliberately falls through so agents with present frames
            # are still reported as unplaceable, matching the loop reference.
            return aligned_positions, aligned_masks

        # Batched integer offsets. torch.round uses half-to-even, matching
        # int(torch.round(x / dt).item()) per agent in the reference.
        offsets = torch.round(context_t_entry_ego_relative / dt).long()  # [B, N]

        # For each ego timestep t_ego the corresponding local context index is
        # local_t = t_ego - offsets[b, n]. Build this for all (b, n, t_ego) at once.
        ego_t = torch.arange(ego_steps, device=context_positions_xy.device, dtype=torch.long)
        local_t = ego_t.view(1, 1, ego_steps) - offsets.unsqueeze(-1)  # [B, N, ego_steps]

        # A placement is valid when local_t falls inside the local context window.
        valid_local = (local_t >= 0) & (local_t < T_ctx)  # [B, N, ego_steps]

        # Clamp to a valid range before gather. Out-of-range entries are masked away below.
        clamped_local = local_t.clamp(0, T_ctx - 1)  # [B, N, ego_steps]

        # Gather positions: context_positions_xy[b, n, local_t, :]. Differentiable.
        idx_xy = clamped_local.unsqueeze(-1).expand(-1, -1, -1, 2)  # [B, N, ego_steps, 2]
        gathered = context_positions_xy.gather(2, idx_xy)  # [B, N, ego_steps, 2]

        # Gather the local present flags for the candidate local frames.
        local_present = context_masks.gather(2, clamped_local)  # [B, N, ego_steps]

        # Final mask: local index must be in range AND local frame must be present.
        place_mask = valid_local & local_present  # [B, N, ego_steps]

        aligned_positions = torch.where(
            place_mask.unsqueeze(-1), gathered, torch.zeros_like(gathered)
        )
        aligned_masks = place_mask

        # Detect unplaceable agents with batched ops first, then a small Python loop
        # over only the offenders to format the message (the rare path).
        has_local_present = context_masks.any(dim=2)  # [B, N]
        has_aligned = place_mask.any(dim=2)  # [B, N]
        unplaceable_flag = has_local_present & ~has_aligned  # [B, N]

        unplaceable: list[str] = []
        if unplaceable_flag.any():
            offenders = unplaceable_flag.nonzero(as_tuple=False)  # [K, 2] in (batch, agent) order
            for pair in offenders:
                batch_index = int(pair[0].item())
                context_index = int(pair[1].item())
                offset = int(offsets[batch_index, context_index].item())
                scene = (
                    str(scene_ids[batch_index])
                    if scene_ids is not None and batch_index < len(scene_ids)
                    else f"batch_index={batch_index}"
                )
                unplaceable.append(f"{scene}[agent {context_index}, offset {offset} frames]")

        if unplaceable:
            message = (
                "context time alignment placed no frames within the ego horizon "
                f"(ego_steps={ego_steps}) for: " + ", ".join(unplaceable)
            )
            if strict:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)

        return aligned_positions, aligned_masks

    @staticmethod
    def align_context_to_ego_reference(
        context_positions_xy: torch.Tensor,
        context_masks: torch.Tensor,
        context_t_entry_ego_relative: torch.Tensor | None,
        *,
        ego_steps: int,
        dt: float,
        scene_ids: Sequence[str] | None = None,
        strict: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Loop-based reference implementation of context-to-ego temporal alignment.

        Args:
            context_positions_xy: Context positions of shape ``[batch, num_context, T_ctx, 2]``.
            context_masks: Boolean context validity masks of shape ``[batch, num_context, T_ctx]``.
            context_t_entry_ego_relative: Context entry times in seconds relative to ego entry
                of shape ``[batch, num_context]``.
            ego_steps: Number of timesteps on the ego timeline.
            dt: Timestep duration in seconds.
            scene_ids: Optional scene identifiers used in diagnostic warnings/errors.
            strict: If True, raise ``ValueError`` instead of warning for unplaceable agents.

        Returns:
            Tuple ``(aligned_positions, aligned_masks)`` on the ego timeline.
        """
        # Per-agent loop reference retained as the numerical-equivalence anchor for the
        # vectorized align_context_to_ego (see tests/test_interaction_vectorized_equivalence.py).
        # Keep fully functional. Not the production path.
        batch_size, num_context, _, _ = context_positions_xy.shape
        aligned_positions = torch.zeros(
            batch_size,
            num_context,
            ego_steps,
            2,
            device=context_positions_xy.device,
            dtype=context_positions_xy.dtype,
        )
        aligned_masks = torch.zeros(
            batch_size,
            num_context,
            ego_steps,
            device=context_positions_xy.device,
            dtype=torch.bool,
        )
        if num_context > 0 and context_t_entry_ego_relative is None:
            raise ValueError(
                "context_positions_xy carries context agents but context_t_entry_ego_relative "
                "is None. Refusing to silently co-start context at a zero offset; supply the "
                "true ego-relative entry offsets so neighbours are time-aligned."
            )
        unplaceable: list[str] = []
        for batch_index in range(batch_size):
            for context_index in range(num_context):
                present_local = torch.nonzero(
                    context_masks[batch_index, context_index], as_tuple=False
                ).flatten().tolist()
                if not present_local:
                    continue
                offset = int(torch.round(context_t_entry_ego_relative[batch_index, context_index] / dt).item())
                placed_any = False
                for local_time in present_local:
                    global_time = offset + local_time
                    if 0 <= global_time < ego_steps:
                        aligned_positions[batch_index, context_index, global_time] = context_positions_xy[
                            batch_index, context_index, local_time
                        ]
                        aligned_masks[batch_index, context_index, global_time] = True
                        placed_any = True
                if not placed_any:
                    scene = (
                        str(scene_ids[batch_index])
                        if scene_ids is not None and batch_index < len(scene_ids)
                        else f"batch_index={batch_index}"
                    )
                    unplaceable.append(f"{scene}[agent {context_index}, offset {offset} frames]")
        if unplaceable:
            message = (
                "context time alignment placed no frames within the ego horizon "
                f"(ego_steps={ego_steps}) for: " + ", ".join(unplaceable)
            )
            if strict:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
        return aligned_positions, aligned_masks

    @staticmethod
    def _polyline_segments(points: torch.Tensor, mask: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Extract consecutive 2D line segments from masked polyline points.

        Args:
            points: Polyline points of shape ``[steps, 2]``.
            mask: Boolean validity mask of shape ``[steps]``.

        Returns:
            List of ``(start_xy, end_xy)`` segment endpoint tensor pairs.
        """
        valid = points[mask]
        if valid.shape[0] < 2:
            return []
        return [(valid[index], valid[index + 1]) for index in range(valid.shape[0] - 1)]

    @staticmethod
    def _orientation(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Compute the 2D signed cross product ``(b - a) x (c - a)``.

        Args:
            a: Origin 2D point tensor.
            b: Second 2D point tensor.
            c: Third 2D point tensor.

        Returns:
            Scalar signed area / orientation tensor.
        """
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _segments_intersect(self, p1: torch.Tensor, p2: torch.Tensor, q1: torch.Tensor, q2: torch.Tensor) -> bool:
        """Test whether two 2D line segments intersect inclusively.

        Args:
            p1: Start point of first segment.
            p2: End point of first segment.
            q1: Start point of second segment.
            q2: End point of second segment.

        Returns:
            True if the segments cross, touch, or are collinear with opposite orientations.
        """
        o1 = self._orientation(p1, p2, q1)
        o2 = self._orientation(p1, p2, q2)
        o3 = self._orientation(q1, q2, p1)
        o4 = self._orientation(q1, q2, p2)
        return bool((o1 * o2 <= 0) and (o3 * o4 <= 0))

    def _paths_cross(self, path_a: torch.Tensor, mask_a: torch.Tensor, path_b: torch.Tensor, mask_b: torch.Tensor) -> bool:
        """Return whether any valid segment of ``path_a`` intersects any segment of ``path_b``.

        Args:
            path_a: First polyline of shape ``[steps, 2]``.
            mask_a: Boolean validity mask for ``path_a``.
            path_b: Second polyline of shape ``[steps, 2]``.
            mask_b: Boolean validity mask for ``path_b``.

        Returns:
            True if at least one pair of valid segments intersects.
        """
        for seg_a in self._polyline_segments(path_a, mask_a):
            for seg_b in self._polyline_segments(path_b, mask_b):
                if self._segments_intersect(*seg_a, *seg_b):
                    return True
        return False

    def _pairwise_edges_from_priors(
        self,
        node_paths: torch.Tensor,
        node_masks: torch.Tensor,
        present_nodes: list[int],
    ) -> set[tuple[int, int]]:
        """Build directed edges between distinct nodes whose prior polylines cross.

        Args:
            node_paths: Prior polylines of shape ``[num_nodes, steps, 2]``.
            node_masks: Boolean validity masks of shape ``[num_nodes, steps]``.
            present_nodes: Indices of candidate nodes to compare pairwise.

        Returns:
            Set of directed ``(src, dst)`` node index pairs with crossing priors.
        """
        edges: set[tuple[int, int]] = set()
        for src in present_nodes:
            for dst in present_nodes:
                if src == dst:
                    continue
                if self._paths_cross(node_paths[src], node_masks[src], node_paths[dst], node_masks[dst]):
                    edges.add((src, dst))
        return edges

    @staticmethod
    def _ttc_edge(
        src_pos: torch.Tensor,
        dst_pos: torch.Tensor,
        src_prev: torch.Tensor,
        dst_prev: torch.Tensor,
        dt: float,
        threshold: float,
    ) -> bool:
        """Test whether two agents satisfy the closest-approach TTC edge criterion.

        Args:
            src_pos: Current 2D position of source agent.
            dst_pos: Current 2D position of destination agent.
            src_prev: Previous-frame 2D position of source agent.
            dst_prev: Previous-frame 2D position of destination agent.
            dt: Timestep duration in seconds.
            threshold: Maximum time-to-closest-approach in seconds.

        Returns:
            True if the pair is converging with non-zero relative speed and
            time-to-closest-approach within ``[0, threshold]``.
        """
        rel_pos = dst_pos - src_pos
        rel_vel = (dst_pos - dst_prev) / dt - (src_pos - src_prev) / dt
        rel_speed_sq = torch.dot(rel_vel, rel_vel)
        if float(rel_speed_sq) <= 1e-8:
            return False
        ttc = -torch.dot(rel_pos, rel_vel) / rel_speed_sq
        if float(ttc) < 0.0 or float(ttc) > threshold:
            return False
        closest = rel_pos + ttc * rel_vel
        return bool(torch.linalg.norm(closest) <= torch.linalg.norm(rel_pos))

    def _pairwise_edges_from_positions(
        self,
        node_positions: torch.Tensor,
        previous_positions: torch.Tensor | None,
        present_nodes: list[int],
        *,
        graph_mode: str,
        dt: float,
    ) -> set[tuple[int, int]]:
        """Build directed edges for a single frame from agent positions.

        Args:
            node_positions: Current-frame positions of shape ``[num_agents, 2]``.
            previous_positions: Previous-frame positions of shape ``[num_agents, 2]``,
                or None on the first valid frame.
            present_nodes: Node indices active in the current frame.
            graph_mode: Distance or TTC interaction graph mode.
            dt: Timestep duration in seconds.

        Returns:
            Set of directed ``(src, dst)`` edge tuples active in the frame.
        """
        edges: set[tuple[int, int]] = set()
        for src in present_nodes:
            for dst in present_nodes:
                if src == dst:
                    continue
                if graph_mode == "spatiotemporal_distance":
                    if torch.linalg.norm(node_positions[src] - node_positions[dst]) <= self.config.distance_threshold_m:
                        edges.add((src, dst))
                elif graph_mode == "spatiotemporal_ttc":
                    # No previous frame (the first processed frame) means no velocity and
                    # therefore no TTC edges. The earlier code raised KeyError here, which
                    # crashed TTC on any first frame that already had a context agent
                    # present, so this path was effectively unusable.
                    if previous_positions is not None and self._ttc_edge(
                        node_positions[src],
                        node_positions[dst],
                        previous_positions[src],
                        previous_positions[dst],
                        dt,
                        self.config.ttc_threshold,
                    ):
                        edges.add((src, dst))
                else:
                    raise KeyError(f"Unsupported graph_mode: {graph_mode}")
        return edges

    @staticmethod
    def _prune_to_ego_component(node_ids: list[int], edges: set[tuple[int, int]]) -> tuple[list[int], set[tuple[int, int]]]:
        """Keep only nodes and edges in the undirected connected component of ego (node 0).

        Args:
            node_ids: Present node identifiers for the frame.
            edges: Directed edge pairs among ``node_ids``.

        Returns:
            Tuple ``(kept_nodes, kept_edges)`` restricted to the ego component.
        """
        adjacency: dict[int, set[int]] = {node_id: set() for node_id in node_ids}
        for src, dst in edges:
            adjacency.setdefault(src, set()).add(dst)
            adjacency.setdefault(dst, set()).add(src)
        stack = [0]
        connected: set[int] = set()
        while stack:
            node = stack.pop()
            if node in connected:
                continue
            connected.add(node)
            stack.extend(adjacency.get(node, ()))
        kept_nodes = [node_id for node_id in node_ids if node_id in connected]
        kept_edges = {(src, dst) for src, dst in edges if src in connected and dst in connected}
        return kept_nodes, kept_edges

    def build_graph_frames(
        self,
        *,
        ego_positions_xy: torch.Tensor,
        ego_mask: torch.Tensor,
        context_positions_xy: torch.Tensor,
        context_masks: torch.Tensor,
        dt: float,
        graph_mode: str,
        ego_prior_xy: torch.Tensor | None = None,
        context_prior_xy: torch.Tensor | None = None,
    ) -> list[GraphFrame]:
        """Construct per-frame sparse ``GraphFrame`` objects pruned to the ego component.

        Args:
            ego_positions_xy: Ego positions of shape ``[batch, steps, 2]``.
            ego_mask: Boolean ego validity mask of shape ``[batch, steps]``.
            context_positions_xy: Ego-aligned context positions ``[batch, num_context, steps, 2]``.
            context_masks: Ego-aligned context masks ``[batch, num_context, steps]``.
            dt: Timestep duration in seconds.
            graph_mode: Graph topology mode (``spatiotemporal_distance``,
                ``spatiotemporal_ttc``, or ``geometric_static``).
            ego_prior_xy: Optional ego prior positions required for ``geometric_static``.
            context_prior_xy: Optional context prior positions required for ``geometric_static``.

        Returns:
            List of ``GraphFrame`` instances for every valid ``(batch, time)`` frame.
        """
        batch_size, steps, _ = ego_positions_xy.shape
        frames: list[GraphFrame] = []

        static_edges_by_batch: list[set[tuple[int, int]] | None] = [None] * batch_size
        if graph_mode == "geometric_static":
            if ego_prior_xy is None or context_prior_xy is None:
                raise ValueError("geometric_static requires ego_prior_xy and context_prior_xy.")
            for batch_index in range(batch_size):
                all_paths = torch.cat([ego_prior_xy[batch_index].unsqueeze(0), context_prior_xy[batch_index]], dim=0)
                all_masks = torch.cat([ego_mask[batch_index].unsqueeze(0), context_masks[batch_index]], dim=0)
                static_edges_by_batch[batch_index] = self._pairwise_edges_from_priors(
                    all_paths,
                    all_masks,
                    list(range(all_paths.shape[0])),
                )

        for batch_index in range(batch_size):
            previous_positions = None
            for time_index in range(steps):
                present_nodes = [0]
                node_positions = [ego_positions_xy[batch_index, time_index]]
                if ego_mask[batch_index, time_index] is not True and not bool(ego_mask[batch_index, time_index]):
                    continue
                for context_index in range(context_positions_xy.shape[1]):
                    if bool(context_masks[batch_index, context_index, time_index]):
                        present_nodes.append(context_index + 1)
                        node_positions.append(context_positions_xy[batch_index, context_index, time_index])
                if len(present_nodes) == 1:
                    frames.append(
                        GraphFrame(
                            batch_index=batch_index,
                            time_index=time_index,
                            node_ids=torch.tensor([0], dtype=torch.long, device=ego_positions_xy.device),
                            edge_index=torch.zeros(2, 0, dtype=torch.long, device=ego_positions_xy.device),
                        )
                    )
                    # Carry the full per-agent positions (absent agents keep their zero-filled
                    # aligned slot) so the next frame's TTC finite difference can index a
                    # complete [num_agents, 2] previous-frame tensor. The earlier code stored
                    # only the ego row here, which made the following multi-agent frame index
                    # out of bounds.
                    full_positions = torch.zeros(
                        context_positions_xy.shape[1] + 1,
                        2,
                        device=ego_positions_xy.device,
                        dtype=ego_positions_xy.dtype,
                    )
                    full_positions[0] = ego_positions_xy[batch_index, time_index]
                    full_positions[1:] = context_positions_xy[batch_index, :, time_index]
                    previous_positions = full_positions
                    continue

                all_positions = torch.zeros(
                    context_positions_xy.shape[1] + 1,
                    2,
                    device=ego_positions_xy.device,
                    dtype=ego_positions_xy.dtype,
                )
                all_positions[0] = ego_positions_xy[batch_index, time_index]
                all_positions[1:] = context_positions_xy[batch_index, :, time_index]
                if graph_mode == "geometric_static":
                    # The static edge set spans all prior nodes, so restrict it to the agents
                    # present this frame before pruning. Without this, a static edge that
                    # connects two ego-reachable agents one of which is absent this frame
                    # survives into kept_edges but has no entry in remap, raising KeyError.
                    present_set = set(present_nodes)
                    edges = {
                        (src, dst)
                        for src, dst in (static_edges_by_batch[batch_index] or set())
                        if src in present_set and dst in present_set
                    }
                else:
                    edges = self._pairwise_edges_from_positions(
                        all_positions,
                        previous_positions,
                        present_nodes,
                        graph_mode=graph_mode,
                        dt=dt,
                    )
                kept_nodes, kept_edges = self._prune_to_ego_component(present_nodes, edges)
                remap = {node_id: index for index, node_id in enumerate(kept_nodes)}
                if kept_edges:
                    edge_index = torch.tensor(
                        [[remap[src], remap[dst]] for src, dst in sorted(kept_edges)],
                        dtype=torch.long,
                        device=ego_positions_xy.device,
                    ).t().contiguous()
                else:
                    edge_index = torch.zeros(2, 0, dtype=torch.long, device=ego_positions_xy.device)
                frames.append(
                    GraphFrame(
                        batch_index=batch_index,
                        time_index=time_index,
                        node_ids=torch.tensor(kept_nodes, dtype=torch.long, device=ego_positions_xy.device),
                        edge_index=edge_index,
                    )
                )
                previous_positions = all_positions
        return frames


# Element budget bounding the dense geometric-static crossing intermediate, mirroring the
# 8M-element style of _auto_time_chunk. It caps the total live elements per crossing chunk,
# so memory stays bounded for any agent count and any prior length. It is a tuning constant,
# not a correctness knob, and is overridable per instance via _geometric_workspace_budget
# (used by tests to force pair-chunking and segment-axis tiling).
_GEOMETRIC_WORKSPACE_BUDGET = 8_000_000


class SpatioTemporalInteractionBlock(nn.Module):
    def __init__(self, config: InteractionGraphConfig | None = None) -> None:
        """Initialize the Module 2 GAT + TCN spatio-temporal interaction block.

        Args:
            config: Optional ``InteractionGraphConfig`` specifying graph topology,
                channel width, attention heads, and TCN kernel size.
        """
        super().__init__()
        self.config = config if config is not None else InteractionGraphConfig()
        self.graph_type = self.config.graph_mode
        self.graph_builder = InteractionGraphBuilder(self.config)
        hidden_dim = self.config.hidden_dim
        self.input_proj = nn.Linear(2, hidden_dim)
        self.gat1 = GraphAttentionLayer(hidden_dim, hidden_dim, heads=self.config.gat_heads)
        self.tcn1 = TemporalConvBlock(hidden_dim, kernel_size=self.config.tcn_kernel_size)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim, heads=self.config.gat_heads)
        self.tcn2 = TemporalConvBlock(hidden_dim, kernel_size=self.config.tcn_kernel_size)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        # Per-sample memo of the static prior-crossing adjacency, keyed by a stable scene id.
        # A plain dict, not a buffer or parameter, so it never enters state_dict and strict
        # checkpoint loads stay unaffected. Each value is (present_nodes, [P, P] bool result).
        # This is the L1 (in-process) tier. The optional disk directory below is the L2 tier,
        # shared across processes and runs, consulted only on an L1 miss.
        self._geo_adjacency_cache: dict[Any, tuple] = {}
        self._geo_adjacency_cache_dir: str | None = None
        # Plain Python attribute toggled by _configure_bf16_autocast() in train.py.
        # NOT an nn.Parameter or buffer so strict checkpoint loading is unaffected.
        self.bf16_autocast = False

    def enable_disk_cache(self, cache_dir: str | None) -> None:
        """Point the static-adjacency L2 cache at a directory shared across runs.

        Pass None to disable. When unset, the build falls back to the LOT_GEO_ADJ_CACHE_DIR
        environment variable, so a single setting at the training entry point reaches every
        model build without threading the path through each constructor.

        Args:
            cache_dir: Directory path for L2 cache files, or None to disable.
        """
        self._geo_adjacency_cache_dir = cache_dir or None

    @staticmethod
    def _geo_fingerprint(
        present_nodes: tuple, seg_start: torch.Tensor, seg_end: torch.Tensor, seg_valid: torch.Tensor
    ) -> str:
        """Content hash of the exact inputs to the crossing test for one scene.

        Two scenes that share a key but differ in their priors or alignment masks (for
        instance after the priors are regenerated) produce different fingerprints, so a stale
        L2 entry is detected and rebuilt instead of silently reused. Computed only on an L1
        miss, so its cost is paid once per scene per process, never per step.

        Args:
            present_nodes: Tuple of agent indices with at least two valid prior points.
            seg_start: Segment start points tensor of shape ``[P, S_max, 2]``.
            seg_end: Segment end points tensor of shape ``[P, S_max, 2]``.
            seg_valid: Boolean segment validity mask of shape ``[P, S_max]``.

        Returns:
            32-character hexadecimal BLAKE2b content digest.
        """
        digest = hashlib.blake2b(digest_size=16)
        digest.update(repr(tuple(int(node) for node in present_nodes)).encode())
        for tensor in (seg_start, seg_end, seg_valid):
            digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
        return digest.hexdigest()

    @staticmethod
    def _geo_disk_path(cache_dir: str, key: Any) -> str:
        """Sharded path for one scene id. The shard byte keeps any single directory small.

        Args:
            cache_dir: Root directory of the L2 disk cache.
            key: Stable scene identifier.

        Returns:
            Filesystem path to the sharded ``.pt`` cache entry.
        """
        key_str = str(key)
        shard = hashlib.blake2b(key_str.encode(), digest_size=1).hexdigest()
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", key_str)
        return os.path.join(cache_dir, shard, safe + ".pt")

    @staticmethod
    def _geo_disk_read(path: str) -> dict | None:
        """Load one L2 entry, treating any missing or unreadable file as a plain miss.

        Args:
            path: Filesystem path to the cached ``.pt`` file.

        Returns:
            Deserialized cache payload dictionary, or None on miss/error.
        """
        if not os.path.exists(path):
            return None
        try:
            try:
                # weights_only restricts unpickling to plain tensors and builtins, which is all
                # an entry holds; the fallback covers torch versions without the keyword.
                return torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                return torch.load(path, map_location="cpu")
        except Exception:
            return None

    @staticmethod
    def _geo_disk_write(path: str, payload: dict) -> None:
        """Atomically write one L2 entry. A failed write degrades to L1 only, never raises.

        Args:
            path: Destination filesystem path for the cache entry.
            payload: Dictionary payload to serialize with ``torch.save``.
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            handle, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
            os.close(handle)
            try:
                torch.save(payload, tmp)
                os.replace(tmp, path)
            except Exception:
                if os.path.exists(tmp):
                    os.remove(tmp)
        except Exception:
            return

    def _resolve_scene_crossing(
        self,
        key: Any,
        all_paths: torch.Tensor,
        all_masks: torch.Tensor,
        num_agents: int,
        budget: int,
        device: torch.device,
        disk_dir: str | None,
    ) -> tuple[tuple, torch.Tensor | None]:
        """Crossing result for one scene, served from the L2 disk cache when possible.

        Returns ``(present_nodes, result)`` where present_nodes are the agent indices with at
        least two valid prior points and result is their [P, P] bool crossing matrix, or None
        when fewer than two are present. On an L2 hit the O(N^2 L^2) crossing test is skipped
        entirely; on a miss it runs once and the result is written back for every later run.

        Args:
            key: Stable scene identifier for L2 cache lookup, or None to bypass disk caching.
            all_paths: Stacked ego and context prior polylines ``[num_agents, steps, 2]``.
            all_masks: Stacked boolean validity masks ``[num_agents, steps]``.
            num_agents: Total number of agents in the scene.
            budget: Maximum live element budget for crossing intermediates.
            device: Target tensor device for the returned matrix.
            disk_dir: Optional L2 cache directory path.

        Returns:
            Tuple ``(present_nodes, result)`` where ``result`` is a ``[P, P]`` boolean
            tensor on ``device`` or None if fewer than two agents have segments.
        """
        present_nodes = tuple(
            node for node in range(num_agents) if int(all_masks[node].sum()) >= 2
        )
        if len(present_nodes) < 2:
            return present_nodes, None
        seg_start, seg_end, seg_valid = self._left_packed_segments(
            all_paths, all_masks, list(present_nodes)
        )
        use_disk = bool(disk_dir) and key is not None
        fingerprint = None
        path = None
        if use_disk:
            fingerprint = self._geo_fingerprint(present_nodes, seg_start, seg_end, seg_valid)
            path = self._geo_disk_path(disk_dir, key)
            payload = self._geo_disk_read(path)
            if (
                payload is not None
                and payload.get("scene_id") == key
                and payload.get("fingerprint") == fingerprint
            ):
                disk_result = payload.get("result")
                return (
                    tuple(payload["present_nodes"]),
                    None if disk_result is None else disk_result.to(device),
                )
        result = self._present_pair_crossings(seg_start, seg_end, seg_valid, budget)
        if use_disk:
            self._geo_disk_write(
                path,
                {
                    "scene_id": key,
                    "fingerprint": fingerprint,
                    "present_nodes": list(present_nodes),
                    "result": result.detach().to("cpu"),
                },
            )
        return present_nodes, result

    def _prepare_context(
        self,
        context_positions_xy: torch.Tensor | None,
        context_masks: torch.Tensor | None,
        context_t_entry_ego_relative: torch.Tensor | None,
        *,
        batch_size: int,
        steps: int,
        device: torch.device,
        dtype: torch.dtype,
        dt: float,
        scene_ids: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize and temporally align optional context trajectories onto the ego horizon.

        Args:
            context_positions_xy: Optional context positions ``[batch, num_context, T_ctx, 2]``.
            context_masks: Optional boolean masks ``[batch, num_context, T_ctx]``.
            context_t_entry_ego_relative: Optional context entry times relative to ego entry.
            batch_size: Batch size.
            steps: Ego timeline length.
            device: Target tensor device.
            dtype: Target floating-point dtype.
            dt: Timestep duration in seconds.
            scene_ids: Optional scene identifiers for warning messages.

        Returns:
            Tuple ``(aligned_positions, aligned_masks)`` on the ego timeline.
        """
        if context_positions_xy is None:
            return (
                torch.zeros(batch_size, 0, steps, 2, device=device, dtype=dtype),
                torch.zeros(batch_size, 0, steps, device=device, dtype=torch.bool),
            )
        if context_masks is None:
            context_masks = torch.ones(context_positions_xy.shape[:-1], device=device, dtype=torch.bool)
        return self.graph_builder.align_context_to_ego(
            context_positions_xy.to(device=device, dtype=dtype),
            context_masks.to(device=device, dtype=torch.bool),
            context_t_entry_ego_relative.to(device=device, dtype=dtype) if context_t_entry_ego_relative is not None else None,
            ego_steps=steps,
            dt=dt,
            scene_ids=scene_ids,
        )

    @staticmethod
    def _auto_time_chunk(
        batch_size: int, num_agents: int, heads: int, steps: int, override: int | None
    ) -> int:
        """Largest time-chunk keeping the dense [B, Tc, N, N, heads] intermediates bounded.

        Pure memory control. The per-frame computation is independent across time, so the
        chunk size never changes the numerical result. ``forward_dense`` materializes several
        tensors of this shape at once (logits, masked logits, exp weights, plus an einsum
        workspace) and autograd retains them for the backward pass, so the true peak is a
        small multiple of one tensor. The budget below targets one such tensor; set
        ``config.time_chunk`` explicitly to tune for a specific card.

        Args:
            batch_size: Batch size.
            num_agents: Total agents per scene including ego.
            heads: Number of GAT attention heads.
            steps: Total number of timesteps.
            override: Optional explicit chunk size override.

        Returns:
            Positive chunk length in ``[1, steps]``.
        """
        if override is not None and override > 0:
            return min(int(override), steps)
        budget_elements = 8_000_000
        per_step = max(1, batch_size * num_agents * num_agents * max(1, heads))
        return max(1, min(steps, budget_elements // per_step))

    def _geometric_static_adjacency(
        self,
        ego_prior_xy: torch.Tensor | None,
        context_prior_xy: torch.Tensor | None,
        aligned_masks: torch.Tensor,
        device: torch.device,
        scene_ids: Sequence[Any] | None = None,
    ) -> torch.Tensor:
        """Static [B, N, N] prior-crossing adjacency, built once per batch (vectorized).

        For each batch element this left-packs every present node's masked prior into
        consecutive segments, then tests all ordered present-node pairs for a polyline
        crossing in batched tensor ops. A valid-segment-pair mask is applied before the
        any-reduction so zero-padded segments never register a false crossing. The edge set
        is identical to the reference InteractionGraphBuilder._pairwise_edges_from_priors,
        which is retained unchanged as the equivalence anchor. Only nodes with at least two
        present prior points can form a polyline, so the candidate set is restricted to them
        (others cross nothing), matching the reference.

        Memory is bounded by a workspace element budget. Ordered pairs are processed in
        chunks and the source segment axis is tiled, so no single intermediate exceeds the
        budget for any agent count or any prior length. Every reduction is a pure logical OR
        over disjoint sub-blocks, so chunking and tiling are numerically identical to the
        unchunked build. The orientation arithmetic mirrors InteractionGraphBuilder._orientation
        exactly, two products and one subtraction in the same operand order, so the inclusive
        crossing predicate matches the scalar reference sign for sign.

        When ``scene_ids`` supplies a stable per-sample key, each sample's crossing result is
        memoized and reused on later forward passes. A sample's priors and alignment masks are
        fixed for the whole run (the route prior is a deterministic input, context is clipped to
        the ego window so alignment never reaches the batch padding region, and there is no
        per-epoch augmentation), so the cached edge set is the exact value the build would
        recompute. This removes the O(N^2 L^2) crossing test from every step after a sample is
        first seen. The memo has two tiers, an in-process L1 dict and an optional on-disk L2
        directory (set via enable_disk_cache or the LOT_GEO_ADJ_CACHE_DIR environment variable)
        that is shared across processes and runs, so the crossing test is paid once ever rather
        than once per process. With no key the build runs uncached, so the default path is
        bit-for-bit the original. The contract is that one scene id maps to one fixed (priors,
        masks) pair, so callers must pass globally unique, stable ids (the dataset scene id
        satisfies this) and the L2 entry carries a content fingerprint that rebuilds it if the
        priors ever change under the same id.

        Args:
            ego_prior_xy: Ego prior polylines of shape ``[B, T, 2]``.
            context_prior_xy: Context prior polylines of shape ``[B, N-1, T, 2]``.
            aligned_masks: Stacked boolean validity masks of shape ``[B, N, T]``.
            device: Target tensor device.
            scene_ids: Optional per-sample stable scene identifiers for L1/L2 caching.

        Returns:
            Boolean static crossing adjacency tensor of shape ``[B, N, N]``.
        """
        if ego_prior_xy is None or context_prior_xy is None:
            raise ValueError("geometric_static requires ego_prior_xy and context_prior_xy.")
        batch_size, num_agents, _ = aligned_masks.shape
        adjacency = torch.zeros(batch_size, num_agents, num_agents, dtype=torch.bool, device=device)
        budget = getattr(self, "_geometric_workspace_budget", _GEOMETRIC_WORKSPACE_BUDGET)
        cache = self._geo_adjacency_cache
        disk_dir = self._geo_adjacency_cache_dir or os.environ.get("LOT_GEO_ADJ_CACHE_DIR")
        for batch_index in range(batch_size):
            key = (
                scene_ids[batch_index]
                if scene_ids is not None and batch_index < len(scene_ids)
                else None
            )
            cached = cache.get(key) if key is not None else None
            if cached is not None:
                present_nodes, result = cached
            else:
                all_paths = torch.cat(
                    [ego_prior_xy[batch_index].unsqueeze(0), context_prior_xy[batch_index]], dim=0
                )
                all_masks = aligned_masks[batch_index]
                present_nodes, result = self._resolve_scene_crossing(
                    key, all_paths, all_masks, num_agents, budget, device, disk_dir
                )
                if key is not None:
                    cache[key] = (present_nodes, None if result is None else result.to(device))
            if result is None:
                continue
            node_index = torch.as_tensor(present_nodes, device=device, dtype=torch.long)
            sub = adjacency[batch_index]
            sub[node_index[:, None], node_index[None, :]] = result.to(device)
        return adjacency

    @staticmethod
    def _left_packed_segments(
        all_paths: torch.Tensor, all_masks: torch.Tensor, present_nodes: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per present node, mirror _polyline_segments: valid = path[mask] (left-packed),
        then consecutive (start, end) pairs. Pad the ragged per-node segment counts to
        S_max with a boolean valid mask so padded entries can be excluded before reduction.
        Every present node has at least two valid points, so it has at least one segment.

        Args:
            all_paths: Per-agent polylines of shape ``[num_agents, steps, 2]``.
            all_masks: Per-agent boolean validity masks of shape ``[num_agents, steps]``.
            present_nodes: Indices of agents with at least two valid points.

        Returns:
            Tuple ``(seg_start, seg_end, seg_valid)`` with shapes ``[P, S_max, 2]``,
            ``[P, S_max, 2]``, and ``[P, S_max]``.
        """
        device = all_paths.device
        dtype = all_paths.dtype
        packed = [all_paths[node][all_masks[node]] for node in present_nodes]
        s_max = max(int(valid.shape[0]) - 1 for valid in packed)
        num_present = len(present_nodes)
        seg_start = torch.zeros(num_present, s_max, 2, device=device, dtype=dtype)
        seg_end = torch.zeros(num_present, s_max, 2, device=device, dtype=dtype)
        seg_valid = torch.zeros(num_present, s_max, dtype=torch.bool, device=device)
        for position, valid in enumerate(packed):
            n_seg = int(valid.shape[0]) - 1
            seg_start[position, :n_seg] = valid[:-1]
            seg_end[position, :n_seg] = valid[1:]
            seg_valid[position, :n_seg] = True
        return seg_start, seg_end, seg_valid

    @staticmethod
    def _orientation_vec(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Vectorized signed cross product, the literal operand order of
        InteractionGraphBuilder._orientation: (b0-a0)*(c1-a1) - (b1-a1)*(c0-a0). Two
        products and one subtraction, no fused-multiply-add or reassociating primitive, so
        each output element has the same sign as the scalar reference. a, b, c are [..., 2].

        Args:
            a: Origin 2D points tensor of shape ``[..., 2]``.
            b: Second 2D points tensor of shape ``[..., 2]``.
            c: Third 2D points tensor of shape ``[..., 2]``.

        Returns:
            Broadcasted signed cross-product tensor of shape ``[...]``.
        """
        return ((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))

    @classmethod
    def _segments_cross_vec(
        cls, p1: torch.Tensor, p2: torch.Tensor, q1: torch.Tensor, q2: torch.Tensor
    ) -> torch.Tensor:
        """Inclusive segment-intersection predicate matching _segments_intersect:
        (o1*o2 <= 0) and (o3*o4 <= 0), so collinear and touching segments count as crossing.
        Inputs broadcast over leading and segment axes; returns the broadcasted boolean.

        Args:
            p1: First segment start points ``[..., 2]``.
            p2: First segment end points ``[..., 2]``.
            q1: Second segment start points ``[..., 2]``.
            q2: Second segment end points ``[..., 2]``.

        Returns:
            Broadcasted boolean intersection tensor.
        """
        o1 = cls._orientation_vec(p1, p2, q1)
        o2 = cls._orientation_vec(p1, p2, q2)
        o3 = cls._orientation_vec(q1, q2, p1)
        o4 = cls._orientation_vec(q1, q2, p2)
        return (o1 * o2 <= 0) & (o3 * o4 <= 0)

    @classmethod
    def _present_pair_crossings(
        cls,
        seg_start: torch.Tensor,
        seg_end: torch.Tensor,
        seg_valid: torch.Tensor,
        budget: int,
    ) -> torch.Tensor:
        """Boolean [P, P] crossing matrix over present nodes (diagonal stays False).

        Ordered pairs are enumerated LAZILY in workspace-budgeted chunks, so no O(P^2)
        pair-index array is ever held; each chunk's indices come from a slice of the linear
        [0, P*P) space with the diagonal filtered out, and the chunk result is written
        directly into the [P, P] output. The source segment axis is tiled so no single
        crossing intermediate exceeds the budget for any agent count or prior length. K is
        the count of simultaneously live [chunk, tile, S] tensors in the predicate
        (orientations plus products plus masks); it only sizes the chunks and tiles and
        never affects the result.

        Args:
            seg_start: Left-packed segment starts of shape ``[P, S_max, 2]``.
            seg_end: Left-packed segment ends of shape ``[P, S_max, 2]``.
            seg_valid: Boolean segment validity mask of shape ``[P, S_max]``.
            budget: Maximum live element budget per workspace chunk.

        Returns:
            Boolean crossing matrix of shape ``[P, P]``.
        """
        num_present, s_max, _ = seg_start.shape
        device = seg_start.device
        out = torch.zeros(num_present, num_present, dtype=torch.bool, device=device)
        if num_present < 2:
            return out
        held_tensors = 12
        pairs_per_chunk = max(1, int(budget) // max(1, held_tensors * s_max * s_max))
        total = num_present * num_present
        for start in range(0, total, pairs_per_chunk):
            stop = min(start + pairs_per_chunk, total)
            linear = torch.arange(start, stop, device=device)
            src = linear // num_present
            dst = linear % num_present
            keep = src != dst
            src = src[keep]
            dst = dst[keep]
            if src.numel() == 0:
                continue
            chunk = int(src.shape[0])
            ss = seg_start.index_select(0, src)
            se = seg_end.index_select(0, src)
            sv = seg_valid.index_select(0, src)
            ds = seg_start.index_select(0, dst)
            de = seg_end.index_select(0, dst)
            dv = seg_valid.index_select(0, dst)
            accumulator = torch.zeros(chunk, dtype=torch.bool, device=device)
            src_tile = max(1, int(budget) // max(1, held_tensors * chunk * s_max))
            for tile_start in range(0, s_max, src_tile):
                tile_stop = min(tile_start + src_tile, s_max)
                p1 = ss[:, tile_start:tile_stop, None, :]
                p2 = se[:, tile_start:tile_stop, None, :]
                q1 = ds[:, None, :, :]
                q2 = de[:, None, :, :]
                crossing = cls._segments_cross_vec(p1, p2, q1, q2)
                valid_pair = sv[:, tile_start:tile_stop, None] & dv[:, None, :]
                accumulator = accumulator | (crossing & valid_pair).any(dim=2).any(dim=1)
            out[src, dst] = accumulator
        return out

    def _ttc_adjacency(self, positions_chunk: torch.Tensor, velocity_chunk: torch.Tensor) -> torch.Tensor:
        """Dense closest-approach predicate over a time-chunk, matching ``_ttc_edge``.

        Args:
            positions_chunk: Agent positions of shape ``[B, Tc, N, 2]``.
            velocity_chunk: Agent velocities of shape ``[B, Tc, N, 2]``.

        Returns:
            Boolean tensor ``[B, Tc, N, N]`` where ``[..., i, j]`` (src i -> dst j) is
            True when agents i and j reach closest approach within ``ttc_threshold`` seconds.
        """
        # [..., i, j] = value for source i, destination j.
        rel_pos = positions_chunk.unsqueeze(2) - positions_chunk.unsqueeze(3)  # pos[j] - pos[i]
        rel_vel = velocity_chunk.unsqueeze(2) - velocity_chunk.unsqueeze(3)  # vel[j] - vel[i]
        rel_speed_sq = (rel_vel * rel_vel).sum(-1)
        valid_speed = rel_speed_sq > 1e-8
        ttc = -(rel_pos * rel_vel).sum(-1) / rel_speed_sq.clamp_min(1e-8)
        valid_ttc = (ttc >= 0.0) & (ttc <= self.config.ttc_threshold)
        closest = rel_pos + ttc.unsqueeze(-1) * rel_vel
        closer = closest.norm(dim=-1) <= rel_pos.norm(dim=-1)
        return valid_speed & valid_ttc & closer

    @staticmethod
    def _ego_component(
        adjacency: torch.Tensor, presence_chunk: torch.Tensor, ego_present_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Per-frame membership ``[B, Tc, N]`` of the ego's connected component.

        Reproduces the reference loop's ``_prune_to_ego_component``: a node is kept only if
        it is present and reachable from the ego (node 0) through undirected edges in that
        frame. Computed by boolean transitive closure (path-doubling) so it is fully batched
        over (batch, time) with no Python per-frame loop.

        Args:
            adjacency: Boolean directed adjacency tensor of shape ``[B, Tc, N, N]``.
            presence_chunk: Boolean per-agent presence mask of shape ``[B, Tc, N]``.
            ego_present_chunk: Boolean ego presence mask of shape ``[B, Tc]``.

        Returns:
            Boolean tensor ``[B, Tc, N]`` indicating membership in the ego connected component.
        """
        num_agents = adjacency.shape[-1]
        undirected = adjacency | adjacency.transpose(-1, -2)
        eye = torch.eye(num_agents, dtype=torch.bool, device=adjacency.device)
        closure = (undirected | eye).to(torch.float32)
        # 2^iters >= num_agents - 1 covers the longest possible shortest path.
        iters = max(1, (num_agents - 1).bit_length())
        for _ in range(iters):
            closure = (closure @ closure > 0).to(torch.float32)
        reachable = closure[..., 0, :] > 0  # reachable from the ego node
        return reachable & presence_chunk & ego_present_chunk.unsqueeze(-1)

    def _build_adjacency_chunk(
        self,
        graph_mode: str,
        positions_chunk: torch.Tensor,
        velocity_chunk: torch.Tensor | None,
        presence_chunk: torch.Tensor,
        ego_present_chunk: torch.Tensor,
        static_adjacency: torch.Tensor | None,
        no_self_loop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-frame adjacency and ego-component membership for one time-chunk.

        ``base_gate`` requires both endpoints present, the ego present (frame processed),
        and no self-loops. The raw mode adjacency is then pruned to the ego-connected
        component (both for the edges and for which nodes are active) so the result matches
        the reference loop exactly, including the temporal-conv coupling across frames.

        Args:
            graph_mode: Active graph topology mode.
            positions_chunk: Agent positions ``[B, Tc, N, 2]``.
            velocity_chunk: Optional agent velocities ``[B, Tc, N, 2]`` for TTC mode.
            presence_chunk: Boolean agent presence mask ``[B, Tc, N]``.
            ego_present_chunk: Boolean ego presence mask ``[B, Tc]``.
            static_adjacency: Optional precomputed ``[B, N, N]`` static crossing adjacency.
            no_self_loop: Boolean ``[N, N]`` off-diagonal mask.

        Returns:
            Tuple ``(adjacency, node_active)`` with shapes ``[B, Tc, N, N]`` and ``[B, Tc, N]``.
        """
        pair_present = presence_chunk.unsqueeze(-1) & presence_chunk.unsqueeze(-2)
        base_gate = pair_present & ego_present_chunk.unsqueeze(-1).unsqueeze(-1) & no_self_loop
        # Float adjacency computations run in fp32 regardless of any outer autocast region.
        # This keeps graph edge topology bit-identical to fp32 runs. The guard is a no-op
        # on CPU and when called outside an active autocast region.
        with torch.autocast(device_type="cuda", enabled=False):
            if graph_mode == "spatiotemporal_distance":
                distance = torch.cdist(positions_chunk, positions_chunk)
                adjacency = (distance <= self.config.distance_threshold_m) & base_gate
            elif graph_mode == "spatiotemporal_ttc":
                assert velocity_chunk is not None
                adjacency = self._ttc_adjacency(positions_chunk, velocity_chunk) & base_gate
            else:  # geometric_static: broadcast the static per-batch adjacency over time, then gate.
                assert static_adjacency is not None
                adjacency = static_adjacency.unsqueeze(1) & base_gate
        component = self._ego_component(adjacency, presence_chunk, ego_present_chunk)
        adjacency = adjacency & component.unsqueeze(-1) & component.unsqueeze(-2)
        return adjacency, component

    def _interaction_pass(
        self,
        gat: GraphAttentionLayer,
        node_features: torch.Tensor,
        positions_bt: torch.Tensor,
        velocity_bt: torch.Tensor | None,
        presence_bt: torch.Tensor,
        ego_present_bt: torch.Tensor,
        static_adjacency: torch.Tensor | None,
        no_self_loop: torch.Tensor,
        graph_mode: str,
        time_chunk: int,
    ) -> torch.Tensor:
        """Run one dense GAT layer over all frames, chunking time to bound memory.

        Args:
            gat: Graph attention layer to apply.
            node_features: Input node features of shape ``[B, N, T, H]``.
            positions_bt: Time-major agent positions ``[B, T, N, 2]``.
            velocity_bt: Optional time-major velocities ``[B, T, N, 2]``.
            presence_bt: Time-major boolean presence masks ``[B, T, N]``.
            ego_present_bt: Time-major ego presence mask ``[B, T]``.
            static_adjacency: Optional ``[B, N, N]`` static prior-crossing adjacency.
            no_self_loop: Boolean ``[N, N]`` off-diagonal mask.
            graph_mode: Active graph topology mode.
            time_chunk: Number of timesteps processed per chunk.

        Returns:
            Updated node features of shape ``[B, N, T, H]``.
        """
        _, _, steps, _ = node_features.shape
        x_btn = node_features.permute(0, 2, 1, 3)  # [B, T, N, H]
        outputs: list[torch.Tensor] = []
        for start in range(0, steps, time_chunk):
            stop = min(start + time_chunk, steps)
            adjacency, node_active = self._build_adjacency_chunk(
                graph_mode,
                positions_bt[:, start:stop],
                velocity_bt[:, start:stop] if velocity_bt is not None else None,
                presence_bt[:, start:stop],
                ego_present_bt[:, start:stop],
                static_adjacency,
                no_self_loop,
            )
            outputs.append(gat.forward_dense(x_btn[:, start:stop], adjacency, node_active))
        return torch.cat(outputs, dim=1).permute(0, 2, 1, 3).contiguous()  # back to [B, N, T, H]

    def _temporal(
        self, tcn: TemporalConvBlock, hidden: torch.Tensor, aligned_masks: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Apply a temporal conv per agent and mask absent (node, time) cells.

        Args:
            tcn: Temporal convolution block.
            hidden: Hidden features of shape ``[B, N, T, H]``.
            aligned_masks: Boolean validity masks of shape ``[B, N, T]``.
            dtype: Floating-point dtype for mask multiplication.

        Returns:
            Masked temporal features of shape ``[B, N, T, H]``.
        """
        batch_size, num_agents, steps, hidden_dim = hidden.shape
        tcn_in = hidden.permute(0, 1, 3, 2).reshape(batch_size * num_agents, hidden_dim, steps)
        tcn_out = tcn(tcn_in).reshape(batch_size, num_agents, hidden_dim, steps).permute(0, 1, 3, 2)
        return tcn_out * aligned_masks.unsqueeze(-1).to(dtype=dtype)

    def forward(
        self,
        *,
        ego_positions_xy: torch.Tensor,
        ego_mask: torch.Tensor,
        context_positions_xy: torch.Tensor | None = None,
        context_masks: torch.Tensor | None = None,
        context_t_entry_ego_relative: torch.Tensor | None = None,
        dt: float = 0.04,
        graph_mode: str | None = None,
        ego_prior_xy: torch.Tensor | None = None,
        context_prior_xy: torch.Tensor | None = None,
        scene_ids: Sequence[str] | None = None,
        return_graph_frames: bool = False,
    ) -> dict[str, torch.Tensor | list[GraphFrame]]:
        """Vectorized production path. Numerically equivalent to ``_forward_loop`` for the
        ego interaction residual, up to float reassociation over the identical edge set.

        ``graph_frames`` is empty by default (no production consumer reads it); pass
        ``return_graph_frames=True`` to rebuild it via the reference builder.

        Args:
            ego_positions_xy: Ego positions of shape ``[batch, steps, 2]``.
            ego_mask: Boolean ego validity mask of shape ``[batch, steps]``.
            context_positions_xy: Optional context positions ``[batch, num_context, T_ctx, 2]``.
            context_masks: Optional context masks ``[batch, num_context, T_ctx]``.
            context_t_entry_ego_relative: Optional context entry times relative to ego entry.
            dt: Timestep duration in seconds.
            graph_mode: Optional interaction graph mode override.
            ego_prior_xy: Optional ego prior positions required for ``geometric_static``.
            context_prior_xy: Optional context prior positions required for ``geometric_static``.
            scene_ids: Optional stable scene identifiers for caching and diagnostics.
            return_graph_frames: If True, also materialize sparse ``GraphFrame`` records.

        Returns:
            Dictionary with ``ego_interaction_residual_xy``, ``aligned_context_xy``,
            ``aligned_context_mask``, and ``graph_frames``.
        """
        if ego_positions_xy.ndim != 3 or ego_positions_xy.shape[-1] != 2:
            raise ValueError("ego_positions_xy must have shape [batch, steps, 2].")
        batch_size, steps, _ = ego_positions_xy.shape
        device = ego_positions_xy.device
        dtype = ego_positions_xy.dtype
        graph_mode = graph_mode or self.config.graph_mode
        if graph_mode not in ("spatiotemporal_distance", "spatiotemporal_ttc", "geometric_static"):
            raise KeyError(f"Unsupported graph_mode: {graph_mode}")
        if graph_mode == "geometric_static" and (ego_prior_xy is None or context_prior_xy is None):
            raise ValueError("geometric_static requires ego_prior_xy and context_prior_xy.")
        ego_mask = ego_mask.to(device=device, dtype=torch.bool)
        aligned_context_xy, aligned_context_mask = self._prepare_context(
            context_positions_xy,
            context_masks,
            context_t_entry_ego_relative,
            batch_size=batch_size,
            steps=steps,
            device=device,
            dtype=dtype,
            dt=dt,
            scene_ids=scene_ids,
        )

        num_agents = aligned_context_xy.shape[1] + 1
        aligned_all = torch.cat([ego_positions_xy.unsqueeze(1), aligned_context_xy], dim=1)  # [B,N,T,2]
        aligned_masks = torch.cat([ego_mask.unsqueeze(1), aligned_context_mask], dim=1)  # [B,N,T]

        # Geometry shared by both GAT layers, laid out time-major for chunked adjacency.
        positions_bt = aligned_all.permute(0, 2, 1, 3).contiguous()  # [B,T,N,2]
        presence_bt = aligned_masks.permute(0, 2, 1).contiguous()  # [B,T,N]
        ego_present_bt = presence_bt[:, :, 0]  # [B,T]

        velocity_bt: torch.Tensor | None = None
        if graph_mode == "spatiotemporal_ttc":
            velocity = torch.zeros_like(aligned_all)  # [B,N,T,2]; first frame stays zero -> no edges
            if steps > 1:
                velocity[:, :, 1:] = (aligned_all[:, :, 1:] - aligned_all[:, :, :-1]) / dt
            velocity_bt = velocity.permute(0, 2, 1, 3).contiguous()  # [B,T,N,2]

        static_adjacency: torch.Tensor | None = None
        if graph_mode == "geometric_static":
            static_adjacency = self._geometric_static_adjacency(
                ego_prior_xy, context_prior_xy, aligned_masks, device, scene_ids
            )

        no_self_loop = ~torch.eye(num_agents, dtype=torch.bool, device=device)
        time_chunk = self._auto_time_chunk(
            batch_size, num_agents, self.config.gat_heads, steps, self.config.time_chunk
        )

        # All adjacency tensors above are fully materialised in fp32. Neural compute
        # below is optionally wrapped in bf16 autocast when bf16_autocast is True and
        # the input is on CUDA. On CPU the gate is False so the block is a no-op and
        # the fp32 path is byte-identical. _interaction_pass calls _build_adjacency_chunk
        # internally per time-chunk. Those float adjacency sub-computations carry their
        # own enabled=False guard so graph edge topology is bit-identical to fp32 runs.
        autocast_enabled = bool(self.bf16_autocast) and ego_positions_xy.is_cuda
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            projected_inputs = self.input_proj(aligned_all)  # [B,N,T,H]
            hidden1 = self._interaction_pass(
                self.gat1, projected_inputs, positions_bt, velocity_bt, presence_bt,
                ego_present_bt, static_adjacency, no_self_loop, graph_mode, time_chunk,
            )
            tcn1_out = self._temporal(self.tcn1, hidden1, aligned_masks, dtype)
            hidden2 = self._interaction_pass(
                self.gat2, tcn1_out, positions_bt, velocity_bt, presence_bt,
                ego_present_bt, static_adjacency, no_self_loop, graph_mode, time_chunk,
            )
            tcn2_out = self._temporal(self.tcn2, hidden2, aligned_masks, dtype)

            ego_features = tcn2_out[:, 0]
            ego_residual = self.readout(ego_features) * ego_mask.unsqueeze(-1).to(dtype=dtype)

        # Cast any bf16 output back to the original input dtype so downstream envelope
        # math, derived 4D states, and physics losses always receive fp32. The dtype
        # check leaves the fp32 path untouched with no copy and no allocation.
        if ego_residual.dtype != dtype:
            ego_residual = ego_residual.to(dtype=dtype)

        graph_frames: list[GraphFrame] = []
        if return_graph_frames:
            graph_frames = self.graph_builder.build_graph_frames(
                ego_positions_xy=ego_positions_xy,
                ego_mask=ego_mask,
                context_positions_xy=aligned_context_xy,
                context_masks=aligned_context_mask,
                dt=dt,
                graph_mode=graph_mode,
                ego_prior_xy=ego_prior_xy,
                context_prior_xy=context_prior_xy,
            )

        return {
            "ego_interaction_residual_xy": ego_residual,
            "aligned_context_xy": aligned_context_xy,
            "aligned_context_mask": aligned_context_mask,
            "graph_frames": graph_frames,
        }

    def _forward_loop(
        self,
        *,
        ego_positions_xy: torch.Tensor,
        ego_mask: torch.Tensor,
        context_positions_xy: torch.Tensor | None = None,
        context_masks: torch.Tensor | None = None,
        context_t_entry_ego_relative: torch.Tensor | None = None,
        dt: float = 0.04,
        graph_mode: str | None = None,
        ego_prior_xy: torch.Tensor | None = None,
        context_prior_xy: torch.Tensor | None = None,
        scene_ids: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor | list[GraphFrame]]:
        """Reference per-frame interaction forward pass used for equivalence testing.

        Args:
            ego_positions_xy: Ego positions of shape ``[batch, steps, 2]``.
            ego_mask: Boolean ego validity mask of shape ``[batch, steps]``.
            context_positions_xy: Optional context positions ``[batch, num_context, T_ctx, 2]``.
            context_masks: Optional context masks ``[batch, num_context, T_ctx]``.
            context_t_entry_ego_relative: Optional context entry times relative to ego entry.
            dt: Timestep duration in seconds.
            graph_mode: Optional interaction graph mode override.
            ego_prior_xy: Optional ego prior positions required for ``geometric_static``.
            context_prior_xy: Optional context prior positions required for ``geometric_static``.
            scene_ids: Optional scene identifiers for diagnostics.

        Returns:
            Dictionary with ``ego_interaction_residual_xy``, ``aligned_context_xy``,
            ``aligned_context_mask``, and materialized ``graph_frames``.
        """
        # Reference per-frame implementation. Retained as the numerical-equivalence anchor
        # for the vectorized ``forward`` (see tests/test_interaction_vectorized_equivalence.py)
        # and so ``build_graph_frames`` topology stays exercised. Not the production path.
        if ego_positions_xy.ndim != 3 or ego_positions_xy.shape[-1] != 2:
            raise ValueError("ego_positions_xy must have shape [batch, steps, 2].")
        batch_size, steps, _ = ego_positions_xy.shape
        device = ego_positions_xy.device
        dtype = ego_positions_xy.dtype
        graph_mode = graph_mode or self.config.graph_mode
        ego_mask = ego_mask.to(device=device, dtype=torch.bool)
        aligned_context_xy, aligned_context_mask = self._prepare_context(
            context_positions_xy,
            context_masks,
            context_t_entry_ego_relative,
            batch_size=batch_size,
            steps=steps,
            device=device,
            dtype=dtype,
            dt=dt,
            scene_ids=scene_ids,
        )

        num_agents = aligned_context_xy.shape[1] + 1
        aligned_all = torch.cat([ego_positions_xy.unsqueeze(1), aligned_context_xy], dim=1)
        aligned_masks = torch.cat([ego_mask.unsqueeze(1), aligned_context_mask], dim=1)
        frames = self.graph_builder.build_graph_frames(
            ego_positions_xy=ego_positions_xy,
            ego_mask=ego_mask,
            context_positions_xy=aligned_context_xy,
            context_masks=aligned_context_mask,
            dt=dt,
            graph_mode=graph_mode,
            ego_prior_xy=ego_prior_xy,
            context_prior_xy=context_prior_xy,
        )

        hidden1 = torch.zeros(batch_size, num_agents, steps, self.config.hidden_dim, device=device, dtype=dtype)
        projected_inputs = self.input_proj(aligned_all)
        for frame in frames:
            nodes = frame.node_ids
            features = projected_inputs[frame.batch_index, nodes, frame.time_index]
            updated = self.gat1(features, frame.edge_index)
            hidden1[frame.batch_index, nodes, frame.time_index] = updated

        tcn1_in = hidden1.permute(0, 1, 3, 2).reshape(batch_size * num_agents, self.config.hidden_dim, steps)
        tcn1_out = self.tcn1(tcn1_in).reshape(batch_size, num_agents, self.config.hidden_dim, steps).permute(0, 1, 3, 2)
        tcn1_out = tcn1_out * aligned_masks.unsqueeze(-1).to(dtype=dtype)

        hidden2 = torch.zeros_like(tcn1_out)
        for frame in frames:
            nodes = frame.node_ids
            features = tcn1_out[frame.batch_index, nodes, frame.time_index]
            updated = self.gat2(features, frame.edge_index)
            hidden2[frame.batch_index, nodes, frame.time_index] = updated

        tcn2_in = hidden2.permute(0, 1, 3, 2).reshape(batch_size * num_agents, self.config.hidden_dim, steps)
        tcn2_out = self.tcn2(tcn2_in).reshape(batch_size, num_agents, self.config.hidden_dim, steps).permute(0, 1, 3, 2)
        tcn2_out = tcn2_out * aligned_masks.unsqueeze(-1).to(dtype=dtype)

        ego_features = tcn2_out[:, 0]
        ego_residual = self.readout(ego_features) * ego_mask.unsqueeze(-1).to(dtype=dtype)
        return {
            "ego_interaction_residual_xy": ego_residual,
            "aligned_context_xy": aligned_context_xy,
            "aligned_context_mask": aligned_context_mask,
            "graph_frames": frames,
        }
