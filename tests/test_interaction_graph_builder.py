# TRAC: Unit tests for interaction graph builder.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.models.spatiotemporal_interaction import InteractionGraphBuilder, InteractionGraphConfig



def test_distance_graph_builder_prunes_disconnected_context() -> None:
    """Verify distance graph builder prunes context agents outside the ego component."""
    builder = InteractionGraphBuilder(InteractionGraphConfig(distance_threshold_m=3.0))
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    ego_mask = torch.tensor([[True, True, True]])
    context = torch.tensor(
        [[
            [[0.5, 0.0], [1.5, 0.0], [2.5, 0.0]],
            [[20.0, 20.0], [20.0, 20.0], [20.0, 20.0]],
        ]]
    )
    context_mask = torch.tensor([[[True, True, True], [True, True, True]]])
    frames = builder.build_graph_frames(
        ego_positions_xy=ego,
        ego_mask=ego_mask,
        context_positions_xy=context,
        context_masks=context_mask,
        dt=1.0,
        graph_mode="spatiotemporal_distance",
    )
    assert all(2 not in frame.node_ids.tolist() for frame in frames)



def test_geometric_static_uses_prior_crossing() -> None:
    """Verify geometric_static graph construction adds edges when prior trajectories cross."""
    builder = InteractionGraphBuilder()
    ego = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])
    ego_mask = torch.tensor([[True, True, True]])
    context = torch.tensor([[[[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]]])
    context_mask = torch.tensor([[[True, True, True]]])
    frames = builder.build_graph_frames(
        ego_positions_xy=ego,
        ego_mask=ego_mask,
        context_positions_xy=context,
        context_masks=context_mask,
        dt=1.0,
        graph_mode="geometric_static",
        ego_prior_xy=ego,
        context_prior_xy=context,
    )
    assert any(frame.edge_index.numel() > 0 for frame in frames)
