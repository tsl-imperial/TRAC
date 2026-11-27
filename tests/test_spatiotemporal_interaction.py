# TRAC: Unit tests for spatiotemporal interaction.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import pytest
import torch

from trac.models.spatiotemporal_interaction import InteractionGraphConfig, SpatioTemporalInteractionBlock



def test_spatiotemporal_interaction_aligns_context_and_returns_ego_residual() -> None:
    """Verify that SpatioTemporalInteractionBlock aligns context and emits an ego residual."""
    block = SpatioTemporalInteractionBlock(InteractionGraphConfig(hidden_dim=8, distance_threshold_m=5.0))
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    ego_mask = torch.tensor([[True, True, True, True]])
    context = torch.tensor([[[[0.0, 1.0], [1.0, 1.0]]]])
    context_mask = torch.tensor([[[True, True]]])
    offsets = torch.tensor([[1.0]])
    output = block(
        ego_positions_xy=ego,
        ego_mask=ego_mask,
        context_positions_xy=context,
        context_masks=context_mask,
        context_t_entry_ego_relative=offsets,
        dt=1.0,
        graph_mode="spatiotemporal_distance",
    )
    assert output["ego_interaction_residual_xy"].shape == ego.shape
    assert output["aligned_context_xy"].shape == (1, 1, 4, 2)
    assert output["aligned_context_mask"].tolist() == [[[False, True, True, False]]]



def test_spatiotemporal_interaction_handles_empty_context() -> None:
    """Verify that empty context produces a zero ego interaction residual."""
    block = SpatioTemporalInteractionBlock(InteractionGraphConfig(hidden_dim=8))
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    ego_mask = torch.tensor([[True, True, True]])
    output = block(ego_positions_xy=ego, ego_mask=ego_mask, dt=1.0)
    assert output["ego_interaction_residual_xy"].shape == ego.shape
    assert torch.allclose(output["ego_interaction_residual_xy"], torch.zeros_like(ego))


def test_align_context_places_agent_at_true_offset() -> None:
    """Verify that align_context_to_ego shifts context frames by the relative entry offset."""
    from trac.models.spatiotemporal_interaction import InteractionGraphBuilder

    context = torch.tensor([[[[5.0, 5.0], [6.0, 6.0]]]])
    context_mask = torch.tensor([[[True, True]]])
    offsets = torch.tensor([[2.0]])  # 2 s / 1 s dt -> 2 frames
    aligned_xy, aligned_mask = InteractionGraphBuilder.align_context_to_ego(
        context, context_mask, offsets, ego_steps=5, dt=1.0,
    )
    # Local frames 0,1 land at global indices 2,3.
    assert aligned_mask[0, 0].tolist() == [False, False, True, True, False]
    assert aligned_xy[0, 0, 2].tolist() == [5.0, 5.0]
    assert aligned_xy[0, 0, 3].tolist() == [6.0, 6.0]


def test_align_context_missing_offset_with_context_raises() -> None:
    """Verify that align_context_to_ego rejects missing relative entry offsets."""
    from trac.models.spatiotemporal_interaction import InteractionGraphBuilder

    context = torch.tensor([[[[5.0, 5.0], [6.0, 6.0]]]])
    context_mask = torch.tensor([[[True, True]]])
    # Context present but no offset -> must refuse to silently co-start at zero.
    with pytest.raises(ValueError, match="context_t_entry_ego_relative"):
        InteractionGraphBuilder.align_context_to_ego(
            context, context_mask, None, ego_steps=5, dt=1.0,
        )


def test_block_forward_with_context_and_no_offset_raises() -> None:
    """Verify that block forward raises when context is provided without entry offsets."""
    block = SpatioTemporalInteractionBlock(InteractionGraphConfig(hidden_dim=8))
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    ego_mask = torch.tensor([[True, True, True]])
    context = torch.tensor([[[[0.0, 1.0], [1.0, 1.0]]]])
    context_mask = torch.tensor([[[True, True]]])
    with pytest.raises(ValueError, match="context_t_entry_ego_relative"):
        block(
            ego_positions_xy=ego,
            ego_mask=ego_mask,
            context_positions_xy=context,
            context_masks=context_mask,
            context_t_entry_ego_relative=None,
            dt=1.0,
            graph_mode="spatiotemporal_distance",
        )


def test_align_context_out_of_range_offset_strict_raises() -> None:
    """Verify that strict alignment raises when a context offset misses the ego horizon."""
    from trac.models.spatiotemporal_interaction import InteractionGraphBuilder

    context = torch.tensor([[[[5.0, 5.0], [6.0, 6.0]]]])
    context_mask = torch.tensor([[[True, True]]])
    offsets = torch.tensor([[100.0]])  # far past the ego horizon
    with pytest.raises(ValueError, match="placed no frames within the ego horizon"):
        InteractionGraphBuilder.align_context_to_ego(
            context, context_mask, offsets, ego_steps=5, dt=1.0,
            scene_ids=["scene-x"], strict=True,
        )


def test_align_context_out_of_range_offset_warns_at_runtime() -> None:
    """Verify that non-strict alignment emits a UserWarning for out-of-range offsets."""
    from trac.models.spatiotemporal_interaction import InteractionGraphBuilder

    context = torch.tensor([[[[5.0, 5.0], [6.0, 6.0]]]])
    context_mask = torch.tensor([[[True, True]]])
    offsets = torch.tensor([[100.0]])
    with pytest.warns(UserWarning, match="scene-x"):
        InteractionGraphBuilder.align_context_to_ego(
            context, context_mask, offsets, ego_steps=5, dt=1.0,
            scene_ids=["scene-x"], strict=False,
        )
