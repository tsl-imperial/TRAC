# TRAC: Unit tests for kinematic regularizer.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.models.kinematic_regularizer import KinematicRegularizer
from trac.losses.physics_regularization import boundary_exclusion_mask, stage3_objective



def test_kinematic_regularizer_forward_shape() -> None:
    """Verify KinematicRegularizer outputs smoothed states and residuals matching input shape."""
    model = KinematicRegularizer(hidden_dim=16)
    state = torch.randn(2, 5, 4)
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    output = model(state, mask=mask)
    assert output["smoothed_state"].shape == state.shape
    assert output["state_residual"].shape == state.shape



def test_kinematic_regularizer_rejects_7d_state() -> None:
    """Verify KinematicRegularizer raises ValueError when given a 7D state tensor."""
    model = KinematicRegularizer(hidden_dim=16)
    state = torch.randn(2, 5, 7)
    mask = torch.ones(2, 5, dtype=torch.bool)
    try:
        model(state, mask=mask)
        assert False, "Expected ValueError for 7D state"
    except ValueError:
        pass



def test_boundary_exclusion_mask_removes_configured_edges() -> None:
    """Verify boundary_exclusion_mask trims k steps from each valid sequence boundary."""
    mask = torch.tensor([[True, True, True, True, True]])
    trimmed = boundary_exclusion_mask(mask, k_boundary_exclusion=1)
    assert trimmed.tolist() == [[False, True, True, True, False]]
    assert torch.equal(boundary_exclusion_mask(mask, k_boundary_exclusion=0), mask)



def test_stage3_objective_contains_required_loss_terms() -> None:
    """Verify stage3_objective returns total, equality, inequality, and deviation loss keys."""
    state = torch.zeros(1, 5, 4)
    mask = torch.tensor([[True, True, True, True, True]])
    losses = stage3_objective(state, state, mask=mask, k_boundary_exclusion=1)
    assert set(losses) == {"total", "equality", "inequality", "deviation"}



def test_stage4_contract_without_aux() -> None:
    """Verify Stage-4 contract without auxiliary supervision specifies ADE and constraint terms."""
    contract = KinematicRegularizer.stage4_contract(aux_active=False)
    assert contract.stage_name == "stage4"
    assert contract.objective == ("final_ade_xy", "weighted_constraint_losses")



def test_stage4_contract_with_aux() -> None:
    """Verify Stage-4 contract with auxiliary supervision appends seven-channel supervision."""
    contract = KinematicRegularizer.stage4_contract(aux_active=True)
    assert contract.objective == ("final_ade_xy", "weighted_constraint_losses", "auxiliary_seven_channel_supervision")
