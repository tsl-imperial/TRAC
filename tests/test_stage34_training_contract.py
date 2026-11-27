# TRAC: Unit tests for stage34 training contract.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.models.endpoint_residual_model import EndpointResidualModel, Module12Cascade
from trac.models.kinematic_regularizer import KinematicRegularizer, Module123Cascade
from trac.models.spatiotemporal_interaction import SpatioTemporalInteractionBlock
from trac.losses.physics_regularization import stage4_objective



def test_stage3_contract_freezes_modules1_and_2_only() -> None:
    """Verify that Stage 3 freezes Modules 1 and 2 while keeping Module 3 trainable."""
    module12 = Module12Cascade(EndpointResidualModel(hidden_dim=8), SpatioTemporalInteractionBlock())
    cascade = Module123Cascade(module12.module1, module12.module2, KinematicRegularizer(hidden_dim=16))
    contract = cascade.configure_stage3()
    assert contract.stage_name == "stage3"
    assert not any(parameter.requires_grad for parameter in cascade.module1.parameters())
    assert not any(parameter.requires_grad for parameter in cascade.module2.parameters())
    assert all(parameter.requires_grad for parameter in cascade.module3.parameters())



def test_stage4_objective_contains_only_ego_ade_and_constraint_terms() -> None:
    """Verify that stage4_objective returns total, final_ade_xy, equality, and inequality."""
    regularized_state = torch.zeros(1, 5, 4)
    mask = torch.tensor([[True, True, True, True, True]])
    ego_ade = torch.tensor(1.5)
    losses = stage4_objective(ego_ade, regularized_state, mask=mask, k_boundary_exclusion=1)
    assert set(losses) == {"total", "final_ade_xy", "equality", "inequality"}
    assert torch.isclose(losses["final_ade_xy"], ego_ade)



def test_stage4_contract_without_aux_is_exact_two_tuple() -> None:
    """Verify Stage 4 contract objective tuple when auxiliary supervision is disabled."""
    contract = KinematicRegularizer.stage4_contract(aux_active=False)
    assert contract.objective == ("final_ade_xy", "weighted_constraint_losses")



def test_stage4_contract_with_aux_is_exact_three_tuple() -> None:
    """Verify Stage 4 contract objective tuple when auxiliary supervision is active."""
    contract = KinematicRegularizer.stage4_contract(aux_active=True)
    assert contract.objective == ("final_ade_xy", "weighted_constraint_losses", "auxiliary_seven_channel_supervision")



def test_stage4_total_matches_components_without_aux() -> None:
    """Verify that Stage 4 total loss equals the weighted sum of its components."""
    regularized_state = torch.zeros(1, 5, 4)
    regularized_state[..., 3] = 2.0  # some speed
    mask = torch.tensor([[True, True, True, True, True]])
    ego_ade = torch.tensor(1.5)
    from trac.losses.physics_regularization import ConstraintWeights
    weights = ConstraintWeights(equality=1.0, inequality=1.0, constraint_multiplier=1.0)
    components = stage4_objective(ego_ade, regularized_state, mask=mask, k_boundary_exclusion=1, weights=weights)
    # total = ego_ade + constraint_multiplier * (equality * eq + inequality * ineq)
    expected_total = components["final_ade_xy"] + components["equality"] + components["inequality"]
    assert torch.isclose(components["total"], expected_total, atol=1e-6)
