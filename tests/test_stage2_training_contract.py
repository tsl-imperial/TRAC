# TRAC: Unit tests for stage2 training contract.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from trac.models.endpoint_residual_model import EndpointResidualModel, Module12Cascade
from trac.models.spatiotemporal_interaction import SpatioTemporalInteractionBlock



def test_stage2_contract_freezes_module1_and_optimizes_ego_ade_only() -> None:
    """Verify that Stage 2 freezes Module 1 and enables gradients only on Module 2."""
    cascade = Module12Cascade(EndpointResidualModel(hidden_dim=8), SpatioTemporalInteractionBlock())
    contract = cascade.configure_stage2()
    assert contract.stage_name == "stage2"
    assert contract.objective == ("ego_ade_xy", "module2_only")
    assert not any(parameter.requires_grad for parameter in cascade.module1.parameters())
    assert all(parameter.requires_grad for parameter in cascade.module2.parameters())
