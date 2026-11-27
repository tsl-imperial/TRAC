# TRAC: Package initialization for models.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from .boundary_envelope import (
    apply_boundary_envelope,
    build_normalized_time,
    normalized_quartic_envelope,
    normalized_quartic_envelope_derivative,
)
from .endpoint_residual_model import EndpointResidualModel, Module12Cascade
from .kinematic_regularizer import KinematicRegularizer, Module123Cascade
from .spatiotemporal_interaction import (
    GraphFrame,
    InteractionGraphBuilder,
    InteractionGraphConfig,
    SpatioTemporalInteractionBlock,
)
from .state_derivation import (
    STATE_DIM_7,
    derive_4d_state_from_positions,
    derive_kinematic_state,
    map_4d_to_seven_channel,
    masked_first_derivative,
)
from .dataset_alignment import SEVEN_CHANNEL_ORDER

__all__ = [
    "EndpointResidualModel",
    "GraphFrame",
    "InteractionGraphBuilder",
    "InteractionGraphConfig",
    "KinematicRegularizer",
    "Module12Cascade",
    "Module123Cascade",
    "SEVEN_CHANNEL_ORDER",
    "STATE_DIM_7",
    "SpatioTemporalInteractionBlock",
    "apply_boundary_envelope",
    "build_normalized_time",
    "derive_4d_state_from_positions",
    "derive_kinematic_state",
    "map_4d_to_seven_channel",
    "masked_first_derivative",
    "normalized_quartic_envelope",
    "normalized_quartic_envelope_derivative",
]
