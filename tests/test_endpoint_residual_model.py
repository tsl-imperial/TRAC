# TRAC: Unit tests for endpoint residual model.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.models.endpoint_residual_model import (
    EndpointResidualModel,
    Module12Cascade,
    StaticEncoder,
    StaticProjector,
)
from trac.models.spatiotemporal_interaction import SpatioTemporalInteractionBlock



def test_endpoint_residual_model_shared_path_shapes() -> None:
    """EndpointResidualModel preserves ego, context, and combined agent trajectory shapes."""
    model = EndpointResidualModel(hidden_dim=8)
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    context = torch.tensor([[[[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]]])
    output = model(ego, context_priors_xy=context)
    assert output["corrected_ego_xy"].shape == ego.shape
    assert output["corrected_context_xy"].shape == context.shape
    assert output["all_corrected_xy"].shape[1] == 2



def test_endpoint_residual_model_starts_at_prior_due_to_zero_residual_head() -> None:
    """Zero-initialized residual head makes EndpointResidualModel reproduce the ego prior at init."""
    model = EndpointResidualModel(hidden_dim=8)
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    output = model(ego)
    assert torch.allclose(output["corrected_ego_xy"], ego)



def test_endpoint_residual_model_starts_at_prior_with_static_features() -> None:
    """φ-conditioning of (h_0, c_0) must not bypass the zero-init residual head."""
    model = EndpointResidualModel(hidden_dim=8)
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    static = torch.tensor([[4.5, 1.8, 0.0]])  # length, width, class_id=car
    output = model(ego, ego_static_features=static)
    assert torch.allclose(output["corrected_ego_xy"], ego)



def test_module12_stage2_contract_freezes_module1_only() -> None:
    """configure_stage2 freezes Module 1 parameters while leaving Module 2 trainable."""
    cascade = Module12Cascade(EndpointResidualModel(hidden_dim=8), SpatioTemporalInteractionBlock())
    contract = cascade.configure_stage2()
    assert contract.stage_name == "stage2"
    assert "module1" in contract.frozen_modules
    assert not any(parameter.requires_grad for parameter in cascade.module1.parameters())
    assert all(parameter.requires_grad for parameter in cascade.module2.parameters())



def test_static_encoder_emits_hidden_dim_output() -> None:
    """StaticEncoder projects per-agent static attributes to hidden_dim embeddings."""
    encoder = StaticEncoder(hidden_dim=16)
    static = torch.tensor(
        [
            [4.5, 1.8, 0.0],   # car
            [12.0, 2.4, 1.0],  # truck_bus
            [2.0, 0.8, 3.0],   # motorcycle
        ]
    )
    embedding = encoder(static)
    assert embedding.shape == (3, 16)


def test_static_projector_emits_h0_c0_with_hidden_dim() -> None:
    """StaticProjector maps static embeddings into (h0, c0) tensors of shape (N, hidden_dim)."""
    projector = StaticProjector(hidden_dim=12)
    embedding = torch.randn(5, 12)
    h0, c0 = projector(embedding)
    assert h0.shape == (5, 12)
    assert c0.shape == (5, 12)


def test_static_features_change_lstm_initial_states() -> None:
    """Different static features must produce different LSTM hidden trajectories.

    The residual head is zero-initialised, so we read the BiLSTM output directly.
    Two ego priors are identical; only the static features differ. Without
    φ-conditioning the BiLSTM would start from the same (h_0, c_0) for both and
    produce identical encoder hidden states — this test would then fail.
    """
    torch.manual_seed(0)
    model = EndpointResidualModel(hidden_dim=8)
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    mask = torch.ones(1, 3, dtype=torch.bool)

    static_a = torch.tensor([[4.5, 1.8, 0.0]])   # car
    static_b = torch.tensor([[12.0, 2.4, 1.0]])  # truck_bus

    initial_a = model._build_initial_states(
        static_a, None, batch_size=1, num_agents=1,
        device=ego.device, dtype=ego.dtype,
    )
    initial_b = model._build_initial_states(
        static_b, None, batch_size=1, num_agents=1,
        device=ego.device, dtype=ego.dtype,
    )
    assert initial_a is not None and initial_b is not None
    h0_a, _ = initial_a
    h0_b, _ = initial_b
    assert not torch.allclose(h0_a, h0_b)

    encoded_a = model._encode_sequences(ego, mask, initial_states=initial_a)
    encoded_b = model._encode_sequences(ego, mask, initial_states=initial_b)
    assert not torch.allclose(encoded_a, encoded_b)


def test_build_initial_states_returns_none_when_statics_absent() -> None:
    """_build_initial_states returns None when no ego or context static features are passed."""
    model = EndpointResidualModel(hidden_dim=8)
    assert (
        model._build_initial_states(
            None, None, batch_size=2, num_agents=3,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        is None
    )


def test_module12_cascade_threads_static_features_to_module1() -> None:
    """Module12Cascade forwards ego_static_features into Module 1 and preserves output shape."""
    cascade = Module12Cascade(
        EndpointResidualModel(hidden_dim=8),
        SpatioTemporalInteractionBlock(),
    )
    ego = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]])
    static = torch.tensor([[4.5, 1.8, 0.0]])
    # Should not raise and should preserve prior at init (zero-init heads).
    output = cascade(ego, ego_static_features=static)
    assert output["corrected_ego_xy"].shape == ego.shape
    assert torch.allclose(output["module1_corrected_ego_xy"], ego)
