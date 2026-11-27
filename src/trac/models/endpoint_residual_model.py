# TRAC: Module for endpoint residual model (src/trac/models/endpoint_residual_model.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .boundary_envelope import apply_boundary_envelope, build_normalized_time


# Module 1 consumes per-agent static features [length, width, class_id]. The
# class id indexes the 6-class collapsed taxonomy in data/class_taxonomy.py
# (car, truck_bus, medium_vehicle, motorcycle, bicycle, pedestrian).
DEFAULT_NUM_CLASSES = 6
DEFAULT_STATIC_CONTINUOUS_DIM = 2  # length, width


@dataclass(slots=True)
class StageContract:
    stage_name: str
    frozen_modules: tuple[str, ...]
    objective: tuple[str, ...]


class StaticEncoder(nn.Module):
    """Embed [length, width, class_id] into a per-agent hidden vector."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        continuous_dim: int = DEFAULT_STATIC_CONTINUOUS_DIM,
        num_classes: int = DEFAULT_NUM_CLASSES,
    ) -> None:
        """Initialize the static attribute encoder.

        Args:
            hidden_dim: Output embedding dimension.
            continuous_dim: Number of continuous static channels (length, width).
            num_classes: Size of the discrete class-id vocabulary.
        """
        super().__init__()
        self.continuous_dim = continuous_dim
        self.num_classes = num_classes
        self.class_embedding = nn.Embedding(num_classes, hidden_dim)
        self.continuous_proj = nn.Linear(continuous_dim, hidden_dim)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, static_features: torch.Tensor) -> torch.Tensor:
        """Encode static features into a fused embedding tensor.

        Args:
            static_features: Tensor of shape ``[..., continuous_dim + 1]`` where
                the trailing entry is the integer class identifier.

        Returns:
            Embedded static representation of shape ``[..., hidden_dim]``.
        """
        if static_features.shape[-1] != self.continuous_dim + 1:
            raise ValueError(
                f"StaticEncoder expects final dim {self.continuous_dim + 1}, got {static_features.shape[-1]}."
            )
        continuous = static_features[..., : self.continuous_dim]
        class_id = static_features[..., -1].long().clamp(min=0, max=self.num_classes - 1)
        class_emb = self.class_embedding(class_id)
        continuous_emb = torch.relu(self.continuous_proj(continuous))
        return self.fuse(torch.cat([continuous_emb, class_emb], dim=-1))


class StaticProjector(nn.Module):
    """Project a static embedding into LSTM initial (h_0, c_0) per agent."""

    def __init__(self, *, hidden_dim: int) -> None:
        """Initialize the linear projection heads for LSTM hidden and cell states.

        Args:
            hidden_dim: Embedding and LSTM hidden dimension.
        """
        super().__init__()
        self.h0_head = nn.Linear(hidden_dim, hidden_dim)
        self.c0_head = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project a static embedding into initial LSTM states.

        Args:
            embedding: Per-agent static embedding of shape ``[..., hidden_dim]``.

        Returns:
            Tuple ``(h_0, c_0)`` each of shape ``[..., hidden_dim]``.
        """
        return self.h0_head(embedding), self.c0_head(embedding)


class EndpointResidualModel(nn.Module):
    """Shared Module 1 BiLSTM for ego and context agents.

    Per-agent static attributes [length, width, class_id] are encoded by
    ``StaticEncoder`` and projected by ``StaticProjector`` into the BiLSTM's
    initial (h_0, c_0). When static features are not provided, the encoder
    falls back to zero initial states so older callers keep working.
    """

    def __init__(
        self,
        *,
        input_dim: int = 2,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
        static_continuous_dim: int = DEFAULT_STATIC_CONTINUOUS_DIM,
        num_classes: int = DEFAULT_NUM_CLASSES,
    ) -> None:
        """Initialize the Module 1 BiLSTM residual encoder.

        Args:
            input_dim: Per-step input channel count (2 for ``[x, y]`` priors).
            hidden_dim: BiLSTM hidden size per direction and static embedding width.
            num_layers: Number of stacked BiLSTM layers.
            dropout: Inter-layer BiLSTM dropout rate when ``num_layers > 1``.
            static_continuous_dim: Number of continuous static feature channels.
            num_classes: Number of discrete agent classes in the taxonomy.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2  # bidirectional
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.static_encoder = StaticEncoder(
            hidden_dim=hidden_dim,
            continuous_dim=static_continuous_dim,
            num_classes=num_classes,
        )
        self.static_projector = StaticProjector(hidden_dim=hidden_dim)
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Zero-initialize the final residual projection layer."""
        final_linear = self.residual_head[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    @staticmethod
    def stage1_contract() -> StageContract:
        """Return the training contract metadata for Stage 1.

        Returns:
            ``StageContract`` describing unfrozen modules and Stage 1 objectives.
        """
        return StageContract(
            stage_name="stage1",
            frozen_modules=(),
            objective=("ade_xy", "shared_module1_ego_context"),
        )

    def freeze_for_stage2(self) -> StageContract:
        """Freeze Module 1 parameters in preparation for Stage 2 training.

        Returns:
            ``StageContract`` recording Module 1 as frozen for Stage 2.
        """
        self.requires_grad_(False)
        return StageContract(
            stage_name="stage2",
            frozen_modules=("module1",),
            objective=("ego_ade_xy",),
        )

    def _encode_sequences(
        self,
        priors_xy: torch.Tensor,
        mask: torch.Tensor,
        *,
        initial_states: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run the packed BiLSTM encoder over variable-length agent sequences.

        Args:
            priors_xy: Padded prior trajectories of shape ``[N, steps, input_dim]``.
            mask: Boolean validity mask of shape ``[N, steps]``.
            initial_states: Optional ``(h_0, c_0)`` initial states for the BiLSTM.

        Returns:
            Unpacked bidirectional hidden states of shape ``[N, steps, 2 * hidden_dim]``.
        """
        lengths = mask.sum(dim=-1).clamp_min(1).to(dtype=torch.int64)
        packed = pack_padded_sequence(
            priors_xy,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        encoded, _ = self.encoder(packed, initial_states)
        unpacked, _ = pad_packed_sequence(encoded, batch_first=True, total_length=priors_xy.shape[1])
        return unpacked

    def _build_initial_states(
        self,
        ego_static_features: torch.Tensor | None,
        context_static_features: torch.Tensor | None,
        *,
        batch_size: int,
        num_agents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Construct BiLSTM initial states ``(h_0, c_0)`` from per-agent static features.

        Args:
            ego_static_features: Optional ego static tensor of shape ``[batch, static_dim]``.
            context_static_features: Optional context static tensor of shape
                ``[batch, num_context, static_dim]``.
            batch_size: Batch size.
            num_agents: Total agents per scene including ego.
            device: Target tensor device.
            dtype: Target floating-point dtype.

        Returns:
            Tuple ``(h_0, c_0)`` of shape ``[num_layers * 2, batch * num_agents, hidden_dim]``,
            or None if no static features were provided.
        """
        if ego_static_features is None and context_static_features is None:
            return None

        ego_embedding = self._embed_ego_static(ego_static_features, batch_size, device, dtype)
        context_embedding = self._embed_context_static(
            context_static_features,
            batch_size=batch_size,
            num_context=num_agents - 1,
            device=device,
            dtype=dtype,
        )
        # Per-agent embedding ordered [ego, ctx_0, ctx_1, ...] for each batch item.
        per_agent_embedding = torch.cat([ego_embedding.unsqueeze(1), context_embedding], dim=1)
        flat = per_agent_embedding.reshape(batch_size * num_agents, self.hidden_dim)

        h0_per_agent, c0_per_agent = self.static_projector(flat)
        # nn.LSTM expects (h_0, c_0) shaped [num_layers * num_directions, N, H].
        layer_repeat = self.num_layers * self.num_directions
        h0 = h0_per_agent.unsqueeze(0).expand(layer_repeat, -1, -1).contiguous()
        c0 = c0_per_agent.unsqueeze(0).expand(layer_repeat, -1, -1).contiguous()
        return h0, c0

    def _embed_ego_static(
        self,
        ego_static_features: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode ego static features or return a zero embedding when absent.

        Args:
            ego_static_features: Optional tensor of shape ``[batch, static_dim]``.
            batch_size: Batch size.
            device: Target tensor device.
            dtype: Target floating-point dtype.

        Returns:
            Ego static embedding of shape ``[batch, hidden_dim]``.
        """
        if ego_static_features is None:
            return torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        ego_static_features = ego_static_features.to(device=device, dtype=dtype)
        if ego_static_features.ndim != 2:
            raise ValueError("ego_static_features must have shape [batch, static_dim].")
        return self.static_encoder(ego_static_features)

    def _embed_context_static(
        self,
        context_static_features: torch.Tensor | None,
        *,
        batch_size: int,
        num_context: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode context agent static features or return zeros when absent.

        Args:
            context_static_features: Optional tensor of shape ``[batch, num_context, static_dim]``.
            batch_size: Batch size.
            num_context: Number of context agent slots.
            device: Target tensor device.
            dtype: Target floating-point dtype.

        Returns:
            Context static embeddings of shape ``[batch, num_context, hidden_dim]``.
        """
        if num_context == 0:
            return torch.zeros(batch_size, 0, self.hidden_dim, device=device, dtype=dtype)
        if context_static_features is None:
            return torch.zeros(batch_size, num_context, self.hidden_dim, device=device, dtype=dtype)
        context_static_features = context_static_features.to(device=device, dtype=dtype)
        if context_static_features.ndim != 3:
            raise ValueError("context_static_features must have shape [batch, num_context, static_dim].")
        if context_static_features.shape[1] != num_context:
            raise ValueError(
                "context_static_features second dim must match context_priors_xy second dim "
                f"(expected {num_context}, got {context_static_features.shape[1]})."
            )
        flat = context_static_features.reshape(batch_size * num_context, -1)
        embedded = self.static_encoder(flat)
        return embedded.reshape(batch_size, num_context, self.hidden_dim)

    def _normalize_context_inputs(
        self,
        context_priors_xy: torch.Tensor | None,
        context_masks: torch.Tensor | None,
        *,
        batch_size: int,
        steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate and cast optional context prior trajectories and masks.

        Args:
            context_priors_xy: Optional context priors of shape ``[batch, context, steps, 2]``.
            context_masks: Optional boolean masks of shape ``[batch, context, steps]``.
            batch_size: Batch size.
            steps: Padded temporal length.
            device: Target tensor device.
            dtype: Target floating-point dtype.

        Returns:
            Tuple ``(context_priors_xy, context_masks)`` normalized to target device and dtypes.
        """
        if context_priors_xy is None:
            return (
                torch.zeros(batch_size, 0, steps, 2, device=device, dtype=dtype),
                torch.zeros(batch_size, 0, steps, device=device, dtype=torch.bool),
            )
        if context_priors_xy.ndim != 4 or context_priors_xy.shape[-1] != 2:
            raise ValueError("context_priors_xy must have shape [batch, context, steps, 2].")
        if context_masks is None:
            context_masks = torch.ones(context_priors_xy.shape[:-1], device=device, dtype=torch.bool)
        context_priors_xy = context_priors_xy.to(device=device, dtype=dtype)
        context_masks = context_masks.to(device=device, dtype=torch.bool)
        return context_priors_xy, context_masks

    def forward(
        self,
        ego_prior_xy: torch.Tensor,
        *,
        ego_mask: torch.Tensor | None = None,
        context_priors_xy: torch.Tensor | None = None,
        context_masks: torch.Tensor | None = None,
        ego_static_features: torch.Tensor | None = None,
        context_static_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict boundary-enveloped position corrections for ego and context agents.

        Args:
            ego_prior_xy: Ego prior positions of shape ``[batch, steps, 2]``.
            ego_mask: Optional boolean validity mask of shape ``[batch, steps]``.
            context_priors_xy: Optional context prior positions of shape ``[batch, context, steps, 2]``.
            context_masks: Optional context boolean masks of shape ``[batch, context, steps]``.
            ego_static_features: Optional ego static attributes ``[batch, static_dim]``.
            context_static_features: Optional context static attributes ``[batch, context, static_dim]``.

        Returns:
            Dictionary containing corrected trajectories, raw residuals, masks,
            boundary envelopes, and normalized time coordinates.
        """
        if ego_prior_xy.ndim != 3 or ego_prior_xy.shape[-1] != 2:
            raise ValueError("ego_prior_xy must have shape [batch, steps, 2].")
        batch_size, steps, _ = ego_prior_xy.shape
        device = ego_prior_xy.device
        dtype = ego_prior_xy.dtype
        if ego_mask is None:
            ego_mask = torch.ones(batch_size, steps, device=device, dtype=torch.bool)
        else:
            ego_mask = ego_mask.to(device=device, dtype=torch.bool)

        context_priors_xy, context_masks = self._normalize_context_inputs(
            context_priors_xy,
            context_masks,
            batch_size=batch_size,
            steps=steps,
            device=device,
            dtype=dtype,
        )

        stacked_priors = torch.cat([ego_prior_xy.unsqueeze(1), context_priors_xy], dim=1)
        stacked_masks = torch.cat([ego_mask.unsqueeze(1), context_masks], dim=1)
        num_agents = stacked_priors.shape[1]
        batch_agents = stacked_priors.reshape(-1, steps, 2)
        batch_masks = stacked_masks.reshape(-1, steps)

        initial_states = self._build_initial_states(
            ego_static_features,
            context_static_features,
            batch_size=batch_size,
            num_agents=num_agents,
            device=device,
            dtype=dtype,
        )

        encoded = self._encode_sequences(batch_agents, batch_masks, initial_states=initial_states)
        residual_xy = self.residual_head(encoded)
        corrected_xy, envelope = apply_boundary_envelope(batch_agents, residual_xy, mask=batch_masks)

        corrected_xy = corrected_xy.reshape(batch_size, -1, steps, 2)
        residual_xy = residual_xy.reshape(batch_size, -1, steps, 2)
        envelope = envelope.reshape(batch_size, -1, steps)
        tau = build_normalized_time(mask=stacked_masks).to(device=device, dtype=dtype)

        return {
            "corrected_ego_xy": corrected_xy[:, 0],
            "corrected_context_xy": corrected_xy[:, 1:],
            "ego_residual_xy": residual_xy[:, 0],
            "context_residual_xy": residual_xy[:, 1:],
            "ego_mask": ego_mask,
            "context_masks": context_masks,
            "envelope": envelope,
            "tau": tau,
            "all_corrected_xy": corrected_xy,
            "all_masks": stacked_masks,
        }


class Module12Cascade(nn.Module):
    """Simple composition helper for the Module 1 -> Module 2 path."""

    def __init__(
        self,
        module1: EndpointResidualModel | None = None,
        module2: nn.Module | None = None,
        graph_config: dict[str, Any] | None = None,
        hidden_dim: int = 32,
    ) -> None:
        """Initialize the Module 1 -> Module 2 cascade.

        Args:
            module1: Optional pre-built ``EndpointResidualModel`` instance.
            module2: Optional pre-built Module 2 interaction block.
            graph_config: Optional kwargs forwarded to ``InteractionGraphConfig``
                when ``module2`` is constructed internally.
            hidden_dim: Hidden dimension used if ``module1`` is built internally.
        """
        super().__init__()
        self.module1 = module1 if module1 is not None else EndpointResidualModel(hidden_dim=hidden_dim)
        if module2 is None:
            from .spatiotemporal_interaction import InteractionGraphConfig, SpatioTemporalInteractionBlock

            cfg_kwargs = dict(graph_config or {})
            if "type" in cfg_kwargs and "graph_mode" not in cfg_kwargs:
                cfg_kwargs["graph_mode"] = cfg_kwargs.pop("type")
            valid_fields = set(InteractionGraphConfig.__dataclass_fields__)
            cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in valid_fields}
            module2 = SpatioTemporalInteractionBlock(InteractionGraphConfig(**cfg_kwargs))
        self.module2 = module2

    def configure_stage2(self) -> StageContract:
        """Freeze Module 1 and unfreeze Module 2 for Stage 2 training.

        Returns:
            ``StageContract`` describing Stage 2 frozen modules and objectives.
        """
        self.module1.requires_grad_(False)
        self.module2.requires_grad_(True)
        return StageContract(
            stage_name="stage2",
            frozen_modules=("module1",),
            objective=("ego_ade_xy", "module2_only"),
        )

    def forward(
        self,
        ego_prior_xy: torch.Tensor,
        *,
        ego_mask: torch.Tensor | None = None,
        context_priors_xy: torch.Tensor | None = None,
        context_masks: torch.Tensor | None = None,
        context_t_entry_ego_relative: torch.Tensor | None = None,
        dt: float = 0.04,
        graph_mode: str | None = None,
        ego_static_features: torch.Tensor | None = None,
        context_static_features: torch.Tensor | None = None,
        scene_ids: Any | None = None,
    ) -> dict[str, Any]:
        """Run Module 1 followed by Module 2 and apply the boundary envelope.

        Args:
            ego_prior_xy: Ego prior positions of shape ``[batch, steps, 2]``.
            ego_mask: Optional ego validity mask of shape ``[batch, steps]``.
            context_priors_xy: Optional context prior positions ``[batch, context, steps, 2]``.
            context_masks: Optional context validity masks ``[batch, context, steps]``.
            context_t_entry_ego_relative: Optional context entry times relative to ego entry.
            dt: Timestep duration in seconds.
            graph_mode: Optional interaction graph mode override.
            ego_static_features: Optional ego static attributes ``[batch, static_dim]``.
            context_static_features: Optional context static attributes ``[batch, context, static_dim]``.
            scene_ids: Optional scene identifiers used for geometric crossing caches.

        Returns:
            Merged output dictionary from Module 1 and Module 2 with the final
            boundary-enveloped ``corrected_ego_xy``.
        """
        module1_out = self.module1(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=context_priors_xy,
            context_masks=context_masks,
            ego_static_features=ego_static_features,
            context_static_features=context_static_features,
        )
        module2_out = self.module2(
            ego_positions_xy=module1_out["corrected_ego_xy"],
            ego_mask=module1_out["ego_mask"],
            context_positions_xy=module1_out["corrected_context_xy"],
            context_masks=module1_out["context_masks"],
            context_t_entry_ego_relative=context_t_entry_ego_relative,
            dt=dt,
            graph_mode=graph_mode,
            ego_prior_xy=ego_prior_xy,
            context_prior_xy=context_priors_xy,
            scene_ids=scene_ids,
        )
        corrected_ego_xy, _ = apply_boundary_envelope(
            module1_out["corrected_ego_xy"],
            module2_out["ego_interaction_residual_xy"],
            mask=module1_out["ego_mask"],
        )
        return {
            **module1_out,
            **module2_out,
            "module1_corrected_ego_xy": module1_out["corrected_ego_xy"],
            "corrected_ego_xy": corrected_ego_xy,
        }
