# TRAC: Module for kinematic regularizer (src/trac/models/kinematic_regularizer.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .boundary_envelope import apply_boundary_envelope


@dataclass(slots=True)
class RegularizerStageContract:
    stage_name: str
    frozen_modules: tuple[str, ...]
    objective: tuple[str, ...]


class KinematicRegularizer(nn.Module):
    """Module 3 residual smoother over the derived 4D unicycle state [x, y, heading, speed].

    Endpoint positions (x, y) are preserved by construction: the position
    residual channels are scaled by the normalized quartic boundary envelope
    ``b(tau) = 16*tau^2*(1-tau)^2`` (see `boundary_envelope.apply_boundary_envelope`),
    mirroring Modules 1 and 2. Heading and speed residuals remain free, masked
    only by the padding mask.
    """

    def __init__(self, *, state_dim: int = 4, hidden_dim: int = 64, kernel_size: int = 3) -> None:
        """Initialize the Module 3 1D convolutional kinematic regularizer.

        Args:
            state_dim: Input/output unicycle state channel count (default 4).
            hidden_dim: Hidden channel width for the encoder and temporal convolutions.
            kernel_size: Kernel width for both 1D temporal convolution layers.
        """
        super().__init__()
        padding = kernel_size // 2
        self.encoder = nn.Linear(state_dim, hidden_dim)
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden_dim, state_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def stage3_contract() -> RegularizerStageContract:
        """Return the training contract metadata for Stage 3.

        Returns:
            ``RegularizerStageContract`` with Modules 1 and 2 frozen.
        """
        return RegularizerStageContract(
            stage_name="stage3",
            frozen_modules=("module1", "module2"),
            objective=("equality_constraint", "inequality_constraint", "deviation_from_input"),
        )

    @staticmethod
    def stage4_contract(*, aux_active: bool = False) -> RegularizerStageContract:
        """Return the training contract metadata for Stage 4 joint fine-tuning.

        Args:
            aux_active: Whether auxiliary 7-channel velocity/acceleration supervision
                is enabled.

        Returns:
            ``RegularizerStageContract`` with all modules unfrozen.
        """
        objective = ("final_ade_xy", "weighted_constraint_losses")
        if aux_active:
            objective = objective + ("auxiliary_seven_channel_supervision",)
        return RegularizerStageContract(
            stage_name="stage4",
            frozen_modules=(),
            objective=objective,
        )

    def forward(self, state: torch.Tensor, *, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Predict boundary-enveloped position and free heading/speed residuals.

        Args:
            state: Derived 4D unicycle state ``[x, y, heading, speed]`` of shape ``[batch, steps, 4]``.
            mask: Optional boolean validity mask of shape ``[batch, steps]``.

        Returns:
            Dictionary containing ``smoothed_state``, ``state_residual``, ``mask``,
            and ``envelope``.
        """
        if state.ndim != 3 or state.shape[-1] != 4:
            raise ValueError("KinematicRegularizer expects shape [batch, steps, 4].")
        if mask is None:
            mask = torch.ones(state.shape[:2], device=state.device, dtype=torch.bool)
        else:
            mask = mask.to(device=state.device, dtype=torch.bool)
        encoded = self.encoder(state)
        temporal = self.temporal(encoded.transpose(1, 2)).transpose(1, 2)
        raw_residual = self.head(temporal) * mask.unsqueeze(-1).to(dtype=state.dtype)

        corrected_xy, envelope = apply_boundary_envelope(
            state[..., :2], raw_residual[..., :2], mask=mask,
        )
        effective_residual = torch.cat([corrected_xy - state[..., :2], raw_residual[..., 2:]], dim=-1)
        smoothed = state + effective_residual
        return {
            "smoothed_state": smoothed,
            "state_residual": effective_residual,
            "mask": mask,
            "envelope": envelope,
        }


class Module123Cascade(nn.Module):
    def __init__(self, module1: nn.Module, module2: nn.Module, module3: KinematicRegularizer | None = None, m3_hidden_dim: int = 64) -> None:
        """Initialize the three-module cascade container.

        Args:
            module1: Module 1 endpoint residual model.
            module2: Module 2 spatio-temporal interaction block.
            module3: Optional pre-built ``KinematicRegularizer``.
            m3_hidden_dim: Hidden dimension used if ``module3`` is constructed internally.
        """
        super().__init__()
        self.module1 = module1
        self.module2 = module2
        self.module3 = module3 if module3 is not None else KinematicRegularizer(hidden_dim=m3_hidden_dim)

    def configure_stage3(self) -> RegularizerStageContract:
        """Freeze Modules 1 and 2 and unfreeze Module 3 for Stage 3 training.

        Returns:
            ``RegularizerStageContract`` for Stage 3.
        """
        self.module1.requires_grad_(False)
        self.module2.requires_grad_(False)
        self.module3.requires_grad_(True)
        return self.module3.stage3_contract()

    def configure_stage4(self) -> RegularizerStageContract:
        """Unfreeze all three modules for Stage 4 joint fine-tuning.

        Returns:
            ``RegularizerStageContract`` for Stage 4.
        """
        self.module1.requires_grad_(True)
        self.module2.requires_grad_(True)
        self.module3.requires_grad_(True)
        return self.module3.stage4_contract()
