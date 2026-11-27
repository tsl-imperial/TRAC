# TRAC: Module for transformer interp (src/trac/baselines/transformer_interp.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        """Initialise sinusoidal positional encoding buffers.

        Args:
            d_model: Embedding dimensionality of input tokens.
            dropout: Dropout probability applied after adding positional encodings.
            max_len: Maximum supported sequence length.
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add sinusoidal positional encodings to a batch-first token sequence.

        Args:
            x: Input tensor of shape ``[B, T, d_model]``.

        Returns:
            Position-encoded tensor of shape ``[B, T, d_model]`` after dropout.
        """
        # x: [B, T, d_model] batch_first
        seq_len = x.size(1)
        x = x + self.pe[:seq_len].transpose(0, 1)  # (1, T, d_model)
        return self.dropout(x)


class TransformerInterpBaseline(nn.Module):
    """Learned self-attention refinement of the Catmull-Rom route prior.

    Reads the dense prior as a token sequence and emits a per-timestep
    2D position residual. Strict input only (no context, no lanelet metadata).
    No boundary envelope is applied; this follows the established baseline
    convention of prior + residual used by ResidualMLPBaseline.

    Args:
        hidden_dim: Transformer d_model. Named hidden_dim so the existing
            capacity-forwarding path in build_model_from_config works unchanged.
            Every swept value must be divisible by n_heads.
        n_heads: Number of attention heads (fixed, not swept).
        n_attn_layers: Number of encoder layers (fixed, not swept).
        dropout: Dropout probability for PE and attention layers.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_attn_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Initialise the Transformer encoder refinement baseline.

        Args:
            hidden_dim: Transformer model width (must be divisible by ``n_heads``).
            n_heads: Number of multi-head attention heads.
            n_attn_layers: Number of stacked Transformer encoder layers.
            dropout: Dropout probability for positional encoding and encoder layers.
        """
        super().__init__()
        self.input_layer = nn.Linear(2, hidden_dim)
        self.pos_enc = PositionalEncoding(hidden_dim, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_attn_layers)
        self.output_layer = nn.Linear(hidden_dim, 2)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            batch: must contain:
                ego_prior_xy: [B, T, 2] dense Catmull-Rom prior positions.
                ego_mask:     [B, T] bool, True = valid timestep.

        Returns:
            dict with:
                positions_xy: [B, T, 2] prior + residual (no envelope).
                mask:         [B, T] bool, forwarded unchanged.
        """
        prior = batch["ego_prior_xy"]  # [B, T, 2]
        mask = batch["ego_mask"]       # [B, T] bool

        h = self.input_layer(prior)                             # [B, T, H]
        h = self.pos_enc(h)                                     # [B, T, H]
        h = self.encoder(h, src_key_padding_mask=~mask)         # [B, T, H]
        residual = self.output_layer(h)                         # [B, T, 2]
        return {"positions_xy": prior + residual, "mask": mask}
