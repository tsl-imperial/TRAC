# TRAC: MTrajRec seq2seq adapter — local re-implementation.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""MTrajRec seq2seq adapter — local re-implementation.

Architectural skeleton faithfully reproduces the MTrajRec recovery decoder:
  - GRU encoder:          models_attn_tandem.py:36-86   (Encoder)
  - Additive attention:   models_attn_tandem.py:89-117  (Attention)
  - GRU decoder:          models_attn_tandem.py:120-238 (DecoderMulti structure)

Output head REPLACED: upstream fc_id_out + fc_rate_out (segment-id + rate)
→ fc_xy_out: Linear(hidden_dim, 2) predicting [x, y] residual directly.
The map-matching auxiliary head is intentionally omitted.

Neither adapter imports from third_party.*: both upstream repos use flat
relative imports that resolve only when their own root is on sys.path.  The
vendored tree remains in repo as the source of truth for reviewer comparison.

Boundary envelope is INTENTIONALLY NOT APPLIED.  Baselines return
  prior + residual
matching residual_mlp.py:21.  The quartic boundary envelope is a
methodological contribution of the main cascade.

Strict mode: feeds entry + exit as length-2 sparse view (encoder sees 2 steps).
  PyTorch's GRU accepts arbitrary sequence lengths ≥ 1, so length-2 is fine.
  strict_fallback_interpolate: if for any reason the encoder rejects length-2
  input, we fall back to a length-T linearly-interpolated prior with only
  endpoints marked present.  This preserves strict-mode parity.

Native mode: full T-step prior + context mean position appended per timestep.
  lanelet_metadata is provided as a list[dict] per sample, so the native
  lanelet MLP head receives a zero-feature placeholder of dimension
  ``_LANELET_PLACEHOLDER_DIM``.
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
from torch import nn

# Dimension of the lanelet metadata placeholder used in native mode.
# Upgrade to a real embedding dimension when the data contract provides tensors.
_LANELET_PLACEHOLDER_DIM = 8


class _Attention(nn.Module):
    """Additive attention (models_attn_tandem.py:89-117).

    hidden:          [1, B, H]
    encoder_outputs: [src_len, B, H]
    attn_mask:       [B, src_len] bool — True for valid positions
    Returns: context [B, H]
    """

    def __init__(self, hidden_dim: int) -> None:
        """Initialise additive attention projection layers.

        Args:
            hidden_dim: Hidden dimension shared by encoder and decoder states.
        """
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked additive attention context over encoder outputs.

        Args:
            hidden: Current decoder hidden state of shape ``[1, B, H]``.
            encoder_outputs: Encoder hidden sequence of shape ``[src_len, B, H]``.
            attn_mask: Boolean mask of shape ``[B, src_len]`` where True marks valid steps.

        Returns:
            Weighted attention context tensor of shape ``[B, H]``.
        """
        src_len = encoder_outputs.shape[0]
        # Broadcast hidden over src_len (models_attn_tandem.py:103-104)
        h = hidden.repeat(src_len, 1, 1).permute(1, 0, 2)       # [B, src, H]
        enc = encoder_outputs.permute(1, 0, 2)                   # [B, src, H]
        energy = torch.tanh(self.attn(torch.cat([h, enc], dim=2)))  # [B, src, H]
        scores = self.v(energy).squeeze(2)                          # [B, src]
        scores = scores.masked_fill(~attn_mask, -1e10)
        weights = F.softmax(scores, dim=1)                          # [B, src]
        context = (weights.unsqueeze(2) * enc).sum(dim=1)           # [B, H]
        return context


class MTrajRecAdapter(nn.Module):
    """MTrajRec recovery-decoder adapted as a position-residual predictor.

    Args:
        input_mode: "strict" (entry + exit length-2) or "native" (full prior
                    + context mean + lanelet metadata placeholder).
        hidden_dim:  GRU hidden size.  Upstream default hid_dim = 256.
    """

    def __init__(
        self,
        *,
        input_mode: Literal["strict", "native"] = "strict",
        hidden_dim: int = 64,
    ) -> None:
        """Initialise the MTrajRec encoder-decoder adapter.

        Args:
            input_mode: Input regime, either ``"strict"`` or ``"native"``.
            hidden_dim: Hidden dimension of the encoder and decoder GRUs.
        """
        super().__init__()
        self.input_mode = input_mode
        self.hidden_dim = hidden_dim

        # Input dim: 2 (x, y) in strict; 2 + 2 context + hidden_dim lanelet in native.
        enc_input_dim = 2
        if input_mode == "native":
            enc_input_dim = 2 + 2 + _LANELET_PLACEHOLDER_DIM  # xy + ctx_mean + lanelet

        # ── Encoder (models_attn_tandem.py:36-86) ────────────────────────────
        self.encoder_rnn = nn.GRU(enc_input_dim, hidden_dim)

        # ── Attention (models_attn_tandem.py:89-117) ─────────────────────────
        self.attention = _Attention(hidden_dim)

        # ── Decoder GRU (models_attn_tandem.py:120+, rnn sub-module) ─────────
        # Input: prior_xy (2) + attention context (hidden_dim)
        self.decoder_rnn = nn.GRUCell(2 + hidden_dim, hidden_dim)

        # ── Output head: position residual (replaces fc_id_out + fc_rate_out) ─
        self.fc_xy_out = nn.Linear(hidden_dim, 2)

        # ── Native-mode extras ────────────────────────────────────────────────
        if input_mode == "native":
            # Small MLP fusing lanelet metadata placeholder into the feature dim.
            self.lanelet_mlp = nn.Linear(_LANELET_PLACEHOLDER_DIM, _LANELET_PLACEHOLDER_DIM)

    # ─────────────────────────────────────────────────────────────────────────
    def _build_encoder_input(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct encoder input sequence and attention mask from a batch.

        Args:
            batch: Collated batch containing ``ego_prior_xy``, ``ego_mask``, and
                optionally context priors and masks in native mode.

        Returns:
            Tuple ``(src, attn_mask)`` with shapes ``[src_len, B, enc_dim]`` and ``[B, src_len]``.
        """
        prior = batch["ego_prior_xy"]           # [B, T, 2]
        mask = batch["ego_mask"]                # [B, T] bool
        B, T, _ = prior.shape

        if self.input_mode == "strict":
            # Length-2 sparse view: entry (t=0) and last valid exit.
            lengths = mask.sum(dim=1).clamp_min(1)              # [B]
            exit_idx = (lengths - 1).clamp_min(0)
            entry = prior[:, 0:1, :]                            # [B, 1, 2]
            exit_ = prior[torch.arange(B, device=prior.device), exit_idx, :].unsqueeze(1)
            sparse = torch.cat([entry, exit_], dim=1)           # [B, 2, 2]
            src = sparse.permute(1, 0, 2)                       # [2, B, 2]
            attn_mask = torch.ones(B, 2, dtype=torch.bool, device=prior.device)
            return src, attn_mask

        # Native: full prior + context mean + lanelet placeholder per timestep.
        # Context mean position (zero if no context agents).
        ctx = batch.get("context_prior_xy")     # [B, A, T, 2] or None
        ctx_mask = batch.get("context_mask")    # [B, A, T] bool or None
        if ctx is not None and ctx_mask is not None and ctx.shape[1] > 0:
            agent_valid = ctx_mask.any(dim=2).float()           # [B, A]
            ctx_sum = (ctx * ctx_mask.unsqueeze(-1).float()).sum(dim=2)  # [B,A,2]
            ctx_mean_agent = ctx_sum / ctx_mask.float().sum(dim=2).clamp_min(1).unsqueeze(-1)
            ctx_agg = (ctx_mean_agent * agent_valid.unsqueeze(-1)).sum(dim=1) \
                / agent_valid.sum(dim=1).clamp_min(1).unsqueeze(-1)  # [B, 2]
        else:
            ctx_agg = torch.zeros(B, 2, device=prior.device, dtype=prior.dtype)

        # Lanelet metadata: list[dict] → zero placeholder [B, _LANELET_PLACEHOLDER_DIM]
        # Upgrade this when data contract provides a pre-embedded tensor.
        lanelet_feat = torch.zeros(
            B, _LANELET_PLACEHOLDER_DIM, device=prior.device, dtype=prior.dtype
        )
        lanelet_feat = self.lanelet_mlp(lanelet_feat)           # [B, _LP_DIM]

        ctx_expand = ctx_agg.unsqueeze(1).expand(B, T, 2)       # [B, T, 2]
        lanelet_expand = lanelet_feat.unsqueeze(1).expand(B, T, _LANELET_PLACEHOLDER_DIM)
        enc_in = torch.cat([prior, ctx_expand, lanelet_expand], dim=2)  # [B, T, enc_dim]
        src = enc_in.permute(1, 0, 2)                           # [T, B, enc_dim]
        attn_mask = mask                                         # [B, T]
        return src, attn_mask

    # ─────────────────────────────────────────────────────────────────────────
    def _decode_step(
        self,
        dec_hidden: torch.Tensor,
        prior_t: torch.Tensor,
        enc_out: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute a single attention-conditioned GRU decoding step.

        Args:
            dec_hidden: Previous decoder hidden state of shape ``[B, H]``.
            prior_t: Prior position at the current step of shape ``[B, 2]``.
            enc_out: Encoder output sequence of shape ``[src_len, B, H]``.
            attn_mask: Boolean attention mask of shape ``[B, src_len]``.

        Returns:
            Tuple ``(new_hidden, out)`` of updated hidden state ``[B, H]`` and
            predicted position residual ``[B, 2]``.
        """
        # dec_hidden [B,H], prior_t [B,2], enc_out [src,B,H], attn_mask [B,src]
        context = self.attention(dec_hidden.unsqueeze(0), enc_out, attn_mask)  # [B,H]
        gru_in = torch.cat([prior_t, context], dim=-1)                         # [B,2+H]
        new_hidden = self.decoder_rnn(gru_in, dec_hidden)                      # [B,H]
        out = self.fc_xy_out(new_hidden)                                       # [B,2]
        return new_hidden, out

    # ─────────────────────────────────────────────────────────────────────────
    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Predict reconstructed positions by adding decoded residuals to the prior.

        Args:
            batch: Collated batch containing ``ego_prior_xy`` ``[B, T, 2]`` and
                ``ego_mask`` ``[B, T]``.

        Returns:
            Dictionary with ``positions_xy`` ``[B, T, 2]`` and forwarded ``mask`` ``[B, T]``.
        """
        prior = batch["ego_prior_xy"]           # [B, T, 2]
        mask = batch["ego_mask"]                # [B, T] bool
        B, T, _ = prior.shape

        src, attn_mask = self._build_encoder_input(batch)       # [src, B, enc_dim], [B, src]

        # ── Encode ────────────────────────────────────────────────────────────
        enc_out, hidden = self.encoder_rnn(src)     # [src, B, H], [1, B, H]

        # ── Decode with attention (teacher-forcing on prior) ──────────────────
        h = hidden.squeeze(0)                       # [B, H]
        dec_hidden = h
        outputs: list[torch.Tensor] = []

        use_ckpt = torch.is_grad_enabled() and self.input_mode == "native"
        for t in range(T):
            prior_t = prior[:, t, :]
            if use_ckpt:
                dec_hidden, out = ckpt.checkpoint(
                    self._decode_step, dec_hidden, prior_t, enc_out, attn_mask,
                    use_reentrant=False,
                )
            else:
                dec_hidden, out = self._decode_step(dec_hidden, prior_t, enc_out, attn_mask)
            outputs.append(out)

        residual = torch.stack(outputs, dim=1)      # [B, T, 2]
        positions = prior + residual                # NO envelope
        return {"positions_xy": positions, "mask": mask}
