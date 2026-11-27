# TRAC: Trajectron++ CVAE adapter — local re-implementation.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Trajectron++ CVAE adapter — local re-implementation.

Architectural skeleton faithfully reproduces the T++ CVAE described in:
  - History encoder (LSTM):    mgcvae.py:60-78  (node_history_encoder)
  - Future encoder (bi-LSTM):  mgcvae.py:72-88  (node_future_encoder)
  - Posterior / prior heads:   mgcvae.py        (q_z_xy / p_z_x via create_graphical_model)
  - GRU decoder:               mgcvae.py        (decoder sub-module / project_to_GMM_params)

Neither adapter imports from third_party.*: both upstream repos use flat
relative imports that resolve only when their own root is on sys.path.  The
vendored tree remains in repo as the source of truth for reviewer line-by-line
comparison.

Boundary envelope is INTENTIONALLY NOT APPLIED.  Baselines return
  prior + residual
matching residual_mlp.py:21.  The quartic boundary envelope is a
methodological contribution of the main cascade.

Strict mode: ego history only (ego_prior_xy + ego_mask).
Native mode: additionally fuses context mean position and ego static features.

Training: z sampled from posterior q(z|x,y) when ego_positions_xy in batch.
          Otherwise (no GT available) z sampled from prior p(z|x).
Inference (eval): z = mu_p (deterministic MAP).
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import nn


class TrajectronPPAdapter(nn.Module):
    """T++ CVAE adapted as a position-residual predictor.

    Args:
        input_mode: "strict" (ego only) or "native" (ego + context + static).
        hidden_dim:  RNN hidden size.  T++ default enc_rnn_dim_history = 32.
        latent_dim:  Latent z dimensionality.  T++ default GMM latent = 32.
    """

    def __init__(
        self,
        *,
        input_mode: Literal["strict", "native"] = "strict",
        hidden_dim: int = 64,
        latent_dim: int = 16,
    ) -> None:
        """Initialise the Trajectron++ CVAE residual adapter.

        Args:
            input_mode: Input regime, either ``"strict"`` or ``"native"``.
            hidden_dim: Hidden dimension for the LSTM/GRU encoders and decoder.
            latent_dim: Dimensionality of the Gaussian CVAE latent variable ``z``.
        """
        super().__init__()
        self.input_mode = input_mode
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # ── History encoder (mgcvae.py:64-67, node_history_encoder) ──────────
        self.history_encoder = nn.LSTM(2, hidden_dim, batch_first=True)

        # ── Future encoder for posterior (mgcvae.py:74-78, node_future_encoder)
        self.future_encoder = nn.LSTM(
            2, hidden_dim, bidirectional=True, batch_first=True
        )
        # Seed states for future encoder (mgcvae.py:80-85)
        self.future_enc_h0 = nn.Linear(2, hidden_dim)
        self.future_enc_c0 = nn.Linear(2, hidden_dim)

        # ── Posterior q(z|x,y): history_h ⊕ fwd_h ⊕ bwd_h → [mu_q, logvar_q]
        self.q_z_xy = nn.Linear(hidden_dim + 2 * hidden_dim, 2 * latent_dim)

        # ── Prior p(z|x): history_h → [mu_p, logvar_p]
        self.p_z_x = nn.Linear(hidden_dim, 2 * latent_dim)

        # ── Decoder seed: (history_h ⊕ z) → GRU initial hidden ─────────────
        self.decoder_seed = nn.Linear(hidden_dim + latent_dim, hidden_dim)
        self.decoder_gru = nn.GRUCell(2, hidden_dim)
        self.decoder_out = nn.Linear(hidden_dim, 2)

        # ── Native-mode extras ────────────────────────────────────────────────
        if input_mode == "native":
            # Per-context-agent position encoder; mean-aggregated.
            self.context_encoder = nn.LSTM(2, hidden_dim, batch_first=True)
            # Static features (length, width, class_id) → hidden
            self.static_proj = nn.Linear(3, hidden_dim)

        # Stashed for cvae_kl()
        self._mu_q: torch.Tensor | None = None
        self._logvar_q: torch.Tensor | None = None
        self._mu_p: torch.Tensor | None = None
        self._logvar_p: torch.Tensor | None = None

    # ─────────────────────────────────────────────────────────────────────────
    def _encode_history(
        self, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Encode ego prior history and optionally fuse native context and static features.

        Args:
            batch: Collated batch containing ``ego_prior_xy``, ``ego_mask``, and
                optionally context priors, context masks, and ego static features.

        Returns:
            Encoded history tensor of shape ``[B, H]``.
        """
        prior = batch["ego_prior_xy"]           # [B, T, 2]
        mask = batch["ego_mask"]                # [B, T] bool
        B, T, _ = prior.shape

        # Extract final valid hidden state (mask-aware).
        lengths = mask.sum(dim=1).clamp_min(1).cpu()   # [B]
        packed = nn.utils.rnn.pack_padded_sequence(
            prior, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.history_encoder(packed)
        h = h_n.squeeze(0)                     # [B, H]

        if self.input_mode == "native":
            # Context mean aggregation over non-empty context agents.
            ctx = batch.get("context_prior_xy")       # [B, A, T, 2] or absent
            ctx_mask = batch.get("context_mask")      # [B, A, T] bool
            if ctx is not None and ctx.shape[1] > 0:
                # ctx: [B, A, T, 2] → encode each agent, mean-pool valid ones.
                B2, A, Tc, _ = ctx.shape
                ctx_flat = ctx.view(B2 * A, Tc, 2)
                ctx_mask_flat = ctx_mask.view(B2 * A, Tc)     # [B*A, T]
                ctx_len = ctx_mask_flat.sum(1).clamp_min(1).cpu()
                ctx_packed = nn.utils.rnn.pack_padded_sequence(
                    ctx_flat, ctx_len, batch_first=True, enforce_sorted=False
                )
                _, (ctx_h, _) = self.context_encoder(ctx_packed)
                ctx_h = ctx_h.squeeze(0).view(B2, A, self.hidden_dim)  # [B,A,H]
                # Mask out agents where all timesteps are padded.
                agent_valid = ctx_mask.any(dim=2).float().unsqueeze(-1)  # [B,A,1]
                ctx_h = (ctx_h * agent_valid).sum(dim=1) / agent_valid.sum(dim=1).clamp_min(1)
                h = h + ctx_h                  # additive fusion

            static = batch.get("ego_static_features")  # [B, 3] or None
            if static is not None and isinstance(static, torch.Tensor):
                h = h + self.static_proj(static.float())   # additive fusion

        return h                               # [B, H]

    # ─────────────────────────────────────────────────────────────────────────
    def _encode_future(
        self, batch: dict[str, torch.Tensor], h_hist: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior Gaussian parameters ``q(z|x,y)`` over ground-truth positions.

        Args:
            batch: Collated batch containing ``ego_positions_xy`` and ``ego_mask``.
            h_hist: Encoded history representation of shape ``[B, H]``.

        Returns:
            Tuple ``(mu_q, logvar_q)`` of posterior mean and log-variance ``[B, L]``.
        """
        future = batch["ego_positions_xy"]     # [B, T, 2]
        mask = batch["ego_mask"]
        B, T, _ = future.shape
        lengths = mask.sum(dim=1).clamp_min(1).cpu()

        # Seed states (mgcvae.py:80-85): derived from first GT position.
        seed = future[:, 0, :]                 # [B, 2]
        h0 = self.future_enc_h0(seed).tanh().unsqueeze(0)       # [1, B, H]
        c0 = self.future_enc_c0(seed).tanh().unsqueeze(0)       # [1, B, H]
        # bidirectional LSTM needs 2-layer seed
        h0_bi = torch.cat([h0, h0], dim=0)    # [2, B, H]
        c0_bi = torch.cat([c0, c0], dim=0)

        packed = nn.utils.rnn.pack_padded_sequence(
            future, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.future_encoder(packed, (h0_bi, c0_bi))
        # h_n: [2, B, H] (fwd and bwd)
        fwd_h = h_n[0]                        # [B, H]
        bwd_h = h_n[1]                        # [B, H]

        concat = torch.cat([h_hist, fwd_h, bwd_h], dim=-1)  # [B, H+2H]
        params = self.q_z_xy(concat)                          # [B, 2*L]
        mu_q, logvar_q = params.chunk(2, dim=-1)
        return mu_q, logvar_q

    # ─────────────────────────────────────────────────────────────────────────
    def _decode(
        self,
        z: torch.Tensor,
        h_hist: torch.Tensor,
        prior: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Decode per-step position residuals with a GRU seeded by history and latent ``z``.

        Args:
            z: Sampled or MAP latent vector of shape ``[B, L]``.
            h_hist: Encoded history representation of shape ``[B, H]``.
            prior: Ego route prior positions of shape ``[B, T, 2]``.
            mask: Boolean validity mask of shape ``[B, T]``.

        Returns:
            Predicted position residual tensor of shape ``[B, T, 2]``.
        """
        B, T, _ = prior.shape
        seed = torch.cat([h_hist, z], dim=-1)   # [B, H+L]
        h = self.decoder_seed(seed).tanh()       # [B, H]

        outputs = []
        for t in range(T):
            inp = prior[:, t, :]               # [B, 2]
            h = self.decoder_gru(inp, h)       # [B, H]
            outputs.append(self.decoder_out(h))  # [B, 2]

        residual = torch.stack(outputs, dim=1)  # [B, T, 2]
        return residual

    # ─────────────────────────────────────────────────────────────────────────
    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Run the CVAE forward pass and return prior plus predicted residual.

        Args:
            batch: Collated batch containing ``ego_prior_xy`` ``[B, T, 2]``,
                ``ego_mask`` ``[B, T]``, and optionally ``ego_positions_xy`` during training.

        Returns:
            Dictionary with ``positions_xy`` ``[B, T, 2]`` and forwarded ``mask`` ``[B, T]``.
        """
        prior = batch["ego_prior_xy"]           # [B, T, 2]
        mask = batch["ego_mask"]                # [B, T] bool

        h_hist = self._encode_history(batch)    # [B, H]

        # ── Prior p(z|x) ─────────────────────────────────────────────────────
        prior_params = self.p_z_x(h_hist)       # [B, 2*L]
        mu_p, logvar_p = prior_params.chunk(2, dim=-1)

        # ── Posterior q(z|x,y) — only when GT available ───────────────────────
        if self.training and "ego_positions_xy" in batch:
            mu_q, logvar_q = self._encode_future(batch, h_hist)
            std_q = (0.5 * logvar_q).exp()
            z = mu_q + std_q * torch.randn_like(std_q)
        elif self.training:
            # Prior-only mode: sample from p(z|x) (no GT in batch)
            mu_q = mu_p.detach()
            logvar_q = logvar_p.detach()
            std_p = (0.5 * logvar_p).exp()
            z = mu_p + std_p * torch.randn_like(std_p)
        else:
            # Eval: deterministic MAP from prior (no GT at inference)
            mu_q = mu_p
            logvar_q = logvar_p
            z = mu_p

        # Stash for cvae_kl()
        self._mu_q = mu_q
        self._logvar_q = logvar_q
        self._mu_p = mu_p
        self._logvar_p = logvar_p

        residual = self._decode(z, h_hist, prior, mask)   # [B, T, 2]
        positions = prior + residual                       # NO envelope
        return {"positions_xy": positions, "mask": mask}

    # ─────────────────────────────────────────────────────────────────────────
    def cvae_kl(self) -> torch.Tensor:
        """Compute ``KL(q(z|x,y) || p(z|x))`` from the latest forward pass.

        Called by ``_compute_batch_loss`` when the objective includes ``cvae_kl``.

        Returns:
            Scalar mean KL divergence tensor across the batch.
        """
        mu_q = self._mu_q
        logvar_q = self._logvar_q
        mu_p = self._mu_p
        logvar_p = self._logvar_p
        if mu_q is None:
            raise RuntimeError("cvae_kl() called before forward()")
        # KL(N(mu_q, sig_q^2) || N(mu_p, sig_p^2))
        kl = -0.5 * (
            1
            + logvar_q
            - logvar_p
            - (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp()
        ).sum(dim=-1).mean()
        return kl
