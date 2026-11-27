# TRAC: Module for kalman (src/trac/baselines/kalman.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Pure-numpy EKF helpers (ported from archive/model/baselines.py)
# No CasADi dependency, vehicle-only (no pedestrian branch).
# ---------------------------------------------------------------------------

def _f_vehicle(s: np.ndarray, dt: float) -> np.ndarray:
    """Propagate the extended unicycle state [x, y, theta, v] by one step.

    Args:
        s: Current 4D state vector ``[x, y, theta, v]``.
        dt: Time step duration in seconds.

    Returns:
        Next 4D state vector with the same dtype as ``s``.
    """
    x, y, theta, v = s
    return np.array(
        [
            x + dt * v * np.cos(theta),
            y + dt * v * np.sin(theta),
            theta,
            v,
        ],
        dtype=s.dtype,
    )


def _F_vehicle(s: np.ndarray, dt: float) -> np.ndarray:
    """Compute the Jacobian of ``_f_vehicle`` with respect to the state.

    Args:
        s: Current 4D state vector ``[x, y, theta, v]``.
        dt: Time step duration in seconds.

    Returns:
        4x4 Jacobian matrix with the same dtype as ``s``.
    """
    _, _, theta, v = s
    return np.array(
        [
            [1.0, 0.0, -dt * v * np.sin(theta), dt * np.cos(theta)],
            [0.0, 1.0,  dt * v * np.cos(theta), dt * np.sin(theta)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=s.dtype,
    )


def _ekf_predict(
    s: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one EKF prediction step with zero control input.

    Args:
        s: Current 4D state estimate ``[x, y, theta, v]``.
        P: Current 4x4 state covariance matrix.
        Q: 4x4 process-noise covariance matrix.
        dt: Time step duration in seconds.

    Returns:
        Tuple ``(s_pred, P_pred)`` of predicted state and covariance.
    """
    s_pred = _f_vehicle(s, dt)
    F = _F_vehicle(s, dt)
    P_pred = F @ P @ F.T + Q
    return s_pred, P_pred


def _ekf_update(
    s_pred: np.ndarray,
    P_pred: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one EKF measurement update step.

    Args:
        s_pred: Predicted state vector.
        P_pred: Predicted state covariance matrix.
        z: Measurement vector.
        H: Measurement observation matrix.
        R: Measurement-noise covariance matrix.

    Returns:
        Tuple ``(s, P)`` of updated state estimate and covariance.
    """
    innovation = z - H @ s_pred
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    s = s_pred + K @ innovation
    eye = np.eye(P_pred.shape[0], dtype=P_pred.dtype)
    P = (eye - K @ H) @ P_pred
    return s, P


def _rts_smooth(
    states_fwd: np.ndarray,
    covs_fwd: np.ndarray,
    Q: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the Rauch-Tung-Striebel backward smoothing pass.

    Args:
        states_fwd: Forward-filtered state sequence of shape ``[N, 4]``.
        covs_fwd: Forward-filtered covariance sequence of shape ``[N, 4, 4]``.
        Q: 4x4 process-noise covariance matrix.
        dt: Time step duration in seconds.

    Returns:
        Tuple ``(states_smooth, covs_smooth)`` of smoothed states and covariances.
    """
    states_smooth = states_fwd.copy()
    covs_smooth = covs_fwd.copy()
    N = states_fwd.shape[0]
    for k in range(N - 2, -1, -1):
        F = _F_vehicle(states_fwd[k], dt)
        P_pred = F @ covs_fwd[k] @ F.T + Q
        C = covs_fwd[k] @ F.T @ np.linalg.inv(P_pred)
        predicted_next = _f_vehicle(states_fwd[k], dt)
        states_smooth[k] = states_fwd[k] + C @ (states_smooth[k + 1] - predicted_next)
        covs_smooth[k] = covs_fwd[k] + C @ (covs_smooth[k + 1] - P_pred) @ C.T
    return states_smooth, covs_smooth


# ---------------------------------------------------------------------------
# KalmanBaseline
# ---------------------------------------------------------------------------

class KalmanBaseline(nn.Module):
    """Classical EKF + RTS smoother baseline for vehicle trajectory reconstruction.

    Reconstructs the interior trajectory from boundary endpoint states under an
    extended-unicycle motion model. Strict mode only: the dense Catmull-Rom prior
    is used solely to derive endpoint heading and speed; the interior is seeded by
    linear interpolation between the two endpoints.

    No trainable parameters. Wrapped as nn.Module for registry/pipeline uniformity.

    Args:
        Q_scale_vehicle: Process-noise scale. Q = Q_scale_vehicle * diag([0.01, 0.01, 0.1, 0.5]).
        R_endpoint: Endpoint measurement noise. R = R_endpoint * I_4. Keep small to pin endpoints.
        P_init_scale: Initial covariance scale.
        dt: Time step in seconds (default 0.04 = 25 Hz).
    """

    def __init__(
        self,
        Q_scale_vehicle: float = 0.1,
        R_endpoint: float = 1e-6,
        P_init_scale: float = 1.0,
        dt: float = 0.04,
    ) -> None:
        """Initialise EKF and RTS noise and timing parameters.

        Args:
            Q_scale_vehicle: Process-noise scale applied to the base vehicle diagonal.
            R_endpoint: Endpoint measurement-noise variance multiplier.
            P_init_scale: Initial state covariance scale factor.
            dt: Time step duration in seconds.
        """
        super().__init__()
        self.Q_scale_vehicle = Q_scale_vehicle
        self.R_endpoint = R_endpoint
        self.P_init_scale = P_init_scale
        self.dt = dt

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        """Run EKF + RTS smoother on each sample in the batch.

        Args:
            batch: must contain:
                ego_prior_xy: [B, T, 2] dense Catmull-Rom prior positions.
                ego_mask:     [B, T] bool, True = valid timestep.

        Returns:
            dict with:
                positions_xy: [B, T, 2]; valid region filled by smoother, padded tail zeroed.
                mask:         [B, T] bool, forwarded unchanged.
        """
        from trac.models.state_derivation import derive_4d_state_from_positions

        ego_prior_xy: torch.Tensor = batch["ego_prior_xy"]  # [B, T, 2]
        ego_mask: torch.Tensor = batch["ego_mask"]           # [B, T] bool

        B, T, _ = ego_prior_xy.shape
        device = ego_prior_xy.device
        dtype = ego_prior_xy.dtype

        # Derive 4D state from the prior to extract endpoint heading + speed.
        state_4d = derive_4d_state_from_positions(
            ego_prior_xy, mask=ego_mask, dt=self.dt
        )  # [B, T, 4]: [x, y, theta, v]

        output_positions = torch.zeros(B, T, 2, device=device, dtype=dtype)

        for i in range(B):
            L = int(ego_mask[i].sum().item())
            if L < 2:
                # Degenerate sample: copy prior positions as-is.
                output_positions[i, :L] = ego_prior_xy[i, :L]
                continue

            start_state = state_4d[i, 0].detach().cpu().numpy().astype(np.float64)
            end_state = state_4d[i, L - 1].detach().cpu().numpy().astype(np.float64)

            smoothed = self._kalman_filter_vehicle(start_state, end_state, L)
            output_positions[i, :L] = torch.tensor(
                smoothed[:, :2], dtype=dtype, device=device
            )

        return {"positions_xy": output_positions, "mask": ego_mask}

    def _kalman_filter_vehicle(
        self,
        start_state: np.ndarray,
        end_state: np.ndarray,
        L: int,
    ) -> np.ndarray:
        """Run EKF + RTS for a single vehicle sample of valid length L.

        Args:
            start_state: [4] start state [x, y, theta, v].
            end_state:   [4] end state [x, y, theta, v].
            L:           number of valid timesteps.

        Returns:
            smoothed: [L, 4] smoothed state sequence with endpoints pinned.
        """
        state_dim = 4
        Q = self.Q_scale_vehicle * np.diag([0.01, 0.01, 0.1, 0.5]).astype(np.float64)
        H = np.eye(state_dim, dtype=np.float64)
        R = self.R_endpoint * np.eye(state_dim, dtype=np.float64)
        # No-prior initialisation uses 10x scale (archive :576 pattern).
        P_init = 10.0 * self.P_init_scale * np.eye(state_dim, dtype=np.float64)

        # Seed interior with linear interpolation between 4D endpoints (strict mode).
        init_states = np.stack(
            [np.linspace(start_state[d], end_state[d], L) for d in range(state_dim)],
            axis=-1,
        ).astype(np.float64)  # [L, 4]

        states_fwd = np.zeros((L, state_dim), dtype=np.float64)
        covs_fwd = np.zeros((L, state_dim, state_dim), dtype=np.float64)

        state = init_states[0].copy()
        covariance = P_init.copy()

        # Endpoint measurement at k=0.
        state, covariance = _ekf_update(state, covariance, start_state, H, R)
        states_fwd[0] = state
        covs_fwd[0] = covariance

        # Dynamics-only predict for interior steps.
        for k in range(1, L):
            state, covariance = _ekf_predict(state, covariance, Q, self.dt)
            states_fwd[k] = state
            covs_fwd[k] = covariance

        # Endpoint measurement at k=L-1.
        end_updated, end_cov = _ekf_update(states_fwd[-1], covs_fwd[-1], end_state, H, R)
        states_fwd[-1] = end_updated
        covs_fwd[-1] = end_cov

        # RTS backward smoother.
        states_smooth, _ = _rts_smooth(states_fwd, covs_fwd, Q, self.dt)

        # Pin endpoints exactly and wrap heading to [-pi, pi].
        states_smooth[0] = start_state
        states_smooth[-1] = end_state
        states_smooth[:, 2] = (states_smooth[:, 2] + np.pi) % (2.0 * np.pi) - np.pi

        return states_smooth
