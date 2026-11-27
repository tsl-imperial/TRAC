# TRAC: Module for emissions vtmicro (src/trac/eval/emissions_vtmicro.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

"""VT-Micro instantaneous emissions and fuel-rate proxy.

Implements the VT-Micro model of Rakha, Ahn and Trani (2004) / Ahn, Rakha,
Trani and Van Aerde (2002): the measure of effectiveness is

    MOE_e = exp( sum_{i=0..3} sum_{j=0..3} K^e_{ij} * v^i * a^j )

with speed ``v`` in km/h, acceleration ``a`` in km/h/s, and separate
coefficient tables for the acceleration (a >= 0) and deceleration (a < 0)
regimes. The natural exponent guarantees non-negative rates. Coefficients are
the published Oak Ridge National Laboratory composite light-duty vehicle
calibration: CO2 in mg/s and fuel in L/s.

Inputs are clamped to the ORNL calibration envelope (speed 0..121 km/h,
acceleration -1.5..3.7 m/s^2) so the cubic exponent is never extrapolated
outside the domain the regression was fitted on.
"""

import torch

# Published ORNL composite light-duty vehicle coefficients (Ahn et al., 2002).
# Row index i = speed power, column index j = acceleration power.
# Speed in km/h, acceleration in km/h/s; ln(fuel [L/s]) and ln(CO2 [mg/s]).
_FUEL_ACCEL = [
    [-7.735, 0.2295, -5.61e-3, 9.77e-5],
    [0.02799, 0.0068, -7.72e-4, 8.38e-6],
    [-2.23e-4, -4.40e-5, 7.90e-7, 8.17e-7],
    [1.09e-6, 4.80e-8, 3.27e-8, -7.79e-9],
]
_FUEL_DECEL = [
    [-7.735, -0.01799, -4.27e-3, 1.88e-4],
    [0.02804, 7.72e-3, 8.38e-4, 3.39e-5],
    [-2.20e-4, -5.22e-5, -7.44e-6, 2.77e-7],
    [1.08e-6, 2.47e-7, 4.87e-8, 3.79e-10],
]
_CO2_ACCEL = [
    [6.916, 0.217, 2.35e-4, -3.64e-4],
    [0.02754, 9.68e-3, -1.75e-3, 8.35e-5],
    [-2.07e-4, -1.01e-4, 1.97e-5, -1.02e-6],
    [9.80e-7, 3.66e-7, -1.08e-7, 8.50e-9],
]
_CO2_DECEL = [
    [6.915, -0.032, -9.17e-3, -2.89e-4],
    [0.0284, 8.53e-3, 1.15e-3, -3.06e-6],
    [-2.27e-4, -6.59e-5, -1.29e-5, -2.68e-7],
    [1.11e-6, 3.20e-7, 7.56e-8, 2.95e-9],
]

# ORNL calibration envelope: speeds 0..121 km/h, accelerations -1.5..3.7 m/s^2.
_SPEED_MAX_KMH = 121.0
_ACCEL_MIN_KMHPS = -1.5 * 3.6
_ACCEL_MAX_KMHPS = 3.7 * 3.6


def _speed_and_accel_from_xy(positions_xy: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute finite-difference speed and scalar acceleration from XY positions.

    Args:
        positions_xy: Trajectory positions of shape ``[..., T, 2]`` in metres.
        dt: Time step duration in seconds.

    Returns:
        Tuple ``(speed, acceleration)`` each of shape ``[..., T]`` in m/s and m/s^2.
    """
    velocity = torch.diff(positions_xy, dim=-2, prepend=positions_xy[..., :1, :]) / dt
    speed = torch.linalg.norm(velocity, dim=-1)
    acceleration = torch.diff(speed, dim=-1, prepend=speed[..., :1]) / dt
    return speed, acceleration


def _vtmicro_rate(
    speed_kmh: torch.Tensor,
    accel_kmhps: torch.Tensor,
    coeff_accel: list[list[float]],
    coeff_decel: list[list[float]],
) -> torch.Tensor:
    """Evaluate ``exp(sum_ij K_ij v^i a^j)`` with the regime picked per timestep.

    Args:
        speed_kmh: Speed tensor in km/h.
        accel_kmhps: Scalar acceleration tensor in km/h/s.
        coeff_accel: 4x4 VT-Micro coefficient matrix for ``a >= 0``.
        coeff_decel: 4x4 VT-Micro coefficient matrix for ``a < 0``.

    Returns:
        Instantaneous positive rate tensor matching the shape of ``speed_kmh``.
    """
    powers = torch.arange(4, device=speed_kmh.device, dtype=speed_kmh.dtype)
    v_pow = speed_kmh.unsqueeze(-1) ** powers  # [..., 4]
    a_pow = accel_kmhps.unsqueeze(-1) ** powers  # [..., 4]
    k_accel = torch.tensor(coeff_accel, device=speed_kmh.device, dtype=speed_kmh.dtype)
    k_decel = torch.tensor(coeff_decel, device=speed_kmh.device, dtype=speed_kmh.dtype)
    ln_accel = torch.einsum("...i,ij,...j->...", v_pow, k_accel, a_pow)
    ln_decel = torch.einsum("...i,ij,...j->...", v_pow, k_decel, a_pow)
    return torch.exp(torch.where(accel_kmhps >= 0, ln_accel, ln_decel))


def compute_emissions_proxy(
    positions_xy: torch.Tensor,
    *,
    dt: float = 0.04,
    mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute per-sample mean VT-Micro rates from an XY trajectory.

    Returns ``co2_proxy`` (mg/s) and ``fuel_proxy`` (L/s), each the mean
    instantaneous rate over the trajectory. When ``mask`` ([..., T] bool) is
    given, padded timesteps are excluded from the mean; the finite-difference
    spike at the valid-to-pad boundary is masked out with them.

    Args:
        positions_xy: Trajectory positions of shape ``[..., T, 2]`` in metres.
        dt: Time step duration in seconds.
        mask: Optional boolean validity mask of shape ``[..., T]``.

    Returns:
        Dictionary with ``co2_proxy`` and ``fuel_proxy`` tensors of shape ``[...]``.
    """
    speed, acceleration = _speed_and_accel_from_xy(positions_xy, dt)
    speed_kmh = (speed * 3.6).clamp(min=0.0, max=_SPEED_MAX_KMH)
    accel_kmhps = (acceleration * 3.6).clamp(min=_ACCEL_MIN_KMHPS, max=_ACCEL_MAX_KMHPS)
    co2 = _vtmicro_rate(speed_kmh, accel_kmhps, _CO2_ACCEL, _CO2_DECEL)
    fuel = _vtmicro_rate(speed_kmh, accel_kmhps, _FUEL_ACCEL, _FUEL_DECEL)
    if mask is not None:
        mask_f = mask.to(dtype=co2.dtype, device=co2.device)
        denom = mask_f.sum(dim=-1).clamp_min(1.0)
        return {
            "co2_proxy": (co2 * mask_f).sum(dim=-1) / denom,
            "fuel_proxy": (fuel * mask_f).sum(dim=-1) / denom,
        }
    return {
        "co2_proxy": co2.mean(dim=-1),
        "fuel_proxy": fuel.mean(dim=-1),
    }


def aggregate_emissions_proxy(
    positions_xy: torch.Tensor,
    *,
    dt: float = 0.04,
    mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute batch-mean VT-Micro CO2 and fuel rate proxies.

    Args:
        positions_xy: Trajectory positions of shape ``[..., T, 2]`` in metres.
        dt: Time step duration in seconds.
        mask: Optional boolean validity mask of shape ``[..., T]``.

    Returns:
        Dictionary mapping ``co2_proxy`` and ``fuel_proxy`` to Python floats.
    """
    sample = compute_emissions_proxy(positions_xy, dt=dt, mask=mask)
    return {key: float(value.mean().detach().cpu()) for key, value in sample.items()}
