# TRAC: Tests for KalmanBaseline.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""
Tests for KalmanBaseline.

Ported from archive/tests/unit/test_kalman_baseline.py and retargeted to the
new dict contract:  forward(batch) -> {"positions_xy": [B,T,2], "mask": [B,T]}.

No CasADi import is required.  All math is pure numpy inside the module.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trac.baselines.kalman import KalmanBaseline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_batch(
    B: int = 2,
    T: int = 12,
    lengths: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Build a synthetic straight-line batch dictionary for Kalman baseline tests.

    Args:
        B: Batch size.
        T: Total padded sequence length.
        lengths: Optional per-sample valid lengths; defaults to full length ``T``.

    Returns:
        Dictionary containing ``ego_prior_xy`` and ``ego_mask`` tensors.
    """
    if lengths is None:
        lengths = [T] * B
    prior = torch.zeros(B, T, 2)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, L in enumerate(lengths):
        # Simple straight-line prior from (0,0) to (1,1)
        t = torch.linspace(0.0, 1.0, L)
        prior[i, :L, 0] = t
        prior[i, :L, 1] = t
        mask[i, :L] = True
    return {"ego_prior_xy": prior, "ego_mask": mask}


def _endpoint_tol() -> float:
    """Return the maximum allowable endpoint reconstruction tolerance in metres.

    Returns:
        Absolute tolerance threshold for start and end positions.
    """
    return 1e-4


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_forward_shape() -> None:
    """Output positions_xy is [B, T, 2] and mask round-trips."""
    B, T = 2, 12
    model = KalmanBaseline()
    batch = _make_batch(B, T)
    out = model(batch)
    assert "positions_xy" in out
    assert "mask" in out
    assert out["positions_xy"].shape == (B, T, 2)
    assert out["mask"].shape == (B, T)
    assert (out["mask"] == batch["ego_mask"]).all()


def test_endpoints_satisfied() -> None:
    """Output rows 0 and L-1 must match the derived start/end positions."""
    B, T = 2, 15
    model = KalmanBaseline()
    batch = _make_batch(B, T)
    out = model(batch)

    pred_xy = out["positions_xy"]
    prior_xy = batch["ego_prior_xy"]
    mask = batch["ego_mask"]

    for i in range(B):
        L = mask[i].sum().item()
        start = prior_xy[i, 0].numpy()
        end = prior_xy[i, L - 1].numpy()
        out_start = pred_xy[i, 0].detach().numpy()
        out_end = pred_xy[i, L - 1].detach().numpy()
        np.testing.assert_allclose(out_start, start, atol=_endpoint_tol(),
                                   err_msg=f"sample {i}: start endpoint mismatch")
        np.testing.assert_allclose(out_end, end, atol=_endpoint_tol(),
                                   err_msg=f"sample {i}: end endpoint mismatch")


def test_finite_values_throughout() -> None:
    """All output values in the valid region must be finite."""
    B, T = 3, 10
    model = KalmanBaseline()
    batch = _make_batch(B, T)
    out = model(batch)
    pred = out["positions_xy"]
    mask = out["mask"]
    assert torch.isfinite(pred[mask]).all(), "non-finite values in valid region"


def test_variable_length_masks() -> None:
    """Variable-length samples must each produce correct shapes and finite values."""
    B, T = 3, 20
    lengths = [8, 15, 20]
    model = KalmanBaseline()
    batch = _make_batch(B, T, lengths=lengths)
    out = model(batch)

    assert out["positions_xy"].shape == (B, T, 2)
    assert out["mask"].shape == (B, T)

    for i, L in enumerate(lengths):
        valid = out["positions_xy"][i, :L]
        assert torch.isfinite(valid).all(), f"sample {i}: non-finite in valid region"
        # Padded tail should stay zero / non-contaminated (mask is False)
        assert not out["mask"][i, L:].any(), f"sample {i}: padded tail not masked"


def test_no_casadi_import() -> None:
    """KalmanBaseline must not import CasADi at module level or in forward."""
    import sys as _sys

    # Check that casadi is NOT in the module's dependencies
    kalman_module_name = "trac.baselines.kalman"
    if kalman_module_name in _sys.modules:
        mod = _sys.modules[kalman_module_name]
        src = Path(mod.__file__).read_text()
        assert "import casadi" not in src
        assert "from casadi" not in src


def test_no_trainable_parameters() -> None:
    """KalmanBaseline must have zero trainable parameters."""
    from trac.utils import param_count
    model = KalmanBaseline()
    assert param_count(model) == 0, "KalmanBaseline must have no trainable params"


def test_tuning_constants_readable_from_config() -> None:
    """Constructor must accept Q_scale_vehicle, R_endpoint, P_init_scale."""
    model = KalmanBaseline(Q_scale_vehicle=0.05, R_endpoint=1e-5, P_init_scale=2.0)
    batch = _make_batch(2, 10)
    out = model(batch)
    assert out["positions_xy"].shape == (2, 10, 2)


def test_batch_size_one() -> None:
    """Single-sample batch must work without shape errors."""
    model = KalmanBaseline()
    batch = _make_batch(1, 8)
    out = model(batch)
    assert out["positions_xy"].shape == (1, 8, 2)
