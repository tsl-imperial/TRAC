# TRAC: Unit tests for trajectron pp adapter.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from typing import Any

import torch

from trac.baselines import build_baseline


def _synthetic_batch(B: int = 2, T: int = 5) -> dict[str, Any]:
    """Create a minimal synthetic batch for Trajectron++ adapter forward tests.

    Args:
        B: Batch size.
        T: Sequence length.

    Returns:
        Dictionary of synthetic ego, empty context, and metadata fields.
    """
    return {
        "ego_prior_xy": torch.randn(B, T, 2),
        "ego_mask": torch.ones(B, T, dtype=torch.bool),
        "ego_static_features": torch.zeros(B, 3),
        "context_prior_xy": torch.zeros(B, 0, T, 2),
        "context_mask": torch.zeros(B, 0, T, dtype=torch.bool),
        "lanelet_metadata": [{} for _ in range(B)],
    }


def test_trajectron_pp_strict_forward_shape() -> None:
    """Verify that trajectron_pp_strict outputs positions_xy and mask with expected shapes."""
    model = build_baseline("trajectron_pp_strict").eval()
    out = model(_synthetic_batch())
    assert out["positions_xy"].shape == (2, 5, 2)
    assert out["mask"].shape == (2, 5)


def test_trajectron_pp_strict_vs_native_differ() -> None:
    """Verify that trajectron_pp_strict and trajectron_pp_native produce distinct outputs."""
    torch.manual_seed(0)
    strict = build_baseline("trajectron_pp_strict").eval()
    torch.manual_seed(0)
    native = build_baseline("trajectron_pp_native").eval()
    batch = _synthetic_batch()
    out_s = strict(batch)["positions_xy"]
    out_n = native(batch)["positions_xy"]
    assert not torch.allclose(out_s, out_n, atol=1e-6), (
        "strict and native modes should differ (different architectures / parameter init)"
    )


def test_trajectron_pp_map_inference_is_deterministic() -> None:
    """Verify that Trajectron++ MAP inference is deterministic across repeated calls."""
    model = build_baseline("trajectron_pp_strict").eval()
    batch = _synthetic_batch()
    out1 = model(batch)["positions_xy"]
    out2 = model(batch)["positions_xy"]
    assert torch.equal(out1, out2), "MAP inference should be deterministic (z = mu_prior, no RNG)"
