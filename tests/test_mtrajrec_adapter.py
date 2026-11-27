# TRAC: Unit tests for mtrajrec adapter.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import torch

from trac.baselines import build_baseline


def _synthetic_batch(B: int = 2, T: int = 5) -> dict[str, torch.Tensor]:
    """Create a minimal synthetic batch dictionary for MTrajRec adapter tests.

    Args:
        B: Batch size.
        T: Number of trajectory timesteps.

    Returns:
        Synthetic batch dictionary containing ego priors, masks, static features, and empty context.
    """
    return {
        "ego_prior_xy": torch.randn(B, T, 2),
        "ego_mask": torch.ones(B, T, dtype=torch.bool),
        "ego_static_features": torch.zeros(B, 3),
        "context_prior_xy": torch.zeros(B, 0, T, 2),
        "context_mask": torch.zeros(B, 0, T, dtype=torch.bool),
        "lanelet_metadata": [{} for _ in range(B)],
    }


def test_mtrajrec_strict_forward_shape() -> None:
    """Verify mtrajrec_strict returns positions_xy and mask with expected batch and horizon shapes."""
    model = build_baseline("mtrajrec_strict").eval()
    out = model(_synthetic_batch())
    assert out["positions_xy"].shape == (2, 5, 2)
    assert out["mask"].shape == (2, 5)


def test_mtrajrec_strict_vs_native_differ() -> None:
    """Verify mtrajrec_strict and mtrajrec_native produce distinct outputs on the same batch."""
    torch.manual_seed(0)
    strict = build_baseline("mtrajrec_strict").eval()
    torch.manual_seed(0)
    native = build_baseline("mtrajrec_native").eval()
    batch = _synthetic_batch()
    out_s = strict(batch)["positions_xy"]
    out_n = native(batch)["positions_xy"]
    assert not torch.allclose(out_s, out_n, atol=1e-6), (
        "strict and native modes should differ (different architectures / parameter init)"
    )


def test_mtrajrec_forward_is_deterministic_in_eval() -> None:
    """Verify MTrajRec eval forward produces bitwise-identical outputs across repeated calls."""
    model = build_baseline("mtrajrec_strict").eval()
    batch = _synthetic_batch()
    out1 = model(batch)["positions_xy"]
    out2 = model(batch)["positions_xy"]
    assert torch.equal(out1, out2), (
        "MTrajRec is a deterministic seq2seq; eval forward should be identical across calls"
    )
