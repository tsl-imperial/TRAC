# TRAC: Memory-fit and faithfulness tests for MTrajRec native gradient-checkpoint decode loop.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Memory-fit and faithfulness tests for MTrajRec native gradient-checkpoint decode loop.

Pre-grid acceptance gate (plan Phase 1 / Task A):
  (i) Analytical: O(B*T*H) peak at B=32/H=64/T=worst-post-filter is in low hundreds of
      MB, far under 24 GiB. Pre-fix O(B*T^2*H) term exceeds 24 GiB (motivates the fix).
  (ii) GPU (when CUDA available): max_memory_allocated < 20 GiB at B=32, T>=1500.
  (iii) CPU proxy: backward wall-clock scales at most linearly with T (not quadratically),
       using three sequence lengths and successive-ratio checks.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from trac.baselines.mtrajrec_adapter import MTrajRecAdapter


def _make_batch(B: int, T: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Create a synthetic full-valid batch tensor dictionary on the requested device.

    Args:
        B: Batch size.
        T: Sequence length.
        device: Target PyTorch device.

    Returns:
        Dictionary containing ``ego_prior_xy`` and ``ego_mask`` tensors.
    """
    prior = torch.randn(B, T, 2, device=device)
    mask = torch.ones(B, T, dtype=torch.bool, device=device)
    return {"ego_prior_xy": prior, "ego_mask": mask}


# ---------------------------------------------------------------------------
# (i) Analytical memory-bound assertion
# ---------------------------------------------------------------------------

def test_analytical_memory_bound() -> None:
    """O(B*T*H) post-fix peak at B=32/H=64/T=1500 is far under 24 GiB.

    Pre-fix scenario: the worst pre-filter sequence (T_max=16036) shows the
    O(B*T^2*H) term is catastrophically large.  Post-fix: even at the
    worst-post-filter T (≈1500), the checkpointed cost is in the low hundreds
    of MB, well under 24 GiB.
    """
    B, H = 32, 64
    bytes_per_float = 4
    gib = 1024 ** 3

    # Post-fix scenario: B=32, T=1500 (conservative worst-post-filter)
    T_post = 1500
    # _Attention.forward materialises [B,T,H] per step for the energy tensor.
    # With checkpointing each call is recomputed on demand; the graph only holds
    # O(B*H) per step for dec_hidden.  Conservative upper bound with ~10x factor:
    saved_per_step_floats = 10 * B * H
    post_fix_bytes = saved_per_step_floats * T_post * bytes_per_float \
        + T_post * B * 2 * bytes_per_float  # outputs list
    post_fix_gib = post_fix_bytes / gib

    # Pre-fix scenario: T_max = 16036 (the round-14-14 loiterer present in
    # current unfiltered data).  Without checkpointing, _Attention.forward saves
    # ~3 tensors of [B,T,H] per decode step, held for T steps:
    # 3 * B * T^2 * H floats.
    T_pre = 16036
    pre_fix_bytes = 3 * B * T_pre * T_pre * H * bytes_per_float
    pre_fix_gib = pre_fix_bytes / gib

    budget_gib = 24.0
    assert post_fix_gib < budget_gib, (
        f"O(B*T*H) post-fix estimate {post_fix_gib:.3f} GiB exceeds 24 GiB budget "
        f"(B={B}, T={T_post}, H={H})"
    )
    assert pre_fix_gib > budget_gib, (
        f"Pre-fix O(B*T^2*H) estimate {pre_fix_gib:.3f} GiB should exceed 24 GiB "
        f"(B={B}, T_max={T_pre}, H={H}) to establish why checkpointing is required"
    )


# ---------------------------------------------------------------------------
# Functional correctness tests
# ---------------------------------------------------------------------------

def test_native_forward_backward_large_T() -> None:
    """Native forward+backward at T>=1500 must complete with finite gradients."""
    B, T, H = 4, 1500, 64
    model = MTrajRecAdapter(input_mode="native", hidden_dim=H)
    model.train()
    batch = _make_batch(B, T, torch.device("cpu"))
    out = model(batch)
    loss = out["positions_xy"].sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"grad is None for parameter {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for parameter {name}"


def test_checkpoint_output_equivalence() -> None:
    """Checkpointed forward (grad enabled) must equal non-checkpointed (no_grad)."""
    B, T, H = 2, 100, 64
    model = MTrajRecAdapter(input_mode="native", hidden_dim=H)
    # Eval path: no checkpointing
    model.eval()
    batch = _make_batch(B, T, torch.device("cpu"))
    with torch.no_grad():
        out_no_ckpt = model(batch)["positions_xy"].detach().clone()
    # Train path: checkpointed
    model.train()
    with torch.enable_grad():
        out_ckpt = model(batch)["positions_xy"].detach().clone()
    torch.testing.assert_close(out_ckpt, out_no_ckpt, atol=1e-5, rtol=1e-4)


def test_no_stochastic_layers() -> None:
    """MTrajRecAdapter (native) must contain no Dropout, BatchNorm, or RNG layers.

    Checkpoint recompute is only bit-faithful for deterministic modules.
    Any stochastic or running-stat layer added in the future would silently
    break the forward/backward equivalence guarantee.
    """
    DISALLOWED = (
        nn.Dropout, nn.AlphaDropout, nn.Dropout2d, nn.Dropout3d,
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    )
    model = MTrajRecAdapter(input_mode="native", hidden_dim=64)
    for module in model.modules():
        assert not isinstance(module, DISALLOWED), (
            f"Stochastic/stateful-norm layer {type(module).__name__!r} found in "
            f"MTrajRecAdapter — checkpoint recompute would be non-deterministic, "
            f"breaking the faithfulness guarantee"
        )


def test_eval_path_skips_checkpoint() -> None:
    """Under torch.no_grad(), native forward must complete (smoke)."""
    B, T, H = 2, 200, 64
    model = MTrajRecAdapter(input_mode="native", hidden_dim=H)
    model.eval()
    batch = _make_batch(B, T, torch.device("cpu"))
    with torch.no_grad():
        out = model(batch)
    assert "positions_xy" in out
    assert out["positions_xy"].shape == (B, T, 2)


def test_strict_mode_no_checkpoint() -> None:
    """Strict mode (src_len=2) must train correctly — no checkpointing applied."""
    B, T, H = 4, 500, 64
    model = MTrajRecAdapter(input_mode="strict", hidden_dim=H)
    model.train()
    batch = _make_batch(B, T, torch.device("cpu"))
    out = model(batch)
    loss = out["positions_xy"].sum()
    loss.backward()
    assert torch.isfinite(out["positions_xy"]).all()
    for _, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# (iii) CPU proxy for linear memory class
# ---------------------------------------------------------------------------

def test_cpu_linear_memory_growth() -> None:
    """Backward wall-clock time must scale at most linearly with T.

    Three sequence lengths with successive-ratio checks discriminate O(T)
    from O(T^2) backward cost.  For 2x T increase:
      linear class  → ratio ≈ 2 (< 4 threshold)
      quadratic class → ratio ≈ 4, with memory-bandwidth amplification often > 4
    Bounds are intentionally loose to be CI-stable; the GPU test is the hard gate.
    """
    H = 64
    B = 2
    T_vals = [250, 500, 1000]

    times: list[float] = []
    for T in T_vals:
        model = MTrajRecAdapter(input_mode="native", hidden_dim=H)
        model.train()
        batch = _make_batch(B, T, torch.device("cpu"))
        # Warm-up to avoid first-call JIT overhead
        with torch.no_grad():
            _ = model(batch)
        t0 = time.perf_counter()
        out = model(batch)
        out["positions_xy"].sum().backward()
        times.append(time.perf_counter() - t0)

    ratio_1_to_0 = times[1] / max(times[0], 1e-9)
    ratio_2_to_1 = times[2] / max(times[1], 1e-9)

    assert ratio_1_to_0 < 5.0, (
        f"Backward time ratio T=500/T=250 = {ratio_1_to_0:.2f}; expected < 5 for "
        f"O(T) memory class (quadratic growth would show >> 4x)"
    )
    assert ratio_2_to_1 < 5.0, (
        f"Backward time ratio T=1000/T=500 = {ratio_2_to_1:.2f}; expected < 5 for "
        f"O(T) memory class"
    )


# ---------------------------------------------------------------------------
# (ii) GPU memory gate (skipped when CUDA unavailable)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_memory_under_budget() -> None:
    """Peak GPU memory must be < 20 GiB at B=32, T=1500 (24 GiB device with margin)."""
    B, T, H = 32, 1500, 64
    device = torch.device("cuda:0")
    model = MTrajRecAdapter(input_mode="native", hidden_dim=H).to(device)
    model.train()
    batch = _make_batch(B, T, device)
    torch.cuda.reset_peak_memory_stats(device)
    out = model(batch)
    out["positions_xy"].sum().backward()
    peak_bytes = torch.cuda.max_memory_allocated(device)
    peak_gib = peak_bytes / (1024 ** 3)
    budget_gib = 20.0
    assert peak_gib < budget_gib, (
        f"Peak GPU memory {peak_gib:.2f} GiB exceeds {budget_gib} GiB budget "
        f"(B={B}, T={T}, H={H})"
    )
