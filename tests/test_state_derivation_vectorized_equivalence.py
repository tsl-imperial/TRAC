# TRAC: Equivalence and gradient gate for vectorized state_derivation functions.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Equivalence and gradient gate for vectorized state_derivation functions.

The vectorized masked_first_derivative and _fill_stationary_heading replace
per-element Python loops. These tests are the safety gate they land behind:

- Randomized equivalence between vectorized and _reference loop across all
  documented edge cases, fp32 and fp64.
- torch.equal bit-exact comparison (documented fallback to fp32 allclose where
  applicable, but both functions achieve bit-exact results).
- Gradient parity for masked_first_derivative w.r.t. values.
"""

from __future__ import annotations

import math
import time

import pytest
import torch

from trac.models.state_derivation import (
    _fill_stationary_heading,
    _fill_stationary_heading_reference,
    _masked_first_derivative_reference,
    masked_first_derivative,
)

SEEDS = (0, 1, 7, 13, 42)
DTYPES = (torch.float32, torch.float64)


# ---------------------------------------------------------------------------
# masked_first_derivative equivalence helpers
# ---------------------------------------------------------------------------


def _rand_values(batch: int, steps: int, dims: int, *, generator: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    """Sample a random tensor of shape ``(batch, steps, dims)``.

    Args:
        batch: Batch dimension size.
        steps: Sequence length.
        dims: Feature channel count.
        generator: Deterministic PyTorch random generator.
        dtype: Floating-point tensor dtype.

    Returns:
        Random normal tensor of shape ``(batch, steps, dims)``.
    """
    return torch.randn(batch, steps, dims, generator=generator, dtype=dtype)


def _rand_mask(batch: int, steps: int, *, generator: torch.Generator, valid_prob: float = 0.7) -> torch.Tensor:
    """Sample a random boolean validity mask of shape ``(batch, steps)``.

    Args:
        batch: Batch dimension size.
        steps: Sequence length.
        generator: Deterministic PyTorch random generator.
        valid_prob: Probability that each entry is True.

    Returns:
        Boolean tensor of shape ``(batch, steps)``.
    """
    return torch.rand(batch, steps, generator=generator) < valid_prob


def _check_mfd_equal(
    values: torch.Tensor,
    mask: torch.Tensor,
    dt: float | torch.Tensor,
    *,
    label: str,
) -> None:
    """Assert equivalence between vectorized and reference masked_first_derivative.

    Args:
        values: Input trajectory tensor.
        mask: Boolean validity mask.
        dt: Scalar timestep or time tensor.
        label: Descriptive label included in assertion messages.
    """
    out_vec = masked_first_derivative(values, mask=mask, dt=dt)
    out_ref = _masked_first_derivative_reference(values, mask=mask, dt=dt)
    if values.dtype == torch.float64:
        assert torch.equal(out_vec, out_ref), f"{label}: fp64 torch.equal failed"
    else:
        # For fp32 attempt torch.equal first and fall back to allclose if it fails.
        # Both paths use identical gather-and-select sequences so bit-exactness
        # is expected, but document the fallback tolerance here in case any
        # platform-specific FMA reordering breaks exact equality in fp32.
        if not torch.equal(out_vec, out_ref):
            assert torch.allclose(out_vec, out_ref, atol=1e-6, rtol=1e-6), (
                f"{label}: fp32 allclose(1e-6) failed after torch.equal failed"
            )


# ---------------------------------------------------------------------------
# masked_first_derivative: randomized equivalence, variable masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_random_variable_mask(seed: int, dtype: torch.dtype) -> None:
    """Verify vectorized masked_first_derivative matches reference on random masks."""
    gen = torch.Generator().manual_seed(seed)
    B, T, D = 4, 20, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = _rand_mask(B, T, generator=gen, valid_prob=0.6)
    _check_mfd_equal(values, mask, dt=0.04, label=f"variable_mask seed={seed} {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_all_valid(dtype: torch.dtype) -> None:
    """Verify vectorized masked_first_derivative matches reference on all-valid masks."""
    gen = torch.Generator().manual_seed(3)
    B, T, D = 3, 15, 3
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_mfd_equal(values, mask, dt=1.0, label=f"all_valid {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_no_valid_rows(dtype: torch.dtype) -> None:
    """Every row in the batch has all-False mask (no valid timesteps)."""
    B, T, D = 3, 10, 2
    values = torch.randn(B, T, D, dtype=dtype)
    mask = torch.zeros(B, T, dtype=torch.bool)
    _check_mfd_equal(values, mask, dt=0.04, label=f"no_valid_rows {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_single_valid_point_per_row(dtype: torch.dtype) -> None:
    """Each batch row has exactly one valid timestep (isolated, yields zero derivative)."""
    gen = torch.Generator().manual_seed(5)
    B, T, D = 4, 12, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        t = b % T
        mask[b, t] = True
    _check_mfd_equal(values, mask, dt=0.04, label=f"single_valid {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_leading_invalid_run(dtype: torch.dtype) -> None:
    """Several invalid steps at the start of each sequence."""
    gen = torch.Generator().manual_seed(8)
    B, T, D = 3, 16, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, :5] = False  # leading invalid
    _check_mfd_equal(values, mask, dt=0.04, label=f"leading_invalid {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_trailing_invalid_run(dtype: torch.dtype) -> None:
    """Several invalid steps at the end of each sequence (suffix padding)."""
    gen = torch.Generator().manual_seed(9)
    B, T, D = 3, 16, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, -5:] = False
    _check_mfd_equal(values, mask, dt=0.04, label=f"trailing_invalid {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_interleaved_invalid_gaps(dtype: torch.dtype) -> None:
    """Valid and invalid timesteps interleaved in a checkerboard pattern."""
    gen = torch.Generator().manual_seed(11)
    B, T, D = 4, 18, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, ::2] = True  # even positions valid
    _check_mfd_equal(values, mask, dt=0.04, label=f"interleaved_gaps {dtype}")


@pytest.mark.parametrize("seed", (0, 7, 42))
@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_mixed_validity_per_row(seed: int, dtype: torch.dtype) -> None:
    """Each batch row has a different random validity pattern."""
    gen = torch.Generator().manual_seed(seed)
    B, T, D = 6, 25, 3
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = _rand_mask(B, T, generator=gen, valid_prob=0.5)
    _check_mfd_equal(values, mask, dt=0.04, label=f"mixed_per_row seed={seed} {dtype}")


# ---------------------------------------------------------------------------
# masked_first_derivative: dt form variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_scalar_dt(dtype: torch.dtype) -> None:
    """Verify vectorized masked_first_derivative matches reference with scalar dt."""
    gen = torch.Generator().manual_seed(20)
    B, T, D = 3, 10, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = _rand_mask(B, T, generator=gen)
    _check_mfd_equal(values, mask, dt=0.04, label=f"scalar_dt {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_per_step_dt_btm1(dtype: torch.dtype) -> None:
    """Per-step dt tensor of shape [B, T-1]."""
    gen = torch.Generator().manual_seed(21)
    B, T, D = 3, 10, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = _rand_mask(B, T, generator=gen)
    dt = (0.03 + 0.02 * torch.rand(B, T - 1, generator=gen, dtype=dtype))
    _check_mfd_equal(values, mask, dt=dt, label=f"per_step_dt_BTm1 {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_absolute_time_bt(dtype: torch.dtype) -> None:
    """Absolute-time tensor of shape [B, T] (monotone timestamps)."""
    gen = torch.Generator().manual_seed(22)
    B, T, D = 3, 10, 2
    values = _rand_values(B, T, D, generator=gen, dtype=dtype)
    mask = _rand_mask(B, T, generator=gen)
    # Build monotone absolute timestamps
    steps = torch.cumsum(0.03 + 0.02 * torch.rand(B, T, generator=gen, dtype=dtype), dim=-1)
    _check_mfd_equal(values, mask, dt=steps, label=f"absolute_time_BT {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_mfd_2d_squeeze_input(dtype: torch.dtype) -> None:
    """Input without batch dimension (2D input: [T, D]) exercises squeeze path."""
    gen = torch.Generator().manual_seed(23)
    T, D = 12, 2
    values_2d = torch.randn(T, D, generator=gen, dtype=dtype)
    mask_1d = torch.rand(T, generator=gen) < 0.7
    out_vec = masked_first_derivative(values_2d, mask=mask_1d, dt=0.04)
    out_ref = _masked_first_derivative_reference(values_2d, mask=mask_1d, dt=0.04)
    assert out_vec.shape == (T, D), "squeeze output shape wrong"
    if dtype == torch.float64:
        assert torch.equal(out_vec, out_ref), f"squeeze fp64 torch.equal failed {dtype}"
    else:
        assert torch.allclose(out_vec, out_ref, atol=1e-6, rtol=1e-6), f"squeeze fp32 allclose failed {dtype}"


# ---------------------------------------------------------------------------
# masked_first_derivative: gradient parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", (0, 7))
def test_mfd_gradient_parity_fp64(seed: int) -> None:
    """Gradient w.r.t. values must match between vectorized and reference (fp64)."""
    B, T, D = 3, 12, 2

    # Regenerate with same seed for both paths
    torch.manual_seed(seed)
    gen_a = torch.Generator().manual_seed(seed)
    gen_b = torch.Generator().manual_seed(seed)

    values_v = torch.randn(B, T, D, generator=gen_a, dtype=torch.float64, requires_grad=True)
    values_r = torch.randn(B, T, D, generator=gen_b, dtype=torch.float64, requires_grad=True)
    # Both should draw identical random values from same seed
    assert torch.equal(values_v.detach(), values_r.detach()), "seed mismatch"

    mask_g = torch.Generator().manual_seed(seed + 100)
    mask = _rand_mask(B, T, generator=mask_g)
    weight_g = torch.Generator().manual_seed(seed + 200)
    weight = torch.randn(B, T, D, generator=weight_g, dtype=torch.float64)

    out_v = masked_first_derivative(values_v, mask=mask, dt=0.04)
    (out_v * weight).sum().backward()

    out_r = _masked_first_derivative_reference(values_r, mask=mask, dt=0.04)
    (out_r * weight).sum().backward()

    assert values_v.grad is not None
    assert values_r.grad is not None
    assert torch.allclose(values_v.grad, values_r.grad, atol=1e-10, rtol=1e-10), (
        f"gradient parity fp64 failed at seed={seed}, "
        f"max diff={( values_v.grad - values_r.grad).abs().max().item():.3e}"
    )


def test_mfd_gradient_parity_no_valid(seed: int = 0) -> None:
    """Gradients are zero for fully-invalid rows (no valid neighbors to diff through)."""
    B, T, D = 2, 8, 2
    values = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(B, T, dtype=torch.bool)
    out = masked_first_derivative(values, mask=mask, dt=0.04)
    out.sum().backward()
    assert values.grad is not None
    assert torch.all(values.grad == 0.0), "gradients must be zero for all-invalid mask"


# ---------------------------------------------------------------------------
# _fill_stationary_heading equivalence helpers
# ---------------------------------------------------------------------------


def _check_fsh_equal(
    heading: torch.Tensor,
    speed: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
    *,
    label: str,
) -> None:
    """Assert equivalence between vectorized and reference _fill_stationary_heading.

    Args:
        heading: Heading tensor of shape ``(B, T)``.
        speed: Speed tensor of shape ``(B, T)``.
        mask: Boolean validity mask of shape ``(B, T)``.
        eps: Speed threshold below which steps are treated as stationary.
        label: Descriptive label included in assertion messages.
    """
    out_vec = _fill_stationary_heading(heading, speed, mask, eps)
    out_ref = _fill_stationary_heading_reference(heading, speed, mask, eps)
    if heading.dtype == torch.float64:
        assert torch.equal(out_vec, out_ref), f"{label}: fp64 torch.equal failed"
    else:
        if not torch.equal(out_vec, out_ref):
            assert torch.allclose(out_vec, out_ref, atol=1e-6, rtol=1e-6), (
                f"{label}: fp32 allclose(1e-6) failed after torch.equal failed"
            )


# ---------------------------------------------------------------------------
# _fill_stationary_heading: equivalence tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_random_mixed(seed: int, dtype: torch.dtype) -> None:
    """Random mix of stationary and moving masked points."""
    gen = torch.Generator().manual_seed(seed)
    B, T = 4, 20
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.rand(B, T, generator=gen, dtype=dtype) * 3.0  # mix of 0 and nonzero
    mask = _rand_mask(B, T, generator=gen, valid_prob=0.7)
    eps = 1e-6
    _check_fsh_equal(heading, speed, mask, eps, label=f"random_mixed seed={seed} {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_all_stationary(dtype: torch.dtype) -> None:
    """All masked points are stationary (speed=0), all should get 0.0."""
    B, T = 3, 15
    heading = torch.randn(B, T, dtype=dtype)
    speed = torch.zeros(B, T, dtype=dtype)
    mask = torch.ones(B, T, dtype=torch.bool)
    out_vec = _fill_stationary_heading(heading, speed, mask, eps=1e-6)
    out_ref = _fill_stationary_heading_reference(heading, speed, mask, eps=1e-6)
    assert torch.equal(out_vec, out_ref), f"all_stationary {dtype}: not equal"
    # All-stationary with no moving point: result is 0.0 wrapped (= 0.0)
    assert torch.all(out_vec == 0.0), f"all_stationary should yield 0.0 got {out_vec}"


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_no_stationary(dtype: torch.dtype) -> None:
    """All masked points are moving, headings should pass through unchanged (pre-wrap)."""
    gen = torch.Generator().manual_seed(2)
    B, T = 3, 12
    heading = torch.randn(B, T, generator=gen, dtype=dtype) * 0.5  # keep within [-pi, pi]
    speed = torch.full((B, T), 2.0, dtype=dtype)
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"no_stationary {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_trailing_stationary_run(dtype: torch.dtype) -> None:
    """Stationary points at the end of the sequence take the last moving heading."""
    gen = torch.Generator().manual_seed(4)
    B, T = 3, 16
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.zeros(B, T, dtype=dtype)
    speed[:, :10] = 2.0  # first 10 moving, last 6 stationary
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"trailing_stationary {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_leading_stationary_run(dtype: torch.dtype) -> None:
    """Stationary points at the start take the heading of the first moving point after them."""
    gen = torch.Generator().manual_seed(6)
    B, T = 3, 16
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.zeros(B, T, dtype=dtype)
    speed[:, 6:] = 2.0  # first 6 stationary, rest moving
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"leading_stationary {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_zero_moving_points_some_rows(dtype: torch.dtype) -> None:
    """Some batch rows have no moving points at all, those rows must be 0.0."""
    gen = torch.Generator().manual_seed(10)
    B, T = 4, 12
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.zeros(B, T, dtype=dtype)
    # Give rows 0 and 2 some moving points, leave rows 1 and 3 all-stationary
    speed[0, 3:7] = 2.0
    speed[2, 5:9] = 2.0
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"zero_moving_some_rows {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_masked_vs_unmasked_interplay(dtype: torch.dtype) -> None:
    """Unmasked points must not be touched regardless of their speed."""
    gen = torch.Generator().manual_seed(12)
    B, T = 4, 18
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.rand(B, T, generator=gen, dtype=dtype) * 3.0
    mask = _rand_mask(B, T, generator=gen, valid_prob=0.6)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"masked_unmasked_interplay {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_single_moving_point(dtype: torch.dtype) -> None:
    """Exactly one moving point per row, all stationary take that heading."""
    gen = torch.Generator().manual_seed(14)
    B, T = 3, 14
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.zeros(B, T, dtype=dtype)
    speed[:, 7] = 2.0  # single moving point at t=7
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"single_moving_point {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_alternating_moving_stationary(dtype: torch.dtype) -> None:
    """Alternating moving/stationary, each stationary takes the NEXT moving heading."""
    gen = torch.Generator().manual_seed(16)
    B, T = 3, 16
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.zeros(B, T, dtype=dtype)
    speed[:, 1::2] = 2.0  # odd positions are moving
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"alternating {dtype}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_eps_boundary(dtype: torch.dtype) -> None:
    """Speed exactly at eps is treated as stationary (not moving)."""
    B, T = 2, 8
    heading = torch.full((B, T), 1.0, dtype=dtype)
    eps = 1e-6
    speed = torch.full((B, T), float(eps), dtype=dtype)  # exactly eps, not > eps
    speed[:, 4] = 2.0  # one genuinely moving point
    mask = torch.ones(B, T, dtype=torch.bool)
    _check_fsh_equal(heading, speed, mask, eps=eps, label=f"eps_boundary {dtype}")


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fsh_random_partial_mask(seed: int, dtype: torch.dtype) -> None:
    """Randomized mask combined with random speed profile."""
    gen = torch.Generator().manual_seed(seed + 50)
    B, T = 5, 22
    heading = torch.randn(B, T, generator=gen, dtype=dtype)
    speed = torch.rand(B, T, generator=gen, dtype=dtype) * 4.0
    mask = _rand_mask(B, T, generator=gen, valid_prob=0.65)
    _check_fsh_equal(heading, speed, mask, eps=1e-6, label=f"random_partial_mask seed={seed} {dtype}")


# ---------------------------------------------------------------------------
# Micro-benchmark (CPU only, informational, not a formal assertion)
# ---------------------------------------------------------------------------


def _bench_mfd(B: int, T: int, D: int, n_repeats: int = 3) -> tuple[float, float]:
    """Return (vec_ms, ref_ms) mean wall times over n_repeats.

    Args:
        B: Batch size.
        T: Sequence length.
        D: Feature dimension.
        n_repeats: Number of timed repetitions.

    Returns:
        Tuple of ``(vectorized_ms, extrapolated_reference_ms)``.
    """
    values = torch.randn(B, T, D)
    mask = torch.rand(B, T) < 0.8

    # Warm-up
    for _ in range(2):
        masked_first_derivative(values, mask=mask, dt=0.04)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        masked_first_derivative(values, mask=mask, dt=0.04)
    vec_ms = (time.perf_counter() - t0) / n_repeats * 1000

    # Cap reference at a smaller shape to avoid multi-minute waits and extrapolate.
    B_ref = min(B, 8)
    values_ref = values[:B_ref]
    mask_ref = mask[:B_ref]
    for _ in range(2):
        _masked_first_derivative_reference(values_ref, mask=mask_ref, dt=0.04)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        _masked_first_derivative_reference(values_ref, mask=mask_ref, dt=0.04)
    ref_ms_partial = (time.perf_counter() - t0) / n_repeats * 1000
    ref_ms_extrap = ref_ms_partial * (B / B_ref)

    return vec_ms, ref_ms_extrap


def _bench_fsh(B: int, T: int, n_repeats: int = 3) -> tuple[float, float]:
    """Benchmark vectorized versus reference _fill_stationary_heading wall times.

    Args:
        B: Batch size.
        T: Sequence length.
        n_repeats: Number of timed repetitions.

    Returns:
        Tuple of ``(vectorized_ms, extrapolated_reference_ms)``.
    """
    heading = torch.randn(B, T)
    speed = torch.rand(B, T) * 3.0
    mask = torch.rand(B, T) < 0.8

    for _ in range(2):
        _fill_stationary_heading(heading, speed, mask, 1e-6)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        _fill_stationary_heading(heading, speed, mask, 1e-6)
    vec_ms = (time.perf_counter() - t0) / n_repeats * 1000

    B_ref = min(B, 8)
    h_ref, s_ref, m_ref = heading[:B_ref], speed[:B_ref], mask[:B_ref]
    for _ in range(2):
        _fill_stationary_heading_reference(h_ref, s_ref, m_ref, 1e-6)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        _fill_stationary_heading_reference(h_ref, s_ref, m_ref, 1e-6)
    ref_ms_partial = (time.perf_counter() - t0) / n_repeats * 1000
    ref_ms_extrap = ref_ms_partial * (B / B_ref)

    return vec_ms, ref_ms_extrap


def test_microbenchmark_report(capsys: pytest.CaptureFixture[str]) -> None:
    """Informational micro-benchmark at B=256, T=600. No pass/fail threshold."""
    B, T, D = 256, 600, 2

    mfd_vec, mfd_ref = _bench_mfd(B, T, D, n_repeats=3)
    fsh_vec, fsh_ref = _bench_fsh(B, T, n_repeats=3)

    with capsys.disabled():
        print(
            f"\n[microbenchmark] masked_first_derivative  B={B} T={T} D={D}: "
            f"vectorized={mfd_vec:.1f} ms  reference(extrapolated)={mfd_ref:.1f} ms  "
            f"speedup~{mfd_ref/max(mfd_vec,0.01):.0f}x"
        )
        print(
            f"[microbenchmark] _fill_stationary_heading B={B} T={T}:        "
            f"vectorized={fsh_vec:.1f} ms  reference(extrapolated)={fsh_ref:.1f} ms  "
            f"speedup~{fsh_ref/max(fsh_vec,0.01):.0f}x"
        )
