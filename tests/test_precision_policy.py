# TRAC: CPU-only tests for the mixed-precision training policy.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""CPU-only tests for the mixed-precision training policy.

Tests run with PYTHONPATH=src:scripts so both ``import train`` and
``from trac...`` work directly. CUDA_VISIBLE_DEVICES="" keeps
all operations on CPU and the optional CUDA test skips automatically.
"""
from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn

# Ensure the scripts directory is on the path for ``import train``.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import train  # noqa: E402
from train import _apply_precision_policy, _configure_bf16_autocast  # noqa: E402

from trac.models.spatiotemporal_interaction import (  # noqa: E402
    InteractionGraphConfig,
    SpatioTemporalInteractionBlock,
)
from trac.models.endpoint_residual_model import (  # noqa: E402
    EndpointResidualModel,
    Module12Cascade,
)


# ---------------------------------------------------------------------------
# Helpers mirroring test_interaction_vectorized_equivalence.py patterns
# ---------------------------------------------------------------------------

def _build_block(
    mode: str,
    *,
    hidden: int,
    heads: int,
    kernel: int,
    dtype: torch.dtype,
) -> SpatioTemporalInteractionBlock:
    """Build a SpatioTemporalInteractionBlock configured for precision-policy tests.

    Args:
        mode: Interaction graph mode.
        hidden: Hidden feature dimension.
        heads: Number of GAT attention heads.
        kernel: Temporal convolution kernel size.
        dtype: Floating-point dtype for module weights.

    Returns:
        Configured ``SpatioTemporalInteractionBlock`` instance.
    """
    config = InteractionGraphConfig(
        graph_mode=mode,
        hidden_dim=hidden,
        gat_heads=heads,
        tcn_kernel_size=kernel,
        distance_threshold_m=6.0,
    )
    return SpatioTemporalInteractionBlock(config).to(dtype=dtype)


def _randomize(block: SpatioTemporalInteractionBlock, generator: torch.Generator) -> None:
    """Perturb every learnable parameter so zero-init weights cannot mask errors.

    Args:
        block: Interaction block whose parameters are randomised in place.
        generator: PyTorch RNG for reproducible parameter draws.
    """
    def fill(t: torch.Tensor) -> None:
        """Overwrite a parameter tensor with scaled Gaussian noise.

        Args:
            t: Parameter tensor modified in place.
        """
        t.copy_(0.4 * torch.randn(t.shape, generator=generator, dtype=t.dtype))

    with torch.no_grad():
        fill(block.input_proj.weight)
        fill(block.input_proj.bias)
        for gat in (block.gat1, block.gat2):
            fill(gat.proj.weight)
            fill(gat.proj.bias)
            fill(gat.skip.weight)
            fill(gat.skip.bias)
            fill(gat.src_score)
            fill(gat.dst_score)
        for tcn in (block.tcn1, block.tcn2):
            for module in tcn.net:
                if isinstance(module, nn.Conv1d):
                    fill(module.weight)
                    fill(module.bias)
        for module in block.readout:
            if isinstance(module, nn.Linear):
                fill(module.weight)
                fill(module.bias)


def _make_inputs(
    *,
    batch: int,
    context: int,
    steps: int,
    generator: torch.Generator,
    dtype: torch.dtype,
) -> dict:
    """Generate random-walk ego and context positions near the origin.

    Args:
        batch: Number of scenes in the batch.
        context: Number of context agents per scene.
        steps: Sequence length.
        generator: PyTorch RNG for reproducible trajectories.
        dtype: Floating-point dtype for coordinate tensors.

    Returns:
        Input dictionary suitable for ``SpatioTemporalInteractionBlock``.
    """
    def walk(*shape: int) -> torch.Tensor:
        """Sample a cumulative random walk tensor of the requested shape.

        Args:
            *shape: Tensor dimensions with time at axis ``-2``.

        Returns:
            Random walk coordinate tensor.
        """
        steps_dim = shape[-2]
        deltas = 0.5 * torch.randn(*shape, generator=generator, dtype=dtype)
        deltas[..., 0, :] = torch.randn(*shape[:-2], shape[-1], generator=generator, dtype=dtype)
        return torch.cumsum(deltas, dim=-2)

    ego = walk(batch, steps, 2)
    ego_mask = torch.ones(batch, steps, dtype=torch.bool)
    inputs: dict = {
        "ego_positions_xy": ego,
        "ego_mask": ego_mask,
        "ego_prior_xy": ego.clone(),
        "dt": 0.1,
    }
    if context > 0:
        ctx = walk(batch, context, steps, 2)
        ctx_mask = torch.ones(batch, context, steps, dtype=torch.bool)
        inputs.update(
            context_positions_xy=ctx,
            context_masks=ctx_mask,
            context_t_entry_ego_relative=torch.zeros(batch, context, dtype=dtype),
            context_prior_xy=ctx.clone(),
        )
    return inputs


# ---------------------------------------------------------------------------
# Fixture: save and restore TF32 backend flags around tests that write them
# ---------------------------------------------------------------------------

@pytest.fixture()
def saved_tf32_flags() -> Iterator[None]:
    """Save both TF32 flags before the test and restore them afterward."""
    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    yield
    torch.backends.cuda.matmul.allow_tf32 = orig_matmul
    torch.backends.cudnn.allow_tf32 = orig_cudnn


# ---------------------------------------------------------------------------
# Test 1: fresh block has bf16_autocast False
# ---------------------------------------------------------------------------

def test_fresh_block_bf16_autocast_is_false() -> None:
    """Verify a newly constructed SpatioTemporalInteractionBlock defaults bf16_autocast to False."""
    block = SpatioTemporalInteractionBlock()
    assert block.bf16_autocast is False


# ---------------------------------------------------------------------------
# Test 2: unknown precision raises ValueError
# ---------------------------------------------------------------------------

def test_apply_precision_policy_unknown_raises() -> None:
    """Verify _apply_precision_policy raises ValueError for unrecognised precision strings."""
    with pytest.raises(ValueError, match="nonsense"):
        _apply_precision_policy("nonsense", torch.device("cuda"))


# ---------------------------------------------------------------------------
# Test 3: tf32 sets both backend flags (fixture restores them)
# ---------------------------------------------------------------------------

def test_apply_precision_policy_tf32_sets_flags(saved_tf32_flags: None) -> None:
    """Verify _apply_precision_policy('tf32', cuda) enables both matmul and cuDNN TF32 flags."""
    # Pre-condition: set both to False so we can observe the change.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    _apply_precision_policy("tf32", torch.device("cuda"))

    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cudnn.allow_tf32 is True


# ---------------------------------------------------------------------------
# Test 4: fp32 leaves backend flags unchanged
# ---------------------------------------------------------------------------

def test_apply_precision_policy_fp32_leaves_flags_unchanged(saved_tf32_flags: None) -> None:
    """Verify _apply_precision_policy('fp32', cuda) leaves existing TF32 flags untouched."""
    # Record current values before calling.
    before_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    before_cudnn = bool(torch.backends.cudnn.allow_tf32)

    _apply_precision_policy("fp32", torch.device("cuda"))

    assert bool(torch.backends.cuda.matmul.allow_tf32) == before_matmul
    assert bool(torch.backends.cudnn.allow_tf32) == before_cudnn


def test_default_precision_constant_is_bf16() -> None:
    """The config-absent default is bf16 so tf32 flags plus scoped module2 autocast apply."""
    assert train._DEFAULT_PRECISION == "bf16"


def test_precision_less_config_resolves_to_module2_bf16_autocast() -> None:
    """End-to-end default resolution. A config without a precision key must drive
    _configure_bf16_autocast (via the exact call-site expression) to flip module2's
    bf16_autocast flag, catching any site that reverts to a hardcoded fp32 fallback."""
    cascade = Module12Cascade(
        EndpointResidualModel(hidden_dim=8),
        SpatioTemporalInteractionBlock(),
    )
    config: dict = {}
    resolved = str(config.get("precision", train._DEFAULT_PRECISION))
    result = _configure_bf16_autocast(cascade, resolved)
    assert result is True
    assert cascade.module2.bf16_autocast is True


def test_apply_precision_policy_tf32_cpu_device_leaves_flags_unchanged(saved_tf32_flags: None) -> None:
    """A CPU device must not enable TF32 flags even when precision is tf32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    _apply_precision_policy("tf32", torch.device("cpu"))

    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False


# ---------------------------------------------------------------------------
# Test 5: CPU forward with bf16_autocast=True is bit-identical to bf16_autocast=False
# ---------------------------------------------------------------------------

def test_cpu_forward_bf16_gate_is_identity() -> None:
    """On CPU the is_cuda gate is False, so bf16_autocast=True must be bit-identical
    to bf16_autocast=False."""
    generator = torch.Generator().manual_seed(0)
    block = _build_block(
        "spatiotemporal_distance", hidden=8, heads=2, kernel=3, dtype=torch.float32
    )
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=3, steps=6, generator=generator, dtype=torch.float32)

    kwargs = {k: v for k, v in inputs.items() if k != "dt"}

    block.bf16_autocast = False
    out_fp32 = block(graph_mode="spatiotemporal_distance", dt=inputs["dt"], **kwargs)

    block.bf16_autocast = True
    out_gated = block(graph_mode="spatiotemporal_distance", dt=inputs["dt"], **kwargs)

    assert torch.equal(
        out_fp32["ego_interaction_residual_xy"],
        out_gated["ego_interaction_residual_xy"],
    ), "CPU bf16_autocast=True must be bit-identical to False (is_cuda gate prevents autocast)"


# ---------------------------------------------------------------------------
# Test 6: _configure_bf16_autocast returns True for cascade, False for bare model
# ---------------------------------------------------------------------------

def test_configure_bf16_autocast_cascade_returns_true() -> None:
    """Verify _configure_bf16_autocast enables module2.bf16_autocast on a cascade model."""
    cascade = Module12Cascade(
        EndpointResidualModel(hidden_dim=8),
        SpatioTemporalInteractionBlock(),
    )
    result = _configure_bf16_autocast(cascade, "bf16")
    assert result is True
    assert cascade.module2.bf16_autocast is True


def test_configure_bf16_autocast_no_module2_returns_false() -> None:
    """A model without a SpatioTemporalInteractionBlock module2 must return False."""
    model = EndpointResidualModel(hidden_dim=8)
    result = _configure_bf16_autocast(model, "bf16")
    assert result is False


def test_configure_bf16_autocast_fp32_precision_does_not_set_flag() -> None:
    """With precision="fp32" the flag must remain False."""
    cascade = Module12Cascade(
        EndpointResidualModel(hidden_dim=8),
        SpatioTemporalInteractionBlock(),
    )
    result = _configure_bf16_autocast(cascade, "fp32")
    assert result is False
    assert cascade.module2.bf16_autocast is False


# ---------------------------------------------------------------------------
# Test 7: block output dtype is fp32 on CPU regardless of bf16_autocast flag
# ---------------------------------------------------------------------------

def test_block_output_is_fp32_on_cpu() -> None:
    """Verify CPU forward always returns float32 residuals regardless of bf16_autocast."""
    generator = torch.Generator().manual_seed(1)
    block = _build_block(
        "spatiotemporal_distance", hidden=8, heads=2, kernel=3, dtype=torch.float32
    )
    _randomize(block, generator)
    inputs = _make_inputs(batch=1, context=2, steps=5, generator=generator, dtype=torch.float32)
    kwargs = {k: v for k, v in inputs.items() if k != "dt"}

    for flag in (False, True):
        block.bf16_autocast = flag
        out = block(graph_mode="spatiotemporal_distance", dt=inputs["dt"], **kwargs)
        residual = out["ego_interaction_residual_xy"]
        assert residual.dtype == torch.float32, (
            f"Expected fp32 output with bf16_autocast={flag}, got {residual.dtype}"
        )


# ---------------------------------------------------------------------------
# Test 8: optional CUDA test (skips when CUDA is unavailable / CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_bf16_path_produces_fp32_finite_output() -> None:
    """On CUDA the bf16 path must return fp32 dtype with finite values."""
    generator = torch.Generator().manual_seed(42)
    block = _build_block(
        "spatiotemporal_distance", hidden=16, heads=2, kernel=3, dtype=torch.float32
    ).cuda()
    _randomize(block, generator)
    inputs = _make_inputs(batch=2, context=3, steps=8, generator=generator, dtype=torch.float32)
    kwargs = {k: v.cuda() if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items() if k != "dt"}

    block.bf16_autocast = True
    out = block(graph_mode="spatiotemporal_distance", dt=inputs["dt"], **kwargs)
    residual = out["ego_interaction_residual_xy"]

    assert residual.dtype == torch.float32, f"Expected fp32 output, got {residual.dtype}"
    assert torch.isfinite(residual).all(), "bf16 path produced non-finite values"
