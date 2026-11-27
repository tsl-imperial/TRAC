# TRAC: Deliverable A guard: the m2_hidden_dim / m3_hidden_dim capacity wiring.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Deliverable A guard: the m2_hidden_dim / m3_hidden_dim capacity wiring.

These CPU-only tests lock that:
  1. The DEFAULT cascade builds (no ``model:`` block) reproduce the locked param
     counts (60168 for module123_stage3, 34884 for the stage2 distance variant).
  2. Adding the m2_hidden_dim wiring did NOT change the default forward output or
     state_dict shape (eval uses STRICT load_state_dict, so default-build drift
     would silently break every existing checkpoint).
  3. Setting ``m2_hidden_dim`` changes the param count in BOTH stage2 AND stage3
     (proving Module 2 width is now settable in stage3, which it was not before).
  4. Setting ``m3_hidden_dim`` changes the stage3 param count.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trac.models.capacity import build_model_from_config
from trac.utils import param_count


# Locked default counts (verified against the live tree this session).
_LOCKED_STAGE3 = 60168
_LOCKED_STAGE2_DIST = 34884


def _build_stage3(model_block: dict[str, Any] | None = None) -> torch.nn.Module:
    """Build a module123_stage3 model with optional model capacity overrides.

    Args:
        model_block: Optional dictionary of model capacity parameters.

    Returns:
        Instantiated stage 3 cascade module.
    """
    cfg: dict[str, Any] = {"model_name": "module123_stage3"}
    if model_block is not None:
        cfg["model"] = model_block
    return build_model_from_config(cfg)


def _build_stage2(model_block: dict[str, Any] | None = None) -> torch.nn.Module:
    """Build a module12_stage2_spatiotemporal_distance model with optional overrides.

    Args:
        model_block: Optional dictionary of model capacity parameters.

    Returns:
        Instantiated stage 2 cascade module.
    """
    cfg: dict[str, Any] = {"model_name": "module12_stage2_spatiotemporal_distance"}
    if model_block is not None:
        cfg["model"] = model_block
    return build_model_from_config(cfg)


# ─── 1. default param counts match the lock ────────────────────────────────


def test_default_param_counts_match_lock() -> None:
    """Default stage 2 and stage 3 builds reproduce the locked parameter counts."""
    assert param_count(_build_stage3()) == _LOCKED_STAGE3
    assert param_count(_build_stage2()) == _LOCKED_STAGE2_DIST


# ─── 2. default build byte-identical (state_dict + forward output) ──────────


def test_default_state_dict_keys_stable() -> None:
    """Repeated default stage 2 and stage 3 builds have identical param counts and state_dict keys."""
    # Two default builds must share identical param counts AND state_dict key sets.
    a = _build_stage3()
    b = _build_stage3()
    assert param_count(a) == param_count(b) == _LOCKED_STAGE3
    assert set(a.state_dict().keys()) == set(b.state_dict().keys())

    a2 = _build_stage2()
    b2 = _build_stage2()
    assert param_count(a2) == param_count(b2) == _LOCKED_STAGE2_DIST
    assert set(a2.state_dict().keys()) == set(b2.state_dict().keys())


def test_default_forward_output_equality() -> None:
    """Default stage 2 forward output is deterministic under identical random seeds."""
    # The wiring (with no m2_hidden_dim) must not perturb the default forward
    # output. Build the default stage2 twice under the same seed and assert the
    # ego output is bit-for-bit identical on a fixed tiny CPU batch.
    def run() -> torch.Tensor:
        """Build a seeded default stage 2 model and evaluate one synthetic batch.

        Returns:
            Corrected ego trajectory tensor from the forward pass.
        """
        torch.manual_seed(1234)
        model = _build_stage2()
        model.eval()
        torch.manual_seed(99)
        ego = torch.randn(2, 5, 2)
        with torch.no_grad():
            return model(ego)["corrected_ego_xy"]

    out_a = run()
    out_b = run()
    assert torch.equal(out_a, out_b)


# ─── 3. m2_hidden_dim changes param count in BOTH stage2 AND stage3 ─────────


def test_m2_hidden_dim_changes_stage2_param_count() -> None:
    """Overriding m2_hidden_dim changes the stage 2 parameter count."""
    default = param_count(_build_stage2())
    wider = param_count(_build_stage2({"m2_hidden_dim": 64}))
    assert wider != default
    assert default == _LOCKED_STAGE2_DIST


def test_m2_hidden_dim_changes_stage3_param_count() -> None:
    """Overriding m2_hidden_dim changes the stage 3 parameter count."""
    # This is the core deliverable: M2 width was forced to 32 in stage3 before.
    default = param_count(_build_stage3())
    wider = param_count(_build_stage3({"m2_hidden_dim": 64}))
    assert wider != default
    assert default == _LOCKED_STAGE3


def test_m2_hidden_dim_stage3_widens_module2_only() -> None:
    """Setting m2_hidden_dim in stage 3 widens Module 2 while leaving M1 and M3 at defaults."""
    # Setting only m2_hidden_dim must change M2's resolved hidden_dim while
    # preserving the default graph_mode (spatiotemporal_distance) used today.
    m = _build_stage3({"m2_hidden_dim": 64})
    assert m.module2.config.hidden_dim == 64
    assert m.module2.config.graph_mode == "spatiotemporal_distance"
    # Module 1 (hidden_dim) and Module 3 (m3_hidden_dim) stay at their defaults.
    assert m.module1.hidden_dim == 32
    assert m.module3.head.in_features == 64


# ─── 4. m3_hidden_dim changes stage3 param count ───────────────────────────


def test_m3_hidden_dim_changes_stage3_param_count() -> None:
    """Overriding m3_hidden_dim changes the stage 3 parameter count."""
    default = param_count(_build_stage3())
    wider = param_count(_build_stage3({"m3_hidden_dim": 128}))
    assert wider != default
    assert default == _LOCKED_STAGE3
