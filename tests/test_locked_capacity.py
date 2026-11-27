# TRAC: Unit tests for locked capacity.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from trac.utils import param_count
from scripts.train import build_model_from_config, _resolve_capacity_config, _model_name_to_budget_key


FAKE_BUDGETS = {
    "per_method": {
        "cascade": {"hidden_dim": 48, "m3_hidden_dim": 64},
        "trajectron_pp": {"hidden_dim": 48, "latent_dim": 16},
        "mtrajrec": {"hidden_dim": 48},
        "transformer_interp": {"hidden_dim": 48},
    },
    "common_budget_B": {"value": 54000, "anchor_method": "trajectron_pp"},
}


# NOTE: after A0 the resolver + cache live in trac.models.capacity, so
# the patch targets must point there (a re-export in scripts.train does NOT give
# patch() a live binding to the moved function object).
def _patch_budgets(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a test function with mocked non-default saturation budgets.

    Args:
        fn: Callable to decorate with mocked saturation budgets.

    Returns:
        Wrapped callable executed under patched saturation budgets.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped callable with mocked saturation budgets.

        Args:
            *args: Positional arguments forwarded to the wrapped callable.
            **kwargs: Keyword arguments forwarded to the wrapped callable.

        Returns:
            Return value produced by the wrapped callable.
        """
        with patch("trac.models.capacity._load_saturation_budgets", return_value=FAKE_BUDGETS):
            with patch("trac.models.capacity._saturation_budgets_cache", None):
                return fn(*args, **kwargs)

    return wrapper


def test_explicit_model_block_wins() -> None:
    """Verify an explicit model block takes precedence over saturation budget settings."""
    cfg = {"model_name": "module1_stage1", "model": {"hidden_dim": 16}, "use_saturation_budget": True}
    cap = _resolve_capacity_config(cfg)
    assert cap == {"hidden_dim": 16}, "explicit model block must win over saturation budget"


@_patch_budgets
def test_saturation_budget_applied_when_flagged() -> None:
    """Verify use_saturation_budget applies the mocked per-method hidden dimension."""
    cfg = {"model_name": "module1_stage1", "use_saturation_budget": True}
    with patch("trac.models.capacity._load_saturation_budgets", return_value=FAKE_BUDGETS):
        cap = _resolve_capacity_config(cfg)
    assert cap.get("hidden_dim") == 48, "saturation budget should set hidden_dim=48"


def test_default_when_no_flag() -> None:
    """Verify configs without model block or saturation flag resolve to empty overrides."""
    cfg = {"model_name": "module1_stage1"}
    cap = _resolve_capacity_config(cfg)
    assert cap == {}, "no model block and no use_saturation_budget should return empty dict"


def test_exempt_baselines_unaffected() -> None:
    """Verify capacity-exempt baseline models build cleanly with default configs."""
    for name in ("prior_only", "minimum_jerk", "residual_mlp", "kalman"):
        m = build_model_from_config({"model_name": name})
        assert m is not None


@_patch_budgets
def test_b_clamp_explicit_block_overrides_per_method() -> None:
    """Verify explicit common-budget model knobs override per-method saturation budgets."""
    # B-clamp variant uses an explicit model block equal to common_budget_B.
    b_val = 54000
    # For T++ the grid point nearest B is (48, 16) = 47.2k. Use explicit block.
    cfg = {"model_name": "trajectron_pp_strict", "model": {"hidden_dim": 48, "latent_dim": 16},
           "use_saturation_budget": True}
    with patch("trac.models.capacity._load_saturation_budgets", return_value=FAKE_BUDGETS):
        cap = _resolve_capacity_config(cfg)
    assert cap == {"hidden_dim": 48, "latent_dim": 16}


# ─── transformer_interp wiring (D1.1) ──────────────────────────────────────


def test_transformer_interp_budget_key() -> None:
    """Verify transformer_interp maps to its own saturation budget key."""
    assert _model_name_to_budget_key("transformer_interp") == "transformer_interp"


@_patch_budgets
def test_transformer_interp_satbudget_resolves_hidden_dim() -> None:
    """Verify transformer_interp resolves hidden_dim from the saturation budget table."""
    cap = _resolve_capacity_config({"model_name": "transformer_interp", "use_saturation_budget": True})
    assert cap == {"hidden_dim": 48}, cap


# ─── LANDMINE-A null-guard, BOTH layers (D1.3) ─────────────────────────────

_NULL_BUDGETS = {
    "per_method": {
        "transformer_interp": {"hidden_dim": None},
        "mtrajrec": {"hidden_dim": None},
        "trajectron_pp": {"hidden_dim": 48, "latent_dim": None},
    },
}


def _patch_null_budgets(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a test function with saturation budgets containing None placeholder knobs.

    Args:
        fn: Callable to decorate with mocked null-entry saturation budgets.

    Returns:
        Wrapped callable executed under the null-budget patch context.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped callable with null-entry saturation budgets patched.

        Args:
            *args: Positional arguments forwarded to the wrapped callable.
            **kwargs: Keyword arguments forwarded to the wrapped callable.

        Returns:
            Return value produced by the wrapped callable.
        """
        with patch("trac.models.capacity._load_saturation_budgets", return_value=_NULL_BUDGETS):
            with patch("trac.models.capacity._saturation_budgets_cache", None):
                return fn(*args, **kwargs)

    return wrapper


@_patch_null_budgets
def test_null_guard_layer1_resolver_drops_none() -> None:
    """Verify layer-1 capacity resolution strips None entries while keeping populated knobs."""
    # A fully-null block resolves to {} (default capacity); a partially-filled
    # block forwards only the non-null knobs.
    assert _resolve_capacity_config({"model_name": "transformer_interp", "use_saturation_budget": True}) == {}
    assert _resolve_capacity_config({"model_name": "mtrajrec_strict", "use_saturation_budget": True}) == {}
    assert _resolve_capacity_config({"model_name": "trajectron_pp_strict", "use_saturation_budget": True}) == {"hidden_dim": 48}


@_patch_null_budgets
def test_null_guard_layer1_builds_default_no_crash() -> None:
    """Verify null saturation budgets build default-capacity models without raising TypeError."""
    # Regression guard for the confirmed mtrajrec_strict hidden_dim=None TypeError
    # crash: a fully-null budget must build the DEFAULT model, not pass None.
    m_sat = build_model_from_config({"model_name": "mtrajrec_strict", "use_saturation_budget": True})
    m_def = build_model_from_config({"model_name": "mtrajrec_strict"})
    assert param_count(m_sat) == param_count(m_def)
    # A partially-filled trajectron_pp keeps hidden_dim=48 and drops the null latent_dim.
    m_tpp = build_model_from_config({"model_name": "trajectron_pp_strict", "use_saturation_budget": True})
    assert param_count(m_tpp) > 0


def test_null_guard_layer2_explicit_none_block_no_crash() -> None:
    """Verify explicit model blocks containing None values fall back cleanly to defaults."""
    # An explicit model: block bypasses the layer-1 resolver filter, so the
    # forward-site guard (layer 2) must prevent None reaching the constructor.
    m = build_model_from_config({"model_name": "mtrajrec_strict", "model": {"hidden_dim": None}})
    m_def = build_model_from_config({"model_name": "mtrajrec_strict"})
    assert param_count(m) == param_count(m_def)
