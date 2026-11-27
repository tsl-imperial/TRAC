# TRAC: Unit tests for capacity config.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import copy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from trac.baselines.registry import build_baseline
from trac.models.endpoint_residual_model import EndpointResidualModel, Module12Cascade
from trac.models.kinematic_regularizer import KinematicRegularizer, Module123Cascade
from trac.utils import param_count
from scripts.train import build_model_from_config


def _base_config(model_name: str) -> dict:
    """Build a minimal training config dictionary for the given model name.

    Args:
        model_name: Registry or cascade model identifier.

    Returns:
        Dictionary containing model_name and train split keys.
    """
    return {"model_name": model_name, "split": "train"}


def test_module1_default_exact() -> None:
    """Default module1_stage1 config matches a directly instantiated EndpointResidualModel."""
    m_config = build_model_from_config(_base_config("module1_stage1"))
    m_direct = EndpointResidualModel()
    assert param_count(m_config) == param_count(m_direct)


def test_trajectron_pp_strict_default_exact() -> None:
    """Default trajectron_pp_strict config matches direct baseline construction."""
    m_config = build_model_from_config(_base_config("trajectron_pp_strict"))
    m_direct = build_baseline("trajectron_pp_strict")
    assert param_count(m_config) == param_count(m_direct)


def test_trajectron_pp_native_default_exact() -> None:
    """Default trajectron_pp_native config matches direct baseline construction."""
    m_config = build_model_from_config(_base_config("trajectron_pp_native"))
    m_direct = build_baseline("trajectron_pp_native")
    assert param_count(m_config) == param_count(m_direct)


def test_mtrajrec_strict_default_exact() -> None:
    """Default mtrajrec_strict config matches direct baseline construction."""
    m_config = build_model_from_config(_base_config("mtrajrec_strict"))
    m_direct = build_baseline("mtrajrec_strict")
    assert param_count(m_config) == param_count(m_direct)


def test_mtrajrec_native_default_exact() -> None:
    """Default mtrajrec_native config matches direct baseline construction."""
    m_config = build_model_from_config(_base_config("mtrajrec_native"))
    m_direct = build_baseline("mtrajrec_native")
    assert param_count(m_config) == param_count(m_direct)


def test_module1_capacity_monotonic() -> None:
    """Increasing hidden_dim increases parameter count for module1_stage1."""
    cfg_small = {**_base_config("module1_stage1"), "model": {"hidden_dim": 16}}
    cfg_large = {**_base_config("module1_stage1"), "model": {"hidden_dim": 64}}
    assert param_count(build_model_from_config(cfg_small)) < param_count(build_model_from_config(cfg_large))


def test_mtrajrec_capacity_monotonic() -> None:
    """Increasing hidden_dim increases parameter count for mtrajrec_strict."""
    cfg_small = {**_base_config("mtrajrec_strict"), "model": {"hidden_dim": 24}}
    cfg_large = {**_base_config("mtrajrec_strict"), "model": {"hidden_dim": 96}}
    assert param_count(build_model_from_config(cfg_small)) < param_count(build_model_from_config(cfg_large))


def test_config_isolation_deepcopy() -> None:
    """Deep-copying a base config prevents nested model mutations from leaking back."""
    base = {"model_name": "module1_stage1", "split": "train"}
    cfg_copy = copy.deepcopy(base)
    cfg_copy["model"] = {"hidden_dim": 16}
    assert "model" not in base, "base config was mutated by nested injection"


def test_snapshot_param_counts() -> None:
    """Default parameter counts for core models stay within expected snapshot ranges."""
    # Snapshot regression — fail if defaults drift.
    m1 = param_count(EndpointResidualModel())
    tpp_strict = param_count(build_baseline("trajectron_pp_strict"))
    mtr_strict = param_count(build_baseline("mtrajrec_strict"))
    # Human-readable cross-checks from plan (exact values may differ slightly but should be in ballpark).
    assert 14_000 < m1 < 20_000, f"M1 param count {m1} out of expected ~16.9k range"
    assert 70_000 < tpp_strict < 90_000, f"T++strict param count {tpp_strict} out of expected ~79.2k range"
    assert 40_000 < mtr_strict < 55_000, f"MTrajRec strict param count {mtr_strict} out of expected ~46.9k range"


def test_transformer_interp_capacity_monotonic() -> None:
    """transformer_interp must forward hidden_dim through build_model_from_config."""
    cfg_small = {**_base_config("transformer_interp"), "model": {"hidden_dim": 24}}
    cfg_large = {**_base_config("transformer_interp"), "model": {"hidden_dim": 64}}
    assert param_count(build_model_from_config(cfg_small)) < param_count(build_model_from_config(cfg_large))


def test_kalman_exempt_no_capacity_kwargs() -> None:
    """kalman is exempt: build_model_from_config must construct it without hidden_dim."""
    m = build_model_from_config(_base_config("kalman"))
    assert m is not None
    assert param_count(m) == 0, "KalmanBaseline must have zero trainable parameters"


def test_transformer_interp_satbudget_forwards_hidden_dim() -> None:
    """transformer_interp must forward hidden_dim via the SATBUDGET path (not an explicit model: block)."""
    fake = {"per_method": {"transformer_interp": {"hidden_dim": 48}}}
    cfg = {**_base_config("transformer_interp"), "use_saturation_budget": True}
    with patch("trac.models.capacity._load_saturation_budgets", return_value=fake):
        with patch("trac.models.capacity._saturation_budgets_cache", None):
            m_sat = build_model_from_config(cfg)
    m_def = build_model_from_config(_base_config("transformer_interp"))
    m_direct = build_baseline("transformer_interp", hidden_dim=48)
    assert param_count(m_sat) != param_count(m_def), "satbudget hidden_dim=48 should change capacity"
    assert param_count(m_sat) == param_count(m_direct), "satbudget build must match a direct hidden_dim=48 build"
