# TRAC: Eval-side capacity tests (LANDMINE B + cascade-eval-capacity-aware guard).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Eval-side capacity tests (LANDMINE B + cascade-eval-capacity-aware guard).

scripts/evaluate.py::_build_model delegates to the shared
trac.models.capacity.build_model_from_config, so eval and train build
at identical capacity. These tests prove (D1.4) the param counts match through
the satbudget path for the parametric AND cascade families, and (D1.5) that a
satbudget checkpoint round-trips into an eval-built model with no shape mismatch
(the exact failure LANDMINE B caused). Pure torch, NO dataset.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from trac.models.capacity import build_model_from_config
from trac.utils import param_count
from scripts.evaluate import _build_model


# Non-default budgets so a divergent default build would be caught (parity is
# otherwise vacuous). The patch target is the package module (A0), NOT
# scripts.train / scripts.evaluate.
FAKE_BUDGETS = {
    "per_method": {
        "cascade": {"hidden_dim": 48, "m3_hidden_dim": 64},
        "trajectron_pp": {"hidden_dim": 48, "latent_dim": 16},
        "mtrajrec": {"hidden_dim": 48},
        "transformer_interp": {"hidden_dim": 48},
    },
}


def _patch_budgets(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a test function with mocked non-default saturation budgets.

    Args:
        fn: Callable to decorate with patched saturation budgets.

    Returns:
        Wrapped callable executed under the mocked budget context.
    """
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Execute the wrapped callable with saturation budgets patched.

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


# trajectron_pp_strict (two knobs), mtrajrec_strict + transformer_interp (one
# knob), and a cascade build (module1_stage1) at a non-default cascade budget.
_PARITY_CASES = [
    "trajectron_pp_strict",
    "mtrajrec_strict",
    "transformer_interp",
    "module1_stage1",
]


@pytest.mark.parametrize("model_name", _PARITY_CASES)
@_patch_budgets
def test_eval_build_matches_capacity_build(model_name: str) -> None:
    """Verify eval model construction matches shared capacity-aware parameter counts."""
    cfg = {"model_name": model_name, "use_saturation_budget": True, "split": "val"}
    m_eval = _build_model(cfg)
    m_cap = build_model_from_config(cfg)
    assert param_count(m_eval) == param_count(m_cap), (
        f"{model_name}: eval._build_model must match capacity.build_model_from_config"
    )
    # Non-default guard: the satbudget capacity must differ from the default
    # build, otherwise the parity assertion above proves nothing.
    m_def = build_model_from_config({"model_name": model_name, "split": "val"})
    assert param_count(m_eval) != param_count(m_def), (
        f"{model_name}: satbudget did not change capacity vs default"
    )


# MANDATORY 3-family state-dict round-trip (D1.5). Each case patches only its own
# budget so the build is unambiguous.
_ROUNDTRIP_CASES = [
    ("transformer_interp", {"per_method": {"transformer_interp": {"hidden_dim": 48}}}),
    ("trajectron_pp_strict", {"per_method": {"trajectron_pp": {"hidden_dim": 48, "latent_dim": 16}}}),
    ("module12_stage2_spatiotemporal_distance", {"per_method": {"cascade": {"hidden_dim": 48, "m3_hidden_dim": 64}}}),
]


@pytest.mark.parametrize("model_name,budgets", _ROUNDTRIP_CASES)
def test_satbudget_state_dict_roundtrip(model_name: str, budgets: dict[str, Any]) -> None:
    """Verify a satbudget training checkpoint loads strictly into the eval-built model."""
    cfg = {"model_name": model_name, "use_saturation_budget": True, "split": "val"}
    with patch("trac.models.capacity._load_saturation_budgets", return_value=budgets):
        with patch("trac.models.capacity._saturation_budgets_cache", None):
            model_a = build_model_from_config(cfg)   # "train"-side build
            model_b = _build_model(cfg)              # eval-side build
    # The exact LANDMINE-B failure mode: a satbudget checkpoint must load into an
    # identically-shaped eval-built model with NO size/key mismatch (strict=True
    # raises on any mismatch).
    result = model_b.load_state_dict(model_a.state_dict())
    assert not result.missing_keys, f"{model_name}: missing keys {result.missing_keys}"
    assert not result.unexpected_keys, f"{model_name}: unexpected keys {result.unexpected_keys}"
