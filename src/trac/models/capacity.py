# TRAC: Single source of truth for capacity resolution and model construction.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Single source of truth for capacity resolution and model construction.

This module is the ONE importable place that resolves a config's effective
capacity (``use_saturation_budget`` -> per-method budget, or an explicit
``model:`` block) and builds the corresponding model. ``scripts/train.py``,
``scripts/evaluate.py``, the capacity sweep harness, and the smoke scripts all
import from here so train and eval can never build at divergent capacities.

It lives in the package (not ``scripts/train.py``) so importing the resolver
does NOT drag in ``train.py``'s import-time ``torch_mp.set_sharing_strategy``
side effect or its heavy training-only imports. The module is deliberately
side-effect-free and import-cheap: ``build_baseline`` and the cascade model
classes are imported lazily inside ``build_model_from_config``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from trac.utils import load_yaml


_DETERMINISTIC_BASELINES = {"prior_only", "minimum_jerk", "kalman"}
_TRAINED_BASELINES = {
    "residual_mlp",
    "trajectron_pp_strict", "trajectron_pp_native",
    "mtrajrec_strict", "mtrajrec_native",
    "transformer_interp",
}
_BASELINE_NAMES = _DETERMINISTIC_BASELINES | _TRAINED_BASELINES

# Tuning constants that deterministic baselines read from the config model: block.
# These are forwarded to the constructor even though the baselines are
# capacity-exempt (they take no hidden_dim/latent_dim). prior_only takes none.
_DETERMINISTIC_TUNING_KEYS: dict[str, tuple[str, ...]] = {
    "minimum_jerk": ("tracking_weight",),
    "kalman": ("Q_scale_vehicle", "R_endpoint", "P_init_scale", "dt"),
}


def _is_stage2_name(model_name: str) -> bool:
    """Return whether ``model_name`` refers to a Stage 2 cascade variant.

    Args:
        model_name: Configured model identifier.

    Returns:
        True when ``model_name`` is ``module12_stage2`` or has that prefix.
    """
    return model_name == "module12_stage2" or model_name.startswith("module12_stage2_")


def _stage2_graph_config(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve the Module 2 interaction graph configuration dictionary.

    Args:
        config: Experiment configuration mapping.

    Returns:
        Normalized graph configuration kwargs with ``graph_mode`` populated
        when implied by ``graph.type`` or a Stage 2 model name suffix.
    """
    graph_cfg = dict(config.get("graph") or {})
    if graph_cfg.get("type") and "graph_mode" not in graph_cfg:
        graph_cfg["graph_mode"] = graph_cfg.pop("type")
    model_name = str(config.get("model_name", ""))
    suffix_defaults = {
        "module12_stage2_geometric": "geometric_static",
        "module12_stage2_ttc": "spatiotemporal_ttc",
        "module12_stage2_dist": "spatiotemporal_distance",
        "module12_stage2_spatiotemporal_distance": "spatiotemporal_distance",
        "module12_stage2_spatiotemporal_ttc": "spatiotemporal_ttc",
    }
    if model_name in suffix_defaults and "graph_mode" not in graph_cfg:
        graph_cfg["graph_mode"] = suffix_defaults[model_name]
    if model_name == "module12_stage2" and not config.get("graph"):
        warnings.warn(
            "bare module12_stage2 model_name without a graph block defaults to spatiotemporal_distance; "
            "please use one of module12_stage2_geometric / module12_stage2_ttc / module12_stage2_dist",
            DeprecationWarning,
            stacklevel=2,
        )
        graph_cfg.setdefault("graph_mode", "spatiotemporal_distance")
    return graph_cfg


_SATURATION_BUDGETS_PATH = Path("configs/calibration/saturation_budgets.yaml")
_saturation_budgets_cache: dict | None = None


def _load_saturation_budgets() -> dict:
    """Load and cache the per-method saturation budget table from disk.

    Returns:
        Parsed YAML dictionary of saturation budgets, or an empty dict if the
        calibration file does not exist.
    """
    global _saturation_budgets_cache
    if _saturation_budgets_cache is not None:
        return _saturation_budgets_cache
    if _SATURATION_BUDGETS_PATH.exists():
        _saturation_budgets_cache = load_yaml(_SATURATION_BUDGETS_PATH) or {}
    else:
        _saturation_budgets_cache = {}
    return _saturation_budgets_cache


def _model_name_to_budget_key(model_name: str) -> str | None:
    """Map a concrete model name to its saturation-budget family key.

    Args:
        model_name: Configured model identifier.

    Returns:
        Budget key (``cascade``, ``trajectron_pp``, ``mtrajrec``, or
        ``transformer_interp``), or None if the model is capacity-exempt.
    """
    if model_name in {"module1_stage1"} or _is_stage2_name(model_name) or model_name in {
        "module123_stage3", "module123_stage3_projected",
        "full_cascade_finetune", "full_cascade_finetune_projected",
    }:
        return "cascade"
    if model_name.startswith("trajectron_pp_"):
        return "trajectron_pp"
    if model_name.startswith("mtrajrec_"):
        return "mtrajrec"
    if model_name == "transformer_interp":
        return "transformer_interp"
    return None


def _resolve_capacity_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the effective capacity kwargs for build_model_from_config.

    Precedence (highest to lowest):
      1. Explicit 'model:' block in the experiment YAML
      2. Per-method saturation budget from saturation_budgets.yaml
         (only when use_saturation_budget: true and the model_name maps to a method)
      3. Built-in defaults (empty dict — callers use their own defaults)

    Args:
        config: Experiment configuration mapping.

    Returns:
        Dictionary of resolved capacity keyword arguments (with null entries filtered out).
    """
    # (1) explicit model block wins
    explicit = dict(config.get("model") or {})
    if explicit:
        return explicit

    # (2) per-method saturation budget
    if config.get("use_saturation_budget"):
        model_name = config.get("model_name", "")
        budgets = _load_saturation_budgets()
        method_key = _model_name_to_budget_key(model_name)
        if method_key and method_key in budgets.get("per_method", {}):
            # LANDMINE-A null-guard (layer 1): drop unfilled (null) knobs so a
            # fully-null block resolves to {} (default capacity) and a partially
            # filled block forwards only the filled knobs. Never forward None.
            return {k: v for k, v in budgets["per_method"][method_key].items() if v is not None}

    # (3) defaults
    return {}


def build_model_from_config(config: dict[str, Any]) -> Any:
    """Instantiate a baseline or TRAC cascade model from an experiment config.

    Args:
        config: Experiment configuration mapping containing ``model_name`` and
            optional ``model``, ``graph``, and ``use_saturation_budget`` entries.

    Returns:
        Constructed model or baseline instance matching ``config["model_name"]``.
    """
    model_name = config["model_name"]
    cap_cfg = _resolve_capacity_config(config)

    if model_name in _BASELINE_NAMES:
        from trac.baselines import build_baseline

        # Capacity-exempt baselines get no hidden_dim/latent_dim, but the
        # deterministic ones still read their own tuning constants from the
        # model: block (kalman EKF/RTS noise, min-jerk tracking weight).
        # prior_only/residual_mlp take none.
        _EXEMPT = {"prior_only", "minimum_jerk", "residual_mlp", "kalman"}
        if model_name in _EXEMPT:
            model_block = config.get("model") or {}
            det_keys = _DETERMINISTIC_TUNING_KEYS.get(model_name, ())
            det_kwargs = {k: model_block[k] for k in det_keys if k in model_block}
            return build_baseline(model_name, **det_kwargs)
        # Budget-matched baselines: forward hidden_dim / latent_dim selectively.
        # LANDMINE-A null-guard (layer 2): guard the construction site against a
        # None value reaching the constructor (covers the explicit model: block
        # path, which bypasses the layer-1 resolver filter). None is never a
        # legitimate capacity value.
        kwargs: dict[str, Any] = {}
        if cap_cfg.get("hidden_dim") is not None:
            kwargs["hidden_dim"] = cap_cfg["hidden_dim"]
        if cap_cfg.get("latent_dim") is not None and model_name.startswith("trajectron_pp_"):
            kwargs["latent_dim"] = cap_cfg["latent_dim"]
        return build_baseline(model_name, **kwargs)

    if model_name == "module1_stage1":
        from trac.models.endpoint_residual_model import EndpointResidualModel

        return EndpointResidualModel(hidden_dim=cap_cfg.get("hidden_dim", 32))

    if _is_stage2_name(model_name):
        from trac.models.endpoint_residual_model import Module12Cascade

        # Module 2 (GNN) width knob, settable independently of Module 1's hidden_dim.
        # LANDMINE-A null-guard (layer 2): only inject hidden_dim when the resolved
        # cap_cfg carries a non-None m2_hidden_dim. When it is absent/None the graph
        # config dict stays byte-identical to today, so InteractionGraphConfig keeps
        # its own hidden_dim default (32) and the built M2 is unchanged.
        graph_config = _stage2_graph_config(config)
        m2_hidden_dim = cap_cfg.get("m2_hidden_dim")
        if m2_hidden_dim is not None:
            graph_config["hidden_dim"] = m2_hidden_dim
        return Module12Cascade(
            hidden_dim=cap_cfg.get("hidden_dim", 32),
            graph_config=graph_config,
        )

    if model_name in {"module123_stage3", "module123_stage3_projected",
                      "full_cascade_finetune", "full_cascade_finetune_projected"}:
        from trac.models.endpoint_residual_model import Module12Cascade
        from trac.models.kinematic_regularizer import Module123Cascade

        # Module 2 (GNN) graph family AND width knob for the stage3 cascade. Before this
        # the stage3 build NEVER read config["graph"], so M2 was forced to the default
        # graph_mode (spatiotemporal_distance) regardless of the selected interaction
        # graph. Now we honour the configured graph the SAME way the stage2 build does,
        # so a geometric_static / spatiotemporal_ttc winner threads through stage3 too.
        #
        # LANDMINE-A null-guard intent preserved: when there is NO real graph block AND
        # no m2_hidden_dim, we must build Module12Cascade with NO graph_config (exactly
        # the legacy else-branch) so the default stage3 build stays byte-identical and
        # its locked param count (60168) does not drift. _stage2_graph_config returns an
        # empty dict for module123_stage3 with no graph block, which is falsy, so the
        # graph_config-carrying path only fires when a real graph block was configured
        # OR a non-None m2_hidden_dim widens Module 2.
        graph_config = _stage2_graph_config(config)
        m2_hidden_dim = cap_cfg.get("m2_hidden_dim")
        if m2_hidden_dim is not None:
            graph_config["hidden_dim"] = m2_hidden_dim
        if graph_config:
            module12 = Module12Cascade(
                hidden_dim=cap_cfg.get("hidden_dim", 32),
                graph_config=graph_config,
            )
        else:
            module12 = Module12Cascade(hidden_dim=cap_cfg.get("hidden_dim", 32))
        return Module123Cascade(
            module12.module1, module12.module2,
            m3_hidden_dim=cap_cfg.get("m3_hidden_dim", 64),
        )

    raise KeyError(f"Unsupported model_name: {model_name}")
