# TRAC: Module for evaluate (scripts/evaluate.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as torch_mp
from tqdm.auto import tqdm

from trac.reporting import ResultsRecord
from trac.utils import assign_device, dump_json, load_yaml

# Avoid "Too many open files" when DataLoader workers + persistent_workers +
# h5py handles share tensors via the default file_descriptor strategy.
try:
    torch_mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


# Models that carry no learned weights and therefore legitimately evaluate without a
# checkpoint: a pure route-prior readout, a solved quadratic, and a filter. Everything
# else is learned and must load a checkpoint (see the guard in run_evaluation).
CHECKPOINT_FREE_MODELS = frozenset({"prior_only", "minimum_jerk", "kalman"})


def _is_stage2_name(model_name: str) -> bool:
    """Return whether ``model_name`` identifies a Stage-2 interaction model.

    Args:
        model_name: Experiment model name string.

    Returns:
        True if ``model_name`` is ``"module12_stage2"`` or starts with ``"module12_stage2_"``.
    """
    return model_name == "module12_stage2" or model_name.startswith("module12_stage2_")


def _projection_enabled(config: dict[str, Any], model_name: str) -> bool:
    """Determine whether inference-time feasibility projection is enabled.

    Args:
        config: Evaluation configuration dictionary.
        model_name: Model name string (checked for ``"_projected"`` consistency).

    Returns:
        True if projection is enabled via config or model name.
    """
    projection_cfg = config.get("projection") or {}
    nested_enabled = bool(projection_cfg.get("enabled", False)) if isinstance(projection_cfg, dict) else False
    top_level_enabled = bool(config.get("use_projection", False))
    # "_projected" and the cold variant "_projected_cold" both name a projected run.
    name_enabled = "_projected" in str(model_name)
    if name_enabled and not (nested_enabled or top_level_enabled):
        raise ValueError(f"Projected model_name {model_name!r} requires projection.enabled: true or use_projection: true")
    return top_level_enabled or nested_enabled or name_enabled


# Where the NLP's INITIAL GUESS (x0) comes from. Both settings minimise distance to
# the SAME objective target, the cascade output, so this varies the initialisation
# alone and any iteration-count difference is attributable to warm-starting rather
# than to a changed objective.
#
#   "model" — warm start from the cascade output (x0 == target). The default.
#   "prior" — cold start from the route prior.
PROJECTION_INIT_SOURCES = frozenset({"model", "prior", "smoothed", "minjerk"})

# What the projection's OBJECTIVE is measured against, independent of where the
# solver starts. `model` (the default) projects the cascade output; `prior` projects
# the bare route prior and is the control that isolates what the learned cascade
# contributes -- if the feasible trajectory nearest the prior scores like the
# feasible trajectory nearest the cascade output, the cascade adds nothing that
# survives feasibility enforcement.
PROJECTION_TARGET_SOURCES = frozenset({"model", "prior"})


def _projection_target_source(config: dict[str, Any]) -> str:
    """Resolve the projection objective target source from config.

    Args:
        config: Evaluation configuration dictionary.

    Returns:
        Validated target source string (``"model"`` or ``"prior"``).
    """
    projection_cfg = config.get("projection") or {}
    raw = ""
    if isinstance(projection_cfg, dict):
        raw = str(projection_cfg.get("target") or "")
    source = raw or "model"
    if source not in PROJECTION_TARGET_SOURCES:
        raise ValueError(
            f"projection.target must be one of {sorted(PROJECTION_TARGET_SOURCES)}, got {source!r}"
        )
    return source


def _projection_init_source(config: dict[str, Any], model_name: str) -> str:
    """Resolve the projection solver initialization source from config or model name.

    Args:
        config: Evaluation configuration dictionary.
        model_name: Model name string (``_cold`` suffix defaults to ``"prior"``).

    Returns:
        Validated initialization source string from ``PROJECTION_INIT_SOURCES``.
    """
    projection_cfg = config.get("projection") or {}
    raw = ""
    if isinstance(projection_cfg, dict):
        raw = str(projection_cfg.get("init") or "")
    # A `_projected_cold` model name selects the prior start without needing config,
    # so the aggregator can drive both regimes off the stage key alone.
    if not raw and str(model_name).endswith("_cold"):
        raw = "prior"
    source = raw or "model"
    if source not in PROJECTION_INIT_SOURCES:
        raise ValueError(
            f"projection.init must be one of {sorted(PROJECTION_INIT_SOURCES)}, got {source!r}"
        )
    return source


def _projection_control_effort_weight(config: dict[str, Any]) -> float:
    """Read the projector's shared normalized control-effort weight from config.

    Absent or zero reproduces the pure position-tracking objective exactly, so every
    result produced before this option existed stays reproducible.

    Args:
        config: Evaluation configuration dictionary.

    Returns:
        Non-negative control-effort weight float.
    """
    projection_cfg = config.get("projection") or {}
    raw = 0.0
    if isinstance(projection_cfg, dict):
        raw = projection_cfg.get("control_effort_weight", 0.0) or 0.0
    try:
        weight = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"projection.control_effort_weight must be a number, got {raw!r}"
        ) from exc
    if weight < 0.0:
        raise ValueError(
            f"projection.control_effort_weight must be >= 0, got {weight}"
        )
    return weight


def _projection_channel_effort_weight(config: dict[str, Any], channel: str) -> float | None:
    """Read a per-channel control-effort weight override, or ``None`` to inherit.

    ``projection.control_effort_weight_accel`` / ``_yaw``. Absent means ``None``, which
    the projector resolves to the shared ``control_effort_weight``. An explicit ``0.0``
    is honoured as disabling the channel.

    Args:
        config: Evaluation configuration dictionary.
        channel: Control channel name (``"accel"`` or ``"yaw"``).

    Returns:
        Non-negative per-channel weight float, or ``None`` if not configured.
    """
    key = f"control_effort_weight_{channel}"
    projection_cfg = config.get("projection") or {}
    if not isinstance(projection_cfg, dict) or key not in projection_cfg:
        return None
    raw = projection_cfg[key]
    if raw is None:
        return None
    try:
        weight = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"projection.{key} must be a number, got {raw!r}") from exc
    if weight < 0.0:
        raise ValueError(f"projection.{key} must be >= 0, got {weight}")
    return weight


# Which one-step (t vs t-1) bounds the projector enforces, on top of the
# central-difference bounds. See CasADiUnicycleProjector.__init__.
PROJECTION_ONE_STEP_BOUNDS = frozenset({"none", "yaw", "yaw_accel"})


def _projection_one_step_bounds(config: dict[str, Any]) -> str:
    """Read the one-step projection bound stencil option from config.

    Absent or ``"none"`` reproduces the pre-existing central-only stencil exactly.

    Args:
        config: Evaluation configuration dictionary.

    Returns:
        Validated one-step bounds mode from ``PROJECTION_ONE_STEP_BOUNDS``.
    """
    projection_cfg = config.get("projection") or {}
    raw = ""
    if isinstance(projection_cfg, dict):
        raw = str(projection_cfg.get("one_step_bounds") or "")
    value = raw or "none"
    if value not in PROJECTION_ONE_STEP_BOUNDS:
        raise ValueError(
            f"projection.one_step_bounds must be one of {sorted(PROJECTION_ONE_STEP_BOUNDS)}, got {value!r}"
        )
    return value


def _build_stage_a_minjerk_projector(config: dict[str, Any]) -> Any:
    """Construct the Stage-A minimum-jerk projector for the two-stage ``minjerk`` regime.

    Must receive the same ``one_step_bounds`` as the main projector so Stage A's output
    lies inside Stage B's feasible set.

    Args:
        config: Evaluation configuration dictionary.

    Returns:
        Configured ``CasADiUnicycleProjector`` instance with ``objective="jerk"``.
    """
    from trac.optim.unicycle_projector import CasADiUnicycleProjector as _UP

    return _UP(objective="jerk", one_step_bounds=_projection_one_step_bounds(config))


def _check_no_ambiguous_yaw_unwrap(
    n_ambiguous_yaw_unwrap_steps: float, *, model_name: str, split: str
) -> None:
    """Emit a non-fatal warning when ambiguous one-step yaw-unwrap increments occurred.

    Warns rather than raises because ambiguous increments occur on normal sequences
    with long stops; the count is also preserved in ``physics_metrics``.

    Args:
        n_ambiguous_yaw_unwrap_steps: Total count of ambiguous yaw-unwrap steps in the run.
        model_name: Evaluated model name for warning context.
        split: Evaluated dataset split name for warning context.
    """
    if n_ambiguous_yaw_unwrap_steps > 0:
        warnings.warn(
            f"{model_name}/{split}: {int(n_ambiguous_yaw_unwrap_steps)} ambiguous "
            "one-step yaw-unwrap increment(s) detected (see "
            "n_ambiguous_yaw_unwrap_steps in physics_metrics). Those increments were "
            "excluded from the yaw statistics; every other metric is unaffected.",
            stacklevel=2,
        )


def _yaw_stationary_epsilon(config: dict[str, Any]) -> float:
    """Read the speed gate below which heading is treated as undefined for yaw-rate stats.

    Defaults to ``0.05`` m/s to match the projector's ``v_min``.

    Args:
        config: Evaluation configuration dictionary.

    Returns:
        Non-negative stationary speed threshold in m/s.
    """
    constraint_cfg = config.get("constraint_loss") or {}
    raw = 0.05
    if isinstance(constraint_cfg, dict):
        configured = constraint_cfg.get("yaw_stationary_epsilon")
        if configured is not None:
            raw = configured
    try:
        epsilon = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"constraint_loss.yaw_stationary_epsilon must be a number, got {raw!r}"
        ) from exc
    if epsilon < 0.0:
        raise ValueError(
            f"constraint_loss.yaw_stationary_epsilon must be >= 0, got {epsilon}"
        )
    return epsilon


# ---------------------------------------------------------------------------
# Helper utilities kept from the scaffold
# ---------------------------------------------------------------------------

def derive_xy_metrics(pred_xy: torch.Tensor, target_xy: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, float]:
    """Compute scalar position ADE between predicted and target trajectories.

    Args:
        pred_xy: Predicted positions tensor of shape ``[..., 2]``.
        target_xy: Ground-truth positions tensor matching ``pred_xy``.
        mask: Optional boolean/numeric validity mask matching ``pred_xy[..., 0]``.

    Returns:
        Dictionary containing ``ade_xy``.
    """
    diff = pred_xy - target_xy
    distances = torch.linalg.norm(diff, dim=-1)
    if mask is not None:
        distances = distances * mask.to(dtype=distances.dtype)
        denom = mask.sum().clamp_min(1)
        ade = distances.sum() / denom
    else:
        ade = distances.mean()
    return {"ade_xy": float(ade.detach().cpu())}


def make_results_record(model_name: str, metrics: dict[str, float], *, split: str = "val") -> ResultsRecord:
    """Create a scaffold ``ResultsRecord`` when full evaluation cannot run.

    Args:
        model_name: Model name string.
        metrics: Scalar metric dictionary.
        split: Dataset split label.

    Returns:
        Initialized ``ResultsRecord`` with scaffold metadata.
    """
    return ResultsRecord(
        split=split,
        model_name=model_name,
        metrics=metrics,
        physics_metrics={"derived_state_available": 1.0},
        runtime_metrics={"neural_runtime_s": 0.0},
        proxy_metrics={},
        notes={"status": "evaluation_scaffold"},
    )


def load_eval_config(path: str | Path) -> dict[str, Any]:
    """Load an evaluation YAML config and record its source path under ``_config_path``.

    Args:
        path: Path to the experiment YAML config file.

    Returns:
        Loaded configuration dictionary.
    """
    config = load_yaml(path)
    config["_config_path"] = str(path)
    return config


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

# Suffixes that name a PROJECTION REGIME rather than an architecture. They are
# inference-time choices applied to an already-built model, so they must be stripped
# before the name reaches `build_model_from_config` (which raises on unknown names)
# or the cascade dispatch in `_forward_batch` (which would silently skip the boundary
# envelope for an unrecognised name, scoring a different model than intended).
# `_ce` marks a run carrying the selected per-channel control-effort weights. It is a
# regime suffix, not an architecture, so it must strip here or `_build_model` would be
# handed a name no builder knows. It exists so the regularised run gets its OWN eval
# artifacts instead of overwriting the unregularised ones, which are the evidence for
# the projection-regime comparison.
_REGIME_SUFFIXES = ("_cold", "_smoothed", "_priortarget", "_minjerk", "_ce")


def architecture_name(model_name: str) -> str:
    """Strip eval-only projection regime suffixes to recover the base architecture name.

    Args:
        model_name: Model or stage name possibly ending with regime suffixes.

    Returns:
        Base architecture name suitable for model construction and forward dispatch.
    """
    name = str(model_name)
    changed = True
    while changed:
        changed = False
        for suffix in _REGIME_SUFFIXES:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                changed = True
    return name


def _build_model(config: dict[str, Any]) -> Any:
    """Build the evaluation model from ``config`` via ``build_model_from_config``.

    Args:
        config: Evaluation configuration dictionary.

    Returns:
        Constructed PyTorch model or baseline instance.
    """
    # Delegate to the single source of truth for capacity resolution + model
    # construction (LANDMINE B fix). This inherits the full precedence chain
    # (explicit model: block > saturation budget > default) and the two-layer
    # null-guard, so a satbudget checkpoint loads into an identically-shaped
    # model and train/eval can never build at divergent capacities. capacity.py
    # is side-effect-free, so importing it here does NOT pull in scripts.train's
    # import-time torch_mp.set_sharing_strategy side effect or its heavy imports.
    from trac.models.capacity import build_model_from_config

    build_config = dict(config)
    build_config["model_name"] = architecture_name(config.get("model_name", ""))
    return build_model_from_config(build_config)


def _load_checkpoint(model: Any, config: dict[str, Any], device: str) -> None:
    """Load model weights from ``config["checkpoint_path"]`` for learned models.

    Args:
        model: Model instance whose state dict will be populated.
        config: Evaluation configuration dictionary containing ``model_name`` and
            optional ``checkpoint_path``.
        device: Torch device string used as ``map_location``.
    """
    # Models with no learned weights never load anything. Their *_val/_test configs still
    # declare a checkpoint_path because tests/test_eval_configs.py requires every eval
    # config to carry the key, but the path is vestigial and points at a `checkpoints/`
    # tree that does not exist, so honouring it would crash a perfectly valid run.
    if str(config.get("model_name", "")) in CHECKPOINT_FREE_MODELS:
        return
    ckpt_path = config.get("checkpoint_path")
    if ckpt_path is None:
        return
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])


# ---------------------------------------------------------------------------
# Forward pass dispatch
# ---------------------------------------------------------------------------

def _dense_context_inputs(batch: dict[str, Any]) -> dict[str, torch.Tensor | None]:
    """Extract dense collated context tensors from a batch, or all-None if absent.

    Args:
        batch: Collated evaluation batch dictionary.

    Returns:
        Mapping with keys ``priors``, ``masks``, ``static``, and ``offsets``.
    """
    priors = batch.get("context_priors_xy")
    if not (isinstance(priors, torch.Tensor) and priors.ndim == 4 and priors.shape[1] > 0):
        return {"priors": None, "masks": None, "static": None, "offsets": None}
    return {
        "priors": priors,
        "masks": batch.get("context_masks"),
        "static": batch.get("context_static_features"),
        "offsets": batch.get("context_t_entry_ego_relative"),
    }


def _forward_batch(model: Any, batch: dict[str, Any], model_name: str) -> torch.Tensor:
    """Run a single evaluation forward pass and return predicted ego positions.

    Args:
        model: Constructed model or baseline instance.
        batch: Device-resident collated batch dictionary.
        model_name: Model or stage name selecting the forward dispatch branch.

    Returns:
        Predicted ego position tensor of shape ``[B, T, 2]``.
    """
    # Regime suffixes never select an architecture; without this a `_cold` run would
    # miss every name check below and silently take the wrong forward path.
    model_name = architecture_name(model_name)
    ego_prior_xy = batch["ego_prior_xy"]
    ego_mask = batch["ego_mask"]
    ego_static_features = batch.get("ego_static_features")
    if not isinstance(ego_static_features, torch.Tensor):
        ego_static_features = None

    if model_name == "prior_only":
        # PriorOnlyBaseline uses predict() not forward(); returns the prior as-is
        return batch["ego_prior_xy"]

    if model_name in {"minimum_jerk", "residual_mlp", "trajectron_pp_strict", "trajectron_pp_native", "mtrajrec_strict", "mtrajrec_native", "transformer_interp", "kalman"}:
        out = model(batch)
        # These baselines all return {"positions_xy": ..., "mask": ...}
        return out["positions_xy"]

    if model_name == "module1_stage1":
        # Module 1 standalone: no interaction context.
        out = model(
            ego_prior_xy,
            ego_mask=ego_mask,
            ego_static_features=ego_static_features,
        )
        return out["corrected_ego_xy"]

    if _is_stage2_name(model_name):
        # Module 1 -> Module 2 cascade: feed dense context so the interaction stage
        # sees the neighbours it was trained with.
        ctx = _dense_context_inputs(batch)
        out = model(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=ctx["priors"],
            context_masks=ctx["masks"],
            context_t_entry_ego_relative=ctx["offsets"],
            dt=float(batch["dt"].mean()),
            ego_static_features=ego_static_features,
            context_static_features=ctx["static"],
            scene_ids=batch.get("scene_id"),
        )
        return out["corrected_ego_xy"]

    if model_name in {"module123_stage3", "module123_stage3_projected", "full_cascade_finetune", "full_cascade_finetune_projected"}:
        from trac.models.state_derivation import derive_4d_state_from_positions
        from trac.models.endpoint_residual_model import apply_boundary_envelope

        # Chain: module1 -> module2 -> module3
        # model is Module123Cascade(module1, module2, module3)
        ctx = _dense_context_inputs(batch)
        m12_out = model.module1(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=ctx["priors"],
            context_masks=ctx["masks"],
            ego_static_features=ego_static_features,
            context_static_features=ctx["static"],
        )
        m2_out = model.module2(
            ego_positions_xy=m12_out["corrected_ego_xy"],
            ego_mask=m12_out["ego_mask"],
            context_positions_xy=m12_out["corrected_context_xy"],
            context_masks=m12_out["context_masks"],
            context_t_entry_ego_relative=ctx["offsets"],
            dt=float(batch["dt"].mean()),
            graph_mode=None,
            ego_prior_xy=ego_prior_xy,
            context_prior_xy=ctx["priors"],
            scene_ids=batch.get("scene_id"),
        )
        corrected_ego_xy, _ = apply_boundary_envelope(
            m12_out["corrected_ego_xy"],
            m2_out["ego_interaction_residual_xy"],
            mask=m12_out["ego_mask"],
        )
        # Derive 4D unicycle state for module3
        state_4d = derive_4d_state_from_positions(
            corrected_ego_xy,
            mask=ego_mask,
            dt=float(batch["dt"].mean()),
        )
        m3_out = model.module3(state_4d, mask=ego_mask)
        smoothed_state = m3_out["smoothed_state"]
        return smoothed_state[..., :2]

    raise KeyError(f"Unknown model_name for forward dispatch: {model_name}")


# ---------------------------------------------------------------------------
# ADE / FDE accumulation helpers
# ---------------------------------------------------------------------------

def _displacement_metrics(
    pred_xy: torch.Tensor,
    target_xy: torch.Tensor,
    mask: torch.Tensor,
    *,
    miss_threshold_m: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute batch-averaged and per-sample displacement metrics in meters.

    Args:
        pred_xy: Predicted ego positions tensor of shape ``[B, T, 2]``.
        target_xy: Ground-truth ego positions tensor of shape ``[B, T, 2]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        miss_threshold_m: Distance threshold in meters for ``miss_at_1m``.

    Returns:
        Dictionary of scalar batch means and per-sample tensors for ADE, FDE, MDE, and miss rate.
    """
    diff = torch.linalg.norm(pred_xy - target_xy, dim=-1)  # [B, T]
    float_mask = mask.float()
    valid = float_mask.sum(dim=1).clamp_min(1.0)
    per_sample_ade = (diff * float_mask).sum(dim=1) / valid
    masked_for_max = diff.masked_fill(~mask, 0.0)
    per_sample_mde = masked_for_max.max(dim=1).values

    seq_lengths = mask.long().sum(dim=1).clamp_min(1)
    last_idx = seq_lengths - 1
    batch_idx = torch.arange(pred_xy.shape[0], device=pred_xy.device)
    per_sample_fde = diff[batch_idx, last_idx]
    # Miss@1m is the per-trajectory fraction of valid timesteps whose displacement
    # error exceeds the threshold, averaged across trajectories. This is a whole-
    # trajectory miss rate over every intermediate point rather than an endpoint-only
    # rate, so endpoint-anchored methods no longer collapse to zero on interior wander.
    over_threshold = (diff > miss_threshold_m).to(dtype=pred_xy.dtype) * float_mask
    per_sample_miss = over_threshold.sum(dim=1) / valid

    return {
        "ade_xy": per_sample_ade.mean(),
        "fde_xy": per_sample_fde.mean(),
        "mde_xy": per_sample_mde.mean(),
        "miss_at_1m": per_sample_miss.mean(),
        "per_sample_ade_xy": per_sample_ade,
        "per_sample_fde_xy": per_sample_fde,
        "per_sample_mde_xy": per_sample_mde,
        "per_sample_miss_at_1m": per_sample_miss,
    }


def _speed_heading_rmse(pred_xy: torch.Tensor, target_xy: torch.Tensor, mask: torch.Tensor, dt: float) -> dict[str, torch.Tensor]:
    """Compute batch and per-sample speed and wrapped heading RMSEs from 4D derived states.

    Args:
        pred_xy: Predicted ego positions tensor of shape ``[B, T, 2]``.
        target_xy: Ground-truth ego positions tensor of shape ``[B, T, 2]``.
        mask: Boolean validity mask of shape ``[B, T]``.
        dt: Sampling interval in seconds.

    Returns:
        Dictionary of scalar RMSEs, squared-error sums, valid counts, and per-sample tensors.
    """
    from trac.models.state_derivation import derive_4d_state_from_positions

    pred_state = derive_4d_state_from_positions(pred_xy, mask=mask, dt=dt)
    target_state = derive_4d_state_from_positions(target_xy, mask=mask, dt=dt)
    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)
    heading_delta = torch.atan2(
        torch.sin(pred_state[..., 2] - target_state[..., 2]),
        torch.cos(pred_state[..., 2] - target_state[..., 2]),
    )
    heading_sq = (heading_delta.square() * mask_f).sum()
    speed_sq = ((pred_state[..., 3] - target_state[..., 3]).square() * mask_f).sum()
    rmse_theta = (heading_sq / denom).sqrt()
    rmse_v = (speed_sq / denom).sqrt()
    # Per-sequence variants for the dump. Each normalises by its OWN valid count, so
    # these are true per-sequence RMSEs rather than shares of the batch total, and
    # their mean is therefore NOT the batch RMSE above (which pools all steps).
    per_denom = mask_f.sum(dim=1).clamp_min(1.0)
    return {
        "rmse_v": rmse_v,
        "rmse_theta": rmse_theta,
        "speed_sq_error_sum": speed_sq,
        "heading_sq_error_sum": heading_sq,
        "valid_count": denom,
        "per_sample_rmse_v": (
            ((pred_state[..., 3] - target_state[..., 3]).square() * mask_f).sum(dim=1) / per_denom
        ).sqrt(),
        "per_sample_rmse_theta": ((heading_delta.square() * mask_f).sum(dim=1) / per_denom).sqrt(),
        "per_sample_steps": mask_f.sum(dim=1),
    }


def _context_batch_tensors(
    batch: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    steps: int,
    dt: float = 0.04,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split dense collated context into ego-aligned per-agent position and mask lists.

    Padded agents (all-False aligned mask) are dropped from the returned lists.

    Args:
        batch: Collated evaluation batch dictionary.
        device: Target Torch device.
        dtype: Target floating-point dtype for position tensors.
        steps: Ego horizon length ``T`` to align context trajectories onto.
        dt: Sampling interval in seconds.

    Returns:
        Tuple of ``(tensors, masks)`` lists with per-agent ``[B, steps, 2]`` positions
        and ``[B, steps]`` boolean masks.
    """
    from trac.models.spatiotemporal_interaction import InteractionGraphBuilder

    ctx = batch.get("context_positions_xy")
    if not (isinstance(ctx, torch.Tensor) and ctx.ndim == 4 and ctx.shape[1] > 0):
        return [], []
    ctx = ctx.to(device=device, dtype=dtype)
    ctx_mask = batch.get("context_masks")
    if isinstance(ctx_mask, torch.Tensor):
        ctx_mask = ctx_mask.to(device=device, dtype=torch.bool)
    else:
        ctx_mask = torch.ones(ctx.shape[:-1], device=device, dtype=torch.bool)
    offsets = batch.get("context_t_entry_ego_relative")
    offsets = offsets.to(device=device, dtype=dtype) if isinstance(offsets, torch.Tensor) else None
    aligned_xy, aligned_mask = InteractionGraphBuilder.align_context_to_ego(
        ctx,
        ctx_mask,
        offsets,
        ego_steps=steps,
        dt=dt,
        scene_ids=batch.get("scene_id"),
    )
    tensors: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for agent_index in range(aligned_xy.shape[1]):
        present = aligned_mask[:, agent_index]  # [B, steps]
        if not bool(present.any()):
            continue
        tensors.append(aligned_xy[:, agent_index])
        masks.append(present)
    return tensors, masks


# ---------------------------------------------------------------------------
# Scene-type classification helper
# ---------------------------------------------------------------------------

def _batch_scene_types(batch: dict, dt: float = 0.04) -> list[str]:
    """Classify each sample in a batch as ``conflict`` or ``non_conflict``.

    Args:
        batch: Collated evaluation batch dictionary.
        dt: Sampling interval in seconds.

    Returns:
        List of per-sample scene-type label strings.
    """
    from trac.eval.breakdowns import compute_scene_types
    ego_xy = batch["ego_positions_xy"]  # [B, T, 2]
    batch_size, steps = ego_xy.shape[0], ego_xy.shape[1]
    ego_mask = batch.get("ego_mask")
    if not isinstance(ego_mask, torch.Tensor):
        ego_mask = torch.ones(batch_size, steps, dtype=torch.bool, device=ego_xy.device)
    ctx_tensors, ctx_masks = _context_batch_tensors(
        batch, device=ego_xy.device, dtype=ego_xy.dtype, steps=steps, dt=dt
    )
    if not ctx_tensors:
        return ["non_conflict"] * batch_size
    return compute_scene_types(
        ego_xy, ctx_tensors, ego_mask.to(ego_xy.device), dt=dt, context_masks=ctx_masks
    )


# ---------------------------------------------------------------------------
# Ground-truth-differenced proxy helpers
# ---------------------------------------------------------------------------

def _proxy_difference(
    recon: dict[str, torch.Tensor],
    ground_truth: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute per-trajectory signed differences ``recon - ground_truth`` for shared proxies.

    When both sides are same-signed infinity (agreeing no conflict event occurred),
    the difference is defined as 0; one-sided infinities remain non-finite.

    Args:
        recon: Mapping of proxy names to reconstructed per-trajectory tensors.
        ground_truth: Mapping of proxy names to ground-truth per-trajectory tensors.

    Returns:
        Mapping of shared proxy names to signed difference tensors.
    """
    diffs: dict[str, torch.Tensor] = {}
    for key, r in recon.items():
        g = ground_truth.get(key)
        if g is None:
            continue
        both_inf = torch.isinf(r) & torch.isinf(g) & (torch.sign(r) == torch.sign(g))
        diff = r - g
        diffs[key] = torch.where(both_inf, torch.zeros_like(diff), diff)
    return diffs


def _finite_mean(values: torch.Tensor) -> float:
    """Compute the mean of finite elements in ``values``, returning 0.0 if none exist.

    Args:
        values: Input numeric tensor.

    Returns:
        Mean of finite values as a Python float.
    """
    finite = values[torch.isfinite(values)]
    return float(finite.mean()) if finite.numel() else 0.0


def _finite_abs_mean(values: torch.Tensor) -> float:
    """Compute the mean absolute value of finite elements in ``values``, returning 0.0 if none exist.

    Args:
        values: Input numeric tensor.

    Returns:
        Mean absolute finite value as a Python float.
    """
    finite = values[torch.isfinite(values)]
    return float(finite.abs().mean()) if finite.numel() else 0.0


def _aggregate_error_by_group(
    diff_tensors: dict[str, torch.Tensor],
    group_labels: list,
) -> dict[str, dict[str, float]]:
    """Compute finite-masked mean absolute proxy errors grouped by label.

    Args:
        diff_tensors: Mapping of proxy names to per-trajectory signed error tensors.
        group_labels: Per-trajectory group labels (class IDs or scene types).

    Returns:
        Nested mapping ``{group_label: {proxy_name: mae}}``.
    """
    result: dict[str, dict[str, float]] = {}
    for label in dict.fromkeys(group_labels):
        idx = torch.tensor([i for i, lbl in enumerate(group_labels) if lbl == label], dtype=torch.long)
        result[str(label)] = {
            key: _finite_abs_mean(vals[idx]) for key, vals in diff_tensors.items()
        }
    return result


def _per_trajectory_list(values: torch.Tensor) -> list[float | None]:
    """Convert a 1D tensor to a JSON-safe list with non-finite entries mapped to ``None``.

    Args:
        values: Tensor of per-trajectory scalar values.

    Returns:
        List of finite floats and ``None`` placeholders.
    """
    raw = values.tolist()
    finite = torch.isfinite(values).tolist()
    return [float(v) if ok else None for v, ok in zip(raw, finite)]


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def run_evaluation(
    config: dict[str, Any],
    *,
    output_path: Path | None = None,
    device: str | None = None,
    dataset_root: str | Path | None = None,
    smoke: bool = False,
    split: str | None = None,
    per_sequence_path: Path | None = None,
) -> ResultsRecord:
    """Evaluate a configured model or baseline on a split and emit a ``ResultsRecord``.

    Runs forward inference, optional CasADi feasibility projection, displacement and
    kinematic metrics, emissions and safety proxies (against ground truth), physics
    constraint diagnostics, and optional JSON / per-sequence exports.

    Args:
        config: Experiment evaluation configuration dictionary.
        output_path: Optional JSON path to write the serialized ``ResultsRecord``.
        device: Optional Torch device override string.
        dataset_root: Optional dataset artifact root override.
        smoke: If True, cap evaluation to at most 2 batches.
        split: Optional split name overriding ``config["split"]``.
        per_sequence_path: Optional path to write the columnar per-sequence JSON dump.

    Returns:
        Populated ``ResultsRecord`` summarizing evaluation metrics and diagnostics.
    """
    model_name = str(config["model_name"])

    # Every learned model MUST load a checkpoint. _load_checkpoint returns silently when
    # checkpoint_path is absent, so without this guard an eval of a base config scores a
    # randomly-initialised model and writes a plausible-looking number. That is not
    # hypothetical: artifacts/baselines/residual_mlp_val.json carries
    # notes.checkpoint_path == "none" and ADE 5.9475, against 4.62-4.66 for the same
    # model's trained seeds.
    #
    # Stated as a whitelist of the models that legitimately run checkpoint-free, so a
    # newly added model_name is guarded by default rather than silently exempt. An earlier
    # enumeration of GUARDED names missed module12_stage2_geometric and
    # full_cascade_finetune_projected (the projected headline row) while listing
    # module12_stage2, which no config uses.
    #
    # Checked first, before the data-root and dataset work, so a misconfigured sweep fails
    # on the offending config instead of after building a dataset per model.
    if model_name not in CHECKPOINT_FREE_MODELS:
        ckpt_path = config.get("checkpoint_path")
        if not ckpt_path:
            raise ValueError(
                f"Model {model_name!r} requires a checkpoint_path for evaluation. "
                f"Evaluating a learned model without loading its checkpoint produces "
                f"untrained/random results that look like real metrics. Provide an explicit "
                f"checkpoint via the config or --checkpoint. Models permitted to run "
                f"checkpoint-free: {sorted(CHECKPOINT_FREE_MODELS)}."
            )
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(
                f"Model {model_name!r} declares checkpoint_path {ckpt_path!r}, which does not exist. "
                f"Refusing to evaluate an unloaded model."
            )

    # ``split`` (when given) overrides the config's split for the dataset and the record
    # label. This decouples the EVALUATION split from the TRAINING split carried in the
    # config, so a model trained on ``train`` can be scored on ``val`` (capacity selection,
    # baseline val numbers) without editing its training config.
    split_override = split
    split = str(split_override if split_override is not None else config.get("split", "val"))

    # Resolve data root: CLI arg > config key
    data_root = dataset_root or config.get("data_root")
    if data_root is None:
        warnings.warn(
            "data_root not provided — returning scaffold ResultsRecord without evaluation.",
            stacklevel=2,
        )
        return make_results_record(model_name, metrics={}, split=split)

    data_root = Path(data_root)
    # Mirror train.py: auto-select CUDA when available (falls back to CPU on no-GPU hosts)
    # so eval is not silently CPU-bound. An explicit --device / config device still wins.
    resolved_device = assign_device(device or config.get("device"))

    # --- Dataset + DataLoader ---
    from trac.data.entry_exit_dataset import (
        DEFAULT_EGO_HORIZON_S,
        EntryExitDataset,
        resolve_artifact_root,
    )
    from trac.data.collate import collate_entry_exit_batch
    from torch.utils.data import DataLoader

    source, ts_default, cp_default = resolve_artifact_root(data_root)
    dataset = EntryExitDataset(
        source,
        track_store_dir=config.get("track_store_dir") or ts_default,
        context_prior_dir=config.get("context_prior_dir") or cp_default,
        split=split_override if split_override is not None else config.get("split"),
        splits_dir=config.get("splits_dir", "artifacts/splits"),
        max_ego_duration_s=config.get("max_ego_duration_s", DEFAULT_EGO_HORIZON_S),
    )
    batch_size = int(config.get("eval_batch_size", config.get("batch_size", 256)))
    num_workers = int(config.get("num_workers", 4))
    pin_memory = bool(config.get("pin_memory", str(resolved_device).startswith("cuda")))
    loader_kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        collate_fn=collate_entry_exit_batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(config.get("persistent_workers", True))
    loader = DataLoader(dataset, **loader_kwargs)

    # --- Model ---
    model = _build_model(config)

    # Every learned model MUST load a checkpoint. _load_checkpoint returns silently
    _load_checkpoint(model, config, resolved_device)
    if hasattr(model, "to"):
        model = model.to(resolved_device)
    if hasattr(model, "eval"):
        model.eval()

    # --- Accumulators ---
    from trac.models.state_derivation import derive_4d_state_from_positions, derive_kinematic_state
    from trac.models.state_derivation import map_4d_to_seven_channel
    from trac.losses.physics_regularization import compute_constraint_diagnostics

    k_boundary_exclusion = int(config.get("k_boundary_exclusion", 2))
    use_projection = _projection_enabled(config, model_name)
    projection_init = _projection_init_source(config, model_name)
    projection_target = _projection_target_source(config)
    projection_a_max = float(
        (config.get("constraint_loss") or {}).get("a_max", 5.0)
    )
    # Read ONCE and passed explicitly to both the scalar diagnostics call and the
    # per-sequence dump call below -- they are two independent call sites, and
    # letting each read config separately would risk them silently diverging.
    yaw_stationary_epsilon = _yaw_stationary_epsilon(config)

    total_neural_time = 0.0
    total_prior_time = 0.0
    speed_sq_error_sum = 0.0
    heading_sq_error_sum = 0.0
    kinematic_valid_count = 0.0
    n_batches = 0
    n_trajectories = 0

    physics_accum: dict[str, float] = {
        "equality_constraint": 0.0,
        "inequality_constraint": 0.0,
        "max_speed_mps": 0.0,
        "max_acceleration_mps2": 0.0,
        "max_yaw_rate_radps": 0.0,
    }
    # NOT in physics_accum: that dict is divided by n_batches below to average a
    # per-batch max, and this is a per-run COUNT, not a max. Averaging a count would
    # turn "how many" into a meaningless fraction. See _check_no_ambiguous_yaw_unwrap.
    n_ambiguous_yaw_unwrap_steps = 0

    seven_ch_accum: dict[str, float] = {
        "rmse_vx": 0.0,
        "rmse_vy": 0.0,
        "rmse_ax": 0.0,
        "rmse_ay": 0.0,
    }

    # Solver diagnostics are accumulated alongside runtime so a projected evaluation
    # is self-sufficient for the warm-start comparison. Iteration counts matter more
    # than wall-clock here: iterations are a deterministic property of the solve, so
    # they stay comparable across separate runs and machine load, whereas
    # per-trajectory wall-clock does not.
    proj_accum: dict[str, float] = {
        "projection_runtime_sec": 0.0,
        "start_endpoint_error": 0.0,
        "end_endpoint_error": 0.0,
        "iterations": 0.0,
        "n_samples_success": 0.0,
        "n_samples_total": 0.0,
        # How non-converged sequences resolved. Only keys present in this dict are
        # accumulated from the projector's diagnostics, so omitting them silently
        # drops them -- which is why the first warm re-run reported no counts.
        "n_fallback_last_iterate": 0.0,
        "n_fallback_unprojected": 0.0,
    }

    if use_projection:
        # The lifted unicycle formulation, not the older position-only QCQP. That one
        # never converged on real trajectories (0/16 solves, always hitting the
        # iteration cap), so every "projected" result it produced was actually the
        # unprojected trajectory with its endpoints clamped. It also never enforced
        # yaw rate. See the 2026-08-05 session log.
        from trac.optim.unicycle_projector import CasADiUnicycleProjector
        projector = CasADiUnicycleProjector(
            control_effort_weight=_projection_control_effort_weight(config),
            control_effort_weight_accel=_projection_channel_effort_weight(config, "accel"),
            control_effort_weight_yaw=_projection_channel_effort_weight(config, "yaw"),
            one_step_bounds=_projection_one_step_bounds(config),
        )

    # Stage A of the two-stage `minjerk` regime, built lazily because it compiles its
    # own NLP. Its cost is accumulated separately so the reported projection runtime
    # covers BOTH stages rather than hiding one of them.
    minjerk_projector = None
    stage_a_accum: dict[str, float] = {
        "iterations": 0.0,
        "n_samples_success": 0.0,
        "n_samples_total": 0.0,
        "runtime_sec": 0.0,
    }

    all_ade: list[torch.Tensor] = []
    all_fde: list[torch.Tensor] = []
    all_mde: list[torch.Tensor] = []
    all_miss: list[torch.Tensor] = []
    all_class_ids: list[torch.Tensor] = []
    all_scene_types: list[str] = []
    all_scene_ids: list[str] = []
    # Per-sequence feasibility and accuracy, for the dump written alongside the
    # record. The record's `physics_metrics` are a MEAN OVER BATCHES of each batch's
    # max, so a single anomalous sequence is neither visible nor locatable there;
    # these tensors are what make satisfaction rates, percentiles, and error CDFs
    # reportable, and what lets an outlier be traced back to its sequence.
    all_seq_max_speed: list[torch.Tensor] = []
    all_seq_max_accel: list[torch.Tensor] = []
    all_seq_max_yaw: list[torch.Tensor] = []
    all_seq_rmse_v: list[torch.Tensor] = []
    all_seq_rmse_theta: list[torch.Tensor] = []
    all_seq_steps: list[torch.Tensor] = []
    all_emissions: dict[str, list[torch.Tensor]] = {}
    all_safety: dict[str, list[torch.Tensor]] = {}
    # Ground-truth proxies (same models evaluated on ego_positions_xy) so the
    # reconstruction can be scored by its per-trajectory difference from GT, which
    # is what the paper's tab:proxies reports.
    all_emissions_gt: dict[str, list[torch.Tensor]] = {}
    all_safety_gt: dict[str, list[torch.Tensor]] = {}
    proxy_metrics: dict[str, Any] = {
        "emissions": {"aggregate": {}, "per_class": {}, "per_scene_type": {}},
        "safety": {"aggregate": {}, "per_class": {}, "per_scene_type": {}},
    }

    eval_bar = tqdm(
        loader,
        desc=f"[eval {model_name}/{split}]",
        total=len(loader),
        unit="batch",
        dynamic_ncols=True,
    )
    running_ade_sum = 0.0
    running_ade_count = 0
    smoke_batch_cap = 2 if smoke else None
    with torch.no_grad():
        for batch_idx, batch in enumerate(eval_bar):
            if smoke_batch_cap is not None and batch_idx >= smoke_batch_cap:
                break
            # Move tensors to device
            ego_prior_xy = batch["ego_prior_xy"].to(resolved_device)
            ego_positions_xy = batch["ego_positions_xy"].to(resolved_device)
            ego_mask = batch["ego_mask"].to(resolved_device)
            dt_batch = batch["dt"].to(resolved_device)
            ego_static_features = batch.get("ego_static_features")
            if isinstance(ego_static_features, torch.Tensor):
                ego_static_features = ego_static_features.to(resolved_device)
                batch["ego_static_features"] = ego_static_features

            # Patch device-moved tensors back so _forward_batch can find them
            batch["ego_prior_xy"] = ego_prior_xy
            batch["ego_positions_xy"] = ego_positions_xy
            batch["ego_mask"] = ego_mask
            batch["dt"] = dt_batch
            # Dense context tensors flow into the cascade forward and the safety /
            # scene-type consumers, so move them onto the model device too.
            for ctx_key in (
                "context_priors_xy",
                "context_positions_xy",
                "context_masks",
                "context_static_features",
                "context_t_entry_ego_relative",
                "context_agent_mask",
            ):
                ctx_val = batch.get(ctx_key)
                if isinstance(ctx_val, torch.Tensor):
                    batch[ctx_key] = ctx_val.to(resolved_device)

            # --- Forward pass (timed) ---
            t0 = time.perf_counter()
            pred_xy = _forward_batch(model, batch, model_name)
            total_neural_time += time.perf_counter() - t0

            total_prior_time += float(batch.get("prior_construction_time_s", torch.zeros_like(dt_batch)).float().sum().item())
            n_trajectories += int(pred_xy.shape[0])
            mean_dt = float(dt_batch.mean().item())

            # --- Feasibility projection (optional) ---
            #
            # This MUST run here, between the forward pass and every metric below,
            # and it MUST replace pred_xy. It previously sat at the end of the loop
            # body and only accumulated `proj_result.diagnostics`, discarding
            # `proj_result.projected_state` entirely. The consequence was that a
            # projected evaluation returned metrics byte-identical to the unprojected
            # one -- same ADE to the last decimal, and a reported max acceleration of
            # 570 m/s^2 against a 5 m/s^2 bound the projector had just enforced. The
            # only thing `use_projection` actually measured was projection runtime.
            #
            # Deliberately placed AFTER the neural-time accumulation above, so
            # projection time never contaminates the reported neural inference time;
            # the two runtimes stay independently reported, as the paper requires.
            if use_projection:
                pre_projection_state_4d = derive_4d_state_from_positions(
                    pred_xy, mask=ego_mask, dt=mean_dt
                )
                proj_batch_idx = torch.arange(pred_xy.shape[0], device=resolved_device)
                proj_last_idx = ego_mask.long().sum(dim=1).clamp_min(1) - 1
                proj_start_state = pre_projection_state_4d[proj_batch_idx, 0]
                proj_end_state = pre_projection_state_4d[proj_batch_idx, proj_last_idx]

                # The objective TARGET is always the cascade output. Only x0 varies,
                # so warm and cold solve the same problem from different starting
                # points and their iteration counts are directly comparable.
                from trac.optim.unicycle_projector import (
                    build_prior_cold_start_xy,
                )

                prior_start_xy = build_prior_cold_start_xy(
                    ego_prior_xy, ego_mask,
                    proj_start_state[:, :2], proj_end_state[:, :2],
                )

                # The OBJECTIVE target. Endpoints stay the cascade-derived boundary in
                # every regime (the envelope pins them to the true entry/exit), so the
                # hard constraint is identical across regimes and only the objective
                # and the starting point vary.
                proj_target_state = pre_projection_state_4d
                if projection_target == "prior":
                    proj_target_state = derive_4d_state_from_positions(
                        prior_start_xy, mask=ego_mask, dt=mean_dt
                    )

                proj_init_state = None
                if projection_init == "prior":
                    proj_init_state = derive_4d_state_from_positions(
                        prior_start_xy, mask=ego_mask, dt=mean_dt
                    )
                elif projection_init == "minjerk":
                    # TWO-STAGE. Stage A minimises JERK from the route prior under the
                    # identical constraint set, so its output is smooth AND feasible by
                    # construction rather than merely smooth. Stage B then runs the
                    # normal distance-to-cascade solve from there.
                    #
                    # This differs from `smoothed`, which low-passes the cascade output
                    # heuristically and only approximately respects the bounds. Here the
                    # starting point is a genuine solution of the same feasible set, so
                    # Stage B begins strictly inside it.
                    if minjerk_projector is None:
                        minjerk_projector = _build_stage_a_minjerk_projector(config)
                    prior_state = derive_4d_state_from_positions(
                        prior_start_xy, mask=ego_mask, dt=mean_dt
                    )
                    stage_a = minjerk_projector.project(
                        prior_state,
                        mask=ego_mask,
                        start_state=proj_start_state,
                        end_state=proj_end_state,
                        dt=mean_dt,
                    )
                    for key in ("iterations", "n_samples_success", "n_samples_total"):
                        stage_a_accum[key] += stage_a.diagnostics[key]
                    stage_a_accum["runtime_sec"] += stage_a.diagnostics["projection_runtime_sec"]
                    proj_init_state = stage_a.projected_state
                elif projection_init == "smoothed":
                    from trac.optim.unicycle_projector import (
                        build_smoothed_init_xy,
                    )
                    smoothed_xy = build_smoothed_init_xy(
                        pred_xy, ego_mask, dt=mean_dt,
                        a_max=float(projection_a_max),
                    )
                    proj_init_state = derive_4d_state_from_positions(
                        smoothed_xy, mask=ego_mask, dt=mean_dt
                    )

                proj_result = projector.project(
                    proj_target_state,
                    mask=ego_mask,
                    start_state=proj_start_state,
                    end_state=proj_end_state,
                    dt=mean_dt,
                    init_state=proj_init_state,
                )
                for key in proj_accum:
                    proj_accum[key] += proj_result.diagnostics[key]
                # Everything downstream -- displacement, speed/heading, proxies,
                # physics diagnostics, 7D channels -- now scores the projected
                # trajectory, which is the entire point of the projected row.
                pred_xy = proj_result.projected_state[..., :2]

            # --- Displacement, speed, and heading metrics ---
            disp = _displacement_metrics(pred_xy, ego_positions_xy, ego_mask)
            speed_heading = _speed_heading_rmse(pred_xy, ego_positions_xy, ego_mask, mean_dt)
            speed_sq_error_sum += float(speed_heading["speed_sq_error_sum"].detach().cpu())
            heading_sq_error_sum += float(speed_heading["heading_sq_error_sum"].detach().cpu())
            kinematic_valid_count += float(speed_heading["valid_count"].detach().cpu())

            all_ade.append(disp["per_sample_ade_xy"].cpu())
            running_ade_sum += float(disp["per_sample_ade_xy"].sum().detach().cpu())
            running_ade_count += int(disp["per_sample_ade_xy"].numel())
            if running_ade_count > 0:
                eval_bar.set_postfix(ade=f"{running_ade_sum / running_ade_count:.4f}")
            all_fde.append(disp["per_sample_fde_xy"].cpu())
            all_mde.append(disp["per_sample_mde_xy"].cpu())
            all_miss.append(disp["per_sample_miss_at_1m"].cpu())
            class_ids_cpu = batch["ego_class_id"].cpu()
            all_class_ids.append(class_ids_cpu)
            scene_types = _batch_scene_types(batch, dt=mean_dt)
            all_scene_types.extend(scene_types)

            # --- Proxy metrics: emissions and safety on BOTH the reconstruction
            # and the ground truth, so a per-trajectory GT-difference can be
            # reported (paper tab:proxies). Context is real for both, so the
            # same aligned context tensors feed the reconstruction and GT safety
            # proxies. ---
            from trac.eval.emissions_vtmicro import compute_emissions_proxy
            from trac.eval.safety_proxies import compute_safety_proxies
            ctx_tensors, ctx_masks = _context_batch_tensors(batch, device=pred_xy.device, dtype=pred_xy.dtype, steps=pred_xy.shape[1], dt=mean_dt)

            emissions_sample = compute_emissions_proxy(pred_xy, dt=mean_dt, mask=ego_mask)
            emissions_gt = compute_emissions_proxy(ego_positions_xy, dt=mean_dt, mask=ego_mask)
            # ego_mask is load-bearing. Without it these proxies score the prediction
            # across the PADDED horizon, whose length is the longest sequence in the
            # batch, so the same trajectory scores differently depending on what it was
            # batched with. Baseline harsh-event counts moved by up to 38% purely from
            # changing the eval batch size from 256 to 32 (2026-08-11). The emissions
            # call above always masked; this one did not.
            safety_sample = compute_safety_proxies(pred_xy, ctx_tensors, context_masks=ctx_masks, dt=mean_dt, ego_mask=ego_mask)
            safety_gt = compute_safety_proxies(ego_positions_xy, ctx_tensors, context_masks=ctx_masks, dt=mean_dt, ego_mask=ego_mask)
            for key, value in emissions_sample.items():
                all_emissions.setdefault(key, []).append(value.detach().cpu())
            for key, value in emissions_gt.items():
                all_emissions_gt.setdefault(key, []).append(value.detach().cpu())
            for key, value in safety_sample.items():
                all_safety.setdefault(key, []).append(value.detach().cpu())
            for key, value in safety_gt.items():
                all_safety_gt.setdefault(key, []).append(value.detach().cpu())
            scene_id_batch = batch.get("scene_id")
            if isinstance(scene_id_batch, (list, tuple)):
                all_scene_ids.extend(str(s) for s in scene_id_batch)

            # --- Physics metrics (4D state) ---
            state_4d = derive_4d_state_from_positions(pred_xy, mask=ego_mask, dt=mean_dt)
            diag = compute_constraint_diagnostics(
                state_4d,
                mask=ego_mask,
                k_boundary_exclusion=k_boundary_exclusion,
                dt=mean_dt,
                stationary_epsilon=yaw_stationary_epsilon,
            )
            for key in physics_accum:
                physics_accum[key] += diag[key]
            n_ambiguous_yaw_unwrap_steps += int(diag["n_ambiguous_yaw_unwrap_steps"])

            # Same tensors the scalar diagnostics reduce over, so the dump and the
            # record cannot disagree. Same stationary_epsilon as the call above, for
            # the same reason.
            from trac.losses.physics_regularization import (
                compute_max_diagnostics_per_sequence,
            )

            seq_max = compute_max_diagnostics_per_sequence(
                state_4d, mask=ego_mask, dt=mean_dt, stationary_epsilon=yaw_stationary_epsilon
            )
            all_seq_max_speed.append(seq_max["max_speed_mps"].detach().cpu())
            all_seq_max_accel.append(seq_max["max_acceleration_mps2"].detach().cpu())
            all_seq_max_yaw.append(seq_max["max_yaw_rate_radps"].detach().cpu())
            all_seq_rmse_v.append(speed_heading["per_sample_rmse_v"].detach().cpu())
            all_seq_rmse_theta.append(speed_heading["per_sample_rmse_theta"].detach().cpu())
            all_seq_steps.append(speed_heading["per_sample_steps"].detach().cpu())

            # --- Per-axis 7D metrics ---
            state_7d_pred = map_4d_to_seven_channel(state_4d, mask=ego_mask, dt=mean_dt)
            state_7d_target = derive_kinematic_state(ego_positions_xy, mask=ego_mask, dt=mean_dt)
            mask_float = ego_mask.float().unsqueeze(-1)
            n_valid = ego_mask.float().sum().clamp_min(1.0)
            for ch_name, ch_idx in [("vx", 3), ("vy", 4), ("ax", 5), ("ay", 6)]:
                rmse = ((state_7d_pred[..., ch_idx] - state_7d_target[..., ch_idx]).square()
                        * ego_mask.float()).sum() / n_valid
                seven_ch_accum[f"rmse_{ch_name}"] += float(rmse.sqrt().detach().cpu())

            # (The feasibility projection used to sit here, after every metric had
            # already been computed from the unprojected pred_xy. It now runs
            # immediately after the forward pass -- see the block above.)

            n_batches += 1
    eval_bar.close()

    if n_batches == 0:
        warnings.warn("Dataset produced zero batches — returning scaffold record.", stacklevel=2)
        return make_results_record(model_name, metrics={}, split=split)

    # --- Average accumulators ---
    cat_ade_all = torch.cat(all_ade) if all_ade else torch.empty(0)
    cat_fde_all = torch.cat(all_fde) if all_fde else torch.empty(0)
    cat_mde_all = torch.cat(all_mde) if all_mde else torch.empty(0)
    cat_miss_all = torch.cat(all_miss) if all_miss else torch.empty(0)
    valid_count = max(kinematic_valid_count, 1.0)
    avg_metrics = {
        "ade_xy": float(cat_ade_all.mean()) if cat_ade_all.numel() else 0.0,
        "fde_xy": float(cat_fde_all.mean()) if cat_fde_all.numel() else 0.0,
        "mde_xy": float(cat_mde_all.mean()) if cat_mde_all.numel() else 0.0,
        "miss_at_1m": float(cat_miss_all.mean()) if cat_miss_all.numel() else 0.0,
        "rmse_v": float((torch.tensor(speed_sq_error_sum) / valid_count).sqrt()),
        "rmse_theta": float((torch.tensor(heading_sq_error_sum) / valid_count).sqrt()),
    }
    avg_physics = {k: v / n_batches for k, v in physics_accum.items()}
    # A SUM over the whole run, not a per-batch mean -- see the accumulator comment
    # above. Included in physics_metrics so a results file is self-describing even
    # before the raise below fires.
    avg_physics["n_ambiguous_yaw_unwrap_steps"] = float(n_ambiguous_yaw_unwrap_steps)

    denom_traj = max(n_trajectories, 1)
    runtime_metrics: dict[str, float] = {
        "prior_runtime_s": total_prior_time / denom_traj,
        "neural_runtime_s": total_neural_time / denom_traj,
        # Measured below when projection runs; 0.0 is accurate when no
        # correction is applied.
        "projection_runtime_s": 0.0,
    }

    cat_class_ids_for_proxy = torch.cat(all_class_ids) if all_class_ids else torch.empty(0, dtype=torch.long)
    from trac.eval.breakdowns import aggregate_by_class as _aggregate_by_class, aggregate_by_scene_type as _aggregate_by_scene_type

    def _populate_proxy_family(
        family: str,
        recon_lists: dict[str, list[torch.Tensor]],
        gt_lists: dict[str, list[torch.Tensor]],
    ) -> None:
        """Aggregate reconstruction and GT-differenced proxy metrics for one proxy family.

        Args:
            family: Proxy family key (``"emissions"`` or ``"safety"``).
            recon_lists: Per-batch lists of reconstructed per-trajectory proxy tensors.
            gt_lists: Per-batch lists of ground-truth per-trajectory proxy tensors.
        """
        if not recon_lists:
            return
        recon_tensors = {key: torch.cat(values) for key, values in recon_lists.items()}
        # Reconstruction proxy values (diagnostic; finite-masked so inf safety
        # sentinels do not poison the mean).
        proxy_metrics[family]["aggregate"] = {k: _finite_mean(v) for k, v in recon_tensors.items()}
        proxy_metrics[family]["per_class"] = {
            str(k): v for k, v in _aggregate_by_class(recon_tensors, cat_class_ids_for_proxy).items()
        }
        if all_scene_types:
            proxy_metrics[family]["per_scene_type"] = _aggregate_by_scene_type(recon_tensors, all_scene_types)

        if not gt_lists:
            return
        gt_tensors = {key: torch.cat(values) for key, values in gt_lists.items()}
        diff_tensors = _proxy_difference(recon_tensors, gt_tensors)
        # GT proxy values and the GT-differenced error the paper's tab:proxies
        # reports: signed mean, mean-absolute, and per-class / per-scene-type
        # breakdowns, plus the raw per-trajectory differences.
        proxy_metrics[family]["gt_aggregate"] = {k: _finite_mean(v) for k, v in gt_tensors.items()}
        proxy_metrics[family]["error"] = {
            "aggregate": {k: _finite_mean(v) for k, v in diff_tensors.items()},
            "abs_aggregate": {k: _finite_abs_mean(v) for k, v in diff_tensors.items()},
            "per_class": _aggregate_error_by_group(
                diff_tensors, [int(c) for c in cat_class_ids_for_proxy.tolist()]
            ),
            "per_scene_type": (
                _aggregate_error_by_group(diff_tensors, all_scene_types) if all_scene_types else {}
            ),
        }
        proxy_metrics[family]["error_per_trajectory"] = {
            k: _per_trajectory_list(v) for k, v in diff_tensors.items()
        }
        if all_scene_ids and len(all_scene_ids) == next(iter(diff_tensors.values())).shape[0]:
            proxy_metrics[family]["scene_ids"] = list(all_scene_ids)

    _populate_proxy_family("emissions", all_emissions, all_emissions_gt)
    _populate_proxy_family("safety", all_safety, all_safety_gt)

    if use_projection:
        # Projection runtime is reported PER TRAJECTORY (the paper's convention,
        # matching prior/neural runtimes above); endpoint errors stay batch-level
        # diagnostics averaged over batches.
        runtime_metrics["projection_runtime_sec"] = proj_accum["projection_runtime_sec"] / denom_traj
        # The CasADi NLP projector is the sole projection stage; its measured
        # runtime replaces the 0.0 placeholder above.
        runtime_metrics["projection_runtime_s"] = proj_accum["projection_runtime_sec"] / denom_traj
        runtime_metrics["start_endpoint_error"] = proj_accum["start_endpoint_error"] / n_batches
        runtime_metrics["end_endpoint_error"] = proj_accum["end_endpoint_error"] / n_batches
        # Solver effort, the load-independent half of the warm-start comparison.
        n_solved = max(proj_accum["n_samples_total"], 1.0)
        runtime_metrics["total_solver_iterations"] = proj_accum["iterations"]
        runtime_metrics["mean_solver_iterations_per_trajectory"] = (
            proj_accum["iterations"] / n_solved
        )
        runtime_metrics["solver_success_rate"] = proj_accum["n_samples_success"] / n_solved
        runtime_metrics["projection_init"] = projection_init
        runtime_metrics["projection_target"] = projection_target
        # Self-describing results file: the one-step bound changes the feasible set
        # of every projected trajectory, so a reader must be able to tell which
        # stencil produced a given file's numbers without cross-referencing the
        # config that generated it.
        runtime_metrics["projection_one_step_bounds"] = projector.one_step_bounds
        runtime_metrics["projection_one_step_yaw_max"] = projector.one_step_yaw_max
        # A `max` over a split is set by its worst sequences, which are the
        # non-converged ones, so a reader needs the fallback counts to interpret it.
        runtime_metrics["n_fallback_last_iterate"] = proj_accum["n_fallback_last_iterate"]
        runtime_metrics["n_fallback_unprojected"] = proj_accum["n_fallback_unprojected"]
        if stage_a_accum["n_samples_total"] > 0:
            # Two-stage regime: the min-jerk seed is part of the method's cost, so the
            # headline projection runtime is the SUM of both stages. Reporting only
            # stage B would understate it by roughly a factor of two.
            n_a = stage_a_accum["n_samples_total"]
            runtime_metrics["stage_a_runtime_s"] = stage_a_accum["runtime_sec"] / denom_traj
            runtime_metrics["stage_a_iterations_per_trajectory"] = stage_a_accum["iterations"] / n_a
            runtime_metrics["stage_a_success_rate"] = stage_a_accum["n_samples_success"] / n_a
            runtime_metrics["projection_runtime_s"] = (
                proj_accum["projection_runtime_sec"] + stage_a_accum["runtime_sec"]
            ) / denom_traj
            runtime_metrics["projection_runtime_sec"] = runtime_metrics["projection_runtime_s"]

    # --- Per-class and per-scene-type breakdowns ---
    per_class = None
    per_scene_type = None
    if all_ade:
        from trac.eval.breakdowns import aggregate_by_class, aggregate_by_scene_type
        cat_ade = cat_ade_all
        cat_fde = cat_fde_all
        cat_class_ids = torch.cat(all_class_ids)
        metric_tensors = {"ade_xy": cat_ade, "fde_xy": cat_fde}
        per_class = {str(k): v for k, v in aggregate_by_class(metric_tensors, cat_class_ids).items()}
        if all_scene_types:
            per_scene_type = aggregate_by_scene_type(metric_tensors, all_scene_types)


    avg_seven_ch = {k: v / n_batches for k, v in seven_ch_accum.items()}

    record = ResultsRecord(
        split=split,
        model_name=model_name,
        metrics=avg_metrics,
        physics_metrics=avg_physics,
        runtime_metrics=runtime_metrics,
        proxy_metrics=proxy_metrics,
        notes={
            "checkpoint_path": config.get("checkpoint_path", "none"),
            # Self-describing results file: this gate changes max_yaw_rate_radps
            # for every model, including baselines and unprojected rows, so a
            # reader must be able to tell which gate produced a given file's
            # numbers without cross-referencing the config that generated it.
            "yaw_stationary_epsilon": yaw_stationary_epsilon,
        },
        per_class=per_class,
        per_scene_type=per_scene_type,
        seven_channel_metrics=avg_seven_ch,
    )

    if output_path is not None:
        dump_json(output_path, record.to_dict())

    if per_sequence_path is not None:
        _dump_per_sequence(
            per_sequence_path,
            split=split,
            model_name=model_name,
            columns={
                "scene_id": list(all_scene_ids),
                "class_id": _cat_list(all_class_ids, dtype=int),
                "scene_type": list(all_scene_types),
                "steps": _cat_list(all_seq_steps, dtype=int),
                "ade_xy": _cat_list(all_ade),
                "fde_xy": _cat_list(all_fde),
                "mde_xy": _cat_list(all_mde),
                "miss_at_1m": _cat_list(all_miss),
                "rmse_v": _cat_list(all_seq_rmse_v),
                "rmse_theta": _cat_list(all_seq_rmse_theta),
                "max_speed_mps": _cat_list(all_seq_max_speed),
                "max_acceleration_mps2": _cat_list(all_seq_max_accel),
                "max_yaw_rate_radps": _cat_list(all_seq_max_yaw),
                **{
                    f"emissions_{k}": _cat_list(v) for k, v in all_emissions.items()
                },
                **{
                    f"emissions_gt_{k}": _cat_list(v) for k, v in all_emissions_gt.items()
                },
                **{f"safety_{k}": _cat_list(v) for k, v in all_safety.items()},
                **{f"safety_gt_{k}": _cat_list(v) for k, v in all_safety_gt.items()},
            },
        )

    # Every other metric above has been computed and, if requested, written to
    # disk. Only now does an ambiguous-unwrap defect abort the run -- see
    # _check_no_ambiguous_yaw_unwrap and plan section 5.
    _check_no_ambiguous_yaw_unwrap(
        n_ambiguous_yaw_unwrap_steps, model_name=model_name, split=split
    )

    return record


def _cat_list(chunks: list[torch.Tensor], *, dtype: type = float) -> list:
    """Concatenate per-batch tensors into a flat JSON-safe list.

    Args:
        chunks: List of 1D/ND per-batch tensors to flatten and concatenate.
        dtype: Target element conversion type (``int`` or ``float``).

    Returns:
        Flat list of ints, finite floats, or ``None`` for non-finite float values.
    """
    if not chunks:
        return []
    flat = torch.cat([c.reshape(-1) for c in chunks])
    if dtype is int:
        return [int(x) for x in flat.tolist()]
    # inf is a legitimate safety sentinel (no encroachment observed); JSON cannot
    # carry it, so it becomes null rather than silently becoming a huge float.
    return [None if not math.isfinite(x) else float(x) for x in flat.tolist()]


def _dump_per_sequence(
    path: Path,
    *,
    split: str,
    model_name: str,
    columns: dict[str, list],
) -> None:
    """Write the per-sequence evaluation table as columnar JSON.

    Columns whose length does not match the full sequence count are dropped with a warning.

    Args:
        path: Output JSON file path.
        split: Dataset split label.
        model_name: Evaluated model name.
        columns: Mapping of column names to per-sequence value lists.
    """
    lengths = {k: len(v) for k, v in columns.items() if v}
    if not lengths:
        warnings.warn("Per-sequence dump requested but no columns were populated.", stacklevel=2)
        return
    n = max(lengths.values())
    kept = {k: v for k, v in columns.items() if len(v) == n}
    dropped = sorted(set(lengths) - set(kept))
    if dropped:
        warnings.warn(
            f"Per-sequence dump: dropping length-mismatched column(s) {dropped} "
            f"(expected {n}).",
            stacklevel=2,
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(
        path,
        {
            "schema_version": 1,
            "split": split,
            "model_name": model_name,
            "n_sequences": n,
            "columns": kept,
        },
    )
    print(f"[per-sequence] wrote {path} ({n} sequences, {len(kept)} columns)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the TRAC evaluation entry point.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Evaluation entry point for TRAC")
    parser.add_argument("config_path", nargs="?", help="Path to experiment YAML")
    parser.add_argument("--config", dest="config_flag", help="Path to experiment YAML")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None, dest="data_root",
                        help="Override data_root from config")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Override checkpoint_path from config")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to evaluate on (e.g. cuda:0). Default: auto (CUDA if available).")
    parser.add_argument("--smoke", action="store_true", help="Smoke mode: limit to <=2 batches")
    parser.add_argument("--split", type=str, default=None,
                        help="Override the dataset split to evaluate on (default: config's split). "
                             "Use to score a train-split-trained model on val/test.")
    parser.add_argument("--per-sequence-out", type=str, default=None, dest="per_sequence_out",
                        help="Write the per-sequence metric table to this path. Pass 'auto' to "
                             "derive it from --output as <output-stem>_per_sequence.json.")
    return parser.parse_args()


def main() -> None:
    """Parse CLI arguments, run evaluation, and ensure the output JSON is written."""
    args = parse_args()
    config_path = args.config_flag or args.config_path
    if not config_path:
        raise SystemExit("A config path is required via positional argument or --config.")
    config = load_eval_config(config_path)
    if args.checkpoint:
        config["checkpoint_path"] = args.checkpoint
    model_name = str(config["model_name"])
    split = args.split or str(config.get("split", "val"))
    output = Path(args.output or f"artifacts/eval/{model_name}_{split}.json")
    per_sequence_out = args.per_sequence_out
    if per_sequence_out == "auto":
        per_sequence_out = str(output.with_name(f"{output.stem}_per_sequence.json"))
    record = run_evaluation(
        config,
        output_path=output,
        dataset_root=args.data_root,
        smoke=args.smoke,
        split=args.split,
        device=args.device,
        per_sequence_path=Path(per_sequence_out) if per_sequence_out else None,
    )
    if not output.exists():
        # dump_json was not called because output_path was passed; ensure file is written
        dump_json(output, record.to_dict())


if __name__ == "__main__":
    main()
