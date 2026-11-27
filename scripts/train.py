# TRAC: Module for train (scripts/train.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as torch_mp
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from trac.models.capacity import (  # re-exported so existing `from scripts.train import ...` sites stay valid
    build_model_from_config,
    _resolve_capacity_config,
    _model_name_to_budget_key,
    _load_saturation_budgets,
    _saturation_budgets_cache,
    _is_stage2_name,
    _stage2_graph_config,
    _BASELINE_NAMES,
    _DETERMINISTIC_BASELINES,
    _TRAINED_BASELINES,
    _DETERMINISTIC_TUNING_KEYS,
    _SATURATION_BUDGETS_PATH,
)
from trac.utils import assign_device, load_yaml, seed_everything

# Avoid "Too many open files" when DataLoader workers + persistent_workers +
# h5py handles share tensors via the default file_descriptor strategy.
try:
    torch_mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


@dataclass(slots=True)
class TrainingPlan:
    config_path: str
    model_name: str
    stage_name: str | None
    optimizer_name: str
    learning_rate: float
    frozen_modules: list[str]
    objective: list[str]


def make_training_plan(config: dict[str, Any]) -> TrainingPlan:
    """Build a ``TrainingPlan`` metadata record from an experiment configuration.

    Args:
        config: Loaded training configuration dictionary.

    Returns:
        Populated ``TrainingPlan`` dataclass instance.
    """
    stage = config.get("stage")
    objective = config.get("objective", [])
    if not isinstance(objective, list):
        objective = [str(objective)]
    return TrainingPlan(
        config_path=str(config.get("_config_path", "")),
        model_name=str(config["model_name"]),
        stage_name=stage,
        optimizer_name=str(config.get("optimizer", {}).get("name", "adam")),
        learning_rate=float(config.get("optimizer", {}).get("lr", 1e-3)),
        frozen_modules=list(config.get("freeze", [])),
        objective=[str(item) for item in objective],
    )


def build_optimizer(model: Any, config: dict[str, Any]) -> torch.optim.Optimizer | None:
    """Construct an Adam optimizer over all trainable parameters of ``model``.

    Args:
        model: PyTorch module, dict of modules, or non-parametric baseline.
        config: Training configuration dictionary containing ``optimizer.lr``.

    Returns:
        Configured ``torch.optim.Adam`` optimizer, or ``None`` if no parameters require grad.
    """
    if isinstance(model, dict):
        params = []
        for module in model.values():
            params.extend(list(module.parameters()))
    else:
        params = list(model.parameters()) if hasattr(model, "parameters") else []
    trainable = [parameter for parameter in params if getattr(parameter, "requires_grad", False)]
    if not trainable:
        return None
    lr = float(config.get("optimizer", {}).get("lr", 1e-3))
    return torch.optim.Adam(trainable, lr=lr)


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Load a training YAML config and record its source path under ``_config_path``.

    Args:
        path: Path to the experiment YAML configuration file.

    Returns:
        Loaded configuration dictionary.
    """
    config = load_yaml(path)
    config["_config_path"] = str(path)
    return config


def write_training_artifacts(
    model: Any,
    plan: TrainingPlan,
    output_dir: Path,
    init_provenance: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write ``training_plan.json`` and ``checkpoint_init.pt`` into ``output_dir``.

    Args:
        model: Initialized (and optionally warm-started) model instance.
        plan: ``TrainingPlan`` metadata dataclass.
        output_dir: Destination run directory.
        init_provenance: Optional warm-start provenance dictionary from ``_apply_init_modules``.

    Returns:
        Dictionary mapping ``"metadata"`` and ``"checkpoint"`` to written file path strings.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "training_plan.json"
    # init_provenance is the init_modules warm-start block (deliverable B). It is
    # merged into the written metadata ONLY when non-None, so the default path
    # writes a byte-identical training_plan.json to before (behaviour-preserving).
    metadata: dict[str, Any] = asdict(plan)
    if init_provenance is not None:
        metadata["init_modules"] = init_provenance
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    checkpoint_path = output_dir / "checkpoint_init.pt"
    if hasattr(model, "state_dict"):
        torch.save({"model_state_dict": model.state_dict(), "training_plan": asdict(plan)}, checkpoint_path)
    else:
        checkpoint_path.write_text(json.dumps({"training_plan": asdict(plan)}, indent=2), encoding="utf-8")
    return {"metadata": str(metadata_path), "checkpoint": str(checkpoint_path)}


def _checkpoint_fingerprint(ckpt_path: Path) -> dict[str, Any]:
    """Compute a content fingerprint of a warm-start checkpoint file.

    The sha256 of the raw file bytes (truncated) is the strong identity; mtime is
    recorded as a weaker fallback field so a stale-upstream re-run is detectable
    even before the hash is recomputed.

    Args:
        ckpt_path: Path to the checkpoint file on disk.

    Returns:
        Dictionary with ``sha256``, ``mtime``, and ``size_bytes``.
    """
    import hashlib

    digest = hashlib.sha256()
    with open(ckpt_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stat = ckpt_path.stat()
    return {
        "sha256": digest.hexdigest()[:16],
        "mtime": stat.st_mtime,
        "size_bytes": stat.st_size,
    }


def _fold_init_modules_fingerprint(data_fingerprint: str, config: dict[str, Any]) -> str:
    """Fold upstream ``init_modules`` checkpoint hashes into the sweep validity key.

    Uses ``config["sweep"]["fingerprint_init_modules"]`` instead of ``config["init_modules"]``
    when present so per-seed warm-start lineages can still share a canonical sweep entry.

    Args:
        data_fingerprint: Base dataset fingerprint string.
        config: Training configuration dictionary.

    Returns:
        Combined 16-character SHA-256 fingerprint, or ``data_fingerprint`` unchanged if no
        upstream checkpoints are configured.
    """
    sweep_cfg = config.get("sweep")
    override_spec = sweep_cfg.get("fingerprint_init_modules") if isinstance(sweep_cfg, dict) else None
    init_spec = override_spec if override_spec else config.get("init_modules")
    if not init_spec or not isinstance(init_spec, dict):
        return data_fingerprint
    import hashlib

    parts = [data_fingerprint]
    for prefix in sorted(init_spec):
        ckpt_path = Path(str(init_spec[prefix]))
        if ckpt_path.exists():
            sha = _checkpoint_fingerprint(ckpt_path)["sha256"]
        else:
            sha = "missing"
        parts.append(f"{prefix}={sha}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _apply_init_modules(model: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    """Warm-start specific submodules from trained checkpoints via ``config["init_modules"]``.

    Enforces exact key matching, completeness over the target prefix, and strict shape
    checks (also supporting standalone single-module checkpoints by re-prefixing bare keys).

    Args:
        model: Freshly constructed model instance to warm-start in place.
        config: Training configuration dictionary containing optional ``init_modules``.

    Returns:
        Provenance dict ``{prefix: {"path": str, "fingerprint": dict}}``, or ``None``
        when ``init_modules`` is absent or empty.
    """
    init_spec = config.get("init_modules")
    if not init_spec:
        return None
    if not hasattr(model, "state_dict") or not hasattr(model, "load_state_dict"):
        raise TypeError("init_modules requires a model with state_dict/load_state_dict.")
    if not isinstance(init_spec, dict):
        raise TypeError(f"init_modules must be a mapping of prefix->checkpoint path, got {type(init_spec)!r}.")

    target_state = model.state_dict()
    merged = dict(target_state)
    provenance: dict[str, Any] = {}

    for prefix, ckpt_path in init_spec.items():
        prefix = str(prefix)
        ckpt_path = Path(str(ckpt_path))
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"init_modules['{prefix}'] points at a missing checkpoint: {ckpt_path}"
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        source_state = ckpt.get("model_state_dict") if isinstance(ckpt, dict) else None
        if source_state is None:
            raise KeyError(
                f"init_modules['{prefix}'] checkpoint {ckpt_path} has no 'model_state_dict' entry."
            )
        key_prefix = f"{prefix}."
        selected = {k: v for k, v in source_state.items() if k.startswith(key_prefix)}
        # Typo guard: a prefix that matches NOTHING in the target is always a mistake.
        target_prefix_keys = [k for k in target_state if k.startswith(key_prefix)]
        if not target_prefix_keys:
            raise KeyError(
                f"init_modules['{prefix}'] matches zero target submodule keys "
                f"(prefix '{key_prefix}' not present in the built model)."
            )
        if not selected:
            # Standalone single-module checkpoint: a Stage-1 save stores BARE keys
            # (encoder.*, residual_head.*, ...) with no submodule namespace, so the
            # namespaced filter above selects nothing. Re-prefix every bare source key
            # into the target namespace. The typo guard above already proved
            # target_prefix_keys is non-empty, so this fires only for a genuine
            # single-module checkpoint, not a wrong prefix. The completeness, exact-key,
            # and shape guards below run unchanged on the re-prefixed set, so an empty,
            # partial, superset, or mis-shaped source still fails loud.
            selected = {key_prefix + k: v for k, v in source_state.items()}
        # Completeness guard: every target parameter under this prefix MUST be present in
        # the checkpoint. A partial checkpoint that covers only some of the prefix keys
        # would leave the rest fresh-initialised (random) yet still pass the strict
        # full-dict load below, silently warm-starting a frozen module only partway. Fail
        # loud instead of leaving an upstream module partially random.
        missing_targets = sorted(set(target_prefix_keys) - set(selected))
        if missing_targets:
            raise KeyError(
                f"init_modules['{prefix}'] checkpoint {ckpt_path} is missing target "
                f"submodule keys {missing_targets} (every parameter under prefix "
                f"'{key_prefix}' must be present so no warm-started module is left "
                f"partially random)."
            )
        for key, src_tensor in selected.items():
            if key not in target_state:
                raise KeyError(
                    f"init_modules['{prefix}'] source key {key!r} from {ckpt_path} has no "
                    f"matching target parameter in the built model."
                )
            tgt_tensor = target_state[key]
            if tuple(src_tensor.shape) != tuple(tgt_tensor.shape):
                raise ValueError(
                    f"init_modules['{prefix}'] shape mismatch for {key!r}: checkpoint "
                    f"{tuple(src_tensor.shape)} != built model {tuple(tgt_tensor.shape)}. A "
                    f"width mismatch between the locked upstream budget and the checkpoint "
                    f"must fail loud rather than silently skip."
                )
            merged[key] = src_tensor
        provenance[prefix] = {
            "path": str(ckpt_path),
            "fingerprint": _checkpoint_fingerprint(ckpt_path),
        }

    # Strict, full-dict load so any unrecorded drift fails loud.
    model.load_state_dict(merged, strict=True)
    return provenance


# Submodule prefixes that each stage FREEZES, mirroring configure_stageN():
#   stage2 -> configure_stage2() freezes module1
#   stage3 -> configure_stage3() freezes module1 + module2
# stage1 freezes nothing and stage4 is a joint fine-tune that freezes nothing, so
# both are out of scope for the warm-start consistency guard.
_STAGE_FROZEN_PREFIXES: dict[str, set[str]] = {
    "stage2": {"module1"},
    "stage3": {"module1", "module2"},
}


def _check_init_freeze_consistency(
    stage: str,
    init_provenance: dict[str, Any] | None,
) -> None:
    """Validate that every module frozen in ``stage`` was warm-started via ``init_modules``.

    No-op when ``init_provenance`` is ``None`` or the stage freezes no submodules.

    Args:
        stage: Resolved training stage name (e.g. ``"stage2"``, ``"stage3"``).
        init_provenance: Warm-start provenance dictionary returned by ``_apply_init_modules``.
    """
    if init_provenance is None:
        return
    frozen = _STAGE_FROZEN_PREFIXES.get(stage)
    if not frozen:
        return
    warm_started = set(init_provenance)
    missing = sorted(frozen - warm_started)
    if missing:
        raise ValueError(
            f"init_modules freeze-consistency violation for {stage}: module(s) {missing} "
            f"are frozen by configure_{stage}() but were not warm-started via init_modules "
            f"(warm-started: {sorted(warm_started)}). Freezing a randomly initialised "
            f"upstream module is never intended in a proxy sweep — add it to init_modules "
            f"or remove the init_modules block."
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the TRAC training and sweep entry point.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Training entry point for TRAC")
    parser.add_argument("config_path", nargs="?", help="Path to experiment YAML")
    parser.add_argument("--config", dest="config_flag", help="Path to experiment YAML")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None, help="Override scene-index source directory")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs from config")
    parser.add_argument(
        "--sweep-cell", action="store_true",
        help="Run ONE lr+batch proxy cell (optimizer.lr + batch_size taken from --config) and "
             "write cell_result.json into --output-dir, for the multi-GPU module dispatcher's "
             "parallel Phase S. Trains the sweep block's proxy_epochs and exits.",
    )
    parser.add_argument(
        "--sweep-commit", metavar="SWEEP_ROOT", default=None,
        help="Read cell_result.json from SWEEP_ROOT/cell_*/, select the winner, and commit it to "
             "swept_hyperparams.yaml with the same fingerprint the full run will check. Exits "
             "nonzero (gate) if no cell produced a usable result.",
    )
    parser.add_argument(
        "--weight-cell", action="store_true",
        help="Run ONE stage-3 constraint-weight proxy cell (constraint_loss weights taken from "
             "--config) and write cell_result.json into --output-dir, for the Module 3 "
             "constraint-weight sweep driver (scripts/sweep_m3_weights.py). Trains "
             "weight_sweep.proxy_epochs and exits.",
    )
    parser.add_argument("--smoke", action="store_true", help="Smoke mode: cap epochs=1, <=2 batches/stage")
    parser.add_argument(
        "--sweep-only",
        action="store_true",
        help=(
            "Run the lr+batch sweep for the sweeping seed and commit it to "
            "swept_hyperparams.yaml, then EXIT without the full training run. The Phase 4 "
            "dispatcher uses this to commit every seed-0 sweep before any full run starts; "
            "later runs inherit. A fast no-op when a valid entry already exists."
        ),
    )
    return parser.parse_args()


def _stage_from_plan(plan: TrainingPlan, config: dict[str, Any]) -> str:
    """Resolve the training stage string from ``plan`` and ``config``.

    Args:
        plan: ``TrainingPlan`` metadata dataclass.
        config: Training configuration dictionary.

    Returns:
        Stage identifier (``"stage1"``, ``"stage2"``, ``"stage3"``, ``"stage4"``, or ``"baseline"``).
    """
    stage = plan.stage_name or config.get("stage")
    if stage:
        return str(stage)
    model_name = plan.model_name
    if model_name == "module1_stage1":
        return "stage1"
    if _is_stage2_name(model_name):
        return "stage2"
    if model_name in {"module123_stage3", "module123_stage3_projected", "full_cascade_finetune", "full_cascade_finetune_projected"}:
        return "stage3"
    return "baseline"


def _ade_loss(pred_xy: torch.Tensor, target_xy: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Compute masked average displacement error loss between predicted and target xy positions.

    Args:
        pred_xy: Predicted positions tensor of shape ``[B, T, 2]``.
        target_xy: Ground-truth positions tensor of shape ``[B, T, 2]``.
        mask: Optional boolean/numeric validity mask of shape ``[B, T]``.

    Returns:
        Scalar mean displacement error tensor.
    """
    diff = torch.linalg.norm(pred_xy - target_xy, dim=-1)
    if mask is not None:
        mask_f = mask.to(dtype=diff.dtype)
        return (diff * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    return diff.mean()


def _build_dataloader(config: dict[str, Any], data_root: str, device: torch.device,
                      *, split: str | None = None, shuffle: bool = True,
                      num_workers: int | None = None,
                      persistent_workers: bool | None = None) -> DataLoader:
    """Construct an ``EntryExitDataset`` DataLoader for training or validation.

    Args:
        config: Experiment configuration dictionary.
        data_root: Dataset artifact root directory path.
        device: Target Torch device (used to default ``pin_memory``).
        split: Optional dataset split overriding ``config["split"]``.
        shuffle: Whether to shuffle samples each epoch.
        num_workers: Optional worker count override.
        persistent_workers: Optional override for DataLoader ``persistent_workers``.

    Returns:
        Configured PyTorch ``DataLoader``.
    """
    from trac.data.collate import collate_entry_exit_batch
    from trac.data.entry_exit_dataset import (
        DEFAULT_EGO_HORIZON_S,
        EntryExitDataset,
        resolve_artifact_root,
    )

    source, ts_default, cp_default = resolve_artifact_root(data_root)
    # Point the shared geometric-adjacency L2 cache under the data root so the prior-crossing
    # test is computed once ever and reused across every sweep cell, seed, and run. setdefault
    # so an explicit LOT_GEO_ADJ_CACHE_DIR (including an empty value to opt out) always wins.
    os.environ.setdefault(
        "LOT_GEO_ADJ_CACHE_DIR", os.path.join(data_root, "cache", "geometric_adjacency")
    )
    track_store_dir = config.get("track_store_dir") or ts_default
    context_prior_dir = config.get("context_prior_dir") or cp_default
    dataset = EntryExitDataset(
        source,
        track_store_dir=track_store_dir,
        load_context=bool(config.get("inputs", {}).get("use_context", True)),
        context_prior_dir=context_prior_dir,
        split=split if split is not None else config.get("split"),
        splits_dir=config.get("splits_dir", "artifacts/splits"),
        max_ego_duration_s=config.get("max_ego_duration_s", DEFAULT_EGO_HORIZON_S),
    )
    batch_size = int(config.get("batch_size", 128))
    num_workers = int(config.get("num_workers", 16)) if num_workers is None else int(num_workers)
    pin_memory = bool(config.get("pin_memory", device.type == "cuda"))
    loader_kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_entry_exit_batch,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = (
            bool(config.get("persistent_workers", True))
            if persistent_workers is None else bool(persistent_workers)
        )
    return DataLoader(dataset, **loader_kwargs)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Copy a collated batch dictionary and move its tensor fields to ``device``.

    Args:
        batch: Collated batch dictionary from ``DataLoader``.
        device: Target Torch device.

    Returns:
        Shallow-copied batch dictionary with tensor entries moved to ``device``.
    """
    moved = dict(batch)
    for key in (
        "ego_prior_xy",
        "ego_positions_xy",
        "ego_mask",
        "dt",
        "ego_seq_length",
        "ego_static_features",
        "context_priors_xy",
        "context_positions_xy",
        "context_masks",
        "context_static_features",
        "context_t_entry_ego_relative",
        "context_agent_mask",
    ):
        value = moved.get(key)
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
    return moved


def _constraint_weights_from_config(config: dict[str, Any]) -> Any:
    """Build a ``ConstraintWeights`` instance from ``config["constraint_loss"]``.

    Args:
        config: Training configuration dictionary.

    Returns:
        Configured ``ConstraintWeights`` dataclass instance.
    """
    from trac.losses.physics_regularization import ConstraintWeights

    constraint_loss = config.get("constraint_loss", {}) or {}
    return ConstraintWeights(
        equality=float(constraint_loss.get("equality_weight", 1.0)),
        inequality=float(constraint_loss.get("inequality_weight", 1.0)),
        deviation=float(constraint_loss.get("deviation_weight", 1.0)),
        smoothness=float(constraint_loss.get("smoothness_weight", 0.0)),
        constraint_multiplier=float(constraint_loss.get("constraint_multiplier", 1.0)),
        ade=float(constraint_loss.get("ade_weight", 1.0)),
    )


def _constraint_bounds_from_config(config: dict[str, Any]) -> dict:
    """Extract kinematic constraint bounds from ``config["constraint_loss"]``.

    Args:
        config: Training configuration dictionary.

    Returns:
        Dictionary with ``v_min``, ``v_max``, ``a_max``, and ``omega_max`` floats.
    """
    constraint_loss = config.get("constraint_loss", {}) or {}
    return {
        "v_min": float(constraint_loss.get("v_min", 0.0)),
        "v_max": float(constraint_loss.get("v_max", 30.0)),
        "a_max": float(constraint_loss.get("a_max", 5.0)),
        "omega_max": float(constraint_loss.get("omega_max", float(torch.pi / 4))),
    }


def _compute_batch_loss(
    model: Any,
    batch: dict[str, Any],
    stage: str,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run the stage-appropriate forward pass and compute the training loss and components.

    Args:
        model: Model or baseline instance being trained/evaluated.
        batch: Device-resident collated batch dictionary.
        stage: Training stage string (``"stage1"``..``"stage4"`` or ``"baseline"``).
        config: Training configuration dictionary.

    Returns:
        Tuple of ``(loss_tensor, scalar_component_metrics_dict)``.
    """
    ego_prior_xy = batch["ego_prior_xy"]
    ego_positions_xy = batch["ego_positions_xy"]
    ego_mask = batch["ego_mask"]
    dt_batch = batch["dt"]
    dt_scalar = float(dt_batch.float().mean().item())
    ego_static_features = batch.get("ego_static_features")
    if not isinstance(ego_static_features, torch.Tensor):
        ego_static_features = None

    # Context now arrives dense-collated as [B, A, L, *] tensors plus a per-agent
    # mask and per-agent ego-relative entry offsets, so it flows straight into the
    # cascade. When the batch has no context agents (A == 0) hand the model None so
    # it takes the empty-context path. Padded agents are inert: their per-timestep
    # masks are all-False, so Module 1 masks them out and Module 2 never makes them
    # graph-present.
    context_priors_xy = batch.get("context_priors_xy")
    context_masks = batch.get("context_masks")
    context_static_features = batch.get("context_static_features")
    context_t_entry_ego_relative = batch.get("context_t_entry_ego_relative")
    scene_ids = batch.get("scene_id")
    if not (
        isinstance(context_priors_xy, torch.Tensor)
        and context_priors_xy.ndim == 4
        and context_priors_xy.shape[1] > 0
    ):
        context_priors_xy = None
        context_masks = None
        context_static_features = None
        context_t_entry_ego_relative = None

    if stage == "stage1":
        out = model(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=context_priors_xy,
            context_masks=context_masks,
            ego_static_features=ego_static_features,
            context_static_features=context_static_features,
        )
        loss = _ade_loss(out["corrected_ego_xy"], ego_positions_xy, ego_mask)
        return loss, {"ade_xy": float(loss.detach().cpu()), "total": float(loss.detach().cpu())}

    if stage == "stage2":
        out = model(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=context_priors_xy,
            context_masks=context_masks,
            context_t_entry_ego_relative=context_t_entry_ego_relative,
            dt=dt_scalar,
            ego_static_features=ego_static_features,
            context_static_features=context_static_features,
            scene_ids=scene_ids,
        )
        loss = _ade_loss(out["corrected_ego_xy"], ego_positions_xy, ego_mask)
        return loss, {"ego_ade_xy": float(loss.detach().cpu()), "total": float(loss.detach().cpu())}

    if stage == "stage3":
        from trac.losses.physics_regularization import stage3_objective
        from trac.models.endpoint_residual_model import Module12Cascade
        from trac.models.state_derivation import derive_4d_state_from_positions

        module12 = Module12Cascade(model.module1, model.module2)
        module12_out = module12(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=context_priors_xy,
            context_masks=context_masks,
            context_t_entry_ego_relative=context_t_entry_ego_relative,
            dt=dt_scalar,
            ego_static_features=ego_static_features,
            context_static_features=context_static_features,
            scene_ids=scene_ids,
        )
        reference_state = derive_4d_state_from_positions(
            module12_out["corrected_ego_xy"], mask=ego_mask, dt=dt_scalar
        )
        module3_out = model.module3(reference_state, mask=ego_mask)
        smoothed_state = module3_out["smoothed_state"]
        k = int(config.get("k_boundary_exclusion", 2))
        weights = _constraint_weights_from_config(config)
        bounds = _constraint_bounds_from_config(config)
        components = stage3_objective(
            smoothed_state,
            reference_state,
            mask=ego_mask,
            k_boundary_exclusion=k,
            dt=dt_scalar,
            weights=weights,
            bounds=bounds,
        )
        loss = components["total"]
        metrics = {key: float(value.detach().cpu()) for key, value in components.items()}
        # Weight-independent report metric for the constraint-weight sweep: ADE of the
        # smoothed positions against ground truth. Deliberately NOT named ade_xy /
        # ego_ade_xy so _sweep_val_ade keeps selecting the lr+batch sweep on "total".
        with torch.no_grad():
            smoothed_ade = _ade_loss(smoothed_state[..., :2], ego_positions_xy, ego_mask)
        metrics["smoothed_ade_xy"] = float(smoothed_ade.detach().cpu())
        return loss, metrics

    if stage == "stage4":
        from trac.losses.physics_regularization import stage4_objective
        from trac.models.endpoint_residual_model import Module12Cascade
        from trac.models.state_derivation import derive_4d_state_from_positions, derive_kinematic_state

        module12 = Module12Cascade(model.module1, model.module2)
        module12_out = module12(
            ego_prior_xy,
            ego_mask=ego_mask,
            context_priors_xy=context_priors_xy,
            context_masks=context_masks,
            context_t_entry_ego_relative=context_t_entry_ego_relative,
            dt=dt_scalar,
            ego_static_features=ego_static_features,
            context_static_features=context_static_features,
            scene_ids=scene_ids,
        )
        # Diagnostic only (2026-07-22 decision): M2's own xy ADE, no-grad so it never
        # feeds the objective or the backward graph. Reported so the M2->M3 delta stays
        # visible even though the objective now anchors on the FINAL cascade output.
        with torch.no_grad():
            m2_ade_xy = _ade_loss(module12_out["corrected_ego_xy"], ego_positions_xy, ego_mask)
        reference_state = derive_4d_state_from_positions(
            module12_out["corrected_ego_xy"], mask=ego_mask, dt=dt_scalar
        )
        module3_out = model.module3(reference_state, mask=ego_mask)
        regularized_state = module3_out["smoothed_state"]
        # Data anchor is the FINAL (post-envelope Module 3) output, not the M2 output:
        # deviation-from-input is gone from stage4_objective, so this ADE is what
        # keeps the joint fine-tune from drifting off the ground truth.
        final_ade_xy = _ade_loss(regularized_state[..., :2], ego_positions_xy, ego_mask)
        k = int(config.get("k_boundary_exclusion", 2))
        weights = _constraint_weights_from_config(config)
        bounds = _constraint_bounds_from_config(config)
        components = stage4_objective(
            final_ade_xy,
            regularized_state,
            mask=ego_mask,
            k_boundary_exclusion=k,
            dt=dt_scalar,
            weights=weights,
            bounds=bounds,
        )
        components["m2_ade_xy"] = m2_ade_xy
        # Optional auxiliary seven-channel supervision
        aux_cfg = config.get("auxiliary_seven_channel_supervision", {}) or {}
        aux_weight = float(aux_cfg.get("weight", 0.0))
        if aux_weight > 0.0:
            from trac.losses.physics_regularization import boundary_exclusion_mask
            from trac.models.dataset_alignment import auxiliary_seven_channel_supervision
            target_7d = derive_kinematic_state(ego_positions_xy, mask=ego_mask, dt=dt_scalar)
            # Boundary ax/ay come from biased one-sided stencils, so the MSE is
            # restricted to the interior with the same k as the constraint terms,
            # while the 7D mapping still differentiates over the full valid sequence.
            aux_loss = auxiliary_seven_channel_supervision(
                regularized_state,
                target_7d,
                mask=ego_mask,
                supervision_mask=boundary_exclusion_mask(ego_mask, k_boundary_exclusion=k),
                weights=aux_cfg.get("per_channel_weights"),
                dt=dt_scalar,
            )
            components["total"] = components["total"] + aux_weight * aux_loss
            components["auxiliary_seven_channel_supervision"] = aux_loss
        loss = components["total"]
        return loss, {key: float(value.detach().cpu()) for key, value in components.items()}

    model_name = config.get("model_name", "")

    # Trained baselines (dict-contract forward, gradient-bearing ADE loss).
    # The baseline adapters consume dense context as [B, A, T, 2] with an
    # agent-validity mask and mean-pool over present agents; they do not run the
    # interaction graph, so the per-agent entry offset is intentionally not passed.
    if stage == "baseline" and (
        model_name.startswith("trajectron_pp_")
        or model_name.startswith("mtrajrec_")
        or model_name == "residual_mlp"
        or model_name == "transformer_interp"
    ):
        adapter_batch = {
            "ego_prior_xy": ego_prior_xy,
            "ego_mask": ego_mask,
            "ego_positions_xy": ego_positions_xy,
            "context_prior_xy": context_priors_xy,
            "context_mask": context_masks,
            "ego_static_features": ego_static_features,
            "context_static_features": context_static_features,
        }
        out = model(adapter_batch)
        ade = _ade_loss(out["positions_xy"], ego_positions_xy, ego_mask)
        if model_name.startswith("trajectron_pp_"):
            kl_weight = float(config.get("cvae", {}).get("kl_weight", 0.01))
            kl = model.cvae_kl()
            loss = ade + kl_weight * kl
            return loss, {"ade_xy": float(ade.detach().cpu()), "cvae_kl": float(kl.detach().cpu()), "total": float(loss.detach().cpu())}
        loss = ade
        return loss, {"ade_xy": float(ade.detach().cpu()), "total": float(loss.detach().cpu())}

    # Deterministic baselines: no training, single no_grad forward pass.
    if stage == "baseline" and model_name == "minimum_jerk":
        with torch.no_grad():
            out = model({"ego_prior_xy": ego_prior_xy, "ego_mask": ego_mask})
            ade = _ade_loss(out["positions_xy"], ego_positions_xy, ego_mask)
        zero = torch.zeros((), device=ego_prior_xy.device, dtype=ego_prior_xy.dtype, requires_grad=True)
        return zero, {"ade_xy": float(ade.detach().cpu()), "total": float(ade.detach().cpu())}

    if stage == "baseline" and model_name == "kalman":
        with torch.no_grad():
            out = model({"ego_prior_xy": ego_prior_xy, "ego_mask": ego_mask})
            ade = _ade_loss(out["positions_xy"], ego_positions_xy, ego_mask)
        zero = torch.zeros((), device=ego_prior_xy.device, dtype=ego_prior_xy.dtype, requires_grad=True)
        return zero, {"ade_xy": float(ade.detach().cpu()), "total": float(ade.detach().cpu())}

    if stage == "baseline" and model_name == "prior_only":
        # PriorOnlyBaseline is a dataclass with predict(), not an nn.Module.
        # Its prediction IS the prior, so compute ADE directly on the prior.
        with torch.no_grad():
            ade = _ade_loss(ego_prior_xy, ego_positions_xy, ego_mask)
        zero = torch.zeros((), device=ego_prior_xy.device, dtype=ego_prior_xy.dtype, requires_grad=True)
        return zero, {"ade_xy": float(ade.detach().cpu()), "total": float(ade.detach().cpu())}

    raise NotImplementedError(
        f"_compute_batch_loss has no branch for stage={stage!r} model_name={model_name!r}"
    )


def _configure_for_stage(model: Any, stage: str) -> None:
    """Apply stage-specific parameter freezing and train/eval mode to ``model``.

    Args:
        model: Constructed model or baseline instance.
        stage: Training stage name (``"stage1"``..``"stage4"`` or ``"baseline"``).
    """
    if stage == "stage1":
        if hasattr(model, "train"):
            model.train()
        return
    if stage == "stage2":
        if hasattr(model, "configure_stage2"):
            model.configure_stage2()
        if hasattr(model, "train"):
            model.train()
        return
    if stage == "stage3":
        if hasattr(model, "configure_stage3"):
            model.configure_stage3()
        if hasattr(model, "train"):
            model.train()
        return
    if stage == "stage4":
        if hasattr(model, "configure_stage4"):
            model.configure_stage4()
        if hasattr(model, "train"):
            model.train()
        return
    if hasattr(model, "eval"):
        model.eval()


def _save_checkpoint(model: Any, plan: TrainingPlan, epoch: int, output_dir: Path,
                     filename: str | None = None,
                     provenance: dict[str, Any] | None = None,
                     init_provenance: dict[str, Any] | None = None) -> Path:
    """Persist a training checkpoint with plan metadata and optional provenance blocks.

    Args:
        model: Trained model instance.
        plan: ``TrainingPlan`` metadata dataclass.
        epoch: Completed epoch number recorded in the checkpoint.
        output_dir: Directory where the checkpoint file is written.
        filename: Optional explicit filename (defaults to ``checkpoint_epoch{epoch:04d}.pt``).
        provenance: Optional swept-hyperparameter provenance dict.
        init_provenance: Optional ``init_modules`` warm-start provenance dict.

    Returns:
        Path to the written checkpoint file.
    """
    checkpoint_path = output_dir / (filename or f"checkpoint_epoch{epoch:04d}.pt")
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "training_plan": asdict(plan),
        "epoch": epoch,
    } if hasattr(model, "state_dict") else {"training_plan": asdict(plan), "epoch": epoch}
    # provenance is the swept-hparams block (slice 3b). Merged only when non-None,
    # so the default path writes the exact same dict as before (behaviour-preserving).
    if provenance is not None:
        payload["swept_hparams"] = provenance
    # init_provenance is the init_modules warm-start block (deliverable B). Merged
    # only when non-None, so the no-init path writes the exact same dict as before.
    if init_provenance is not None:
        payload["init_modules"] = init_provenance
    if hasattr(model, "state_dict"):
        torch.save(payload, checkpoint_path)
    else:
        checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return checkpoint_path


def _append_log(log_path: Path, entry: dict[str, Any]) -> None:
    """Append an epoch log entry to a JSON array file on disk.

    Args:
        log_path: Path to ``train_log.json``.
        entry: Epoch metrics dictionary to append.
    """
    if log_path.exists():
        existing = json.loads(log_path.read_text(encoding="utf-8"))
        if not isinstance(existing, list):
            existing = [existing]
    else:
        existing = []
    existing.append(entry)
    log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def _evaluate_epoch(
    model: Any,
    val_loader: DataLoader,
    stage: str,
    config: dict[str, Any],
    device: torch.device,
    smoke_cap: int | None,
) -> dict[str, float]:
    """Run a no-grad pass over the validation loader and return averaged loss components.

    Used to drive early stopping on a held-out metric instead of the training loss. Runs in
    eval mode (dropout off, CVAE uses its MAP path); the caller restores train mode after.

    Args:
        model: Model instance to evaluate.
        val_loader: Validation ``DataLoader``.
        stage: Training stage identifier.
        config: Training configuration dictionary.
        device: Torch device for batch evaluation.
        smoke_cap: Optional maximum number of validation batches (smoke mode).

    Returns:
        Dictionary of validation loss component averages.
    """
    if hasattr(model, "eval"):
        model.eval()
    components_acc: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if smoke_cap is not None and batch_idx >= smoke_cap:
                break
            batch = _move_batch_to_device(batch, device)
            _, components = _compute_batch_loss(model, batch, stage, config)
            for key, value in components.items():
                components_acc.setdefault(key, []).append(float(value))
    return {key: (sum(vals) / len(vals)) if vals else 0.0 for key, vals in components_acc.items()}


def run_training(
    model: Any,
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    device: torch.device,
    output_dir: Path,
    *,
    num_epochs: int,
    smoke_batch_cap: int | None = None,
    provenance: dict[str, Any] | None = None,
    init_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train ``model`` for up to ``num_epochs`` with validation early stopping and checkpointing.

    Owns stage freezing, optimizer creation, dataloaders, early stopping, ``train_log.json``,
    ``train_timing.json`` (outside ``_sweep`` dirs), and copying the best/final checkpoint
    to ``checkpoint.pt``.

    Args:
        model: Model or baseline instance to train.
        plan: ``TrainingPlan`` metadata dataclass.
        config: Training configuration dictionary.
        data_root: Dataset artifact root directory path.
        device: Target Torch device.
        output_dir: Run output directory for logs and checkpoints.
        num_epochs: Maximum number of training epochs.
        smoke_batch_cap: Optional cap on batches per epoch for smoke runs.
        provenance: Optional swept-hyperparameter provenance block attached to checkpoints.
        init_provenance: Optional warm-start provenance block attached to checkpoints.

    Returns:
        Summary dict containing ``best_val_metrics``, ``final_epoch``, ``best_ckpt_path``,
        ``stopped_early``, and ``total_train_time_s``.
    """
    stage = _stage_from_plan(plan, config)
    is_deterministic_baseline = plan.model_name in _DETERMINISTIC_BASELINES

    # Configure stage-specific freezing BEFORE building the optimizer.
    _configure_for_stage(model, stage)

    if hasattr(model, "to"):
        model.to(device)

    optimizer = None if is_deterministic_baseline else build_optimizer(model, config)

    dataloader = _build_dataloader(config, data_root, device)
    save_every = int(config.get("save_every", 10))
    log_path = output_dir / "train_log.json"

    # Early stopping: monitor a HELD-OUT VAL metric (es_metric, default "total"), not the
    # training loss. A val loader is built for trained models only (es disabled for
    # deterministic baselines); the best-on-val checkpoint becomes the final checkpoint.pt.
    es_cfg = config.get("early_stopping", {}) or {}
    es_enabled = bool(es_cfg.get("enabled", True)) and not is_deterministic_baseline
    es_patience = int(es_cfg.get("patience", 5))
    es_min_delta = float(es_cfg.get("min_delta", 1e-4))
    es_metric = str(es_cfg.get("metric", "total"))
    best_value = float("inf")
    best_val_metrics: dict[str, float] = {}
    epochs_since_improve = 0
    stopped_early = False
    best_ckpt_path: Path | None = None
    # Lightweight val loader (capped, non-persistent workers): it runs once per epoch and is
    # not throughput-critical, and a second 16-worker persistent loader alongside the train
    # loader risks the /dev/shm "received 0 items of ancdata" failure on context-loading cells.
    val_loader = (
        _build_dataloader(
            config, data_root, device, split="val", shuffle=False,
            num_workers=min(4, int(config.get("num_workers", 16))),
            persistent_workers=False,
        )
        if es_enabled else None
    )

    bar_label = f"{plan.model_name}/{stage}"
    epoch_bar = tqdm(
        range(num_epochs),
        desc=f"[train {bar_label}] epochs",
        total=num_epochs,
        unit="epoch",
        dynamic_ncols=True,
    )
    train_start = time.perf_counter()
    for epoch in epoch_bar:
        epoch_start = time.perf_counter()
        if hasattr(model, "train"):
            model.train()
        epoch_components: dict[str, list[float]] = {}
        num_batches = 0

        batch_bar = tqdm(
            dataloader,
            desc=f"epoch {epoch + 1}/{num_epochs}",
            leave=False,
            unit="batch",
            dynamic_ncols=True,
        )
        for batch_idx, batch in enumerate(batch_bar):
            if smoke_batch_cap is not None and batch_idx >= smoke_batch_cap:
                break
            batch = _move_batch_to_device(batch, device)

            if optimizer is not None:
                optimizer.zero_grad()

            loss, components = _compute_batch_loss(model, batch, stage, config)

            if optimizer is not None and loss.requires_grad:
                loss.backward()
                optimizer.step()

            for key, value in components.items():
                epoch_components.setdefault(key, []).append(float(value))
            num_batches += 1
            if "total" in components:
                batch_bar.set_postfix(total=f"{float(components['total']):.4f}")
        batch_bar.close()

        averaged = {
            key: (sum(values) / len(values)) if values else 0.0
            for key, values in epoch_components.items()
        }
        log_entry = {
            "epoch": epoch,
            "num_batches": num_batches,
            "stage": stage,
            "metrics": averaged,
        }
        if val_loader is not None:
            val_averaged = _evaluate_epoch(model, val_loader, stage, config, device, smoke_batch_cap)
            log_entry["val_metrics"] = val_averaged
            if hasattr(model, "train"):
                model.train()  # restore train mode after the no_grad eval pass
            current_value = float(val_averaged.get(es_metric, float("nan")))
            metric_split = "val"
        else:
            current_value = float(averaged.get(es_metric, float("nan")))
            metric_split = "train"
        if es_enabled and current_value == current_value:  # not nan
            if current_value < best_value - es_min_delta:
                best_value = current_value
                best_val_metrics = dict(val_averaged) if val_loader is not None else dict(averaged)
                epochs_since_improve = 0
                best_ckpt_path = _save_checkpoint(
                    model, plan, epoch + 1, output_dir, filename="checkpoint_best.pt",
                    provenance=provenance, init_provenance=init_provenance,
                )
            else:
                epochs_since_improve += 1
            log_entry["early_stopping"] = {
                "metric": es_metric,
                "metric_split": metric_split,
                "best": best_value,
                "patience": es_patience,
                "epochs_since_improve": epochs_since_improve,
            }
        log_entry["epoch_time_s"] = time.perf_counter() - epoch_start
        _append_log(log_path, log_entry)
        epoch_bar.set_postfix({k: f"{v:.4f}" for k, v in averaged.items() if isinstance(v, float)})
        tqdm.write(f"[train] epoch={epoch} batches={num_batches} metrics={averaged}")

        if save_every > 0 and (epoch + 1) % save_every == 0 and not config.get("_smoke"):
            _save_checkpoint(model, plan, epoch + 1, output_dir)

        if es_enabled and epochs_since_improve >= es_patience:
            tqdm.write(
                f"[train] early stopping at epoch {epoch} "
                f"(no improvement in '{es_metric}' for {es_patience} epochs; best={best_value:.6f})"
            )
            stopped_early = True
            break

    epoch_bar.close()
    final_epoch = (epoch + 1) if stopped_early else num_epochs
    total_train_time_s = time.perf_counter() - train_start
    final_ckpt_path = _save_checkpoint(
        model, plan, final_epoch, output_dir,
        provenance=provenance, init_provenance=init_provenance,
    )
    # checkpoint.pt = the best-on-val checkpoint when val early stopping ran, else the final
    # trained state (deterministic baselines / early stopping disabled). Eval scripts always
    # load checkpoint.pt, so this is the state they see.
    best_for_eval = best_ckpt_path if best_ckpt_path is not None else final_ckpt_path
    shutil.copyfile(best_for_eval, output_dir / "checkpoint.pt")

    # train_timing.json is written ONLY for real (non-sweep-trial) runs. Sweep trial
    # cells live under <seed_dir>/_sweep/cell_<i>, so a sidecar there would let an
    # operator misread a short proxy-epoch timing as a full-run timing.
    if output_dir.parent.name != "_sweep":
        (output_dir / "train_timing.json").write_text(
            json.dumps(
                {
                    "total_train_time_s": total_train_time_s,
                    "num_epochs_run": final_epoch,
                    "stopped_early": stopped_early,
                },
                indent=2,
            )
        )

    return {
        "best_val_metrics": best_val_metrics,
        "final_epoch": final_epoch,
        "best_ckpt_path": str(best_ckpt_path) if best_ckpt_path is not None else None,
        "stopped_early": stopped_early,
        "total_train_time_s": total_train_time_s,
    }


# ---------------------------------------------------------------------------
# First-seed lr + batch sweep (slice 3b). The orchestration lives here in
# train.py, not in hp_sweep.py, so the parent import graph stays acyclic: the
# only hp_sweep -> train coupling is the probe subprocess, which imports
# scripts.train inside the child process only.
# ---------------------------------------------------------------------------

_SWEPT_HPARAMS_PATH = "configs/calibration/swept_hyperparams.yaml"
_FIRST_SWEEP_SEED = 0  # seed 0 is the designated sweeping seed (dispatcher seed-0-first)


def _sweep_enabled(config: dict[str, Any], model_name: str) -> bool:
    """Return whether the lr+batch hyperparameter sweep is enabled for this run.

    Inert when no ``sweep`` block is present, forced false for deterministic baselines
    and smoke mode, and default-true once a ``sweep`` block is present.

    Args:
        config: Training configuration dictionary.
        model_name: Experiment model name string.

    Returns:
        True if the lr+batch sweep should be active.
    """
    if model_name in _DETERMINISTIC_BASELINES or config.get("_smoke"):
        return False
    sweep_cfg = config.get("sweep")
    if sweep_cfg is None:
        return False
    return bool(sweep_cfg.get("enabled", True))


def _sweep_action(
    config: dict[str, Any],
    model_name: str,
    *,
    is_first_seed: bool,
    has_valid_entry: bool,
) -> str:
    """Resolve the lr+batch sweep action (``skip``, ``inherit``, ``fire``, or ``block``).

    Args:
        config: Training configuration dictionary.
        model_name: Experiment model name string.
        is_first_seed: Whether this run's seed is the designated sweeping seed.
        has_valid_entry: Whether a fingerprint-matching swept entry already exists.

    Returns:
        Action string: ``"skip"``, ``"inherit"``, ``"fire"``, or ``"block"``.
    """
    if not _sweep_enabled(config, model_name):
        return "skip"
    if has_valid_entry:
        return "inherit"
    if is_first_seed:
        return "fire"
    return "block"


def _capacity_guard_violated(config: dict[str, Any]) -> bool:
    """Check whether ``use_saturation_budget`` is enabled while the resolved budget is empty.

    Args:
        config: Training configuration dictionary.

    Returns:
        True if ``use_saturation_budget`` is set and ``_resolve_capacity_config`` is empty.
    """
    return bool(config.get("use_saturation_budget")) and not _resolve_capacity_config(config)


# Cascade sub-budget knobs each stage REQUIRES once use_saturation_budget is set. The shared
# per_method.cascade block holds M1 hidden_dim plus m2_hidden_dim and m3_hidden_dim together,
# so once M1's hidden_dim is locked the block is non-empty and _capacity_guard_violated
# (whole-block-empty) can no longer catch a still-null per-knob sub-budget. This per-knob set
# names the sub-keys each cascade stage must have filled before a satbudget run is meaningful.
_STAGE3_BUDGET_NAMES = {
    "module123_stage3", "module123_stage3_projected",
    "full_cascade_finetune", "full_cascade_finetune_projected",
}


def _missing_satbudget_knobs(config: dict[str, Any]) -> list[str]:
    """Return required cascade sub-budget knobs that are still null in ``saturation_budgets.yaml``.

    Args:
        config: Training configuration dictionary.

    Returns:
        List of missing required knob names (empty if not using saturation budgets or all set).
    """
    if not config.get("use_saturation_budget"):
        return []
    model_name = str(config.get("model_name", ""))
    if model_name == "module1_stage1":
        required: tuple[str, ...] = ("hidden_dim",)
    elif _is_stage2_name(model_name):
        required = ("m2_hidden_dim",)
    elif model_name in _STAGE3_BUDGET_NAMES:
        required = ("m2_hidden_dim", "m3_hidden_dim")
    else:
        return []
    resolved = _resolve_capacity_config(config)
    return [knob for knob in required if knob not in resolved]


# Config-absent default for the precision policy. bf16 gives TF32 backend flags plus
# Module 2 scoped bf16 autocast. Set precision fp32 in a config to reproduce the
# pre-policy byte-identical behaviour.
_DEFAULT_PRECISION = "bf16"


def _apply_precision_policy(precision: str, device: torch.device) -> None:
    """Validate the precision policy and enable CUDA TF32 flags when configured.

    Accepted values are ``"fp32"`` (no-op), ``"tf32"``, and ``"bf16"`` (default).

    Args:
        precision: Precision mode string from config.
        device: Resolved Torch device for the training run.
    """
    if precision not in {"fp32", "tf32", "bf16"}:
        raise ValueError(
            f"Unsupported precision value {precision!r}. Allowed values are "
            f"\"fp32\" (no-op), \"tf32\", and \"bf16\" (the default)."
        )
    if precision in {"tf32", "bf16"} and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _configure_bf16_autocast(model: Any, precision: str) -> bool:
    """Enable per-block bf16 autocast on Module 2 when ``precision == "bf16"``.

    Args:
        model: Constructed model instance (checked for a ``SpatioTemporalInteractionBlock``
            ``module2`` attribute).
        precision: Precision policy string.

    Returns:
        True if ``model.module2.bf16_autocast`` was enabled, False otherwise.
    """
    from trac.models.spatiotemporal_interaction import SpatioTemporalInteractionBlock

    m2 = getattr(model, "module2", None)
    if precision == "bf16" and isinstance(m2, SpatioTemporalInteractionBlock):
        m2.bf16_autocast = True
        print(
            f"[precision] bf16 autocast enabled on module2 ({type(model).__name__})",
            flush=True,
        )
        return True
    if precision == "bf16":
        print(
            f"[precision] bf16 requested but {type(model).__name__} has no "
            f"SpatioTemporalInteractionBlock module2, degrading to tf32 only",
            flush=True,
        )
    return False


def _sweep_val_ade(result: dict[str, Any]) -> float:
    """Extract the held-out validation selection metric from a ``run_training`` result.

    Args:
        result: Summary dictionary returned by ``run_training``.

    Returns:
        Validation ``ade_xy``, ``ego_ade_xy``, or ``total`` scalar, or ``inf`` if absent.
    """
    metrics = result.get("best_val_metrics") or {}
    for key in ("ade_xy", "ego_ade_xy", "total"):
        if key in metrics:
            return float(metrics[key])
    return float("inf")


def _wandb_log_sweep_cell(model_name: str, stage: str, lr: float, batch_size: int, val_ade: float) -> None:
    """Best-effort Weights & Biases logging for a single lr+batch sweep cell.

    Args:
        model_name: Experiment model name.
        stage: Training stage name.
        lr: Candidate learning rate.
        batch_size: Candidate batch size.
        val_ade: Achieved validation selection metric.
    """
    try:
        import wandb

        if getattr(wandb, "run", None) is not None:
            wandb.log({
                "sweep/model": model_name,
                "sweep/stage": stage,
                "sweep/lr": lr,
                "sweep/batch": batch_size,
                "sweep/val_ade_xy": val_ade,
            })
    except Exception as exc:  # noqa: BLE001 - wandb is strictly best-effort
        print(f"[sweep] wandb logging skipped ({exc!r})", flush=True)


def _run_lr_batch_sweep(
    model_name: str,
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    device: torch.device,
    output_dir: Path,
    *,
    fingerprint: str | None,
) -> Any:
    """Run the exhaustive lr x batch grid at the proxy budget and persist the winner.

    Trial cells train into quarantined ``<output_dir>/_sweep/cell_<i>/`` scratch
    dirs with ``provenance=None`` so the dispatcher skip sentinel
    ``<output_dir>/checkpoint.pt`` is never written by a trial.

    Args:
        model_name: Experiment model name.
        plan: ``TrainingPlan`` metadata dataclass.
        config: Training configuration dictionary.
        data_root: Dataset artifact root directory path.
        device: Target Torch device.
        output_dir: Parent run directory where ``_sweep/`` scratch cells are placed.
        fingerprint: Validity fingerprint stored alongside the committed entry.

    Returns:
        Selected ``hp_sweep.SweepResult`` instance.
    """
    from trac.calibration import hp_sweep

    sweep_cfg = config.get("sweep") or {}
    proxy_epochs = int(sweep_cfg.get("proxy_epochs", 15))
    candidates = sweep_cfg.get("batch_candidates") or list(hp_sweep.DEFAULT_BATCH_CANDIDATES)
    margin_frac = float(sweep_cfg.get("margin_frac", 0.90))
    scan_k = int(sweep_cfg.get("probe_batch_scan_k", 8))
    stage = _stage_from_plan(plan, config)
    lr_grid = sweep_cfg.get("lr_grid") or hp_sweep.lr_grid_for(stage)

    feasible = hp_sweep.feasible_batches(
        config, data_root, device, candidates, margin_frac=margin_frac, scan_k=scan_k
    )
    print(
        f"[sweep] {model_name}/{stage}: feasible_batches={feasible} lr_grid={lr_grid} "
        f"proxy_epochs={proxy_epochs}",
        flush=True,
    )

    sweep_root = output_dir / "_sweep"
    cell_results: list[dict[str, Any]] = []
    for index, (lr, batch_size) in enumerate(itertools.product(lr_grid, feasible)):
        cell_config = copy.deepcopy(config)
        optimizer_cfg = dict(cell_config.get("optimizer") or {})
        optimizer_cfg["lr"] = lr
        optimizer_cfg.setdefault("name", "adam")
        cell_config["optimizer"] = optimizer_cfg
        cell_config["batch_size"] = batch_size
        cell_config["sweep"] = {"enabled": False}  # trial cells never recurse into a sweep
        cell_dir = sweep_root / f"cell_{index}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        cell_model = build_model_from_config(cell_config)
        _configure_bf16_autocast(cell_model, str(cell_config.get("precision", _DEFAULT_PRECISION)))
        # D1 warm-start the frozen upstream on the sweep cell too, matching the full-train
        # path. Without this the proxy sweep would freeze a randomly initialised upstream and
        # would select lr+batch on the wrong dynamics. No-op when init_modules is absent, so
        # the no-init sweep path stays byte-identical. The freeze-consistency guard keeps the
        # sweep and full-train paths in agreement on validity (a stage that will freeze a
        # module not warm-started raises here exactly as it does on the full path).
        cell_init_provenance = _apply_init_modules(cell_model, cell_config)
        _check_init_freeze_consistency(stage, cell_init_provenance)
        cell_plan = make_training_plan(cell_config)
        result = run_training(
            cell_model, cell_plan, cell_config, data_root, device, cell_dir,
            num_epochs=proxy_epochs, smoke_batch_cap=None, provenance=None,
        )
        val_ade = _sweep_val_ade(result)
        cell_results.append({"lr": lr, "batch": batch_size, "val_ade_xy": val_ade})
        if (config.get("wandb") or {}).get("enabled"):
            _wandb_log_sweep_cell(model_name, stage, lr, batch_size, val_ade)
        print(f"[sweep] cell {index}: lr={lr} batch={batch_size} val_ade_xy={val_ade:.6f}", flush=True)

    selected = hp_sweep.select_best(
        cell_results,
        lr_grid=list(lr_grid),
        proxy_epochs=proxy_epochs,
        device=str(device),
        feasible_batch=list(feasible),
        fingerprint_source="build_summary.json",
    )
    key = hp_sweep.persistence_key(model_name, stage)
    hp_sweep.write_entry(_SWEPT_HPARAMS_PATH, key, hp_sweep.entry_from_result(selected), fingerprint)
    print(
        f"[sweep] {model_name}/{stage}: selected lr={selected.lr} batch={selected.batch_size} "
        f"val_ade_xy={selected.selected_val_ade:.6f} -> wrote {_SWEPT_HPARAMS_PATH}[{key}]",
        flush=True,
    )
    return selected


def _sweep_fingerprint(config: dict[str, Any], data_root: str) -> str | None:
    """Compute the sweep-entry validity fingerprint from dataset and upstream checkpoints.

    Args:
        config: Training configuration dictionary.
        data_root: Dataset artifact root directory path.

    Returns:
        Combined 16-character fingerprint string, or ``None`` if unavailable.
    """
    from trac.calibration import hp_sweep
    from trac.data.entry_exit_dataset import resolve_artifact_root

    _source, ts_default, _cp = resolve_artifact_root(data_root)
    track_store_dir = config.get("track_store_dir") or ts_default
    splits_dir = config.get("splits_dir", "artifacts/splits")
    return _fold_init_modules_fingerprint(hp_sweep.data_fingerprint(track_store_dir, splits_dir), config)


def _run_distributed_sweep_cell(
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one lr+batch proxy cell and write ``cell_result.json`` into ``output_dir``.

    Warm-starts any configured upstream modules, trains for ``sweep.proxy_epochs``,
    and records the held-out validation metric for the distributed sweep committer.

    Args:
        plan: ``TrainingPlan`` metadata dataclass.
        config: Per-cell training configuration dictionary.
        data_root: Dataset artifact root directory path.
        device: Target Torch device.
        output_dir: Quarantined output directory for this proxy cell.

    Returns:
        Dictionary containing ``lr``, ``batch``, and ``val_ade_xy``.
    """
    missing = _missing_satbudget_knobs(config)
    if missing:
        raise SystemExit(
            f"[sweep-cell] REFUSE: required cascade sub-budget knob(s) {missing} are still null "
            f"for {config.get('model_name')!r}. Lock the budget before sweeping at the locked capacity."
        )
    sweep_cfg = config.get("sweep") or {}
    proxy_epochs = int(sweep_cfg.get("proxy_epochs", 15))
    lr = float((config.get("optimizer") or {}).get("lr"))
    batch_size = int(config["batch_size"])
    stage = _stage_from_plan(plan, config)

    cell_config = copy.deepcopy(config)
    cell_config["sweep"] = {"enabled": False}  # a cell never recurses into a sweep
    cell_model = build_model_from_config(cell_config)
    _configure_bf16_autocast(cell_model, str(cell_config.get("precision", _DEFAULT_PRECISION)))
    cell_provenance = _apply_init_modules(cell_model, cell_config)
    _check_init_freeze_consistency(stage, cell_provenance)
    cell_plan = make_training_plan(cell_config)
    result = run_training(
        cell_model, cell_plan, cell_config, data_root, device, output_dir,
        num_epochs=proxy_epochs, smoke_batch_cap=None, provenance=None,
    )
    val_ade = _sweep_val_ade(result)
    cell_result = {"lr": lr, "batch": batch_size, "val_ade_xy": val_ade}
    (output_dir / "cell_result.json").write_text(json.dumps(cell_result), encoding="utf-8")
    print(
        f"[sweep-cell] {plan.model_name}/{stage}: lr={lr} batch={batch_size} "
        f"val_ade_xy={val_ade:.6f} -> {output_dir / 'cell_result.json'}",
        flush=True,
    )
    return cell_result


def _run_weight_sweep_cell(
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one Stage 3 or Stage 4 constraint-weight proxy cell and write ``cell_result.json``.

    Warm-starts the upstream modules, trains for ``weight_sweep.proxy_epochs``, and
    records the best validation unweighted loss components for the sweep driver.

    Args:
        plan: ``TrainingPlan`` metadata dataclass.
        config: Per-cell training configuration dictionary with pinned constraint weights.
        data_root: Dataset artifact root directory path.
        device: Target Torch device.
        output_dir: Output directory where ``cell_result.json`` and artifacts are written.

    Returns:
        Dictionary containing ``weights``, ``val_metrics``, and ``proxy_epochs``.
    """
    stage = _stage_from_plan(plan, config)
    if stage not in {"stage3", "stage4"}:
        raise SystemExit(
            f"[weight-cell] REFUSE: the constraint-weight sweep supports stage3/stage4 only, "
            f"got {stage!r} for model {plan.model_name!r}."
        )
    missing = _missing_satbudget_knobs(config)
    if missing:
        raise SystemExit(
            f"[weight-cell] REFUSE: required cascade sub-budget knob(s) {missing} are still null "
            f"for {config.get('model_name')!r}. Lock the capacity before sweeping weights at it."
        )
    proxy_epochs = int((config.get("weight_sweep") or {}).get("proxy_epochs", 10))
    weights = _constraint_weights_from_config(config)

    cell_config = copy.deepcopy(config)
    cell_config["sweep"] = {"enabled": False}  # a cell never runs the lr+batch sweep
    cell_model = build_model_from_config(cell_config)
    _configure_bf16_autocast(cell_model, str(cell_config.get("precision", _DEFAULT_PRECISION)))
    cell_provenance = _apply_init_modules(cell_model, cell_config)
    _check_init_freeze_consistency(stage, cell_provenance)
    cell_plan = make_training_plan(cell_config)
    result = run_training(
        cell_model, cell_plan, cell_config, data_root, device, output_dir,
        num_epochs=proxy_epochs, smoke_batch_cap=None, provenance=None,
    )
    best = {key: float(value) for key, value in (result.get("best_val_metrics") or {}).items()}
    weights_recorded = {
        "equality_weight": weights.equality,
        "inequality_weight": weights.inequality,
    }
    if stage == "stage3":
        weights_recorded["deviation_weight"] = weights.deviation
        weight_desc = f"w_eq={weights.equality} w_ineq={weights.inequality} w_dev={weights.deviation}"
    else:  # stage4: no deviation term, ade_weight is the swept knob
        weights_recorded["ade_weight"] = weights.ade
        weight_desc = f"w_eq={weights.equality} w_ineq={weights.inequality} w_ade={weights.ade}"
    cell_result = {
        "weights": weights_recorded,
        "val_metrics": best,
        "proxy_epochs": proxy_epochs,
    }
    (output_dir / "cell_result.json").write_text(json.dumps(cell_result), encoding="utf-8")
    print(
        f"[weight-cell] {plan.model_name}/{stage}: {weight_desc} "
        f"val={{{', '.join(f'{k}={v:.6f}' for k, v in sorted(best.items()))}}} "
        f"-> {output_dir / 'cell_result.json'}",
        flush=True,
    )
    return cell_result


def _commit_distributed_sweep(
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    sweep_root: str,
) -> None:
    """Aggregate distributed sweep cells under ``sweep_root`` and commit the winner.

    Reads every ``sweep_root/cell_*/cell_result.json``, selects the lowest-val-ADE
    winner via ``hp_sweep.select_best``, and writes it to ``swept_hyperparams.yaml``
    with the validity fingerprint. Raises ``SystemExit`` if no cell succeeded.

    Args:
        plan: ``TrainingPlan`` metadata dataclass.
        config: Training configuration dictionary.
        data_root: Dataset artifact root directory path.
        sweep_root: Directory containing ``cell_*/cell_result.json`` outputs.
    """
    from trac.calibration import hp_sweep

    sweep_root_path = Path(sweep_root)
    cell_results: list[dict[str, Any]] = []
    for cell_dir in sorted(sweep_root_path.glob("cell_*")):
        result_path = cell_dir / "cell_result.json"
        if not result_path.exists():
            continue
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            val_ade = float(payload["val_ade_xy"])
        except (ValueError, TypeError, KeyError, OSError):
            continue
        if val_ade != val_ade or val_ade in (float("inf"), float("-inf")):
            continue  # drop NaN / inf cells (a diverged or crashed proxy)
        cell_results.append({"lr": float(payload["lr"]), "batch": int(payload["batch"]), "val_ade_xy": val_ade})

    if not cell_results:
        raise SystemExit(
            f"[sweep-commit] REFUSE: no usable cell_result.json under {sweep_root_path} (every "
            f"sweep cell OOM'd, diverged, or crashed). Not committing and not training. Inspect "
            f"the Phase S logs and re-run."
        )

    stage = _stage_from_plan(plan, config)
    sweep_cfg = config.get("sweep") or {}
    selected = hp_sweep.select_best(
        cell_results,
        lr_grid=sweep_cfg.get("lr_grid") or hp_sweep.lr_grid_for(stage),
        proxy_epochs=int(sweep_cfg.get("proxy_epochs", 15)),
        device="cuda",
        feasible_batch=sorted({c["batch"] for c in cell_results}),
        fingerprint_source="build_summary.json",
    )
    fingerprint = _sweep_fingerprint(config, data_root)
    key = hp_sweep.persistence_key(plan.model_name, stage)
    hp_sweep.write_entry(_SWEPT_HPARAMS_PATH, key, hp_sweep.entry_from_result(selected), fingerprint)
    print(
        f"[sweep-commit] {plan.model_name}/{stage}: {len(cell_results)} cell(s) -> selected "
        f"lr={selected.lr} batch={selected.batch_size} val_ade_xy={selected.selected_val_ade:.6f} "
        f"-> wrote {_SWEPT_HPARAMS_PATH}[{key}]",
        flush=True,
    )


def _maybe_resolve_sweep(
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any] | None:
    """Run or inherit the lr+batch sweep and inject selected values into ``config`` in place.

    Args:
        plan: ``TrainingPlan`` metadata dataclass.
        config: Training configuration dictionary (mutated in place on inherit/fire).
        data_root: Dataset artifact root directory path.
        device: Target Torch device.
        output_dir: Run output directory for scratch sweep cells.

    Returns:
        Provenance dictionary to attach to checkpoints, or ``None`` when no sweep applies.
    """
    if config.get("sweep") is None or not _sweep_enabled(config, plan.model_name):
        return None

    from trac.calibration import hp_sweep

    fingerprint = _sweep_fingerprint(config, data_root)

    key = hp_sweep.persistence_key(plan.model_name, _stage_from_plan(plan, config))
    entry = hp_sweep.load_entry(_SWEPT_HPARAMS_PATH, key)
    has_valid = hp_sweep.is_entry_valid(entry, fingerprint)
    # The sweeping seed defaults to 0 and is overridable via sweep.first_seed. The Phase 4
    # dispatcher sets first_seed to SEEDS[0] in each per-seed config, so train.py and the
    # dispatcher agree on which seed sweeps even when SEEDS does not start at 0.
    sweep_cfg = config.get("sweep") or {}
    first_seed = int(sweep_cfg.get("first_seed", _FIRST_SWEEP_SEED))
    is_first_seed = int(config.get("seed", first_seed) or 0) == first_seed

    action = _sweep_action(
        config, plan.model_name, is_first_seed=is_first_seed, has_valid_entry=has_valid
    )
    if action == "block":
        raise SystemExit(
            f"[train] sweep enabled for {key} seed {config.get('seed')} but no valid "
            f"swept_hyperparams.yaml entry. Either seed 0 has not produced the swept lr+batch "
            f"yet (run it first, then re-run this seed), or this seed's init_modules upstream "
            f"does not match the committed sweep fingerprint (e.g. a per-seed warm-start "
            f"lineage that diverges from the sweep's canonical upstream -- see "
            f"config['sweep']['fingerprint_init_modules'] to pin the validity key to the "
            f"canonical upstream independent of this seed's actual warm-start)."
        )
    if action == "inherit":
        lr = float(entry["lr"])
        batch_size = int(entry["batch_size"])
        config.setdefault("optimizer", {})["lr"] = lr
        config["batch_size"] = batch_size
        print(f"[train] inherited swept hparams for {key}: lr={lr} batch={batch_size}", flush=True)
        return {
            "lr": lr, "batch_size": batch_size,
            "proxy_epochs": entry.get("proxy_epochs"),
            "data_fingerprint": fingerprint, "source": "inherited",
        }
    if action == "fire":
        selected = _run_lr_batch_sweep(
            plan.model_name, plan, config, data_root, device, output_dir, fingerprint=fingerprint
        )
        config.setdefault("optimizer", {})["lr"] = selected.lr
        config["batch_size"] = selected.batch_size
        return {
            "lr": selected.lr, "batch_size": selected.batch_size,
            "proxy_epochs": selected.proxy_epochs,
            "data_fingerprint": fingerprint, "source": "swept",
        }
    return None


def _run_sweep_only(
    plan: TrainingPlan,
    config: dict[str, Any],
    data_root: str,
    device: torch.device,
    output_dir: Path,
) -> bool:
    """Run and commit the lr+batch sweep for the sweeping seed without full training.

    Idempotent no-op when sweeping is disabled, a valid entry already exists, or the
    current seed is not the designated sweeping seed.

    Args:
        plan: ``TrainingPlan`` metadata dataclass.
        config: Training configuration dictionary.
        data_root: Dataset artifact root directory path.
        device: Target Torch device.
        output_dir: Run output directory for scratch sweep cells.

    Returns:
        True if the sweep grid was executed, False on any no-op path.
    """
    if config.get("sweep") is None or not _sweep_enabled(config, plan.model_name):
        print(
            f"[sweep-only] {plan.model_name}: no sweep block or sweep disabled; nothing to do.",
            flush=True,
        )
        return False

    _missing = _missing_satbudget_knobs(config)
    if _missing:
        raise SystemExit(
            f"[sweep-only] REFUSE: use_saturation_budget:true but required cascade sub-budget "
            f"knob(s) {_missing} are still null in per_method.cascade for model "
            f"{plan.model_name!r}. Sweeping lr+batch at a default-fallback capacity would commit "
            f"the wrong hyperparameters. Lock the named sub-key(s) in saturation_budgets.yaml first."
        )

    from trac.calibration import hp_sweep

    fingerprint = _sweep_fingerprint(config, data_root)

    key = hp_sweep.persistence_key(plan.model_name, _stage_from_plan(plan, config))
    entry = hp_sweep.load_entry(_SWEPT_HPARAMS_PATH, key)
    if hp_sweep.is_entry_valid(entry, fingerprint):
        print(
            f"[sweep-only] {key}: valid swept entry already present; skipping sweep (no-op).",
            flush=True,
        )
        return False

    sweep_cfg = config.get("sweep") or {}
    first_seed = int(sweep_cfg.get("first_seed", _FIRST_SWEEP_SEED))
    is_first_seed = int(config.get("seed", first_seed) or 0) == first_seed
    if not is_first_seed:
        print(
            f"[sweep-only] {key}: seed {config.get('seed')} is not the sweeping seed "
            f"({first_seed}); nothing to sweep here.",
            flush=True,
        )
        return False

    _run_lr_batch_sweep(
        plan.model_name, plan, config, data_root, device, output_dir, fingerprint=fingerprint
    )
    return True


def main() -> None:
    """Parse CLI arguments and run training, distributed sweep cells, or sweep commitment."""
    args = parse_args()
    config_path = args.config_flag or args.config_path
    if not config_path:
        raise SystemExit("A config path is required via positional argument or --config.")
    config = load_training_config(config_path)
    seed_everything(config.get("seed"))
    requested_device = args.device or config.get("device")
    device = assign_device(requested_device)
    # Match ANY cuda request, not the literal "cuda" alone: every dispatcher path passes an
    # indexed device ("cuda:0"), which the old equality check missed, so a run whose CUDA init
    # failed silently fell back to CPU and ground on for days at ~100x the wall clock. A CPU
    # fallback is never what a caller asking for cuda wants; refuse instead of degrading.
    if str(requested_device or "").startswith("cuda") and device.type != "cuda":
        raise SystemExit(
            f"[train] --device {requested_device} requested but torch.cuda.is_available() is False. "
            "Refusing to fall back to CPU. Driver/PyTorch mismatch — check `python -c \"import torch; "
            "print(torch.version.cuda, torch.cuda.is_available())\"`, confirm the interpreter is the "
            "TRAC env, and reinstall a torch build that matches your driver "
            "(e.g. `pip install --index-url https://download.pytorch.org/whl/cu121 torch`)."
        )
    print(
        f"[train] device={device} | torch={torch.__version__} | cuda_runtime={torch.version.cuda} | "
        f"cuda_available={torch.cuda.is_available()} | gpus={torch.cuda.device_count()}",
        flush=True,
    )

    # The precision policy validates the config key and sets backend flags before any
    # model building or training. Raises ValueError for unknown values so misconfigured
    # runs fail fast. The config-absent default is bf16 (_DEFAULT_PRECISION). A config
    # that sets precision fp32 never touches torch.backends and reproduces pre-policy
    # behaviour byte for byte.
    precision = str(config.get("precision", _DEFAULT_PRECISION))
    _apply_precision_policy(precision, device)

    # Distributed sweep modes (multi-GPU module dispatcher Phase S). Dispatched BEFORE the
    # full-train build so a sweep cell builds exactly its own cell model and the committer
    # builds nothing. A sweep cell trains one lr+batch proxy into --output-dir; the committer
    # aggregates the cells and gates training on a usable result.
    if args.sweep_cell or args.sweep_commit or args.weight_cell:
        data_root = args.data_root or config.get("data_root")
        if not data_root:
            raise SystemExit("[train] --sweep-cell/--sweep-commit/--weight-cell require --data-root.")
        plan = make_training_plan(config)
        output_dir = Path(args.output_dir or f"artifacts/train/{plan.model_name}_{plan.stage_name or 'run'}")
        if args.sweep_cell:
            output_dir.mkdir(parents=True, exist_ok=True)
            _run_distributed_sweep_cell(plan, config, data_root, device, output_dir)
        elif args.weight_cell:
            output_dir.mkdir(parents=True, exist_ok=True)
            _run_weight_sweep_cell(plan, config, data_root, device, output_dir)
        else:
            _commit_distributed_sweep(plan, config, data_root, args.sweep_commit)
        return

    if args.epochs is not None:
        config["num_epochs"] = int(args.epochs)
    if args.smoke:
        config["num_epochs"] = 1
        config["_smoke"] = True
        # Smoke consumes <=2 batches per stage, so multi-worker prefetch buys nothing
        # and is actively harmful. The file_system sharing strategy maps one /dev/shm
        # tensor per shared array, and with context loading (Stage 2+) the startup
        # prefetch burst (num_workers * prefetch_factor * batch_size samples) exceeds
        # vm.max_map_count, so mmap fails with ENOMEM. Force single-process loading so
        # the smoke stays a pure pipeline-correctness gate regardless of host tuning.
        config["num_workers"] = 0
    model = build_model_from_config(config)
    _configure_bf16_autocast(model, precision)
    if _capacity_guard_violated(config):
        raise SystemExit(
            "[train] REFUSE: use_saturation_budget:true but the resolved capacity is empty "
            "(saturation_budgets.yaml holds null placeholders for this method). Fill the budget "
            "from Phase 3.9 and lock it BEFORE training or sweeping lr at the locked capacity. "
            "Mirrors the Phase 4 dispatcher REFUSE."
        )
    _missing = _missing_satbudget_knobs(config)
    if _missing:
        raise SystemExit(
            f"[train] REFUSE: use_saturation_budget:true but required cascade sub-budget knob(s) "
            f"{_missing} are still null in per_method.cascade for model "
            f"{config.get('model_name')!r}. The shared cascade block is non-empty (M1 hidden_dim "
            f"is locked), so the empty-block guard does not catch this. Lock the named sub-key(s) "
            f"in saturation_budgets.yaml before training or sweeping at the locked capacity."
        )
    plan = make_training_plan(config)
    # Warm-start (deliverable B): copy trained submodule weights from upstream
    # checkpoints into the freshly built model BEFORE the stage freeze is applied,
    # so a frozen upstream module carries trained (not random-init) weights. This
    # runs after build_model_from_config + the capacity guard and BEFORE
    # write_training_artifacts, so checkpoint_init.pt reflects the WARM-STARTED
    # weights. A no-op (returns None) when init_modules: is absent. The stage-aware
    # consistency guard then raises if a module frozen for this stage was not
    # warm-started (configure_stageN freezes the loaded modules later at train time).
    init_provenance = _apply_init_modules(model, config)
    _check_init_freeze_consistency(_stage_from_plan(plan, config), init_provenance)
    output_dir = Path(args.output_dir or f"artifacts/train/{plan.model_name}_{plan.stage_name or 'run'}")
    write_training_artifacts(model, plan, output_dir, init_provenance=init_provenance)

    data_root = args.data_root or config.get("data_root")
    if not data_root:
        print(
            "[train] WARNING: no data_root provided in config or via --data-root; "
            "skipping training loop. Wrote training plan + initial checkpoint only."
        )
        return

    # Sweep-only mode (Phase 4 dispatcher Phase S): commit the swept lr+batch for the
    # sweeping seed and EXIT, so every method's sweep lands BEFORE any full run starts.
    # Leaves no top-level checkpoint.pt, so the training phase still sees the cell as
    # untrained and runs it (then inheriting the entry committed here).
    if args.sweep_only:
        _run_sweep_only(plan, config, data_root, device, output_dir)
        return

    # First-seed lr+batch sweep (slice 3b): on a first seed with no valid entry,
    # run the grid into quarantined scratch dirs and inject the winner; later seeds
    # inherit. Returns the provenance block attached ONLY to the post-sweep full run.
    provenance = _maybe_resolve_sweep(plan, config, data_root, device, output_dir)
    if provenance is not None:
        # The sweep injected new lr/batch into config, so rebuild the plan and refresh the
        # training-plan artifact. Otherwise the checkpoint metadata (training_plan.learning_rate)
        # would report the pre-sweep learning rate even though training uses the swept one.
        plan = make_training_plan(config)
        write_training_artifacts(model, plan, output_dir, init_provenance=init_provenance)

    num_epochs = int(config.get("num_epochs", 100))
    smoke_batch_cap = 2 if config.get("_smoke") else None
    result = run_training(
        model, plan, config, data_root, device, output_dir,
        num_epochs=num_epochs, smoke_batch_cap=smoke_batch_cap, provenance=provenance,
        init_provenance=init_provenance,
    )
    print(
        f"[train] total_train_time_s={result.get('total_train_time_s', float('nan')):.2f} "
        f"({plan.model_name})",
        flush=True,
    )


if __name__ == "__main__":
    main()
