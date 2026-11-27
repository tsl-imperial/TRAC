# TRAC: Module for utils (src/trac/utils.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import json
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml


def seed_everything(seed: int | None) -> None:
    """Seed Python, NumPy, and PyTorch random number generators.

    Args:
        seed: Random seed value, or None to leave RNG state unchanged.
    """
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assign_device(prefer: str | None = None) -> torch.device:
    """Select an execution device for PyTorch tensors and models.

    Args:
        prefer: Optional preferred device string such as "cpu" or "cuda".

    Returns:
        Selected PyTorch device, falling back to CUDA, MPS, or CPU.
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wrap_to_pi_torch(theta: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians into the interval [-pi, pi).

    Args:
        theta: Angle tensor in radians.

    Returns:
        Tensor of wrapped angles with the same shape as theta.
    """
    return torch.remainder(theta + torch.pi, 2 * torch.pi) - torch.pi


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and verify that its top-level payload is a mapping.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML mapping, or an empty dict if the file is empty.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected mapping in YAML config: {path}")
    return payload


def dump_json(path: str | Path, payload: Any) -> None:
    """Serialize a payload to formatted JSON and write it to disk.

    Args:
        path: Output file path. Parent directories are created if needed.
        payload: Object to convert and write as JSON.
    """
    serializable = to_serializable(payload)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(serializable, indent=2, sort_keys=True), encoding="utf-8")


def to_serializable(value: Any) -> Any:
    """Recursively convert dataclasses, paths, tensors, and arrays to JSON-safe types.

    Args:
        value: Arbitrary Python object to convert.

    Returns:
        JSON-serializable representation of value.
    """
    if is_dataclass(value):
        return to_serializable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Compute a mean over valid elements indicated by a mask tensor.

    Args:
        values: Tensor of numeric values to average.
        mask: Boolean or numeric mask broadcastable to values.
        dim: Optional reduction dimension. Averages over all elements when None.

    Returns:
        Masked mean tensor with denominator clamped to at least 1.0.
    """
    mask_f = mask.to(dtype=values.dtype)
    if dim is None:
        denom = mask_f.sum().clamp_min(1.0)
        return (values * mask_f).sum() / denom
    denom = mask_f.sum(dim=dim).clamp_min(1.0)
    return (values * mask_f).sum(dim=dim) / denom


def ensure_keys(mapping: dict[str, Any], required: Iterable[str]) -> None:
    """Raise a KeyError if any required key is absent from a mapping.

    Args:
        mapping: Dictionary to validate.
        required: Iterable of key names that must be present.
    """
    missing = [key for key in required if key not in mapping]
    if missing:
        raise KeyError(f"Missing required keys: {missing}")


def param_count(model: Any) -> int:
    """Count total parameters in an nn.Module or a dictionary of modules.

    Args:
        model: PyTorch module, nested dictionary of modules, or other object.

    Returns:
        Total number of parameters, or 0 for unsupported object types.
    """
    import torch.nn as nn

    if isinstance(model, dict):
        return sum(param_count(m) for m in model.values())
    if isinstance(model, nn.Module):
        return sum(p.numel() for p in model.parameters())
    return 0
