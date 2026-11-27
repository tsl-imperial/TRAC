# TRAC: Module for registry (src/trac/baselines/registry.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from functools import partial
from typing import Any, Callable

from .kalman import KalmanBaseline
from .minimum_jerk import MinimumJerkBaseline
from .mtrajrec_adapter import MTrajRecAdapter
from .residual_mlp import ResidualMLPBaseline
from .trajectron_pp_adapter import TrajectronPPAdapter
from .transformer_interp import TransformerInterpBaseline

try:
    from .prior_only import PriorOnlyBaseline
except Exception:  # pragma: no cover - Plan 3 may populate later.
    PriorOnlyBaseline = None  # type: ignore[assignment]


BASELINE_REGISTRY: dict[str, Callable[[], object]] = {
    "minimum_jerk": MinimumJerkBaseline,
    "residual_mlp": ResidualMLPBaseline,
    "trajectron_pp_strict": partial(TrajectronPPAdapter, input_mode="strict"),
    "trajectron_pp_native": partial(TrajectronPPAdapter, input_mode="native"),
    "mtrajrec_strict": partial(MTrajRecAdapter, input_mode="strict"),
    "mtrajrec_native": partial(MTrajRecAdapter, input_mode="native"),
    "transformer_interp": TransformerInterpBaseline,
    "kalman": KalmanBaseline,
}

if PriorOnlyBaseline is not None:
    BASELINE_REGISTRY["prior_only"] = PriorOnlyBaseline


def build_baseline(name: str, **kwargs: Any) -> Any:
    """Instantiate a registered baseline model by name.

    Args:
        name: Registered baseline key in ``BASELINE_REGISTRY``.
        **kwargs: Keyword arguments forwarded to the baseline constructor.

    Returns:
        Instantiated baseline model object.
    """
    try:
        factory = BASELINE_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unknown baseline: {name}") from exc
    return factory(**kwargs)
