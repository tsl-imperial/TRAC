# TRAC: Package initialization for eval.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from .breakdowns import (
    TTC_CONFLICT_THRESHOLD_S,
    aggregate_by_class,
    aggregate_by_scene_type,
    aggregate_emissions_by_class,
    aggregate_emissions_by_scene_type,
    aggregate_safety_by_class,
    aggregate_safety_by_scene_type,
    compute_scene_types,
)
from .diagnostics import (
    TimingRecord,
    derived_label_recovery_diagnostics,
    residual_magnitude_summary,
    run_diagnostics,
    time_forward_pass,
    unicycle_heading_residual,
)
from .emissions_vtmicro import aggregate_emissions_proxy, compute_emissions_proxy
from .safety_proxies import compute_safety_proxies

__all__ = [
    "TTC_CONFLICT_THRESHOLD_S",
    "TimingRecord",
    "aggregate_by_class",
    "aggregate_by_scene_type",
    "aggregate_emissions_by_class",
    "aggregate_emissions_by_scene_type",
    "aggregate_emissions_proxy",
    "aggregate_safety_by_class",
    "aggregate_safety_by_scene_type",
    "compute_emissions_proxy",
    "compute_safety_proxies",
    "compute_scene_types",
    "derived_label_recovery_diagnostics",
    "residual_magnitude_summary",
    "run_diagnostics",
    "time_forward_pass",
    "unicycle_heading_residual",
]
