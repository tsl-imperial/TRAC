# TRAC: Module for results schema (src/trac/reporting/results_schema.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ResultsRecord:
    split: str
    model_name: str
    schema_version: str = "1.1.0"
    # Intentionally free-form: additive paper metrics are carried here and
    # consumers should fail loud on required missing keys, not unknown extras.
    metrics: dict[str, float] = field(default_factory=dict)
    physics_metrics: dict[str, float] = field(default_factory=dict)
    runtime_metrics: dict[str, float] = field(default_factory=dict)
    proxy_metrics: dict[str, float] = field(default_factory=dict)
    case_ids: list[str] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)
    per_class: dict[str, Any] | None = None
    per_scene_type: dict[str, Any] | None = None
    seven_channel_metrics: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert this ``ResultsRecord`` into a plain JSON-serializable dictionary.

        Returns:
            Dictionary copy of all schema fields and metric maps.
        """
        return {
            "split": self.split,
            "model_name": self.model_name,
            "schema_version": self.schema_version,
            "metrics": dict(self.metrics),
            "physics_metrics": dict(self.physics_metrics),
            "runtime_metrics": dict(self.runtime_metrics),
            "proxy_metrics": dict(self.proxy_metrics),
            "case_ids": list(self.case_ids),
            "notes": dict(self.notes),
            "per_class": self.per_class,
            "per_scene_type": self.per_scene_type,
            "seven_channel_metrics": self.seven_channel_metrics,
        }
