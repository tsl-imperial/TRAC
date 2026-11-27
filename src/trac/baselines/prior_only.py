# TRAC: Module for prior only (src/trac/baselines/prior_only.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from trac.priors.lanelet_bezier_prior import ROUTED_PRIOR_TYPES


@dataclass
class PriorOnlyBaseline:
    route_match_failures: list[dict[str, Any]] = field(default_factory=list)

    def predict(self, scene_record: Mapping[str, Any]) -> dict[str, Any]:
        """Return the ego route prior directly and log non-routed fallbacks.

        Args:
            scene_record: Scene mapping containing ``scene_id``, ``map_id``,
                ``ego_prior_xy``, and ``lanelet_metadata``.

        Returns:
            Prediction dictionary containing ``scene_id``, ``prediction_xy``,
            ``prior_type``, and ``lanelet_metadata``.
        """
        lanelet_metadata = dict(scene_record.get("lanelet_metadata", {}))
        prior_type = lanelet_metadata.get("prior_type", "unknown")
        if prior_type not in ROUTED_PRIOR_TYPES:
            self.route_match_failures.append(
                {
                    "scene_id": scene_record.get("scene_id"),
                    "map_id": scene_record.get("map_id"),
                    "prior_type": prior_type,
                    "reason": lanelet_metadata.get("reason", "unknown"),
                }
            )
        return {
            "scene_id": scene_record.get("scene_id"),
            "prediction_xy": scene_record.get("ego_prior_xy", []),
            "prior_type": prior_type,
            "lanelet_metadata": lanelet_metadata,
        }

    def predict_many(self, scene_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Run prior-only prediction across a sequence of scene records.

        Args:
            scene_records: Sequence of scene mappings to evaluate.

        Returns:
            List of prediction dictionaries corresponding to ``scene_records``.
        """
        return [self.predict(record) for record in scene_records]

    def failure_summary(self) -> dict[str, int]:
        """Summarise recorded route-match failures grouped by reason.

        Returns:
            Mapping from failure reason string to occurrence count.
        """
        summary: dict[str, int] = {}
        for failure in self.route_match_failures:
            reason = str(failure.get("reason", "unknown"))
            summary[reason] = summary.get(reason, 0) + 1
        return summary
