# TRAC: US-003 / D3: the SELECTED interaction-graph family must thread through BOTH the.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""US-003 / D3: the SELECTED interaction-graph family must thread through BOTH the
Stage 2 AND the Stage 3 cascade builds.

Before this fix the stage3/finetune build in capacity.py never read config["graph"], so
Stage 3 always built Module 2 with graph_mode == spatiotemporal_distance regardless of a
geometric_static / spatiotemporal_ttc winner. These CPU-only tests lock that:
  1. module123_stage3 with NO graph block stays byte-identical (graph_mode ==
     spatiotemporal_distance AND default param count == 60168).
  2. module123_stage3 WITH graph: {type: <family>} builds Module 2 with that graph_mode.
  3. the stage2 distance variant default param count (34884) regression still holds.
  4. _compose_cell_config lifts a grid point's "graph" key to cfg["graph"], NOT cfg["model"].
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from trac.models.capacity import build_model_from_config


# Locked default counts (must match tests/test_capacity_wiring_m2_m3.py).
_LOCKED_STAGE3 = 60168
_LOCKED_STAGE2_DIST = 34884


def _param_count(model: nn.Module) -> int:
    """Count the total number of parameters in a PyTorch module.

    Args:
        model: Neural network module to inspect.

    Returns:
        Total scalar parameter count across all tensors in ``model``.
    """
    return sum(p.numel() for p in model.parameters())


def _build_stage3(graph_block: dict[str, Any] | None = None) -> Any:
    """Build a Stage 3 cascade model with an optional graph configuration block.

    Args:
        graph_block: Optional dictionary assigned to ``cfg["graph"]``.

    Returns:
        Instantiated Stage 3 cascade model.
    """
    cfg: dict[str, Any] = {"model_name": "module123_stage3"}
    if graph_block is not None:
        cfg["graph"] = graph_block
    return build_model_from_config(cfg)


# ─── 1. byte-identical lock: no graph block -> default mode + locked param count ──


def test_stage3_no_graph_block_is_byte_identical() -> None:
    """Verify that omitting graph config preserves default mode and parameter count."""
    model = _build_stage3()
    assert model.module2.config.graph_mode == "spatiotemporal_distance"
    assert _param_count(model) == _LOCKED_STAGE3


# ─── 2. selected graph family threads through stage3 ─────────────────────────


def test_stage3_threads_spatiotemporal_ttc() -> None:
    """Verify that Stage 3 threads spatiotemporal_ttc into Module 2."""
    model = _build_stage3({"type": "spatiotemporal_ttc"})
    assert model.module2.config.graph_mode == "spatiotemporal_ttc"


def test_stage3_threads_geometric_static() -> None:
    """Verify that Stage 3 threads geometric_static into Module 2."""
    model = _build_stage3({"type": "geometric_static"})
    assert model.module2.config.graph_mode == "geometric_static"


def test_stage3_threads_spatiotemporal_distance() -> None:
    """Verify that Stage 3 threads spatiotemporal_distance into Module 2."""
    model = _build_stage3({"type": "spatiotemporal_distance"})
    assert model.module2.config.graph_mode == "spatiotemporal_distance"


# ─── 3. stage2 distance default param count regression ──────────────────────


def test_stage2_distance_default_param_count_regression() -> None:
    """Verify that Stage 2 spatiotemporal_distance retains its locked parameter count."""
    cfg = {"model_name": "module12_stage2_spatiotemporal_distance"}
    model = build_model_from_config(cfg)
    assert _param_count(model) == _LOCKED_STAGE2_DIST


# ─── 4. _compose_cell_config places "graph" at top level, not in model: ──────


def test_compose_lifts_graph_to_top_level_not_model() -> None:
    """Verify that _compose_cell_config promotes graph to top-level config without mutating input."""
    from scripts.run_capacity_sweep import _compose_cell_config

    base = {"model_name": "module123_stage3", "stage": "stage3"}
    point = {"hidden_dim": 32, "m2_hidden_dim": 32,
             "graph": {"type": "spatiotemporal_ttc"}}
    cfg = _compose_cell_config(base, point, 0)
    # graph lands at cfg["graph"], NOT inside cfg["model"]
    assert cfg["graph"] == {"type": "spatiotemporal_ttc"}
    assert "graph" not in cfg["model"]
    # model: carries only the capacity knobs
    assert cfg["model"] == {"hidden_dim": 32, "m2_hidden_dim": 32}
    # composing did not mutate the caller's point dict
    assert "graph" in point
