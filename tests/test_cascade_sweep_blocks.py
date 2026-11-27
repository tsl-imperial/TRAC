# TRAC: Guard tests for deliverable D: inert sweep blocks in cascade stage configs.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Guard tests for deliverable D: inert sweep blocks in cascade stage configs.

D2a. persistence_key and lr_grid_for resolve correct, distinct keys and ladders
     for the three Stage 2 graph variants, stage3, and stage4/finetune.
D2b. Each of the six cascade configs carrying the committed ``enabled: false``
     sweep block does NOT enable sweeping when checked via _sweep_enabled.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

# Both src (for trac package) and repo root (for scripts package) must
# be on sys.path, matching the pattern in test_capacity_config.py.
_REPO = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO))

from trac.calibration import hp_sweep
from scripts.train import _sweep_enabled

# ---------------------------------------------------------------------------
# Config file paths
# ---------------------------------------------------------------------------

_CONFIGS = {
    "module1_stage1": _REPO / "configs/experiments/module1_stage1.yaml",
    "module12_stage2_geometric": _REPO / "configs/experiments/module12_stage2_geometric.yaml",
    "module12_stage2_dist": _REPO / "configs/experiments/module12_stage2_spatiotemporal_distance.yaml",
    "module12_stage2_ttc": _REPO / "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    "module123_stage3": _REPO / "configs/experiments/module123_stage3.yaml",
    "full_cascade_finetune": _REPO / "configs/experiments/full_cascade_finetune.yaml",
}


def _load(name: str) -> dict:
    """Load and parse one of the cascade experiment YAML configs by key.

    Args:
        name: Config key present in _CONFIGS.

    Returns:
        Parsed YAML configuration dictionary.
    """
    return yaml.safe_load(_CONFIGS[name].read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# D2a: persistence_key distinctness and lr_grid_for correctness
# ---------------------------------------------------------------------------

class TestPersistenceKeys:
    """The three stage2 variants must get distinct persistence keys."""

    def test_stage2_geometric_key(self) -> None:
        """Stage 2 geometric variant resolves to its expected persistence key."""
        cfg = _load("module12_stage2_geometric")
        key = hp_sweep.persistence_key(cfg["model_name"], cfg["stage"])
        assert key == "module12_stage2_geometric"

    def test_stage2_dist_key(self) -> None:
        """Stage 2 distance variant resolves to its expected persistence key."""
        cfg = _load("module12_stage2_dist")
        key = hp_sweep.persistence_key(cfg["model_name"], cfg["stage"])
        assert key == "module12_stage2_dist"

    def test_stage2_ttc_key(self) -> None:
        """Stage 2 TTC variant resolves to its expected persistence key."""
        cfg = _load("module12_stage2_ttc")
        key = hp_sweep.persistence_key(cfg["model_name"], cfg["stage"])
        assert key == "module12_stage2_ttc"

    def test_stage2_keys_are_all_distinct(self) -> None:
        """All three Stage 2 graph variants map to distinct persistence keys."""
        keys = []
        for name in ("module12_stage2_geometric", "module12_stage2_dist", "module12_stage2_ttc"):
            cfg = _load(name)
            keys.append(hp_sweep.persistence_key(cfg["model_name"], cfg["stage"]))
        assert len(keys) == len(set(keys)), f"stage2 keys not distinct: {keys}"

    def test_stage3_key(self) -> None:
        """Stage 3 config resolves to the module123_stage3 persistence key."""
        cfg = _load("module123_stage3")
        key = hp_sweep.persistence_key(cfg["model_name"], cfg["stage"])
        assert key == "module123_stage3"

    def test_stage4_key_differs_from_stage3(self) -> None:
        """Stage 4 fine-tune persistence key is distinct from Stage 3."""
        cfg3 = _load("module123_stage3")
        cfg4 = _load("full_cascade_finetune")
        key3 = hp_sweep.persistence_key(cfg3["model_name"], cfg3["stage"])
        key4 = hp_sweep.persistence_key(cfg4["model_name"], cfg4["stage"])
        # stage4 appends its stage because "stage4" is not already in model_name
        assert key3 != key4, f"stage3 and stage4 keys must differ; both got {key3!r}"


class TestLrGrids:
    """stage4/finetune uses the fine-tune ladder; stages 1-3 use the from-scratch ladder."""

    _FROM_SCRATCH = [1e-4, 3e-4, 1e-3, 3e-3]
    _FINE_TUNE = [3e-5, 1e-4, 3e-4, 1e-3]

    def test_stage1_from_scratch(self) -> None:
        """Stage 1 uses the from-scratch learning-rate ladder."""
        cfg = _load("module1_stage1")
        assert hp_sweep.lr_grid_for(cfg["stage"]) == self._FROM_SCRATCH

    def test_stage2_geometric_from_scratch(self) -> None:
        """Stage 2 geometric variant uses the from-scratch learning-rate ladder."""
        cfg = _load("module12_stage2_geometric")
        assert hp_sweep.lr_grid_for(cfg["stage"]) == self._FROM_SCRATCH

    def test_stage2_dist_from_scratch(self) -> None:
        """Stage 2 distance variant uses the from-scratch learning-rate ladder."""
        cfg = _load("module12_stage2_dist")
        assert hp_sweep.lr_grid_for(cfg["stage"]) == self._FROM_SCRATCH

    def test_stage2_ttc_from_scratch(self) -> None:
        """Stage 2 TTC variant uses the from-scratch learning-rate ladder."""
        cfg = _load("module12_stage2_ttc")
        assert hp_sweep.lr_grid_for(cfg["stage"]) == self._FROM_SCRATCH

    def test_stage3_from_scratch(self) -> None:
        """Stage 3 uses the from-scratch learning-rate ladder."""
        cfg = _load("module123_stage3")
        assert hp_sweep.lr_grid_for(cfg["stage"]) == self._FROM_SCRATCH

    def test_stage4_fine_tune(self) -> None:
        """Stage 4 uses the fine-tune learning-rate ladder."""
        cfg = _load("full_cascade_finetune")
        assert hp_sweep.lr_grid_for(cfg["stage"]) == self._FINE_TUNE

    def test_stage4_ladder_differs_from_stage3(self) -> None:
        """Stage 4 learning-rate ladder differs from Stage 3."""
        cfg3 = _load("module123_stage3")
        cfg4 = _load("full_cascade_finetune")
        assert hp_sweep.lr_grid_for(cfg3["stage"]) != hp_sweep.lr_grid_for(cfg4["stage"])


# ---------------------------------------------------------------------------
# D2b: committed enabled:false blocks must NOT enable sweeping
# ---------------------------------------------------------------------------

class TestSweepBlocksInert:
    """Each of the six cascade configs must have a sweep block and must return
    False from _sweep_enabled so direct invocation is never blocked."""

    @pytest.mark.parametrize("config_name,model_name", [
        ("module1_stage1", "module1_stage1"),
        ("module12_stage2_geometric", "module12_stage2_geometric"),
        ("module12_stage2_dist", "module12_stage2_dist"),
        ("module12_stage2_ttc", "module12_stage2_ttc"),
        ("module123_stage3", "module123_stage3"),
        ("full_cascade_finetune", "module123_stage3"),
    ])
    def test_sweep_block_present(self, config_name: str, model_name: str) -> None:
        """Each cascade experiment config includes a non-null sweep section."""
        cfg = _load(config_name)
        assert "sweep" in cfg, f"{config_name} is missing a sweep block"
        assert cfg["sweep"] is not None

    @pytest.mark.parametrize("config_name,model_name", [
        ("module1_stage1", "module1_stage1"),
        ("module12_stage2_geometric", "module12_stage2_geometric"),
        ("module12_stage2_dist", "module12_stage2_dist"),
        ("module12_stage2_ttc", "module12_stage2_ttc"),
        ("module123_stage3", "module123_stage3"),
        ("full_cascade_finetune", "module123_stage3"),
    ])
    def test_sweep_enabled_returns_false(self, config_name: str, model_name: str) -> None:
        """Committed cascade configs report _sweep_enabled as False by default."""
        cfg = _load(config_name)
        result = _sweep_enabled(cfg, model_name)
        assert result is False, (
            f"_sweep_enabled({config_name!r}) returned {result!r}; "
            f"sweep block: {cfg.get('sweep')}"
        )
