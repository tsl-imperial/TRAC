# TRAC: Unit tests for context collation.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_padded_context_agents_are_inert() -> None:
    """Appending a phantom padded agent (all-False mask) must not change the ego
    output: padded agents carry no graph edges and are encoded independently, so
    they are inert."""
    from trac.models.endpoint_residual_model import Module12Cascade

    torch.manual_seed(0)
    model = Module12Cascade(graph_config={"hidden_dim": 8, "distance_threshold_m": 5.0}, hidden_dim=8)
    model.eval()

    steps = 4
    ego_prior = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    ego_mask = torch.tensor([[True, True, True, True]])
    ctx_prior = torch.tensor([[[[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]]])  # [1,1,4,2]
    ctx_mask = torch.tensor([[[True, True, True, True]]])
    ctx_static = torch.tensor([[[4.0, 2.0, 0.0]]])
    offsets = torch.tensor([[0.0]])

    with torch.no_grad():
        out_real = model(
            ego_prior,
            ego_mask=ego_mask,
            context_priors_xy=ctx_prior,
            context_masks=ctx_mask,
            context_t_entry_ego_relative=offsets,
            dt=1.0,
            ego_static_features=None,
            context_static_features=ctx_static,
        )

    # Same batch with an extra all-False (padded) context agent appended.
    pad_prior = torch.cat([ctx_prior, torch.zeros(1, 1, steps, 2)], dim=1)
    pad_mask = torch.cat([ctx_mask, torch.zeros(1, 1, steps, dtype=torch.bool)], dim=1)
    pad_static = torch.cat([ctx_static, torch.zeros(1, 1, 3)], dim=1)
    pad_offsets = torch.cat([offsets, torch.zeros(1, 1)], dim=1)

    with torch.no_grad():
        out_pad = model(
            ego_prior,
            ego_mask=ego_mask,
            context_priors_xy=pad_prior,
            context_masks=pad_mask,
            context_t_entry_ego_relative=pad_offsets,
            dt=1.0,
            ego_static_features=None,
            context_static_features=pad_static,
        )

    assert torch.allclose(
        out_real["corrected_ego_xy"], out_pad["corrected_ego_xy"], atol=1e-6
    )


def test_horizon_cap_drops_overlong_egos() -> None:
    """The load-time reconstruction-horizon cap drops scenes strictly longer than
    the cap (duration = ego frame count / frame rate) and keeps the rest."""
    from trac.data.entry_exit_dataset import EntryExitDataset

    dataset = EntryExitDataset.__new__(EntryExitDataset)
    dataset._max_ego_duration_s = 60.0
    dataset._records = []
    dataset._scene_indexes = [
        SimpleNamespace(scene_id="short", ego_seq_length=1000, frame_rate=25.0),   # 40 s -> keep
        SimpleNamespace(scene_id="exactly", ego_seq_length=1500, frame_rate=25.0),  # 60 s -> keep
        SimpleNamespace(scene_id="long", ego_seq_length=1501, frame_rate=25.0),     # 60.04 s -> drop
    ]
    dataset._apply_horizon_cap()
    assert [s.scene_id for s in dataset._scene_indexes] == ["short", "exactly"]


def test_horizon_cap_disabled_keeps_everything() -> None:
    """Disabling the horizon cap retains arbitrarily long ego scenes."""
    from trac.data.entry_exit_dataset import EntryExitDataset

    dataset = EntryExitDataset.__new__(EntryExitDataset)
    dataset._max_ego_duration_s = None
    dataset._records = []
    dataset._scene_indexes = [
        SimpleNamespace(scene_id="long", ego_seq_length=100000, frame_rate=25.0),
    ]
    dataset._apply_horizon_cap()
    assert [s.scene_id for s in dataset._scene_indexes] == ["long"]
