# TRAC: Unit tests for collate.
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

import pytest

torch = pytest.importorskip("torch")

WORKSPACE = Path(__file__).resolve().parents[1]
SRC = WORKSPACE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trac.data.collate import collate_entry_exit_batch



def test_collate_pads_ego_sequences_and_densifies_context() -> None:
    """collate_entry_exit_batch pads ego trajectories and densifies variable context agents."""
    sample_a = {
        "scene_id": "a",
        "dataset_name": "ind",
        "map_id": "1",
        "recording_id": "0",
        "location_id": "1",
        "frame_rate": 25.0,
        "ego_class_id": 0,
        "ego_class_name": "car",
        "ego_class_name_raw": "car",
        "ego_positions_xy": torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=torch.float32),
        "ego_prior_xy": torch.tensor([[0.0, 0.0], [0.9, 0.0], [1.8, 0.0]], dtype=torch.float32),
        "ego_mask": torch.tensor([True, True, True]),
        "ego_seq_length": 3,
        "ego_entry_state": {"x": 0.0},
        "ego_exit_state": {"x": 2.0},
        "ego_static_features": torch.tensor([4.2, 1.8, 0.0], dtype=torch.float32),
        "dt": 0.04,
        # One context agent with two retained frames entering 0.2 s after ego entry.
        "context_priors_xy": [torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)],
        "context_positions_xy": [torch.tensor([[0.1, 1.0], [1.1, 1.0]], dtype=torch.float32)],
        "context_masks": [torch.tensor([True, True])],
        "context_seq_lengths": [2],
        "context_metadata": [{"agent_id": "ctx-a"}],
        "context_static_features": [torch.tensor([6.0, 2.5, 1.0], dtype=torch.float32)],
        "context_timestamps": [torch.tensor([0.2, 0.24], dtype=torch.float32)],
        "lanelet_metadata": {"prior_type": "bezier"},
    }
    sample_b = {
        "scene_id": "b",
        "dataset_name": "round",
        "map_id": "2",
        "recording_id": "7",
        "location_id": "2",
        "frame_rate": 25.0,
        "ego_class_id": 3,
        "ego_class_name": "motorcycle",
        "ego_class_name_raw": "motorcycle",
        "ego_positions_xy": torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
        "ego_prior_xy": torch.tensor([[0.0, 0.0], [0.0, 0.8]], dtype=torch.float32),
        "ego_mask": torch.tensor([True, True]),
        "ego_seq_length": 2,
        "ego_entry_state": {"x": 0.0},
        "ego_exit_state": {"y": 1.0},
        "ego_static_features": torch.tensor([2.2, 0.8, 3.0], dtype=torch.float32),
        "dt": 0.04,
        # No context agents -> padded agent slot in the batch.
        "context_priors_xy": [],
        "context_positions_xy": [],
        "context_masks": [],
        "context_seq_lengths": [],
        "context_metadata": [],
        "context_static_features": [],
        "context_timestamps": [],
        "lanelet_metadata": {"prior_type": "linear"},
    }

    batch = collate_entry_exit_batch([sample_a, sample_b])

    # Ego unchanged.
    assert tuple(batch["ego_positions_xy"].shape) == (2, 3, 2)
    assert batch["ego_mask"].tolist() == [[True, True, True], [True, True, False]]
    assert batch["ego_seq_length"].tolist() == [3, 2]
    assert tuple(batch["ego_static_features"].shape) == (2, 3)

    # Dense context: B=2, max_agents=1, time padded to the batch ego max_length (3).
    assert tuple(batch["context_priors_xy"].shape) == (2, 1, 3, 2)
    assert tuple(batch["context_positions_xy"].shape) == (2, 1, 3, 2)
    assert tuple(batch["context_masks"].shape) == (2, 1, 3)
    # max_agents is shared across priors, positions, masks, and static features.
    assert tuple(batch["context_static_features"].shape) == (2, 1, 3)
    assert tuple(batch["context_t_entry_ego_relative"].shape) == (2, 1)
    assert tuple(batch["context_agent_mask"].shape) == (2, 1)

    # Real agent: two frames True then padded False; padded agent: all False.
    assert batch["context_masks"][0, 0].tolist() == [True, True, False]
    assert batch["context_masks"][1, 0].tolist() == [False, False, False]
    assert batch["context_agent_mask"].tolist() == [[True], [False]]

    # Static of the real agent preserved; padded agent zeroed.
    assert batch["context_static_features"][0, 0].tolist() == [6.0, 2.5, 1.0]
    assert torch.allclose(batch["context_static_features"][1, 0], torch.zeros(3))

    # Entry offset derived from the loaded slice's first timestamp; padded -> 0.0.
    assert batch["context_t_entry_ego_relative"][0, 0].item() == pytest.approx(0.2)
    assert batch["context_t_entry_ego_relative"][1, 0].item() == pytest.approx(0.0)

    # Metadata stays a per-sample list (pickled, not shared memory).
    assert batch["context_metadata"][0][0]["agent_id"] == "ctx-a"
    assert batch["context_metadata"][1] == []
    assert batch["frame_rate"].tolist() == [25.0, 25.0]
    assert batch["recording_id"] == ["0", "7"]
    assert batch["scene_id"] == ["a", "b"]


def test_collate_empty_context_yields_zero_agent_axis() -> None:
    """collate_entry_exit_batch produces zero-sized agent axes when no context agents exist."""
    sample = {
        "scene_id": "a",
        "dataset_name": "ind",
        "map_id": "1",
        "recording_id": "0",
        "location_id": "1",
        "frame_rate": 25.0,
        "ego_class_id": 0,
        "ego_class_name": "car",
        "ego_class_name_raw": "car",
        "ego_positions_xy": torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float32),
        "ego_prior_xy": torch.tensor([[0.0, 0.0], [0.9, 0.0]], dtype=torch.float32),
        "ego_mask": torch.tensor([True, True]),
        "ego_seq_length": 2,
        "ego_entry_state": {"x": 0.0},
        "ego_exit_state": {"x": 1.0},
        "ego_static_features": torch.tensor([4.2, 1.8, 0.0], dtype=torch.float32),
        "dt": 0.04,
        "context_priors_xy": [],
        "context_positions_xy": [],
        "context_masks": [],
        "context_seq_lengths": [],
        "context_metadata": [],
        "context_static_features": [],
        "context_timestamps": [],
        "lanelet_metadata": {"prior_type": "linear"},
    }
    batch = collate_entry_exit_batch([sample])
    assert tuple(batch["context_priors_xy"].shape) == (1, 0, 2, 2)
    assert tuple(batch["context_masks"].shape) == (1, 0, 2)
    assert tuple(batch["context_static_features"].shape) == (1, 0, 3)
    assert tuple(batch["context_t_entry_ego_relative"].shape) == (1, 0)
    assert tuple(batch["context_agent_mask"].shape) == (1, 0)
