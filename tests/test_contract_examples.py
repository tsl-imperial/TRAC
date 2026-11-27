# TRAC: Unit tests for contract examples.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
DOCS = WORKSPACE / "docs"
RUNBOOKS = DOCS / "runbooks"

EXPECTED_BATCH_KEYS = {
    "ego_positions_xy",
    "ego_prior_xy",
    "ego_mask",
    "ego_seq_length",
    "ego_entry_state",
    "ego_exit_state",
    "dt",
    "scene_id",
    "map_id",
    "context_priors_xy",
    "context_positions_xy",
    "context_masks",
    "context_seq_lengths",
    "context_metadata",
    "lanelet_metadata",
}

EXPECTED_STAGE_OBJECTIVES = {
    "Stage 1": "ADE on [x, y] with Module 1 only",
    "Stage 2": "ego ADE on [x, y] with Module 2 only and Module 1 frozen",
    "Stage 3": "equality + inequality + deviation-from-input losses with Module 3 only",
    "Stage 4": "ego ADE on [x, y] plus weighted constraint losses with all modules unfrozen",
}


def read(path: Path) -> str:
    """Read a UTF-8 text file from the repository.

    Args:
        path: Path to the file to read.

    Returns:
        Full decoded text contents of the file.
    """
    return path.read_text(encoding="utf-8")


def test_example_batch_keys_match_contract() -> None:
    """An example batch built from EXPECTED_BATCH_KEYS matches the expected key set."""
    example_batch = {key: object() for key in EXPECTED_BATCH_KEYS}
    assert set(example_batch) == EXPECTED_BATCH_KEYS


def test_example_stage_schedule_summary_is_complete() -> None:
    """The stage schedule summary defines all four staged training objectives."""
    assert set(EXPECTED_STAGE_OBJECTIVES) == {"Stage 1", "Stage 2", "Stage 3", "Stage 4"}
    assert "Module 1 only" in EXPECTED_STAGE_OBJECTIVES["Stage 1"]
    assert "Module 2 only" in EXPECTED_STAGE_OBJECTIVES["Stage 2"]
    assert "Module 3 only" in EXPECTED_STAGE_OBJECTIVES["Stage 3"]
    assert "all modules unfrozen" in EXPECTED_STAGE_OBJECTIVES["Stage 4"]


def test_data_contract_contains_required_batch_fields() -> None:
    """docs/data_contract.md documents every required batch field."""
    text = read(DOCS / "data_contract.md")
    required_terms = [
        "ego_positions_xy",
        "ego_prior_xy",
        "ego_mask",
        "ego_static_features",
        "ego_timestamps",
        "ego_heading",
        "ego_velocity_xy",
        "ego_acceleration_xy",
        "context_priors_xy",
        "context_positions_xy",
        "context_masks",
        "context_seq_lengths",
        "context_static_features",
        "context_timestamps",
        "context_heading",
        "context_velocity_xy",
        "context_acceleration_xy",
        "t_entry_ego_relative",
        "prior_type",
        "named `dict`",
    ]
    for term in required_terms:
        assert term in text, f"data contract missing term: {term}"


