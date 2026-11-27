# TRAC: Module for collate (src/trac/data/collate.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

from typing import Any, Sequence



def collate_entry_exit_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length entry-exit scene samples into padded batch tensors.

    Args:
        samples: Non-empty sequence of per-scene sample dictionaries.

    Returns:
        Batched dictionary containing padded ego tensors, dense context tensors,
        and per-sample metadata lists.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")
    torch = _import_torch()
    batch_size = len(samples)
    max_length = max(int(sample["ego_seq_length"]) for sample in samples)

    ego_positions_xy = torch.zeros((batch_size, max_length, 2), dtype=torch.float32)
    ego_prior_xy = torch.zeros((batch_size, max_length, 2), dtype=torch.float32)
    ego_mask = torch.zeros((batch_size, max_length), dtype=torch.bool)
    ego_seq_length = torch.zeros((batch_size,), dtype=torch.long)
    dt_values = torch.tensor([float(sample["dt"]) for sample in samples], dtype=torch.float32)
    prior_construction_time_s = torch.tensor([float(sample.get("prior_construction_time_s", 0.0)) for sample in samples], dtype=torch.float32)
    frame_rate = torch.tensor([float(sample["frame_rate"]) for sample in samples], dtype=torch.float32)
    ego_class_id = torch.tensor([int(sample["ego_class_id"]) for sample in samples], dtype=torch.long)
    ego_static_features = torch.stack([sample["ego_static_features"] for sample in samples], dim=0)

    for batch_index, sample in enumerate(samples):
        length = int(sample["ego_seq_length"])
        ego_positions_xy[batch_index, :length] = sample["ego_positions_xy"]
        ego_prior_xy[batch_index, :length] = sample["ego_prior_xy"]
        ego_mask[batch_index, :length] = sample["ego_mask"]
        ego_seq_length[batch_index] = length

    # Dense context collation. The ragged per-sample lists of one tiny tensor per
    # context agent are the source of the file_system mmap blow-up: a batch of B
    # samples each holding A small tensors ships B*A shared-memory segments and
    # overruns vm.max_map_count. Collapsing them into a handful of dense tensors
    # (one per field) keeps the per-batch shared-tensor count to roughly a dozen.
    #
    # Time axis is padded to the batch ego ``max_length`` (not a separate context
    # max), because Module 1 concatenates context with ego on the agent axis and
    # requires equal step counts, and Module 2 then aligns each agent onto the ego
    # timeline. Agent axis uses a per-batch dynamic ``max_agents`` so quiet scenes
    # do not pay for crowded ones.
    #
    # Each context agent is stored local-indexed: its retained, ego-window-clipped
    # frames occupy time indices ``[0:L_c]`` with ``context_masks`` True there and
    # False on the padding. ``context_t_entry_ego_relative`` carries the agent's
    # first ego-relative timestamp so Module 2 can place those local frames at
    # their true offset on the ego timeline; deriving it from the loaded slice (not
    # the unclipped on-disk field) keeps it correct for agents that were present
    # before ego entry and therefore clipped to start at index 0.
    max_agents = max((len(sample["context_priors_xy"]) for sample in samples), default=0)
    context_priors_xy = torch.zeros((batch_size, max_agents, max_length, 2), dtype=torch.float32)
    context_positions_xy = torch.zeros((batch_size, max_agents, max_length, 2), dtype=torch.float32)
    context_masks = torch.zeros((batch_size, max_agents, max_length), dtype=torch.bool)
    context_static_features = torch.zeros((batch_size, max_agents, 3), dtype=torch.float32)
    context_t_entry_ego_relative = torch.zeros((batch_size, max_agents), dtype=torch.float32)
    context_agent_mask = torch.zeros((batch_size, max_agents), dtype=torch.bool)

    for batch_index, sample in enumerate(samples):
        priors = sample["context_priors_xy"]
        positions = sample["context_positions_xy"]
        masks = sample["context_masks"]
        statics = sample["context_static_features"]
        timestamps = sample.get("context_timestamps") or []
        for agent_index in range(len(priors)):
            prior = priors[agent_index]
            position = positions[agent_index]
            mask = masks[agent_index]
            take = min(int(mask.shape[0]), max_length)
            if take > 0:
                context_priors_xy[batch_index, agent_index, :take] = prior[:take]
                context_positions_xy[batch_index, agent_index, :take] = position[:take]
                context_masks[batch_index, agent_index, :take] = mask[:take]
            if agent_index < len(statics):
                context_static_features[batch_index, agent_index] = statics[agent_index]
            # True ego-relative entry offset = the loaded (clipped) slice's first
            # timestamp. Padded agents keep the 0.0 init; they are masked out.
            if agent_index < len(timestamps) and int(timestamps[agent_index].shape[0]) > 0:
                context_t_entry_ego_relative[batch_index, agent_index] = float(timestamps[agent_index][0])
            context_agent_mask[batch_index, agent_index] = True

    return {
        "scene_id": [sample["scene_id"] for sample in samples],
        "dataset_name": [sample.get("dataset_name") for sample in samples],
        "map_id": [sample["map_id"] for sample in samples],
        "recording_id": [sample["recording_id"] for sample in samples],
        "location_id": [sample["location_id"] for sample in samples],
        "frame_rate": frame_rate,
        "ego_class_id": ego_class_id,
        "ego_class_name": [sample.get("ego_class_name") for sample in samples],
        "ego_class_name_raw": [sample.get("ego_class_name_raw") for sample in samples],
        "ego_positions_xy": ego_positions_xy,
        "ego_prior_xy": ego_prior_xy,
        "ego_mask": ego_mask,
        "ego_seq_length": ego_seq_length,
        "ego_entry_state": [sample["ego_entry_state"] for sample in samples],
        "ego_exit_state": [sample["ego_exit_state"] for sample in samples],
        "dt": dt_values,
        "prior_construction_time_s": prior_construction_time_s,
        "ego_static_features": ego_static_features,
        "context_priors_xy": context_priors_xy,
        "context_positions_xy": context_positions_xy,
        "context_masks": context_masks,
        "context_static_features": context_static_features,
        "context_t_entry_ego_relative": context_t_entry_ego_relative,
        "context_agent_mask": context_agent_mask,
        "context_seq_lengths": [sample["context_seq_lengths"] for sample in samples],
        "context_metadata": [sample["context_metadata"] for sample in samples],
        "lanelet_metadata": [sample["lanelet_metadata"] for sample in samples],
        "ego_timestamps": [sample.get("ego_timestamps") for sample in samples],
        "ego_heading": [sample.get("ego_heading") for sample in samples],
        "ego_velocity_xy": [sample.get("ego_velocity_xy") for sample in samples],
        "ego_acceleration_xy": [sample.get("ego_acceleration_xy") for sample in samples],
        # Raw per-agent context kinematics (timestamps, heading, velocity,
        # acceleration) are deliberately NOT collated into the batch. They are the
        # ragged per-agent tensor lists that overran the file_system shared-memory
        # map count, and no downstream consumer reads them off a batch: the model
        # derives 4D state from positions, and the per-agent entry offset needed for
        # alignment is folded into the dense context_t_entry_ego_relative above
        # (computed here from each agent's first per-sample timestamp). They remain
        # available on the per-sample dict for any future per-sample use.
    }



def _import_torch() -> Any:
    """Import and return the PyTorch module lazily.

    Returns:
        Imported torch module.
    """
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError("PyTorch is required to collate dataset batches") from exc
    return torch
