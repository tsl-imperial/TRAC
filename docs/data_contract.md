# Data Contract

This document defines the batch and serialized scene-record contract used across preprocessing, training, and evaluation in TRAC.

## Observation model

- **Ego scope.** Motorised agents only, with canonical `class_name` in `{car, truck_bus, medium_vehicle, motorcycle}` and `class_id` in `{0, 1, 2, 3}`.
- **Context scope.** Any overlapping agent whose canonical `class_name` is in `{car, truck_bus, medium_vehicle, motorcycle, bicycle, pedestrian}`. `bicycle` and `pedestrian` are context-only by default.
- **Class taxonomy.** Six collapsed classes, where `0` maps to `car`, `1` maps to `truck_bus` (`truck_bus`, `truck`, `bus`), `2` maps to `medium_vehicle` (`van`, `trailer`), `3` maps to `motorcycle`, `4` maps to `bicycle` (`bicycle`, `cyclist`), and `5` maps to `pedestrian` (`pedestrian`, `animal`).
- **Raw and canonical labels.** `class_name` stores the canonical class, while `class_name_raw` preserves the literal CSV label for audit and downstream slicing.
- **Frame rate.** Preserved per recording via `frame_rate`. The default raw inD and rounD sampling rate is 25 Hz (`dt = 0.04` s).
- **Coordinate frame.** Ego-relative translation only, with the ego entry position at the spatial origin and ego entry time at `t = 0`.
- **Heading convention.** Preprocessing converts raw headings to radians wrapped to `[-pi, pi]`.
- **Reconstruction horizon.** Ego manoeuvres are capped at 60 s at load time (`ego_seq_length / frame_rate <= 60.0`).
- **Collate output.** Always a named `dict`, never a positional tuple.

## Scene-record contents

Each serialized scene record includes the fields below.

- `scene_id`, `dataset_name`, `map_id`, `recording_id`, `location_id`, `frame_rate`, `dt`
- `ego_class_id`, `ego_class_name`, `ego_class_name_raw`
- `ego_entry_state`, `ego_exit_state`
- `ego_positions_xy`, `ego_prior_xy`, `ego_mask`, `ego_seq_length`, `ego_static_features`
- `ego_timestamps`, `ego_heading`, `ego_velocity_xy`, `ego_acceleration_xy`
- `context_priors_xy`, `context_positions_xy`, `context_masks`, `context_seq_lengths`, `context_metadata`, `context_static_features`
- `context_timestamps`, `context_heading`, `context_velocity_xy`, `context_acceleration_xy`
- `lanelet_metadata`

## Identity conventions

- `map_id` equals `location_id`.
- `scene_id` follows `{dataset_name}-{recording_id}-{track_id}`.
- `recording_id` remains distinct from `location_id` because multiple recordings can share one map location.

## Boundary states

Both `ego_entry_state` and `ego_exit_state` contain `x`, `y`, `speed`, `heading`, and `timestamp`. Headings are stored in radians wrapped to `[-pi, pi]`.

## Static features

- `ego_static_features` stores `[length, width, class_id]`.
- `context_static_features` stores a per-agent list of `[length, width, class_id]`.
- `ContextMetadata` also carries `class_name`, `class_name_raw`, `class_id`, `length`, and `width`.

`class_id` is stored as a float scalar inside the static feature vector for tensor compatibility, while remaining integer-valued semantically.

## Context metadata

Each context-agent metadata entry includes `agent_id`, `class_id`, `class_name`, `class_name_raw`, `length`, `width`, `t_entry_ego_relative`, `prior_type`, `seq_length`, and `present_any`.

- `t_entry_ego_relative` is the context-agent start time in seconds relative to ego entry.
- `prior_type` is one of `{catmull_rom, bezier, linear, failed}`. `catmull_rom` is the default emitted by `LaneletBezierPriorGenerator`, while `bezier` is available as an optional curve mode. Code that checks whether lanelet routing succeeded should check `ROUTED_PRIOR_TYPES` from `trac.priors.lanelet_bezier_prior`.

## Supervision separation

The pipeline preserves both boundary-derived priors and ground-truth position supervision for ego and context agents. This separation allows Module 1 to be shared across ego and context agents without leaking oracle context trajectories into the prior input path.

## Batch contract

A collated batch exposes a named `dict` containing the fields below.

| Key | Shape or type | Notes |
|---|---|---|
| `scene_id`, `dataset_name`, `map_id`, `recording_id`, `location_id` | `list[str]` | Per-sample identifiers |
| `frame_rate`, `dt` | `FloatTensor[B]` | Recording sampling rate and interval in seconds |
| `ego_class_id` | `LongTensor[B]` | Canonical ego class index |
| `ego_class_name`, `ego_class_name_raw` | `list[str]` | Canonical and raw ego class strings |
| `ego_positions_xy`, `ego_prior_xy` | `FloatTensor[B, T_max, 2]` | Ground-truth and prior ego positions |
| `ego_mask` | `BoolTensor[B, T_max]` | `True` on valid ego timesteps |
| `ego_seq_length` | `LongTensor[B]` | Unpadded ego step count |
| `ego_entry_state`, `ego_exit_state` | structured batch field | Boundary states at entry and exit |
| `ego_static_features` | `FloatTensor[B, 3]` | `[length, width, class_id]` |
| `context_priors_xy`, `context_positions_xy` | `FloatTensor[B, A_max, T_max, 2]` | Dense context tensors padded to batch ego `T_max` |
| `context_masks` | `BoolTensor[B, A_max, T_max]` | `True` only on each agent's retained frames |
| `context_static_features` | `FloatTensor[B, A_max, 3]` | Dense per-context static features |
| `context_t_entry_ego_relative` | `FloatTensor[B, A_max]` | Ego-relative entry offset in seconds |
| `context_agent_mask` | `BoolTensor[B, A_max]` | `True` for real agents, `False` for padded slots |
| `context_seq_lengths`, `context_metadata`, `lanelet_metadata` | `list` | Per-sample metadata payloads |
| `ego_timestamps`, `ego_heading`, `ego_velocity_xy`, `ego_acceleration_xy` | per-sample tensors | Preserved for evaluation and auxiliary supervision |

The per-agent context kinematic series (`context_timestamps`, `context_heading`, `context_velocity_xy`, `context_acceleration_xy`) remain on per-sample records and are omitted from collated batches to keep shared-memory mapping counts bounded. The ego-relative entry offset needed for interaction alignment is carried in `context_t_entry_ego_relative`.

## Dense context policy

Context agents are collated into dense tensors sized to the batch maximum agent count `A_max` and the batch ego time horizon `T_max`. Each context agent is stored local-indexed at `[0:L_c]` with `context_masks` marking valid frames, padded slots carry all-False masks and `context_agent_mask = False`, and `context_t_entry_ego_relative` aligns each context agent onto the ego timeline during interaction graph construction.

## Time and mask handling

Ego time is implicit through `dt` and `ego_seq_length` in collated batches, while real timestamps remain available on serialized records for audits and physics recovery. Padding must be masked everywhere losses, metrics, or finite-difference derivatives operate on sequence tensors.
