# Interaction Contract

This document defines the interaction-graph rules and graph modes supported by Module 2 (`SpatioTemporalInteractionBlock`).

## Shared graph rules

- Node features for message passing always come from Module 1 corrected `[x, y]` positions, never raw priors.
- Ego is always node `0`.
- Only agents present at a given timestep appear in that timestep's graph, after aligning context trajectories to the ego timeline via `context_t_entry_ego_relative` and `dt`.
- Context-context edges are permitted.
- Disconnected components that do not connect back to ego are pruned prior to message passing.
- The block returns an ego `[x, y]` interaction residual scaled by the normalized quartic boundary envelope so endpoint satisfaction is preserved by construction.

## Supported graph modes

Three interaction-graph modes are implemented in `trac.models.spatiotemporal_interaction`.

1. **`geometric_static` (selected default).** Edges connect pairs of agents whose route priors cross geometrically. The resulting static adjacency is masked at each timestep by agent presence, while node features remain the Module 1 predicted positions. Because route priors are fixed per scene, geometric adjacency can be cached on disk via `scripts/precompute_geometric_adjacency.py`.
2. **`spatiotemporal_ttc`.** Per-timestep directed edges are added whenever instantaneous motion derived from Module 1 positions and `dt` implies a time-to-collision below `ttc_threshold` (default `2.0` s).
3. **`spatiotemporal_distance`.** Per-timestep edges connect present agents whose Module 1 predicted positions lie within `distance_threshold_m` (default `10.0` m).

## Selected configuration

The paper pipeline uses `geometric_static`, locked in [configs/calibration/module2_graph_selection.yaml](../configs/calibration/module2_graph_selection.yaml) after three-seed validation comparison across all three modes.
