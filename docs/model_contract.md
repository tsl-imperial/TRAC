# Model Contract

This document defines the four-stage TRAC architecture and its training stage contracts.

## Channel policy

- **Module 1** and **Module 2** operate on 2D positions `[x, y]` only.
- **State derivation** maps Module 2 output positions into the internal 4D unicycle state `[x, y, heading, speed]` via `derive_4d_state_from_positions`.
- **Module 3** operates on that derived 4D unicycle state `[x, y, heading, speed]`.
- **Dataset-aligned 7D view** `[x, y, heading, vx, vy, ax, ay]` is produced at the pipeline boundary via `map_4d_to_seven_channel` for evaluation and optional Stage 4 auxiliary supervision, never inside the model state.
- **Boundary envelope** applies to learned position residuals in Modules 1, 2, and 3 so entry and exit positions remain exact by construction throughout the learned cascade.

## Boundary envelope

The normalized quartic boundary envelope is fixed as `b(tau) = 16 * tau^2 * (1 - tau)^2`, where `tau` spans `[0, 1]` over each valid masked sequence. It satisfies `b(0) = 0`, `b(1) = 0`, `b'(0) = 0`, and `b'(1) = 0`. Applying `apply_boundary_envelope` scales learned `[x, y]` residuals by `b(tau)` and leaves non-position channels untouched.

## Module 1, shared behavioural residual model

Module 1 (`EndpointResidualModel`) is a shared bidirectional LSTM over prior positions `[x, y]` conditioned on per-agent static attributes `[length, width, class_id]`.

- **Static conditioning.** `StaticEncoder` embeds the 6-class `class_id` and continuous `[length, width]` features, and `StaticProjector` projects the embedding into initial BiLSTM hidden and cell states `(h_0, c_0)` per agent. Callers passing `ego_static_features=None` fall back to zero initial states.
- **Shared path.** Ego and all overlapping context agents pass through the same encoder and residual head with no separate context branch.
- **Outputs.** Envelope-corrected ego positions `[x, y]` and envelope-corrected context positions `[x, y]`.

## Module 2, spatio-temporal interaction block

Module 2 (`SpatioTemporalInteractionBlock`) refines the ego trajectory using Module 1 corrected positions for ego and context agents, aligned onto the ego timeline via `context_t_entry_ego_relative` and `dt`.

- **Architecture.** Stacked graph attention and temporal convolution layers (`GAT -> TCN -> GAT -> TCN`) followed by an ego readout head returning an ego `[x, y]` interaction residual.
- **Graph construction.** Node features come from Module 1 corrected positions. Disconnected components not linked to ego (node `0`) are pruned before message passing. See [interaction_contract.md](interaction_contract.md) for the supported graph modes.
- **Output.** Ego `[x, y]` positions obtained by adding the envelope-scaled interaction residual to the Module 1 ego output.

## Derived 4D unicycle state

After Module 2, `derive_4d_state_from_positions` recovers the 4D unicycle state `[x, y, heading, speed]` from masked central finite differences (one-sided at the two endpoints) using the true sampling interval `dt`. This 4D state is the sole input to Module 3 and Module 4.

## Module 3, learned kinematic regularizer

Module 3 (`KinematicRegularizer`) is a 1D temporal convolutional residual smoother operating on the derived 4D unicycle state `[x, y, heading, speed]`.

- **Input.** Derived 4D state `[batch, steps, 4]` and boolean sequence mask.
- **Output.** Smoothed 4D state `[batch, steps, 4]`. The `[x, y]` residual channels pass through `apply_boundary_envelope` to preserve endpoint positions exactly, while heading and speed residuals remain free on valid interior steps.
- **Constraint losses.** Equality and inequality physics regularization losses (`trac.losses.physics_regularization`) enforce unicycle kinematic consistency and soft penalties on speed, acceleration, and yaw-rate bounds using real `dt` and an explicit `k_boundary_exclusion` radius (default `2`) configured in YAML.

## Module 4, feasibility projection

Module 4 (`CasADiUnicycleProjector` in `trac.optim.unicycle_projector`) projects the learned cascade output onto the hard-constrained unicycle feasible set at inference time via IPOPT.

- **Decision variables.** Lifted 4D unicycle states `[x, y, theta, v]` with unwrapped heading so speed, acceleration, and yaw-rate bounds are linear and nonlinearity is confined to banded central-difference coupling equalities.
- **Enforced bounds.** Speed in `[0, 30]` m/s, acceleration magnitude at most `5` m/s^2, yaw-rate magnitude at most `pi / 4` rad/s, and exact endpoint equality.
- **Objective.** Minimum L2 deviation from the Module 3 target positions plus per-channel control-effort regularization (`w_a = 3.0`, `w_omega = 0.5`), initialised from the endpoint-anchored route prior.

## Training stage schedule

- **Stage 1.** Train only Module 1 on ego and context `[x, y]` ADE.
- **Stage 2.** Freeze Module 1 and train only Module 2 on ego `[x, y]` ADE.
- **Stage 3.** Freeze Modules 1 and 2 and train only Module 3 with equality, inequality, and input-deviation losses (`equality_weight = 100.0`, `inequality_weight = 0.1`, `deviation_weight = 1.0`).
- **Stage 4.** Unfreeze Modules 1, 2, and 3 and fine-tune jointly with ego `[x, y]` ADE (`ade_weight = 100.0`), inherited equality and inequality weights (`100.0` and `0.1`), and optional lightweight 7-channel auxiliary supervision mapped via `map_4d_to_seven_channel`.
