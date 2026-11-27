#!/usr/bin/env bash
# TRAC: Module for run module2 multigpu (scripts/shell/run_module2_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Thin wrapper: Phase 6 / Module 2 dispatcher. Reads the GNN-selection lock for the winner
# graph, runs the m2_hidden_dim capacity stage (half-cap) warm-starting M1, then (after the
# operator locks the budget) lr+batch + train + eval at the locked m2_hidden_dim. Excludes
# graph selection. All flags pass through to run_module_stage_multigpu.sh.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run_module_stage_multigpu.sh" --module 2 "$@"
