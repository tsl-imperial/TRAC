#!/usr/bin/env bash
# TRAC: Module for run module3 multigpu (scripts/shell/run_module3_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Thin wrapper: Phase 7 / Module 3 dispatcher. Runs the m3_hidden_dim capacity stage
# (half-cap) warm-starting M1+M2, then (after the operator locks the budget) lr+batch + train
# + eval at the locked m3_hidden_dim with the winner graph injected. Excludes
# feasibility/projection. All flags pass through to run_module_stage_multigpu.sh.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run_module_stage_multigpu.sh" --module 3 "$@"
