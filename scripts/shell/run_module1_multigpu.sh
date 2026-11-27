#!/usr/bin/env bash
# TRAC: Module for run module1 multigpu (scripts/shell/run_module1_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Thin wrapper: Phase 5 / Module 1 dispatcher. Trains module1_stage1 at the locked M1 width
# (use_saturation_budget) with the lr+batch sweep, no capacity sweep, no init_modules. All
# flags pass through to run_module_stage_multigpu.sh.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run_module_stage_multigpu.sh" --module 1 "$@"
