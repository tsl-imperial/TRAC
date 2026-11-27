#!/usr/bin/env bash
# TRAC: Module for run stage4 multigpu (scripts/shell/run_stage4_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Thin wrapper: Phase 7 / Stage 4 (full_cascade_finetune) dispatcher. Joint fine-tune of
# M1+M2+M3, warm-starting each seed from its OWN stage-3 (module123_stage3) per-seed
# checkpoint. No graph selection and no capacity stage of its own -- it reuses the
# m2_hidden_dim/m3_hidden_dim capacities and the winner graph already locked by Modules 2/3.
#
# TWO-STEP operate-time flow:
#   1) lock per_stage.stage4 in configs/calibration/constraint_weights.yaml by running the
#      ADE-weight sweep (equality/inequality are inherited from the stage-3 lock, unswept):
#          python scripts/sweep_stage4_weights.py --gpus 0,1
#      then review artifacts/calibration/stage4_weight_sweep.json and fill in ade_weight.
#   2) run this dispatcher, which REFUSES until (a) every stage-3 seed checkpoint exists and
#      (b) per_stage.stage4 is fully locked, then runs the Phase S/Commit/Phase T flow
#      (lr+batch sweep -> commit -> per-seed training -> eval seed_0 + promote).
#
# All flags pass through to run_module_stage_multigpu.sh. --skip-capacity is accepted but
# irrelevant/ignored for module 4 (there is no capacity stage to skip).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run_module_stage_multigpu.sh" --module 4 "$@"
