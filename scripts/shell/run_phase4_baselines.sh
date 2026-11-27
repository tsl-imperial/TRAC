#!/usr/bin/env bash
# TRAC: Module for run phase4 baselines (scripts/shell/run_phase4_baselines.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Run every Phase 4 command in docs/runbooks/paper-operator-workflow.md
# in order: evaluate non-learned baselines, train learned baselines
# (3-seed sweep for trajectron_pp_* and mtrajrec_*), evaluate learned
# baselines, and aggregate the comparison JSON.
#
# Skips a step if its primary output JSON / checkpoint already exists,
# unless --force is passed. Runs sequentially so a failed step halts the
# rest. tqdm progress bars come from train.py / evaluate.py themselves.
#
# Usage:
#   bash scripts/shell/run_phase4_baselines.sh \
#       [--data-root artifacts/] \
#       [--seeds 0 1 2] \
#       [--device cuda:0] \
#       [--split val] \
#       [--force] \
#       [--satbudget] \
#       [--skip-eval-deterministic] \
#       [--skip-train] \
#       [--skip-eval-learned] \
#       [--skip-aggregate]
#
# --satbudget: train the 5 parametric methods (trajectron_pp_strict/native,
#   mtrajrec_strict/native, transformer_interp) into artifacts/train/{name}_satbudget/seed_*
#   using use_saturation_budget=True in each per-seed config, and pass
#   --checkpoint-suffix satbudget to the aggregate step.
#   residual_mlp is capacity-exempt and always trains on the default path.
#
# Example (defaults):
#   bash scripts/shell/run_phase4_baselines.sh
#
# Example (force re-run, custom seeds):
#   bash scripts/shell/run_phase4_baselines.sh --force --seeds 1 2 3
#
# Notes:
#   * The project .venv must be active (or run via `uv run`).
#   * Outputs land under artifacts/eval/, artifacts/train/, and
#     artifacts/baselines/comparison.json.

set -uo pipefail

DATA_ROOT="artifacts/"
SEEDS=(0 1 2)
DEVICE=""
SPLIT="val"
FORCE=0
SATBUDGET=0
SKIP_EVAL_DET=0
SKIP_TRAIN=0
SKIP_EVAL_LEARNED=0
SKIP_AGGREGATE=0
ONLY=""   # comma-separated filter; empty means all

usage() {
    sed -n '1,30p' "$0" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-root) DATA_ROOT="$2"; shift 2 ;;
        --seeds)
            shift
            SEEDS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do
                SEEDS+=("$1"); shift
            done
            ;;
        --device) DEVICE="$2"; shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --satbudget) SATBUDGET=1; shift ;;
        --skip-eval-deterministic) SKIP_EVAL_DET=1; shift ;;
        --skip-train) SKIP_TRAIN=1; shift ;;
        --skip-eval-learned) SKIP_EVAL_LEARNED=1; shift ;;
        --skip-aggregate) SKIP_AGGREGATE=1; shift ;;
        --only)           ONLY="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${PYTHONPATH:-}${PYTHONPATH:+:}$REPO_ROOT/src"

PYTHON_BIN="${PYTHON_BIN:-python3}"

EVAL_DIR="artifacts/eval"
TRAIN_DIR="artifacts/train"
BASELINES_DIR="artifacts/baselines"
mkdir -p "$EVAL_DIR" "$TRAIN_DIR" "$BASELINES_DIR"

DETERMINISTIC_BASELINES=(prior_only minimum_jerk kalman)
LEARNED_BASELINES=(residual_mlp trajectron_pp_strict trajectron_pp_native mtrajrec_strict mtrajrec_native transformer_interp)
SEEDED_BASELINES=(residual_mlp trajectron_pp_strict trajectron_pp_native mtrajrec_strict mtrajrec_native transformer_interp)

# _in_only <name>: returns 0 if --only is unset/empty OR name is in the list.
_in_only() {
    local name="$1"
    if [[ -z "${ONLY:-}" ]]; then return 0; fi
    local item
    local IFS=','
    for item in ${ONLY}; do
        [[ "$item" == "$name" ]] && return 0
    done
    return 1
}

section() {
    local title="$1"
    local line
    line="$(printf '%.0s=' $(seq 1 ${#title}))"
    printf "\n%s\n%s\n%s\n" "$line" "$title" "$line"
}

step_skipped() {
    echo "  [skip] $1 (exists; pass --force to re-run)"
}

run_or_skip() {
    # $1 = artifact path to check
    # $@ rest = command to run
    local artifact="$1"; shift
    if [[ $FORCE -eq 0 && -e "$artifact" ]]; then
        step_skipped "$artifact"
        return 0
    fi
    echo "  $ $*"
    "$@"
}

# _is_trained: returns 0 only if $1 exists AND contains an epoch key.
_is_trained() {
  [ -e "$1" ] || return 1
  python3 -c "
import torch, sys
d = torch.load('$1', map_location='cpu', weights_only=False)
sys.exit(0 if isinstance(d, dict) and 'epoch' in d else 1)
" 2>/dev/null
}

# ----- 1. Deterministic baselines (eval-only) -----
if [[ $SKIP_EVAL_DET -eq 1 ]]; then
    section "[1/4] eval deterministic baselines  (skipped)"
else
    section "[1/4] eval deterministic baselines"
    for name in "${DETERMINISTIC_BASELINES[@]}"; do
        _in_only "$name" || continue
        artifact="$EVAL_DIR/${name}_${SPLIT}.json"
        cmd=("$PYTHON_BIN" scripts/evaluate.py
             --config "configs/experiments/${name}.yaml"
             --data-root "$DATA_ROOT"
             --split "$SPLIT"
             --output "$artifact")
        run_or_skip "$artifact" "${cmd[@]}"
    done
fi

# ----- 2. Train learned baselines -----
if [[ $SKIP_TRAIN -eq 1 ]]; then
    section "[2/4] train learned baselines  (skipped)"
else
    section "[2/4] train learned baselines"

    # All learned baselines are seed-swept (residual_mlp included) so that
    # run_baseline_suite.py can aggregate per-seed mean/std from the uniform
    # artifacts/train/<name>/seed_<N>/ layout.
    #
    # With --satbudget: the 5 parametric methods train into
    # artifacts/train/{name}_satbudget/seed_* with use_saturation_budget=True.
    # residual_mlp is capacity-exempt and always uses the default path.
    for name in "${SEEDED_BASELINES[@]}"; do
        _in_only "$name" || continue
        # Determine satbudget eligibility: 5 parametric methods only.
        name_suffix=""
        satbudget_args=()
        if [[ $SATBUDGET -eq 1 ]]; then
            case "$name" in
                trajectron_pp_strict|trajectron_pp_native|mtrajrec_strict|mtrajrec_native|transformer_interp)
                    name_suffix="_satbudget"
                    satbudget_args=(--use-saturation-budget --model-dir-suffix _satbudget)
                    ;;
                # residual_mlp: capacity-exempt, stays on default path
            esac
        fi
        last_seed="${SEEDS[-1]}"
        artifact="$TRAIN_DIR/${name}${name_suffix}/seed_${last_seed}/checkpoint.pt"
        cmd=("$PYTHON_BIN" scripts/run_seed_sweep.py
             --config "configs/experiments/${name}.yaml"
             --seeds "${SEEDS[@]}"
             --data-root "$DATA_ROOT"
             "${satbudget_args[@]}")
        if [[ $FORCE -eq 0 ]] && _is_trained "$artifact"; then
            step_skipped "$artifact"
        else
            echo "  $ ${cmd[*]}"
            "${cmd[@]}"
        fi
    done
fi

# ----- 3. Evaluate learned baselines -----
if [[ $SKIP_EVAL_LEARNED -eq 1 ]]; then
    section "[3/4] eval learned baselines  (skipped)"
else
    section "[3/4] eval learned baselines"
    for name in "${LEARNED_BASELINES[@]}"; do
        _in_only "$name" || continue
        artifact="$EVAL_DIR/${name}_${SPLIT}.json"
        cmd=("$PYTHON_BIN" scripts/evaluate.py
             --config "configs/experiments/${name}.yaml"
             --data-root "$DATA_ROOT"
             --split "$SPLIT"
             --output "$artifact")
        run_or_skip "$artifact" "${cmd[@]}"
    done
fi

# ----- 4. Aggregate comparison JSON -----
if [[ $SKIP_AGGREGATE -eq 1 ]]; then
    section "[4/4] aggregate baseline suite  (skipped)"
else
    section "[4/4] aggregate baseline suite"
    artifact="$BASELINES_DIR/comparison.json"
    cmd=("$PYTHON_BIN" scripts/run_baseline_suite.py
         --data-root "$DATA_ROOT"
         --output-dir "$BASELINES_DIR"
         --split "$SPLIT"
         "$artifact")
    if [[ -n "$DEVICE" ]]; then
        cmd+=(--device "$DEVICE")
    fi
    if [[ $SATBUDGET -eq 1 ]]; then
        cmd+=(--checkpoint-suffix satbudget)
    fi
    run_or_skip "$artifact" "${cmd[@]}"
fi

section "phase 4 complete"
echo "  eval JSONs:       $EVAL_DIR/"
echo "  training outputs: $TRAIN_DIR/"
echo "  comparison JSON:  $BASELINES_DIR/comparison.json"
echo ""
echo "  Tip: re-run with --force to redo any step, or --skip-train"
echo "       (etc.) to focus on specific sub-phases."
