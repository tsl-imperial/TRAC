#!/usr/bin/env bash
# TRAC: Module for run module stage multigpu (scripts/shell/run_module_stage_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# run_module_stage_multigpu.sh -- parameterized multi-GPU orchestrator for the learned
# cascade stages (Phases 5/6/7), the cascade analogue of run_phase4_baselines_multigpu.sh,
# with the SAME tmux multi-pane progress dashboard (controller pane + one pane per GPU).
#
# Responsibility: ML-component work only -- lr+batch tuning, training, and ML-component
# evaluation (ADE/FDE) for one module. It EXCLUDES the non-ML work: graph-family selection
# for Module 2 (done up front by run_gnn_selection_multigpu.sh, locked into
# configs/calibration/module2_graph_selection.yaml) and feasibility/projection for Module 3.
#
# Parallel sweep + train (mirrors the Phase 4 dispatcher engine):
#   Phase S  the lr+batch sweep is fanned out as INDIVIDUAL cells (one per lr x batch point),
#            each claimed atomically and run on a free GPU via `train.py --sweep-cell`, so the
#            sweep saturates every GPU instead of running one sequential process.
#   Commit   after a barrier, ONE worker claims the commit job and runs `train.py
#            --sweep-commit`, which selects the winning (lr, batch) and writes
#            swept_hyperparams.yaml. This is the gate: it refuses (and training is skipped) if
#            no cell produced a usable result.
#   Phase T  every (seed) training cell is claimed and run free-for-all, inheriting the
#            committed sweep.
#   Post     eval seed_0 and promote seed_0 to artifacts/train/<stage>/checkpoint.pt.
#
# Per-module behaviour (data, not duplicated code):
#   --module 1: base module1_stage1.yaml. NO capacity sweep (M1 width is already locked at
#               128), so the run trains with use_saturation_budget at the locked 128. No
#               init_modules.
#   --module 2: reads the GNN-selection lock -> winner. Capacity stage reuses
#               run_capacity_sweep_multigpu.sh --methods module2_proxy on a derived grid that
#               pins the winner graph, warm-starting the trained frozen M1. Then a budget-lock
#               gate, then the Phase S/Commit/Phase T flow with base module12_stage2_<winner>.
#   --module 3: NO graph selection. Capacity stage reuses module3_proxy warm-starting M1+M2.
#               Then the budget-lock gate, then the flow with base module123_stage3.yaml (the
#               NON-projected config) and the winner graph injected.
#   --module 4: joint fine-tune (Stage 4, full_cascade_finetune.yaml), M1+M2+M3 unfrozen. NO
#               graph selection and NO capacity stage (reuses the m2_hidden_dim/m3_hidden_dim
#               already locked by Modules 2/3, gated the same way). Instead of a single shared
#               init_modules, each seed warm-starts ALL THREE prefixes from its OWN stage-3
#               per-seed checkpoint (artifacts/train/module123_stage3/seed_<n>/checkpoint.pt),
#               gated by a stage-3-per-seed-trained check. Then a constraint-weight gate reads
#               per_stage.stage4 (equality/inequality inherited from the stage-3 lock, ade_weight
#               from the Stage-4 ADE-weight sweep), then the Phase S/Commit/Phase T flow with the
#               winner graph injected. --skip-capacity is accepted but irrelevant (ignored) since
#               module 4 never runs a capacity stage.
#
# Two-invocation operate-time flow for M2 (the budget-lock gate needs operator review):
#   1) run the capacity stage (default), which STOPS for the operator to lock the named sub-key;
#   2) re-run with --skip-capacity to do the Phase S/Commit/Phase T flow at the locked capacity.
# M3 adds a constraint-weight sweep BETWEEN those two steps (python scripts/sweep_m3_weights.py,
# locked into configs/calibration/constraint_weights.yaml); the --skip-capacity invocation
# REFUSES while that lock is null, and injects the locked weights into every seed config.
# Module 1 has no capacity stage, so it runs in a single invocation.
# M4 has no capacity stage at all, so it is also a single invocation, but it REFUSES until (a)
# every stage-3 seed checkpoint exists and (b) per_stage.stage4 is locked via
# python scripts/sweep_stage4_weights.py (see the thin wrapper run_stage4_multigpu.sh).
#
# BUILD-ONLY NOTE: this orchestrates GPU jobs the operator runs. --dry-run prints the full
# staged plan (sweep cells + train cells) with NO GPU touch and no side effects.
#
# Usage:
#   bash scripts/shell/run_module_stage_multigpu.sh --module {1|2|3|4} \
#       [--gpus 0,1] [--seeds 0 1 2] [--data-root artifacts/] [--split val] \
#       [--skip-capacity] [--m1-checkpoint PATH] [--m2-checkpoint PATH] \
#       [--lock configs/calibration/module2_graph_selection.yaml] \
#       [--weights-lock configs/calibration/constraint_weights.yaml] \
#       [--force] [--dry-run] [--no-tmux] [--session lot_module]
#
# Internal re-exec vars (set when spawning panes; do not set by hand):
#   _LOT_MODE=worker|controller, _LOT_GPU=<id>, plus the exports in $STATE_DIR/env.sh.
#
# Requirements: project .venv active (or `uv run` / PYTHON_BIN pointed at it), tmux >= 3
# (unless --no-tmux), bash >= 4.

set -uo pipefail

if [ "${BASH_VERSINFO[0]}" -lt 4 ]; then
    echo "ERROR: requires bash >= 4. Current: $BASH_VERSION" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_PATH="$REPO_ROOT/scripts/shell/run_module_stage_multigpu.sh"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# _is_trained <path>: 0 only if the file exists AND carries an epoch key (real, non-crashed).
_is_trained() {
    [ -e "$1" ] || return 1
    "$PYTHON_BIN" -c "
import torch, sys
d = torch.load('$1', map_location='cpu', weights_only=False)
sys.exit(0 if isinstance(d, dict) and 'epoch' in d else 1)
" 2>/dev/null
}

# _is_oom_failure <rc> <logfile>: 0 when a cell failure looks like out-of-memory (clean
# PyTorch OOM string OR the kernel OOM-killer SIGKILL rc 137 / SIGABRT rc 134). OOM sweep
# cells are DROPPED from the selection (non-blocking), so a too-large batch does not fail the
# whole sweep, it just is not chosen.
_is_oom_failure() {
    local rc="$1" log="$2"
    [[ "$rc" -eq 137 || "$rc" -eq 134 ]] && return 0
    [[ -f "$log" ]] && grep -qiE "out of memory|outofmemoryerror|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory" "$log" && return 0
    return 1
}

# ---------------------------------------------------------------------------
# Per-job runners (shared by tmux worker panes and the --no-tmux path)
# ---------------------------------------------------------------------------

# _run_sweep_cell <idx> <gpu>: run ONE lr+batch proxy cell via train.py --sweep-cell.
_run_sweep_cell() {
    local idx="$1" gpu="$2"
    local cell="sweep-cell_${idx}"
    local cell_dir="$SWEEP_ROOT/cell_$idx"
    local cfg="$cell_dir/config.yaml"
    local completed=0
    mkdir -p "$LOG_DIR/$STAGE_NAME/_sweep"
    local log="$LOG_DIR/$STAGE_NAME/_sweep/cell_${idx}_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"
    trap '[[ "$completed" -eq 1 ]] || { echo "fail rc=interrupted" > "$STATUS_DIR/$cell"; rmdir "$CLAIM_DIR/$cell" 2>/dev/null; }' INT TERM HUP

    echo "[$(ts)] [GPU $gpu] SWEEP-CELL START $cell -> $log"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local rc
    if [[ "${USE_PTY:-0}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
        local cmd
        printf -v cmd '%q %q --config %q --data-root %q --output-dir %q --device cuda:0 --sweep-cell' \
            "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" "$cfg" "$DATA_ROOT" "$cell_dir"
        CUDA_VISIBLE_DEVICES="$gpu" script -q -e -c "$cmd" "$log"
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
            --config "$cfg" --data-root "$DATA_ROOT" --output-dir "$cell_dir" \
            --device cuda:0 --sweep-cell 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
    fi
    completed=1
    trap - INT TERM HUP

    if [[ "$rc" -eq 0 ]] && [[ -f "$cell_dir/cell_result.json" ]]; then
        echo "ok" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] SWEEP-CELL DONE  $cell"
    elif _is_oom_failure "$rc" "$log"; then
        echo "oom rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] SWEEP-CELL OOM   $cell (rc=$rc) -- dropped, non-blocking. See $log" >&2
    else
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] SWEEP-CELL FAIL  $cell (rc=$rc) -- see $log" >&2
    fi
}

# _run_train_cell <seed> <gpu>: train ONE seed at the committed (inherited) lr+batch.
_run_train_cell() {
    local seed="$1" gpu="$2"
    local cell="${STAGE_NAME}-seed_${seed}"
    local seed_dir="$TRAIN_DIR/$STAGE_NAME/seed_$seed"
    local completed=0
    mkdir -p "$LOG_DIR/$STAGE_NAME"
    local log="$LOG_DIR/$STAGE_NAME/seed_${seed}_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"
    trap '[[ "$completed" -eq 1 ]] || { echo "fail rc=interrupted" > "$STATUS_DIR/$cell"; rmdir "$CLAIM_DIR/$cell" 2>/dev/null; }' INT TERM HUP

    echo "[$(ts)] [GPU $gpu] TRAIN START $cell -> $log"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local rc
    if [[ "${USE_PTY:-0}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
        local cmd
        printf -v cmd '%q %q --config %q --data-root %q --output-dir %q --device cuda:0' \
            "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" "$seed_dir/config.yaml" "$DATA_ROOT" "$seed_dir"
        CUDA_VISIBLE_DEVICES="$gpu" script -q -e -c "$cmd" "$log"
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
            --config "$seed_dir/config.yaml" --data-root "$DATA_ROOT" --output-dir "$seed_dir" \
            --device cuda:0 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
    fi
    completed=1
    trap - INT TERM HUP

    if [[ "$rc" -eq 0 ]] && _is_trained "$seed_dir/checkpoint.pt"; then
        echo "ok" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] TRAIN DONE  $cell"
    else
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] TRAIN FAIL  $cell (rc=$rc) -- see $log" >&2
    fi
}

# _run_commit_job <gpu>: the single claimed commit between Phase S and Phase T.
_run_commit_job() {
    local gpu="$1"
    local cell="commit"
    mkdir -p "$LOG_DIR/$STAGE_NAME"
    local log="$LOG_DIR/$STAGE_NAME/commit_$(date +%Y%m%dT%H%M%S).log"
    echo "[$(ts)] [GPU $gpu] COMMIT START -> $log"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
        --config "$TRAIN_DIR/$STAGE_NAME/seed_$FIRST_SEED/config.yaml" \
        --data-root "$DATA_ROOT" --sweep-commit "$SWEEP_ROOT" --device cuda:0 >"$log" 2>&1
    local rc=$?
    if [[ "$rc" -eq 0 ]]; then
        echo "ok" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] COMMIT DONE"
    else
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] COMMIT FAIL (rc=$rc) -- see $log. No usable sweep result; training is skipped." >&2
    fi
}

# ---------------------------------------------------------------------------
# Barriers (liveness-safe, mirroring the Phase 4 dispatcher)
# ---------------------------------------------------------------------------
_any_worker_live() {
    local g wpid live=0
    for g in ${GPUS//,/ }; do
        [[ -e "$STATE_DIR/workers/$g.done" ]] && continue
        [[ -e "$STATE_DIR/workers/$g.at_sweep_barrier" ]] && continue
        if [[ -f "$STATE_DIR/workers/$g.pid" ]]; then
            wpid="$(cat "$STATE_DIR/workers/$g.pid" 2>/dev/null)"
            [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null && live=$((live + 1))
        else
            live=$((live + 1))   # spawned, not yet started
        fi
    done
    [[ "$live" -gt 0 ]]
}

# Block until every sweep cell is terminal (ok/oom/fail) so the commit sees all results.
_wait_sweep_barrier() {
    while true; do
        local pending=0 idx
        for ((idx = 0; idx < N_SWEEP_CELLS; idx++)); do
            [[ -f "$STATUS_DIR/sweep-cell_${idx}" ]] && continue
            [[ -f "$SWEEP_ROOT/cell_$idx/cell_result.json" ]] && continue   # resumed from a prior run
            pending=$((pending + 1))
        done
        [[ "$pending" -eq 0 ]] && return 0
        _any_worker_live || return 0
        sleep 3
    done
}

# Block until the commit job has written its terminal status.
_wait_commit() {
    while true; do
        [[ -f "$STATUS_DIR/commit" ]] && return 0
        _any_worker_live || return 0
        sleep 3
    done
}

# ---------------------------------------------------------------------------
# Worker: Phase S cells -> sweep barrier -> commit (one worker) -> Phase T cells
# ---------------------------------------------------------------------------
_run_worker() {
    local gpu="$1" idx seed
    local -a seeds
    read -ra seeds <<< "$SEEDS_STR"
    mkdir -p "$STATE_DIR/workers"
    echo "$$" > "$STATE_DIR/workers/$gpu.pid"

    # Phase S: claim+run each sweep cell. A cell whose cell_result.json already exists (from a
    # prior killed run) is skipped, so a re-invocation CONTINUES the sweep rather than redoing
    # finished cells. cell_result.json is the persistent skip signal (the analogue of
    # checkpoint.pt for training); the /tmp status/claim dir is per-run and not relied on here.
    for ((idx = 0; idx < N_SWEEP_CELLS; idx++)); do
        [[ -f "$STATUS_DIR/sweep-cell_${idx}" ]] && continue
        if [[ "$FORCE" -eq 0 ]] && [[ -f "$SWEEP_ROOT/cell_$idx/cell_result.json" ]]; then continue; fi
        if mkdir "$CLAIM_DIR/sweep-cell_${idx}" 2>/dev/null; then
            _run_sweep_cell "$idx" "$gpu"
        fi
    done

    # Sweep barrier: wait until all sweep cells terminal.
    : > "$STATE_DIR/workers/$gpu.at_sweep_barrier"
    _wait_sweep_barrier
    rm -f "$STATE_DIR/workers/$gpu.at_sweep_barrier"

    # Commit: a single worker claims and runs it; the rest wait for its status.
    if mkdir "$CLAIM_DIR/commit" 2>/dev/null; then
        _run_commit_job "$gpu"
    fi
    _wait_commit
    if [[ "$(cat "$STATUS_DIR/commit" 2>/dev/null)" != ok ]]; then
        : > "$STATE_DIR/workers/$gpu.done"
        echo "[$(ts)] [GPU $gpu] commit not ok; skipping training."
        return 0
    fi

    # Phase T: claim+run each training seed cell, free-for-all (all inherit the committed sweep).
    for seed in "${seeds[@]}"; do
        local seed_dir="$TRAIN_DIR/$STAGE_NAME/seed_$seed"
        if [[ "$FORCE" -eq 0 ]] && _is_trained "$seed_dir/checkpoint.pt"; then continue; fi
        if mkdir "$CLAIM_DIR/${STAGE_NAME}-seed_${seed}" 2>/dev/null; then
            _run_train_cell "$seed" "$gpu"
        fi
    done
    : > "$STATE_DIR/workers/$gpu.done"
    echo "[$(ts)] [GPU $gpu] worker pass complete."
}

# ---------------------------------------------------------------------------
# Post-step (controller): eval seed_0 (with the trained graph + locked capacity) + promote.
# ---------------------------------------------------------------------------
_run_post_step() {
    cd "$REPO_ROOT"
    local seed0_dir="$TRAIN_DIR/$STAGE_NAME/seed_0"
    local eval_cfg="$seed0_dir/eval_config.yaml"
    echo "[$(ts)] POST-STEP: eval seed_0 ($SPLIT) + promote"
    # Build the eval config from the TRAINED seed_0 config so the evaluated model uses the SAME
    # graph and locked capacity the checkpoint was trained under. Drop sweep + init_modules.
    "$PYTHON_BIN" - "$seed0_dir/config.yaml" "$seed0_dir/checkpoint.pt" "$eval_cfg" <<'PY'
import sys, pathlib, yaml
src_cfg, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(pathlib.Path(src_cfg).read_text())
cfg["checkpoint_path"] = ckpt
cfg.pop("sweep", None)
cfg.pop("init_modules", None)
# Eval-only memory cap: the committed TRAINING batch_size can OOM the pad_packed unpack on
# long val sequences; batch size does not change eval metrics, only memory and speed.
cfg["batch_size"] = min(cfg.get("batch_size", 32), 32)
pathlib.Path(out).write_text(yaml.safe_dump(cfg))
PY
    mkdir -p "$REPO_ROOT/artifacts/eval"
    local eval_out="$REPO_ROOT/artifacts/eval/${STAGE_NAME}_${SPLIT}.json"
    "$PYTHON_BIN" "$REPO_ROOT/scripts/evaluate.py" \
        --config "$eval_cfg" --data-root "$DATA_ROOT" --split "$SPLIT" --output "$eval_out"
    local rc=$?
    if [[ "$rc" -ne 0 || ! -f "$eval_out" ]]; then
        echo "[$(ts)] EVAL FAILED (rc=$rc) or no output at $eval_out; NOT promoting." >&2
        return 1
    fi
    if ! "$PYTHON_BIN" "$REPO_ROOT/scripts/promote_checkpoint.py" "$TRAIN_DIR/$STAGE_NAME" --seed 0; then
        echo "[$(ts)] PROMOTE FAILED; canonical checkpoint not published." >&2
        return 1
    fi
    echo "[$(ts)] POST-STEP complete. eval at $eval_out, promoted artifacts/train/$STAGE_NAME/checkpoint.pt"
}

# ---------------------------------------------------------------------------
# Controller: live dashboard (Phase S cells, commit, Phase T cells), then post-step.
# ---------------------------------------------------------------------------
_run_controller() {
    cd "$REPO_ROOT"
    local -a seeds
    read -ra seeds <<< "$SEEDS_STR"
    local total=$((N_SWEEP_CELLS + 1 + ${#seeds[@]}))   # sweep cells + commit + train cells

    local stuck=0 n_fail=0
    while true; do
        local rows="" idx seed cell st state
        local n_ok=0 n_run=0 n_pend=0 n_oom=0
        n_fail=0
        # Phase S sweep cells.
        for ((idx = 0; idx < N_SWEEP_CELLS; idx++)); do
            cell="sweep-cell_${idx}"
            st=""; [[ -f "$STATUS_DIR/$cell" ]] && st="$(cat "$STATUS_DIR/$cell" 2>/dev/null)"
            if [[ "$st" == ok ]] || [[ -f "$SWEEP_ROOT/cell_$idx/cell_result.json" ]]; then state="OK"; n_ok=$((n_ok + 1))
            elif [[ "$st" == oom* ]]; then state="OOM-DROP"; n_oom=$((n_oom + 1))
            elif [[ "$st" == fail* ]]; then state="FAIL"; n_fail=$((n_fail + 1))
            elif [[ -d "$CLAIM_DIR/$cell" ]]; then state="RUNNING"; n_run=$((n_run + 1))
            else state="PENDING"; n_pend=$((n_pend + 1)); fi
            rows+="$(printf '  %-40s %s' "$cell" "$state")"$'\n'
        done
        # Commit.
        st=""; [[ -f "$STATUS_DIR/commit" ]] && st="$(cat "$STATUS_DIR/commit" 2>/dev/null)"
        if [[ "$st" == ok ]]; then state="OK"; n_ok=$((n_ok + 1))
        elif [[ "$st" == fail* ]]; then state="FAIL"; n_fail=$((n_fail + 1))
        elif [[ -d "$CLAIM_DIR/commit" ]]; then state="RUNNING"; n_run=$((n_run + 1))
        else state="PENDING"; n_pend=$((n_pend + 1)); fi
        rows+="$(printf '  %-40s %s' "commit (lr+batch winner)" "$state")"$'\n'
        # Phase T train cells.
        for seed in "${seeds[@]}"; do
            cell="${STAGE_NAME}-seed_${seed}"
            local seed_dir="$TRAIN_DIR/$STAGE_NAME/seed_$seed"
            if _is_trained "$seed_dir/checkpoint.pt"; then state="OK"; n_ok=$((n_ok + 1))
            elif [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == fail* ]]; then state="FAIL"; n_fail=$((n_fail + 1))
            elif [[ -d "$CLAIM_DIR/$cell" ]]; then state="RUNNING"; n_run=$((n_run + 1))
            else state="PENDING"; n_pend=$((n_pend + 1)); fi
            rows+="$(printf '  %-40s %s' "$cell" "$state")"$'\n'
        done

        clear 2>/dev/null || true
        echo "Module $MODULE ($STAGE_NAME) multi-GPU dispatcher -- $(ts)"
        echo "GPUs: $GPUS    data-root: $DATA_ROOT    sweep-cells: $N_SWEEP_CELLS    seeds: ${seeds[*]}"
        echo "OK:$n_ok  RUNNING:$n_run  PENDING:$n_pend  OOM-DROP:$n_oom  FAIL:$n_fail"
        echo "------------------------------------------------------"
        printf '%s' "$rows"

        if [[ $((n_ok + n_fail + n_oom)) -ge "$total" ]]; then break; fi

        local live=0 g wpid
        for g in ${GPUS//,/ }; do
            [[ -e "$STATE_DIR/workers/$g.done" ]] && continue
            if [[ ! -f "$STATE_DIR/workers/$g.pid" ]]; then live=$((live + 1)); continue; fi
            wpid="$(cat "$STATE_DIR/workers/$g.pid")"
            [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null && live=$((live + 1))
        done
        if [[ "$live" -eq 0 ]]; then stuck=1; break; fi
        sleep 5
    done

    echo ""
    if [[ "$stuck" -eq 1 ]]; then
        echo "[$(ts)] STUCK: no live workers remain but cells are not terminal. Re-run to resume." >&2
        return 1
    fi
    if [[ "$(cat "$STATUS_DIR/commit" 2>/dev/null)" != ok ]]; then
        echo "[$(ts)] COMMIT did not succeed; training was skipped. Inspect $LOG_DIR/$STAGE_NAME/commit_*.log." >&2
        return 1
    fi
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail training cell(s) FAILED -- not evaluating/promoting. Inspect logs and re-run." >&2
        return 1
    fi
    _run_post_step || exit 1
}

# ---------------------------------------------------------------------------
# Re-exec branch: a tmux pane (or backgrounded worker) invokes with _LOT_MODE set.
# ---------------------------------------------------------------------------
case "${_LOT_MODE:-}" in
    worker)     _run_worker "$_LOT_GPU"; exit $? ;;
    controller) _run_controller; exit $? ;;
esac

# ===========================================================================
# Launcher mode
# ===========================================================================
MODULE=""
GPUS="0,1"
SEEDS=(0 1 2)
DATA_ROOT="artifacts/"
SPLIT="val"
SKIP_CAPACITY=0
M1_CKPT="artifacts/train/module1_stage1/checkpoint.pt"
M2_CKPT=""
LOCK="configs/calibration/module2_graph_selection.yaml"
CW_LOCK="configs/calibration/constraint_weights.yaml"
CW_JSON=""
GRID="configs/calibration/capacity_grid.yaml"
SATBUDGET_YAML="configs/calibration/saturation_budgets.yaml"
FORCE=0
DRY_RUN=0
USE_TMUX=1
SESSION="lot_module"
RENDER_GRID_ONLY=""

usage() { sed -n '1,60p' "$0" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --module)        MODULE="$2"; shift 2 ;;
        --gpus)          GPUS="$2"; shift 2 ;;
        --seeds)
            shift; SEEDS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do SEEDS+=("$1"); shift; done
            ;;
        --data-root)     DATA_ROOT="$2"; shift 2 ;;
        --split)         SPLIT="$2"; shift 2 ;;
        --skip-capacity) SKIP_CAPACITY=1; shift ;;
        --m1-checkpoint) M1_CKPT="$2"; shift 2 ;;
        --m2-checkpoint) M2_CKPT="$2"; shift 2 ;;
        --lock)          LOCK="$2"; shift 2 ;;
        --weights-lock)  CW_LOCK="$2"; shift 2 ;;
        --grid)          GRID="$2"; shift 2 ;;
        --force)         FORCE=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        --render-grid-only) RENDER_GRID_ONLY="$2"; shift 2 ;;
        --no-tmux)       USE_TMUX=0; shift ;;
        --session)       SESSION="$2"; shift 2 ;;
        -h|--help)       usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

if [[ "$MODULE" != "1" && "$MODULE" != "2" && "$MODULE" != "3" && "$MODULE" != "4" ]]; then
    echo "ERROR: --module must be 1, 2, 3, or 4 (got '${MODULE:-}')." >&2; exit 2
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
if [[ -z "$PYTHON_BIN" ]]; then
    echo "ERROR: no python3 on PATH and PYTHON_BIN unset." >&2; exit 1
fi

IFS=',' read -ra GPU_ARR <<< "$GPUS"
TRAIN_DIR="$REPO_ROOT/artifacts/train"
LOG_DIR="$REPO_ROOT/logs"

# ---- module resolution (reads the GNN-selection lock for M2/M3) ----
_read_lock_winner() {
    if [[ ! -f "$LOCK" ]]; then
        echo "ERROR: GNN-selection lock not found at $LOCK. Run run_gnn_selection_multigpu.sh first to select and lock the Module 2 graph before the Module $MODULE dispatcher." >&2
        exit 1
    fi
    "$PYTHON_BIN" - "$LOCK" <<'PY'
import sys, yaml
lock = yaml.safe_load(open(sys.argv[1])) or {}
short, mode, cfg = lock.get("winner_short"), lock.get("winner_graph_mode"), lock.get("winner_config")
if not short or not mode or not cfg:
    sys.exit("ERROR: lock file missing winner_short/winner_graph_mode/winner_config")
print(f"{short}\t{mode}\t{cfg}")
PY
}

resolve_module() {
    case "$MODULE" in
        1)
            STAGE_NAME="module1_stage1"; BASE_GRAPH_TYPE=""; CAP_METHOD=""; BUDGET_KNOB=""
            INIT_JSON=""; USE_SATBUDGET=1 ;;
        2)
            local row short mode cfg
            row="$(_read_lock_winner)" || exit 1
            IFS=$'\t' read -r short mode cfg <<< "$row"
            WINNER_SHORT="$short"; WINNER_MODE="$mode"
            STAGE_NAME="$(basename "${cfg%.yaml}")"   # winner base config already carries graph.type
            BASE_GRAPH_TYPE=""; CAP_METHOD="module2_proxy"; BUDGET_KNOB="m2_hidden_dim"
            INIT_JSON="{\"module1\": \"$M1_CKPT\"}"; USE_SATBUDGET=1 ;;
        3)
            local row short mode cfg
            row="$(_read_lock_winner)" || exit 1
            IFS=$'\t' read -r short mode cfg <<< "$row"
            WINNER_SHORT="$short"; WINNER_MODE="$mode"
            STAGE_NAME="module123_stage3"; BASE_GRAPH_TYPE="$mode"; CAP_METHOD="module3_proxy"
            BUDGET_KNOB="m3_hidden_dim"
            [[ -z "$M2_CKPT" ]] && M2_CKPT="artifacts/train/$(basename "${cfg%.yaml}")/checkpoint.pt"
            INIT_JSON="{\"module1\": \"$M1_CKPT\", \"module2\": \"$M2_CKPT\"}"; USE_SATBUDGET=1 ;;
        4)
            local row short mode cfg
            row="$(_read_lock_winner)" || exit 1
            IFS=$'\t' read -r short mode cfg <<< "$row"
            WINNER_SHORT="$short"; WINNER_MODE="$mode"
            STAGE_NAME="full_cascade_finetune"; BASE_GRAPH_TYPE="$mode"; CAP_METHOD=""
            BUDGET_KNOB=""
            # No single INIT_JSON: module 4 warm-starts each seed from its OWN stage-3
            # per-seed checkpoint (see _stage4_seed_init_json), computed per seed below.
            INIT_JSON=""; USE_SATBUDGET=1 ;;
    esac
}

# _budget_missing_list: echo the required cascade sub-budget knobs still null (space-separated).
# M2 requires m2_hidden_dim. M3 requires m3_hidden_dim AND m2_hidden_dim. M1 has none.
# M4 has no capacity stage of its own (BUDGET_KNOB is empty) but STILL requires both
# m2_hidden_dim and m3_hidden_dim locked (it inherits the Module 2/3 capacities), so it is
# checked explicitly rather than via the BUDGET_KNOB early-return the other modules use.
_budget_missing_list() {
    if [[ "$MODULE" == "4" ]]; then
        "$PYTHON_BIN" - "$SATBUDGET_YAML" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1])) or {}
cascade = ((d.get("per_method") or {}).get("cascade") or {})
required = ["m2_hidden_dim", "m3_hidden_dim"]
print(" ".join(k for k in required if cascade.get(k) is None))
PY
        return
    fi
    [[ -z "$BUDGET_KNOB" ]] && return 0
    "$PYTHON_BIN" - "$SATBUDGET_YAML" "$BUDGET_KNOB" "$MODULE" <<'PY'
import sys, yaml
path, knob, module = sys.argv[1], sys.argv[2], sys.argv[3]
d = yaml.safe_load(open(path)) or {}
cascade = ((d.get("per_method") or {}).get("cascade") or {})
required = [knob]
if module == "3" and "m2_hidden_dim" not in required:
    required.append("m2_hidden_dim")
print(" ".join(k for k in required if cascade.get(k) is None))
PY
}

# _cw_stage_for_module: echo the per_stage.<key> the constraint-weight lock uses for the
# current $MODULE ("stage3" for M3, "stage4" for M4), or nothing for M1/M2 (no weight gate).
_cw_stage_for_module() {
    case "$MODULE" in
        3) echo stage3 ;;
        4) echo stage4 ;;
    esac
}

# _weights_missing_list: echo the constraint-weight lock keys still null for the current
# module's stage (M3 -> per_stage.stage3 equality/inequality/deviation, M4 -> per_stage.stage4
# equality/inequality/ade). Empty output means locked (or not M3/M4). Mirrors
# _budget_missing_list.
_weights_missing_list() {
    local stage; stage="$(_cw_stage_for_module)"
    [[ -z "$stage" ]] && return 0
    "$PYTHON_BIN" - "$CW_LOCK" "$stage" <<'PY'
import pathlib, sys, yaml
p, stage = pathlib.Path(sys.argv[1]), sys.argv[2]
d = (yaml.safe_load(p.read_text()) if p.exists() else {}) or {}
w = ((d.get("per_stage") or {}).get(stage) or {})
keys = ("equality_weight", "inequality_weight", "deviation_weight" if stage == "stage3" else "ade_weight")
print(" ".join(k for k in keys if w.get(k) is None))
PY
}

# _locked_weights_json: echo the locked weights for the current module's stage as JSON (empty
# if any required key is null, or not M3/M4).
_locked_weights_json() {
    local stage; stage="$(_cw_stage_for_module)"
    [[ -z "$stage" ]] && return 0
    "$PYTHON_BIN" - "$CW_LOCK" "$stage" <<'PY'
import json, pathlib, sys, yaml
p, stage = pathlib.Path(sys.argv[1]), sys.argv[2]
d = (yaml.safe_load(p.read_text()) if p.exists() else {}) or {}
w = ((d.get("per_stage") or {}).get(stage) or {})
keys = ("equality_weight", "inequality_weight", "deviation_weight" if stage == "stage3" else "ade_weight")
if all(w.get(k) is not None for k in keys):
    print(json.dumps({k: float(w[k]) for k in keys}))
PY
}

# _stage3_seed_missing_list: for module 4, echo the SEEDS whose stage-3 (module123_stage3)
# per-seed checkpoint is not yet trained (space-separated). Empty output means every seed's
# warm-start source is ready (or not module 4). Mirrors _budget_missing_list / _weights_missing_list.
_stage3_seed_missing_list() {
    [[ "$MODULE" != "4" ]] && return 0
    local seed missing=""
    for seed in "${SEEDS[@]}"; do
        _is_trained "$TRAIN_DIR/module123_stage3/seed_$seed/checkpoint.pt" || missing+="$seed "
    done
    echo "${missing% }"
}

# _stage4_seed_init_json <seed>: per-seed warm-start lineage for module 4 (decision 2026-07-22)
# -- ALL THREE cascade prefixes point at the SAME stage-3 per-seed checkpoint, so stage-4 seed
# s propagates stage-3 seed s's own pipeline variance instead of every stage-4 seed warm-starting
# from one shared stage-3 seed.
_stage4_seed_init_json() {
    local seed="$1" ckpt
    ckpt="$TRAIN_DIR/module123_stage3/seed_$seed/checkpoint.pt"
    printf '{"module1": "%s", "module2": "%s", "module3": "%s"}' "$ckpt" "$ckpt" "$ckpt"
}

# _stage4_fingerprint_init_modules_json: the sweep-entry validity fingerprint override for
# module 4 (decision 2026-07-24, incident: seeds 1/2 REFUSE with "no valid swept_hyperparams
# entry" because _stage4_seed_init_json gives each seed its OWN warm-start lineage, but the
# committed sweep fingerprint was folded from seed 0's stage-3 upstream). ALL THREE cascade
# prefixes point at the ONE canonical upstream (seed 0's stage-3 checkpoint, hardcoded -- NOT
# $FIRST_SEED, since the already-committed swept_hyperparams.yaml entry was folded against
# literal seed 0 regardless of which seed the operator's --seeds list starts with) so that
# train.py's sweep validity key stays pinned to "the checkpoint that produced the sweep",
# independent of each seed's actual (per-seed) warm-start lineage.
_stage4_fingerprint_init_modules_json() {
    local ckpt="$TRAIN_DIR/module123_stage3/seed_0/checkpoint.pt"
    printf '{"module1": "%s", "module2": "%s", "module3": "%s"}' "$ckpt" "$ckpt" "$ckpt"
}

# _render_derived_grid <out>: render a capacity grid whose CAP_METHOD points carry ALL the
# dispatcher-resolved fields (winner graph, resolved init_modules, and for M3 the locked M2
# width) so the capacity sweep runs on the selected family with the correct warm-start.
_render_derived_grid() {
    local out="$1"
    "$PYTHON_BIN" - "$GRID" "$out" "$CAP_METHOD" "$WINNER_MODE" "$SATBUDGET_YAML" "$MODULE" "$INIT_JSON" <<'PY'
import sys, json, yaml
grid_path, out, method, winner_mode, sat_path, module, init_s = sys.argv[1:8]
grid = yaml.safe_load(open(grid_path)) or {}
block = grid.get(method)
if not block:
    sys.exit(f"ERROR: grid {grid_path} has no {method} block")
init = json.loads(init_s) if init_s not in ("", "{}", "null") else None
m2_locked = None
if module == "3":
    sat = yaml.safe_load(open(sat_path)) or {}
    m2_locked = ((sat.get("per_method") or {}).get("cascade") or {}).get("m2_hidden_dim")
for pt in block.get("points", []):
    if isinstance(pt.get("graph"), dict):
        pt["graph"]["type"] = winner_mode
    else:
        pt["graph"] = {"type": winner_mode}
    if module == "3" and m2_locked is not None:
        pt["m2_hidden_dim"] = m2_locked
    if init is not None:
        pt["init_modules"] = dict(init)
yaml.safe_dump({method: block, "sweep_defaults": grid.get("sweep_defaults", {})}, open(out, "w"))
PY
}

# _gen_seed_config <out> <seed> [init_override_json]: write the per-seed TRAIN config (sweep
# ENABLED so the full run inherits the committed sweep, use_saturation_budget, init_modules,
# and for M3/M4 the winner graph). init_override_json, when non-empty, overrides the
# launcher-level $INIT_JSON for this one seed -- module 4's per-seed warm-start lineage (every
# seed inits from its OWN stage-3 checkpoint via _stage4_seed_init_json, not one shared file).
# For module 4 ONLY, also injects sweep.fingerprint_init_modules pinned to the canonical
# upstream (_stage4_fingerprint_init_modules_json) so the per-seed init_override above does not
# change which checkpoint the sweep-entry VALIDITY key folds (see train.py
# _fold_init_modules_fingerprint, decision 2026-07-24).
_gen_seed_config() {
    local out="$1" seed="$2" init_override="${3:-}"
    local init_json="$INIT_JSON"
    [[ -n "$init_override" ]] && init_json="$init_override"
    local fp_json=""
    [[ "$MODULE" == "4" ]] && fp_json="$(_stage4_fingerprint_init_modules_json)"
    "$PYTHON_BIN" - "$STAGE_NAME" "$seed" "$out" "$USE_SATBUDGET" 1 "$FIRST_SEED" "$init_json" "$BASE_GRAPH_TYPE" "$CW_JSON" "$fp_json" <<'PY'
import sys, json, yaml
sys.path.insert(0, "scripts/shell")
from _gen_seed_config import generate
name, seed, out, sb, sw, fs, init_s, graph_t, cw_s, fp_s = sys.argv[1:11]
base = yaml.safe_load(open(f"configs/experiments/{name}.yaml"))
init = json.loads(init_s) if init_s not in ("", "{}", "null") else None
cw = json.loads(cw_s) if cw_s not in ("", "{}", "null") else None
fp = json.loads(fp_s) if fp_s not in ("", "{}", "null") else None
cfg = generate(base, int(seed), satbudget=(sb == "1"), sweep=(sw == "1"),
               first_seed=int(fs), init_modules=init, constraint_weights=cw,
               fingerprint_init_modules=fp)
if graph_t not in ("", "none"):
    cfg["graph"] = {"type": graph_t}
yaml.safe_dump(cfg, open(out, "w"))
PY
}

# _gen_sweep_cell_config <seed_cfg> <lr> <batch> <out>: derive a Phase S cell config from the
# seed-0 train config (carries init_modules + capacity + graph), pinning lr+batch and disabling
# the sweep so the cell trains exactly one proxy point. Preserves sweep.fingerprint_init_modules
# from seed_cfg if present (module 4 only; a no-op key lookup for M1/M2/M3, which never set it)
# so a cell config that is later re-loaded through _sweep_fingerprint still folds the canonical
# upstream rather than silently losing the override when the sweep block is replaced.
_gen_sweep_cell_config() {
    "$PYTHON_BIN" - "$1" "$2" "$3" "$4" <<'PY'
import sys, yaml
seed_cfg, lr, batch, out = sys.argv[1:5]
cfg = yaml.safe_load(open(seed_cfg))
cfg.setdefault("optimizer", {})["lr"] = float(lr)
cfg["batch_size"] = int(batch)
prior_fp = (cfg.get("sweep") or {}).get("fingerprint_init_modules")
cfg["sweep"] = {"enabled": False}
if prior_fp:
    cfg["sweep"]["fingerprint_init_modules"] = prior_fp
yaml.safe_dump(cfg, open(out, "w"))
PY
}

# _emit_sweep_grid: print the lr x batch grid as "lr<TAB>batch" lines, from hp_sweep + the
# seed config's sweep block. No GPU touch (feasibility is handled by OOM-drop at run time).
_emit_sweep_grid() {
    "$PYTHON_BIN" - "$TRAIN_DIR/$STAGE_NAME/seed_$FIRST_SEED/config.yaml" <<'PY'
import sys, yaml
sys.path.insert(0, "src")
from trac.calibration import hp_sweep
cfg = yaml.safe_load(open(sys.argv[1]))
stage = cfg.get("stage")
sweep = cfg.get("sweep") or {}
lrs = sweep.get("lr_grid") or hp_sweep.lr_grid_for(stage)
batches = sweep.get("batch_candidates") or list(hp_sweep.DEFAULT_BATCH_CANDIDATES)
for lr in lrs:
    for b in batches:
        print(f"{lr}\t{b}")
PY
}

resolve_module
FIRST_SEED="${SEEDS[0]}"

# ---- render-grid-only (test/debug hook) ----
if [[ -n "$RENDER_GRID_ONLY" ]]; then
    if [[ -z "$CAP_METHOD" ]]; then
        echo "ERROR: --render-grid-only is only meaningful for Module 2 or 3 (which have a capacity stage)." >&2
        exit 2
    fi
    _render_derived_grid "$RENDER_GRID_ONLY"
    echo "[render-grid-only] wrote $RENDER_GRID_ONLY for $CAP_METHOD (graph=$WINNER_MODE)"
    exit 0
fi

# ---- dry-run ----
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] module=$MODULE  stage=$STAGE_NAME  gpus=${GPU_ARR[*]}  seeds=${SEEDS[*]}  split=$SPLIT"
    echo "[dry-run] base config: configs/experiments/$STAGE_NAME.yaml"
    [[ -n "${WINNER_SHORT:-}" ]] && echo "[dry-run] GNN winner: $WINNER_SHORT ($WINNER_MODE) from $LOCK"
    [[ -n "$INIT_JSON" ]] && echo "[dry-run] init_modules: $INIT_JSON"
    [[ -n "$BASE_GRAPH_TYPE" ]] && echo "[dry-run] inject graph into stage config: $BASE_GRAPH_TYPE"
    echo "[dry-run] use_saturation_budget: $USE_SATBUDGET"
    if [[ -n "$CAP_METHOD" ]]; then
        if [[ "$SKIP_CAPACITY" -eq 1 ]]; then
            echo "[dry-run] capacity stage: SKIPPED (--skip-capacity); proceeding to sweep+train at the locked $BUDGET_KNOB"
        else
            echo "[dry-run] capacity stage: run_capacity_sweep_multigpu.sh --methods $CAP_METHOD on a derived grid pinning graph=$WINNER_MODE, then STOP for the operator to lock per_method.cascade.$BUDGET_KNOB"
        fi
        dry_missing="$(_budget_missing_list)"
        if [[ -z "$dry_missing" ]]; then
            echo "[dry-run] budget-lock gate: required cascade sub-budget knob(s) LOCKED (sweep+train may proceed)"
        else
            echo "[dry-run] budget-lock gate: required cascade sub-budget knob(s) still NULL [$dry_missing] (sweep+train would REFUSE until locked)"
        fi
        if [[ "$MODULE" == "3" ]]; then
            dry_w_missing="$(_weights_missing_list)"
            if [[ -z "$dry_w_missing" ]]; then
                echo "[dry-run] constraint-weight gate: stage-3 weights LOCKED in $CW_LOCK: $(_locked_weights_json)"
            else
                echo "[dry-run] constraint-weight gate: key(s) still NULL [$dry_w_missing] in $CW_LOCK (sweep+train would REFUSE; run scripts/sweep_m3_weights.py between the capacity stage and --skip-capacity)"
            fi
        fi
    elif [[ "$MODULE" == "4" ]]; then
        echo "[dry-run] capacity stage: NONE (module 4 reuses the m2_hidden_dim/m3_hidden_dim already locked by Modules 2/3); trains use_saturation_budget"
        dry_missing="$(_budget_missing_list)"
        if [[ -z "$dry_missing" ]]; then
            echo "[dry-run] budget-lock gate: required cascade sub-budget knob(s) LOCKED (sweep+train may proceed)"
        else
            echo "[dry-run] budget-lock gate: required cascade sub-budget knob(s) still NULL [$dry_missing] (sweep+train would REFUSE until locked)"
        fi
        dry_w_missing="$(_weights_missing_list)"
        if [[ -z "$dry_w_missing" ]]; then
            echo "[dry-run] constraint-weight gate: stage-4 weights LOCKED in $CW_LOCK: $(_locked_weights_json)"
        else
            echo "[dry-run] constraint-weight gate: key(s) still NULL [$dry_w_missing] in $CW_LOCK (sweep+train would REFUSE; run scripts/sweep_stage4_weights.py before this dispatcher)"
        fi
        dry_seed_missing="$(_stage3_seed_missing_list)"
        if [[ -z "$dry_seed_missing" ]]; then
            echo "[dry-run] stage-3 seed-checkpoint gate: module123_stage3 checkpoint present for every seed (warm-start sources ready)"
        else
            echo "[dry-run] stage-3 seed-checkpoint gate: missing/untrained seed(s) [$dry_seed_missing] (sweep+train would REFUSE until Module 3 finishes those seeds)"
        fi
        echo "[dry-run] sweep fingerprint override (pins sweep-entry validity to the canonical upstream, independent of each seed's own warm-start): $(_stage4_fingerprint_init_modules_json)"
        for seed in "${SEEDS[@]}"; do
            echo "[dry-run] seed_$seed init_modules (per-seed warm-start lineage): $(_stage4_seed_init_json "$seed")"
        done
    else
        echo "[dry-run] capacity stage: NONE (M1 width already locked); trains use_saturation_budget"
    fi
    echo "[dry-run] Phase S lr+batch sweep cells (each a GPU job; OOM cells drop):"
    nS=0
    while IFS=$'\t' read -r lr b; do
        [[ -z "$lr" ]] && continue
        printf '  %-40s %s\n' "sweep-cell_${nS}" "SWEEP lr=$lr batch=$b (cuda)"
        nS=$((nS + 1))
    done < <(
        "$PYTHON_BIN" - "$STAGE_NAME" <<'PY'
import sys, yaml
sys.path.insert(0, "src")
from trac.calibration import hp_sweep
cfg = yaml.safe_load(open(f"configs/experiments/{sys.argv[1]}.yaml"))
stage = cfg.get("stage")
sweep = cfg.get("sweep") or {}
for lr in (sweep.get("lr_grid") or hp_sweep.lr_grid_for(stage)):
    for b in (sweep.get("batch_candidates") or list(hp_sweep.DEFAULT_BATCH_CANDIDATES)):
        print(f"{lr}\t{b}")
PY
    )
    echo "[dry-run] total sweep cells: $nS"
    echo "[dry-run] commit: train.py --sweep-commit (selects the lr+batch winner; gates training)"
    echo "[dry-run] Phase T training cells (inherit the committed sweep):"
    for seed in "${SEEDS[@]}"; do
        printf '  %-40s %s\n' "${STAGE_NAME}-seed_${seed}" "TRAIN -> $TRAIN_DIR/$STAGE_NAME/seed_$seed"
    done
    echo "[dry-run] post: eval seed_0 ($SPLIT) + promote seed_0 -> artifacts/train/$STAGE_NAME/checkpoint.pt"
    exit 0
fi

# ---- capacity stage (M2/M3) ----
if [[ -n "$CAP_METHOD" && "$SKIP_CAPACITY" -eq 0 ]]; then
    derived_grid="$TRAIN_DIR/$STAGE_NAME/derived_capacity_grid.yaml"
    mkdir -p "$(dirname "$derived_grid")"
    _render_derived_grid "$derived_grid"
    echo "[$(ts)] capacity stage: sweeping $CAP_METHOD on $derived_grid (graph pinned to $WINNER_MODE)"
    bash "$REPO_ROOT/scripts/shell/run_capacity_sweep_multigpu.sh" \
        --methods "$CAP_METHOD" --grid-from "$derived_grid" \
        --gpus "$GPUS" --data-root "$DATA_ROOT" $([[ "$USE_TMUX" -eq 0 ]] && echo --no-tmux)
    cap_rc=$?
    if [[ "$cap_rc" -ne 0 ]]; then
        echo "[$(ts)] CAPACITY STAGE FAILED (rc=$cap_rc). Do NOT lock a budget. Inspect the logs and re-run." >&2
        exit "$cap_rc"
    fi
    echo ""
    echo "[$(ts)] CAPACITY STAGE COMPLETE. Review artifacts/calibration/capacity_sweep.json, then LOCK the budget by filling:"
    echo "    per_method.cascade.$BUDGET_KNOB   in $SATBUDGET_YAML"
    [[ "$MODULE" == "3" ]] && echo "    (and ensure per_method.cascade.m2_hidden_dim is already locked from the Module 2 run)"
    echo "  Then re-run this command with --skip-capacity to sweep+train at the locked capacity."
    exit 0
fi

# ---- budget-lock gate ----
gate_missing="$(_budget_missing_list)"
if [[ -n "$gate_missing" ]]; then
    echo "[$(ts)] REFUSE: required cascade sub-budget knob(s) [$gate_missing] still null in $SATBUDGET_YAML." >&2
    if [[ "$MODULE" == "4" ]]; then
        echo "  Module 4 has no capacity stage of its own; lock m2_hidden_dim via the Module 2 capacity stage and m3_hidden_dim via the Module 3 capacity stage first." >&2
    else
        echo "  Run the capacity stage (without --skip-capacity), review capacity_sweep.json, and lock the named sub-key(s) before sweeping/training." >&2
    fi
    exit 1
fi

# ---- constraint-weight lock gate (modules 3 and 4 only) ----
# Stage 3/4 must never silently train at an un-swept default weighting, so the lr+batch
# sweep and training refuse until the respective weight sweep has run and been locked.
w_missing="$(_weights_missing_list)"
if [[ -n "$w_missing" ]]; then
    if [[ "$MODULE" == "4" ]]; then
        echo "[$(ts)] REFUSE: stage-4 constraint-weight key(s) [$w_missing] still null in $CW_LOCK." >&2
        echo "  Run the Stage-4 ADE-weight sweep before this dispatcher:" >&2
        echo "      python scripts/sweep_stage4_weights.py --gpus $GPUS --data-root $DATA_ROOT" >&2
        echo "  then review artifacts/calibration/stage4_weight_sweep.json and lock per_stage.stage4 in $CW_LOCK." >&2
    else
        echo "[$(ts)] REFUSE: stage-3 constraint-weight key(s) [$w_missing] still null in $CW_LOCK." >&2
        echo "  Run the constraint-weight sweep between the capacity stage and --skip-capacity:" >&2
        echo "      python scripts/sweep_m3_weights.py --gpus $GPUS --data-root $DATA_ROOT" >&2
        echo "  then review artifacts/calibration/m3_weight_sweep.json and lock per_stage.stage3 in $CW_LOCK." >&2
    fi
    exit 1
fi
CW_JSON="$(_locked_weights_json)"
if [[ "$MODULE" == "3" ]]; then
    echo "[$(ts)] stage-3 constraint weights locked: $CW_JSON"
elif [[ "$MODULE" == "4" ]]; then
    echo "[$(ts)] stage-4 constraint weights locked: $CW_JSON"
fi

# ---- stage-3 seed-checkpoint gate (module 4 only) ----
# Stage 4 warm-starts each seed from its OWN stage-3 per-seed checkpoint, so it refuses
# (rather than crashing mid-sweep) if any seed's Module 3 training has not produced one yet.
if [[ "$MODULE" == "4" ]]; then
    seed_missing="$(_stage3_seed_missing_list)"
    if [[ -n "$seed_missing" ]]; then
        echo "[$(ts)] REFUSE: module123_stage3 checkpoint missing/untrained for seed(s) [$seed_missing]." >&2
        echo "  Stage 4 warm-starts per-seed from artifacts/train/module123_stage3/seed_<n>/checkpoint.pt;" >&2
        echo "  rerun bash scripts/shell/run_module3_multigpu.sh --skip-capacity until every seed is trained." >&2
        exit 1
    fi
fi

# ---- generate per-seed TRAIN configs + per-cell SWEEP configs ----
echo "[$(ts)] generating per-seed configs under $TRAIN_DIR/$STAGE_NAME/"
for seed in "${SEEDS[@]}"; do
    seed_dir="$TRAIN_DIR/$STAGE_NAME/seed_$seed"
    mkdir -p "$seed_dir"
    if [[ "$MODULE" == "4" ]]; then
        _gen_seed_config "$seed_dir/config.yaml" "$seed" "$(_stage4_seed_init_json "$seed")"
    else
        _gen_seed_config "$seed_dir/config.yaml" "$seed"
    fi
done

SWEEP_ROOT="$TRAIN_DIR/$STAGE_NAME/seed_$FIRST_SEED/_sweep"
mkdir -p "$SWEEP_ROOT"
echo "[$(ts)] enumerating lr+batch sweep cells under $SWEEP_ROOT/"
N_SWEEP_CELLS=0
while IFS=$'\t' read -r lr b; do
    [[ -z "$lr" ]] && continue
    cell_dir="$SWEEP_ROOT/cell_$N_SWEEP_CELLS"
    mkdir -p "$cell_dir"
    _gen_sweep_cell_config "$TRAIN_DIR/$STAGE_NAME/seed_$FIRST_SEED/config.yaml" "$lr" "$b" "$cell_dir/config.yaml"
    N_SWEEP_CELLS=$((N_SWEEP_CELLS + 1))
done < <(_emit_sweep_grid)
if [[ "$N_SWEEP_CELLS" -eq 0 ]]; then
    echo "ERROR: no lr+batch sweep cells enumerated (empty grid?)." >&2; exit 1
fi
echo "[$(ts)] $N_SWEEP_CELLS sweep cell(s) prepared."

STATE_DIR="${TMPDIR:-/tmp}/lot_module_${MODULE}_$$"
CLAIM_DIR="$STATE_DIR/claims"; STATUS_DIR="$STATE_DIR/status"
mkdir -p "$CLAIM_DIR" "$STATUS_DIR" "$STATE_DIR/workers"

SEEDS_STR="${SEEDS[*]}"
export PYTHON_BIN DATA_ROOT SPLIT GPUS TRAIN_DIR LOG_DIR STATE_DIR CLAIM_DIR STATUS_DIR
export SEEDS_STR FIRST_SEED STAGE_NAME SWEEP_ROOT N_SWEEP_CELLS FORCE MODULE

# ---- --no-tmux fallback: background a worker per GPU, then post-step inline ----
if [[ "$USE_TMUX" -eq 0 ]] || ! command -v tmux >/dev/null 2>&1; then
    [[ "$USE_TMUX" -eq 1 ]] && echo "[$(ts)] tmux not found; falling back to --no-tmux mode." >&2
    echo "[$(ts)] launching ${#GPU_ARR[@]} worker(s) in background (no tmux dashboard)."
    pids=()
    for gpu in "${GPU_ARR[@]}"; do ( _LOT_GPU="$gpu"; _run_worker "$gpu" ) & pids+=("$!"); done
    for pid in "${pids[@]}"; do wait "$pid"; done
    if [[ "$(cat "$STATUS_DIR/commit" 2>/dev/null)" != ok ]]; then
        echo "[$(ts)] commit did not succeed; training skipped. See $LOG_DIR/$STAGE_NAME/commit_*.log." >&2; exit 1
    fi
    n_fail=0
    for seed in "${SEEDS[@]}"; do
        _is_trained "$TRAIN_DIR/$STAGE_NAME/seed_$seed/checkpoint.pt" && continue
        n_fail=$((n_fail + 1)); echo "  FAIL/INCOMPLETE: ${STAGE_NAME}-seed_${seed}" >&2
    done
    if [[ "$n_fail" -gt 0 ]]; then echo "[$(ts)] $n_fail training cell(s) failed; not promoting." >&2; exit 1; fi
    _run_post_step || exit 1
    echo "[$(ts)] done. State dir: $STATE_DIR"
    exit 0
fi

# ---- tmux dashboard: controller pane + one pane per GPU ----
cat > "$STATE_DIR/env.sh" <<EOF
export PATH=$(printf '%q' "$PATH")
export PYTHONPATH=$(printf '%q' "$PYTHONPATH")
export PYTHON_BIN=$(printf '%q' "$PYTHON_BIN")
$([ -n "${CONDA_PREFIX:-}" ]      && printf 'export CONDA_PREFIX=%q\n' "$CONDA_PREFIX")
$([ -n "${CONDA_DEFAULT_ENV:-}" ] && printf 'export CONDA_DEFAULT_ENV=%q\n' "$CONDA_DEFAULT_ENV")
$([ -n "${LD_LIBRARY_PATH:-}" ]   && printf 'export LD_LIBRARY_PATH=%q\n' "$LD_LIBRARY_PATH")
export DATA_ROOT=$(printf '%q' "$DATA_ROOT")
export SPLIT=$(printf '%q' "$SPLIT")
export GPUS=$(printf '%q' "$GPUS")
export TRAIN_DIR=$(printf '%q' "$TRAIN_DIR")
export LOG_DIR=$(printf '%q' "$LOG_DIR")
export STATE_DIR=$(printf '%q' "$STATE_DIR")
export CLAIM_DIR=$(printf '%q' "$CLAIM_DIR")
export STATUS_DIR=$(printf '%q' "$STATUS_DIR")
export SEEDS_STR=$(printf '%q' "$SEEDS_STR")
export FIRST_SEED=$(printf '%q' "$FIRST_SEED")
export STAGE_NAME=$(printf '%q' "$STAGE_NAME")
export SWEEP_ROOT=$(printf '%q' "$SWEEP_ROOT")
export N_SWEEP_CELLS=$(printf '%q' "$N_SWEEP_CELLS")
export FORCE=$FORCE
export MODULE=$(printf '%q' "$MODULE")
export USE_PTY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF

pane_cmd() {  # $1=mode  $2=gpu(optional)
    local mode="$1" gpu="${2:-}"
    local gpu_env=""
    [[ -n "$gpu" ]] && gpu_env="_LOT_GPU=$(printf '%q' "$gpu") "
    printf 'cd %q && source %q && _LOT_MODE=%s %sbash %q' \
        "$REPO_ROOT" "$STATE_DIR/env.sh" "$mode" "$gpu_env" "$SCRIPT_PATH"
}

tmux has-session -t "$SESSION" 2>/dev/null && tmux kill-session -t "$SESSION"
tmux new-session -d -s "$SESSION" -n dispatch

ctrl_pane="$(tmux list-panes -t "$SESSION:dispatch" -F '#{pane_id}' | head -1)"
tmux send-keys -t "$ctrl_pane" "$(pane_cmd controller)" C-m
for gpu in "${GPU_ARR[@]}"; do
    pane="$(tmux split-window -v -t "$SESSION:dispatch" -P -F '#{pane_id}')"
    tmux send-keys -t "$pane" "$(pane_cmd worker "$gpu")" C-m
done
tmux select-layout -t "$SESSION:dispatch" even-vertical >/dev/null
tmux select-pane -t "$SESSION:dispatch.0"

echo "[$(ts)] tmux session '$SESSION' started: 1 controller pane + ${#GPU_ARR[@]} GPU pane(s)."
echo "[$(ts)] state dir: $STATE_DIR"
if [[ -t 1 ]]; then
    tmux attach-session -t "$SESSION"
else
    echo "[$(ts)] non-interactive stdout; running detached. Attach with: tmux attach -t $SESSION"
fi
