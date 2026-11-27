#!/usr/bin/env bash
# TRAC: Module for run capacity sweep multigpu (scripts/shell/run_capacity_sweep_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# run_capacity_sweep_multigpu.sh — parallel multi-GPU dispatcher for the Phase 3.9
# parameter-budget capacity sweep, with a tmux multi-pane progress dashboard.
#
# This is the capacity-sweep analogue of run_phase4_baselines_multigpu.sh. It trains
# + evaluates every (method, capacity-point, seed) cell across the GPUs in --gpus, one
# cell per GPU at a time, pulling the next cell dynamically as each GPU frees up (atomic
# mkdir-claim, so heavy cells and light cells self-balance). The serial harness
# scripts/run_capacity_sweep.py runs every cell on GPU 0 one at a time; this dispatcher
# saturates both GPUs instead and rebuilds the identical capacity_sweep.json.
#
# Per-cell layout (the shell<->python contract; see run_capacity_sweep.py):
#   <sweep-root>/<method>/point_<i>/seed_<N>/{config.yaml, checkpoint.pt, eval.json}
# Configs are written up front by `run_capacity_sweep.py --emit-configs`; the cell list
# comes from `--plan-cells`; the final aggregate comes from `--aggregate-cells`. The
# shell only dispatches train.py + evaluate.py per cell across the GPUs.
#
# NO SATURATION-BUDGET GUARD (deliberate — key difference from the Phase 4 dispatcher):
# the Phase 4 script REFUSEs/WARNs when configs/calibration/saturation_budgets.yaml is
# all-null, because it CONSUMES those budgets. This sweep is what PRODUCES them, so it
# must run happily against the shipped all-null YAML. Do not add a satbudget guard here.
#
# Idempotent: a cell whose eval.json exists (and whose checkpoint.pt carries an epoch
# key) is skipped unless --force. An interrupted run resumes by re-invoking the same
# command — the eval.json presence check, not the per-run claim dir, is the skip signal.
#
# Usage:
#   bash scripts/shell/run_capacity_sweep_multigpu.sh \
#       [--gpus 0,1] [--seeds 0 1] [--data-root artifacts/] \
#       [--grid-from configs/calibration/capacity_grid.yaml] \
#       [--output artifacts/calibration/capacity_sweep.json] \
#       [--sweep-root artifacts/calibration/sweep] \
#       [--all-swept | --methods <comma-list>] \
#       [--force] [--dry-run] [--no-tmux] [--skip-aggregate] \
#       [--session lot_sweep] [--epochs N] [--eval-split val]
#
# --all-swept (default) sweeps the 6 standard methods (module1_proxy,
# trajectron_pp_{strict,native}, mtrajrec_{strict,native}, transformer_interp) — the
# same set scripts/run_capacity_sweep.py defines as _ALL_SWEPT. --methods a,b restricts
# to the named methods (e.g. --methods full_cascade_confirm for the confirmatory run).
# --epochs N forwards --epochs to train.py (e.g. 1 for a quick smoke).
# --eval-split S (default val) is the split the post-train capacity metric is evaluated on;
# training always uses each config's own split (train), so the sweep is train->S.
#
# Requirements: project .venv active (or `uv run` / PYTHON_BIN pointed at it),
# tmux >= 3 (unless --no-tmux), bash >= 4.
#
# Internal re-exec vars (set by the launcher when spawning panes; do not set by hand):
# _LOT_MODE=worker|controller, _LOT_GPU=<id>, plus the exports in $STATE_DIR/env.sh.

set -uo pipefail

if [ "${BASH_VERSINFO[0]}" -lt 4 ]; then
    echo "ERROR: requires bash >= 4. Current: $BASH_VERSION" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_PATH="$REPO_ROOT/scripts/shell/run_capacity_sweep_multigpu.sh"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# _is_trained: returns 0 only if $1 exists AND contains an epoch key. A crashed cell
# never reaches the final checkpoint write, so it has no epoch-bearing checkpoint.pt —
# this gate catches any stale init masquerade (same gate as the Phase 4 dispatcher).
_is_trained() {
  [ -e "$1" ] || return 1
  "$PYTHON_BIN" -c "
import torch, sys
d = torch.load('$1', map_location='cpu', weights_only=False)
sys.exit(0 if isinstance(d, dict) and 'epoch' in d else 1)
" 2>/dev/null
}

# _is_oom_failure <rc> <logfile>: returns 0 (true) when a cell failure looks like an
# out-of-memory event. Catches BOTH the clean PyTorch traceback ("out of memory" /
# "OutOfMemoryError" / "CUBLAS_STATUS_ALLOC_FAILED") AND the kernel OOM-killer SIGKILL
# (rc 137) or SIGABRT (rc 134), which emit NO grep-able Python string. OOM cells are
# DROPPED from the saturation curve and do NOT block the aggregate (operator decision
# 2026-06-08: "if we OOM anywhere, use what is available rather than withhold output").
# Genuine non-OOM crashes (rc 1 with a real traceback) keep status 'fail' and still block.
_is_oom_failure() {
  local rc="$1" log="$2"
  [[ "$rc" -eq 137 || "$rc" -eq 134 ]] && return 0
  [[ -f "$log" ]] && grep -qiE "out of memory|outofmemoryerror|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory" "$log" && return 0
  return 1
}

# _load_cells: read $STATE_DIR/cells.tsv ("method<TAB>idx<TAB>seed") into CELLS as
# "method::idx::seed". The launcher generates cells.tsv once up front via --plan-cells.
_load_cells() {
    CELLS=()
    local m i s
    while IFS=$'\t' read -r m i s; do
        [[ -z "$m" ]] && continue
        CELLS+=("${m}::${i}::${s}")
    done < "$STATE_DIR/cells.tsv"
}

# ---------------------------------------------------------------------------
# Per-cell train+eval (shared by worker and --no-tmux paths)
# ---------------------------------------------------------------------------
_run_cell() {
    local method="$1" idx="$2" seed="$3" gpu="$4"
    local cell="${method}-point_${idx}-seed_${seed}"
    local cell_dir="$SWEEP_ROOT/$method/point_$idx/seed_$seed"
    local cfg="$cell_dir/config.yaml"
    local completed=0
    mkdir -p "$LOG_DIR/sweep/$method"
    local log="$LOG_DIR/sweep/$method/point_${idx}_seed_${seed}_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"

    # On a catchable interrupt mark the cell failed and release the claim, so the
    # controller never sees a permanent RUNNING ghost. SIGKILL/OOM cannot be trapped;
    # the controller's liveness check covers that case.
    trap '[[ "$completed" -eq 1 ]] || { echo "fail rc=interrupted" > "$STATUS_DIR/$cell"; rmdir "$CLAIM_DIR/$cell" 2>/dev/null; }' INT TERM HUP

    echo "[$(ts)] [GPU $gpu] START $cell -> $log"
    # Pin the process to one physical GPU and address it as cuda:0, so a stray unindexed
    # allocation cannot land on GPU 0 and collide with a peer.
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local rc
    if [[ "${USE_PTY:-0}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
        # Run train.py under a PTY (util-linux `script`) so tqdm redraws bars in place.
        local cmd
        printf -v cmd '%q %q --config %q --data-root %q --output-dir %q --device cuda:0' \
            "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" "$cfg" "$DATA_ROOT" "$cell_dir"
        [[ -n "${EPOCHS:-}" ]] && printf -v cmd '%s --epochs %q' "$cmd" "$EPOCHS"
        CUDA_VISIBLE_DEVICES="$gpu" script -q -e -c "$cmd" "$log"
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
            --config "$cfg" \
            --data-root "$DATA_ROOT" \
            --output-dir "$cell_dir" \
            --device "cuda:0" ${EPOCHS:+--epochs "$EPOCHS"} 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
    fi

    # Evaluate only if training produced a real (epoch-bearing) checkpoint. evaluate.py
    # needs no --device: CUDA_VISIBLE_DEVICES already restricts it to the pinned GPU.
    if [[ "$rc" -eq 0 ]] && _is_trained "$cell_dir/checkpoint.pt"; then
        echo "[$(ts)] [GPU $gpu] EVAL  $cell" | tee -a "$log"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/evaluate.py" \
            --config "$cfg" \
            --data-root "$DATA_ROOT" \
            --checkpoint "$cell_dir/checkpoint.pt" \
            --split "$EVAL_SPLIT" \
            --device cuda:0 \
            --output "$cell_dir/eval.json" >>"$log" 2>&1
        rc=$?
    fi
    completed=1
    trap - INT TERM HUP

    if [[ "$rc" -eq 0 ]] && [[ -f "$cell_dir/eval.json" ]]; then
        echo "ok" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] DONE  $cell"
    elif _is_oom_failure "$rc" "$log"; then
        echo "oom rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] OOM   $cell (rc=$rc) — DROPPED from curve, non-blocking. See $log" >&2
    else
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] FAIL  $cell (rc=$rc) — see $log" >&2
    fi
}

# A GPU worker walks every cell once, claiming each uncompleted cell atomically. Because
# the loop visits every cell, the last worker to reach a still-unclaimed cell runs it —
# so no cell is left behind, and free GPUs pick up the next cell without a dispatcher.
_run_worker() {
    local gpu="$1"
    _load_cells
    mkdir -p "$STATE_DIR/workers"
    echo "$$" > "$STATE_DIR/workers/$gpu.pid"
    local entry method rest idx seed cell cell_dir
    for entry in "${CELLS[@]}"; do
        method="${entry%%::*}"; rest="${entry#*::}"; idx="${rest%%::*}"; seed="${rest##*::}"
        cell="${method}-point_${idx}-seed_${seed}"
        cell_dir="$SWEEP_ROOT/$method/point_$idx/seed_$seed"
        if [[ "$FORCE" -eq 0 ]] && [[ -f "$cell_dir/eval.json" ]] && _is_trained "$cell_dir/checkpoint.pt"; then
            continue
        fi
        if mkdir "$CLAIM_DIR/$cell" 2>/dev/null; then
            _run_cell "$method" "$idx" "$seed" "$gpu"
        fi
    done
    : > "$STATE_DIR/workers/$gpu.done"
    echo "[$(ts)] [GPU $gpu] worker pass complete."
}

# ---------------------------------------------------------------------------
# Aggregate: rebuild capacity_sweep.json from the per-cell eval.json files.
# ---------------------------------------------------------------------------
_run_aggregate() {
    cd "$REPO_ROOT"
    echo "[$(ts)] AGGREGATE: building $OUTPUT from per-cell eval.json under $SWEEP_ROOT"
    # shellcheck disable=SC2086  # PY_METHOD_ARGS and SEEDS_STR must word-split into argv.
    "$PYTHON_BIN" scripts/run_capacity_sweep.py $PY_METHOD_ARGS \
        --grid-from "$GRID" \
        --seeds $SEEDS_STR \
        --data-root "$DATA_ROOT" \
        --output "$OUTPUT" \
        --aggregate-cells "$SWEEP_ROOT"
    echo "[$(ts)] AGGREGATE complete. capacity_sweep.json at $OUTPUT"
}

# ---------------------------------------------------------------------------
# Controller: live status dashboard, then the aggregate step.
# ---------------------------------------------------------------------------
_run_controller() {
    cd "$REPO_ROOT"
    _load_cells
    local total=${#CELLS[@]}

    local n_done=0 n_fail=0 n_run=0 n_pend=0 n_oom=0
    local stuck=0
    while true; do
        n_done=0; n_fail=0; n_run=0; n_pend=0; n_oom=0
        local rows="" st=""
        local entry method rest idx seed cell cell_dir state
        for entry in "${CELLS[@]}"; do
            method="${entry%%::*}"; rest="${entry#*::}"; idx="${rest%%::*}"; seed="${rest##*::}"
            cell="${method}-point_${idx}-seed_${seed}"
            cell_dir="$SWEEP_ROOT/$method/point_$idx/seed_$seed"
            st=""; [[ -f "$STATUS_DIR/$cell" ]] && st="$(cat "$STATUS_DIR/$cell" 2>/dev/null)"
            if [[ -f "$cell_dir/eval.json" ]] && _is_trained "$cell_dir/checkpoint.pt"; then
                state="OK"; n_done=$((n_done + 1))
            elif [[ "$st" == oom* ]]; then
                # OOM is terminal AND non-blocking: the point is dropped from the curve,
                # the aggregate still runs (operator decision 2026-06-08).
                state="OOM-DROP"; n_oom=$((n_oom + 1))
            elif [[ "$st" == fail* ]]; then
                state="FAIL"; n_fail=$((n_fail + 1))
            elif [[ -d "$CLAIM_DIR/$cell" ]]; then
                state="RUNNING"; n_run=$((n_run + 1))
            else
                state="PENDING"; n_pend=$((n_pend + 1))
            fi
            rows+="$(printf '  %-44s %s' "$cell" "$state")"$'\n'
        done

        clear 2>/dev/null || true
        echo "Capacity-sweep multi-GPU dispatcher — $(ts)"
        echo "GPUs: $GPUS    data-root: $DATA_ROOT    sweep-root: $SWEEP_ROOT    cells: $total"
        echo "OK:$n_done  RUNNING:$n_run  PENDING:$n_pend  OOM-DROP:$n_oom  FAIL:$n_fail"
        echo "------------------------------------------------------"
        printf '%s' "$rows"

        # OOM-dropped cells are terminal and do NOT block completion.
        if [[ $((n_done + n_fail + n_oom)) -ge "$total" ]]; then
            break
        fi

        # Liveness net: stop instead of polling forever if no worker can still progress
        # (covers SIGKILL/OOM-killed worker panes).
        local live=0 g wpid
        for g in ${GPUS//,/ }; do
            [[ -e "$STATE_DIR/workers/$g.done" ]] && continue
            if [[ ! -f "$STATE_DIR/workers/$g.pid" ]]; then
                live=$((live + 1)); continue          # spawned, not yet started
            fi
            wpid="$(cat "$STATE_DIR/workers/$g.pid")"
            if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
                live=$((live + 1))
            fi
        done
        if [[ "$live" -eq 0 ]]; then
            stuck=1
            break
        fi

        sleep 5
    done

    echo ""
    if [[ "$stuck" -eq 1 ]]; then
        echo "[$(ts)] STUCK: no live workers remain but $((n_run + n_pend)) cell(s) are not terminal." >&2
        echo "[$(ts)] Re-run the same command to resume (completed cells are skipped). Skipping aggregate." >&2
        return 1
    fi
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail cell(s) FAILED (non-OOM) — skipping aggregate. Inspect logs under $LOG_DIR/sweep/." >&2
        echo "[$(ts)] Fix the cause and re-run; completed cells are skipped." >&2
        return 1
    fi
    if [[ "$n_oom" -gt 0 ]]; then
        echo "[$(ts)] $n_oom cell(s) OOM-DROPPED — proceeding with aggregate from available cells." >&2
        echo "[$(ts)] They are recorded under each method's saturation.dropped_cells in the output JSON; review before locking a budget." >&2
        local e m r i s c
        for e in "${CELLS[@]}"; do
            m="${e%%::*}"; r="${e#*::}"; i="${r%%::*}"; s="${r##*::}"; c="${m}-point_${i}-seed_${s}"
            [[ -f "$STATUS_DIR/$c" ]] && [[ "$(cat "$STATUS_DIR/$c" 2>/dev/null)" == oom* ]] && echo "    OOM-DROP: $c" >&2
        done
    fi
    if [[ "$SKIP_AGG" -eq 1 ]]; then
        echo "[$(ts)] All cells trained+evaluated. --skip-aggregate set; not writing capacity_sweep.json."
        return 0
    fi
    _run_aggregate
}

# ---------------------------------------------------------------------------
# Re-exec branch: a tmux pane invokes this script with _LOT_MODE set after sourcing
# env.sh. Everything the mode needs is already exported.
# ---------------------------------------------------------------------------
case "${_LOT_MODE:-}" in
    worker)     _run_worker "$_LOT_GPU"; exit $? ;;
    controller) _run_controller; exit $? ;;
esac

# ===========================================================================
# Launcher mode
# ===========================================================================
GPUS="0,1"
SEEDS=(0 1)
DATA_ROOT="artifacts/"
GRID="configs/calibration/capacity_grid.yaml"
OUTPUT="artifacts/calibration/capacity_sweep.json"
SWEEP_ROOT="artifacts/calibration/sweep"
ALL_SWEPT=1
METHODS=""
FORCE=0
DRY_RUN=0
USE_TMUX=1
SKIP_AGG=0
SESSION="lot_sweep"
EPOCHS=""
EVAL_SPLIT="val"

usage() { sed -n '1,48p' "$0" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)        GPUS="$2"; shift 2 ;;
        --seeds)
            shift; SEEDS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do SEEDS+=("$1"); shift; done
            ;;
        --data-root)   DATA_ROOT="$2"; shift 2 ;;
        --grid-from)   GRID="$2"; shift 2 ;;
        --output)      OUTPUT="$2"; shift 2 ;;
        --sweep-root)  SWEEP_ROOT="$2"; shift 2 ;;
        --all-swept)   ALL_SWEPT=1; METHODS=""; shift ;;
        --methods)     METHODS="$2"; ALL_SWEPT=0; shift 2 ;;
        --force)       FORCE=1; shift ;;
        --dry-run)     DRY_RUN=1; shift ;;
        --no-tmux)     USE_TMUX=0; shift ;;
        --skip-aggregate) SKIP_AGG=1; shift ;;
        --session)     SESSION="$2"; shift 2 ;;
        --epochs)      EPOCHS="$2"; shift 2 ;;
        --eval-split)  EVAL_SPLIT="$2"; shift 2 ;;
        -h|--help)     usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
if [[ -z "$PYTHON_BIN" ]]; then
    echo "ERROR: no python3 on PATH and PYTHON_BIN unset." >&2; exit 1
fi

IFS=',' read -ra GPU_ARR <<< "$GPUS"
if [[ "${#GPU_ARR[@]}" -eq 0 ]]; then
    echo "ERROR: --gpus produced no GPU ids." >&2; exit 1
fi
if [[ "${#SEEDS[@]}" -eq 0 ]]; then
    echo "ERROR: --seeds requires at least one value." >&2; exit 1
fi

SEEDS_STR="${SEEDS[*]}"
# Build the python method-selection args once. Exported via env.sh (%q-quoted) so the
# controller pane reconstructs the same argv; %q escaping survives re-sourcing and the
# unquoted expansion then word-splits correctly.
if [[ "$ALL_SWEPT" -eq 1 ]]; then
    PY_METHOD_ARGS="--all-swept"
else
    PY_METHOD_ARGS=""
    _oldifs="$IFS"; IFS=','
    for _m in $METHODS; do PY_METHOD_ARGS="$PY_METHOD_ARGS --method $_m"; done
    IFS="$_oldifs"
fi

LOG_DIR="$REPO_ROOT/logs"
STATE_DIR="${TMPDIR:-/tmp}/lot_sweep_dispatch_$$"
CLAIM_DIR="$STATE_DIR/claims"
STATUS_DIR="$STATE_DIR/status"

# ----- dry-run: print the plan and exit (no side effects, no GPU touch) -----
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] GPUs: ${GPU_ARR[*]}    seeds: ${SEEDS[*]}    data-root: $DATA_ROOT"
    echo "[dry-run] grid: $GRID    sweep-root: $SWEEP_ROOT"
    echo "[dry-run] output: $OUTPUT"
    echo "[dry-run] python: $PYTHON_BIN"
    echo "[dry-run] method selection: $PY_METHOD_ARGS"
    [[ -n "$EPOCHS" ]] && echo "[dry-run] --epochs $EPOCHS forwarded to train.py"
    echo "[dry-run] NOTE: no saturation-budget guard — the sweep PRODUCES budgets and"
    echo "[dry-run]       runs against an all-null saturation_budgets.yaml by design."
    echo "[dry-run] cells:"
    n_cells=0; n_skip=0
    while IFS=$'\t' read -r d_method d_idx d_seed; do
        [[ -z "$d_method" ]] && continue
        n_cells=$((n_cells + 1))
        d_cell_dir="$SWEEP_ROOT/$d_method/point_$d_idx/seed_$d_seed"
        if [[ "$FORCE" -eq 0 ]] && [[ -f "$d_cell_dir/eval.json" ]] && _is_trained "$d_cell_dir/checkpoint.pt"; then
            d_tag="SKIP (eval.json exists)"; n_skip=$((n_skip + 1))
        else
            d_tag="TRAIN+EVAL -> $d_cell_dir"
        fi
        printf '  %-44s %s\n' "${d_method}-point_${d_idx}-seed_${d_seed}" "$d_tag"
    done < <("$PYTHON_BIN" scripts/run_capacity_sweep.py $PY_METHOD_ARGS \
                --grid-from "$GRID" --seeds $SEEDS_STR --data-root "$DATA_ROOT" \
                --output /dev/null --plan-cells)
    echo "[dry-run] total cells: $n_cells ($n_skip already complete)"
    echo "[dry-run] per-cell command template:"
    echo "  CUDA_VISIBLE_DEVICES=<G> $PYTHON_BIN scripts/train.py --config <cell>/config.yaml \\"
    echo "      --data-root $DATA_ROOT --output-dir <cell> --device cuda:0"
    echo "  CUDA_VISIBLE_DEVICES=<G> $PYTHON_BIN scripts/evaluate.py --config <cell>/config.yaml \\"
    echo "      --data-root $DATA_ROOT --checkpoint <cell>/checkpoint.pt --split $EVAL_SPLIT --device cuda:0 --output <cell>/eval.json"
    echo "[dry-run] split policy: train on each config's own split (train); the capacity metric is evaluated on '$EVAL_SPLIT'."
    echo "[dry-run] aggregate step (after all cells succeed, unless --skip-aggregate):"
    echo "  $PYTHON_BIN scripts/run_capacity_sweep.py $PY_METHOD_ARGS --grid-from $GRID \\"
    echo "      --seeds $SEEDS_STR --data-root $DATA_ROOT --output $OUTPUT --aggregate-cells $SWEEP_ROOT"
    exit 0
fi

# ----- generate per-cell configs + the cell list up front (avoids worker races) -----
mkdir -p "$CLAIM_DIR" "$STATUS_DIR" "$STATE_DIR/workers"
echo "[$(ts)] planning cells and generating per-cell configs under $SWEEP_ROOT/"
# shellcheck disable=SC2086  # PY_METHOD_ARGS and SEEDS_STR must word-split into argv.
"$PYTHON_BIN" scripts/run_capacity_sweep.py $PY_METHOD_ARGS \
    --grid-from "$GRID" --seeds $SEEDS_STR --data-root "$DATA_ROOT" \
    --output /dev/null --plan-cells > "$STATE_DIR/cells.tsv"
if [[ ! -s "$STATE_DIR/cells.tsv" ]]; then
    echo "ERROR: no cells planned (empty grid or unknown methods?)." >&2; exit 1
fi
# shellcheck disable=SC2086
"$PYTHON_BIN" scripts/run_capacity_sweep.py $PY_METHOD_ARGS \
    --grid-from "$GRID" --seeds $SEEDS_STR --data-root "$DATA_ROOT" \
    --output /dev/null --emit-configs "$SWEEP_ROOT"

export PYTHON_BIN DATA_ROOT SWEEP_ROOT GRID OUTPUT PY_METHOD_ARGS SEEDS_STR
export FORCE SKIP_AGG EPOCHS GPUS LOG_DIR STATE_DIR CLAIM_DIR STATUS_DIR EVAL_SPLIT

# ----- --no-tmux fallback: background a worker per GPU, then aggregate -----
if [[ "$USE_TMUX" -eq 0 ]] || ! command -v tmux >/dev/null 2>&1; then
    [[ "$USE_TMUX" -eq 1 ]] && echo "[$(ts)] tmux not found; falling back to --no-tmux mode." >&2
    echo "[$(ts)] launching ${#GPU_ARR[@]} worker(s) in background (no tmux dashboard)."
    pids=()
    for gpu in "${GPU_ARR[@]}"; do
        ( _run_worker "$gpu" ) &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    # Tally failures, then aggregate inline. OOM cells are non-blocking (dropped).
    _load_cells
    n_fail=0; n_oom=0
    for entry in "${CELLS[@]}"; do
        method="${entry%%::*}"; rest="${entry#*::}"; idx="${rest%%::*}"; seed="${rest##*::}"
        cell="${method}-point_${idx}-seed_${seed}"
        cell_dir="$SWEEP_ROOT/$method/point_$idx/seed_$seed"
        if [[ -f "$cell_dir/eval.json" ]] && _is_trained "$cell_dir/checkpoint.pt"; then continue; fi
        st=""; [[ -f "$STATUS_DIR/$cell" ]] && st="$(cat "$STATUS_DIR/$cell" 2>/dev/null)"
        if [[ "$st" == oom* ]]; then
            n_oom=$((n_oom + 1)); echo "  OOM-DROP: $cell (non-blocking)" >&2
        elif [[ "$st" == fail* ]]; then
            n_fail=$((n_fail + 1)); echo "  FAIL: $cell" >&2
        else
            n_fail=$((n_fail + 1)); echo "  INCOMPLETE: $cell (no eval.json, no status)" >&2
        fi
    done
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail cell(s) failed (non-OOM) — skipping aggregate." >&2
        exit 1
    fi
    [[ "$n_oom" -gt 0 ]] && echo "[$(ts)] $n_oom cell(s) OOM-DROPPED — aggregating from available cells (see saturation.dropped_cells)." >&2
    if [[ "$SKIP_AGG" -eq 0 ]]; then _run_aggregate; fi
    echo "[$(ts)] done. State dir: $STATE_DIR"
    exit 0
fi

# ----- tmux dashboard: controller pane + one pane per GPU -----
cat > "$STATE_DIR/env.sh" <<EOF
export PATH=$(printf '%q' "$PATH")
export PYTHONPATH=$(printf '%q' "$PYTHONPATH")
export PYTHON_BIN=$(printf '%q' "$PYTHON_BIN")
$([ -n "${CONDA_PREFIX:-}" ]      && printf 'export CONDA_PREFIX=%q\n' "$CONDA_PREFIX")
$([ -n "${CONDA_DEFAULT_ENV:-}" ] && printf 'export CONDA_DEFAULT_ENV=%q\n' "$CONDA_DEFAULT_ENV")
$([ -n "${LD_LIBRARY_PATH:-}" ]   && printf 'export LD_LIBRARY_PATH=%q\n' "$LD_LIBRARY_PATH")
export DATA_ROOT=$(printf '%q' "$DATA_ROOT")
export SWEEP_ROOT=$(printf '%q' "$SWEEP_ROOT")
export GRID=$(printf '%q' "$GRID")
export OUTPUT=$(printf '%q' "$OUTPUT")
export PY_METHOD_ARGS=$(printf '%q' "$PY_METHOD_ARGS")
export SEEDS_STR=$(printf '%q' "$SEEDS_STR")
export FORCE=$FORCE
export SKIP_AGG=$SKIP_AGG
export EPOCHS=$(printf '%q' "${EPOCHS:-}")
export EVAL_SPLIT=$(printf '%q' "$EVAL_SPLIT")
export GPUS=$(printf '%q' "$GPUS")
export LOG_DIR=$(printf '%q' "$LOG_DIR")
export STATE_DIR=$(printf '%q' "$STATE_DIR")
export CLAIM_DIR=$(printf '%q' "$CLAIM_DIR")
export STATUS_DIR=$(printf '%q' "$STATUS_DIR")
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
# Single layout pass AFTER all splits: stack panes top->bottom (controller, then one per
# GPU) and return focus to the controller pane.
tmux select-layout -t "$SESSION:dispatch" even-vertical >/dev/null
tmux select-pane -t "$SESSION:dispatch.0"

echo "[$(ts)] tmux session '$SESSION' started: 1 controller pane + ${#GPU_ARR[@]} GPU pane(s)."
echo "[$(ts)] state dir: $STATE_DIR"
if [[ -t 1 ]]; then
    tmux attach-session -t "$SESSION"
else
    echo "[$(ts)] non-interactive stdout; running detached. Attach with: tmux attach -t $SESSION"
fi
