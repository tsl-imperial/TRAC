#!/usr/bin/env bash
# TRAC: Module for run phase4 baselines multigpu (scripts/shell/run_phase4_baselines_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# run_phase4_baselines_multigpu.sh — parallel multi-GPU dispatcher for Phase 4
# learned-baseline training, with a tmux multi-pane progress dashboard.
#
# Trains the 15 learned-baseline cells (5 baselines x 3 seeds) across the GPUs
# in --gpus, one cell per GPU at a time, pulling the next cell dynamically as
# each GPU frees up (atomic mkdir-claim, so heavy mtrajrec cells and the light
# residual_mlp cells self-balance). Each cell mirrors run_seed_sweep.py: it
# writes a per-seed config at artifacts/train/<name>/seed_<N>/config.yaml and
# runs scripts/train.py --output-dir <that dir> --device cuda:<G>.
#
# After all cells finish AND only if none failed, the controller runs the
# Phase 4 post-step: re-eval minimum_jerk, write trained per-baseline eval
# JSONs into artifacts/eval/ (injecting each baseline's seed_0 checkpoint as
# checkpoint_path — the base configs carry none, so evaluate.py would otherwise
# score an untrained model), and aggregate artifacts/baselines/comparison.json.
#
# Idempotent: a cell whose checkpoint.pt already exists is skipped unless
# --force. An interrupted run resumes by re-invoking the same command — the
# checkpoint.pt presence check, not the per-run claim dir, is the skip signal.
#
# Usage:
#   bash scripts/shell/run_phase4_baselines_multigpu.sh \
#       [--gpus 0,1] [--seeds 0 1 2] [--data-root artifacts/] \
#       [--split val] [--force] [--dry-run] [--no-tmux] \
#       [--skip-post] [--session lot_phase4] \
#       [--only <comma-list>] [--satbudget] [--sweep] [--epochs N] \
#       [--model-dir-suffix SUFFIX]
#
# --only filters both training (LEARNED_BASELINES) and deterministic eval
# (DETERMINISTIC_BASELINES) to only the named methods.  Examples:
#   --only transformer_interp          # train+eval only the 3 Transformer cells
#   --only kalman                      # skip all training, only eval Kalman
#   --only transformer_interp,kalman   # Transformer cells + Kalman eval
#
# --satbudget is the unified Phase 4 paper command. It trains the 5 capacity-mapped
# parametric methods (trajectron_pp_strict/native, mtrajrec_strict/native,
# transformer_interp) at their locked saturation budgets into
# artifacts/train/<name>_satbudget/seed_<N> with use_saturation_budget:true in each
# per-seed config, AND trains the capacity-EXEMPT residual_mlp in the same pass on
# its default path artifacts/train/residual_mlp/seed_<N> (no _satbudget suffix, no
# use_saturation_budget), with the lr+batch sweep applied to all six. It also tunes
# the deterministic baselines tune-if-absent then evaluates them. In satbudget mode
# POST-STEP 2/3 (seed_0 single-eval) is SKIPPED for the 5 parametric methods and
# POST-STEP 3/3 aggregates with --checkpoint-suffix satbudget. The launcher
# REFUSES --satbudget if configs/calibration/saturation_budgets.yaml is still
# all-null (nothing to consume), and WARNs on a default (no-flag) run against an
# all-null YAML.
#
# lr+batch sweep stage (Phase S). --satbudget IMPLIES --sweep, so the paper path
# runs a two-stage flow: Phase S first runs the lr+batch sweep (train.py
# --sweep-only) for every parametric method on the sweeping seed (= SEEDS[0]) and
# commits each winner to configs/calibration/swept_hyperparams.yaml; a barrier then
# guarantees ALL swept values are committed before the training phase trains EVERY
# (method, seed) cell free-for-all (no seed ordering — all inherit the committed
# sweeps). --sweep can also be set explicitly on a non-satbudget run (e.g.
# `--only residual_mlp --sweep`). Without --sweep/--satbudget the dispatcher keeps
# the original seed-0-first staging (Phase A -> barrier -> Phase B, no sweep).
#
# --epochs N forwards --epochs to train.py (e.g. 1 for the adapter sanity gate).
# --model-dir-suffix SUFFIX writes cells into artifacts/train/<name><SUFFIX>/
# (e.g. _sanity for a disposable sanity run); independent of --satbudget.
#
# Requirements: project .venv active (or `uv run` / PYTHON_BIN pointed at it),
# tmux >= 3 (unless --no-tmux), bash >= 4.
#
# Internal re-exec vars (set by the launcher when spawning panes; do not set
# by hand): _LOT_MODE=worker|controller, _LOT_GPU=<id>, plus the exports in
# $STATE_DIR/env.sh.

set -uo pipefail

if [ "${BASH_VERSINFO[0]}" -lt 4 ]; then
    echo "ERROR: requires bash >= 4 (associative-free, but uses arrays/PIPESTATUS). Current: $BASH_VERSION" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_PATH="$REPO_ROOT/scripts/shell/run_phase4_baselines_multigpu.sh"

# All learned baselines are seed-swept (residual_mlp included, as of 2026-05-27).
# transformer_interp added 2026-05-28: 6 learned baselines x 3 seeds = 18 cells.
LEARNED_BASELINES=(residual_mlp trajectron_pp_strict trajectron_pp_native mtrajrec_strict mtrajrec_native transformer_interp)
# Deterministic (eval-only) baselines: run once in POST-STEP 1/3.
DETERMINISTIC_BASELINES=(prior_only minimum_jerk kalman)
# Capacity-mapped methods eligible for --satbudget training. residual_mlp is
# capacity-EXEMPT and intentionally absent from THIS set, it still trains in the
# same --satbudget pass on its default path via PAPER_TRAIN_METHODS below.
SATBUDGET_METHODS=(trajectron_pp_strict trajectron_pp_native mtrajrec_strict mtrajrec_native transformer_interp)
# Methods that participate in the paper training set under --satbudget. This is
# the 5 capacity-mapped parametric methods PLUS the capacity-exempt residual_mlp,
# which trains on the default path (no _satbudget suffix, no use_saturation_budget).
PAPER_TRAIN_METHODS=("${SATBUDGET_METHODS[@]}" residual_mlp)

# _is_capacity_exempt <name>: returns 0 when the method is capacity-exempt
# (residual_mlp). Single home for the residual_mlp literal so every special-case
# (dir routing, config-gen budget, single-eval un-skip) calls this helper.
_is_capacity_exempt() { [[ "$1" == residual_mlp ]]; }

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# _in_only <name>: returns 0 if --only is unset/empty OR name is in the
# comma-separated ONLY list; returns 1 otherwise.  Applied in _run_worker
# (training), _run_controller (cell tracking), and _run_post_step (eval).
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

# _paper_train_eligible <name>: returns 0 if NOT in satbudget mode (every method
# eligible) OR name is in PAPER_TRAIN_METHODS (the 5 capacity-mapped methods plus
# the capacity-exempt residual_mlp); 1 otherwise. Used in every loop over
# LEARNED_BASELINES so the --satbudget cell set keeps residual_mlp on the default
# path while the 5 parametric methods route into their _satbudget dirs.
_paper_train_eligible() {
    [[ "${SATBUDGET:-0}" -eq 1 ]] || return 0
    local name="$1" m
    for m in "${PAPER_TRAIN_METHODS[@]}"; do
        [[ "$m" == "$name" ]] && return 0
    done
    return 1
}

# _outname <name>: echo the output-dir basename for a cell, applying the
# --satbudget suffix and then the operator-supplied --model-dir-suffix override.
# Used everywhere a train/checkpoint path is derived so the path stays
# consistent across worker, controller, dry-run, config-gen, and tally loops.
_outname() {
    local name="$1" out="$1"
    # Capacity-exempt methods (residual_mlp) NEVER receive the _satbudget suffix:
    # they train on the default path even under --satbudget. DIRSUFFIX still applies.
    if _is_capacity_exempt "$name"; then
        out="$name"
        [[ -n "${DIRSUFFIX:-}" ]] && out="${name}${DIRSUFFIX}"
        printf '%s' "$out"
        return
    fi
    [[ "${SATBUDGET:-0}" -eq 1 ]] && out="${name}_satbudget"
    [[ -n "${DIRSUFFIX:-}" ]] && out="${name}${DIRSUFFIX}"
    printf '%s' "$out"
}

# _is_trained: returns 0 only if $1 exists AND contains an epoch key.
# A crashed cell never reaches the final shutil.copyfile so it has no
# epoch-bearing checkpoint.pt — this gate catches any stale init masquerade.
_is_trained() {
  [ -e "$1" ] || return 1
  "$PYTHON_BIN" -c "
import torch, sys
d = torch.load('$1', map_location='cpu', weights_only=False)
sys.exit(0 if isinstance(d, dict) and 'epoch' in d else 1)
" 2>/dev/null
}

# ---------------------------------------------------------------------------
# Per-cell training (shared by worker and --no-tmux paths)
# ---------------------------------------------------------------------------
_run_cell() {
    local name="$1" seed="$2" gpu="$3"
    local cell="${name}-seed_${seed}"
    local seed_dir="$TRAIN_DIR/$(_outname "$name")/seed_$seed"
    local cfg="$seed_dir/config.yaml"
    local completed=0
    mkdir -p "$LOG_DIR/$name"
    local log="$LOG_DIR/$name/seed_${seed}_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"

    # On a catchable interrupt (Ctrl-C, pane close -> SIGHUP) mark the cell
    # failed and release the claim, so the controller never sees a permanent
    # RUNNING ghost. SIGKILL/OOM-kill cannot be trapped; the controller's
    # liveness check (no live worker + non-terminal cell) covers that case.
    trap '[[ "$completed" -eq 1 ]] || { echo "fail rc=interrupted" > "$STATUS_DIR/$cell"; rmdir "$CLAIM_DIR/$cell" 2>/dev/null; }' INT TERM HUP

    echo "[$(ts)] [GPU $gpu] START $cell -> $log"
    # Pin the process to one physical GPU and address it as cuda:0, so a stray
    # unindexed device allocation cannot land on GPU 0 and collide with a peer.
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local rc
    if [[ "${USE_PTY:-0}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
        # In a tmux pane, run train.py under a PTY (util-linux `script`) so tqdm
        # redraws its progress bars in place instead of newline-smearing through a
        # pipe. `-q` suppresses the start/done banner; `-e` returns the child's
        # exit code. The $log becomes a typescript (contains \r/ANSI — still
        # greppable via `sed 's/\r/\n/g'`).
        local cmd
        printf -v cmd '%q %q --config %q --data-root %q --output-dir %q --device cuda:0' \
            "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" "$cfg" "$DATA_ROOT" "$seed_dir"
        [[ -n "${EPOCHS:-}" ]] && printf -v cmd '%s --epochs %q' "$cmd" "$EPOCHS"
        CUDA_VISIBLE_DEVICES="$gpu" script -q -e -c "$cmd" "$log"
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
            --config "$cfg" \
            --data-root "$DATA_ROOT" \
            --output-dir "$seed_dir" \
            --device "cuda:0" ${EPOCHS:+--epochs "$EPOCHS"} 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
    fi
    completed=1
    trap - INT TERM HUP

    if [[ "$rc" -eq 0 ]] && _is_trained "$seed_dir/checkpoint.pt"; then
        echo "ok" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] DONE  $cell"
    else
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] FAIL  $cell (rc=$rc) — see $log" >&2
    fi
}

# ---------------------------------------------------------------------------
# Per-method lr+batch sweep cell (Phase S). Runs train.py --sweep-only on the
# sweeping seed so the swept (lr, batch) is committed to swept_hyperparams.yaml
# BEFORE any full run starts. Writes NO top-level checkpoint.pt, so the cell is
# still trained later by the training phase (which then inherits the entry).
# Status lands in $STATUS_DIR/sweep-<name>; claim dir is $CLAIM_DIR/sweep-<name>.
# Idempotent: train.py --sweep-only fast-no-ops when a valid entry already exists.
# ---------------------------------------------------------------------------
_run_sweep_cell() {
    local name="$1" seed="$2" gpu="$3"
    local cell="sweep-${name}"
    local seed_dir="$TRAIN_DIR/$(_outname "$name")/seed_$seed"
    local cfg="$seed_dir/config.yaml"
    local completed=0
    mkdir -p "$LOG_DIR/$name"
    local log="$LOG_DIR/$name/sweep_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"

    trap '[[ "$completed" -eq 1 ]] || { echo "fail rc=interrupted" > "$STATUS_DIR/$cell"; rmdir "$CLAIM_DIR/$cell" 2>/dev/null; }' INT TERM HUP

    echo "[$(ts)] [GPU $gpu] SWEEP START $cell -> $log"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local rc
    if [[ "${USE_PTY:-0}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
        local cmd
        printf -v cmd '%q %q --config %q --data-root %q --output-dir %q --device cuda:0 --sweep-only' \
            "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" "$cfg" "$DATA_ROOT" "$seed_dir"
        CUDA_VISIBLE_DEVICES="$gpu" script -q -e -c "$cmd" "$log"
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
            --config "$cfg" \
            --data-root "$DATA_ROOT" \
            --output-dir "$seed_dir" \
            --device "cuda:0" --sweep-only 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
    fi
    completed=1
    trap - INT TERM HUP

    if [[ "$rc" -eq 0 ]]; then
        echo "ok" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] SWEEP DONE  $cell"
    else
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] SWEEP FAIL  $cell (rc=$rc) — see $log" >&2
    fi
}

# A GPU worker walks every cell once, claiming each uncompleted cell atomically.
# Because the loop visits every cell, the last worker to reach a still-unclaimed
# cell runs it — so no cell is left behind, and free GPUs pick up the next cell
# dynamically without a central dispatcher.
# One claim+run pass over every method for a SINGLE seed (atomic mkdir-claim, so
# free GPUs self-balance within the seed). Shared by the no-sweep Phase A/B and the
# sweep-stage free-for-all training phase.
_worker_seed_pass() {
    local gpu="$1" target_seed="$2" first_seed="$3"
    for name in "${LEARNED_BASELINES[@]}"; do
        _in_only "$name" || continue
        _paper_train_eligible "$name" || continue
        local outname
        outname="$(_outname "$name")"
        # Sweep-stage guard: a method whose Phase S sweep FAILED has no committed entry to
        # inherit, so every seed (the sweeping seed would re-fire, later seeds would hit the
        # train.py no-entry fail-fast) is skipped. This keeps the failure attributed to the
        # sweep cell and a re-invocation retries Phase S first. The barrier guarantees Phase S
        # is terminal before this phase runs, so the status file is authoritative here.
        if [[ "${SWEEP:-0}" -eq 1 ]]; then
            local sweep_status="$STATUS_DIR/sweep-${name}"
            if [[ -f "$sweep_status" ]] && [[ "$(cat "$sweep_status" 2>/dev/null)" == fail* ]]; then
                # Mark this training cell failed too (no entry to inherit) so the controller
                # reports a clean FAIL and reaches completion, rather than stalling to STUCK on
                # a cell that is never claimed. Idempotent across workers/seeds.
                echo "fail rc=sweep_failed" > "$STATUS_DIR/${name}-seed_${target_seed}"
                echo "[$(ts)] [GPU $gpu] SKIP ${name}-seed_${target_seed}: Phase S sweep failed (no swept entry to inherit)" >&2
                continue
            fi
        fi
        local cell="${name}-seed_${target_seed}"
        local ckpt="$TRAIN_DIR/$outname/seed_$target_seed/checkpoint.pt"
        if [[ "$FORCE" -eq 0 ]] && _is_trained "$ckpt"; then
            continue
        fi
        if mkdir "$CLAIM_DIR/$cell" 2>/dev/null; then
            _run_cell "$name" "$target_seed" "$gpu"
        fi
    done
}

# Phase S: one claim+run pass over every eligible method's lr+batch sweep on the
# sweeping seed (atomic mkdir-claim, so free GPUs self-balance across methods).
_worker_sweep_pass() {
    local gpu="$1" first_seed="$2"
    for name in "${LEARNED_BASELINES[@]}"; do
        _in_only "$name" || continue
        _paper_train_eligible "$name" || continue
        local cell="sweep-${name}"
        # train.py --sweep-only fast-no-ops when a valid entry already exists, so there is no
        # checkpoint-style skip sentinel here; always claim+run and let train.py decide.
        if mkdir "$CLAIM_DIR/$cell" 2>/dev/null; then
            _run_sweep_cell "$name" "$first_seed" "$gpu"
        fi
    done
}

# Barrier: block until every first-seed cell is terminal (trained or failed), so
# seed 0's swept_hyperparams.yaml entry exists BEFORE any inheriting seed launches
# (spec 7). Liveness-safe: also releases when no worker is still actively running a
# first-seed cell (every worker is at the barrier, done, or dead), so a dead peer's
# claimed-but-unfinished cell cannot hang the barrier — it stays non-terminal and is
# retried on the next idempotent re-invocation.
_wait_first_seed_barrier() {
    local first_seed="$1"
    while true; do
        local pending=0 name outname cell ckpt
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            outname="$(_outname "$name")"
            cell="${name}-seed_${first_seed}"
            ckpt="$TRAIN_DIR/$outname/seed_$first_seed/checkpoint.pt"
            _is_trained "$ckpt" && continue
            if [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell" 2>/dev/null)" == fail* ]]; then
                continue
            fi
            pending=$((pending + 1))
        done
        [[ "$pending" -eq 0 ]] && return 0

        local active=0 g wpid
        for g in ${GPUS//,/ }; do
            [[ -e "$STATE_DIR/workers/$g.done" ]] && continue
            [[ -e "$STATE_DIR/workers/$g.at_barrier" ]] && continue
            if [[ -f "$STATE_DIR/workers/$g.pid" ]]; then
                wpid="$(cat "$STATE_DIR/workers/$g.pid" 2>/dev/null)"
                if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
                    active=$((active + 1))
                fi
            else
                active=$((active + 1))   # spawned, not yet started: may still claim Phase A
            fi
        done
        [[ "$active" -eq 0 ]] && return 0
        sleep 3
    done
}

# Phase S barrier: block until every eligible sweep cell is terminal (status ok/fail), so
# all swept_hyperparams.yaml entries exist BEFORE any full run starts. Liveness-safe in the
# same way as _wait_first_seed_barrier: also releases when no worker is still actively
# sweeping (every worker is at the barrier, done, or dead), so a dead peer's claimed-but-
# unfinished sweep cannot hang the barrier — it stays non-terminal and is retried on the
# next idempotent re-invocation.
_wait_sweep_barrier() {
    while true; do
        local pending=0 name cell
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            cell="sweep-${name}"
            [[ -f "$STATUS_DIR/$cell" ]] && continue   # ok or fail -> terminal
            pending=$((pending + 1))
        done
        [[ "$pending" -eq 0 ]] && return 0

        local active=0 g wpid
        for g in ${GPUS//,/ }; do
            [[ -e "$STATE_DIR/workers/$g.done" ]] && continue
            [[ -e "$STATE_DIR/workers/$g.at_sweep_barrier" ]] && continue
            if [[ -f "$STATE_DIR/workers/$g.pid" ]]; then
                wpid="$(cat "$STATE_DIR/workers/$g.pid" 2>/dev/null)"
                if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
                    active=$((active + 1))
                fi
            else
                active=$((active + 1))   # spawned, not yet started: may still claim Phase S
            fi
        done
        [[ "$active" -eq 0 ]] && return 0
        sleep 3
    done
}

# A GPU worker's lifecycle depends on whether the lr+batch sweep stage is active.
#
# Sweep stage (SWEEP=1, the --satbudget paper path): Phase S runs the lr+batch sweep
# for every method on the sweeping seed, waits at the sweep barrier so all swept entries
# are committed, then trains EVERY (method, seed) cell free-for-all (no seed ordering —
# all inherit the committed sweeps). Within each phase the atomic mkdir-claim keeps GPUs
# self-balancing.
#
# No sweep (SWEEP=0): the original seed-0-first behaviour — Phase A (first-seed cells),
# barrier, Phase B (remaining seeds).
_run_worker() {
    local gpu="$1"
    local -a seeds
    read -ra seeds <<< "$SEEDS_STR"
    # Record a liveness marker so the controller can distinguish "still working"
    # from "died without finishing" (see _run_controller).
    mkdir -p "$STATE_DIR/workers"
    echo "$$" > "$STATE_DIR/workers/$gpu.pid"
    local first_seed="${seeds[0]}"
    local seed

    if [[ "${SWEEP:-0}" -eq 1 ]]; then
        # Phase S: commit every method's swept lr+batch on the sweeping seed.
        _worker_sweep_pass "$gpu" "$first_seed"

        # Barrier: all swept entries committed before any full run.
        : > "$STATE_DIR/workers/$gpu.at_sweep_barrier"
        _wait_sweep_barrier
        rm -f "$STATE_DIR/workers/$gpu.at_sweep_barrier"

        # Training: every (method, seed), free-for-all (all inherit the committed sweeps).
        for seed in "${seeds[@]}"; do
            _worker_seed_pass "$gpu" "$seed" "$first_seed"
        done
    else
        # Phase A: first-seed cells only.
        _worker_seed_pass "$gpu" "$first_seed" "$first_seed"

        # Barrier between Phase A and Phase B.
        : > "$STATE_DIR/workers/$gpu.at_barrier"
        _wait_first_seed_barrier "$first_seed"
        rm -f "$STATE_DIR/workers/$gpu.at_barrier"

        # Phase B: the remaining (inheriting) seeds.
        for seed in "${seeds[@]}"; do
            [[ "$seed" == "$first_seed" ]] && continue
            _worker_seed_pass "$gpu" "$seed" "$first_seed"
        done
    fi
    : > "$STATE_DIR/workers/$gpu.done"
    echo "[$(ts)] [GPU $gpu] worker pass complete."
}

# ---------------------------------------------------------------------------
# Post-step: deterministic eval + trained learned eval + aggregate
# ---------------------------------------------------------------------------
_run_post_step() {
    cd "$REPO_ROOT"
    local eval_dir="artifacts/eval"
    local baselines_dir="artifacts/baselines"
    mkdir -p "$eval_dir" "$baselines_dir"

    echo "[$(ts)] POST-STEP 0/3: deterministic tuning (tune-if-absent, --write)"
    for det_name in minimum_jerk kalman; do            # prior_only has nothing to tune
        _in_only "$det_name" || continue
        local evidence="artifacts/calibration/${det_name}_tuning.json"
        if [[ "${FORCE:-0}" -eq 1 ]]; then rm -f "$evidence"; fi
        if [[ ! -e "$evidence" ]]; then
            echo "  [tune] $det_name: no evidence at $evidence; running tune --write (cpu)"
            if "$PYTHON_BIN" "scripts/tune_${det_name}.py" --data-root "$DATA_ROOT" --device cpu --write; then
                rm -f "$eval_dir/${det_name}_${SPLIT}.json"
            else
                echo "[$(ts)] ERROR: $det_name tune --write failed. Removing its evidence so the next run re-tunes, and aborting the post-step BEFORE eval and aggregate so no comparison.json is written from an un-tuned config. Fix the tune, then re-run." >&2
                rm -f "$evidence"
                return 1
            fi
        else
            echo "  [tune] $det_name: evidence present at $evidence; skipping tune (eval will reuse locked config)"
        fi
    done

    echo "[$(ts)] POST-STEP 1/3: deterministic baseline eval"
    for det_name in "${DETERMINISTIC_BASELINES[@]}"; do
        _in_only "$det_name" || continue
        local out_file="$eval_dir/${det_name}_${SPLIT}.json"
        if [[ ! -e "$out_file" ]]; then
            "$PYTHON_BIN" scripts/evaluate.py \
                --config "configs/experiments/${det_name}.yaml" \
                --data-root "$DATA_ROOT" \
                --split "$SPLIT" \
                --device cpu \
                --output "$out_file"
        fi
    done

    echo "[$(ts)] POST-STEP 2/3: trained per-baseline eval (seed_0 checkpoint)"
    for name in "${LEARNED_BASELINES[@]}"; do
        # In satbudget mode the 5 parametric methods are evaluated only via
        # POST-STEP 3/3 (per-seed satbudget aggregate); their single-eval here
        # would load the BASE config at default capacity and mismatch shapes.
        # residual_mlp is capacity-exempt, so it falls through to its default-dir
        # seed_0 single-eval below (skip ONLY the 5 parametric methods).
        if [[ "${SATBUDGET:-0}" -eq 1 ]] && _paper_train_eligible "$name" && ! _is_capacity_exempt "$name"; then
            echo "  [satbudget] skip seed_0 single-eval for parametric $name (POST-STEP 3/3 covers it)"
            continue
        fi
        # Bare $name (not $outname) is intentional here: satbudget mode already
        # skipped the parametric methods above, and the sanity gate always runs
        # with --skip-post, so the only methods reaching this line use the
        # default dir. A bare --model-dir-suffix run without --skip-post would
        # warn-skip the single eval here, which is harmless.
        local seed0_ckpt="$TRAIN_DIR/$name/seed_0/checkpoint.pt"
        if ! _is_trained "$seed0_ckpt"; then
            echo "  [warn] $seed0_ckpt missing or untrained; skipping $name eval" >&2
            continue
        fi
        local eval_cfg="$TRAIN_DIR/$name/seed_0/eval_config.yaml"
        "$PYTHON_BIN" - "$name" "$seed0_ckpt" "$eval_cfg" <<'PY'
import sys, pathlib, yaml
name, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
base = yaml.safe_load(pathlib.Path(f"configs/experiments/{name}.yaml").read_text())
base["checkpoint_path"] = ckpt
pathlib.Path(out).write_text(yaml.safe_dump(base))
PY
        "$PYTHON_BIN" scripts/evaluate.py \
            --config "$eval_cfg" \
            --data-root "$DATA_ROOT" \
            --split "$SPLIT" \
            --output "$eval_dir/${name}_${SPLIT}.json"
    done

    echo "[$(ts)] POST-STEP 3/3: aggregate comparison.json (per-seed mean/std)"
    # In satbudget mode point the aggregate at the _satbudget seed dirs so the
    # 5 parametric methods are sourced from their locked-budget checkpoints.
    local suffix_flag=""
    [[ "${SATBUDGET:-0}" -eq 1 ]] && suffix_flag="--checkpoint-suffix satbudget"
    "$PYTHON_BIN" scripts/run_baseline_suite.py \
        --data-root "$DATA_ROOT" \
        --output-dir "$baselines_dir" \
        --split "$SPLIT" \
        $suffix_flag \
        "$baselines_dir/comparison.json"

    echo "[$(ts)] POST-STEP complete. comparison.json at $baselines_dir/comparison.json"
}

# ---------------------------------------------------------------------------
# Controller: live status dashboard, then the post-step
# ---------------------------------------------------------------------------
_run_controller() {
    cd "$REPO_ROOT"
    local -a seeds
    read -ra seeds <<< "$SEEDS_STR"
    local -a cells=()
    # Under the sweep stage, track each method's Phase S sweep cell (seed = "sweep")
    # first, so the dashboard shows sweep progress before training cells flip.
    if [[ "${SWEEP:-0}" -eq 1 ]]; then
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            cells+=("${name}::sweep")
        done
    fi
    for name in "${LEARNED_BASELINES[@]}"; do
        _in_only "$name" || continue
        _paper_train_eligible "$name" || continue
        for seed in "${seeds[@]}"; do
            cells+=("${name}::${seed}")
        done
    done
    local total=${#cells[@]}

    local n_done=0 n_fail=0 n_run=0 n_pend=0
    local stuck=0
    while true; do
        n_done=0; n_fail=0; n_run=0; n_pend=0
        local rows=""
        for entry in "${cells[@]}"; do
            local name="${entry%%::*}" seed="${entry##*::}"
            local cell label state
            if [[ "$seed" == "sweep" ]]; then
                # Phase S sweep cell: terminal via its status file (no checkpoint).
                cell="sweep-${name}"; label="$cell"
                local sweep_st=""
                [[ -f "$STATUS_DIR/$cell" ]] && sweep_st="$(cat "$STATUS_DIR/$cell" 2>/dev/null)"
                if [[ "$sweep_st" == ok ]]; then
                    state="OK"; n_done=$((n_done + 1))
                elif [[ "$sweep_st" == fail* ]]; then
                    state="FAIL"; n_fail=$((n_fail + 1))
                elif [[ -d "$CLAIM_DIR/$cell" ]]; then
                    state="RUNNING"; n_run=$((n_run + 1))
                else
                    state="PENDING"; n_pend=$((n_pend + 1))
                fi
            else
                cell="${name}-seed_${seed}"; label="$cell"
                local seed_dir="$TRAIN_DIR/$(_outname "$name")/seed_$seed"
                if _is_trained "$seed_dir/checkpoint.pt"; then
                    state="OK"; n_done=$((n_done + 1))
                elif [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == fail* ]]; then
                    state="FAIL"; n_fail=$((n_fail + 1))
                elif [[ -d "$CLAIM_DIR/$cell" ]]; then
                    state="RUNNING"; n_run=$((n_run + 1))
                else
                    state="PENDING"; n_pend=$((n_pend + 1))
                fi
            fi
            rows+="$(printf '  %-36s %s' "$label" "$state")"$'\n'
        done

        clear 2>/dev/null || true
        echo "Phase 4 multi-GPU dispatcher — $(ts)"
        echo "GPUs: $GPUS    data-root: $DATA_ROOT    cells: $total"
        echo "OK:$n_done  RUNNING:$n_run  PENDING:$n_pend  FAIL:$n_fail"
        echo "------------------------------------------------------"
        printf '%s' "$rows"

        if [[ $((n_done + n_fail)) -ge "$total" ]]; then
            break
        fi

        # Liveness net: a worker is "live or not-yet-started" unless it has
        # recorded a pid, has no .done marker, and its pid is dead. If no worker
        # can still make progress while cells remain non-terminal, stop instead
        # of polling forever (covers SIGKILL/OOM-killed worker panes).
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
        echo "[$(ts)] Re-run the same command to resume (completed checkpoints are skipped). Skipping post-step." >&2
        return 1
    fi
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail cell(s) FAILED — skipping post-step. Inspect logs under $LOG_DIR/." >&2
        echo "[$(ts)] Fix the cause (e.g. lower batch_size) and re-run; completed checkpoints are skipped." >&2
        return 1
    fi
    if [[ "$SKIP_POST" -eq 1 ]]; then
        echo "[$(ts)] All cells trained. --skip-post set; not running eval/aggregate."
        return 0
    fi
    _run_post_step || exit 1
}

# ---------------------------------------------------------------------------
# Re-exec branch: a tmux pane invokes this script with _LOT_MODE set after
# sourcing env.sh. Everything the mode needs is already exported.
# ---------------------------------------------------------------------------
case "${_LOT_MODE:-}" in
    worker)     _run_worker "$_LOT_GPU"; exit $? ;;
    controller) _run_controller; exit $? ;;
esac

# ===========================================================================
# Launcher mode
# ===========================================================================
GPUS="0,1"
SEEDS=(0 1 2)
DATA_ROOT="artifacts/"
SPLIT="val"
FORCE=0
DRY_RUN=0
USE_TMUX=1
SKIP_POST=0
SESSION="lot_phase4"
ONLY=""   # comma-separated filter; empty means all
SATBUDGET=0   # 1 => unified paper pass, 5 capacity-mapped methods into _satbudget dirs plus residual_mlp on its default path
SWEEP=0       # 1 => inject a sweep: block into per-seed configs so seed 0 runs the lr+batch sweep
EPOCHS=""     # non-empty => forward --epochs to train.py (sanity gate / ad-hoc cap)
DIRSUFFIX=""  # operator-supplied output-dir suffix (e.g. _sanity); independent of --satbudget

usage() { sed -n '1,40p' "$0" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)      GPUS="$2"; shift 2 ;;
        --seeds)
            shift; SEEDS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do SEEDS+=("$1"); shift; done
            ;;
        --data-root) DATA_ROOT="$2"; shift 2 ;;
        --split)     SPLIT="$2"; shift 2 ;;
        --force)     FORCE=1; shift ;;
        --dry-run)   DRY_RUN=1; shift ;;
        --no-tmux)   USE_TMUX=0; shift ;;
        --skip-post) SKIP_POST=1; shift ;;
        --session)   SESSION="$2"; shift 2 ;;
        --only)      ONLY="$2"; shift 2 ;;
        --satbudget) SATBUDGET=1; shift ;;
        --sweep)     SWEEP=1; shift ;;
        --epochs)    EPOCHS="$2"; shift 2 ;;
        --model-dir-suffix) DIRSUFFIX="$2"; shift 2 ;;
        -h|--help)   usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

# --satbudget (paper path) and --model-dir-suffix (ad-hoc/sanity path) are
# mutually exclusive. Composing them would build a nonsensical
# {name}_satbudget-then-overridden dir, so refuse early.
if [[ "$SATBUDGET" -eq 1 && -n "${DIRSUFFIX:-}" ]]; then
    echo "ERROR: --satbudget and --model-dir-suffix are mutually exclusive (satbudget is the paper path; model-dir-suffix is for ad-hoc/sanity runs)." >&2
    exit 2
fi

# --satbudget implies the lr+batch sweep stage (decided 2026-06-07). The documented
# paper command auto-enables Phase S so no separate --sweep flag is needed; --sweep
# stays available for non-satbudget opt-ins (e.g. --only residual_mlp --sweep).
if [[ "$SATBUDGET" -eq 1 ]]; then
    SWEEP=1
fi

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

SEEDS_STR="${SEEDS[*]}"
TRAIN_DIR="$REPO_ROOT/artifacts/train"
LOG_DIR="$REPO_ROOT/logs"
STATE_DIR="${TMPDIR:-/tmp}/lot_phase4_dispatch_$$"
CLAIM_DIR="$STATE_DIR/claims"
STATUS_DIR="$STATE_DIR/status"

# Build the cell list for reporting (filtered by --only and --satbudget).
ALL_CELLS=()
for name in "${LEARNED_BASELINES[@]}"; do
    _in_only "$name" || continue
    _paper_train_eligible "$name" || continue
    for seed in "${SEEDS[@]}"; do ALL_CELLS+=("${name}-seed_${seed}"); done
done

# ----- ordering guardrail: satbudget consumption vs all-null budgets -----
# Reads configs/calibration/saturation_budgets.yaml. The python exits 0 when
# EVERY per_method leaf budget is still null. Under --satbudget that is a hard
# REFUSE (the A4 null-guard would otherwise silently train at DEFAULT capacity
# into _satbudget dirs — a mislabeled no-op); a default (no-flag) run only WARNs.
# Runs before the dry-run early-exit so the refuse is testable via --dry-run.
SATBUDGET_YAML="$REPO_ROOT/configs/calibration/saturation_budgets.yaml"
if "$PYTHON_BIN" - "$SATBUDGET_YAML" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1])) or {}
pm = d.get("per_method", {}) or {}
all_null = all(v is None for m in pm.values() for v in (m or {}).values())
sys.exit(0 if all_null else 1)
PY
then
    if [[ "$SATBUDGET" -eq 1 ]]; then
        echo "[$(ts)] REFUSE: --satbudget set but saturation_budgets.yaml has only null placeholders; nothing to consume. Run the sweep and lock budgets first." >&2
        exit 1
    else
        echo "[$(ts)] WARN: saturation budgets are unlocked (all null) but training at DEFAULT capacity. Sweep-first expects Phase 3.9 + lock budgets, then re-run with --satbudget. Continue only for ad-hoc/default runs." >&2
    fi
fi

# ----- dry-run: print the plan and exit (no side effects) -----
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] GPUs: ${GPU_ARR[*]}    seeds: ${SEEDS[*]}    data-root: $DATA_ROOT"
    echo "[dry-run] python: $PYTHON_BIN"
    [[ -n "$ONLY" ]] && echo "[dry-run] --only filter: $ONLY"
    [[ "$SATBUDGET" -eq 1 ]] && echo "[dry-run] --satbudget unified paper pass, the 5 capacity-mapped parametric methods train use_saturation_budget:true into {name}_satbudget dirs, residual_mlp trains in the same pass on its capacity-exempt default path (no _satbudget suffix), deterministic baselines are tuned-then-evaluated in the post-step, and the lr+batch sweep stage is implied"
    [[ "$SWEEP" -eq 1 ]] && echo "[dry-run] --sweep: lr+batch sweep stage on (first_seed=${SEEDS[0]}) — Phase S sweeps every method on seed ${SEEDS[0]} (barrier), then training runs ALL seeds free-for-all inheriting the committed sweeps"
    [[ -n "$DIRSUFFIX" ]] && echo "[dry-run] --model-dir-suffix: dirs under {name}${DIRSUFFIX}"
    [[ -n "$EPOCHS" ]] && echo "[dry-run] --epochs $EPOCHS forwarded to train.py"
    echo "[dry-run] learned cells (${#ALL_CELLS[@]}):"
    _dry_cell_line() {
        local name="$1" seed="$2" outname seed_dir tag
        outname="$(_outname "$name")"
        seed_dir="$TRAIN_DIR/$outname/seed_$seed"
        if [[ "$FORCE" -eq 0 ]] && _is_trained "$seed_dir/checkpoint.pt"; then
            tag="SKIP (checkpoint.pt exists)"
        elif [[ "$SATBUDGET" -eq 1 || -n "$DIRSUFFIX" ]]; then
            tag="TRAIN -> $seed_dir"
        else
            tag="TRAIN"
        fi
        printf '  %-36s %s\n' "${name}-seed_${seed}" "$tag"
    }
    first_seed="${SEEDS[0]}"
    if [[ "$SWEEP" -eq 1 ]]; then
        # Sweep stage: a Phase S sweep block (seed-0 lr+batch sweep per method) precedes a
        # single free-for-all training block over EVERY (method, seed). Emitted in this
        # runtime order so the staging is machine-checkable (tests/test_dispatcher_seed_order.py).
        echo "[dry-run] Phase S -- lr+batch sweep on seed $first_seed (barrier before training):"
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            printf '  %-36s %s\n' "sweep-${name}" "SWEEP (seed_${first_seed}, --sweep-only)"
        done
        echo "[dry-run] Training -- all seeds free-for-all (after barrier, inherit swept hparams):"
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            for seed in "${SEEDS[@]}"; do
                _dry_cell_line "$name" "$seed"
            done
        done
    else
        # No sweep: original seed-0-first staging (Phase A -> barrier -> Phase B).
        echo "[dry-run] Phase A -- seed $first_seed first (barrier before Phase B):"
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            _dry_cell_line "$name" "$first_seed"
        done
        echo "[dry-run] Phase B -- inheriting seeds (after barrier):"
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            for seed in "${SEEDS[@]}"; do
                [[ "$seed" == "$first_seed" ]] && continue
                _dry_cell_line "$name" "$seed"
            done
        done
    fi
    echo "[dry-run] POST-STEP 0 deterministic tuning (tune-if-absent, --write --device cpu):"
    for det_name in minimum_jerk kalman; do            # prior_only has nothing to tune
        _in_only "$det_name" || { printf '  %-36s %s\n' "$det_name" "SKIP (not in --only)"; continue; }
        evidence_file="$REPO_ROOT/artifacts/calibration/${det_name}_tuning.json"
        if [[ -e "$evidence_file" ]]; then
            printf '  %-36s %s\n' "$det_name" "SKIP (evidence exists)"
        else
            printf '  %-36s %s\n' "$det_name" "TUNE (--write, cpu)"
        fi
    done
    echo "[dry-run] deterministic eval (post-step 1/3):"
    for det_name in "${DETERMINISTIC_BASELINES[@]}"; do
        _in_only "$det_name" || { printf '  %-36s %s\n' "$det_name" "SKIP (not in --only)"; continue; }
        out_file="$REPO_ROOT/artifacts/eval/${det_name}_${SPLIT}.json"
        if [[ -e "$out_file" ]]; then
            printf '  %-36s %s\n' "$det_name" "SKIP (exists)"
        else
            printf '  %-36s %s\n' "$det_name" "EVAL"
        fi
    done
    echo "[dry-run] per-cell command template:"
    echo "  CUDA via --device cuda:<G>  $PYTHON_BIN scripts/train.py \\"
    echo "      --config $TRAIN_DIR/<name>/seed_<N>/config.yaml \\"
    echo "      --data-root $DATA_ROOT --output-dir $TRAIN_DIR/<name>/seed_<N> --device cuda:<G>"
    echo "[dry-run] post-step (after success, unless --skip-post):"
    echo "  eval deterministic baselines (prior_only, minimum_jerk, kalman);"
    echo "  trained per-baseline eval -> artifacts/eval/<name>_${SPLIT}.json;"
    echo "  run_baseline_suite.py -> artifacts/baselines/comparison.json"
    exit 0
fi

# ----- generate per-seed configs up front (avoids worker races) -----
mkdir -p "$CLAIM_DIR" "$STATUS_DIR"
echo "[$(ts)] generating per-seed configs under $TRAIN_DIR/"
for name in "${LEARNED_BASELINES[@]}"; do
    _paper_train_eligible "$name" || continue
    outname="$(_outname "$name")"
    # Capacity-exempt methods (residual_mlp) must NOT set use_saturation_budget
    # even on a run-level --satbudget invocation. They DO still get the lr+batch
    # sweep (SWEEP is passed through unchanged).
    name_satbudget="$SATBUDGET"
    _is_capacity_exempt "$name" && name_satbudget=0
    for seed in "${SEEDS[@]}"; do
        seed_dir="$TRAIN_DIR/$outname/seed_$seed"
        mkdir -p "$seed_dir"
        "$PYTHON_BIN" "$REPO_ROOT/scripts/shell/_gen_seed_config.py" \
            "$name" "$seed" "$seed_dir/config.yaml" "$name_satbudget" "$SWEEP" "${SEEDS[0]}"
    done
done

export PYTHON_BIN DATA_ROOT SPLIT FORCE SKIP_POST GPUS ONLY SATBUDGET SWEEP EPOCHS DIRSUFFIX
export TRAIN_DIR LOG_DIR STATE_DIR CLAIM_DIR STATUS_DIR SEEDS_STR

# ----- --no-tmux fallback: background a worker per GPU, then post-step -----
if [[ "$USE_TMUX" -eq 0 ]] || ! command -v tmux >/dev/null 2>&1; then
    [[ "$USE_TMUX" -eq 1 ]] && echo "[$(ts)] tmux not found; falling back to --no-tmux mode." >&2
    echo "[$(ts)] launching ${#GPU_ARR[@]} worker(s) in background (no tmux dashboard)."
    pids=()
    for gpu in "${GPU_ARR[@]}"; do
        ( _run_worker "$gpu" ) &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    # Tally failures and run the post-step inline.
    n_fail=0
    # Under the sweep stage, a failed Phase S sweep means its training cells were skipped
    # (no swept entry to inherit), so surface the sweep failure directly rather than only as
    # downstream "INCOMPLETE" training cells.
    if [[ "${SWEEP:-0}" -eq 1 ]]; then
        for name in "${LEARNED_BASELINES[@]}"; do
            _in_only "$name" || continue
            _paper_train_eligible "$name" || continue
            if [[ -f "$STATUS_DIR/sweep-${name}" ]] && [[ "$(cat "$STATUS_DIR/sweep-${name}")" == fail* ]]; then
                n_fail=$((n_fail + 1)); echo "  FAIL: sweep-${name} (Phase S lr+batch sweep)" >&2
            fi
        done
    fi
    for cell in "${ALL_CELLS[@]}"; do
        name="${cell%-seed_*}"; seed="${cell##*-seed_}"
        if _is_trained "$TRAIN_DIR/$(_outname "$name")/seed_$seed/checkpoint.pt"; then continue; fi
        if [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == fail* ]]; then
            n_fail=$((n_fail + 1)); echo "  FAIL: $cell" >&2
        else
            n_fail=$((n_fail + 1)); echo "  INCOMPLETE: $cell (no checkpoint, no status)" >&2
        fi
    done
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail cell(s) failed — skipping post-step." >&2
        exit 1
    fi
    if [[ "$SKIP_POST" -eq 0 ]]; then _run_post_step || exit 1; fi
    echo "[$(ts)] done. State dir: $STATE_DIR"
    exit 0
fi

# ----- tmux dashboard: controller pane + one pane per GPU -----
# env.sh restores the interpreter/env into each fresh pane shell.
cat > "$STATE_DIR/env.sh" <<EOF
export PATH=$(printf '%q' "$PATH")
export PYTHONPATH=$(printf '%q' "$PYTHONPATH")
export PYTHON_BIN=$(printf '%q' "$PYTHON_BIN")
$([ -n "${CONDA_PREFIX:-}" ]      && printf 'export CONDA_PREFIX=%q\n' "$CONDA_PREFIX")
$([ -n "${CONDA_DEFAULT_ENV:-}" ] && printf 'export CONDA_DEFAULT_ENV=%q\n' "$CONDA_DEFAULT_ENV")
$([ -n "${LD_LIBRARY_PATH:-}" ]   && printf 'export LD_LIBRARY_PATH=%q\n' "$LD_LIBRARY_PATH")
export DATA_ROOT=$(printf '%q' "$DATA_ROOT")
export SPLIT=$(printf '%q' "$SPLIT")
export FORCE=$FORCE
export SKIP_POST=$SKIP_POST
export GPUS=$(printf '%q' "$GPUS")
export TRAIN_DIR=$(printf '%q' "$TRAIN_DIR")
export LOG_DIR=$(printf '%q' "$LOG_DIR")
export STATE_DIR=$(printf '%q' "$STATE_DIR")
export CLAIM_DIR=$(printf '%q' "$CLAIM_DIR")
export STATUS_DIR=$(printf '%q' "$STATUS_DIR")
export SEEDS_STR=$(printf '%q' "$SEEDS_STR")
export ONLY=$(printf '%q' "${ONLY:-}")
export SATBUDGET=$SATBUDGET
export SWEEP=$SWEEP
export EPOCHS=$(printf '%q' "${EPOCHS:-}")
export DIRSUFFIX=$(printf '%q' "${DIRSUFFIX:-}")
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
# Single layout pass AFTER all splits (mirrors MaDE _queue_lib.sh) so nothing
# re-tiles afterward: stack panes top->bottom (controller, then one per GPU)
# and return focus to the controller pane.
tmux select-layout -t "$SESSION:dispatch" even-vertical >/dev/null
tmux select-pane -t "$SESSION:dispatch.0"

echo "[$(ts)] tmux session '$SESSION' started: 1 controller pane + ${#GPU_ARR[@]} GPU pane(s)."
echo "[$(ts)] state dir: $STATE_DIR"
if [[ -t 1 ]]; then
    tmux attach-session -t "$SESSION"
else
    echo "[$(ts)] non-interactive stdout; running detached. Attach with: tmux attach -t $SESSION"
fi
