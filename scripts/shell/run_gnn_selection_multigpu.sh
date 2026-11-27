#!/usr/bin/env bash
# TRAC: Module for run gnn selection multigpu (scripts/shell/run_gnn_selection_multigpu.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# run_gnn_selection_multigpu.sh - multi-GPU dispatcher for Phase 6 part 1
# Module-2 GNN-architecture selection (US-008 / D5).
#
# Trains the three Stage-2 graph candidates (geometric, ttc, dist) with Module 1 at its
# LOCKED hidden_dim (read from configs/calibration/saturation_budgets.yaml
# per_method.cascade.hidden_dim) and Module 2 at DEFAULT width (M2 is not swept in this
# step), at DEFAULT lr/batch over three seeds (default 0,1,2), giving 3 x 3 = 9
# candidate-seed pairings. Module 1 is built at its locked width because it is
# warm-started AND frozen, so it must match the trained checkpoint.
# Seed s of every candidate warm-starts the CORRESPONDING
# Module-1 seed (artifacts/train/module1_stage1/seed_<s>/checkpoint.pt) via an
# init_modules block, one pairing per GPU at a time (atomic mkdir-claim, so free
# GPUs self-balance across the 9 cells). After all pairings train and are evaluated,
# the controller post-step evaluates each Module-1 seed checkpoint (if not already
# done), then the locker picks the candidate with the LOWEST MEAN ADE over the
# seeds FROM TRAINED CHECKPOINTS ONLY and writes the canonical lock.
#
# The per-seed paired delta over Module 1 (delta(c,s) = ADE(M1 seed s) - ADE(cand
# c seed s)) is also computed and reported. Because every candidate sees the same
# Module-1 seeds, mean_delta = const - mean_ade, so it ranks candidates identically
# to mean ADE. The delta is a reported number, not a separate ranking. This is a
# selection heuristic, it does NOT control for the GNN's own init seed.
#
# There is NO capacity sweep and NO lr+batch sweep here, selection runs with Module 1 at
# its locked hidden_dim, Module 2 at default width, and default lr by design.
#
# Idempotent: a candidate-seed pairing whose checkpoint.pt is trained AND whose
# per-seed eval JSON exists AND matches that checkpoint is skipped unless --force.
# An interrupted run resumes by re-invoking the same command.
#
# Usage:
#   bash scripts/shell/run_gnn_selection_multigpu.sh \
#       [--gpus 0,1] [--seeds 0,1,2] [--data-root artifacts/] [--split val] \
#       [--force] [--dry-run] [--no-tmux] [--session lot_gnnsel]
#
# Module-1 baselines are read from the canonical artifacts/train/module1_stage1/seed_<s>,
# so there is no flag for them.
#
# Internal re-exec vars (set by the launcher when spawning panes, do not set by
# hand) are _LOT_MODE=worker|controller, _LOT_GPU=<id>, plus the exports in
# $STATE_DIR/env.sh.

set -uo pipefail

if [ "${BASH_VERSINFO[0]}" -lt 4 ]; then
    echo "ERROR: requires bash >= 4 (uses arrays/PIPESTATUS). Current: $BASH_VERSION" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_PATH="$REPO_ROOT/scripts/shell/run_gnn_selection_multigpu.sh"

# The three Stage-2 graph candidates (short names). geometric maps to
# module12_stage2_geometric, ttc maps to module12_stage2_spatiotemporal_ttc, dist
# maps to module12_stage2_spatiotemporal_distance.
CANDIDATES=(geometric ttc dist)

# _cfg_name <short>: echo the base config basename (no extension) for a candidate.
_cfg_name() {
    case "$1" in
        geometric) printf 'module12_stage2_geometric' ;;
        ttc)       printf 'module12_stage2_spatiotemporal_ttc' ;;
        dist)      printf 'module12_stage2_spatiotemporal_distance' ;;
        *) echo "ERROR: unknown candidate $1" >&2; return 1 ;;
    esac
}

# _train_dirname <short>: echo the training-dir basename for a candidate.
_train_dirname() {
    case "$1" in
        geometric) printf 'module12_stage2_geometric' ;;
        ttc)       printf 'module12_stage2_spatiotemporal_ttc' ;;
        dist)      printf 'module12_stage2_spatiotemporal_distance' ;;
        *) echo "ERROR: unknown candidate $1" >&2; return 1 ;;
    esac
}

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# _is_trained: returns 0 only if $1 exists AND contains an epoch key. A crashed
# cell never reaches the final checkpoint write, so it has no epoch-bearing
# checkpoint.pt, so this gate catches any stale init masquerade.
_is_trained() {
    [ -e "$1" ] || return 1
    "$PYTHON_BIN" -c "
import torch, sys
d = torch.load('$1', map_location='cpu', weights_only=False)
sys.exit(0 if isinstance(d, dict) and 'epoch' in d else 1)
" 2>/dev/null
}

# _eval_matches_ckpt <eval_json> <expected_ckpt>: 0 iff the eval JSON exists and its
# notes.checkpoint_path resolves to expected_ckpt. Used so a kill+rerun (or a forced
# checkpoint regeneration) re-evaluates rather than reusing a stale eval JSON.
_eval_matches_ckpt() {
    [ -f "$1" ] || return 1
    "$PYTHON_BIN" - "$1" "$2" <<'PY'
import json, os, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
got = (d.get("notes") or {}).get("checkpoint_path")
if not got:
    sys.exit(1)
sys.exit(0 if os.path.realpath(got) == os.path.realpath(sys.argv[2]) else 1)
PY
}

# ---------------------------------------------------------------------------
# Per-pairing cell: train candidate c seed s into seed_<s>/, then eval the trained
# checkpoint by injecting checkpoint_path into a per-pairing eval config.
# ---------------------------------------------------------------------------
_run_cell() {
    local cand="$1" seed="$2" gpu="$3"
    local cell="${cand}__seed${seed}"
    local dirname seed_dir cfg
    dirname="$(_train_dirname "$cand")"
    seed_dir="$TRAIN_DIR/$dirname/seed_$seed"
    cfg="$seed_dir/config.yaml"
    local completed=0
    mkdir -p "$LOG_DIR/$cand"
    local log="$LOG_DIR/$cand/seed_${seed}_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"

    # On a catchable interrupt mark the cell failed and release the claim, so the
    # controller never sees a permanent RUNNING ghost.
    trap '[[ "$completed" -eq 1 ]] || { echo "fail rc=interrupted" > "$STATUS_DIR/$cell"; rmdir "$CLAIM_DIR/$cell" 2>/dev/null; }' INT TERM HUP

    echo "[$(ts)] [GPU $gpu] TRAIN START $cell -> $log"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    local rc
    if [[ "${USE_PTY:-0}" -eq 1 ]] && command -v script >/dev/null 2>&1; then
        local cmd
        printf -v cmd '%q %q --config %q --data-root %q --output-dir %q --device cuda:0' \
            "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" "$cfg" "$DATA_ROOT" "$seed_dir"
        CUDA_VISIBLE_DEVICES="$gpu" script -q -e -c "$cmd" "$log"
        rc=$?
    else
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/train.py" \
            --config "$cfg" \
            --data-root "$DATA_ROOT" \
            --output-dir "$seed_dir" \
            --device "cuda:0" 2>&1 | tee "$log"
        rc=${PIPESTATUS[0]}
    fi

    if [[ "$rc" -eq 0 ]] && _is_trained "$seed_dir/checkpoint.pt"; then
        # Eval the trained seed checkpoint. Build the eval config from the GENERATED
        # per-cell config so the evaluated model matches the trained graph and the locked
        # M1 capacity (the model:{hidden_dim} block), with checkpoint_path injected and the
        # train-only sweep and init_modules fields dropped. Building from the base YAML
        # instead would default M1 to the wrong width and fail the strict checkpoint load.
        # Mirrors run_module_stage_multigpu.sh.
        local eval_cfg eval_out
        eval_cfg="$seed_dir/eval_config.yaml"
        eval_out="$EVAL_DIR/module12_stage2_${cand}_seed${seed}_${SPLIT}.json"
        "$PYTHON_BIN" - "$cfg" "$seed_dir/checkpoint.pt" "$eval_cfg" <<'PY'
import sys, pathlib, yaml
src_cfg, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(pathlib.Path(src_cfg).read_text())
cfg["checkpoint_path"] = ckpt
cfg.pop("sweep", None)
cfg.pop("init_modules", None)
pathlib.Path(out).write_text(yaml.safe_dump(cfg))
PY
        local erc
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/evaluate.py" \
            --config "$eval_cfg" \
            --data-root "$DATA_ROOT" \
            --split "$SPLIT" \
            --device "cuda:0" \
            --output "$eval_out" 2>&1 | tee -a "$log"
        erc=${PIPESTATUS[0]}
        completed=1
        trap - INT TERM HUP
        if [[ "$erc" -eq 0 ]] && [[ -e "$eval_out" ]]; then
            echo "ok" > "$STATUS_DIR/$cell"
            echo "[$(ts)] [GPU $gpu] DONE  $cell (trained + evaluated)"
        else
            echo "fail rc=eval_$erc" > "$STATUS_DIR/$cell"
            echo "[$(ts)] [GPU $gpu] FAIL  $cell (eval rc=$erc) see $log" >&2
        fi
    else
        completed=1
        trap - INT TERM HUP
        echo "fail rc=$rc" > "$STATUS_DIR/$cell"
        echo "[$(ts)] [GPU $gpu] FAIL  $cell (train rc=$rc) see $log" >&2
    fi
}

# _cell_done <cand> <seed>: 0 iff the pairing is fully done (trained checkpoint AND a
# per-seed eval JSON that matches that checkpoint). The skip signal is persistent
# on-disk state, so a kill+rerun continues rather than restarting.
_cell_done() {
    local cand="$1" seed="$2" dirname seed_dir ckpt eval_out
    dirname="$(_train_dirname "$cand")"
    seed_dir="$TRAIN_DIR/$dirname/seed_$seed"
    ckpt="$seed_dir/checkpoint.pt"
    eval_out="$EVAL_DIR/module12_stage2_${cand}_seed${seed}_${SPLIT}.json"
    _is_trained "$ckpt" && [[ -f "$eval_out" ]] && _eval_matches_ckpt "$eval_out" "$ckpt"
}

# A GPU worker walks every candidate-seed pairing once, claiming each uncompleted
# cell atomically. Free GPUs pick up the next pairing dynamically.
_run_worker() {
    local gpu="$1"
    mkdir -p "$STATE_DIR/workers"
    echo "$$" > "$STATE_DIR/workers/$gpu.pid"
    local cand seed cell
    for cand in "${CANDIDATES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            cell="${cand}__seed${seed}"
            # Skip only a FULLY done pairing (trained AND evaluated AND eval matches the
            # checkpoint). Requiring the matching eval JSON means a kill between train-done
            # and eval-done re-runs the pairing on resume rather than dead-locking the lock.
            if [[ "$FORCE" -eq 0 ]] && _cell_done "$cand" "$seed"; then
                continue
            fi
            if mkdir "$CLAIM_DIR/$cell" 2>/dev/null; then
                _run_cell "$cand" "$seed" "$gpu"
            fi
        done
    done
    : > "$STATE_DIR/workers/$gpu.done"
    echo "[$(ts)] [GPU $gpu] worker pass complete."
}

# ---------------------------------------------------------------------------
# Post-step: evaluate each Module-1 seed checkpoint (if needed), then lock the
# max-mean-paired-delta winner from trained checkpoints only.
# ---------------------------------------------------------------------------
_run_post_step() {
    cd "$REPO_ROOT"
    # Controller re-exec does NOT rebuild GPU_ARR, so derive the first GPU from the
    # exported GPUS csv rather than a launcher-local array.
    local first_gpu="${GPUS%%,*}"
    echo "[$(ts)] POST-STEP: Module-1 per-seed eval (if needed) + lock"
    local seed m1_ckpt m1_eval_out eval_cfg
    for seed in "${SEEDS[@]}"; do
        m1_ckpt="$M1_TRAIN_DIR/seed_$seed/checkpoint.pt"
        m1_eval_out="$EVAL_DIR/module1_stage1_seed${seed}_${SPLIT}.json"
        if [[ "$FORCE" -eq 0 ]] && [[ -f "$m1_eval_out" ]] && _eval_matches_ckpt "$m1_eval_out" "$m1_ckpt"; then
            echo "[$(ts)] M1 eval seed $seed present and current, skipping."
            continue
        fi
        if ! _is_trained "$m1_ckpt"; then
            echo "[$(ts)] ERROR: Module-1 seed $seed checkpoint is not trained at $m1_ckpt." >&2
            return 1
        fi
        eval_cfg="$M1_TRAIN_DIR/seed_$seed/eval_config.yaml"
        mkdir -p "$(dirname "$eval_cfg")"
        "$PYTHON_BIN" - "$m1_ckpt" "$eval_cfg" "$M1_HIDDEN" <<'PY'
import sys, pathlib, yaml
ckpt, out, m1_hidden = sys.argv[1], sys.argv[2], int(sys.argv[3])
base = yaml.safe_load(pathlib.Path("configs/experiments/module1_stage1.yaml").read_text())
base["checkpoint_path"] = ckpt
# Build M1 at its locked hidden_dim so the strict checkpoint load matches the trained width.
base["model"] = {"hidden_dim": m1_hidden}
pathlib.Path(out).write_text(yaml.safe_dump(base))
PY
        echo "[$(ts)] M1 eval seed $seed -> $m1_eval_out (gpu $first_gpu)"
        CUDA_VISIBLE_DEVICES="$first_gpu" "$PYTHON_BIN" "$REPO_ROOT/scripts/evaluate.py" \
            --config "$eval_cfg" \
            --data-root "$DATA_ROOT" \
            --split "$SPLIT" \
            --device "cuda:0" \
            --output "$m1_eval_out" || { echo "[$(ts)] M1 eval seed $seed failed." >&2; return 1; }
    done
    "$PYTHON_BIN" "$REPO_ROOT/scripts/lock_gnn_selection.py" \
        --train-dir "$TRAIN_DIR" \
        --eval-dir "$EVAL_DIR" \
        --split "$SPLIT" \
        --seeds "$SEEDS_CSV"
}

# ---------------------------------------------------------------------------
# Controller: live status dashboard, then the post-step.
# ---------------------------------------------------------------------------
_run_controller() {
    cd "$REPO_ROOT"
    local total=$(( ${#CANDIDATES[@]} * ${#SEEDS[@]} ))
    local n_done=0 n_fail=0 n_run=0 n_pend=0
    local stuck=0
    while true; do
        n_done=0; n_fail=0; n_run=0; n_pend=0
        local rows=""
        local cand seed cell state
        for cand in "${CANDIDATES[@]}"; do
            for seed in "${SEEDS[@]}"; do
                cell="${cand}__seed${seed}"
                if [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == ok ]]; then
                    state="OK"; n_done=$((n_done + 1))
                elif [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == fail* ]]; then
                    state="FAIL"; n_fail=$((n_fail + 1))
                elif [[ -d "$CLAIM_DIR/$cell" ]]; then
                    state="RUNNING"; n_run=$((n_run + 1))
                else
                    state="PENDING"; n_pend=$((n_pend + 1))
                fi
                rows+="$(printf '  %-40s %s' "$cell" "$state")"$'\n'
            done
        done

        clear 2>/dev/null || true
        echo "Phase 6 GNN-selection dispatcher $(ts)"
        echo "GPUs: $GPUS    data-root: $DATA_ROOT    seeds: $SEEDS_CSV    pairings: $total"
        echo "OK:$n_done  RUNNING:$n_run  PENDING:$n_pend  FAIL:$n_fail"
        echo "------------------------------------------------------"
        printf '%s' "$rows"

        if [[ $((n_done + n_fail)) -ge "$total" ]]; then
            break
        fi

        # Liveness net: stop instead of polling forever if no worker can still
        # make progress while cells remain non-terminal (covers OOM-killed panes).
        local live=0 g wpid
        for g in ${GPUS//,/ }; do
            [[ -e "$STATE_DIR/workers/$g.done" ]] && continue
            if [[ ! -f "$STATE_DIR/workers/$g.pid" ]]; then
                live=$((live + 1)); continue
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
        echo "[$(ts)] STUCK: no live workers remain but $((n_run + n_pend)) pairing(s) are not terminal." >&2
        echo "[$(ts)] Re-run the same command to resume (completed pairings are skipped). Skipping post-step." >&2
        return 1
    fi
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail pairing(s) FAILED, skipping lock. Inspect logs under $LOG_DIR/." >&2
        echo "[$(ts)] Fix the cause and re-run; completed pairings are skipped." >&2
        return 1
    fi
    _run_post_step || exit 1
}

# ---------------------------------------------------------------------------
# Re-exec branch: a tmux pane invokes this script with _LOT_MODE set after
# sourcing env.sh. Array vars (SEEDS) are rebuilt here from the exported CSV.
# ---------------------------------------------------------------------------
if [[ -n "${_LOT_MODE:-}" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
    IFS=',' read -ra SEEDS <<< "${SEEDS_CSV:-0}"
fi
case "${_LOT_MODE:-}" in
    worker)     _run_worker "$_LOT_GPU"; exit $? ;;
    controller) _run_controller; exit $? ;;
esac

# ===========================================================================
# Launcher mode
# ===========================================================================
GPUS="0,1"
SEEDS_CSV="0,1,2"
DATA_ROOT="artifacts/"
SPLIT="val"
FORCE=0
DRY_RUN=0
USE_TMUX=1
SESSION="lot_gnnsel"

usage() { sed -n '1,33p' "$0" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)          GPUS="$2"; shift 2 ;;
        --seeds)         SEEDS_CSV="$2"; shift 2 ;;
        --seed)          SEEDS_CSV="$2"; shift 2 ;;  # legacy alias, accepts a single seed or csv
        --data-root)     DATA_ROOT="$2"; shift 2 ;;
        --split)         SPLIT="$2"; shift 2 ;;
        --force)         FORCE=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        --no-tmux)       USE_TMUX=0; shift ;;
        --session)       SESSION="$2"; shift 2 ;;
        -h|--help)       usage ;;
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
IFS=',' read -ra SEEDS <<< "$SEEDS_CSV"
if [[ "${#SEEDS[@]}" -eq 0 ]]; then
    echo "ERROR: --seeds produced no seeds." >&2; exit 1
fi

TRAIN_DIR="$REPO_ROOT/artifacts/train"
EVAL_DIR="$REPO_ROOT/artifacts/eval"
LOG_DIR="$REPO_ROOT/logs"
STATE_DIR="${TMPDIR:-/tmp}/lot_gnnsel_dispatch_$$"
CLAIM_DIR="$STATE_DIR/claims"
STATUS_DIR="$STATE_DIR/status"

# Module-1 baselines live at the canonical Phase 5 location, which is also where
# the locker reads them, so it is derived rather than a flag (the locker hardcodes
# <train-dir>/module1_stage1, so any other value could only fail the provenance check).
M1_TRAIN_DIR="$TRAIN_DIR/module1_stage1"

# Module 1 is warm-started AND frozen into every candidate, so it MUST be built at its
# LOCKED capacity, not the default width. Read per_method.cascade.hidden_dim from the
# saturation budget EXACTLY ONCE here and inject it as an explicit model block at every
# build site (candidate cells, candidate eval, post-step M1 eval) so the three sites
# share one value and cannot drift. Fail loud if it is null or missing, since the
# selection cannot warm-start or load a frozen M1 at the wrong width.
M1_HIDDEN="$("$PYTHON_BIN" -c "import yaml,sys; d=yaml.safe_load(open('configs/calibration/saturation_budgets.yaml')); v=((d.get('per_method') or {}).get('cascade') or {}).get('hidden_dim'); sys.exit('cascade.hidden_dim is null/missing in saturation_budgets.yaml') if v is None else print(int(v))")" \
    || { echo "ERROR: cannot read locked M1 hidden_dim from configs/calibration/saturation_budgets.yaml" >&2; exit 1; }

# ----- dry-run: print the plan and exit (no side effects) -----
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] GPUs: ${GPU_ARR[*]}    seeds: ${SEEDS[*]}    data-root: $DATA_ROOT    split: $SPLIT"
    echo "[dry-run] python: $PYTHON_BIN"
    echo "[dry-run] M1 train dir (per-seed warm-start): $M1_TRAIN_DIR"
    echo "[dry-run] M1 locked hidden_dim (from saturation_budgets.yaml): $M1_HIDDEN"
    echo "[dry-run] M1 at locked hidden_dim, M2 default width, default lr/batch (NO capacity sweep, NO lr+batch sweep)"
    echo "[dry-run] $(( ${#CANDIDATES[@]} * ${#SEEDS[@]} )) candidate-seed pairings:"
    for cand in "${CANDIDATES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            dirname="$(_train_dirname "$cand")"
            seed_dir="$TRAIN_DIR/$dirname/seed_$seed"
            m1_ckpt="$M1_TRAIN_DIR/seed_$seed/checkpoint.pt"
            if [[ "$FORCE" -eq 0 ]] && _cell_done "$cand" "$seed"; then
                tag="SKIP (trained + evaluated)"
            elif ! _is_trained "$m1_ckpt"; then
                tag="BLOCKED (M1 seed $seed checkpoint not trained at $m1_ckpt)"
            else
                tag="TRAIN -> $seed_dir, then EVAL -> $EVAL_DIR/module12_stage2_${cand}_seed${seed}_${SPLIT}.json"
            fi
            printf '  %-12s seed %-3s [warm-start %s] %s\n' "$cand" "$seed" "$m1_ckpt" "$tag"
        done
    done
    echo "[dry-run] post-step Module-1 per-seed evals:"
    for seed in "${SEEDS[@]}"; do
        echo "  module1_stage1 seed $seed -> $EVAL_DIR/module1_stage1_seed${seed}_${SPLIT}.json"
    done
    echo "[dry-run] post-step lock command:"
    echo "  $PYTHON_BIN scripts/lock_gnn_selection.py --train-dir $TRAIN_DIR --eval-dir $EVAL_DIR --split $SPLIT --seeds $SEEDS_CSV"
    exit 0
fi

# ----- pre-launch gate: every Module-1 seed checkpoint must be trained -----
m1_missing=()
for seed in "${SEEDS[@]}"; do
    if ! _is_trained "$M1_TRAIN_DIR/seed_$seed/checkpoint.pt"; then
        m1_missing+=("seed $seed")
    fi
done
if [[ "${#m1_missing[@]}" -gt 0 ]]; then
    echo "ERROR: Module-1 checkpoint(s) not trained under $M1_TRAIN_DIR: ${m1_missing[*]}." >&2
    echo "       Each GNN seed warm-starts the matching M1 seed. Train Module 1 first (Phase 5)." >&2
    exit 1
fi

# ----- generate per-pairing configs up front (avoids worker races) -----
mkdir -p "$CLAIM_DIR" "$STATUS_DIR" "$EVAL_DIR"
echo "[$(ts)] generating per-pairing configs under $TRAIN_DIR/"
# Explicit model block: build M1 at its locked hidden_dim (no use_saturation_budget, so
# the m2_hidden_dim gate stays silent while M2 stays at default width).
model_json="$("$PYTHON_BIN" -c "import json,sys; print(json.dumps({'hidden_dim': int(sys.argv[1])}))" "$M1_HIDDEN")"
for cand in "${CANDIDATES[@]}"; do
    cfg_name="$(_cfg_name "$cand")"
    dirname="$(_train_dirname "$cand")"
    for seed in "${SEEDS[@]}"; do
        seed_dir="$TRAIN_DIR/$dirname/seed_$seed"
        mkdir -p "$seed_dir"
        # init_modules -> the matching Module-1 seed checkpoint for warm-start.
        init_json="$("$PYTHON_BIN" -c "import json,sys; print(json.dumps({'module1': sys.argv[1]}))" "$M1_TRAIN_DIR/seed_$seed/checkpoint.pt")"
        # satbudget=0 sweep=0 (M1 at locked hidden_dim via model block, M2 default width, default lr), first_seed=SEEDS[0].
        "$PYTHON_BIN" "$REPO_ROOT/scripts/shell/_gen_seed_config.py" \
            "$cfg_name" "$seed" "$seed_dir/config.yaml" "0" "0" "${SEEDS[0]}" "$init_json" "$model_json"
    done
done

export PYTHON_BIN DATA_ROOT SPLIT SEEDS_CSV M1_TRAIN_DIR M1_HIDDEN FORCE GPUS
export TRAIN_DIR EVAL_DIR LOG_DIR STATE_DIR CLAIM_DIR STATUS_DIR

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
    n_fail=0
    for cand in "${CANDIDATES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            cell="${cand}__seed${seed}"
            if _cell_done "$cand" "$seed" \
                && [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == ok ]]; then
                continue
            fi
            if [[ -f "$STATUS_DIR/$cell" ]] && [[ "$(cat "$STATUS_DIR/$cell")" == fail* ]]; then
                n_fail=$((n_fail + 1)); echo "  FAIL: $cell" >&2
            else
                n_fail=$((n_fail + 1)); echo "  INCOMPLETE: $cell (no checkpoint, no ok status)" >&2
            fi
        done
    done
    if [[ "$n_fail" -gt 0 ]]; then
        echo "[$(ts)] $n_fail pairing(s) failed, skipping lock." >&2
        exit 1
    fi
    _run_post_step || exit 1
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
export SPLIT=$(printf '%q' "$SPLIT")
export SEEDS_CSV=$(printf '%q' "$SEEDS_CSV")
export M1_TRAIN_DIR=$(printf '%q' "$M1_TRAIN_DIR")
export M1_HIDDEN=$(printf '%q' "$M1_HIDDEN")
export FORCE=$FORCE
export GPUS=$(printf '%q' "$GPUS")
export TRAIN_DIR=$(printf '%q' "$TRAIN_DIR")
export EVAL_DIR=$(printf '%q' "$EVAL_DIR")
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
tmux select-layout -t "$SESSION:dispatch" even-vertical >/dev/null
tmux select-pane -t "$SESSION:dispatch.0"

echo "[$(ts)] tmux session '$SESSION' started: 1 controller pane + ${#GPU_ARR[@]} GPU pane(s)."
echo "[$(ts)] state dir: $STATE_DIR"
if [[ -t 1 ]]; then
    tmux attach-session -t "$SESSION"
else
    echo "[$(ts)] non-interactive stdout; running detached. Attach with: tmux attach -t $SESSION"
fi
