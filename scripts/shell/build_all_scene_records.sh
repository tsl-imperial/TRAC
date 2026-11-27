#!/usr/bin/env bash
# TRAC: Module for build all scene records (scripts/shell/build_all_scene_records.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Build two-layer entry/exit dataset artifacts for every recording in a dataset directory.
# Runs recordings in parallel (auto-detects CPU threads) with a live progress bar.
# Continues past per-recording failures and reports a summary at the end.
#
# Usage:
#   bash scripts/shell/build_all_scene_records.sh <dataset-name> <data-dir> \
#       <artifacts-dir> <maps-dir> <graph-dir> [--jobs N] [--context-prior-mode MODE]
#
# Example (inD):
#   bash scripts/shell/build_all_scene_records.sh ind \
#       data/inD-dataset/data \
#       artifacts \
#       data/inD-dataset/maps/lanelets \
#       data/processed_maps/ind
#
# Example (rounD):
#   bash scripts/shell/build_all_scene_records.sh round \
#       data/rounD-dataset/data \
#       artifacts \
#       data/rounD-dataset/maps/lanelets \
#       data/processed_maps/round

set -uo pipefail

usage() {
    echo "Usage: $0 <dataset-name> <data-dir> <artifacts-dir> <maps-dir> <graph-dir> [--jobs N] [--context-prior-mode MODE]" >&2
    exit 1
}

[[ $# -lt 5 ]] && usage

DATASET_NAME="$1"
DATA_DIR="$2"
ARTIFACTS_DIR="$3"
MAPS_DIR="$4"
GRAPH_DIR="$5"
TRACK_STORE_DIR="$ARTIFACTS_DIR/track_store/$DATASET_NAME"
SCENE_INDEX_DIR="$ARTIFACTS_DIR/scene_index/$DATASET_NAME"
# The sidecar writer appends the dataset name internally, so it must be handed the
# ROOT context_priors dir (not a per-dataset subdir) or it doubles to .../<ds>/<ds>/.
CONTEXT_PRIOR_DIR="$ARTIFACTS_DIR/context_priors"
CONTEXT_PRIOR_MODE="sidecar"

# Optional overrides
JOBS=""
shift 5
while [[ $# -gt 0 ]]; do
    case "$1" in
        --jobs) JOBS="$2"; shift 2 ;;
        --context-prior-mode) CONTEXT_PRIOR_MODE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export _REPO_ROOT
_REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Conservative auto-detect: min(RAM_GB/2, threads/4), capped at 8, min 1.
# Keep the 2 GB/job floor until the two-layer writer has been re-characterized on real builds.
if [[ -z "$JOBS" ]]; then
    _threads=$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)
    _cpu_jobs=$(( _threads / 4 < 1 ? 1 : _threads / 4 ))
    if _avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null) && [[ -n "$_avail_kb" ]]; then
        _ram_jobs=$(( _avail_kb / 1024 / 2048 ))
    elif _avail_pages=$(vm_stat 2>/dev/null | awk '/Pages free:/{gsub(/\./,"",$3); print $3}') && [[ -n "$_avail_pages" ]]; then
        _avail_kb=$(( _avail_pages * 4 ))
        _ram_jobs=$(( _avail_kb / 1024 / 2048 ))
    else
        _ram_jobs=4
    fi
    [[ $_ram_jobs -lt 1 ]] && _ram_jobs=1
    JOBS=$(( _cpu_jobs < _ram_jobs ? _cpu_jobs : _ram_jobs ))
    [[ $JOBS -gt 8 ]] && JOBS=8
fi

shopt -s nullglob
tracks_files=("$DATA_DIR"/*_tracks.csv)
shopt -u nullglob

if [[ ${#tracks_files[@]} -eq 0 ]]; then
    echo "ERROR: no *_tracks.csv files found in $DATA_DIR" >&2
    exit 1
fi

TOTAL=${#tracks_files[@]}
echo "[$DATASET_NAME] $TOTAL recordings | $JOBS parallel jobs | mode=$CONTEXT_PRIOR_MODE"

indices=()
for tracks_file in "${tracks_files[@]}"; do
    basename_noext="$(basename "$tracks_file" _tracks.csv)"
    idx="$(echo "$basename_noext" | sed 's/^0*//')"
    [[ -z "$idx" ]] && idx=0
    indices+=("$idx")
done

PROGRESS_DIR="$(mktemp -d)"

_cleanup() {
    rm -rf "$PROGRESS_DIR"
}
trap _cleanup EXIT

export DATASET_NAME DATA_DIR ARTIFACTS_DIR MAPS_DIR GRAPH_DIR PROGRESS_DIR
export TRACK_STORE_DIR SCENE_INDEX_DIR CONTEXT_PRIOR_DIR CONTEXT_PRIOR_MODE

_process_one() {
    local idx=$1
    if PYTHONPATH="$_REPO_ROOT/src" python3 "$_REPO_ROOT/scripts/build_entry_exit_dataset.py" \
            "$DATA_DIR" \
            --dataset-name "$DATASET_NAME" \
            --recording-idx "$idx" \
            --maps-dir "$MAPS_DIR" \
            --graph-dir "$GRAPH_DIR" \
            --artifacts-dir "$ARTIFACTS_DIR" \
            --track-store-dir "$TRACK_STORE_DIR" \
            --scene-index-dir "$SCENE_INDEX_DIR" \
            --context-prior-dir "$CONTEXT_PRIOR_DIR" \
            --context-prior-mode "$CONTEXT_PRIOR_MODE" \
            >"$PROGRESS_DIR/log_${idx}.txt" 2>&1; then
        touch "$PROGRESS_DIR/done_${idx}"
    else
        touch "$PROGRESS_DIR/done_${idx}"
        touch "$PROGRESS_DIR/failed_${idx}"
    fi
}
export -f _process_one

_progress_watcher() {
    local total=$1 dir=$2
    local bar_len=40
    local done_count=0
    while [[ $done_count -lt $total ]]; do
        done_count=$(find "$dir" -maxdepth 1 -name 'done_*' 2>/dev/null | wc -l)
        local filled=$(( done_count * bar_len / total ))
        local bar
        bar="$(printf '%*s' "$filled" '' | tr ' ' '#')$(printf '%*s' "$((bar_len - filled))" '' | tr ' ' '-')"
        printf "\r  [%s] %3d%% (%d/%d)" "$bar" "$(( done_count * 100 / total ))" "$done_count" "$total" >&2
        sleep 0.3
    done
    printf "\r  [%s] 100%% (%d/%d)\n" "$(printf '%*s' "$bar_len" '' | tr ' ' '#')" "$total" "$total" >&2
}

_progress_watcher "$TOTAL" "$PROGRESS_DIR" &
WATCHER_PID=$!

printf '%s\n' "${indices[@]}" \
    | xargs -P "$JOBS" -I{} bash -c '_process_one "$@"' _ {}

wait "$WATCHER_PID" 2>/dev/null || true

succeeded=()
failed=()
for idx in "${indices[@]}"; do
    if [[ -f "$PROGRESS_DIR/failed_${idx}" ]]; then
        failed+=("$idx")
    else
        succeeded+=("$idx")
    fi
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "" >&2
    echo "==> Failed recording logs:" >&2
    for idx in "${failed[@]}"; do
        echo "--- recording $idx ---" >&2
        cat "$PROGRESS_DIR/log_${idx}.txt" >&2
    done
fi

echo ""
echo "==> Summary: ${#succeeded[@]} succeeded, ${#failed[@]} failed."
[[ ${#succeeded[@]} -gt 0 ]] && echo "    Succeeded: ${succeeded[*]}"
[[ -f "$ARTIFACTS_DIR/track_store/build_summary.json" ]] && echo "    Build summary: $ARTIFACTS_DIR/track_store/build_summary.json"
[[ ${#failed[@]} -gt 0 ]] && { echo "    Failed:    ${failed[*]}" >&2; exit 1; }
exit 0
