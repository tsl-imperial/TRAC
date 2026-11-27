#!/usr/bin/env bash
# TRAC: Module for build all preprocessing (scripts/shell/build_all_preprocessing.sh).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Phase 2 one-shot: build ALL preprocessing for BOTH datasets in one line.
#
# Produces, for each dataset (ind, round):
#   1. processed lanelet graphs   -> data/processed_maps/<ds>/*.json
#   2. track store (layer 1)      -> artifacts/track_store/<ds>/*.h5
#   3. scene index (layer 2)      -> artifacts/scene_index/<ds>/*.json
#   4. context priors (layer 3)   -> artifacts/context_priors/<ds>/*.h5   (sidecar mode)
# Layers 2-4 are emitted together by build_all_scene_records.sh; the graph build
# is an upstream dependency of that step and is run first.
#
# Usage:
#   bash scripts/shell/build_all_preprocessing.sh [options]
#
# Options:
#   --datasets "ind round"   Which datasets to build (default: "ind round")
#   --artifacts-dir DIR      Output artifacts root (default: artifacts)
#   --raw-root DIR           Parent of the *-dataset raw dirs (default: data)
#   --graph-root DIR         Root for processed lanelet graphs (default: data/processed_maps)
#   --jobs N                 Parallel recordings per dataset (default: auto in inner script)
#   --context-prior-mode M   Context prior mode (default: sidecar)
#   --clean                  rm -rf the three data layers for each target dataset
#                            before building. Use this after a filter/schema change
#                            (e.g. the loitering filter) so stale per-scene sidecars
#                            do not linger as orphans. Does NOT touch graphs, train/,
#                            eval/, splits/, or any other artifacts subtree.
#   --rebuild-graphs         Force lanelet graph rebuild even if graphs already exist.
#   --skip-graphs            Skip the lanelet graph step entirely.
#   --force                  Proceed even if another process holds track_store .h5 files
#                            open (DANGEROUS: that is how a deadlocked DataLoader silently
#                            zeroes your store). Default behaviour is to abort with the PIDs.
#   -h, --help               Show this help.
#
# Example (clean full rebuild of everything):
#   bash scripts/shell/build_all_preprocessing.sh --clean
#
# Example (data layers only, maps already processed):
#   bash scripts/shell/build_all_preprocessing.sh --clean --skip-graphs

set -uo pipefail

usage() { sed -n '2,40p' "$0" >&2; exit "${1:-1}"; }

DATASETS="ind round"
ARTIFACTS_DIR="artifacts"
RAW_ROOT="data"
GRAPH_ROOT="data/processed_maps"
JOBS=""
CONTEXT_PRIOR_MODE="sidecar"
CLEAN=0
REBUILD_GRAPHS=0
SKIP_GRAPHS=0
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --datasets) DATASETS="$2"; shift 2 ;;
        --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
        --raw-root) RAW_ROOT="$2"; shift 2 ;;
        --graph-root) GRAPH_ROOT="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --context-prior-mode) CONTEXT_PRIOR_MODE="$2"; shift 2 ;;
        --clean) CLEAN=1; shift ;;
        --rebuild-graphs) REBUILD_GRAPHS=1; shift ;;
        --skip-graphs) SKIP_GRAPHS=1; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT" || { echo "ERROR: cannot cd to repo root $REPO_ROOT" >&2; exit 1; }

export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT/src"

# Map a dataset name to its raw data dir and lanelet OSM dir.
_raw_data_dir() {
    case "$1" in
        ind)   echo "$RAW_ROOT/inD-dataset/data" ;;
        round) echo "$RAW_ROOT/rounD-dataset/data" ;;
        *)     echo "" ;;
    esac
}
_raw_maps_dir() {
    case "$1" in
        ind)   echo "$RAW_ROOT/inD-dataset/maps/lanelets" ;;
        round) echo "$RAW_ROOT/rounD-dataset/maps/lanelets" ;;
        *)     echo "" ;;
    esac
}

# --- Preflight: refuse to truncate track stores another process holds open. ---
# A deadlocked DataLoader (orphaned pt_data_worker) holding read locks on the
# .h5 files makes h5py.File(path, "w") truncate-then-fail, silently zeroing the
# store. Abort loudly instead of corrupting data.
_lock_preflight() {
    local store_root="$ARTIFACTS_DIR/track_store"
    [[ -d "$store_root" ]] || return 0
    command -v lsof >/dev/null 2>&1 || { echo "  (lsof not found; skipping stale-lock check)" >&2; return 0; }
    local holders
    holders="$(lsof 2>/dev/null | grep "/track_store/.*\.h5" | awk '{print $2}' | sort -un)"
    [[ -z "$holders" ]] && return 0
    echo "" >&2
    echo "ERROR: another process is holding track_store .h5 files open." >&2
    echo "       Truncating them now would corrupt the store (this is the deadlocked-DataLoader trap)." >&2
    echo "       Offending PIDs:" >&2
    for p in $holders; do
        echo "         PID $p: $(ps -o args= -p "$p" 2>/dev/null | head -c 140)" >&2
    done
    echo "       Kill them, then re-run. To override (not recommended): --force" >&2
    echo "         kill -9 $holders" >&2
    return 1
}

if [[ $FORCE -eq 0 ]]; then
    _lock_preflight || exit 1
else
    echo "==> --force given: skipping stale-lock preflight." >&2
fi

echo "==> Phase 2 preprocessing"
echo "    datasets       : $DATASETS"
echo "    artifacts dir  : $ARTIFACTS_DIR"
echo "    graph root     : $GRAPH_ROOT"
echo "    clean          : $([[ $CLEAN -eq 1 ]] && echo yes || echo no)"
echo "    graphs         : $([[ $SKIP_GRAPHS -eq 1 ]] && echo skip || ([[ $REBUILD_GRAPHS -eq 1 ]] && echo rebuild || echo 'build-if-missing'))"

overall_rc=0
declare -a SUMMARY=()

for ds in $DATASETS; do
    data_dir="$(_raw_data_dir "$ds")"
    maps_dir="$(_raw_maps_dir "$ds")"
    graph_dir="$GRAPH_ROOT/$ds"
    if [[ -z "$data_dir" ]]; then
        echo "ERROR: unknown dataset '$ds' (expected ind or round). For nonstandard layouts call build_all_scene_records.sh directly." >&2
        SUMMARY+=("$ds: SKIPPED (unknown)"); overall_rc=1; continue
    fi
    if [[ ! -d "$data_dir" ]]; then
        echo "ERROR: raw data dir missing for $ds: $data_dir" >&2
        SUMMARY+=("$ds: FAILED (missing raw data)"); overall_rc=1; continue
    fi

    echo ""
    echo "================ dataset: $ds ================"

    # --- Optional clean of the three data layers (graphs are preserved). ---
    if [[ $CLEAN -eq 1 ]]; then
        echo "  [clean] removing track_store/$ds scene_index/$ds context_priors/$ds"
        rm -rf "$ARTIFACTS_DIR/track_store/$ds" "$ARTIFACTS_DIR/scene_index/$ds" "$ARTIFACTS_DIR/context_priors/$ds"
    fi

    # --- Layer 0: lanelet graphs (upstream dependency). ---
    if [[ $SKIP_GRAPHS -eq 1 ]]; then
        echo "  [graphs] skipped (--skip-graphs)"
    else
        shopt -s nullglob
        existing_graphs=("$graph_dir"/*.json)
        shopt -u nullglob
        if [[ ${#existing_graphs[@]} -gt 0 && $REBUILD_GRAPHS -eq 0 ]]; then
            echo "  [graphs] ${#existing_graphs[@]} graph json already present in $graph_dir (use --rebuild-graphs to force)"
        else
            echo "  [graphs] building lanelet graphs -> $graph_dir"
            graph_args=(python3 "$REPO_ROOT/scripts/build_lanelet_graphs.py" "$data_dir" "$maps_dir" --dataset-name "$ds" --output-dir "$GRAPH_ROOT")
            [[ $REBUILD_GRAPHS -eq 1 ]] && graph_args+=(--overwrite)
            if ! "${graph_args[@]}"; then
                echo "  ERROR: lanelet graph build failed for $ds" >&2
                SUMMARY+=("$ds: FAILED (graphs)"); overall_rc=1; continue
            fi
        fi
    fi

    # --- Layers 1-3: track store + scene index + context priors. ---
    echo "  [layers] building track_store + scene_index + context_priors"
    scene_args=(bash "$SCRIPT_DIR/build_all_scene_records.sh" "$ds" "$data_dir" "$ARTIFACTS_DIR" "$maps_dir" "$graph_dir" --context-prior-mode "$CONTEXT_PRIOR_MODE")
    [[ -n "$JOBS" ]] && scene_args+=(--jobs "$JOBS")
    if "${scene_args[@]}"; then
        SUMMARY+=("$ds: OK")
    else
        echo "  ERROR: scene-record build reported failures for $ds (see logs above)" >&2
        SUMMARY+=("$ds: FAILED (scene records)"); overall_rc=1
    fi
done

echo ""
echo "==> Phase 2 summary"
for line in "${SUMMARY[@]}"; do echo "    $line"; done
[[ -f "$ARTIFACTS_DIR/track_store/build_summary.json" ]] && echo "    build summary: $ARTIFACTS_DIR/track_store/build_summary.json"
if [[ $overall_rc -ne 0 ]]; then
    echo "==> One or more datasets failed." >&2
else
    echo "==> All requested preprocessing completed."
fi
exit $overall_rc
