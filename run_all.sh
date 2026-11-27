#!/usr/bin/env bash
# TRAC: Reproduce the paper's tables and figures from preprocessed data.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

# Reproduces the paper's tables and figures. Combine flags freely; shared prerequisite
# stages run at most once per invocation. The script calls `python`, so run it inside
# the project environment:
#   uv run ./run_all.sh --table2 --fig3       (or activate .venv first)
#   ./run_all.sh --help                       (every flag, output path, and option)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

GPUS="${GPUS:-0}"
SEEDS_CSV="${SEEDS:-0,1,2}"
PROJECTION_WORKERS="${TRAC_PROJECTION_WORKERS:-32}"
DATA_ROOT="${DATA_ROOT:-artifacts/}"
RAW_ROOT="${RAW_ROOT:-data}"

# Run order independent of flag order: preprocessing and training first, figures and tables
# next, runtime (Table 7) last.
TARGETS="preprocess train_baselines train_cascade table1 table2 table3 table4 table5 table6 fig1 fig3 fig4 fig5 fig6 table7"
ALL_TARGETS="table1 table2 table3 table4 table5 table6 fig1 fig3 fig4 fig5 fig6 table7"

DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./run_all.sh [OPTIONS] TARGET...

Reproduce TRAC paper tables and figures. Run inside the project environment:
  uv run ./run_all.sh --table2 --fig3        (or activate .venv first)

Pipeline stages:
  --preprocess         Build lanelet graphs, track stores, scene indexes, splits, and geo-adj cache
  --train-baselines    Train all baselines across seeds at locked saturation budgets
  --train-cascade      Train TRAC Stages 1 to 4 across seeds at locked capacities and weights

Paper tables:
  --table1             Table 1, dataset and split counts            -> artifacts/analysis/dataset_split_counts/
  --table2             Table 2, test reconstruction accuracy        -> artifacts/analysis/headline_test.json
  --table3             Table 3, implied-control quartiles/bounds    -> artifacts/analysis/per_step_controls/, central_violation/
  --table4             Table 4, downstream emissions/safety proxies -> artifacts/analysis/headline_test.json
  --table5             Table 5, locked hyperparameter summary       -> artifacts/analysis/hyperparameters_summary.json
  --table6             Table 6, stagewise cascade ablation          -> artifacts/eval/stagewise_test.json, central_violation_stages_test.json
  --table7             Table 7, inference runtime breakdown         -> artifacts/analysis/eval_batch32/runtime_table_test.txt

Paper figures (Figure 2 is a TikZ diagram in the manuscript):
  --fig1               Figure 1, roundabout teaser                  -> artifacts/figures/teaser_clear.pdf
  --fig3               Figure 3, ADE CDF and ADE vs duration        -> artifacts/figures/fig3_ade_cdf.pdf, fig6_ade_vs_duration.pdf
  --fig4               Figure 4, speed and acceleration profiles    -> artifacts/figures/fig2_control_profiles.pdf
  --fig5               Figure 5, constraint satisfaction curves     -> artifacts/figures/fig4_constraint_satisfaction.pdf
  --fig6               Figure 6, qualitative percentile casebook    -> artifacts/figures/fig1_qualitative_overlay.pdf

Shortcut:
  --all                All paper tables and figures (Table 7 runs last)

Options:
  --gpus LIST                Comma-separated CUDA device IDs for training (default: 0)
  --seeds LIST               Comma-separated training seeds (default: 0,1,2)
  --projection-workers N     CasADi IPOPT CPU worker pool size (default: 32)
  --data-root DIR            Preprocessed artifact root (default: artifacts/)
  --dry-run                  Print commands in order without executing them
  -h, --help                 Show this help

Raw datasets (inD and rounD) are not redistributed. Place them under data/inD-dataset/
and data/rounD-dataset/ before running --preprocess (see README.md).
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

# Print a command, then run it unless --dry-run.
run() {
  printf '+ %s\n' "$*"
  if (( DRY_RUN == 0 )); then
    "$@"
  fi
}

# once STAGE: succeed the first time STAGE is seen in this invocation, fail afterwards.
once() {
  local var="DONE_$1"
  if [[ -n "${!var:-}" ]]; then
    return 1
  fi
  printf -v "$var" 1
}

want() { printf -v "WANT_$1" 1; }
wanted() {
  local var="WANT_$1"
  [[ -n "${!var:-}" ]]
}

# ---- shared prerequisite stages ----

stage_preprocess() {
  once preprocess || return 0
  if (( DRY_RUN == 0 )) && [[ -f "artifacts/splits/metadata.json" && -d "artifacts/scene_index" ]]; then
    echo "skip: artifacts/splits/metadata.json exists (run scripts/shell/build_all_preprocessing.sh --clean to rebuild)"
    return 0
  fi
  if (( DRY_RUN == 0 )) && [[ ! -d "$RAW_ROOT/inD-dataset/data" || ! -d "$RAW_ROOT/rounD-dataset/data" ]]; then
    die "Raw datasets missing under $RAW_ROOT/inD-dataset/ and $RAW_ROOT/rounD-dataset/." \
      "See README.md for levelXdata download and layout instructions."
  fi
  echo "=== preprocess inD and rounD datasets, splits, and geometric adjacency cache ==="
  run bash scripts/shell/build_all_preprocessing.sh \
    --datasets "ind round" \
    --artifacts-dir artifacts \
    --raw-root "$RAW_ROOT" \
    --graph-root data/processed_maps
  run python scripts/build_splits.py \
    --scene-index-dir artifacts/scene_index \
    --output-dir artifacts/splits \
    --seed 42
  run python scripts/precompute_geometric_adjacency.py \
    --config configs/experiments/module12_stage2_geometric.yaml \
    --data-root "$DATA_ROOT"
}

stage_train_baselines() {
  once train_baselines || return 0
  stage_preprocess
  echo "=== train baselines across seeds ($SEEDS_CSV) at locked saturation budgets ==="
  # shellcheck disable=SC2086
  run bash scripts/shell/run_phase4_baselines_multigpu.sh \
    --gpus "$GPUS" \
    --seeds $SEEDS_SPACE \
    --data-root "$DATA_ROOT" \
    --split val \
    --satbudget \
    --no-tmux
}

stage_train_cascade() {
  once train_cascade || return 0
  stage_preprocess
  echo "=== train TRAC cascade Stages 1 to 4 across seeds ($SEEDS_CSV) ==="
  # shellcheck disable=SC2086
  run bash scripts/shell/run_module1_multigpu.sh \
    --gpus "$GPUS" \
    --seeds $SEEDS_SPACE \
    --data-root "$DATA_ROOT" \
    --split val \
    --no-tmux
  # shellcheck disable=SC2086
  run bash scripts/shell/run_module2_multigpu.sh \
    --gpus "$GPUS" \
    --seeds $SEEDS_SPACE \
    --data-root "$DATA_ROOT" \
    --split val \
    --skip-capacity \
    --no-tmux
  # shellcheck disable=SC2086
  run bash scripts/shell/run_module3_multigpu.sh \
    --gpus "$GPUS" \
    --seeds $SEEDS_SPACE \
    --data-root "$DATA_ROOT" \
    --split val \
    --skip-capacity \
    --no-tmux
  # shellcheck disable=SC2086
  run bash scripts/shell/run_stage4_multigpu.sh \
    --gpus "$GPUS" \
    --seeds $SEEDS_SPACE \
    --data-root "$DATA_ROOT" \
    --split val \
    --no-tmux
}

stage_eval_baselines_test() {
  once eval_baselines_test || return 0
  stage_train_baselines
  echo "=== evaluate baseline suite on test split ==="
  run python scripts/run_baseline_suite.py \
    --data-root "$DATA_ROOT" \
    --output-dir artifacts/baselines \
    --split test \
    --checkpoint-suffix satbudget \
    artifacts/baselines/comparison_test.json
}

stage_eval_stagewise_test() {
  once eval_stagewise_test || return 0
  stage_train_cascade
  echo "=== evaluate TRAC stages and projected variants on test split ==="
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/aggregate_stagewise.py \
    --split test \
    --data-root "$DATA_ROOT" \
    --include-projected-cold \
    --include-projected-ce-cold \
    artifacts/eval/stagewise_test.json
}

stage_gt_co2_test() {
  once gt_co2_test || return 0
  stage_preprocess
  echo "=== compute per-sequence ground-truth emissions and safety references ==="
  run python scripts/experiments/gt_co2_outliers.py --split test
}

stage_headline_test() {
  once headline_test || return 0
  stage_eval_baselines_test
  stage_eval_stagewise_test
  stage_gt_co2_test
  echo "=== assemble headline comparison and downstream proxy tables (Tables 2 and 4) ==="
  run python scripts/experiments/headline_table.py \
    --split test \
    --json-out artifacts/analysis/headline_test.json
}

stage_per_sequence_test() {
  once per_sequence_test || return 0
  stage_eval_baselines_test
  stage_eval_stagewise_test
  echo "=== export seed-0 per-sequence test evaluations for figures ==="
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/experiments/dump_per_sequence.py --split test
}

stage_qualitative_figures() {
  once qualitative_figures || return 0
  stage_per_sequence_test
  echo "=== render qualitative percentile casebook and control profiles (Figures 4 and 6) ==="
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/experiments/render_qualitative_figures.py
}

# ---- targets ----

target_preprocess() { stage_preprocess; }
target_train_baselines() { stage_train_baselines; }
target_train_cascade() { stage_train_cascade; }

target_table1() {
  stage_preprocess
  echo "=== Table 1: dataset and split counts ==="
  run python scripts/experiments/dataset_split_counts/count_splits.py
}

target_table2() { stage_headline_test; }

target_table3() {
  stage_train_baselines
  stage_train_cascade
  echo "=== Table 3: per-step implied-control quartiles and central bound violations ==="
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/experiments/per_step_control_quantiles.py
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/experiments/central_violation_stats.py
}

target_table4() { stage_headline_test; }

target_table5() {
  echo "=== Table 5: export locked hyperparameter grids and selected values ==="
  run python -c '
import json, pathlib, yaml
files = [
    "configs/calibration/capacity_grid.yaml",
    "configs/calibration/saturation_budgets.yaml",
    "configs/calibration/module2_graph_selection.yaml",
    "configs/calibration/m3_weight_grid.yaml",
    "configs/calibration/stage4_weight_grid.yaml",
    "configs/calibration/constraint_weights.yaml",
    "configs/calibration/swept_hyperparams.yaml",
]
summary = {p: yaml.safe_load(pathlib.Path(p).read_text(encoding="utf-8")) for p in files}
out = pathlib.Path("artifacts/analysis/hyperparameters_summary.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"wrote {out} ({len(files)} calibration files)")
'
}

target_table6() {
  stage_eval_stagewise_test
  echo "=== Table 6: stagewise ablation central-difference violations ==="
  run python scripts/experiments/central_violation_stages.py
}

target_table7() {
  stage_eval_baselines_test
  stage_eval_stagewise_test
  echo "=== Table 7: inference runtime breakdown ==="
  run python -c '
import json, pathlib, numpy as np
out_dir = pathlib.Path("artifacts/paper_pack_ce/eval")
out_dir.mkdir(parents=True, exist_ok=True)
sources = [
    ("artifacts/baselines", ["prior_only", "minimum_jerk", "kalman", "residual_mlp",
     "trajectron_pp_strict", "trajectron_pp_native", "mtrajrec_strict", "mtrajrec_native",
     "transformer_interp"]),
    ("artifacts/eval", ["full_cascade_finetune", "full_cascade_finetune_projected_cold",
     "full_cascade_finetune_projected_ce_cold"]),
]
for src_dir, keys in sources:
    src = pathlib.Path(src_dir)
    for key in keys:
        seeded = sorted(src.glob(f"{key}_seed_*_test.json"))
        single = src / f"{key}_test.json"
        if seeded:
            recs = [json.loads(p.read_text(encoding="utf-8")) for p in seeded]
            rt_keys = set().union(*(r.get("runtime_metrics", {}).keys() for r in recs))
            mean_rt, std_rt = {}, {}
            for rk in sorted(rt_keys):
                vals = [r["runtime_metrics"][rk] for r in recs if rk in r.get("runtime_metrics", {}) and isinstance(r["runtime_metrics"][rk], (int, float))]
                if vals:
                    mean_rt[rk] = float(np.mean(vals))
                    std_rt[rk] = float(np.std(vals, ddof=0))
            payload = {"model_name": key, "num_seeds": len(recs), "runtime_metrics": mean_rt, "std_blocks": {"runtime_metrics": std_rt}}
            (out_dir / f"{key}_test.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        elif single.exists():
            (out_dir / f"{key}_test.json").write_text(single.read_text(encoding="utf-8"), encoding="utf-8")
'
  run python scripts/experiments/runtime_table.py
}

target_fig1() {
  stage_per_sequence_test
  echo "=== Figure 1: roundabout teaser ==="
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/experiments/render_teaser_figure.py
}

target_fig3() {
  stage_per_sequence_test
  echo "=== Figure 3: ADE CDF and ADE vs duration ==="
  run python scripts/experiments/render_distribution_figures.py
}

target_fig4() { stage_qualitative_figures; }

target_fig5() {
  stage_train_baselines
  stage_train_cascade
  echo "=== Figure 5: constraint satisfaction curves ==="
  run env TRAC_PROJECTION_WORKERS="$PROJECTION_WORKERS" \
    python scripts/experiments/extract_control_distributions.py
  run python scripts/experiments/render_fig4_constraint_satisfaction.py
}

target_fig6() { stage_qualitative_figures; }

# ---- argument parsing ----

if (( $# == 0 )); then
  usage >&2
  exit 2
fi

while (( $# > 0 )); do
  case "$1" in
    --preprocess) want preprocess; shift ;;
    --train-baselines) want train_baselines; shift ;;
    --train-cascade) want train_cascade; shift ;;
    --table1) want table1; shift ;;
    --table2) want table2; shift ;;
    --table3) want table3; shift ;;
    --table4) want table4; shift ;;
    --table5) want table5; shift ;;
    --table6) want table6; shift ;;
    --table7) want table7; shift ;;
    --fig1) want fig1; shift ;;
    --fig3) want fig3; shift ;;
    --fig4) want fig4; shift ;;
    --fig5) want fig5; shift ;;
    --fig6) want fig6; shift ;;
    --all)
      for t in $ALL_TARGETS; do want "$t"; done
      shift
      ;;
    --gpus)
      [[ $# -ge 2 ]] || die "--gpus requires a value"
      GPUS="$2"; shift 2 ;;
    --seeds)
      [[ $# -ge 2 ]] || die "--seeds requires a value"
      SEEDS_CSV="$2"; shift 2 ;;
    --projection-workers)
      [[ $# -ge 2 ]] || die "--projection-workers requires a value"
      PROJECTION_WORKERS="$2"; shift 2 ;;
    --data-root)
      [[ $# -ge 2 ]] || die "--data-root requires a value"
      DATA_ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

SEEDS_SPACE="${SEEDS_CSV//,/ }"

any=0
for t in $TARGETS; do
  if wanted "$t"; then any=1; fi
done
if (( any == 0 )); then
  echo "error: no target given" >&2
  usage >&2
  exit 2
fi
if (( DRY_RUN == 0 )) && ! command -v python >/dev/null 2>&1; then
  die "python not found: run 'uv run ./run_all.sh ...' or activate .venv first"
fi
if (( DRY_RUN == 1 )); then
  echo "dry run: commands are printed, not run"
fi

for t in $TARGETS; do
  if wanted "$t"; then
    "target_$t"
  fi
done
echo "=== done ==="
