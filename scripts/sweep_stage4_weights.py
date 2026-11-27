#!/usr/bin/env python3
# TRAC: Stage 4 (full_cascade_finetune) ADE-weight sweep driver (operator entry point, GPU-heavy).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Stage 4 (full_cascade_finetune) ADE-weight sweep driver (operator entry point, GPU-heavy).

Runs AFTER every module123_stage3 seed is fully trained and BEFORE the module-4
dispatcher:

  1. bash scripts/shell/run_module3_multigpu.sh --skip-capacity   # trains stage-3 seeds
  2. python scripts/sweep_stage4_weights.py --gpus 0,1             # THIS SCRIPT -> lock ade_weight
  3. bash scripts/shell/run_stage4_multigpu.sh

Fans the ``ade_grid`` from configs/calibration/stage4_weight_grid.yaml out as one
``train.py --weight-cell`` job per point across the GPUs. Unlike the stage-3 sweep,
equality_weight and inequality_weight are NOT swept: per the 2026-07-22 decision
they are inherited unchanged from the stage-3 lock (per_stage.stage3 cell 12) via
configs/calibration/constraint_weights.yaml per_stage.stage4, and are pinned
identically on every cell. Each cell is a short stage-4 proxy training that
warm-starts the FULL cascade (module1, module2, module3, all three prefixes pointed
at the SAME promoted stage-3 checkpoint) at the locked capacity with the
GNN-selection winner graph, seed fixed at 7 so cross-cell differences are
attributable to ade_weight alone.

After the grid, computes the ground-truth constraint floor on the val split (shared,
model-independent, reused from scripts/sweep_m3_weights.py), applies the
epsilon-constraint selection rule (feasible = within feasibility_factor of the floor;
winner = min val final_ade_xy among feasible, falling back to equality), and writes
artifacts/calibration/stage4_weight_sweep.json. The operator reviews the report and
fills per_stage.stage4.ade_weight in configs/calibration/constraint_weights.yaml; the
module-4 dispatcher REFUSES to sweep lr+batch or train while that lock is null.

Resumable: a cell whose cell_result.json exists is skipped unless --force. Failed
cells are reported, never silently dropped. --dry-run prints the staged plan with no
GPU touch and no side effects.
"""

from __future__ import annotations

import argparse
import copy
import json
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import yaml  # noqa: E402

from trac.calibration import weight_sweep  # noqa: E402
from sweep_m3_weights import (  # noqa: E402
    _compute_gt_floor,
    _is_trained_checkpoint,
    _missing_budget_knobs,
    _read_gnn_winner,
)


def _ts() -> str:
    """Return the current UTC timestamp formatted as ``YYYYMMDDTHHMMSS``.

    Returns:
        Compact UTC timestamp string for log filenames and console prefixes.
    """
    return datetime.utcnow().strftime("%Y%m%dT%H%M%S")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Stage 4 ADE-weight sweep.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--gpus", default="0,1", help="Comma-separated GPU ids (default 0,1)")
    parser.add_argument("--data-root", default="artifacts/")
    parser.add_argument("--grid", default=weight_sweep.DEFAULT_STAGE4_GRID_PATH)
    parser.add_argument("--base-config", default="configs/experiments/full_cascade_finetune.yaml")
    parser.add_argument(
        "--gnn-lock", default="configs/calibration/module2_graph_selection.yaml",
        help="GNN-selection lock providing the winner graph",
    )
    parser.add_argument(
        "--stage3-checkpoint", default="artifacts/train/module123_stage3/checkpoint.pt",
        help="Promoted full-cascade stage-3 checkpoint; ALL THREE module prefixes warm-start from it",
    )
    parser.add_argument("--cells-root", default="artifacts/calibration/stage4_weight_sweep")
    parser.add_argument("--output", default="artifacts/calibration/stage4_weight_sweep.json")
    parser.add_argument("--force", action="store_true", help="Re-run cells with existing results")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan; no GPU touch")
    return parser.parse_args()


def _missing_stage4_eq_ineq(lock_path: str) -> list[str]:
    """Return missing locked equality/inequality weight keys for Stage 4.

    Args:
        lock_path: Path to ``constraint_weights.yaml``.

    Returns:
        List of missing key names from ``("equality_weight", "inequality_weight")``.
    """
    return weight_sweep.missing_locked_weight_keys(
        lock_path, stage="stage4", keys=("equality_weight", "inequality_weight")
    )


def _read_stage4_eq_ineq(lock_path: str) -> dict[str, float]:
    """Read locked Stage 4 equality and inequality weights from the constraint lock file.

    Args:
        lock_path: Path to ``constraint_weights.yaml``.

    Returns:
        Mapping with float ``equality_weight`` and ``inequality_weight`` values.
    """
    result = weight_sweep.read_locked_weights(
        lock_path, stage="stage4", keys=("equality_weight", "inequality_weight")
    )
    if result is None:
        raise SystemExit(f"ERROR: {lock_path} per_stage.stage4 equality/inequality unexpectedly null")
    return result


def _build_cell_config(
    base: dict, cell: dict, grid: dict, *, graph_type: str, stage3_checkpoint: str
) -> dict:
    """Construct the Stage 4 training configuration for a single ADE-weight cell.

    Args:
        base: Base ``full_cascade_finetune`` config dictionary.
        cell: Cell dictionary specifying ``ade_weight``, ``equality_weight``, and
            ``inequality_weight``.
        grid: Loaded Stage 4 weight-grid metadata dictionary.
        graph_type: Locked Module-2 interaction graph mode.
        stage3_checkpoint: Promoted Stage 3 checkpoint path used to warm-start all 3 modules.

    Returns:
        Derived cell training configuration dictionary.
    """
    cfg = copy.deepcopy(base)
    cfg["seed"] = 7
    cfg["use_saturation_budget"] = True
    cfg["graph"] = {"type": graph_type}
    # Set EXPLICITLY on every cell; never rely on the base config's own init_modules
    # (which may point at a different / stale checkpoint or be absent entirely).
    cfg["init_modules"] = {
        "module1": stage3_checkpoint,
        "module2": stage3_checkpoint,
        "module3": stage3_checkpoint,
    }
    cfg["sweep"] = {"enabled": False}
    cfg["batch_size"] = int(grid["batch_size"])
    cfg["weight_sweep"] = {"proxy_epochs": int(grid["proxy_epochs"])}
    constraint_loss = dict(cfg.get("constraint_loss") or {})
    constraint_loss["equality_weight"] = float(cell["equality_weight"])
    constraint_loss["inequality_weight"] = float(cell["inequality_weight"])
    constraint_loss["ade_weight"] = float(cell["ade_weight"])
    cfg["constraint_loss"] = constraint_loss
    return cfg


def _run_cells(pending: list[dict], gpus: list[str], data_root: str, log_dir: Path) -> list[dict]:
    """Fan pending Stage 4 weight-sweep cells across GPUs, one subprocess per GPU.

    Args:
        pending: List of cell dicts to execute.
        gpus: List of CUDA device ID strings.
        data_root: Dataset artifact root passed to ``train.py``.
        log_dir: Directory where per-cell log files are written.

    Returns:
        List of failure summary dicts for cells that exited non-zero or produced no result.
    """
    work: queue.Queue[dict] = queue.Queue()
    for cell in pending:
        work.put(cell)
    failures: list[dict] = []
    failures_lock = threading.Lock()

    def worker(gpu: str) -> None:
        """Pull cells from the shared queue and execute them sequentially on one GPU.

        Args:
            gpu: CUDA visible device identifier assigned to this worker thread.
        """
        import os

        while True:
            try:
                cell = work.get_nowait()
            except queue.Empty:
                return
            cell_dir = Path(cell["dir"])
            log_path = log_dir / f"cell_{cell['index']}_gpu{gpu}_{_ts()}.log"
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "train.py"),
                "--config", str(cell_dir / "config.yaml"),
                "--data-root", data_root,
                "--output-dir", str(cell_dir),
                "--device", "cuda:0",
                "--weight-cell",
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
            print(
                f"[{_ts()}] [GPU {gpu}] WEIGHT-CELL START cell_{cell['index']} "
                f"(w_ade={cell['ade_weight']}) -> {log_path}",
                flush=True,
            )
            with open(log_path, "w", encoding="utf-8") as log_file:
                rc = subprocess.run(
                    cmd, cwd=REPO_ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT
                ).returncode
            if rc == 0 and (cell_dir / "cell_result.json").exists():
                print(f"[{_ts()}] [GPU {gpu}] WEIGHT-CELL DONE  cell_{cell['index']}", flush=True)
            else:
                with failures_lock:
                    failures.append({"index": cell["index"], "rc": rc, "log": str(log_path)})
                print(
                    f"[{_ts()}] [GPU {gpu}] WEIGHT-CELL FAIL  cell_{cell['index']} (rc={rc}) "
                    f"-- see {log_path}",
                    flush=True,
                )

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return failures


def main() -> int:
    """Run the Stage 4 ADE-weight sweep, select a winner, and write the JSON report.

    Returns:
        Exit status code (0 if a feasible winner was selected or on dry-run, 1 if none passed).
    """
    args = parse_args()
    grid = weight_sweep.load_stage4_grid(args.grid)
    gpus = [g for g in args.gpus.split(",") if g != ""]

    graph_type, _m2_stage = _read_gnn_winner(Path(args.gnn_lock))
    base_config = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))

    # ---- gates (all before any GPU touch) ----
    lock_path = weight_sweep.DEFAULT_LOCK_PATH
    missing_budget = _missing_budget_knobs()
    missing_eq_ineq = _missing_stage4_eq_ineq(lock_path)
    stage3_trained = _is_trained_checkpoint(Path(args.stage3_checkpoint))

    if args.dry_run:
        print(f"[dry-run] grid: ade_grid={grid['ade_grid']}, proxy_epochs={grid['proxy_epochs']}, "
              f"batch={grid['batch_size']}, gpus={gpus}")
        print(f"[dry-run] graph: {graph_type}; stage3_checkpoint (all 3 prefixes): "
              f"{args.stage3_checkpoint}")
        print(f"[dry-run] budget gate: "
              + ("LOCKED" if not missing_budget else f"MISSING {missing_budget} (would REFUSE)"))
        print(f"[dry-run] eq/ineq gate (per_stage.stage4): "
              + ("LOCKED" if not missing_eq_ineq else f"MISSING {missing_eq_ineq} (would REFUSE)"))
        print(f"[dry-run] warm-start {args.stage3_checkpoint}: "
              + ("trained" if stage3_trained else "MISSING/UNTRAINED (would REFUSE)"))
        if not missing_eq_ineq:
            eq_ineq = _read_stage4_eq_ineq(lock_path)
            cells = weight_sweep.enumerate_stage4_cells(grid, eq_ineq)
            for cell in cells:
                done = (Path(args.cells_root) / f"cell_{cell['index']}" / "cell_result.json").exists()
                print(f"  cell_{cell['index']:<3} w_ade={cell['ade_weight']:<6} "
                      f"w_eq={cell['equality_weight']:<6} w_ineq={cell['inequality_weight']:<6} "
                      f"{'SKIP (result exists)' if done and not args.force else 'RUN'}")
        print(f"[dry-run] then: GT floor on val split (CPU) -> selection -> {args.output}")
        return 0

    if missing_budget:
        raise SystemExit(
            f"REFUSE: cascade sub-budget knob(s) {missing_budget} still null in "
            f"configs/calibration/saturation_budgets.yaml. Lock the capacity before sweeping "
            f"stage-4 weights at it."
        )
    if missing_eq_ineq:
        raise SystemExit(
            f"REFUSE: configs/calibration/constraint_weights.yaml per_stage.stage4 key(s) "
            f"{missing_eq_ineq} still null. Fill equality_weight/inequality_weight (inherited "
            f"from the stage-3 lock, cell 12) before sweeping ade_weight."
        )
    if not stage3_trained:
        raise SystemExit(
            f"REFUSE: warm-start checkpoint {args.stage3_checkpoint} is missing or untrained "
            f"(no epoch key). Train and promote module123_stage3 first."
        )

    eq_ineq = _read_stage4_eq_ineq(lock_path)
    cells = weight_sweep.enumerate_stage4_cells(grid, eq_ineq)

    # ---- generate cell configs; resume via cell_result.json ----
    cells_root = Path(args.cells_root)
    log_dir = Path("logs/stage4_weight_sweep")
    log_dir.mkdir(parents=True, exist_ok=True)
    pending: list[dict] = []
    for cell in cells:
        cell_dir = cells_root / f"cell_{cell['index']}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        cell_cfg = _build_cell_config(
            base_config, cell, grid, graph_type=graph_type, stage3_checkpoint=args.stage3_checkpoint
        )
        (cell_dir / "config.yaml").write_text(yaml.safe_dump(cell_cfg), encoding="utf-8")
        cell["dir"] = str(cell_dir)
        if not args.force and (cell_dir / "cell_result.json").exists():
            print(f"[{_ts()}] cell_{cell['index']}: result exists, skipping (resume).", flush=True)
            continue
        pending.append(cell)

    print(f"[{_ts()}] {len(pending)}/{len(cells)} cell(s) to run on GPUs {gpus}.", flush=True)
    started = time.perf_counter()
    failures = _run_cells(pending, gpus, args.data_root, log_dir) if pending else []

    # ---- collect results ----
    collected: list[dict] = []
    for cell in cells:
        result_path = Path(cell["dir"]) / "cell_result.json"
        if not result_path.exists():
            continue
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        collected.append({**{k: cell[k] for k in
                             ("index", "ade_weight", "equality_weight", "inequality_weight")},
                          "val_metrics": payload.get("val_metrics") or {},
                          "proxy_epochs": payload.get("proxy_epochs")})
    if not collected:
        raise SystemExit(
            f"ERROR: no usable cell_result.json under {cells_root} (every cell failed). "
            f"Inspect {log_dir} and re-run; finished cells resume for free."
        )
    if failures:
        print(f"[{_ts()}] WARNING: {len(failures)} cell(s) failed and are EXCLUDED from "
              f"selection: {[f['index'] for f in failures]}", flush=True)

    # ---- GT floor + selection + report ----
    print(f"[{_ts()}] computing GT constraint floor on the val split (CPU)...", flush=True)
    floor = _compute_gt_floor(base_config, args.data_root)
    selection = weight_sweep.select_winner(
        collected, floor, **grid["selection"],
        metric=weight_sweep.STAGE4_SELECTION_METRIC, fallback=weight_sweep.STAGE4_FALLBACK_METRIC,
    )

    import train as train_mod

    sample_cfg = _build_cell_config(base_config, cells[0], grid,
                                    graph_type=graph_type, stage3_checkpoint=args.stage3_checkpoint)
    fingerprint = train_mod._sweep_fingerprint(sample_cfg, args.data_root)

    report = {
        "schema_version": 1,
        "stage": "stage4",
        "grid": {
            "ade_grid": grid["ade_grid"],
            "proxy_epochs": grid["proxy_epochs"],
            "batch_size": grid["batch_size"],
            "equality_weight": eq_ineq["equality_weight"],
            "inequality_weight": eq_ineq["inequality_weight"],
        },
        "graph_type": graph_type,
        "init_modules": {
            "module1": args.stage3_checkpoint,
            "module2": args.stage3_checkpoint,
            "module3": args.stage3_checkpoint,
        },
        "data_fingerprint": fingerprint,
        "gt_floor": floor,
        "selection": selection,
        "cells": sorted(collected, key=lambda c: c["index"]),
        "failures": failures,
        "wall_time_s": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[{_ts()}] stage-4 weight sweep complete -> {output}")
    print(f"  GT floor: equality={floor['equality']:.3e} inequality={floor['inequality']:.3e} "
          f"({floor['num_sequences']} val sequences)")
    print(f"  thresholds: equality<={selection['thresholds']['equality']:.3e} "
          f"inequality<={selection['thresholds']['inequality']:.3e} "
          f"(factor {selection['feasibility_factor']})")
    print(f"  feasible cells: {selection['feasible_indices']} of {selection['num_usable']} usable")
    winner = selection["winner"]
    if winner is None:
        print("  NO cell passed feasibility. Review the report (Pareto data is in `cells`), then "
              "either extend the grid upward or relax selection.feasibility_factor deliberately.")
        return 1
    print(f"  RECOMMENDED: cell_{winner['index']} w_ade={winner['ade_weight']} "
          f"(w_eq={winner['equality_weight']} w_ineq={winner['inequality_weight']} fixed) "
          f"({weight_sweep.STAGE4_SELECTION_METRIC}="
          f"{winner['val_metrics'].get(weight_sweep.STAGE4_SELECTION_METRIC)})")
    print("  To lock, fill per_stage.stage4.ade_weight in "
          "configs/calibration/constraint_weights.yaml with the chosen cell's weight, then "
          "re-run scripts/shell/run_stage4_multigpu.sh.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
