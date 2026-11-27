#!/usr/bin/env python3
# TRAC: Module 3 constraint-weight sweep driver (operator entry point, GPU-heavy).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Module 3 constraint-weight sweep driver (operator entry point, GPU-heavy).

Runs BETWEEN the Module 3 capacity stage and the --skip-capacity sweep+train:

  1. bash scripts/shell/run_module3_multigpu.sh             # capacity -> lock m3_hidden_dim
  2. python scripts/sweep_m3_weights.py --gpus 0,1          # THIS SCRIPT -> lock weights
  3. bash scripts/shell/run_module3_multigpu.sh --skip-capacity

Fans the (equality_weight x inequality_weight) grid from
configs/calibration/m3_weight_grid.yaml out as one ``train.py --weight-cell`` job per
point across the GPUs (deviation_weight fixed, the anchor), each cell a short stage-3
proxy training that warm-starts the frozen M1+M2 at the locked capacity with the
GNN-selection winner graph. Every cell uses the SAME seed (the base config's), so
cross-cell differences are attributable to the weights alone.

After the grid, computes the ground-truth constraint floor on the val split (the
equality/inequality residuals of the GT-derived 4D states, the noise level real
trajectories carry at 25 Hz), applies the epsilon-constraint selection rule
(feasible = within feasibility_factor of the floor; winner = min val smoothed_ade_xy
among feasible), and writes artifacts/calibration/m3_weight_sweep.json. The operator
reviews the report and fills per_stage.stage3 in
configs/calibration/constraint_weights.yaml; the Module 3 dispatcher REFUSES to
sweep lr+batch or train while that lock is null.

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

import torch  # noqa: E402
import yaml  # noqa: E402

from trac.calibration import weight_sweep  # noqa: E402


def _ts() -> str:
    """Return the current UTC timestamp formatted as ``YYYYMMDDTHHMMSS``.

    Returns:
        Compact UTC timestamp string for log filenames and console prefixes.
    """
    return datetime.utcnow().strftime("%Y%m%dT%H%M%S")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Module 3 constraint-weight sweep.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--gpus", default="0,1", help="Comma-separated GPU ids (default 0,1)")
    parser.add_argument("--data-root", default="artifacts/")
    parser.add_argument("--grid", default=weight_sweep.DEFAULT_GRID_PATH)
    parser.add_argument("--base-config", default="configs/experiments/module123_stage3.yaml")
    parser.add_argument(
        "--gnn-lock", default="configs/calibration/module2_graph_selection.yaml",
        help="GNN-selection lock providing the winner graph and the M2 stage name",
    )
    parser.add_argument("--m1-checkpoint", default="artifacts/train/module1_stage1/checkpoint.pt")
    parser.add_argument(
        "--m2-checkpoint", default=None,
        help="Default: artifacts/train/<GNN winner stage>/checkpoint.pt",
    )
    parser.add_argument("--cells-root", default="artifacts/calibration/m3_weight_sweep")
    parser.add_argument("--output", default="artifacts/calibration/m3_weight_sweep.json")
    parser.add_argument("--force", action="store_true", help="Re-run cells with existing results")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan; no GPU touch")
    return parser.parse_args()


def _is_trained_checkpoint(path: Path) -> bool:
    """Check whether a checkpoint exists and carries an ``epoch`` key.

    Args:
        path: Path to the candidate checkpoint file.

    Returns:
        True if the checkpoint exists, loads cleanly, and contains ``"epoch"``.
    """
    if not path.exists():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(payload, dict) and "epoch" in payload


def _read_gnn_winner(lock_path: Path) -> tuple[str, str]:
    """Read the winning graph mode and stage name from the GNN-selection lock file.

    Args:
        lock_path: Path to ``module2_graph_selection.yaml``.

    Returns:
        Tuple of ``(winner_graph_mode, winner_stage_name)``.
    """
    if not lock_path.exists():
        raise SystemExit(
            f"ERROR: GNN-selection lock not found at {lock_path}. Run the GNN selection and the "
            f"Module 2 dispatcher before the Module 3 weight sweep."
        )
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    mode, cfg = lock.get("winner_graph_mode"), lock.get("winner_config")
    if not mode or not cfg:
        raise SystemExit(f"ERROR: {lock_path} missing winner_graph_mode/winner_config")
    return str(mode), Path(str(cfg)).stem


def _missing_budget_knobs() -> list[str]:
    """Return cascade sub-budget keys that are still null in ``saturation_budgets.yaml``.

    Returns:
        List of unset knob names from ``("m2_hidden_dim", "m3_hidden_dim")``.
    """
    sat = yaml.safe_load(
        Path("configs/calibration/saturation_budgets.yaml").read_text(encoding="utf-8")
    ) or {}
    cascade = (sat.get("per_method") or {}).get("cascade") or {}
    return [k for k in ("m2_hidden_dim", "m3_hidden_dim") if cascade.get(k) is None]


def _build_cell_config(
    base: dict, cell: dict, grid: dict, *, graph_type: str, init_modules: dict
) -> dict:
    """Construct the stage-3 training configuration for a single weight-sweep cell.

    Args:
        base: Base stage-3 experiment config dictionary.
        cell: Cell dictionary with equality, inequality, and deviation weights.
        grid: Loaded weight-grid metadata dictionary.
        graph_type: Locked Module-2 interaction graph mode.
        init_modules: Mapping of upstream module names to warm-start checkpoint paths.

    Returns:
        Derived cell training configuration dictionary.
    """
    cfg = copy.deepcopy(base)
    cfg["use_saturation_budget"] = True
    cfg["init_modules"] = dict(init_modules)
    cfg["graph"] = {"type": graph_type}
    cfg["sweep"] = {"enabled": False}
    cfg["batch_size"] = int(grid["batch_size"])
    cfg["weight_sweep"] = {"proxy_epochs": int(grid["proxy_epochs"])}
    constraint_loss = dict(cfg.get("constraint_loss") or {})
    constraint_loss["equality_weight"] = float(cell["equality_weight"])
    constraint_loss["inequality_weight"] = float(cell["inequality_weight"])
    constraint_loss["deviation_weight"] = float(cell["deviation_weight"])
    cfg["constraint_loss"] = constraint_loss
    return cfg


def _run_cells(pending: list[dict], gpus: list[str], data_root: str, log_dir: Path) -> list[dict]:
    """Fan pending weight-sweep cells across GPUs, one subprocess at a time per GPU.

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
                f"(w_eq={cell['equality_weight']} w_ineq={cell['inequality_weight']}) -> {log_path}",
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


def _compute_gt_floor(base_config: dict, data_root: str) -> dict:
    """Compute the ground-truth constraint residual floor on the validation split on CPU.

    Args:
        base_config: Base experiment config supplying constraint bounds and boundary exclusion.
        data_root: Dataset artifact root directory.

    Returns:
        Dictionary of ground-truth equality/inequality residual floors and sequence count.
    """
    import train as train_mod  # scripts/train.py; heavy import deferred past --dry-run

    from trac.models.state_derivation import derive_4d_state_from_positions

    floor_cfg = copy.deepcopy(base_config)
    floor_cfg.setdefault("inputs", {})["use_context"] = False
    floor_cfg["batch_size"] = 64
    loader = train_mod._build_dataloader(
        floor_cfg, data_root, torch.device("cpu"), split="val", shuffle=False,
        num_workers=4, persistent_workers=False,
    )
    accumulator = weight_sweep.ConstraintFloorAccumulator(
        k_boundary_exclusion=int(base_config.get("k_boundary_exclusion", 2)),
        bounds=train_mod._constraint_bounds_from_config(base_config),
    )
    with torch.no_grad():
        for batch in loader:
            positions = batch["ego_positions_xy"]
            mask = batch["ego_mask"]
            dt_scalar = float(batch["dt"].float().mean().item())
            state = derive_4d_state_from_positions(positions, mask=mask, dt=dt_scalar)
            accumulator.update(state, mask, dt=dt_scalar)
    return accumulator.result()


def main() -> int:
    """Run the Module 3 constraint-weight sweep, select a winner, and write the report.

    Returns:
        Exit status code (0 if a feasible winner was selected or on dry-run, 1 if none passed).
    """
    args = parse_args()
    grid = weight_sweep.load_grid(args.grid)
    cells = weight_sweep.enumerate_cells(grid)
    gpus = [g for g in args.gpus.split(",") if g != ""]

    graph_type, m2_stage = _read_gnn_winner(Path(args.gnn_lock))
    m2_checkpoint = args.m2_checkpoint or f"artifacts/train/{m2_stage}/checkpoint.pt"
    init_modules = {"module1": args.m1_checkpoint, "module2": m2_checkpoint}
    base_config = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))

    # ---- gates (all before any GPU touch) ----
    missing_budget = _missing_budget_knobs()
    if args.dry_run:
        print(f"[dry-run] grid: {len(cells)} cells "
              f"(eq={grid['equality_grid']} x ineq={grid['inequality_grid']}, "
              f"w_dev={grid['deviation_weight']}), proxy_epochs={grid['proxy_epochs']}, "
              f"batch={grid['batch_size']}, gpus={gpus}")
        print(f"[dry-run] graph: {graph_type}; init_modules: {init_modules}")
        print(f"[dry-run] budget gate: "
              + ("LOCKED" if not missing_budget else f"MISSING {missing_budget} (would REFUSE)"))
        for ckpt in init_modules.values():
            state = "trained" if _is_trained_checkpoint(Path(ckpt)) else "MISSING/UNTRAINED (would REFUSE)"
            print(f"[dry-run] warm-start {ckpt}: {state}")
        for cell in cells:
            done = (Path(args.cells_root) / f"cell_{cell['index']}" / "cell_result.json").exists()
            print(f"  cell_{cell['index']:<3} w_eq={cell['equality_weight']:<6} "
                  f"w_ineq={cell['inequality_weight']:<6} "
                  f"{'SKIP (result exists)' if done and not args.force else 'RUN'}")
        print(f"[dry-run] then: GT floor on val split (CPU) -> selection -> {args.output}")
        return 0
    if missing_budget:
        raise SystemExit(
            f"REFUSE: cascade sub-budget knob(s) {missing_budget} still null in "
            f"configs/calibration/saturation_budgets.yaml. Lock the capacity (step 1, the "
            f"capacity stage) before sweeping weights at it."
        )
    for name, ckpt in init_modules.items():
        if not _is_trained_checkpoint(Path(ckpt)):
            raise SystemExit(
                f"REFUSE: warm-start checkpoint for {name} at {ckpt} is missing or untrained "
                f"(no epoch key). Train the upstream module first."
            )

    # ---- generate cell configs; resume via cell_result.json ----
    cells_root = Path(args.cells_root)
    log_dir = Path("logs/m3_weight_sweep")
    log_dir.mkdir(parents=True, exist_ok=True)
    pending: list[dict] = []
    for cell in cells:
        cell_dir = cells_root / f"cell_{cell['index']}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        cell_cfg = _build_cell_config(
            base_config, cell, grid, graph_type=graph_type, init_modules=init_modules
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
                             ("index", "equality_weight", "inequality_weight", "deviation_weight")},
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
    selection = weight_sweep.select_winner(collected, floor, **grid["selection"])

    import train as train_mod

    sample_cfg = _build_cell_config(base_config, cells[0], grid,
                                    graph_type=graph_type, init_modules=init_modules)
    fingerprint = train_mod._sweep_fingerprint(sample_cfg, args.data_root)

    report = {
        "schema_version": 1,
        "stage": "stage3",
        "grid": {k: grid[k] for k in ("deviation_weight", "equality_grid", "inequality_grid",
                                      "proxy_epochs", "batch_size")},
        "graph_type": graph_type,
        "init_modules": init_modules,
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

    print(f"\n[{_ts()}] weight sweep complete -> {output}")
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
    print(f"  RECOMMENDED: cell_{winner['index']} w_eq={winner['equality_weight']} "
          f"w_ineq={winner['inequality_weight']} w_dev={winner['deviation_weight']} "
          f"({weight_sweep.SELECTION_METRIC}={winner['val_metrics'].get(weight_sweep.SELECTION_METRIC)})")
    print("  To lock, fill per_stage.stage3 in configs/calibration/constraint_weights.yaml with "
          "the chosen cell's weights, then re-run the Module 3 dispatcher with --skip-capacity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
