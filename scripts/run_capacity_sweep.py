#!/usr/bin/env python3
# TRAC: Wide capacity sweep harness for Phase 3.9 parameter-budget calibration.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Wide capacity sweep harness for Phase 3.9 parameter-budget calibration.

Usage:
  python3 scripts/run_capacity_sweep.py \\
    --all-swept \\
    --grid-from configs/calibration/capacity_grid.yaml \\
    --seeds 0 1 \\
    --data-root artifacts/ \\
    --output artifacts/calibration/capacity_sweep.json

  # Dry run (enumerate plan without training):
  python3 scripts/run_capacity_sweep.py --all-swept --grid-from ... --seeds 0 1 \\
    --data-root artifacts/ --output /dev/null --dry-run
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

# Map method names (from capacity_grid.yaml) to their experiment config base
_METHOD_TO_BASE_CONFIG = {
    "mtrajrec_strict": "configs/experiments/mtrajrec_strict.yaml",
    "mtrajrec_native": "configs/experiments/mtrajrec_native.yaml",
    "trajectron_pp_strict": "configs/experiments/trajectron_pp_strict.yaml",
    "trajectron_pp_native": "configs/experiments/trajectron_pp_native.yaml",
    "module1_proxy": "configs/experiments/module1_stage1.yaml",
    "full_cascade_confirm": "configs/experiments/module1_stage1.yaml",  # proxy only
    "transformer_interp": "configs/experiments/transformer_interp.yaml",
    # Staged per-module proxies (deliverable C). Each is swept on a trained, frozen
    # upstream via a TOP-LEVEL init_modules: warm-start (deliverable B). They are NOT
    # in _ALL_SWEPT because they require a trained upstream, so they are invoked
    # explicitly via --method module2_proxy / --method module3_proxy.
    "module2_proxy": "configs/experiments/module12_stage2_spatiotemporal_distance.yaml",
    "module3_proxy": "configs/experiments/module123_stage3.yaml",
}

# Point keys that are TOP-LEVEL config knobs, NOT capacity knobs that belong in the
# model: block. _compose_cell_config pops these out of the point and lifts them to the
# cell config top level. "init_modules" is a warm-start source; "graph" selects the
# interaction-graph family, which build_model_from_config reads from cfg["graph"] (not
# cfg["model"]) so the selected graph threads through both the stage2 and stage3 builds.
_TOP_LEVEL_POINT_KEYS = ("init_modules", "graph")

def _is_trained_ckpt(path: Path) -> bool:
    """Return whether a checkpoint exists and contains an ``epoch`` key.

    Args:
        path: Path to the candidate checkpoint file.

    Returns:
        True only if ``path`` exists, loads cleanly, and is a dict with an ``epoch`` key.
    """
    if not path.exists():
        return False
    try:
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(d, dict) and "epoch" in d
    except Exception:
        return False


def _checkpoint_fingerprint(ckpt_path: str | Path) -> dict:
    """Compute a content fingerprint of an upstream warm-start checkpoint.

    The sha256 of the raw file bytes (truncated to 16 hex chars) is the strong
    identity; mtime and size are recorded as weaker fallbacks. This mirrors the
    fingerprint train.py records for the same checkpoint, but is reimplemented
    LOCALLY (not imported) because scripts.train has heavy import-time side effects.

    If the path does not exist yet (compose can run before the upstream is trained,
    e.g. during --emit-configs / --plan-cells / --dry-run), a graceful
    ``{"missing": True, "path": ...}`` marker is returned instead of raising, so
    those non-training modes never fail on an absent upstream checkpoint.

    Args:
        ckpt_path: Path to the upstream checkpoint file.

    Returns:
        Dictionary with ``sha256``, ``mtime``, and ``size_bytes`` (or a ``missing`` marker).
    """
    import hashlib

    path = Path(ckpt_path)
    if not path.exists():
        return {"missing": True, "path": str(path)}
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "sha256": digest.hexdigest()[:16],
        "mtime": stat.st_mtime,
        "size_bytes": stat.st_size,
    }


def _init_modules_provenance(init_modules: dict) -> dict:
    """Fingerprint every upstream checkpoint referenced by an ``init_modules`` mapping.

    Args:
        init_modules: Mapping of module prefix names to checkpoint paths.

    Returns:
        Dictionary mapping each prefix to its ``{"path": str, "fingerprint": dict}`` record.
    """
    return {
        str(prefix): {
            "path": str(ckpt_path),
            "fingerprint": _checkpoint_fingerprint(ckpt_path),
        }
        for prefix, ckpt_path in init_modules.items()
    }


_ALL_SWEPT = [
    "module1_proxy",
    "trajectron_pp_strict", "trajectron_pp_native",
    "mtrajrec_strict", "mtrajrec_native",
    "transformer_interp",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Phase 3.9 capacity sweep harness.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Capacity sweep harness for Phase 3.9")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--method", action="append", dest="methods",
                     choices=list(_METHOD_TO_BASE_CONFIG.keys()),
                     help="Method(s) to sweep (repeatable)")
    grp.add_argument("--all-swept", action="store_true",
                     help="Sweep all standard methods (module1_proxy + 4 baselines)")
    parser.add_argument("--grid-from", required=True, help="Path to capacity_grid.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--eval-split", type=str, default="val",
                        help="Split for the capacity-determining metric (default: val). Training "
                             "always uses each config's own split (train); only the post-train "
                             "eval that feeds the saturation knee uses this split.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned (method, point, seed) triples without training")
    # --- multi-GPU shell-dispatcher support modes (run_capacity_sweep_multigpu.sh) ---
    parser.add_argument("--plan-cells", action="store_true",
                        help="Print one 'method<TAB>point_idx<TAB>seed' line per cell, then exit "
                             "(consumed by the multi-GPU shell dispatcher).")
    parser.add_argument("--emit-configs", metavar="SWEEP_ROOT", default=None,
                        help="Write every per-cell config.yaml under SWEEP_ROOT, then exit "
                             "(up-front config generation; avoids worker races).")
    parser.add_argument("--aggregate-cells", metavar="SWEEP_ROOT", default=None,
                        help="Read per-cell eval.json files under SWEEP_ROOT and write the "
                             "aggregated --output capacity_sweep.json, then exit.")
    return parser.parse_args()


def load_grid(grid_path: str) -> dict:
    """Load a capacity sweep grid specification YAML file.

    Args:
        grid_path: Path to the capacity grid YAML file.

    Returns:
        Parsed YAML grid dictionary.
    """
    with open(grid_path) as fh:
        return yaml.safe_load(fh)


def _param_count_for_config(config: dict) -> int:
    """Instantiate the model specified by ``config`` and return its parameter count.

    Args:
        config: Experiment configuration dictionary.

    Returns:
        Total parameter count of the constructed model.
    """
    from trac.utils import param_count
    from trac.models.capacity import build_model_from_config
    model = build_model_from_config(config)
    return param_count(model)


def _compose_cell_config(
    base_config: dict,
    point_setting: dict,
    seed: int,
    batch_size: int | None = None,
    eval_batch_size: int | None = None,
) -> dict:
    """Compose a per-cell training config from a base config and grid point setting.

    Composes a per-cell config = ``deepcopy(base) + seed + model=<capacity knobs>``.
    A point may carry TOP-LEVEL-ONLY keys (``init_modules``, see ``_TOP_LEVEL_POINT_KEYS``)
    that are NOT capacity knobs: those are popped out of the point and lifted to the
    config top level (so train.py's deliverable-B warm-start sees ``init_modules`` at
    top level), while every REMAINING point key is a capacity knob and lands in
    ``cfg["model"]``.

    When a point carries ``init_modules``, the referenced upstream checkpoints are
    fingerprinted and the provenance is attached under ``cfg["init_modules_provenance"]``
    so the hidden input is persisted with the emitted config (deliverable C2-prov).

    BEHAVIOUR PRESERVATION: when the point carries NO top-level keys (the baseline /
    module1_proxy case), the returned config is byte-identical to the legacy
    ``{**deepcopy(base), "seed": seed, "model": dict(point)}`` shape — no
    ``init_modules`` key and no ``init_modules_provenance`` key are added.

    Args:
        base_config: Base experiment configuration dictionary.
        point_setting: Capacity grid point dictionary (capacity knobs plus optional top-level keys).
        seed: Random seed for this sweep cell.
        batch_size: Optional training batch size override.
        eval_batch_size: Optional evaluation batch size override.

    Returns:
        Composed per-cell configuration dictionary.
    """
    cfg = copy.deepcopy(base_config)
    cfg["seed"] = seed

    point = copy.deepcopy(point_setting)
    top_level: dict = {}
    for key in _TOP_LEVEL_POINT_KEYS:
        if key in point:
            top_level[key] = point.pop(key)

    cfg["model"] = point  # remaining point keys are capacity knobs

    # Lift each popped TOP-LEVEL key to the cell config top level (e.g. "graph" lands at
    # cfg["graph"] so build_model_from_config reads it, NOT cfg["model"]). init_modules is
    # handled below so its upstream-checkpoint provenance can be attached.
    for key, value in top_level.items():
        if key == "init_modules":
            continue
        cfg[key] = value

    init_modules = top_level.get("init_modules")
    if init_modules:
        cfg["init_modules"] = init_modules
        cfg["init_modules_provenance"] = _init_modules_provenance(init_modules)

    if batch_size is not None:
        cfg["batch_size"] = int(batch_size)
    if eval_batch_size is not None:
        cfg["eval_batch_size"] = int(eval_batch_size)
    return cfg


def _run_one(
    method: str,
    point_setting: dict,
    seed: int,
    base_config: dict,
    data_root: str,
    dry_run: bool,
    eval_split: str = "val",
    batch_size: int | None = None,
    eval_batch_size: int | None = None,
) -> dict | None:
    """Run train and eval for a single ``(method, point, seed)`` cell.

    Training uses the cell config's own split (``train``); the post-train eval that produces the
    capacity metric runs on ``eval_split`` (default ``val``) via ``evaluate.py --split``.

    Args:
        method: Method name in the capacity grid.
        point_setting: Capacity grid point dictionary.
        seed: Random seed for this cell.
        base_config: Base experiment configuration dictionary.
        data_root: Dataset artifact root directory.
        dry_run: If True, print the plan without running training or evaluation.
        eval_split: Dataset split for post-training evaluation.
        batch_size: Optional training batch size override.
        eval_batch_size: Optional evaluation batch size override.

    Returns:
        Dictionary containing ``val_ade``, ``param_count`` (and optional
        ``init_modules_provenance``), or ``None`` during ``dry_run``.
    """
    # Single source of cell composition (deliverable C2): pops TOP-LEVEL-ONLY keys
    # (init_modules) out of the point to the config top level and attaches the upstream
    # fingerprint provenance, so shelling out to train.py triggers the deliverable-B
    # warm-start automatically and the hidden input is recorded in this mode too.
    cfg = _compose_cell_config(
        base_config, point_setting, seed,
        batch_size=batch_size, eval_batch_size=eval_batch_size,
    )
    init_provenance = cfg.get("init_modules_provenance")

    def _result(val_ade: float) -> dict:
        """Assemble the serial-mode cell result dictionary with optional provenance.

        Args:
            val_ade: Validation ADE scalar (or NaN on failure).

        Returns:
            Result dict containing ``val_ade``, ``param_count``, and optional provenance.
        """
        # Every serial-mode result carries the upstream fingerprint so this mode has no
        # unrecorded hidden input (deliverable C2-prov). The key is omitted for non-proxy
        # cells (no init_modules) so their output stays unchanged.
        out = {"val_ade": val_ade, "param_count": pc}
        if init_provenance:
            out["init_modules_provenance"] = init_provenance
        return out

    # Measure param count (no subprocess needed).
    pc = _param_count_for_config(cfg)

    if dry_run:
        print(f"[dry-run] method={method} setting={point_setting} seed={seed} param_count={pc}"
              + (f" init_provenance={init_provenance}" if init_provenance else ""))
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "config.yaml"
        with cfg_path.open("w") as fh:
            yaml.safe_dump(cfg, fh)

        out_dir = Path(tmpdir) / "train_out"
        train_cmd = [
            sys.executable, "scripts/train.py", str(cfg_path),
            "--data-root", data_root,
            "--output-dir", str(out_dir),
        ]
        subprocess.run(train_cmd, check=True, cwd=str(REPO))

        eval_out = Path(tmpdir) / "eval.json"
        ckpt = out_dir / "checkpoint.pt"
        if not _is_trained_ckpt(ckpt):
            print(
                f"[run_capacity_sweep] SKIP eval for method={method} seed={seed}: "
                f"checkpoint.pt {'missing epoch key (untrained/init)' if ckpt.exists() else 'does not exist'}",
                flush=True,
            )
            return _result(float("nan"))
        eval_cmd = [
            sys.executable, "scripts/evaluate.py", str(cfg_path),
            "--data-root", data_root,
            "--output", str(eval_out),
            "--checkpoint", str(ckpt),
            "--split", eval_split,
        ]
        proc = subprocess.run(eval_cmd, cwd=str(REPO), capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[warn] eval failed for {method} {point_setting} seed={seed}: {proc.stderr[:200]}")
            return _result(float("nan"))

        result = json.loads(eval_out.read_text())
        metrics = result.get("metrics", result)
        val_ade = float(metrics.get("ade_xy", metrics.get("val_ade", float("nan"))))
        return _result(val_ade)


# ---------------------------------------------------------------------------
# Shared helpers: cell layout + per-method aggregation.
#
# These are the single source of truth shared by the serial path (main) and the
# multi-GPU shell dispatcher (scripts/shell/run_capacity_sweep_multigpu.sh), which
# trains each (method, point, seed) cell on its own GPU and then calls
# --aggregate-cells to rebuild the SAME capacity_sweep.json the serial path emits.
# ---------------------------------------------------------------------------

def _cell_dir(sweep_root: Path, method: str, point_idx: int, seed: int) -> Path:
    """Resolve the canonical per-cell artifact directory.

    Args:
        sweep_root: Root directory of the capacity sweep.
        method: Method name in the sweep.
        point_idx: Zero-based index of the capacity grid point.
        seed: Random seed index.

    Returns:
        Path ``<sweep_root>/<method>/point_<point_idx>/seed_<seed>``.
    """
    return Path(sweep_root) / method / f"point_{point_idx}" / f"seed_{seed}"


def _build_cell_config(
    base_config: dict,
    point_setting: dict,
    seed: int,
    batch_size: int | None = None,
    eval_batch_size: int | None = None,
) -> dict:
    """Build a per-cell configuration via ``_compose_cell_config``.

    Mirrors ``_run_one`` so shell-dispatched cells train the exact same model as the
    serial harness, including top-level ``init_modules`` lifting and upstream
    checkpoint provenance recording.

    Args:
        base_config: Base experiment configuration dictionary.
        point_setting: Capacity grid point dictionary.
        seed: Random seed index.
        batch_size: Optional training batch size override.
        eval_batch_size: Optional evaluation batch size override.

    Returns:
        Composed per-cell configuration dictionary.
    """
    return _compose_cell_config(
        base_config, point_setting, seed,
        batch_size=batch_size, eval_batch_size=eval_batch_size,
    )


def _resolve_sweep_batch(grid: dict, method: str) -> tuple[int | None, int | None]:
    """Resolve ``(batch_size, eval_batch_size)`` overrides for a method's new cells.

    Precedence: per-method override (``grid[method]['batch_size']`` /
    ``['eval_batch_size']``) > top-level ``grid['sweep_defaults']`` > None (use the
    base config's own value).

    Args:
        grid: Loaded capacity grid dictionary.
        method: Method name to resolve batch sizes for.

    Returns:
        Tuple ``(batch_size, eval_batch_size)``, with ``None`` for unset axes.
    """
    defaults = grid.get("sweep_defaults", {}) or {}
    method_grid = grid.get(method, {}) or {}
    bs = method_grid.get("batch_size", defaults.get("batch_size"))
    ebs = method_grid.get("eval_batch_size", defaults.get("eval_batch_size"))
    return (int(bs) if bs is not None else None,
            int(ebs) if ebs is not None else None)


def _read_cell_val_ade(eval_path: Path) -> float:
    """Extract validation ADE from a per-cell ``eval.json`` file.

    Args:
        eval_path: Path to the cell's evaluation JSON file.

    Returns:
        Validation ADE scalar, or ``NaN`` if missing or unreadable.
    """
    try:
        result = json.loads(Path(eval_path).read_text())
    except (OSError, json.JSONDecodeError):
        return float("nan")
    metrics = result.get("metrics", result)
    return float(metrics.get("ade_xy", metrics.get("val_ade", float("nan"))))


def _summarize_point(setting: dict, param_count: int | None, seed_ades: list[float]) -> dict:
    """Summarize per-seed validation ADEs for a single capacity grid point.

    Args:
        setting: Grid point configuration dictionary.
        param_count: Model parameter count for this grid point.
        seed_ades: Per-seed validation ADE values (may include NaN).

    Returns:
        Point summary dictionary with setting, param count, per-seed ADEs, mean, and std.
    """
    valid = [a for a in seed_ades if a == a]  # filter NaN
    mean = sum(valid) / len(valid) if valid else float("nan")
    std = (float((sum((a - mean) ** 2 for a in valid) / max(len(valid), 1)) ** 0.5)
           if valid else float("nan"))
    return {
        "setting": dict(setting),
        "param_count": param_count or 0,
        "val_ade_per_seed": seed_ades,
        "val_ade_mean": mean,
        "val_ade_std": std,
    }


def _aggregate_method(method: str, method_grid: dict, point_results: list[dict],
                      seeds: list[int]) -> dict:
    """Apply the seed-stable saturation rule to a method's grid point results.

    Args:
        method: Method name being aggregated.
        method_grid: Grid specification entry for ``method``.
        point_results: Summarized per-point result dictionaries.
        seeds: List of evaluated seed indices.

    Returns:
        Method summary dictionary containing ``knob``, ``points``, and ``saturation``.
    """
    from scripts.saturation import (
        SeedKneeResult, check_seed_stability, find_knee_for_seed,
    )
    all_param_counts = [p["param_count"] for p in point_results]
    seed_knee_results: list[SeedKneeResult] = []
    dropped_cells: list[dict] = []  # OOM'd / missing points excluded from the knee
    for s_idx, _seed in enumerate(seeds):
        # Pair (param_count, ade) per point for this seed, then drop NaN pairs TOGETHER
        # (an OOM'd or otherwise-missing cell). Two reasons this must be pairwise:
        #   1. find_knee_for_seed asserts len(param_counts) == len(ades); dropping an ade
        #      without its param_count desyncs the arrays and crashes.
        #   2. leaving a NaN in place makes argmin/walk-left collapse to a spurious
        #      smallest-capacity knee with saturated_within_grid=True (a maximally-wrong
        #      budget) — exactly the OOM-at-top-of-grid case the H128 tier can produce.
        pcs: list[int] = []
        ades: list[float] = []
        for p_idx, p in enumerate(point_results):
            a = (p["val_ade_per_seed"][s_idx]
                 if s_idx < len(p["val_ade_per_seed"]) else float("nan"))
            if a == a:  # not NaN
                pcs.append(all_param_counts[p_idx])
                ades.append(a)
            else:
                dropped_cells.append({
                    "point_idx": p_idx, "seed_idx": s_idx,
                    "param_count": all_param_counts[p_idx],
                })
        if not ades:  # every point missing for this seed
            continue
        # threshold = 2.0 (operator floors at observed cross-seed noise post-hoc).
        knee = find_knee_for_seed(pcs, ades, threshold_pct=2.0, seed_idx=s_idx)
        seed_knee_results.append(knee)

    sat = check_seed_stability(seed_knee_results)
    return {
        "knob": method_grid.get("knob", "hidden_dim"),
        "points": point_results,
        "saturation": {
            "per_seed_knee_capacity": [r.knee_capacity for r in sat.per_seed_knees],
            "saturation_seed_unstable": sat.saturation_seed_unstable,
            "param_count": sat.param_count,
            "setting": None,  # operator fills after locking
            "argmin_capacity": sat.per_seed_knees[0].argmin_capacity if sat.per_seed_knees else None,
            "knee_capacity": sat.consensus_knee_capacity,
            "saturated_within_grid": (all(r.saturated_within_grid for r in sat.per_seed_knees)
                                      if sat.per_seed_knees else False),
            # Cells excluded from the knee because their eval.json was missing (OOM/crash).
            # The operator MUST review this before locking a budget from a thinned curve.
            "dropped_cells": dropped_cells,
        },
    }


def _derive_common_budget_B(methods_output: dict) -> dict | None:
    """Derive the sensitivity-only common budget ``B`` across stable methods.

    Args:
        methods_output: Mapping of method names to aggregated method result dicts.

    Returns:
        Dictionary describing common budget ``B`` and its anchor method, or ``None``
        if no method reached a stable saturation knee.
    """
    stable_param_counts = [
        m["saturation"]["param_count"]
        for m in methods_output.values()
        if m["saturation"]["param_count"] is not None
        and not m["saturation"]["saturation_seed_unstable"]
    ]
    if not stable_param_counts:
        return None
    b_value = max(stable_param_counts)
    anchor_method = next(
        k for k, v in methods_output.items()
        if v["saturation"]["param_count"] == b_value
    )
    return {
        "value": b_value,
        "cluster_lo": min(stable_param_counts),
        "cluster_hi": max(stable_param_counts),
        "anchor_method": anchor_method,
        "anchor_reason": "unset",
    }


def _write_output(output: dict, out_path_str: str) -> None:
    """Serialize the capacity sweep report dictionary to JSON on disk.

    Args:
        output: Aggregated capacity sweep output dictionary.
        out_path_str: Destination JSON file path string.
    """
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"[sweep] Written to {out_path}")


def _emit_cell_configs(sweep_root: Path, grid: dict, methods: list[str], seeds: list[int]) -> None:
    """Write every pending per-cell ``config.yaml`` up front for multi-GPU dispatch.

    Idempotency-and-provenance guard: a cell whose ``eval.json`` already exists is NOT
    re-emitted. That cell is skipped on re-run by the dispatcher anyway, and re-emitting
    would overwrite its config.yaml (e.g. with a new batch size) while its eval.json was
    produced under the OLD config — silently misrepresenting how that metric was trained.
    Skipping keeps completed cells' configs faithful to their results, and is what lets a
    new ``sweep_defaults`` batch apply ONLY to the newly-introduced cells.

    Args:
        sweep_root: Root directory under which cell configs are written.
        grid: Loaded capacity grid specification dictionary.
        methods: List of method names to emit configs for.
        seeds: List of seed indices to emit configs for.
    """
    n = 0
    n_skip = 0
    for method in methods:
        if method not in grid:
            print(f"[emit-configs] method {method!r} not in grid — skipping")
            continue
        base_cfg_path = REPO / _METHOD_TO_BASE_CONFIG.get(method, "")
        if not base_cfg_path.exists():
            print(f"[emit-configs] base config not found for {method}: {base_cfg_path}")
            continue
        with base_cfg_path.open() as fh:
            base_cfg = yaml.safe_load(fh)
        bs, ebs = _resolve_sweep_batch(grid, method)
        for point_idx, point in enumerate(grid[method].get("points", [])):
            for seed in seeds:
                cell = _cell_dir(sweep_root, method, point_idx, seed)
                if (cell / "eval.json").exists():
                    n_skip += 1  # completed cell: keep its config faithful to its result
                    continue
                cell.mkdir(parents=True, exist_ok=True)
                with (cell / "config.yaml").open("w") as fh:
                    yaml.safe_dump(
                        _build_cell_config(base_cfg, point, seed,
                                           batch_size=bs, eval_batch_size=ebs),
                        fh,
                    )
                n += 1
    print(f"[emit-configs] wrote {n} per-cell configs under {sweep_root} "
          f"({n_skip} completed cells skipped to preserve provenance)")


def _assert_upstream_not_stale(cell: Path) -> None:
    """Verify that a proxy cell's upstream warm-start checkpoints have not changed.

    A proxy cell's result depends on a hidden input: the trained upstream checkpoint it
    was warm-started from. The cell's config.yaml pins that checkpoint's identity under
    ``init_modules_provenance`` at emit time. Here, before aggregating a COMPLETED cell
    (eval.json present), recompute the CURRENT upstream fingerprint and compare. On a
    mismatch the cell's metric was trained against a since-changed upstream, so we RAISE
    rather than silently aggregating a stale result.

    No-op for cells with no recorded provenance (baseline / module1_proxy cells) and for
    cells whose config.yaml is absent.

    Args:
        cell: Path to the per-cell artifact directory containing ``config.yaml``.
    """
    cfg_path = cell / "config.yaml"
    if not cfg_path.exists():
        return
    try:
        cell_cfg = yaml.safe_load(cfg_path.read_text())
    except (OSError, yaml.YAMLError):
        return
    if not isinstance(cell_cfg, dict):
        return
    recorded = cell_cfg.get("init_modules_provenance")
    init_modules = cell_cfg.get("init_modules")
    if not recorded or not init_modules:
        return
    current = _init_modules_provenance(init_modules)
    for prefix, rec in recorded.items():
        cur = current.get(prefix)
        if cur is None:
            raise ValueError(
                f"stale-upstream guard: cell {cell} pins upstream prefix {prefix!r} but the "
                f"current init_modules mapping no longer references it."
            )
        if cur.get("fingerprint") != rec.get("fingerprint"):
            raise ValueError(
                f"stale-upstream guard: cell {cell} prefix {prefix!r} was trained against "
                f"upstream fingerprint {rec.get('fingerprint')} but the current checkpoint "
                f"at {cur.get('path')} fingerprints to {cur.get('fingerprint')}. The upstream "
                f"changed since this cell's eval.json was produced; re-train the cell or "
                f"restore the upstream rather than aggregating a stale result."
            )


def _aggregate_cells(sweep_root: Path, grid: dict, methods: list[str], seeds: list[int]) -> dict:
    """Aggregate per-cell ``eval.json`` files written by the multi-GPU dispatcher.

    Rebuilds the ``capacity_sweep.json`` payload the serial path would have produced.
    Param counts are recomputed from base+point on CPU (no training). For proxy cells
    that warm-start from a trained upstream, each completed cell is checked against
    its recorded upstream fingerprint so a stale-upstream re-run fails loud.

    Args:
        sweep_root: Root directory containing per-cell subdirectories.
        grid: Loaded capacity grid specification dictionary.
        methods: List of method names to aggregate.
        seeds: List of evaluated seed indices.

    Returns:
        Aggregated capacity sweep report dictionary.
    """
    output: dict = {
        "threshold_pct": 2.0,
        "split": "train->val",
        "seeds": seeds,
        "methods": {},
    }
    for method in methods:
        if method not in grid:
            print(f"[aggregate-cells] method {method!r} not in grid — skipping")
            continue
        method_grid = grid[method]
        base_cfg_path = REPO / _METHOD_TO_BASE_CONFIG.get(method, "")
        if not base_cfg_path.exists():
            print(f"[aggregate-cells] base config not found for {method}: {base_cfg_path}")
            continue
        with base_cfg_path.open() as fh:
            base_cfg = yaml.safe_load(fh)
        point_results: list[dict] = []
        for point_idx, point in enumerate(method_grid.get("points", [])):
            pc = _param_count_for_config(_build_cell_config(base_cfg, point, seeds[0]))
            seed_ades = []
            for seed in seeds:
                cell = _cell_dir(sweep_root, method, point_idx, seed)
                # Detect a hidden-input change before trusting this cell's metric.
                _assert_upstream_not_stale(cell)
                seed_ades.append(_read_cell_val_ade(cell / "eval.json"))
            point_results.append(_summarize_point(point, pc, seed_ades))
        output["methods"][method] = _aggregate_method(method, method_grid, point_results, seeds)

    b = _derive_common_budget_B(output["methods"])
    if b is not None:
        output["common_budget_B"] = b
    return output


def main() -> None:
    """Dispatch capacity sweep planning, config emission, aggregation, or serial execution."""
    args = parse_args()
    grid = load_grid(args.grid_from)
    methods = _ALL_SWEPT if args.all_swept else (args.methods or [])

    # --- multi-GPU shell-dispatcher support modes ---------------------------
    # Branch BEFORE the serial training loop so the shell dispatcher can plan
    # cells, emit per-cell configs up front, and aggregate per-cell eval.json
    # files back into the same capacity_sweep.json the serial path produces.
    if args.plan_cells:
        for method in methods:
            if method not in grid:
                continue
            for point_idx, _point in enumerate(grid[method].get("points", [])):
                for seed in args.seeds:
                    print(f"{method}\t{point_idx}\t{seed}")
        return

    if args.emit_configs:
        _emit_cell_configs(Path(args.emit_configs), grid, methods, args.seeds)
        return

    if args.aggregate_cells:
        _write_output(_aggregate_cells(Path(args.aggregate_cells), grid, methods, args.seeds),
                      args.output)
        return

    # --- serial single-process sweep (original behavior) --------------------
    output: dict = {
        "threshold_pct": 2.0,
        "split": "train->val",
        "seeds": args.seeds,
        "methods": {},
    }

    all_plan: list[tuple[str, dict, int]] = []
    for method in methods:
        if method not in grid:
            print(f"[warn] method {method!r} not in grid — skipping")
            continue
        method_grid = grid[method]
        for point in method_grid.get("points", []):
            for seed in args.seeds:
                all_plan.append((method, point, seed))

    if args.dry_run:
        print(f"[dry-run] Total runs planned: {len(all_plan)}")
        # Load base configs and enumerate.
        for method, point, seed in all_plan:
            base_cfg_path = REPO / _METHOD_TO_BASE_CONFIG.get(method, "")
            if not base_cfg_path.exists():
                print(f"  [warn] base config not found: {base_cfg_path}")
                continue
            with base_cfg_path.open() as fh:
                base_cfg = yaml.safe_load(fh)
            _run_one(method, point, seed, base_cfg, args.data_root, dry_run=True)
        return

    # Real sweep.
    for method in methods:
        if method not in grid:
            continue
        method_grid = grid[method]
        points = method_grid.get("points", [])
        base_cfg_path = REPO / _METHOD_TO_BASE_CONFIG.get(method, "")
        if not base_cfg_path.exists():
            print(f"[error] base config not found for {method}: {base_cfg_path}")
            continue

        with base_cfg_path.open() as fh:
            base_cfg = yaml.safe_load(fh)

        # Collect per-point, per-seed results.
        # point_results[i] = {'setting': ..., 'param_count': int, 'val_ade_per_seed': [...]}
        bs, ebs = _resolve_sweep_batch(grid, method)
        point_results: list[dict] = []
        for point in points:
            seed_ades: list[float] = []
            pc: int | None = None
            for seed in args.seeds:
                res = _run_one(method, point, seed, base_cfg, args.data_root, dry_run=False,
                               eval_split=args.eval_split, batch_size=bs, eval_batch_size=ebs)
                if res is not None:
                    seed_ades.append(res["val_ade"])
                    if pc is None:
                        pc = res["param_count"]
            point_results.append(_summarize_point(point, pc, seed_ades))

        output["methods"][method] = _aggregate_method(method, method_grid, point_results, args.seeds)

    b = _derive_common_budget_B(output["methods"])
    if b is not None:
        output["common_budget_B"] = b

    _write_output(output, args.output)


if __name__ == "__main__":
    main()
