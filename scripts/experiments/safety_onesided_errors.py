# TRAC: Recompute min-TTC and PET safety errors with one-sided conflicts penalised.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Recompute min-TTC and PET safety errors with one-sided conflicts penalised.

Implements .claude/plans/safety-recompute.md (round r1). Every tab:proxies row is re-run
through evaluate.run_evaluation with the per-sequence dump on. The clipped per-sequence
metric is then computed from the dumped indicator values, checked against the published
records, and written to artifacts/analysis/safety_onesided_test.json (or the .FAILED.json
name when a check fails).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "scripts" / "experiments"))

import aggregate_stagewise as ag  # noqa: E402
import rerun_batch32_eval as rb  # noqa: E402
from evaluate import run_evaluation  # noqa: E402

from trac.utils import dump_json, load_yaml  # noqa: E402

SPLIT = "test"
N_SEQ = 3214
DT_S = 0.04
H = {"min_ttc": 1.5, "pet": 5.0}  # SSAM defaults, gettman2008ssam (D1, operator ruling r1)
KEYS = ("min_ttc", "pet")
SEEDS = (0, 1, 2)
UNSEEDED = ("prior_only", "minimum_jerk", "kalman")
SEEDED_BASELINES = ("residual_mlp", "transformer_interp", "trajectron_pp_native",
                    "mtrajrec_strict")
STAGE_ROWS = {
    "full_cascade_finetune": ag.ABLATION_STAGES[3],
    "full_cascade_finetune_projected_cold": ag.PROJECTED_COLD_STAGE,
    "full_cascade_finetune_projected_ce_cold": ag.PROJECTED_COLD_CE_STAGE,
}
SEEDED_ROWS = SEEDED_BASELINES + tuple(STAGE_ROWS)
ROW_ORDER = UNSEEDED + SEEDED_ROWS
LABELS = {
    "prior_only": "Prior-only",
    "minimum_jerk": "Minimum-jerk",
    "kalman": "EKF-RTS",
    "residual_mlp": "Residual-MLP",
    "transformer_interp": "Transformer-interp",
    "trajectron_pp_native": "CVAE",
    "mtrajrec_strict": "GRU+Attn",
    "full_cascade_finetune": "TRAC w/o projection",
    "full_cascade_finetune_projected_cold": "TRAC w/o control effort",
    "full_cascade_finetune_projected_ce_cold": "TRAC",
}
PACK = WS / "artifacts/paper_pack_ce/eval"
ROOT = WS / "artifacts/analysis/safety_onesided"
OUT_JSON = WS / "artifacts/analysis/safety_onesided_test.json"
FAILED_JSON = WS / "artifacts/analysis/safety_onesided_test.FAILED.json"
CHECK1_TOL = 1e-3
GT_TOL = 1e-6
QUANTILES = {"p5": 5, "p10": 10, "p25": 25, "p50": 50, "p75": 75, "p90": 90,
             "p95": 95, "p99": 99}
METRIC_DEFINITION = (
    "Per sequence, error = |min(r, H) - min(g, H)| with no conflict (+inf) mapped to H. "
    "Both values at or above H, including both without conflict, give 0. "
    "One-sided with finite value x < H gives H - x.")


# ---------------------------------------------------------------- paths and inputs

def stem_of(name: str, seed: int | None) -> str:
    """Build the evaluation filename stem for a method and optional seed.

    Args:
        name: Row or method identifier.
        seed: Seed index, or ``None`` for unseeded deterministic methods.

    Returns:
        Filename stem string without ``.json`` extension.
    """
    return f"{name}_test" if seed is None else f"{name}_seed_{seed}_test"


def seed_key(seed: int | None) -> str:
    """Convert an optional seed index into its dictionary key string.

    Args:
        seed: Seed index, or ``None`` for unseeded methods.

    Returns:
        ``"none"`` when ``seed`` is ``None``, otherwise ``str(seed)``.
    """
    return "none" if seed is None else str(seed)


def pack_record_path(name: str, seed: int | None) -> Path:
    """Return the published paper-pack evaluation JSON path for a row and seed.

    Args:
        name: Row or method identifier.
        seed: Seed index, or ``None`` for unseeded methods.

    Returns:
        Path inside ``PACK`` to the published evaluation JSON.
    """
    return PACK / f"{stem_of(name, seed)}.json"


def load_json(path: str | Path) -> dict[str, Any]:
    """Read and parse a JSON file from disk.

    Args:
        path: Filesystem path to the JSON file.

    Returns:
        Parsed JSON object as a dictionary.
    """
    return json.loads(Path(path).read_text())


def to_arr(col: Sequence[float | None]) -> np.ndarray:
    """Convert a JSON safety indicator column to a float64 array where ``None`` maps to ``+inf``.

    Args:
        col: Sequence of numeric indicator values or ``None`` (meaning no conflict).

    Returns:
        1D ``float64`` numpy array with ``np.inf`` for ``None`` entries.
    """
    return np.array([np.inf if v is None else float(v) for v in col], dtype=np.float64)


def to_json_list(arr: np.ndarray) -> list[float | None]:
    """Convert a float array to a JSON-serialisable list where non-finite values map to ``None``.

    Args:
        arr: 1D array of safety indicator values.

    Returns:
        List of finite Python floats and ``None`` for non-finite entries.
    """
    return [None if not np.isfinite(v) else float(v) for v in arr]


def _resolve(p: str | Path) -> Path:
    """Resolve a path relative to the workspace root ``WS`` if it is not already absolute.

    Args:
        p: Absolute or workspace-relative path.

    Returns:
        Canonical resolved ``Path``.
    """
    q = Path(p)
    return (q if q.is_absolute() else WS / q).resolve()


def check_checkpoint(name: str, seed: int | None, fresh_ckpt: str | None) -> None:
    """Verify a seeded row loaded the exact checkpoint recorded in its published pack JSON.

    Args:
        name: Row or method identifier.
        seed: Seed index, or ``None`` for unseeded rows (no-op).
        fresh_ckpt: Checkpoint path recorded by the fresh evaluation run.
    """
    if seed is None:
        return
    pub = (load_json(pack_record_path(name, seed)).get("notes") or {}).get("checkpoint_path")
    if fresh_ckpt is None or pub is None or _resolve(fresh_ckpt) != _resolve(pub):
        raise SystemExit(
            f"[checkpoint guard] {stem_of(name, seed)}: fresh record names {fresh_ckpt!r}, "
            f"published record names {pub!r}. Stop and escalate.")


# ---------------------------------------------------------------- metric (D5)

def categories(r: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Classify each sequence into conflict-presence categories between prediction and GT.

    Category codes (disclosure only): ``0`` both_inf, ``1`` both_finite,
    ``2`` recon_only, ``3`` gt_only.

    Args:
        r: Reconstructed per-sequence indicator array (``+inf`` = no conflict).
        g: Ground-truth per-sequence indicator array (``+inf`` = no conflict).

    Returns:
        Integer category code array of the same shape as ``r`` and ``g``.
    """
    fr, fg = np.isfinite(r), np.isfinite(g)
    return np.where(~fr & ~fg, 0, np.where(fr & fg, 1, np.where(fr, 2, 3)))


def clipped_errors(r: np.ndarray, g: np.ndarray, h: float) -> np.ndarray:
    """Compute clipped per-sequence safety errors ``|min(r, h) - min(g, h)|``.

    Since ``np.minimum(inf, h) == h``, no-conflict (``+inf``) entries map directly to ``h``.

    Args:
        r: Reconstructed per-sequence indicator array.
        g: Ground-truth per-sequence indicator array.
        h: Horizon threshold ``H`` in seconds.

    Returns:
        1D array of non-negative clipped per-sequence absolute errors.
    """
    return np.abs(np.minimum(r, h) - np.minimum(g, h))


def unclipped_reference_errors(
    r: np.ndarray,
    g: np.ndarray,
    h: float,
    cat: np.ndarray,
) -> np.ndarray:
    """Compute pre-r1 unclipped reference errors for diagnostic comparison only.

    Uses 0 for ``both_inf``, raw ``|r - g|`` for ``both_finite``, and ``max(h - x, 0)`` for
    one-sided conflicts.

    Args:
        r: Reconstructed per-sequence indicator array.
        g: Ground-truth per-sequence indicator array.
        h: Horizon threshold ``H`` in seconds.
        cat: Category code array returned by ``categories``.

    Returns:
        1D array of pre-r1 reference errors.
    """
    err = np.zeros_like(r)
    err[cat == 1] = np.abs(r[cat == 1] - g[cat == 1])
    err[cat == 2] = np.maximum(h - r[cat == 2], 0.0)
    err[cat == 3] = np.maximum(h - g[cat == 3], 0.0)
    return err


def row_stats(r: np.ndarray, g: np.ndarray, h: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute clipped per-sequence errors and full diagnostic breakdown for one indicator.

    Args:
        r: Reconstructed per-sequence indicator array.
        g: Ground-truth per-sequence indicator array.
        h: Horizon threshold ``H`` in seconds.

    Returns:
        Tuple ``(errors, stats_dict)`` with the per-sequence error array and summary metrics.
    """
    cat = categories(r, g)
    err = clipped_errors(r, g, h)
    ref = unclipped_reference_errors(r, g, h, cat)
    one = (cat == 2) | (cat == 3)
    x = np.where(cat == 2, r, g)
    tot = float(err.sum())
    stats = {
        "mean": float(err.mean()),
        "median": float(np.median(err)),
        "counts": {"both_inf": int((cat == 0).sum()),
                   "both_finite": int((cat == 1).sum()),
                   "recon_only": int((cat == 2).sum()),
                   "gt_only": int((cat == 3).sum())},
        "n_nonzero_error": int((err > 0).sum()),
        "n_any_below_H": int((np.minimum(r, g) < h).sum()),
        "one_sided_error_share": float(err[one].sum() / tot) if tot > 0 else 0.0,
        "mean_contribution_both_finite": float(err[cat == 1].sum() / err.size),
        "mean_contribution_one_sided": float(err[one].sum() / err.size),
        "n_one_sided_at_or_above_H": int((one & (x >= h)).sum()),
        "old_rule_abs_mean": float(np.abs(r[cat == 1] - g[cat == 1]).sum()
                                   / int((cat <= 1).sum())),
        "unclipped_reference": {
            "mean": float(ref.mean()), "median": float(np.median(ref)),
            "note": "pre-r1 rule, reference only, not for the paper"},
    }
    return err, stats


def self_test() -> None:
    """Verify ``categories`` and ``row_stats`` on a hand-crafted test vector for both ``H`` values."""
    r = np.array([np.inf, 1, np.inf, 2, 7, 0, 6.6, 3, 8], dtype=np.float64)
    g = np.array([np.inf, 3, 0.5, np.inf, np.inf, 0, 5.8, 9, 1], dtype=np.float64)
    if not np.array_equal(categories(r, g), np.array([0, 1, 3, 2, 2, 1, 1, 1, 1])):
        raise SystemExit("[self-test] categories differ from the hand case")
    cases = {
        5.0: ([0, 2, 4.5, 3, 0, 0, 0, 2, 4], 5, 6, 1),
        1.5: ([0, 0.5, 1.0, 0, 0, 0, 0, 0, 0.5], 3, 4, 2),
    }
    for h, (exp_err, n_nz, n_below, n_os) in cases.items():
        err, st = row_stats(r, g, h)
        if not np.allclose(err, np.array(exp_err, dtype=np.float64), atol=1e-12, rtol=0):
            raise SystemExit(f"[self-test] H={h}: errors {err.tolist()} != {exp_err}")
        got = (st["n_nonzero_error"], st["n_any_below_H"], st["n_one_sided_at_or_above_H"])
        if got != (n_nz, n_below, n_os):
            raise SystemExit(f"[self-test] H={h}: counts {got} != {(n_nz, n_below, n_os)}")
    print("[self-test] pass for H = 5.0 and H = 1.5", flush=True)


# ---------------------------------------------------------------- evaluation

def build_config(name: str, seed: int | None) -> dict[str, Any]:
    """Build the evaluation config matching ``rerun_batch32_eval.py`` for a row and seed.

    Args:
        name: Row or method identifier.
        seed: Seed index, or ``None`` for unseeded baselines.

    Returns:
        Evaluation configuration dictionary ready for ``evaluate.run_evaluation``.
    """
    if name in STAGE_ROWS:
        spec = STAGE_ROWS[name]
        if spec.key != name:
            raise SystemExit(f"stage key {spec.key} != row {name}")
        seed_dir = WS / "artifacts/train" / spec.train_dir / f"seed_{seed}"
        cfg = ag.build_seed_eval_config(seed_dir, spec, SPLIT)
        cfg["eval_batch_size"] = rb.EVAL_BATCH
        return cfg
    config_path = WS / "configs/experiments" / f"{name}.yaml"
    cfg = load_yaml(config_path)
    cfg["_config_path"] = str(config_path)
    cfg["eval_batch_size"] = rb.EVAL_BATCH
    if seed is not None:
        suffix = "_satbudget" if name in rb.PARAMETRIC else ""
        if name in rb.PARAMETRIC:
            cfg["use_saturation_budget"] = True
        cfg["checkpoint_path"] = str(WS / "artifacts/train" / f"{name}{suffix}"
                                     / f"seed_{seed}" / "checkpoint.pt")
    return cfg


def run_one(name: str, seed: int | None, smoke: bool, force: bool) -> None:
    """Run ``evaluate.run_evaluation`` with per-sequence dumping for one row and seed.

    Args:
        name: Row or method identifier.
        seed: Seed index, or ``None`` for unseeded rows.
        smoke: Whether to run in 2-batch smoke mode under ``ROOT/smoke``.
        force: Whether to overwrite an existing per-sequence output file.
    """
    stem = stem_of(name, seed)
    base = ROOT / "smoke" if smoke else ROOT
    rec_path = base / "records" / f"{stem}.json"
    ps_path = base / "per_sequence" / f"{stem}.json"
    if ps_path.exists() and not force:
        print(f"[skip] {stem}: per-sequence file exists", flush=True)
        return
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    ps_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = build_config(name, seed)
    t0 = time.time()
    record = rb._require_real(
        run_evaluation(cfg, output_path=rec_path, split=SPLIT, dataset_root=rb.DATA_ROOT,
                       smoke=smoke, per_sequence_path=ps_path), stem)
    dt = time.time() - t0
    payload = record.to_dict()
    if payload.get("split") != SPLIT:
        raise SystemExit(f"{stem}: record split {payload.get('split')!r}")
    check_checkpoint(name, seed, (payload.get("notes") or {}).get("checkpoint_path"))
    timings_path = base / "timings.json"
    timings = load_json(timings_path) if timings_path.exists() else {}
    timings[stem] = dt
    dump_json(timings_path, timings)
    print(f"[run] {stem}: {dt:.1f} s", flush=True)


# ---------------------------------------------------------------- assembly

def spread(vals: Sequence[float]) -> dict[str, Any]:
    """Compute across-seed mean, sample standard deviation (ddof=1), and per-seed list.

    Args:
        vals: Sequence of scalar metric values across seeds.

    Returns:
        Dictionary with keys ``mean``, ``sd``, and ``per_seed``.
    """
    vals = [float(v) for v in vals]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
            "per_seed": vals}


def quantiles(x: np.ndarray) -> dict[str, float]:
    """Compute configured percentiles plus maximum over a 1D numeric array.

    Args:
        x: 1D numpy array of finite values.

    Returns:
        Dictionary mapping quantile labels (``p5``..``p99`` and ``max``) to floats.
    """
    out = {lab: float(np.percentile(x, q)) for lab, q in QUANTILES.items()}
    out["max"] = float(x.max())
    return out


def _git(args: Sequence[str]) -> str | None:
    """Run a read-only git subcommand in ``WS`` and return stdout, or ``None`` on failure.

    Args:
        args: Sequence of git CLI arguments (excluding the leading ``"git"``).

    Returns:
        Captured standard output string, or ``None`` if invocation fails.
    """
    try:
        return subprocess.run(["git", *args], cwd=WS, capture_output=True, text=True,
                              timeout=30).stdout
    except Exception:
        return None


def assemble() -> tuple[dict[str, Any], list[str]]:
    """Assemble clipped safety statistics across all rows and run consistency checks 1 and 2.

    Returns:
        Tuple ``(payload, failures)`` containing the full serialisable report dictionary
        and a list of check failure messages (empty when all checks pass).
    """
    timings = load_json(ROOT / "timings.json") if (ROOT / "timings.json").exists() else {}
    rows: dict[str, Any] = {}
    check1: list[dict] = []
    failures: list[str] = []
    ref = None  # GT columns of the first stem, the reference for check (2)
    gt_max_diff = {k: 0.0 for k in KEYS}
    gt_null_equal = True
    gt_scene_equal = True

    for name in ROW_ORDER:
        seeded = name in SEEDED_ROWS
        seeds = SEEDS if seeded else (None,)
        row: dict[str, Any] = {"label": LABELS[name], "seeded": seeded, "seeds": {},
                               "across_seeds": None}
        for seed in seeds:
            stem = stem_of(name, seed)
            ps_path = ROOT / "per_sequence" / f"{stem}.json"
            rec_path = ROOT / "records" / f"{stem}.json"
            if not ps_path.exists() or not rec_path.exists():
                raise SystemExit(f"missing {ps_path} or {rec_path}; run the evaluation first")
            ps = load_json(ps_path)
            if ps.get("n_sequences") != N_SEQ:
                raise SystemExit(f"{stem}: n_sequences {ps.get('n_sequences')} != {N_SEQ}")
            cols = ps["columns"]
            fresh = load_json(rec_path)
            check_checkpoint(name, seed, (fresh.get("notes") or {}).get("checkpoint_path"))
            pack = load_json(pack_record_path(name, seed))
            pack_abs = pack["proxy_metrics"]["safety"]["error"]["abs_aggregate"]
            fresh_abs = fresh["proxy_metrics"]["safety"]["error"]["abs_aggregate"]

            if ref is None:
                ref = {"stem": stem, "scene": cols["scene_id"], "steps": cols["steps"],
                       "gt": {k: to_arr(cols[f"safety_gt_{k}"]) for k in KEYS}}
            # Check (2) for every row and seed against the reference stem.
            if cols["scene_id"] != ref["scene"]:
                gt_scene_equal = False
                failures.append(f"check2: scene_id of {stem} differs from {ref['stem']}")
            for k in KEYS:
                gtk = to_arr(cols[f"safety_gt_{k}"])
                if gtk.shape != ref["gt"][k].shape:
                    gt_null_equal = False
                    failures.append(f"check2: {k} length of {stem} differs from {ref['stem']}")
                    continue
                if not np.array_equal(np.isfinite(gtk), np.isfinite(ref["gt"][k])):
                    gt_null_equal = False
                    failures.append(f"check2: {k} null pattern of {stem} differs from {ref['stem']}")
                    continue
                m = np.isfinite(gtk)
                if m.any():
                    gt_max_diff[k] = max(gt_max_diff[k],
                                         float(np.max(np.abs(gtk[m] - ref["gt"][k][m]))))

            recon, err_out, stats_out = {}, {}, {}
            for k in KEYS:
                r = to_arr(cols[f"safety_{k}"])
                g = to_arr(cols[f"safety_gt_{k}"])
                if r.shape[0] != N_SEQ or g.shape[0] != N_SEQ:
                    raise SystemExit(f"{stem} {k}: column length {r.shape[0]} != {N_SEQ}")
                err, st = row_stats(r, g, H[k])
                recon[k] = to_json_list(r)
                err_out[k] = [float(v) for v in err]
                stats_out[k] = st
                pack_v = float(pack_abs[k])
                old = float(st["old_rule_abs_mean"])
                diff = abs(old - pack_v)
                ok = diff <= CHECK1_TOL
                check1.append({"row": name, "seed": seed_key(seed), "k": k, "old_rule": old,
                               "pack": pack_v, "fresh_record": float(fresh_abs[k]),
                               "abs_diff": diff, "pass": bool(ok)})
                if not ok:
                    failures.append(f"check1 {name} seed={seed_key(seed)} {k}: old_rule "
                                    f"{old:.8f} vs pack {pack_v:.8f}, abs diff {diff:.3e}")
            row["seeds"][seed_key(seed)] = {"recon": recon, "error": err_out,
                                            "stats": stats_out}

        if seeded:
            row["across_seeds"] = {
                k: {m: spread([row["seeds"][str(s)]["stats"][k][m] for s in SEEDS])
                    for m in ("mean", "median", "one_sided_error_share")}
                for k in KEYS}
        rows[name] = row

    gt_arr = ref["gt"]
    fin = {k: gt_arr[k][np.isfinite(gt_arr[k])] for k in KEYS}
    gt = {
        "scene_id": ref["scene"],
        "min_ttc": to_json_list(gt_arr["min_ttc"]),
        "pet": to_json_list(gt_arr["pet"]),
        "n_finite": {k: int(fin[k].size) for k in KEYS},
        "finite_mean": {k: float(fin[k].mean()) for k in KEYS},
        "finite_quantiles": {k: quantiles(fin[k]) for k in KEYS},
        "n_finite_above_H": {k: int((fin[k] >= H[k]).sum()) for k in KEYS},
        "n_finite_below_H": {k: int((fin[k] < H[k]).sum()) for k in KEYS},
        "share_finite_below_H": {k: float((fin[k] < H[k]).sum() / fin[k].size) for k in KEYS},
    }
    steps = np.array(ref["steps"], dtype=np.float64)
    sequence_steps = {
        "dt_s_assumed": DT_S,
        "quantiles_steps": quantiles(steps),
        "share_shorter_than_H": {k: float(np.mean((steps - 1) * DT_S < H[k])) for k in KEYS},
    }
    check2 = {
        "pass": bool(gt_null_equal and gt_scene_equal
                     and all(gt_max_diff[k] <= GT_TOL for k in KEYS)),
        "max_abs_diff": {k: float(gt_max_diff[k]) for k in KEYS},
        "null_pattern_equal": bool(gt_null_equal),
        "scene_id_equal": bool(gt_scene_equal),
        "gt_finite_mean": gt["finite_mean"],
    }
    for k in KEYS:
        if gt_max_diff[k] > GT_TOL:
            failures.append(f"check2: {k} max abs diff {gt_max_diff[k]:.3e} > {GT_TOL}")

    commit = (_git(["rev-parse", "HEAD"]) or "").strip()
    dirty = [ln[3:] for ln in (_git(["status", "--porcelain"]) or "").splitlines()]
    runtime = None
    if all(stem_of(n, s) in timings for n in ROW_ORDER
           for s in (SEEDS if n in SEEDED_ROWS else (None,))):
        runtime = float(sum(timings[stem_of(n, s)] for n in ROW_ORDER
                            for s in (SEEDS if n in SEEDED_ROWS else (None,))))
    out = {
        "metric": {
            "definition": METRIC_DEFINITION,
            "H_s": dict(H),
            "H_source_citekey": "gettman2008ssam",
            "H_note": "SSAM default conflict thresholds (maximum TTC 1.5 s, maximum PET 5.0 s), adopted directly.",
            "null_means": "+inf, no conflict",
        },
        "gt": gt,
        "sequence_steps": sequence_steps,
        "rows": rows,
        "checks": {"check1_old_rule_vs_pack": check1, "check2_gt_identical": check2},
        "generated_by": {
            "script": Path(__file__).resolve().relative_to(WS).as_posix(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "commit": commit,
            "working_tree_dirty_paths": dirty,
            "command": " ".join(sys.argv),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "lot_projection_workers": os.environ.get("LOT_PROJECTION_WORKERS"),
            "runtime_sec_total": runtime,
        },
    }
    return out, failures


def print_table(out: dict[str, Any]) -> None:
    """Print the assembled clipped-metric safety summary table and check diagnostics.

    Args:
        out: Assembled report dictionary returned by ``assemble``.
    """
    print("\n=== assembly table (clipped metric, D5) ===", flush=True)
    for name in ROW_ORDER:
        row = out["rows"][name]
        for k in KEYS:
            if row["seeded"]:
                a = row["across_seeds"][k]
                m = f"{a['mean']['mean']:.6f} +/- {a['mean']['sd']:.6f}"
                md = f"{a['median']['mean']:.6f} +/- {a['median']['sd']:.6f}"
                sh = f"{a['one_sided_error_share']['mean']:.4f} +/- {a['one_sided_error_share']['sd']:.4f}"
                s0 = row["seeds"]["0"]["stats"][k]
            else:
                s = row["seeds"]["none"]["stats"][k]
                m, md = f"{s['mean']:.6f}", f"{s['median']:.6f}"
                sh = f"{s['one_sided_error_share']:.4f}"
                s0 = s
            c = s0["counts"]
            print(f"{row['label']:<26} {k:<8} mean {m} | median {md} | one-sided share {sh} | "
                  f"seed0 counts bi={c['both_inf']} bf={c['both_finite']} ro={c['recon_only']} "
                  f"go={c['gt_only']} | nonzero {s0['n_nonzero_error']} any<H "
                  f"{s0['n_any_below_H']} | one-sided>=H {s0['n_one_sided_at_or_above_H']}",
                  flush=True)
        for k in KEYS:
            if row["seeded"]:
                ref_vals = [row["seeds"][str(s)]["stats"][k]["unclipped_reference"] for s in SEEDS]
            else:
                ref_vals = [row["seeds"]["none"]["stats"][k]["unclipped_reference"]]
            print(f"reference only: {row['label']:<26} {k:<8} mean per-seed "
                  f"{[round(v['mean'], 6) for v in ref_vals]} median per-seed "
                  f"{[round(v['median'], 6) for v in ref_vals]}", flush=True)
    print(f"GT finite means: {out['gt']['finite_mean']}  "
          f"n_finite {out['gt']['n_finite']}", flush=True)
    print(f"GT finite below H: n {out['gt']['n_finite_below_H']} share "
          f"{out['gt']['share_finite_below_H']}", flush=True)
    c1 = out["checks"]["check1_old_rule_vs_pack"]
    print(f"check1: {sum(i['pass'] for i in c1)}/{len(c1)} pass, max abs diff "
          f"{max(i['abs_diff'] for i in c1):.3e}", flush=True)
    print(f"check2: pass={out['checks']['check2_gt_identical']['pass']} max abs diff "
          f"{out['checks']['check2_gt_identical']['max_abs_diff']}", flush=True)
    print(f"runtime_sec_total: {out['generated_by']['runtime_sec_total']}", flush=True)


def main() -> None:
    """Parse CLI arguments, run self-tests, evaluate missing rows, and assemble safety errors."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", nargs="*", default=None, help=f"subset of {ROW_ORDER}")
    p.add_argument("--force", action="store_true", help="re-run rows with existing output")
    p.add_argument("--smoke", action="store_true",
                   help="at most 2 batches per run, seed 0 only, outputs under smoke/, no assembly")
    p.add_argument("--assemble-only", action="store_true", dest="assemble_only",
                   help="run no evaluation, assemble from existing per-sequence files")
    args = p.parse_args()
    rows = args.rows or list(ROW_ORDER)
    unknown = [r for r in rows if r not in ROW_ORDER]
    if unknown:
        raise SystemExit(f"unknown rows {unknown}; known: {ROW_ORDER}")

    self_test()
    if not args.assemble_only:
        for name in ROW_ORDER:
            if name not in rows:
                continue
            if name in UNSEEDED:
                run_one(name, None, args.smoke, args.force)
            else:
                for s in ((0,) if args.smoke else SEEDS):
                    run_one(name, s, args.smoke, args.force)
    if args.smoke:
        print("[smoke] done, assembly skipped", flush=True)
        return

    out, failures = assemble()
    print_table(out)
    if failures:
        dump_json(FAILED_JSON, out)
        for f in failures:
            print(f"[FAIL] {f}", flush=True)
        print(f"wrote {FAILED_JSON}", flush=True)
        raise SystemExit(1)
    dump_json(OUT_JSON, out)
    print(f"wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
