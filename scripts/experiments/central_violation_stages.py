# TRAC: Central-difference bound-violation stats for the stagewise rows (Module 1, Modules 1-2,.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Central-difference bound-violation stats for the stagewise rows (Module 1, Modules 1-2,
Modules 1-3), test split. Same metric as central_violation_stats.py, imported, not copied.
Stage models built exactly as aggregate_stagewise.evaluate_stage builds them.
Anchor: full_cascade_finetune seed 0 must reproduce the stored central total.

Usage:
    python scripts/experiments/central_violation_stages.py                    # full run
    python scripts/experiments/central_violation_stages.py --limit-batches 2   # smoke
    python scripts/experiments/central_violation_stages.py --assemble-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import central_violation_stats as cvs  # noqa: E402
import per_step_control_quantiles as q  # noqa: E402
import aggregate_stagewise as ag  # noqa: E402
import evaluate as ev  # noqa: E402

SPLIT = "test"
SEEDS = (0, 1, 2)
OUT_JSON = WS / "artifacts/analysis/central_violation_stages_test.json"
ROWROOT = WS / "artifacts/analysis/central_violation_stages"
REF_JSON = WS / "artifacts/analysis/central_violation/central_violation_stats_test.json"
ANCHOR_KEY = "full_cascade_finetune|seed0"
ANCHOR_REL_TOL = 1e-4
ADE_ABS_TOL = 1e-3
TOL_KEYS = ("0", "0.001", "0.01")
REF_ROWS = (
    ("full_cascade_finetune", "TRAC w/o projection"),
    ("full_cascade_finetune_projected_ce_cold", "TRAC"),
)


def stage_specs() -> list[Any]:
    """Return the three stagewise ablation specifications (Module 1, Modules 1-2, Modules 1-3).

    Returns:
        List of three stage specification objects from ``aggregate_stagewise.ABLATION_STAGES``.
    """
    specs = list(ag.ABLATION_STAGES[0:3])
    assert [s.key for s in specs] == ["module1_stage1", "module12_stage2_geometric",
                                      "module123_stage3"], [s.key for s in specs]
    return specs


def anchor_spec() -> Any:
    """Return the ``full_cascade_finetune`` anchor stage specification.

    Returns:
        Stage specification object for ``full_cascade_finetune``.
    """
    s = ag.ABLATION_STAGES[3]
    assert s.key == "full_cascade_finetune", s.key
    return s


def build_stage_model(stage: Any, seed: int, dev: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build and load a trained stagewise model checkpoint onto the target device.

    Args:
        stage: Stage specification object defining ``train_dir`` and eval configuration.
        seed: Random seed index identifying the trained checkpoint directory.
        dev: PyTorch device on which to place the model for evaluation.

    Returns:
        Tuple ``(model, cfg)`` with the eval-mode model on ``dev`` and its evaluation config.
    """
    seed_dir = WS / "artifacts/train" / stage.train_dir / f"seed_{seed}"
    ckpt = seed_dir / "checkpoint.pt"
    if not ag._is_trained_ckpt(ckpt):
        raise SystemExit(f"untrained or missing {ckpt}")
    cfg = ag.build_seed_eval_config(seed_dir, stage, SPLIT)
    model = ev._build_model(cfg)
    ev._load_checkpoint(model, cfg, dev)
    return q._to_eval(model, dev), cfg


def within_pct(rec: dict[str, Any], t: str) -> float:
    """Compute the pooled percentage of acceleration and yaw-rate steps within bounds.

    Args:
        rec: Per-seed row result dictionary containing an ``exceedance`` entry.
        t: Relative tolerance key string (e.g. ``"0"``, ``"0.001"``, ``"0.01"``).

    Returns:
        Percentage in ``[0, 100]`` of pooled acceleration and yaw steps not exceeding bounds.
    """
    ex = rec["exceedance"]
    a, w = ex["accel_mps2"], ex["yaw_rate_radps"]
    n = a["n_steps"] + w["n_steps"]
    e = a["by_tolerance"][t]["n_exceeding"] + w["by_tolerance"][t]["n_exceeding"]
    return 100.0 * (1.0 - e / n)


def spread(vals: Sequence[float]) -> dict[str, Any]:
    """Summarise across-seed values with mean, sample SD, population SD, and per-seed list.

    Args:
        vals: Sequence of scalar metric values across seeds.

    Returns:
        Dictionary with keys ``mean``, ``sd`` (ddof=1), ``sd_ddof0``, and ``per_seed``.
    """
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
            "sd_ddof0": float(np.std(vals, ddof=0)), "per_seed": [float(v) for v in vals]}


def across(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate violation penalty, within-bounds percentages, and step counts across seeds.

    Args:
        recs: Sequence of per-seed result payload dictionaries for a single stage.

    Returns:
        Dictionary of across-seed summary statistics for penalty, within-bounds rates,
        step counts, and optional ADE checks.
    """
    return {
        "violation_penalty": {
            "total": spread([r["violation_penalty"]["total"] for r in recs]),
            "by_channel": {c: spread([r["violation_penalty"]["by_channel"][c] for r in recs])
                           for c in ("speed", "accel", "omega")}},
        "within_bounds_pct": {t: spread([within_pct(r, t) for r in recs]) for t in TOL_KEYS},
        "n_included_steps": spread([r["n_included_steps"] for r in recs]),
        "ade_xy_check": (spread([r["ade_xy_check"] for r in recs])
                         if "ade_xy_check" in recs[0] else None),
    }


def run_row(
    stage: Any,
    seed: int,
    loader: Any,
    dev: torch.device,
    rowdir: Path,
    limit: int | None,
) -> None:
    """Evaluate central-difference bound violations for one stage and seed and save its JSON.

    Args:
        stage: Stage specification object.
        seed: Seed index to evaluate.
        loader: Test-split DataLoader yielding batched ego/context dictionaries.
        dev: PyTorch device for inference.
        rowdir: Directory where the per-row JSON file will be written.
        limit: Optional maximum number of batches to process (smoke mode), or ``None``.
    """
    key = f"{stage.key}|seed{seed}"
    t0 = time.time()
    model, cfg = build_stage_model(stage, seed, dev)
    assert cfg["model_name"] == stage.key and not stage.projected, (cfg["model_name"], stage)
    acc = cvs.Acc()
    ade_sum, ade_n = 0.0, 0
    with torch.no_grad():
        for bi, b in enumerate(loader):
            if limit is not None and bi >= limit:
                break
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            mask = b["ego_mask"]
            dt = float(b["dt"].mean().item())
            pred = ev._forward_batch(model, b, cfg["model_name"])
            terms, trim, a_i, w_i, n_amb = cvs.batch_stats(pred, mask, dt)
            acc.add(terms, trim, a_i, w_i, n_amb, int(mask.shape[0]))
            d = ev._displacement_metrics(pred, b["ego_positions_xy"], mask)
            ade_sum += float(d["per_sample_ade_xy"].sum())
            ade_n += int(d["per_sample_ade_xy"].numel())
            if bi % 25 == 0:
                print(f"    batch {bi}", flush=True)
    ade = ade_sum / max(ade_n, 1)
    ref_ade = json.loads((WS / f"artifacts/eval/{stage.key}_seed_{seed}_test.json")
                         .read_text())["metrics"]["ade_xy"]
    diff = abs(ade - ref_ade)
    print(f"  [{key}] ade_xy_check {ade:.6f} eval_record {ref_ade:.6f} diff {diff:.2e}",
          flush=True)
    if limit is None and diff > ADE_ABS_TOL:
        raise SystemExit(f"ADE guard FAILED for {key}: check {ade} vs record {ref_ade}")
    meta = {"method": stage.key, "label": stage.label, "seed": seed,
            "checkpoint": cfg["checkpoint_path"], "ade_xy_check": ade,
            "ade_xy_eval_record": ref_ade, "ade_abs_diff": diff,
            "runtime_sec": None}
    meta["runtime_sec"] = time.time() - t0
    payload = acc.result(key, meta)
    payload["within_bounds_pct"] = {t: within_pct(payload, t) for t in TOL_KEYS}
    rowdir.mkdir(parents=True, exist_ok=True)
    (rowdir / f"{key}.json").write_text(json.dumps(payload, indent=2))
    print(f"  -> {key} penalty {payload['violation_penalty']['total']:.5f} "
          f"within@0.1% {payload['within_bounds_pct']['0.001']:.3f}% "
          f"runtime {meta['runtime_sec']:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()


def assemble(t_start: float | None, rowroot: Path, smoke_unused: bool = False) -> None:
    """Assemble per-seed stage violation rows, verify the anchor check, and write the summary JSON.

    Args:
        t_start: Wall-clock start time from ``time.time()`` for runtime logging, or ``None``.
        rowroot: Directory containing per-row JSON files to assemble.
        smoke_unused: Unused compatibility flag retained for caller signature parity.
    """
    ref = json.loads(REF_JSON.read_text())
    bounds = ref["bounds"]
    assert bounds["a_max_mps2"] == cvs.A_BOUND, bounds
    assert bounds["omega_max_radps"] == cvs.W_BOUND, bounds
    assert bounds["v_min_mps"] == cvs.V_MIN, bounds
    assert bounds["v_max_mps"] == cvs.V_MAX, bounds

    conventions = dict(ref["conventions"])
    conventions["across_seed_sd"] = (
        "sample sd, ddof=1, matching the published tables. sd_ddof0 is the population sd. "
        "NOTE central_violation_stats_test.json stores sd as ddof=0.")
    conventions["within_bounds_pct"] = (
        "100 * (1 - (n_exceeding_accel + n_exceeding_yaw) / (n_steps_accel + n_steps_yaw)) "
        "at the given relative tolerance, pooling the acceleration and yaw-rate samples "
        "per seed, then spread across seeds.")
    conventions["stage_models"] = (
        "built as aggregate_stagewise.evaluate_stage builds them: "
        "build_seed_eval_config(seed_dir, stage, 'test'), evaluate._build_model, "
        "evaluate._load_checkpoint. Final positions are evaluate._forward_batch(model, "
        "batch, stage.key). No projection.")

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=WS).stdout.strip() or "unknown"
    porcelain = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, cwd=WS).stdout
    dirty_paths = sorted(line[3:] for line in porcelain.splitlines() if line[3:].strip())
    generated_by = {
        "script": "scripts/experiments/central_violation_stages.py",
        "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "commit": sha,
        "working_tree": "dirty" if dirty_paths else "clean",
        "working_tree_dirty_paths": dirty_paths,
        "command": " ".join(sys.argv),
        "runtime_sec_total_this_invocation": (time.time() - t_start) if t_start else None,
    }

    rows, missing = {}, []
    for stage in stage_specs():
        recs, ok = [], True
        for seed in SEEDS:
            p = rowroot / f"{stage.key}|seed{seed}.json"
            if not p.exists():
                missing.append(f"{stage.key}|seed{seed}")
                ok = False
                continue
            recs.append(json.loads(p.read_text()))
        if not ok:
            continue
        rows[stage.key] = {
            "seeded": True, "label": stage.label, "train_dir": stage.train_dir,
            "per_seed": {str(s): r for s, r in zip(SEEDS, recs)},
            "single": None, "across_seeds": across(recs)}

    anchor_row = None
    ap = rowroot / f"{ANCHOR_KEY.replace('|', '|')}.json"
    if ap.exists():
        anchor_row = json.loads(ap.read_text())
    else:
        missing.append(ANCHOR_KEY)
    stored = ref["rows"]["full_cascade_finetune"]["per_seed"]["0"]
    if anchor_row is not None:
        r_tot = anchor_row["violation_penalty"]["total"]
        s_tot = stored["violation_penalty"]["total"]
        rel = abs(r_tot - s_tot) / abs(s_tot)
        anchor = {"row": ANCHOR_KEY,
                  "recomputed_total": r_tot, "stored_total": s_tot, "rel_diff": rel,
                  "recomputed_within_bounds_pct_0.001": anchor_row["within_bounds_pct"]["0.001"],
                  "stored_within_bounds_pct_0.001": within_pct(stored, "0.001"),
                  "ade_xy_check": anchor_row["ade_xy_check"],
                  "ade_xy_eval_record": anchor_row["ade_xy_eval_record"],
                  "rel_tol": ANCHOR_REL_TOL, "pass": bool(rel <= ANCHOR_REL_TOL)}
    else:
        anchor = {"row": ANCHOR_KEY, "pass": False, "note": "anchor row missing"}

    reference_rows = {}
    for key, label in REF_ROWS:
        per = ref["rows"][key]["per_seed"]
        recs = [per[str(s)] for s in SEEDS]
        reference_rows[key] = {
            "label": label,
            "source": "central_violation_stats_test.json, stored per-seed values, "
                      "not recomputed",
            "across_seeds": across(recs)}

    payload = {"schema": "central_violation_stages/1.0.0", "split": SPLIT,
               "generated_by": generated_by, "supersedes": ref["supersedes"],
               "bounds": bounds, "conventions": conventions, "anchor": anchor,
               "rows": rows, "reference_rows": reference_rows}
    if missing:
        payload["missing_rows"] = missing
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    print("\nSUMMARY (central violation_penalty.total; within-bounds % at tol 0.001)")
    for key, label in [(s.key, s.label) for s in stage_specs()] + list(REF_ROWS):
        if key in rows:
            ac = rows[key]["across_seeds"]
        elif key in reference_rows:
            ac = reference_rows[key]["across_seeds"]
        else:
            print(f"  {key}: MISSING")
            continue
        tot = ac["violation_penalty"]["total"]
        w = ac["within_bounds_pct"]["0.001"]
        per = " ".join(f"{v:.4f}" for v in tot["per_seed"])
        ade = ""
        if ac["ade_xy_check"] is not None:
            ade = " ade_check=" + " ".join(f"{v:.6f}" for v in ac["ade_xy_check"]["per_seed"])
        print(f"  {label} [{key}]: per-seed [{per}] mean {tot['mean']:.3f} sd {tot['sd']:.3f} "
              f"| within@0.1% {w['mean']:.3f} +/- {w['sd']:.3f}{ade}")
    print(f"ANCHOR {ANCHOR_KEY}: recomputed {anchor.get('recomputed_total')} stored "
          f"{anchor.get('stored_total')} rel_diff {anchor.get('rel_diff')} pass {anchor['pass']}")
    print(f"wrote {OUT_JSON}")
    if missing:
        print(f"MISSING ROWS: {missing}")
    if not anchor["pass"]:
        raise SystemExit("ANCHOR FAILED")


def main() -> None:
    """Parse CLI arguments, compute missing stage violation rows, and assemble the output JSON."""
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--limit-batches", type=int, default=None,
                    help="SMOKE ONLY: stop each row after N batches, write to rows_smoke/, "
                         "and never assemble.")
    args = ap.parse_args()

    smoke = args.limit_batches is not None
    rowroot = ROWROOT / ("rows_smoke" if smoke else "rows")
    if smoke:
        print(f"SMOKE MODE: {args.limit_batches} batches/row, writing to "
              f"{rowroot.relative_to(WS)}. No deliverable is assembled.\n", flush=True)

    if args.assemble_only:
        assemble(None, rowroot)
        return

    jobs = [(anchor_spec(), 0)] + [(s, seed) for s in stage_specs() for seed in SEEDS]
    todo = [(s, seed) for s, seed in jobs
            if args.force or not (rowroot / f"{s.key}|seed{seed}.json").exists()]
    print(f"rows to compute ({len(todo)}): "
          f"{[f'{s.key}|seed{seed}' for s, seed in todo]}\n", flush=True)

    if todo:
        dev = torch.device("cuda:0")
        print(f"device: {dev}", flush=True)
        loader = q.make_loader()
        for stage, seed in todo:
            print(f"[{stage.key}|seed{seed}]", flush=True)
            run_row(stage, seed, loader, dev, rowroot, args.limit_batches)

    if smoke:
        print("\nSmoke run complete, deliverable NOT assembled.", flush=True)
        return
    assemble(t_start, rowroot)


if __name__ == "__main__":
    main()
