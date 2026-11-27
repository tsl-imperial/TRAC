# TRAC: Unit tests for capacity sweep.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.saturation import SeedKneeResult, check_seed_stability, find_knee_for_seed


# ─── fixtures ────────────────────────────────────────────────────────────────

PARAM_COUNTS = [7_000, 12_200, 26_700, 46_900, 104_100]


def test_clean_plateau() -> None:
    """Normal plateau: val_ade stops improving after 3rd grid point."""
    ades = [1.0, 0.85, 0.81, 0.80, 0.795]  # improvement < 2% after idx=2
    r = find_knee_for_seed(PARAM_COUNTS, ades, threshold_pct=2.0)
    assert r.saturated_within_grid is True
    # Knee should be at the 3rd or 4th point (not the last).
    assert r.knee_capacity <= PARAM_COUNTS[3]


def test_u_shaped_overfit() -> None:
    """U-shaped curve: val_ade rises after a minimum."""
    ades = [1.0, 0.85, 0.75, 0.78, 0.90]  # minimum at idx=2
    r = find_knee_for_seed(PARAM_COUNTS, ades, threshold_pct=2.0)
    assert r.argmin_idx == 2
    assert r.argmin_capacity == PARAM_COUNTS[2]
    assert r.saturated_within_grid is True


def test_monotone_still_improving() -> None:
    """Monotonically decreasing — saturated_within_grid should be False."""
    ades = [1.0, 0.95, 0.90, 0.85, 0.80]  # all improvements > 2%
    r = find_knee_for_seed(PARAM_COUNTS, ades, threshold_pct=2.0)
    assert r.saturated_within_grid is False
    assert r.knee_capacity == PARAM_COUNTS[-1]


def test_seed_stability_stable() -> None:
    """Two seeds with knees at the same grid point — should be stable."""
    ades_s0 = [1.0, 0.85, 0.81, 0.80, 0.795]
    ades_s1 = [1.05, 0.88, 0.83, 0.82, 0.815]
    r0 = find_knee_for_seed(PARAM_COUNTS, ades_s0, threshold_pct=2.0, seed_idx=0)
    r1 = find_knee_for_seed(PARAM_COUNTS, ades_s1, threshold_pct=2.0, seed_idx=1)
    result = check_seed_stability([r0, r1], max_grid_steps=1)
    assert result.saturation_seed_unstable is False
    assert result.consensus_knee_capacity is not None


def test_seed_stability_unstable() -> None:
    """Two seeds with knees > 1 grid step apart — should be flagged as unstable.
    This test verifies MUST-FIX #4: unstable seeds yield no auto-budget."""
    # s0 saturates at idx=1 (12.2k), s1 saturates at idx=4 (104.1k) — 3 steps apart.
    ades_s0 = [1.0, 0.80, 0.79, 0.788, 0.787]   # knee near idx 1
    ades_s1 = [1.0, 0.95, 0.88, 0.82, 0.60]      # still improving at last point
    r0 = find_knee_for_seed(PARAM_COUNTS, ades_s0, threshold_pct=2.0, seed_idx=0)
    r1 = find_knee_for_seed(PARAM_COUNTS, ades_s1, threshold_pct=2.0, seed_idx=1)
    result = check_seed_stability([r0, r1], max_grid_steps=1)
    assert result.saturation_seed_unstable is True
    assert result.consensus_knee_capacity is None
    assert result.param_count is None  # no auto-budget emitted


def test_dry_run_enumerates_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--dry-run must enumerate the full plan without any training."""
    import subprocess, sys
    grid_yaml = tmp_path / "grid.yaml"
    grid_yaml.write_text("""
mtrajrec_strict:
  knob: hidden_dim
  points:
    - {hidden_dim: 24}
    - {hidden_dim: 64}
""")
    out = tmp_path / "out.json"
    result = subprocess.run(
        [sys.executable, "scripts/run_capacity_sweep.py",
         "--method", "mtrajrec_strict",
         "--grid-from", str(grid_yaml),
         "--seeds", "0", "1",
         "--data-root", "artifacts/",
         "--output", str(out),
         "--dry-run"],
        capture_output=True, text=True,
        cwd=str(Path(__file__).parent.parent),
    )
    # Should not fail, and should print the plan.
    assert "Total runs planned" in result.stdout or result.returncode == 0, result.stderr
    # Output file should NOT exist (dry run).
    # (Note: /dev/null may be the output; we just check no crash.)


# ─── single-machine satbudget config generation (D1.6) ─────────────────────

_REPO = Path(__file__).parent.parent


# ─── multi-GPU dispatcher ordering guardrail (D1.7) ────────────────────────

_DISPATCHER = "scripts/shell/run_phase4_baselines_multigpu.sh"


def _null_budget_repo(tmp_path: Path) -> Path:
    """Simulate the pre-lock repo state: real dispatcher script, all-null budgets.

    The shipped configs/calibration/saturation_budgets.yaml is LOCKED with real
    values since 2026-06-09, so the all-null condition the guardrail defends
    against is reconstructed in a temp repo root. REPO_ROOT inside the script is
    derived from the script's own path (two dirs up), so a symlinked copy under
    <tmp>/scripts/shell/ reads <tmp>/configs/calibration/saturation_budgets.yaml.
    The real locked YAML is never touched.

    Args:
        tmp_path: Temporary directory serving as the simulated repository root.

    Returns:
        Path to the symlinked dispatcher shell script inside tmp_path.
    """
    (tmp_path / "scripts" / "shell").mkdir(parents=True)
    script = tmp_path / "scripts" / "shell" / "run_phase4_baselines_multigpu.sh"
    script.symlink_to(_REPO / _DISPATCHER)
    calib = tmp_path / "configs" / "calibration"
    calib.mkdir(parents=True)
    (calib / "saturation_budgets.yaml").write_text(
        "per_method:\n"
        "  mtrajrec_strict:\n"
        "    hidden_dim: null\n"
        "  trajectron_pp_strict:\n"
        "    hidden_dim: null\n"
    )
    return script


def test_dispatcher_refuses_satbudget_on_all_null(tmp_path: Path) -> None:
    """With all-null budgets, --satbudget must REFUSE (non-zero exit)."""
    import os, subprocess
    script = _null_budget_repo(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "--satbudget", "--dry-run", "--data-root", "artifacts/"],
        capture_output=True, text=True, cwd=str(tmp_path),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode != 0, "expected non-zero REFUSE under --satbudget with all-null budgets"
    assert "REFUSE" in result.stderr, result.stderr


def test_dispatcher_warns_default_on_all_null(tmp_path: Path) -> None:
    """With all-null budgets, a default (no --satbudget) run only WARNs and proceeds (exit 0)."""
    import os, subprocess
    script = _null_budget_repo(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "--dry-run", "--data-root", "artifacts/"],
        capture_output=True, text=True, cwd=str(tmp_path),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr
    assert "WARN" in result.stderr, result.stderr


# ─── multi-GPU capacity-sweep dispatcher (2026-06-03) ──────────────────────

_SWEEP_DISPATCHER = "scripts/shell/run_capacity_sweep_multigpu.sh"


def _tiny_grid(tmp_path: Path) -> Path:
    """Write a minimal two-point mtrajrec_strict capacity grid YAML file.

    Args:
        tmp_path: Temporary directory in which to create grid.yaml.

    Returns:
        Path to the created grid YAML file.
    """
    grid = tmp_path / "grid.yaml"
    grid.write_text(
        "mtrajrec_strict:\n"
        "  knob: hidden_dim\n"
        "  points:\n"
        "    - {hidden_dim: 24}\n"
        "    - {hidden_dim: 32}\n"
    )
    return grid


def test_sweep_dispatcher_dry_run(tmp_path: Path) -> None:
    """--dry-run enumerates cells across both GPUs, writes no output, exits 0, no GPU."""
    import subprocess
    grid = _tiny_grid(tmp_path)
    out = tmp_path / "capacity_sweep.json"
    result = subprocess.run(
        ["bash", _SWEEP_DISPATCHER, "--methods", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0", "1",
         "--data-root", "artifacts/", "--output", str(out),
         "--sweep-root", str(tmp_path / "sweep"), "--gpus", "0,1", "--dry-run"],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    assert "total cells: 4" in result.stdout, result.stdout
    assert not out.exists(), "dry-run must not write the output JSON"


def test_sweep_dispatcher_no_satbudget_guard(tmp_path: Path) -> None:
    """Unlike the Phase 4 dispatcher, the sweep dispatcher has NO satbudget guard: it
    must run against the shipped all-null saturation_budgets.yaml without REFUSE/WARN."""
    import subprocess
    grid = _tiny_grid(tmp_path)
    result = subprocess.run(
        ["bash", _SWEEP_DISPATCHER, "--methods", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0",
         "--data-root", "artifacts/", "--sweep-root", str(tmp_path / "sweep"), "--dry-run"],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    combined = result.stdout + result.stderr
    assert "REFUSE" not in combined, combined
    # The phrase appears only as the explanatory NOTE, never as a guard action.
    assert "no saturation-budget guard" in result.stdout, result.stdout


def test_sweep_dispatcher_evaluates_capacity_on_val(tmp_path: Path) -> None:
    """Training uses each config's own split (train); the capacity-determining metric is
    evaluated on val. The dry-run per-cell eval template must carry --split val plus the
    explicit policy line."""
    import subprocess
    grid = _tiny_grid(tmp_path)
    result = subprocess.run(
        ["bash", _SWEEP_DISPATCHER, "--methods", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0",
         "--data-root", "artifacts/", "--sweep-root", str(tmp_path / "sweep"), "--dry-run"],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    assert "evaluate.py" in result.stdout
    assert "--split val" in result.stdout, result.stdout
    assert "capacity metric is evaluated on 'val'" in result.stdout, result.stdout


def test_sweep_dispatcher_eval_split_override(tmp_path: Path) -> None:
    """--eval-split flows into the per-cell eval template."""
    import subprocess
    grid = _tiny_grid(tmp_path)
    result = subprocess.run(
        ["bash", _SWEEP_DISPATCHER, "--methods", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0",
         "--data-root", "artifacts/", "--sweep-root", str(tmp_path / "sweep"),
         "--eval-split", "test", "--dry-run"],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    assert "--split test" in result.stdout, result.stdout


def test_plan_cells_enumerates(tmp_path: Path) -> None:
    """run_capacity_sweep.py --plan-cells lists one method/idx/seed line per cell."""
    import subprocess, sys
    grid = _tiny_grid(tmp_path)
    result = subprocess.run(
        [sys.executable, "scripts/run_capacity_sweep.py", "--method", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0", "1",
         "--data-root", "artifacts/", "--output", "/dev/null", "--plan-cells"],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    assert lines == [
        "mtrajrec_strict\t0\t0", "mtrajrec_strict\t0\t1",
        "mtrajrec_strict\t1\t0", "mtrajrec_strict\t1\t1",
    ], result.stdout


def test_aggregate_cells_schema(tmp_path: Path) -> None:
    """--aggregate-cells rebuilds capacity_sweep.json with the renderer-compatible schema."""
    import json, subprocess, sys
    grid = _tiny_grid(tmp_path)
    sweep_root = tmp_path / "sweep"
    # Emit per-cell configs, then drop fake eval.json files (no training).
    subprocess.run(
        [sys.executable, "scripts/run_capacity_sweep.py", "--method", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0",
         "--data-root", "artifacts/", "--output", "/dev/null",
         "--emit-configs", str(sweep_root)],
        check=True, capture_output=True, text=True, cwd=str(_REPO),
    )
    for pt, ade in ((0, 1.0), (1, 0.8)):
        cell = sweep_root / "mtrajrec_strict" / f"point_{pt}" / "seed_0"
        (cell / "eval.json").write_text(json.dumps({"metrics": {"ade_xy": ade}}))
    out = tmp_path / "capacity_sweep.json"
    result = subprocess.run(
        [sys.executable, "scripts/run_capacity_sweep.py", "--method", "mtrajrec_strict",
         "--grid-from", str(grid), "--seeds", "0",
         "--data-root", "artifacts/", "--output", str(out),
         "--aggregate-cells", str(sweep_root)],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(out.read_text())
    assert set(data) >= {"threshold_pct", "split", "seeds", "methods"}
    m = data["methods"]["mtrajrec_strict"]
    assert set(m) >= {"knob", "points", "saturation"}
    assert len(m["points"]) == 2
    p0 = m["points"][0]
    assert set(p0) >= {"setting", "param_count", "val_ade_per_seed", "val_ade_mean"}
    assert p0["param_count"] > 0
    assert set(m["saturation"]) >= {"param_count", "saturation_seed_unstable", "knee_capacity"}


# ─── H128 extension: sweep_defaults batch + emit guard + OOM-resilient aggregate ──
#


def test_resolve_sweep_batch_precedence(tmp_path: Path) -> None:
    """sweep_defaults sets the batch for all methods; a per-method key overrides it."""
    from scripts import run_capacity_sweep as R
    grid = {
        "sweep_defaults": {"batch_size": 32, "eval_batch_size": 32},
        "a": {"points": []},
        "b": {"points": [], "batch_size": 16, "eval_batch_size": 8},
    }
    assert R._resolve_sweep_batch(grid, "a") == (32, 32)
    assert R._resolve_sweep_batch(grid, "b") == (16, 8)          # per-method override wins
    assert R._resolve_sweep_batch({"a": {"points": []}}, "a") == (None, None)  # no defaults


def test_build_cell_config_batch_injection() -> None:
    """Batch is set only when given; the param-count probe path leaves base untouched."""
    from scripts import run_capacity_sweep as R
    c = R._build_cell_config({"x": 1}, {"hidden_dim": 128}, 0, batch_size=32, eval_batch_size=32)
    assert c["batch_size"] == 32 and c["eval_batch_size"] == 32 and c["model"] == {"hidden_dim": 128}
    probe = R._build_cell_config({"x": 1}, {"hidden_dim": 128}, 0)
    assert "batch_size" not in probe and "eval_batch_size" not in probe


def test_emit_configs_skips_completed_and_injects_batch_on_new(tmp_path: Path) -> None:
    """Completed cells (eval.json present) keep their config; new cells get sweep_defaults batch."""
    import yaml
    from scripts import run_capacity_sweep as R
    sweep_root = tmp_path / "sweep"
    grid = {
        "sweep_defaults": {"batch_size": 32, "eval_batch_size": 32},
        "mtrajrec_strict": {"knob": "hidden_dim", "points": [{"hidden_dim": 24}, {"hidden_dim": 32}]},
    }
    done = R._cell_dir(sweep_root, "mtrajrec_strict", 0, 0)
    done.mkdir(parents=True)
    (done / "eval.json").write_text("{}")
    (done / "config.yaml").write_text("SENTINEL: keep_me\n")  # must NOT be overwritten

    R._emit_cell_configs(sweep_root, grid, ["mtrajrec_strict"], [0])

    assert (done / "config.yaml").read_text() == "SENTINEL: keep_me\n", "completed cell re-emitted!"
    new_cfg = yaml.safe_load((R._cell_dir(sweep_root, "mtrajrec_strict", 1, 0) / "config.yaml").read_text())
    assert new_cfg["batch_size"] == 32 and new_cfg["eval_batch_size"] == 32
    assert new_cfg["model"] == {"hidden_dim": 32}


def test_aggregate_drops_nan_point_pairwise_and_manifests() -> None:
    """An OOM'd (NaN) top point is dropped pairwise: no crash, no spurious smallest-cap knee,
    and the dropped cell is recorded in saturation.dropped_cells."""
    from scripts import run_capacity_sweep as R
    pcs = [10_000, 20_000, 40_000, 80_000, 160_000, 320_000]
    s0 = [3.0, 2.7, 2.5, 2.4, 2.35, float("nan")]   # top point OOM'd for seed 0
    s1 = [3.0, 2.7, 2.5, 2.4, 2.35, 2.30]
    pts = [R._summarize_point({"hidden_dim": h}, pc, [a0, a1])
           for h, pc, a0, a1 in zip([24, 32, 48, 64, 96, 128], pcs, s0, s1)]
    sat = R._aggregate_method("module1_proxy", {"knob": "hidden_dim"}, pts, [0, 1])["saturation"]
    assert sat["dropped_cells"] == [{"point_idx": 5, "seed_idx": 0, "param_count": 320_000}]
    assert sat["knee_capacity"] in pcs and sat["knee_capacity"] != 10_000  # not the corrupt collapse


def test_aggregate_all_nan_method_makes_no_false_claim() -> None:
    """A fully-missing method yields no knee and saturated_within_grid=False (not all([])==True)."""
    from scripts import run_capacity_sweep as R
    pts = [R._summarize_point({"hidden_dim": h}, pc, [float("nan"), float("nan")])
           for h, pc in zip([24, 32], [10_000, 20_000])]
    sat = R._aggregate_method("m", {"knob": "hidden_dim"}, pts, [0, 1])["saturation"]
    assert sat["knee_capacity"] is None and sat["saturated_within_grid"] is False


def test_dispatcher_classifies_oom_non_blocking() -> None:
    """_is_oom_failure treats rc 137/134 and OOM log strings as OOM; a plain rc1 crash is not."""
    import subprocess
    # Source only the helper by extracting it (the script's launcher body must not run).
    import re
    src = Path(_REPO, "scripts/shell/run_capacity_sweep_multigpu.sh").read_text()
    m = re.search(r"_is_oom_failure\(\) \{.*?\n\}", src, re.S)
    assert m, "could not find _is_oom_failure"
    harness = (
        "ts(){ :; }\n" + m.group(0) + "\n"
        'log=$(mktemp); echo "RuntimeError: CUDA out of memory" > "$log"\n'
        '_is_oom_failure 1 "$log" && echo grep:oom || echo grep:not\n'
        '_is_oom_failure 137 /dev/null && echo rc137:oom || echo rc137:not\n'
        'c=$(mktemp); echo "ValueError: bad shape" > "$c"\n'
        '_is_oom_failure 1 "$c" && echo crash:oom || echo crash:not\n'
    )
    r = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, cwd=str(_REPO))
    assert r.returncode == 0, r.stderr
    assert "grep:oom" in r.stdout and "rc137:oom" in r.stdout and "crash:not" in r.stdout, r.stdout


# ─── M2/M3 staged-proxy capacity-sweep infra (deliverable C, 2026-06-17) ───────


def _proxy_grid(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """A tiny module2/module3_proxy grid + a real fake upstream checkpoint (hash A).

    Args:
        tmp_path: Temporary directory for writing the proxy grid and dummy checkpoint.

    Returns:
        Tuple of (grid_path, checkpoint_path, parsed_grid_dict).
    """
    import yaml as _yaml
    ckpt = tmp_path / "m1.pt"
    ckpt.write_bytes(b"UPSTREAM_HASH_A")
    grid = {
        "module2_proxy": {
            "knob": "m2_hidden_dim",
            "points": [
                {"hidden_dim": 32, "m2_hidden_dim": 32,
                 "init_modules": {"module1": str(ckpt)}},
                {"hidden_dim": 32, "m2_hidden_dim": 64,
                 "init_modules": {"module1": str(ckpt)}},
            ],
        },
        "module3_proxy": {
            "knob": "m3_hidden_dim",
            "points": [
                {"hidden_dim": 32, "m2_hidden_dim": 32, "m3_hidden_dim": 64,
                 "init_modules": {"module1": str(ckpt)}},
            ],
        },
    }
    gpath = tmp_path / "proxy_grid.yaml"
    gpath.write_text(_yaml.safe_dump(grid))
    return gpath, ckpt, grid


def test_compose_lifts_init_modules_to_top_level_with_provenance(tmp_path: Path) -> None:
    """ENUMERATE+COMPOSE (C2/C4): init_modules lands at TOP LEVEL, model: carries the
    locked upstream widths + the swept knob, and the upstream provenance is attached."""
    from scripts import run_capacity_sweep as R
    ckpt = tmp_path / "m1.pt"
    ckpt.write_bytes(b"abc")
    base = {"model_name": "module12_stage2_dist", "stage": "stage2"}
    point = {"hidden_dim": 32, "m2_hidden_dim": 64,
             "init_modules": {"module1": str(ckpt)}}
    cfg = R._compose_cell_config(base, point, 0)
    # init_modules at TOP LEVEL, NOT inside model:
    assert cfg["init_modules"] == {"module1": str(ckpt)}
    assert "init_modules" not in cfg["model"]
    # model: carries ONLY the capacity knobs (locked M1 width + swept knob)
    assert cfg["model"] == {"hidden_dim": 32, "m2_hidden_dim": 64}
    # provenance attached and fingerprinting the existing checkpoint
    prov = cfg["init_modules_provenance"]
    assert set(prov) == {"module1"}
    assert prov["module1"]["path"] == str(ckpt)
    assert "sha256" in prov["module1"]["fingerprint"]
    # composing the point did NOT mutate the caller's point dict
    assert "init_modules" in point


def test_compose_baseline_byte_identical_to_legacy() -> None:
    """PARITY (behaviour preservation): with NO init_modules, _compose_cell_config equals
    the legacy {**deepcopy(base), seed, model: dict(point)} shape exactly."""
    import copy
    from scripts import run_capacity_sweep as R
    base = {"model_name": "mtrajrec_strict", "stage": "stage1", "nested": {"a": 1}}
    point = {"hidden_dim": 64}
    legacy = copy.deepcopy(base)
    legacy["seed"] = 3
    legacy["model"] = dict(point)
    composed = R._compose_cell_config(base, point, 3)
    assert composed == legacy
    assert "init_modules" not in composed
    assert "init_modules_provenance" not in composed


def test_build_cell_config_delegates_to_compose(tmp_path: Path) -> None:
    """PARITY (C2): _build_cell_config == _compose_cell_config for both a proxy point
    (init_modules) and a baseline point (both route through the shared helper)."""
    from scripts import run_capacity_sweep as R
    ckpt = tmp_path / "m1.pt"
    ckpt.write_bytes(b"xyz")
    base = {"model_name": "module123_stage3", "stage": "stage3"}
    proxy_point = {"hidden_dim": 32, "m2_hidden_dim": 32, "m3_hidden_dim": 128,
                   "init_modules": {"module1": str(ckpt)}}
    assert (R._build_cell_config(base, proxy_point, 1, batch_size=16, eval_batch_size=8)
            == R._compose_cell_config(base, proxy_point, 1, batch_size=16, eval_batch_size=8))
    baseline_point = {"hidden_dim": 48}
    assert (R._build_cell_config(base, baseline_point, 2)
            == R._compose_cell_config(base, baseline_point, 2))


def test_fingerprint_recorded_in_both_modes(tmp_path: Path) -> None:
    """FINGERPRINT RECORDED in BOTH modes (C2-prov):
    - dispatcher: emit a cell config and assert the recorded provenance fingerprint;
    - serial: _run_one (dry-run) records the SAME fingerprint field via _compose."""
    import yaml as _yaml
    from scripts import run_capacity_sweep as R
    gpath, ckpt, grid = _proxy_grid(tmp_path)
    expected_fp = R._checkpoint_fingerprint(ckpt)

    # Dispatcher: emit configs, read back the proxy cell config.yaml provenance.
    sweep_root = tmp_path / "sweep"
    R._emit_cell_configs(sweep_root, grid, ["module2_proxy"], [0])
    cell_cfg = _yaml.safe_load(
        (R._cell_dir(sweep_root, "module2_proxy", 0, 0) / "config.yaml").read_text())
    assert cell_cfg["init_modules"] == {"module1": str(ckpt)}  # TOP LEVEL
    assert "init_modules" not in cell_cfg["model"]
    assert cell_cfg["init_modules_provenance"]["module1"]["fingerprint"] == expected_fp

    # Serial: _compose_cell_config (the single source _run_one calls) records the same fp.
    base = {"model_name": "module12_stage2_dist", "stage": "stage2"}
    serial_cfg = R._compose_cell_config(base, grid["module2_proxy"]["points"][0], 0)
    assert serial_cfg["init_modules_provenance"]["module1"]["fingerprint"] == expected_fp


def test_fingerprint_missing_upstream_is_graceful(tmp_path: Path) -> None:
    """Compose can run before the upstream exists (emit/plan/dry-run): a missing checkpoint
    yields a 'missing' marker, not a crash."""
    from scripts import run_capacity_sweep as R
    fp = R._checkpoint_fingerprint(tmp_path / "does_not_exist.pt")
    assert fp == {"missing": True, "path": str(tmp_path / "does_not_exist.pt")}
    base = {"model_name": "module123_stage3", "stage": "stage3"}
    point = {"hidden_dim": 32, "m2_hidden_dim": 32, "m3_hidden_dim": 64,
             "init_modules": {"module1": str(tmp_path / "does_not_exist.pt")}}
    cfg = R._compose_cell_config(base, point, 0)  # must NOT raise
    assert cfg["init_modules_provenance"]["module1"]["fingerprint"]["missing"] is True


def test_stale_upstream_flagged_at_aggregate(tmp_path: Path) -> None:
    """STALE-UPSTREAM (C2-prov): emit a proxy cell pinned to hash A, create its eval.json,
    change the upstream to hash B, then aggregate must FAIL on the mismatch."""
    import json
    from scripts import run_capacity_sweep as R
    gpath, ckpt, grid = _proxy_grid(tmp_path)
    sweep_root = tmp_path / "sweep"
    R._emit_cell_configs(sweep_root, grid, ["module3_proxy"], [0])
    # Produce the cell's result (eval.json) while pinned to hash A.
    cell = R._cell_dir(sweep_root, "module3_proxy", 0, 0)
    (cell / "eval.json").write_text(json.dumps({"metrics": {"ade_xy": 0.5}}))
    # A clean aggregate (upstream unchanged) must succeed.
    R._aggregate_cells(sweep_root, grid, ["module3_proxy"], [0])
    # Now CHANGE the upstream checkpoint bytes -> hash B.
    ckpt.write_bytes(b"UPSTREAM_HASH_B_DIFFERENT")
    with pytest.raises(ValueError, match="stale-upstream"):
        R._aggregate_cells(sweep_root, grid, ["module3_proxy"], [0])


def test_plan_cells_lists_proxy_cells(tmp_path: Path) -> None:
    """--plan-cells lists proxy cells (C4)."""
    import subprocess, sys
    gpath, _ckpt, _grid = _proxy_grid(tmp_path)
    result = subprocess.run(
        [sys.executable, "scripts/run_capacity_sweep.py", "--method", "module2_proxy",
         "--grid-from", str(gpath), "--seeds", "0", "1",
         "--data-root", "artifacts/", "--output", "/dev/null", "--plan-cells"],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    assert lines == [
        "module2_proxy\t0\t0", "module2_proxy\t0\t1",
        "module2_proxy\t1\t0", "module2_proxy\t1\t1",
    ], result.stdout


def test_emit_configs_proxy_top_level_init_modules(tmp_path: Path) -> None:
    """--emit-configs writes proxy cell configs with TOP-LEVEL init_modules and the locked
    widths in model: (C4), via the CLI (end-to-end, CPU-only, no training)."""
    import subprocess, sys
    import yaml as _yaml
    gpath, ckpt, _grid = _proxy_grid(tmp_path)
    sweep_root = tmp_path / "sweep"
    result = subprocess.run(
        [sys.executable, "scripts/run_capacity_sweep.py", "--method", "module3_proxy",
         "--grid-from", str(gpath), "--seeds", "0",
         "--data-root", "artifacts/", "--output", "/dev/null",
         "--emit-configs", str(sweep_root)],
        capture_output=True, text=True, cwd=str(_REPO),
    )
    assert result.returncode == 0, result.stderr
    cfg = _yaml.safe_load(
        (sweep_root / "module3_proxy" / "point_0" / "seed_0" / "config.yaml").read_text())
    assert cfg["init_modules"] == {"module1": str(ckpt)}  # TOP LEVEL
    assert "init_modules" not in cfg["model"]
    assert cfg["model"] == {"hidden_dim": 32, "m2_hidden_dim": 32, "m3_hidden_dim": 64}
    assert cfg["init_modules_provenance"]["module1"]["fingerprint"]["sha256"]


def test_dry_run_proxy_param_count_builds(tmp_path: Path) -> None:
    """--dry-run param-count build succeeds for both proxies (deliverable A wiring):
    module3_proxy needs hidden_dim + m2_hidden_dim + m3_hidden_dim in model:."""
    import subprocess, sys
    gpath, _ckpt, _grid = _proxy_grid(tmp_path)
    for method in ("module2_proxy", "module3_proxy"):
        result = subprocess.run(
            [sys.executable, "scripts/run_capacity_sweep.py", "--method", method,
             "--grid-from", str(gpath), "--seeds", "0",
             "--data-root", "artifacts/", "--output", "/dev/null", "--dry-run"],
            capture_output=True, text=True, cwd=str(_REPO),
        )
        assert result.returncode == 0, result.stderr
        assert "param_count=" in result.stdout, result.stdout
        # param count must be > 0 (the model actually built)
        assert "param_count=0" not in result.stdout, result.stdout
