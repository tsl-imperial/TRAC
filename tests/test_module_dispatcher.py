# TRAC: US-009 / D6 tests: run_module_stage_multigpu.sh dispatcher (dry-run + fail-loud + syntax).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""US-009 / D6 tests: run_module_stage_multigpu.sh dispatcher (dry-run + fail-loud + syntax).

All tests exercise the build-only --dry-run path (no GPU, no side effects) plus the
fail-loud-without-lock behaviour and bash syntax. GPU execution is operator-run.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SHELL = REPO / "scripts" / "shell"
CORE = SHELL / "run_module_stage_multigpu.sh"
WRAPPERS = {
    1: SHELL / "run_module1_multigpu.sh",
    2: SHELL / "run_module2_multigpu.sh",
    3: SHELL / "run_module3_multigpu.sh",
}

ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": ""}


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Execute a bash dispatcher script with CPU-only test environment variables.

    Args:
        args: Script path and CLI arguments passed to ``bash``.

    Returns:
        Completed subprocess result capturing stdout and stderr.
    """
    return subprocess.run(
        ["bash", *args], cwd=REPO, env=ENV, capture_output=True, text=True, timeout=120
    )


def _write_lock(tmp_path: Path, short: str, mode: str, cfg: str) -> Path:
    """Write a minimal mock GNN-selection lock YAML file.

    Args:
        tmp_path: Temporary directory for the lock file.
        short: Short winner candidate name.
        mode: Full winner graph mode identifier.
        cfg: Winner experiment config path.

    Returns:
        Path to the written lock YAML file.
    """
    lock = tmp_path / "lock.yaml"
    lock.write_text(
        f"winner_short: {short}\n"
        f"winner_graph_mode: {mode}\n"
        f"winner_config: {cfg}\n"
        "per_candidate_ade: {geometric: 0.9, ttc: 0.7, dist: 0.8}\n"
        "build_fingerprint: testfingerprint01\n"
    )
    return lock


def test_all_scripts_bash_syntax() -> None:
    """Verify the core dispatcher and module wrapper scripts pass bash syntax checks."""
    for script in [CORE, *WRAPPERS.values()]:
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert r.returncode == 0, f"bash -n failed for {script}: {r.stderr}"


def test_module1_dry_run() -> None:
    """Verify Module-1 wrapper dry-run emits expected stage, saturation budget, and seed plan."""
    r = _run([str(WRAPPERS[1]), "--dry-run", "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "module=1" in out and "stage=module1_stage1" in out
    assert "capacity stage: NONE" in out  # M1 has no capacity sweep
    assert "use_saturation_budget: 1" in out  # M1 builds at the locked 128
    assert "module1_stage1-seed_2" in out


def test_module2_fails_loud_without_lock() -> None:
    """Verify Module-2 wrapper exits with error when the GNN selection lock file is absent."""
    r = _run([str(WRAPPERS[2]), "--dry-run", "--lock", "/tmp/does_not_exist_lock_zzz.yaml"])
    assert r.returncode == 1
    assert "lock not found" in (r.stdout + r.stderr)


def test_module2_dry_run_threads_winner(tmp_path: Path) -> None:
    """Verify Module-2 dry-run threads the locked GNN winner into stage config, init_modules, and grid."""
    lock = _write_lock(
        tmp_path, "ttc", "spatiotemporal_ttc",
        "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    )
    r = _run([str(WRAPPERS[2]), "--dry-run", "--lock", str(lock), "--seeds", "0", "1"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "stage=module12_stage2_spatiotemporal_ttc" in out
    assert "GNN winner: ttc (spatiotemporal_ttc)" in out
    assert '"module1"' in out  # init_modules warm-starts M1
    assert "module2_proxy" in out and "graph=spatiotemporal_ttc" in out
    assert "m2_hidden_dim" in out  # the budget-lock gate names the M2 knob


def test_module3_dry_run_injects_graph_and_gates_m2(tmp_path: Path) -> None:
    """Verify Module-3 dry-run injects the locked winner graph, warm-starts M1+M2, and checks budget lock."""
    lock = _write_lock(
        tmp_path, "geometric", "geometric_static",
        "configs/experiments/module12_stage2_geometric.yaml",
    )
    r = _run([str(WRAPPERS[3]), "--dry-run", "--lock", str(lock), "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "stage=module123_stage3" in out
    assert "inject graph into stage config: geometric_static" in out
    assert '"module1"' in out and '"module2"' in out  # warm-starts M1 and M2
    assert "module3_proxy" in out
    # Both m2_hidden_dim (locked 2026-06-27) and m3_hidden_dim (locked 2026-07-21) are now
    # non-null in the shipped budget, so the gate reports LOCKED rather than a missing knob.
    # This assertion tracks the live lock state in saturation_budgets.yaml, not a fixed value.
    assert "budget-lock gate: required cascade sub-budget knob(s) LOCKED" in out


def test_modules_1_2_3_do_not_inject_fingerprint_override(tmp_path: Path) -> None:
    """2026-07-24 fix: sweep.fingerprint_init_modules is a module-4-only concern (all M1/M2/M3
    seeds already warm-start from ONE shared promoted checkpoint, so no fingerprint divergence
    is possible for them). Their dry-run output must never mention the override."""
    r1 = _run([str(WRAPPERS[1]), "--dry-run", "--seeds", "0", "1"])
    assert r1.returncode == 0, r1.stderr
    assert "sweep fingerprint override" not in r1.stdout

    lock2 = _write_lock(
        tmp_path, "ttc", "spatiotemporal_ttc",
        "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    )
    r2 = _run([str(WRAPPERS[2]), "--dry-run", "--lock", str(lock2), "--seeds", "0", "1"])
    assert r2.returncode == 0, r2.stderr
    assert "sweep fingerprint override" not in r2.stdout

    lock3 = _write_lock(
        tmp_path, "geometric", "geometric_static",
        "configs/experiments/module12_stage2_geometric.yaml",
    )
    r3 = _run([str(WRAPPERS[3]), "--dry-run", "--lock", str(lock3), "--seeds", "0", "1"])
    assert r3.returncode == 0, r3.stderr
    assert "sweep fingerprint override" not in r3.stdout


def test_module_arg_required() -> None:
    """Verify invoking the core dispatcher without --module fails with usage guidance."""
    r = _run([str(CORE), "--dry-run"])  # no --module
    assert r.returncode != 0
    assert "--module must be 1, 2, 3, or 4" in (r.stdout + r.stderr)


def test_sweep_is_parallelized_into_cells() -> None:
    """The lr+batch sweep must be fanned out as INDIVIDUAL cells (GPU jobs), not one
    sequential --sweep-only process, and a commit job must gate training."""
    r = _run([str(WRAPPERS[1]), "--dry-run", "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    cells = [ln for ln in out.splitlines() if "sweep-cell_" in ln]
    assert len(cells) >= 4, f"expected multiple parallel sweep cells, got {len(cells)}: {out}"
    assert "sweep-cell_0" in out and "sweep-cell_1" in out
    assert "commit" in out and "selects the lr+batch winner" in out
    # Training cells are separate and come after the commit gate.
    assert "module1_stage1-seed_0" in out


def test_module2_derived_grid_threads_graph_and_init(tmp_path: Path) -> None:
    """The derived capacity grid must own graph + init_modules for the winner (fix for the
    Codex finding that _render_derived_grid did not rewrite init_modules)."""
    import yaml

    lock = _write_lock(
        tmp_path, "ttc", "spatiotemporal_ttc",
        "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    )
    out = tmp_path / "derived_m2.yaml"
    r = _run([str(WRAPPERS[2]), "--render-grid-only", str(out), "--lock", str(lock)])
    assert r.returncode == 0, r.stderr
    grid = yaml.safe_load(out.read_text())["module2_proxy"]
    for p in grid["points"]:
        assert p["graph"]["type"] == "spatiotemporal_ttc"
        assert set(p["init_modules"]) == {"module1"}  # M2 warm-starts only M1
    assert max(p["m2_hidden_dim"] for p in grid["points"]) == 64


def test_module3_derived_grid_warm_starts_winner_m2(tmp_path: Path) -> None:
    """M3's derived grid must warm-start M2 from the WINNER-trained checkpoint dir, never the
    static distance placeholder (the Codex MAJOR finding)."""
    import yaml

    lock = _write_lock(
        tmp_path, "ttc", "spatiotemporal_ttc",
        "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    )
    out = tmp_path / "derived_m3.yaml"
    r = _run([str(WRAPPERS[3]), "--render-grid-only", str(out), "--lock", str(lock)])
    assert r.returncode == 0, r.stderr
    grid = yaml.safe_load(out.read_text())["module3_proxy"]
    for p in grid["points"]:
        assert p["graph"]["type"] == "spatiotemporal_ttc"
        assert set(p["init_modules"]) == {"module1", "module2"}
        # The M2 checkpoint path must follow the winner, not the distance placeholder.
        assert "spatiotemporal_ttc" in p["init_modules"]["module2"]
        assert "spatiotemporal_distance" not in p["init_modules"]["module2"]
