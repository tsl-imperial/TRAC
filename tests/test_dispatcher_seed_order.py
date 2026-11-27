# TRAC: Machine-check the Phase 4 dispatcher seed-0-first ordering (spec 12, criterion 5).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Machine-check the Phase 4 dispatcher seed-0-first ordering (spec 12, criterion 5).

No shell test harness exists, so the verification parses the dispatcher's
``--dry-run`` stdout and FAILS if any seed_1/seed_2 cell line appears before all
seed_0 cell lines. The residual live-barrier risk under real GPU claims is
operator-owned (mirrors transformer-kalman C5).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DISPATCHER = REPO / "scripts" / "shell" / "run_phase4_baselines_multigpu.sh"

sys.path.insert(0, str(REPO / "scripts" / "shell"))
import _gen_seed_config as gen_cfg  # noqa: E402  -- the actual helper the dispatcher calls

# Matches an actual cell line like "  residual_mlp-seed_0   TRAIN" (two leading
# spaces, method name, -seed_<digit>). Excludes the command-template placeholders
# which use the literal "seed_<N>" / "seed_$seed" (no digit).
_CELL_RE = re.compile(r"^\s+\S+-seed_(\d+)\b")


def _dry_run_cell_seeds(args: list[str]) -> list[int]:
    """Run the Phase 4 dispatcher with --dry-run and parse emitted cell seed numbers.

    Args:
        args: Additional CLI flags forwarded to the dispatcher script.

    Returns:
        Ordered list of integer seeds parsed from emitted training cell lines.
    """
    proc = subprocess.run(
        ["bash", str(DISPATCHER), "--dry-run", *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"dispatcher --dry-run failed: {proc.stderr}\n{proc.stdout}"
    seeds: list[int] = []
    for line in proc.stdout.splitlines():
        m = _CELL_RE.match(line)
        if m:
            seeds.append(int(m.group(1)))
    return seeds


def test_seed0_cells_emitted_before_seed1_and_seed2() -> None:
    """Default dispatcher --dry-run emits all seed_0 cells before any seed_1 or seed_2 cells."""
    seeds = _dry_run_cell_seeds(["--gpus", "0", "--seeds", "0", "1", "2", "--data-root", "artifacts/"])
    assert seeds, "no learned cell lines parsed from --dry-run stdout"

    seed0_positions = [i for i, s in enumerate(seeds) if s == 0]
    later_positions = [i for i, s in enumerate(seeds) if s in (1, 2)]
    assert seed0_positions, f"no seed_0 cells emitted: {seeds}"
    assert later_positions, f"no seed_1/seed_2 cells emitted: {seeds}"
    assert max(seed0_positions) < min(later_positions), (
        f"seed-0 cells must all precede seed-1/2 cells; got seed order {seeds}"
    )


def test_phase_blocks_present_in_dry_run() -> None:
    """Dispatcher --dry-run prints Phase A before Phase B."""
    proc = subprocess.run(
        ["bash", str(DISPATCHER), "--dry-run", "--gpus", "0", "--seeds", "0", "1", "2", "--data-root", "artifacts/"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Phase A" in proc.stdout
    assert "Phase B" in proc.stdout
    assert proc.stdout.index("Phase A") < proc.stdout.index("Phase B")


def test_sweep_flag_dry_run_phase_s_then_free_for_all(tmp_path: Path) -> None:
    """--sweep advertises the lr+batch sweep stage (first_seed = SEEDS[0]) and stages it:
    a Phase S sweep block precedes a single free-for-all training block over all seeds
    (decoupled 2026-06-07: sweeps committed up front, then all seeds inherit)."""
    proc = subprocess.run(
        ["bash", str(DISPATCHER), "--dry-run", "--sweep", "--gpus", "0", "--seeds", "0", "1", "2", "--data-root", "artifacts/"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "--sweep" in out and "first_seed=0" in out
    assert "free-for-all" in out
    # Phase S (sweep cells) must precede the training block; every sweep cell uses
    # --sweep-only on the sweeping seed and is emitted before any training cell.
    assert "Phase S" in out and "--sweep-only" in out
    assert out.index("Phase S") < out.index("Training")
    sweep_lines = [ln for ln in out.splitlines() if ln.strip().startswith("sweep-")]
    assert len(sweep_lines) == 6, f"expected 6 Phase S sweep cells, got {sweep_lines}"
    # Training is free-for-all: no seed ordering is asserted, but all three seeds appear.
    seeds = _dry_run_cell_seeds(["--sweep", "--gpus", "0", "--seeds", "0", "1", "2", "--data-root", "artifacts/"])
    assert set(seeds) == {0, 1, 2}, f"all seeds should be trained: {seeds}"
    # The last sweep cell line precedes the first training cell line (staging holds).
    last_sweep_pos = max(i for i, ln in enumerate(out.splitlines()) if ln.strip().startswith("sweep-"))
    first_train_pos = min(i for i, ln in enumerate(out.splitlines()) if _CELL_RE.match(ln))
    assert last_sweep_pos < first_train_pos, "Phase S sweep cells must precede training cells"


def test_generate_injects_sweep_block_only_under_sweep() -> None:
    """The actual config-gen helper the dispatcher calls injects the sweep block keyed
    first_seed = SEEDS[0] when sweep=1, and nothing when sweep=0 (SEV2-a/SEV2-b)."""
    base = {"model_name": "residual_mlp", "seed": 7, "optimizer": {"lr": 1e-3}}

    with_sweep = gen_cfg.generate(base, 0, satbudget=True, sweep=True, first_seed=0)
    assert with_sweep["sweep"] == {"enabled": True, "first_seed": 0}
    assert with_sweep["seed"] == 0
    assert with_sweep["use_saturation_budget"] is True

    without_sweep = gen_cfg.generate(base, 1, satbudget=False, sweep=False, first_seed=0)
    assert "sweep" not in without_sweep
    assert "use_saturation_budget" not in without_sweep
    assert without_sweep["seed"] == 1

    # first_seed propagates from SEEDS[0] so a non-zero first seed is honored.
    nonzero = gen_cfg.generate(base, 5, satbudget=False, sweep=True, first_seed=5)
    assert nonzero["sweep"] == {"enabled": True, "first_seed": 5}


def _satbudget_dry_run_lines(force: bool = False) -> list[str]:
    """Run the dispatcher --dry-run --satbudget and return its stdout lines.

    The dry-run shells out to the per-method python guards, so the subprocess env
    must carry PYTHONPATH=src and CUDA_VISIBLE_DEVICES="" (no GPU touch).

    When `force` is True, append `--force` to the arg list right after `--satbudget`.
    This makes the dispatcher print the full TRAIN -> <dir> path for every cell
    regardless of which checkpoints exist (dry-run still exits before any training).

    Args:
        force: Whether to pass --force so all cells display TRAIN paths.

    Returns:
        List of stdout lines produced by the dry-run invocation.
    """
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""}
    args = [
        "bash",
        str(DISPATCHER),
        "--dry-run",
        "--satbudget",
    ]
    if force:
        args.append("--force")
    args.extend([
        "--gpus",
        "0",
        "--seeds",
        "0",
        "1",
        "2",
        "--data-root",
        "artifacts/",
    ])
    proc = subprocess.run(
        args,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"dispatcher --dry-run --satbudget failed: {proc.stderr}\n{proc.stdout}"
    return proc.stdout.splitlines()


def test_satbudget_dry_run_includes_residual_mlp_on_default_dir() -> None:
    """Under --satbudget the capacity-exempt residual_mlp must still appear (a Phase S
    sweep cell plus training cells) and route to its DEFAULT dir, never _satbudget,
    while the 5 parametric methods route into their _satbudget dirs.

    Using --force pins the routing assertion independently of the machine's trained state."""
    lines = _satbudget_dry_run_lines(force=True)

    # (a) a residual_mlp Phase S sweep cell appears.
    assert any(ln.strip().startswith("sweep-residual_mlp") for ln in lines), (
        f"no residual_mlp Phase S sweep cell in --satbudget dry-run: {lines}"
    )

    # (b) residual_mlp training/cell lines reference the default dir and NOT _satbudget.
    residual_train = [ln for ln in lines if re.match(r"^\s+residual_mlp-seed_\d+\b", ln)]
    assert residual_train, f"no residual_mlp training cell lines: {lines}"
    for ln in residual_train:
        assert "artifacts/train/residual_mlp/seed_" in ln, (
            f"residual_mlp training cell must route to the default dir: {ln}"
        )
        assert "residual_mlp_satbudget" not in ln, (
            f"residual_mlp must NEVER route into a _satbudget dir: {ln}"
        )

    # (c) at least one parametric line references _satbudget.
    parametric_satbudget = [
        ln
        for ln in lines
        if re.match(r"^\s+\S+-seed_\d+\b", ln)
        and "_satbudget/seed_" in ln
        and not ln.strip().startswith("residual_mlp")
    ]
    assert parametric_satbudget, (
        f"expected at least one parametric cell routed into a _satbudget dir: {lines}"
    )


def test_satbudget_dry_run_residual_mlp_never_satbudget_without_force() -> None:
    """Whatever the machine's trained state, residual_mlp cells must appear and must
    never reference a _satbudget dir: each line is either the SKIP tag (checkpoint
    exists) or the default-dir TRAIN path."""
    lines = _satbudget_dry_run_lines()
    residual = [ln for ln in lines if re.match(r"^\s+residual_mlp-seed_\d+\b", ln)]
    assert residual, f"no residual_mlp cell lines: {lines}"
    for ln in residual:
        assert (
            "artifacts/train/residual_mlp/seed_" in ln
            or "SKIP (checkpoint.pt exists)" in ln
        ), f"unexpected residual_mlp cell line: {ln}"
        assert "residual_mlp_satbudget" not in ln, (
            f"residual_mlp must NEVER route into a _satbudget dir: {ln}"
        )


def test_satbudget_dry_run_lists_deterministic_tuning() -> None:
    """POST-STEP 0 deterministic tuning must list BOTH minimum_jerk and kalman (each
    shown as TUNE when no evidence exists or SKIP when it does) and must NOT list
    prior_only, which has nothing to tune."""
    lines = _satbudget_dry_run_lines()

    # Locate the POST-STEP 0 tuning section and collect its rows until the next
    # bracketed [dry-run] header. Being tolerant of TUNE-vs-SKIP keeps the test
    # robust to a pre-existing evidence JSON on the machine.
    header_idx = next(
        (i for i, ln in enumerate(lines) if "POST-STEP 0 deterministic tuning" in ln),
        None,
    )
    assert header_idx is not None, f"no POST-STEP 0 tuning section in --satbudget dry-run: {lines}"

    section: list[str] = []
    for ln in lines[header_idx + 1 :]:
        if ln.lstrip().startswith("[dry-run]"):
            break
        section.append(ln)
    section_text = "\n".join(section)

    def _tuning_row(method: str) -> bool:
        """Return whether the tuning section lists a TUNE or SKIP row for method.

        Args:
            method: Deterministic baseline method name to search for.

        Returns:
            True if a matching TUNE or SKIP line appears in the tuning section.
        """
        return any(
            re.match(rf"^\s+{re.escape(method)}\b", ln) and ("TUNE" in ln or "SKIP" in ln)
            for ln in section
        )

    assert _tuning_row("minimum_jerk"), f"minimum_jerk not listed in tuning section: {section}"
    assert _tuning_row("kalman"), f"kalman not listed in tuning section: {section}"
    assert "prior_only" not in section_text, (
        f"prior_only must NOT appear in the tuning section (nothing to tune): {section}"
    )


def test_residual_mlp_satbudget_config_omits_use_saturation_budget(tmp_path: Path) -> None:
    """Must-fix A2: pin the capacity-exempt invariant at config-gen.

    Invoke _gen_seed_config.py the way the Step 4 shell now does: residual_mlp with
    satbudget=0 (the shell zeroes it for capacity-exempt methods even on --satbudget),
    and a parametric (mtrajrec_strict) with satbudget=1. The residual_mlp config must
    have NO use_saturation_budget key while the parametric config sets it to true.
    """
    res_out = tmp_path / "residual_mlp_config.yaml"
    par_out = tmp_path / "mtrajrec_strict_config.yaml"

    # Shell CLI signature: <name> <seed> <out_path> <satbudget:0|1> <sweep:0|1> <first_seed>
    rc_res = gen_cfg.main(["residual_mlp", "0", str(res_out), "0", "1", "0"])
    rc_par = gen_cfg.main(["mtrajrec_strict", "0", str(par_out), "1", "1", "0"])
    assert rc_res == 0 and rc_par == 0

    res_cfg = yaml.safe_load(res_out.read_text())
    par_cfg = yaml.safe_load(par_out.read_text())

    assert "use_saturation_budget" not in res_cfg, (
        f"residual_mlp is capacity-exempt and must omit use_saturation_budget: {res_cfg}"
    )
    assert par_cfg.get("use_saturation_budget") is True, (
        f"parametric mtrajrec_strict must set use_saturation_budget:true: {par_cfg}"
    )
