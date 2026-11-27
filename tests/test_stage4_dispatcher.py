# TRAC: Stage-4 (--module 4) dispatcher tests: run_module_stage_multigpu.sh + run_stage4_multigpu.sh.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Stage-4 (--module 4) dispatcher tests: run_module_stage_multigpu.sh + run_stage4_multigpu.sh.

Mirrors tests/test_module_dispatcher.py's style: build-only --dry-run/--no-tmux subprocess
assertions plus bash -n syntax, no GPU touch, no side effects.

The null-ade_weight ("would-REFUSE") tests build their OWN tmp constraint_weights.yaml via
_write_cw_lock and pass it with --weights-lock (2026-07-24, hermetic fix): they used to read
the live repo's configs/calibration/constraint_weights.yaml directly, which was true when
written but broke the moment the operator locked per_stage.stage4 (commit 3c37726) -- one of
the real-invocation tests then silently stopped refusing and launched actual GPU training.
Never assert against the live repo's lock state in this file; always go through
--weights-lock with a tmp file.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SHELL = REPO / "scripts" / "shell"
CORE = SHELL / "run_module_stage_multigpu.sh"
WRAPPER = SHELL / "run_stage4_multigpu.sh"
CW_LOCK = REPO / "configs" / "calibration" / "constraint_weights.yaml"

ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": ""}


def _run(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """Run a bash command in the repository root with CPU-only environment settings.

    Args:
        args: Script path and CLI arguments passed to ``bash``.
        timeout: Subprocess timeout in seconds.

    Returns:
        Completed subprocess result with captured stdout and stderr.
    """
    return subprocess.run(
        ["bash", *args], cwd=REPO, env=ENV, capture_output=True, text=True, timeout=timeout
    )


def _write_lock(tmp_path: Path, short: str, mode: str, cfg: str) -> Path:
    """Write a temporary GNN winner lock YAML file for dispatcher dry-run tests.

    Args:
        tmp_path: Temporary directory for the lock file.
        short: Short graph identifier.
        mode: Full graph mode name.
        cfg: Relative experiment config path for the winning graph.

    Returns:
        Path to the created lock YAML file.
    """
    lock = tmp_path / "lock.yaml"
    lock.write_text(
        f"winner_short: {short}\n"
        f"winner_graph_mode: {mode}\n"
        f"winner_config: {cfg}\n"
        "build_fingerprint: testfingerprint01\n"
    )
    return lock


def _write_cw_lock(tmp_path: Path, *, ade_weight: float | None, name: str = "cw_lock.yaml") -> Path:
    """Write a tmp constraint_weights.yaml with per_stage.stage3 AND stage4 populated.

    ``ade_weight=None`` reproduces the current honest repo state (key absent/null).

    Args:
        tmp_path: Temporary directory for the constraint-weights lock file.
        ade_weight: Stage-4 ADE weight value, or None to write a null entry.
        name: Filename to create under ``tmp_path``.

    Returns:
        Path to the created constraint-weights YAML file.
    """
    lock = tmp_path / name
    ade_line = f"    ade_weight: {ade_weight}\n" if ade_weight is not None else "    ade_weight: null\n"
    lock.write_text(
        "schema_version: 1\n"
        "per_stage:\n"
        "  stage3:\n"
        "    equality_weight: 100.0\n"
        "    inequality_weight: 0.1\n"
        "    deviation_weight: 1.0\n"
        "  stage4:\n"
        "    equality_weight: 100.0\n"
        "    inequality_weight: 0.1\n"
        + ade_line
    )
    return lock


def test_dispatcher_and_wrapper_bash_syntax() -> None:
    """Verify that core and Stage 4 wrapper shell scripts pass bash -n."""
    for script in (CORE, WRAPPER):
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert r.returncode == 0, f"bash -n failed for {script}: {r.stderr}"


def test_wrapper_exists_and_executable() -> None:
    """Verify that run_stage4_multigpu.sh exists and has execute permissions."""
    assert WRAPPER.is_file(), f"missing wrapper: {WRAPPER}"
    assert os.access(WRAPPER, os.X_OK), f"wrapper is not executable: {WRAPPER}"


def test_module_arg_accepts_4() -> None:
    """Verify that --module 4 is accepted and selects full_cascade_finetune."""
    r = _run([str(CORE), "--module", "4", "--dry-run", "--no-tmux"])
    assert r.returncode == 0, r.stderr
    assert "module=4" in r.stdout
    assert "stage=full_cascade_finetune" in r.stdout


def test_module_arg_still_rejects_5() -> None:
    """Verify that --module 5 fails with the supported module range error."""
    r = _run([str(CORE), "--module", "5", "--dry-run", "--no-tmux"])
    assert r.returncode != 0
    assert "--module must be 1, 2, 3, or 4" in (r.stdout + r.stderr)


def test_stage4_dry_run_no_capacity_stage_and_threads_graph(tmp_path: Path) -> None:
    """Verify Stage 4 dry-run skips capacity sweep and threads the locked GNN winner."""
    lock = _write_lock(
        tmp_path, "ttc", "spatiotemporal_ttc",
        "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    )
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--lock", str(lock), "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "module=4" in out and "stage=full_cascade_finetune" in out
    assert "GNN winner: ttc (spatiotemporal_ttc)" in out
    assert "inject graph into stage config: spatiotemporal_ttc" in out
    # No capacity stage for module 4, unlike modules 2/3.
    assert "capacity stage: NONE" in out
    assert "run_capacity_sweep_multigpu.sh" not in out
    assert "use_saturation_budget: 1" in out


def test_stage4_dry_run_weight_gate_reports_null_ade_weight_honest_state(
    tmp_path: Path,
) -> None:
    """Hermetic (2026-07-24): the real constraint_weights.yaml now has per_stage.stage4
    locked (operator commit 3c37726), so this test no longer reads it. It builds its own
    tmp lock with ade_weight still null and points the dispatcher at it via
    --weights-lock, exercising the SAME "still NULL / would-REFUSE" reporting path
    without depending on the live repo's lock state."""
    cw = _write_cw_lock(tmp_path, ade_weight=None)
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--weights-lock", str(cw)])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "constraint-weight gate" in out
    assert "ade_weight" in out
    assert "still NULL" in out
    assert "sweep_stage4_weights.py" in out


def test_stage4_dry_run_weight_gate_locked_reports_ready(tmp_path: Path) -> None:
    """Verify Stage 4 dry-run reports locked constraint weights when ade_weight is set."""
    cw = _write_cw_lock(tmp_path, ade_weight=10.0)
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--weights-lock", str(cw)])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "constraint-weight gate: stage-4 weights LOCKED" in out
    assert '"ade_weight": 10.0' in out


def test_stage4_dry_run_prints_fingerprint_override_line() -> None:
    """2026-07-24 fix: module 4 must inject sweep.fingerprint_init_modules pinned to the ONE
    canonical upstream (seed 0's stage-3 checkpoint), independent of each seed's own per-seed
    warm-start lineage, so seeds 1/2 do not spuriously fail the sweep-entry validity check."""
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    line = next((ln for ln in out.splitlines() if "sweep fingerprint override" in ln), None)
    assert line is not None, f"no sweep fingerprint override line in: {out}"
    assert "module123_stage3/seed_0/checkpoint.pt" in line
    assert '"module1"' in line and '"module2"' in line and '"module3"' in line
    # All three prefixes point at the SAME (seed 0) checkpoint, unlike the per-seed init lines.
    assert line.count("seed_0/checkpoint.pt") == 3


def test_stage4_dry_run_prints_per_seed_init_lines() -> None:
    """Per-seed warm-start lineage (decision 2026-07-22): every seed inits ALL THREE prefixes
    from its OWN module123_stage3/seed_<n>/checkpoint.pt, not one shared checkpoint."""
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for seed in (0, 1, 2):
        line = next((ln for ln in out.splitlines() if f"seed_{seed} init_modules" in ln), None)
        assert line is not None, f"no per-seed init_modules line for seed {seed} in: {out}"
        assert f"module123_stage3/seed_{seed}/checkpoint.pt" in line
        assert '"module1"' in line and '"module2"' in line and '"module3"' in line
        # All three prefixes point at the SAME file for a given seed.
        assert line.count(f"seed_{seed}/checkpoint.pt") == 3


def test_stage4_budget_gate_requires_m2_and_m3_hidden_dim() -> None:
    """Module 4 has no capacity stage of its own but must still gate on BOTH m2_hidden_dim
    and m3_hidden_dim (extends _budget_missing_list despite empty BUDGET_KNOB). There is no
    CLI flag to point the gate at a tmp saturation_budgets.yaml (and the real one is
    off-limits to edit per the operational rules), so this asserts the gate is wired up and
    reports LOCKED against the real, currently-fully-locked cascade budget (m2_hidden_dim=24,
    m3_hidden_dim=48)."""
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux"])
    assert r.returncode == 0, r.stderr
    assert "budget-lock gate: required cascade sub-budget knob(s) LOCKED" in r.stdout


def test_stage4_refuses_without_tmux_when_weights_null(tmp_path: Path) -> None:
    """Real (non-dry-run) invocation must REFUSE before any GPU work when ade_weight is
    still null, exiting non-zero with the sweep_stage4_weights.py pointer.

    Hermetic (2026-07-24 incident): this test used to rely on the live repo's
    constraint_weights.yaml having ade_weight null. Once the operator locked ade_weight
    (commit 3c37726) the gate's premise silently flipped to false, the dispatcher no
    longer refused, and this test launched REAL uncontrolled stage-4 training on the
    shared GPUs instead of exiting fast -- it ran until pytest's subprocess timeout, and
    the orphaned worker tree had to be killed by hand. Now points the gate at its OWN tmp
    lock (ade_weight null, independent of live repo state) via --weights-lock so the
    REFUSE path is exercised regardless of what the operator has locked in the meantime.
    CUDA_VISIBLE_DEVICES="" is also forced in the subprocess env as belt-and-braces so
    this test can never reach a real GPU again even if a future change to the gate logic
    reintroduces a path past the refusal.
    """
    cw = _write_cw_lock(tmp_path, ade_weight=None)
    env = {**ENV, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(
        ["bash", str(WRAPPER), "--no-tmux", "--weights-lock", str(cw), "--seeds", "0"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 1
    combined = r.stdout + r.stderr
    assert "REFUSE" in combined
    assert "sweep_stage4_weights.py" in combined


def test_stage4_refuses_on_missing_stage3_seed_even_with_weights_locked(
    tmp_path: Path,
) -> None:
    """Real (non-dry-run) invocation with weights locked must still REFUSE (no side effects,
    no per-seed config written) when a requested seed's stage-3 checkpoint is missing."""
    cw = _write_cw_lock(tmp_path, ade_weight=10.0)
    r = _run(
        [str(WRAPPER), "--no-tmux", "--weights-lock", str(cw), "--seeds", "0", "999999"],
        timeout=60,
    )
    assert r.returncode == 1
    combined = r.stdout + r.stderr
    assert "REFUSE" in combined
    assert "999999" in combined
    assert "run_module3_multigpu.sh" in combined
    # No side effects: the per-seed config dir for the bogus seed must not have been created.
    assert not (REPO / "artifacts" / "train" / "full_cascade_finetune" / "seed_999999").exists()


def test_stage4_skip_capacity_flag_is_accepted_and_irrelevant() -> None:
    """--skip-capacity is accepted for module 4 (no capacity stage to skip); dry-run output
    must not claim a capacity stage exists either way."""
    r_with = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--skip-capacity"])
    r_without = _run([str(WRAPPER), "--dry-run", "--no-tmux"])
    assert r_with.returncode == 0, r_with.stderr
    assert r_without.returncode == 0, r_without.stderr
    assert "capacity stage: NONE" in r_with.stdout
    assert "capacity stage: NONE" in r_without.stdout


def test_stage4_reuses_worker_claim_commit_post_step_machinery() -> None:
    """Flow for module 4 = gates -> Phase S sweep cells -> commit -> train seeds -> post-step,
    reusing the SAME staged dry-run sections modules 1-3 use (no bespoke module-4 flow)."""
    r = _run([str(WRAPPER), "--dry-run", "--no-tmux", "--seeds", "0", "1", "2"])
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "Phase S lr+batch sweep cells" in out
    assert "commit: train.py --sweep-commit" in out
    assert "Phase T training cells" in out
    assert "full_cascade_finetune-seed_0" in out
    assert "full_cascade_finetune-seed_1" in out
    assert "full_cascade_finetune-seed_2" in out
    assert "post: eval seed_0 (val) + promote seed_0 -> artifacts/train/full_cascade_finetune/checkpoint.pt" in out
    # Fine-tune lr ladder (hp_sweep._FINE_TUNE_LR), not the from-scratch ladder.
    assert "lr=3e-05" in out
    assert "lr=0.001" in out
    assert "lr=0.003" not in out  # from-scratch ladder's top rung, must NOT leak into stage4
