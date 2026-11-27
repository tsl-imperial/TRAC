# TRAC: US-008 / D5 tests: Module-2 GNN-architecture selection lock (3-seed, paired-delta reporting).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""US-008 / D5 tests: Module-2 GNN-architecture selection lock (3-seed, paired-delta reporting).

The locker trains 3 candidates over 3 seeds, selects the candidate with the LOWEST MEAN ADE
over the seeds, and reports the per-seed paired delta over Module 1 for interpretability. It
must: preserve the winner_short/winner_graph_mode/winner_config contract, FAIL LOUD when any
(candidate, seed) lacks a trained epoch-bearing checkpoint, when an eval JSON is missing, when
an eval JSON's split does not match, and when an eval JSON was produced from a different
checkpoint than expected (stale eval). Selection from untrained or mismatched models is
forbidden.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import lock_gnn_selection as L  # noqa: E402

CANDIDATES = ["geometric", "ttc", "dist"]
SEEDS = [0, 1, 2]
EXPECTED_GRAPH_MODE = {
    "geometric": "geometric_static",
    "ttc": "spatiotemporal_ttc",
    "dist": "spatiotemporal_distance",
}
EXPECTED_CONFIG = {
    "geometric": "configs/experiments/module12_stage2_geometric.yaml",
    "ttc": "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    "dist": "configs/experiments/module12_stage2_spatiotemporal_distance.yaml",
}
TRAIN_DIRNAME = {
    "geometric": "module12_stage2_geometric",
    "ttc": "module12_stage2_spatiotemporal_ttc",
    "dist": "module12_stage2_spatiotemporal_distance",
}


def _cand_ckpt(train_dir: Path, candidate: str, seed: int) -> Path:
    """Return the expected checkpoint path for a candidate and seed.

    Args:
        train_dir: Root training output directory.
        candidate: Short candidate name (``geometric``, ``ttc``, or ``dist``).
        seed: Random seed index.

    Returns:
        Path to the candidate's per-seed checkpoint file.
    """
    return train_dir / TRAIN_DIRNAME[candidate] / f"seed_{seed}" / "checkpoint.pt"


def _m1_ckpt(train_dir: Path, seed: int) -> Path:
    """Return the expected Module-1 checkpoint path for a seed.

    Args:
        train_dir: Root training output directory.
        seed: Random seed index.

    Returns:
        Path to the Module-1 per-seed checkpoint file.
    """
    return train_dir / "module1_stage1" / f"seed_{seed}" / "checkpoint.pt"


def _write_ckpt(path: Path, *, trained: bool = True) -> None:
    """Write a minimal mock checkpoint payload to disk.

    Args:
        path: Destination checkpoint path.
        trained: Whether to include an ``epoch`` key marking the checkpoint as trained.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": {}}
    if trained:
        payload["epoch"] = 1
    torch.save(payload, path)


def _write_eval(path: Path, ade: float, *, split: str, checkpoint_path: Path | str) -> None:
    """Write a minimal mock evaluation JSON artifact to disk.

    Args:
        path: Destination JSON file path.
        ade: Synthetic ``ade_xy`` metric value to record.
        split: Dataset split recorded in the evaluation payload.
        checkpoint_path: Checkpoint provenance path recorded in ``notes``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "split": split,
                "metrics": {"ade_xy": ade, "fde_xy": ade + 1.0},
                "notes": {"checkpoint_path": str(checkpoint_path)},
            }
        )
    )


def _cand_eval_path(eval_dir: Path, candidate: str, seed: int, split: str) -> Path:
    """Return the expected evaluation JSON path for a candidate, seed, and split.

    Args:
        eval_dir: Root evaluation directory.
        candidate: Short candidate name.
        seed: Random seed index.
        split: Evaluation split name.

    Returns:
        Path to the candidate evaluation JSON file.
    """
    return eval_dir / f"module12_stage2_{candidate}_seed{seed}_{split}.json"


def _m1_eval_path(eval_dir: Path, seed: int, split: str) -> Path:
    """Return the expected evaluation JSON path for Module 1.

    Args:
        eval_dir: Root evaluation directory.
        seed: Random seed index.
        split: Evaluation split name.

    Returns:
        Path to the Module-1 evaluation JSON file.
    """
    return eval_dir / f"module1_stage1_seed{seed}_{split}.json"


def _setup(
    tmp_path: Path,
    m1_ade: dict[int, float],
    cand_ade: dict[str, dict[int, float]],
    *,
    split: str = "val",
    seeds: list[int] = SEEDS,
) -> tuple[Path, Path]:
    """Write trained per-seed M1 and candidate checkpoints with matching eval JSONs.

    Args:
        tmp_path: Temporary root directory for fixture artifacts.
        m1_ade: Mapping from seed to Module-1 ADE value.
        cand_ade: Nested mapping from candidate name and seed to ADE value.
        split: Evaluation split name.
        seeds: List of seed indices to populate.

    Returns:
        Tuple of ``(train_dir, eval_dir)`` paths.
    """
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    for seed in seeds:
        ckpt = _m1_ckpt(train_dir, seed)
        _write_ckpt(ckpt, trained=True)
        _write_eval(_m1_eval_path(eval_dir, seed, split), m1_ade[seed], split=split, checkpoint_path=ckpt)
    for cand in CANDIDATES:
        for seed in seeds:
            ckpt = _cand_ckpt(train_dir, cand, seed)
            _write_ckpt(ckpt, trained=True)
            _write_eval(
                _cand_eval_path(eval_dir, cand, seed, split),
                cand_ade[cand][seed],
                split=split,
                checkpoint_path=ckpt,
            )
    return train_dir, eval_dir


def _flat(value: float) -> dict[int, float]:
    """Build a constant per-seed ADE mapping across all canonical seeds.

    Args:
        value: Constant ADE value to assign to every seed.

    Returns:
        Dictionary mapping each seed in ``SEEDS`` to ``value``.
    """
    return {s: value for s in SEEDS}


def test_selects_lowest_mean_ade_winner_and_reports_delta(tmp_path: Path) -> None:
    """Verify locker selects the lowest mean-ADE candidate and reports paired deltas."""
    m1_ade = {0: 5.0, 1: 6.0, 2: 7.0}  # mean 6.0
    cand_ade = {
        "geometric": _flat(4.0),  # mean 4.0, delta 2.0
        "ttc": _flat(3.0),  # mean 3.0, delta 3.0 -> lowest mean ADE -> winner
        "dist": _flat(5.0),  # mean 5.0, delta 1.0
    }
    train_dir, eval_dir = _setup(tmp_path, m1_ade, cand_ade)
    output = tmp_path / "lock.yaml"

    lock = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=output)

    assert lock["winner_short"] == "ttc"
    assert lock["winner_graph_mode"] == "spatiotemporal_ttc"
    assert lock["winner_config"] == EXPECTED_CONFIG["ttc"]
    assert lock["seeds"] == SEEDS
    # Reported mean ADE and mean delta are consistent: mean_delta = mean_M1 - mean_ade.
    assert lock["per_candidate_mean_ade"]["ttc"] == pytest.approx(3.0)
    assert lock["per_candidate_mean_delta"]["ttc"] == pytest.approx(3.0)
    assert lock["per_candidate_mean_delta"]["geometric"] == pytest.approx(2.0)
    assert lock["m1_per_seed_ade"] == {0: pytest.approx(5.0), 1: pytest.approx(6.0), 2: pytest.approx(7.0)}
    # Lock round-trips to disk.
    on_disk = yaml.safe_load(output.read_text())
    assert on_disk["winner_short"] == "ttc"
    assert on_disk["build_fingerprint"] == lock["build_fingerprint"]
    assert len(lock["build_fingerprint"]) == 16


def test_mean_ade_winner_equals_max_delta_winner(tmp_path: Path) -> None:
    """Verify minimising mean ADE chooses the same candidate as maximising mean delta over M1."""
    # Documents the equivalence: with a shared per-seed M1 baseline, argmin mean ADE and
    # argmax mean delta pick the same candidate, for any ADE values.
    m1_ade = {0: 5.0, 1: 9.0, 2: 4.0}
    cand_ade = {
        "geometric": {0: 4.0, 1: 8.0, 2: 3.5},
        "ttc": {0: 4.5, 1: 7.0, 2: 3.0},
        "dist": {0: 3.9, 1: 8.5, 2: 3.6},
    }
    train_dir, eval_dir = _setup(tmp_path, m1_ade, cand_ade)
    lock = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")
    by_ade = min(CANDIDATES, key=lambda c: lock["per_candidate_mean_ade"][c])
    by_delta = max(CANDIDATES, key=lambda c: lock["per_candidate_mean_delta"][c])
    assert lock["winner_short"] == by_ade == by_delta


def test_mapping_correct_for_each_winner(tmp_path: Path) -> None:
    """Verify winner_short maps to the expected graph_mode and config path for every candidate."""
    for winner in CANDIDATES:
        sub = tmp_path / winner
        cand_ade = {c: _flat(9.0) for c in CANDIDATES}
        cand_ade[winner] = _flat(1.0)  # make this one the min mean ADE
        train_dir, eval_dir = _setup(sub, _flat(10.0), cand_ade)
        lock = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=sub / "lock.yaml")
        assert lock["winner_short"] == winner
        assert lock["winner_graph_mode"] == EXPECTED_GRAPH_MODE[winner]
        assert lock["winner_config"] == EXPECTED_CONFIG[winner]


def test_near_tie_tiebreak_is_canonical_order(tmp_path: Path) -> None:
    """Verify exact mean-ADE ties break in canonical candidate order."""
    # geometric and ttc tie on mean ADE; canonical order (geometric first) wins.
    cand_ade = {"geometric": _flat(3.0), "ttc": _flat(3.0), "dist": _flat(9.0)}
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), cand_ade)
    lock = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")
    assert lock["winner_short"] == "geometric"


def test_fail_loud_when_a_candidate_seed_checkpoint_is_untrained(tmp_path: Path) -> None:
    """Verify locker exits without writing a lock if any candidate checkpoint lacks epoch."""
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), {c: _flat(3.0) for c in CANDIDATES})
    # dist seed 1 checkpoint loses its epoch key -> untrained.
    _write_ckpt(_cand_ckpt(train_dir, "dist", 1), trained=False)
    output = tmp_path / "lock.yaml"
    with pytest.raises(SystemExit):
        L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=output)
    assert not output.exists()


def test_fail_loud_when_a_candidate_eval_is_missing(tmp_path: Path) -> None:
    """Verify locker exits if any candidate per-seed evaluation JSON is missing."""
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), {c: _flat(3.0) for c in CANDIDATES})
    _cand_eval_path(eval_dir, "ttc", 2, "val").unlink()
    with pytest.raises(SystemExit):
        L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")


def test_fail_loud_when_an_m1_eval_is_missing(tmp_path: Path) -> None:
    """Verify locker exits if any Module-1 per-seed evaluation JSON is missing."""
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), {c: _flat(3.0) for c in CANDIDATES})
    _m1_eval_path(eval_dir, 0, "val").unlink()
    with pytest.raises(SystemExit):
        L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")


def test_fail_loud_on_split_mismatch(tmp_path: Path) -> None:
    """Verify locker exits if an evaluation JSON reports a different split."""
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), {c: _flat(3.0) for c in CANDIDATES})
    # Rewrite one candidate eval with the wrong split.
    path = _cand_eval_path(eval_dir, "geometric", 0, "val")
    _write_eval(path, 3.0, split="train", checkpoint_path=_cand_ckpt(train_dir, "geometric", 0))
    with pytest.raises(SystemExit):
        L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")


def test_fail_loud_on_checkpoint_provenance_mismatch(tmp_path: Path) -> None:
    """Verify locker exits if an evaluation JSON references a different checkpoint path."""
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), {c: _flat(3.0) for c in CANDIDATES})
    # One candidate eval points at a different checkpoint than the expected per-seed one.
    path = _cand_eval_path(eval_dir, "dist", 0, "val")
    _write_eval(path, 3.0, split="val", checkpoint_path=train_dir / "some_other" / "checkpoint.pt")
    with pytest.raises(SystemExit):
        L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")


def test_promoted_only_checkpoint_now_fails(tmp_path: Path) -> None:
    """Verify promoted root-level checkpoints alone do not satisfy the per-seed lock gate."""
    # The 3-seed locker is strict per-seed: a promoted canonical checkpoint at the stage root
    # (no seed_<s> dirs) no longer satisfies the gate.
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"
    for cand in CANDIDATES:
        stage = train_dir / TRAIN_DIRNAME[cand]
        stage.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": {}, "epoch": 2}, stage / "checkpoint.pt")
    with pytest.raises(SystemExit):
        L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "lock.yaml")


def test_fingerprint_changes_with_inputs(tmp_path: Path) -> None:
    """Verify modifying an input evaluation changes the lock build_fingerprint."""
    train_dir, eval_dir = _setup(tmp_path, _flat(10.0), {"geometric": _flat(3.0), "ttc": _flat(4.0), "dist": _flat(5.0)})
    lock1 = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "a.yaml")
    # Mutate one candidate ADE and re-lock.
    _write_eval(_cand_eval_path(eval_dir, "geometric", 0, "val"), 2.5, split="val", checkpoint_path=_cand_ckpt(train_dir, "geometric", 0))
    lock2 = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=tmp_path / "b.yaml")
    assert lock1["build_fingerprint"] != lock2["build_fingerprint"]


def test_seed0_aggregate_divergence_warns_but_does_not_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify a divergent legacy aggregate eval emits a warning without blocking the lock."""
    m1_ade = {0: 5.0, 1: 6.0, 2: 7.0}
    train_dir, eval_dir = _setup(tmp_path, m1_ade, {c: _flat(3.0) for c in CANDIDATES})
    # Legacy aggregate eval with a divergent seed-0 ADE.
    (eval_dir / "module1_stage1_val.json").write_text(json.dumps({"metrics": {"ade_xy": 99.0}}))
    output = tmp_path / "lock.yaml"
    lock = L.lock_from_evals(train_dir, eval_dir, split="val", seeds=SEEDS, output=output)
    captured = capsys.readouterr()
    assert "WARNING" in captured.out and "diverges" in captured.out
    assert output.exists() and lock["winner_short"] == "geometric"


def test_shell_script_passes_bash_n() -> None:
    """Verify run_gnn_selection_multigpu.sh passes bash syntax validation."""
    script = REPO / "scripts" / "shell" / "run_gnn_selection_multigpu.sh"
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"


# --- locked-capacity build + eval strict-load regressions --------------------
# The selection cells build Module 1 at its LOCKED hidden_dim (warm-started AND frozen),
# not the default width. These pin that the dispatcher-injected model block builds M1 at
# the locked width with both satbudget gates silent, and that BOTH eval paths strict-load
# the h128 checkpoint, which is the bug the dispatcher fix repairs.

def _locked_hidden_dim() -> int:
    """Read the locked cascade hidden dimension from saturation_budgets.yaml.

    Returns:
        Integer hidden dimension for the cascade family.
    """
    budgets = yaml.safe_load((REPO / "configs/calibration/saturation_budgets.yaml").read_text())
    return int(budgets["per_method"]["cascade"]["hidden_dim"])


def test_gnn_selection_cell_config_builds_m1_at_locked_capacity() -> None:
    """Verify the dispatcher-injected model block builds Module 1 at locked capacity with gates silent."""
    from trac.models.capacity import build_model_from_config
    from train import _capacity_guard_violated, _missing_satbudget_knobs

    h = _locked_hidden_dim()
    # The exact dict the dispatcher injects: explicit model block, NO use_saturation_budget.
    cfg = {
        "model_name": "module12_stage2_spatiotemporal_distance",
        "stage": "stage2",
        "model": {"hidden_dim": h},
    }
    model = build_model_from_config(cfg)
    sd = model.state_dict()
    assert tuple(sd["module1.encoder.weight_hh_l0"].shape) == (4 * h, h)
    m1_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("module1."))
    assert m1_params == 251906
    # No use_saturation_budget set, so neither gate fires (the m2_hidden_dim gate stays silent).
    assert _missing_satbudget_knobs(cfg) == []
    assert _capacity_guard_violated(cfg) is False


def test_post_step_m1_eval_config_loads_h128_checkpoint() -> None:
    """Verify the post-step Module-1 eval config builds at locked capacity and strict-loads checkpoints."""
    from trac.models.capacity import build_model_from_config

    h = _locked_hidden_dim()
    base = yaml.safe_load((REPO / "configs/experiments/module1_stage1.yaml").read_text())
    base["model"] = {"hidden_dim": h}
    model = build_model_from_config(base)
    sd = model.state_dict()
    assert tuple(sd["encoder.weight_hh_l0"].shape) == (4 * h, h)
    assert sum(p.numel() for p in model.parameters()) == 251906

    ckpt_path = REPO / "artifacts/train/module1_stage1/seed_0/checkpoint.pt"
    if not ckpt_path.exists():
        pytest.skip("seed-0 Module-1 checkpoint absent; shape/param assertions already cover the build")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])  # strict, must succeed at the locked width

    # WITHOUT the model block (default h=32) the same strict load must FAIL, documenting the bug.
    default_built = build_model_from_config(
        yaml.safe_load((REPO / "configs/experiments/module1_stage1.yaml").read_text())
    )
    with pytest.raises(RuntimeError):
        default_built.load_state_dict(payload["model_state_dict"])


def test_candidate_eval_config_loads_h128_checkpoint(tmp_path: Path) -> None:
    """Verify candidate eval configs derived from cell configs strict-load locked-width checkpoints."""
    from trac.models.capacity import build_model_from_config

    h = _locked_hidden_dim()
    # A generated cell config carries the model block, an init_modules mapping, and an inert
    # sweep block (inherited from the base experiment YAML).
    cell_cfg = {
        "model_name": "module12_stage2_spatiotemporal_distance",
        "stage": "stage2",
        "model": {"hidden_dim": h},
        "init_modules": {"module1": "unused.pt"},
        "sweep": {"enabled": False},
    }
    model = build_model_from_config(cell_cfg)
    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1}, ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Dispatcher-way eval config: derived from the generated cell config, drop the
    # train-only sweep + init_modules, add checkpoint_path. The model block is retained.
    eval_cfg = dict(cell_cfg)
    eval_cfg["checkpoint_path"] = str(ckpt_path)
    eval_cfg.pop("sweep", None)
    eval_cfg.pop("init_modules", None)
    assert "init_modules" not in eval_cfg and "sweep" not in eval_cfg
    eval_model = build_model_from_config(eval_cfg)
    eval_model.load_state_dict(payload["model_state_dict"])  # strict, must succeed

    # The OLD behaviour (base YAML, no model block, default h=32) must FAIL the strict load.
    base_only = yaml.safe_load(
        (REPO / "configs/experiments/module12_stage2_spatiotemporal_distance.yaml").read_text()
    )
    base_only["checkpoint_path"] = str(ckpt_path)
    bad = build_model_from_config(base_only)
    with pytest.raises(RuntimeError):
        bad.load_state_dict(payload["model_state_dict"])
