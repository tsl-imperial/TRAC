# TRAC: Gate-1 contract tests for the module-dispatcher work.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Gate-1 contract tests for the module-dispatcher work.

Covers the train.py central fixes that the per-module dispatchers depend on:
  US-001 / D1  init_modules warm-start + freeze-consistency on the lr+batch sweep path
  US-004 / D7  per-knob saturation-budget guard (_missing_satbudget_knobs)
  US-005 / D10 upstream-checkpoint-fingerprint fold for swept_hyperparams validity

All tests are CPU-only and never touch the operator's swept_hyperparams.yaml or
saturation_budgets.yaml (the swept path is redirected to a tmp file; the budget cache is
monkeypatched in-memory).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import train  # noqa: E402
from train import (  # noqa: E402
    _fold_init_modules_fingerprint,
    _missing_satbudget_knobs,
    _run_lr_batch_sweep,
    make_training_plan,
)
from trac.models.capacity import build_model_from_config  # noqa: E402
import trac.models.capacity as capacity  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
STAGE3_CFG = REPO / "configs" / "experiments" / "module123_stage3.yaml"


def _save_stage3_upstream(tmp_path: Path) -> tuple[Path, torch.nn.Module]:
    """Build a default module123_stage3 model and save it as a warm-start source ckpt.

    Args:
        tmp_path: Temporary directory for saving the checkpoint file.

    Returns:
        Tuple of ``(checkpoint_path, reference_model)``.
    """
    ref = build_model_from_config({"model_name": "module123_stage3", "stage": "stage3"})
    ckpt = tmp_path / "upstream.pt"
    torch.save({"model_state_dict": ref.state_dict(), "epoch": 1}, ckpt)
    return ckpt, ref


def _stage3_sweep_config() -> dict[str, Any]:
    """Load the Stage 3 experiment config with sweep enabled for seed 0.

    Returns:
        Stage 3 configuration dictionary.
    """
    cfg = yaml.safe_load(STAGE3_CFG.read_text())
    cfg["seed"] = 0
    cfg["sweep"] = {"enabled": True, "first_seed": 0}
    return cfg


def _patch_sweep_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capture: dict[str, Any] | None = None,
) -> None:
    """Stub the heavy sweep dependencies so _run_lr_batch_sweep runs on CPU instantly.

    Redirects the committed-entry write to a tmp yaml so the operator's
    swept_hyperparams.yaml is never touched.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary directory for the redirected swept YAML.
        capture: Optional dictionary populated with the instantiated model.
    """
    import trac.calibration.hp_sweep as hp

    monkeypatch.setattr(hp, "feasible_batches", lambda *a, **k: [4])
    monkeypatch.setattr(train, "_SWEPT_HPARAMS_PATH", tmp_path / "swept.yaml")

    def fake_run_training(
        model: Any,
        plan: Any,
        config: dict[str, Any],
        data_root: Path | str,
        device: Any,
        out_dir: Path | str,
        **kw: Any,
    ) -> dict[str, Any]:
        """Capture the model instance and return stub validation metrics.

        Args:
            model: Model built for the sweep trial.
            plan: Unused training plan.
            config: Unused training configuration.
            data_root: Unused dataset root path.
            device: Unused target device.
            out_dir: Unused output directory.
            **kw: Unused keyword arguments.

        Returns:
            Dictionary containing synthetic ``best_val_metrics``.
        """
        if capture is not None:
            capture["model"] = model
        return {"best_val_metrics": {"ade_xy": 0.5}}

    monkeypatch.setattr(train, "run_training", fake_run_training)


# --------------------------------------------------------------------------- US-001 / D1


def test_sweep_cell_warm_starts_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that Stage 3 sweep cells warm-start module1 and module2 weights."""
    ckpt, ref = _save_stage3_upstream(tmp_path)
    cfg = _stage3_sweep_config()
    cfg["init_modules"] = {"module1": str(ckpt), "module2": str(ckpt)}
    capture: dict = {}
    _patch_sweep_runtime(monkeypatch, tmp_path, capture)

    plan = make_training_plan(cfg)
    _run_lr_batch_sweep(
        "module123_stage3", plan, cfg, "artifacts/", torch.device("cpu"), tmp_path,
        fingerprint="fp",
    )

    ref_sd = ref.state_dict()
    cell_sd = capture["model"].state_dict()
    warm_keys = [k for k in cell_sd if k.startswith("module1.") or k.startswith("module2.")]
    assert warm_keys, "expected module1/module2 parameters in the stage3 cascade"
    for k in warm_keys:
        assert torch.equal(cell_sd[k], ref_sd[k]), f"{k} was not warm-started on the sweep cell"


def test_sweep_stage3_missing_module2_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that Stage 3 sweep refuses to run if frozen module2 is not warm-started."""
    ckpt, _ref = _save_stage3_upstream(tmp_path)
    cfg = _stage3_sweep_config()
    cfg["init_modules"] = {"module1": str(ckpt)}  # missing module2 -> stage3 freezes a random M2
    _patch_sweep_runtime(monkeypatch, tmp_path)
    monkeypatch.setattr(
        train, "run_training",
        lambda *a, **k: pytest.fail("run_training reached despite freeze-consistency violation"),
    )

    plan = make_training_plan(cfg)
    with pytest.raises(ValueError):
        _run_lr_batch_sweep(
            "module123_stage3", plan, cfg, "artifacts/", torch.device("cpu"), tmp_path,
            fingerprint="fp",
        )


def test_sweep_no_init_byte_identical_path_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that Stage 3 sweep runs cleanly when init_modules is omitted."""
    cfg = _stage3_sweep_config()  # no init_modules -> _apply_init_modules no-ops
    capture: dict = {}
    _patch_sweep_runtime(monkeypatch, tmp_path, capture)

    plan = make_training_plan(cfg)
    selected = _run_lr_batch_sweep(
        "module123_stage3", plan, cfg, "artifacts/", torch.device("cpu"), tmp_path,
        fingerprint="fp",
    )
    assert selected is not None
    # No init_modules -> no warm-start; the built model is a normal default stage3 cascade.
    assert capture["model"] is not None


# --------------------------------------------------------------------------- US-004 / D7

_CASCADE_PARTIAL = {"per_method": {"cascade": {"hidden_dim": 128, "m2_hidden_dim": None, "m3_hidden_dim": 64}}}
_CASCADE_FULL = {"per_method": {"cascade": {"hidden_dim": 128, "m2_hidden_dim": 48, "m3_hidden_dim": 64}}}


def _patch_budget(monkeypatch: pytest.MonkeyPatch, budgets: dict[str, Any]) -> None:
    """Override the in-memory saturation budgets cache for testing.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        budgets: Synthetic saturation budgets dictionary.
    """
    monkeypatch.setattr(capacity, "_saturation_budgets_cache", budgets)


def test_missing_knobs_flags_null_m2_for_stage2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _missing_satbudget_knobs flags a null m2_hidden_dim for Stage 2."""
    _patch_budget(monkeypatch, _CASCADE_PARTIAL)
    cfg = {"model_name": "module12_stage2_spatiotemporal_distance", "use_saturation_budget": True}
    assert _missing_satbudget_knobs(cfg) == ["m2_hidden_dim"]


def test_missing_knobs_flags_null_m2_for_stage3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _missing_satbudget_knobs flags a null m2_hidden_dim for Stage 3."""
    _patch_budget(monkeypatch, _CASCADE_PARTIAL)
    cfg = {"model_name": "module123_stage3", "use_saturation_budget": True}
    # m3_hidden_dim is filled (64) but m2_hidden_dim is null -> only m2 is flagged.
    assert _missing_satbudget_knobs(cfg) == ["m2_hidden_dim"]


def test_missing_knobs_passes_when_filled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _missing_satbudget_knobs returns empty when all cascade knobs are locked."""
    _patch_budget(monkeypatch, _CASCADE_FULL)
    assert _missing_satbudget_knobs({"model_name": "module12_stage2_spatiotemporal_distance", "use_saturation_budget": True}) == []
    assert _missing_satbudget_knobs({"model_name": "module123_stage3", "use_saturation_budget": True}) == []


def test_missing_knobs_noop_without_satbudget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _missing_satbudget_knobs no-ops when disabled or for non-cascade models."""
    _patch_budget(monkeypatch, _CASCADE_PARTIAL)
    # No use_saturation_budget -> never flags, regardless of the budget state.
    assert _missing_satbudget_knobs({"model_name": "module123_stage3"}) == []
    # A non-cascade method is out of scope for the cascade per-knob guard.
    assert _missing_satbudget_knobs({"model_name": "trajectron_pp_strict", "use_saturation_budget": True}) == []


# --------------------------------------------------------------------------- US-005 / D10


def test_fold_no_init_returns_data_fingerprint_unchanged() -> None:
    """Verify fingerprint folding returns data fingerprint unchanged without init_modules."""
    assert _fold_init_modules_fingerprint("data-fp", {"model_name": "x"}) == "data-fp"
    assert _fold_init_modules_fingerprint("data-fp", {"model_name": "x", "init_modules": {}}) == "data-fp"


def test_fold_invalidates_when_upstream_changes(tmp_path: Path) -> None:
    """Verify fingerprint folding changes when upstream checkpoint contents change."""
    ckpt = tmp_path / "m1.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(4)}}, ckpt)
    cfg = {"init_modules": {"module1": str(ckpt)}}
    fp1 = _fold_init_modules_fingerprint("data-fp", cfg)
    assert fp1 != "data-fp"  # the upstream identity is folded in

    torch.save({"model_state_dict": {"w": torch.ones(4)}}, ckpt)  # content changes
    fp2 = _fold_init_modules_fingerprint("data-fp", cfg)
    assert fp2 != fp1  # a changed upstream invalidates the cached sweep entry


def test_fold_stable_for_same_upstream(tmp_path: Path) -> None:
    """Verify fingerprint folding is deterministic for an unchanged upstream checkpoint."""
    ckpt = tmp_path / "m1.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(4)}}, ckpt)
    cfg = {"init_modules": {"module1": str(ckpt)}}
    assert _fold_init_modules_fingerprint("data-fp", cfg) == _fold_init_modules_fingerprint("data-fp", cfg)


# ------------------------------------------------- sweep.fingerprint_init_modules override (2026-07-24)
# Incident: module-4 gives each seed its OWN per-seed warm-start lineage (init_modules), but the
# committed sweep entry is folded from ONE canonical upstream (seed 0's). Without an override,
# every non-sweeping seed's init_modules sha diverges from the committed fingerprint and the
# seed spuriously REFUSES to train ("no valid swept_hyperparams.yaml entry").


def test_fold_prefers_sweep_override_over_init_modules(tmp_path: Path) -> None:
    """(a) sweep.fingerprint_init_modules set -> folds THOSE paths, ignoring init_modules."""
    ckpt_actual = tmp_path / "actual_per_seed_upstream.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(4)}}, ckpt_actual)
    ckpt_canonical = tmp_path / "canonical_sweep_upstream.pt"
    torch.save({"model_state_dict": {"w": torch.ones(4)}}, ckpt_canonical)

    cfg = {
        "init_modules": {"module1": str(ckpt_actual)},
        "sweep": {"enabled": True, "fingerprint_init_modules": {"module1": str(ckpt_canonical)}},
    }
    folded = _fold_init_modules_fingerprint("data-fp", cfg)
    expected = _fold_init_modules_fingerprint("data-fp", {"init_modules": {"module1": str(ckpt_canonical)}})
    assert folded == expected
    # Sanity: NOT equal to folding the actual per-seed upstream -- proves init_modules is ignored
    # entirely when the override is present, not merely tie-broken.
    ignored = _fold_init_modules_fingerprint("data-fp", {"init_modules": {"module1": str(ckpt_actual)}})
    assert folded != ignored


def test_fold_without_override_key_matches_pre_override_behaviour(tmp_path: Path) -> None:
    """(b) config without sweep.fingerprint_init_modules -> byte-identical to folding init_modules,
    even when an (unrelated) sweep block is present -- the M1/M2/M3 path never sets the override
    key and must be untouched."""
    ckpt = tmp_path / "m1.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(4)}}, ckpt)
    cfg_plain = {"init_modules": {"module1": str(ckpt)}}
    cfg_with_sweep_block = {"init_modules": {"module1": str(ckpt)}, "sweep": {"enabled": True, "first_seed": 0}}
    assert _fold_init_modules_fingerprint("data-fp", cfg_plain) == _fold_init_modules_fingerprint(
        "data-fp", cfg_with_sweep_block
    )


def test_fold_no_init_no_override_returns_data_fingerprint_unchanged() -> None:
    """(c) no init at all (with or without an empty/absent sweep block) -> data fingerprint
    passthrough, unchanged."""
    assert _fold_init_modules_fingerprint("data-fp", {"sweep": {"enabled": True}}) == "data-fp"
    assert _fold_init_modules_fingerprint("data-fp", {"sweep": {"fingerprint_init_modules": {}}}) == "data-fp"
    assert _fold_init_modules_fingerprint("data-fp", {}) == "data-fp"


# --------------------------------------------------------------- distributed sweep commit (parallel Phase S)

import trac.calibration.hp_sweep as hp_sweep  # noqa: E402

M1_CFG = REPO / "configs" / "experiments" / "module1_stage1.yaml"


def _commit_config(tmp_path: Path) -> dict[str, Any]:
    """A module1_stage1 config whose track_store_dir points at a tmp build_summary.json so the
    data fingerprint is non-None and deterministic for the test.

    Args:
        tmp_path: Temporary directory for synthetic track_store metadata.

    Returns:
        Stage 1 configuration dictionary ready for sweep commit tests.
    """
    cfg = yaml.safe_load(M1_CFG.read_text())
    ts = tmp_path / "track_store"
    ts.mkdir(parents=True, exist_ok=True)
    (ts / "build_summary.json").write_text('{"n": 1}')
    cfg["track_store_dir"] = str(ts)
    cfg["splits_dir"] = str(tmp_path / "splits")  # absent -> empty basename list, still deterministic
    cfg["sweep"] = {"enabled": True, "first_seed": 0}
    return cfg


def _write_cells(sweep_root: Path, cells: list[tuple[float, int, float]]) -> None:
    """Write synthetic per-cell JSON result files under ``sweep_root``.

    Args:
        sweep_root: Root directory containing ``cell_<i>`` subdirectories.
        cells: List of ``(lr, batch_size, val_ade_xy)`` tuples.
    """
    for i, (lr, batch, va) in enumerate(cells):
        d = sweep_root / f"cell_{i}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "cell_result.json").write_text(json.dumps({"lr": lr, "batch": batch, "val_ade_xy": va}))


def test_sweep_commit_selects_winner_and_fingerprint_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify distributed sweep commit writes the best cell with a matching fingerprint."""
    cfg = _commit_config(tmp_path)
    sweep_root = tmp_path / "_sweep"
    # Cell with the lowest val_ade is the winner: lr=3e-4, batch=64.
    _write_cells(sweep_root, [(1e-4, 32, 0.90), (3e-4, 64, 0.50), (1e-3, 128, 0.70)])
    swept_yaml = tmp_path / "swept.yaml"
    monkeypatch.setattr(train, "_SWEPT_HPARAMS_PATH", swept_yaml)

    plan = make_training_plan(cfg)
    train._commit_distributed_sweep(plan, cfg, "artifacts/", str(sweep_root))

    key = hp_sweep.persistence_key(plan.model_name, train._stage_from_plan(plan, cfg))
    entry = hp_sweep.load_entry(swept_yaml, key)
    assert entry is not None
    assert float(entry["lr"]) == 3e-4 and int(entry["batch_size"]) == 64
    # The committed fingerprint MUST equal what the inheriting full run computes, or training
    # would not recognise the entry as valid.
    expected_fp = train._sweep_fingerprint(cfg, "artifacts/")
    assert hp_sweep.is_entry_valid(entry, expected_fp)


def test_sweep_commit_gate_refuses_when_no_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify distributed sweep commit exits when no cell results exist."""
    cfg = _commit_config(tmp_path)
    sweep_root = tmp_path / "_sweep_empty"
    sweep_root.mkdir()
    monkeypatch.setattr(train, "_SWEPT_HPARAMS_PATH", tmp_path / "swept.yaml")
    plan = make_training_plan(cfg)
    with pytest.raises(SystemExit):
        train._commit_distributed_sweep(plan, cfg, "artifacts/", str(sweep_root))


def test_sweep_commit_drops_nan_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify distributed sweep commit ignores NaN and Inf cells when selecting the winner."""
    cfg = _commit_config(tmp_path)
    sweep_root = tmp_path / "_sweep_nan"
    # Two NaN/inf cells dropped, the finite cell wins.
    _write_cells(sweep_root, [(1e-4, 32, float("nan")), (3e-4, 64, float("inf")), (1e-3, 128, 0.42)])
    swept_yaml = tmp_path / "swept.yaml"
    monkeypatch.setattr(train, "_SWEPT_HPARAMS_PATH", swept_yaml)
    plan = make_training_plan(cfg)
    train._commit_distributed_sweep(plan, cfg, "artifacts/", str(sweep_root))
    entry = hp_sweep.load_entry(swept_yaml, hp_sweep.persistence_key(plan.model_name, train._stage_from_plan(plan, cfg)))
    assert int(entry["batch_size"]) == 128 and float(entry["lr"]) == 1e-3
