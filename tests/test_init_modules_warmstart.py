# TRAC: CPU integration tests for the init_modules: warm-start mechanism (deliverable B).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""CPU integration tests for the init_modules: warm-start mechanism (deliverable B).

These exercise the keystone warm-start loader in scripts/train.py that copies
trained submodule weights from upstream checkpoints into a freshly built model
BEFORE the stage freeze is applied, so a frozen upstream module carries trained
(not random-init) weights. All tests are CPU-only and tiny (2-batch, small hidden
dims) and drive the small pieces directly (_apply_init_modules,
_check_init_freeze_consistency, write_training_artifacts, _save_checkpoint) rather
than running a full main(), to stay fast.

Run with: PYTHONPATH=src CUDA_VISIBLE_DEVICES="" python -m pytest \
    tests/test_init_modules_warmstart.py -q
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train import (  # noqa: E402
    _apply_init_modules,
    _check_init_freeze_consistency,
    _configure_for_stage,
    _save_checkpoint,
    _stage_from_plan,
    build_model_from_config,
    make_training_plan,
    write_training_artifacts,
)


# --- tiny CPU model builders -------------------------------------------------

def _stage2_config(m2_hidden_dim: int = 8) -> dict[str, Any]:
    """Build a minimal Stage-2 cascade config for CPU unit tests.

    Args:
        m2_hidden_dim: Hidden width for Module 2.

    Returns:
        Stage-2 configuration dictionary.
    """
    return {
        "model_name": "module12_stage2_spatiotemporal_distance",
        "stage": "stage2",
        "model": {"hidden_dim": 8, "m2_hidden_dim": m2_hidden_dim},
    }


def _stage3_config(m2_hidden_dim: int = 8, m3_hidden_dim: int = 8) -> dict[str, Any]:
    """Build a minimal Stage-3 cascade config for CPU unit tests.

    Args:
        m2_hidden_dim: Hidden width for Module 2.
        m3_hidden_dim: Hidden width for Module 3.

    Returns:
        Stage-3 configuration dictionary.
    """
    return {
        "model_name": "module123_stage3",
        "stage": "stage3",
        "model": {"hidden_dim": 8, "m2_hidden_dim": m2_hidden_dim, "m3_hidden_dim": m3_hidden_dim},
    }


def _build(config: dict[str, Any]) -> nn.Module:
    """Build a fresh model instance from a deep-copied config dictionary.

    Args:
        config: Model configuration dictionary.

    Returns:
        Instantiated PyTorch module.
    """
    return build_model_from_config(copy.deepcopy(config))


def _save_source_checkpoint(model: nn.Module, path: Path) -> None:
    """Save a model's state_dict into a minimal checkpoint payload.

    Args:
        model: Model whose state dictionary is saved.
        path: Destination checkpoint path.
    """
    torch.save({"model_state_dict": model.state_dict()}, path)


def _submodule_state(model: nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    """Extract state_dict entries belonging to a named submodule prefix.

    Args:
        model: Parent model containing the submodule.
        prefix: Submodule attribute name prefix without trailing dot.

    Returns:
        Dictionary of matching state_dict parameter tensors.
    """
    return {k: v for k, v in model.state_dict().items() if k.startswith(f"{prefix}.")}


def _states_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    """Check exact key and tensor equality between two state dictionaries.

    Args:
        a: First state dictionary.
        b: Second state dictionary.

    Returns:
        True if both dictionaries have identical keys and elementwise-equal tensors.
    """
    if set(a) != set(b):
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


# --- 1. loads ONLY the referenced submodule weights -------------------------

def test_init_modules_loads_only_referenced_submodule(tmp_path: Path) -> None:
    """Verify _apply_init_modules loads only referenced submodules and records provenance."""
    # A trained source whose module1 weights differ from a fresh init.
    source = _build(_stage2_config())
    with torch.no_grad():
        for p in source.module1.parameters():
            p.add_(1.0)  # make module1 distinctly non-fresh
    src_ckpt = tmp_path / "module1_source.pt"
    _save_source_checkpoint(source, src_ckpt)

    target = _build(_stage2_config())
    fresh_module2 = _submodule_state(target, "module2")  # snapshot fresh module2

    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    prov = _apply_init_modules(target, config)

    # module1 now equals the source's module1.
    assert _states_equal(_submodule_state(target, "module1"), _submodule_state(source, "module1"))
    # module2 was NOT referenced and is untouched (still its fresh init).
    assert _states_equal(_submodule_state(target, "module2"), fresh_module2)
    # provenance records only the referenced prefix.
    assert set(prov) == {"module1"}
    assert prov["module1"]["path"] == str(src_ckpt)
    assert "sha256" in prov["module1"]["fingerprint"]


# --- 2. load runs BEFORE _configure_for_stage (ordering) --------------------

def test_warmstart_runs_before_configure_for_stage(tmp_path: Path) -> None:
    """checkpoint_init.pt (written by write_training_artifacts right after warm-start)
    must already contain the warm-started weights, and the warm-started module must
    still be trainable (requires_grad True) until _configure_for_stage freezes it.
    This proves the load happens before the freeze step."""
    source = _build(_stage2_config())
    with torch.no_grad():
        for p in source.module1.parameters():
            p.add_(2.5)
    src_ckpt = tmp_path / "module1_source.pt"
    _save_source_checkpoint(source, src_ckpt)

    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    target = _build(config)
    prov = _apply_init_modules(target, config)

    # Before the stage freeze, the warm-started module1 is still trainable.
    assert all(p.requires_grad for p in target.module1.parameters())

    plan = make_training_plan(config)
    out = write_training_artifacts(target, plan, tmp_path / "artifacts", init_provenance=prov)
    init_ckpt = torch.load(out["checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"]
    saved_m1 = {k: v for k, v in init_ckpt.items() if k.startswith("module1.")}
    # checkpoint_init.pt reflects the warm-started module1, NOT a random init.
    assert _states_equal(saved_m1, _submodule_state(source, "module1"))

    # Only AFTER configure does the freeze apply.
    _configure_for_stage(target, "stage2")
    assert not any(p.requires_grad for p in target.module1.parameters())


# --- 3. after stage config the loaded modules are frozen + forward runs ------

def test_loaded_modules_frozen_after_stage_and_forward_runs(tmp_path: Path) -> None:
    """Verify warm-started modules freeze after stage configuration and forward still executes."""
    source = _build(_stage2_config())
    src_ckpt = tmp_path / "module1_source.pt"
    _save_source_checkpoint(source, src_ckpt)

    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    target = _build(config)
    _apply_init_modules(target, config)
    _configure_for_stage(target, "stage2")

    # module1 frozen, module2 trainable (stage2 contract).
    assert not any(p.requires_grad for p in target.module1.parameters())
    assert all(p.requires_grad for p in target.module2.parameters())

    target.eval()
    ego = torch.randn(2, 12, 2)
    ego_mask = torch.ones(2, 12, dtype=torch.bool)
    out = target(ego, ego_mask=ego_mask)
    assert tuple(out["corrected_ego_xy"].shape) == (2, 12, 2)


# --- 4. shape mismatch RAISES -----------------------------------------------

def test_shape_mismatch_raises(tmp_path: Path) -> None:
    """Verify warm-starting a submodule with mismatched tensor shapes raises ValueError."""
    # Source built at m2 width 16; target built at m2 width 8 -> module2 mismatch.
    source = _build(_stage3_config(m2_hidden_dim=16))
    src_ckpt = tmp_path / "module2_wide.pt"
    _save_source_checkpoint(source, src_ckpt)

    target = _build(_stage3_config(m2_hidden_dim=8))
    config = {**_stage3_config(m2_hidden_dim=8), "init_modules": {"module2": str(src_ckpt)}}
    with pytest.raises(ValueError, match="shape mismatch"):
        _apply_init_modules(target, config)


# --- 4b. partial checkpoint (missing a prefix key) RAISES -------------------

def test_partial_checkpoint_missing_key_raises(tmp_path: Path) -> None:
    """Verify a checkpoint missing any target submodule parameter key raises KeyError."""
    # A checkpoint that covers only SOME of the prefix's params must fail loud rather
    # than leave the uncovered params fresh-initialised (a silent partial warm-start
    # that the strict full-dict load would otherwise let through).
    import torch

    source = _build(_stage2_config())
    src_ckpt = tmp_path / "module1_partial.pt"
    _save_source_checkpoint(source, src_ckpt)
    payload = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    dropped = next(k for k in state if k.startswith("module1."))
    del state[dropped]
    torch.save(payload, src_ckpt)

    target = _build(_stage2_config())
    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    with pytest.raises(KeyError, match="missing target submodule keys"):
        _apply_init_modules(target, config)


# --- 5. frozen-but-not-loaded module RAISES (B2 guard) ----------------------

def test_frozen_but_not_warmstarted_raises() -> None:
    """Verify the freeze-consistency guard raises if a frozen stage module is not warm-started."""
    # stage3 freezes module1 + module2, but init_modules only covers module1.
    init_prov = {"module1": {"path": "x", "fingerprint": {}}}
    with pytest.raises(ValueError, match="freeze-consistency"):
        _check_init_freeze_consistency("stage3", init_prov)

    # Covering BOTH frozen modules passes the guard.
    init_prov_full = {
        "module1": {"path": "x", "fingerprint": {}},
        "module2": {"path": "y", "fingerprint": {}},
    }
    _check_init_freeze_consistency("stage3", init_prov_full)  # no raise

    # stage2 freezes only module1; module1-only is sufficient.
    _check_init_freeze_consistency("stage2", {"module1": {"path": "x", "fingerprint": {}}})


def test_zero_prefix_match_raises(tmp_path: Path) -> None:
    """Verify specifying a non-existent module prefix in init_modules raises KeyError."""
    # Pointing a non-existent prefix at a valid checkpoint is a typo and must raise.
    source = _build(_stage2_config())
    src_ckpt = tmp_path / "src.pt"
    _save_source_checkpoint(source, src_ckpt)
    target = _build(_stage2_config())
    config = {**_stage2_config(), "init_modules": {"module9": str(src_ckpt)}}
    with pytest.raises(KeyError, match="zero target submodule keys"):
        _apply_init_modules(target, config)


# --- 6. no-op when init_modules: is absent ----------------------------------

def test_noop_when_init_modules_absent(tmp_path: Path) -> None:
    """Verify warm-start helpers and artifact writers are strict no-ops when init_modules is absent."""
    config = _stage2_config()
    target = _build(config)

    # _apply_init_modules returns None and does not mutate the model.
    before = {k: v.clone() for k, v in target.state_dict().items()}
    assert _apply_init_modules(target, config) is None
    after = target.state_dict()
    assert _states_equal(before, after)

    # The guard is a strict no-op for any stage when provenance is None.
    _check_init_freeze_consistency("stage2", None)
    _check_init_freeze_consistency("stage3", None)

    # write_training_artifacts writes a byte-identical training_plan.json to the
    # no-init path (init_provenance default None == passing None explicitly).
    plan = make_training_plan(config)
    out_a = write_training_artifacts(target, plan, tmp_path / "a")
    out_b = write_training_artifacts(target, plan, tmp_path / "b", init_provenance=None)
    a_bytes = Path(out_a["metadata"]).read_bytes()
    b_bytes = Path(out_b["metadata"]).read_bytes()
    assert a_bytes == b_bytes
    assert "init_modules" not in json.loads(a_bytes.decode("utf-8"))

    # _save_checkpoint with no init_provenance carries no init_modules block.
    # (output dir is created by write_training_artifacts in production before any
    # _save_checkpoint runs; mirror that here.)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = _save_checkpoint(target, plan, 1, ckpt_dir)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "init_modules" not in payload


# --- 7. provenance recorded in training_plan.json AND final checkpoint -------

def test_init_provenance_recorded_in_plan_and_checkpoint(tmp_path: Path) -> None:
    """Verify init_modules provenance is persisted in both training_plan.json and final checkpoints."""
    source = _build(_stage2_config())
    with torch.no_grad():
        for p in source.module1.parameters():
            p.add_(0.7)
    src_ckpt = tmp_path / "module1_source.pt"
    _save_source_checkpoint(source, src_ckpt)

    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    target = _build(config)
    prov = _apply_init_modules(target, config)
    assert prov is not None

    plan = make_training_plan(config)

    # training_plan.json carries the init_modules provenance block.
    out = write_training_artifacts(target, plan, tmp_path / "art", init_provenance=prov)
    meta = json.loads(Path(out["metadata"]).read_text(encoding="utf-8"))
    assert "init_modules" in meta
    assert meta["init_modules"]["module1"]["path"] == str(src_ckpt)
    assert "sha256" in meta["init_modules"]["module1"]["fingerprint"]
    assert "mtime" in meta["init_modules"]["module1"]["fingerprint"]

    # checkpoint_init.pt reflects warm-started (not random) module1 weights.
    init_ckpt = torch.load(out["checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"]
    saved_m1 = {k: v for k, v in init_ckpt.items() if k.startswith("module1.")}
    assert _states_equal(saved_m1, _submodule_state(source, "module1"))

    # The final trained checkpoint payload carries the init_modules provenance
    # block alongside swept_hparams handling. (mirror production: dir exists.)
    final_dir = tmp_path / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_path = _save_checkpoint(
        target, plan, 3, final_dir,
        provenance={"lr": 1e-3}, init_provenance=prov,
    )
    payload = torch.load(final_path, map_location="cpu", weights_only=False)
    assert payload["init_modules"]["module1"]["path"] == str(src_ckpt)
    assert payload["swept_hparams"] == {"lr": 1e-3}


def test_stage_freeze_set_matches_configure(tmp_path: Path) -> None:
    """The guard's freeze set must mirror configure_stageN exactly: stage2 -> {module1},
    stage3 -> {module1, module2}. Verify by running configure and reading requires_grad."""
    s2 = _build(_stage2_config())
    s2.configure_stage2()
    frozen_s2 = {name for name in ("module1", "module2")
                 if not any(p.requires_grad for p in getattr(s2, name).parameters())}
    assert frozen_s2 == {"module1"}

    s3 = _build(_stage3_config())
    s3.configure_stage3()
    frozen_s3 = {name for name in ("module1", "module2", "module3")
                 if not any(p.requires_grad for p in getattr(s3, name).parameters())}
    assert frozen_s3 == {"module1", "module2"}

    # And the guard accepts exactly those sets, rejects subsets.
    _check_init_freeze_consistency("stage2", {"module1": {}})
    _check_init_freeze_consistency("stage3", {"module1": {}, "module2": {}})
    with pytest.raises(ValueError):
        _check_init_freeze_consistency("stage3", {"module1": {}})


# --- 8. warm-start from a BARE standalone module1 checkpoint -----------------
# Real Stage-1 artifacts save BARE keys (encoder.*, residual_head.*, ...) with no
# module1. namespace. The earlier tests save FROM a cascade, so their source is already
# namespaced and never exercised the re-prefix path. These pin that real-artifact path.

def _bare_module1_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return module1 state_dict with the ``module1.`` prefix stripped to mirror standalone saves.

    Args:
        model: Cascade model containing a ``module1`` submodule.

    Returns:
        Unprefixed state dictionary matching standalone Stage-1 checkpoints.
    """
    pfx = "module1."
    return {k[len(pfx):]: v for k, v in model.state_dict().items() if k.startswith(pfx)}


def test_warmstart_from_bare_standalone_module1_checkpoint(tmp_path: Path) -> None:
    """Verify bare standalone Module-1 checkpoints re-prefix and load into cascade module1."""
    # Source cascade with a distinctly non-fresh module1, saved as a BARE checkpoint.
    source = _build(_stage2_config())
    with torch.no_grad():
        for p in source.module1.parameters():
            p.add_(1.5)
    src_ckpt = tmp_path / "module1_stage1_bare.pt"
    torch.save({"model_state_dict": _bare_module1_state(source)}, src_ckpt)

    target = _build(_stage2_config())
    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    prov = _apply_init_modules(target, config)

    # The re-prefixed bare keys loaded into the target's module1.
    assert _states_equal(_submodule_state(target, "module1"), _submodule_state(source, "module1"))
    assert set(prov) == {"module1"}

    # The stage2 freeze still applies and a forward runs.
    _configure_for_stage(target, "stage2")
    assert not any(p.requires_grad for p in target.module1.parameters())
    target.eval()
    ego = torch.randn(2, 12, 2)
    ego_mask = torch.ones(2, 12, dtype=torch.bool)
    out = target(ego, ego_mask=ego_mask)
    assert tuple(out["corrected_ego_xy"].shape) == (2, 12, 2)


def test_warmstart_from_bare_checkpoint_partial_still_raises(tmp_path: Path) -> None:
    """Verify a bare checkpoint missing a parameter key still raises KeyError."""
    # MISSING direction: drop one bare key so the re-prefixed set misses a target key.
    source = _build(_stage2_config())
    bare = _bare_module1_state(source)
    del bare[next(iter(bare))]
    src_ckpt = tmp_path / "bare_partial.pt"
    torch.save({"model_state_dict": bare}, src_ckpt)

    target = _build(_stage2_config())
    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    with pytest.raises(KeyError, match="missing target submodule keys"):
        _apply_init_modules(target, config)


def test_warmstart_from_bare_checkpoint_shape_mismatch_raises(tmp_path: Path) -> None:
    """Verify a bare checkpoint with mismatched tensor shapes still raises ValueError."""
    # SHAPE direction: a bare source built at a wider hidden_dim re-prefixes to keys that
    # exist in the target (completeness passes) but mismatch its shapes.
    source = _build({"model_name": "module12_stage2_spatiotemporal_distance",
                     "stage": "stage2", "model": {"hidden_dim": 16, "m2_hidden_dim": 8}})
    src_ckpt = tmp_path / "bare_wide.pt"
    torch.save({"model_state_dict": _bare_module1_state(source)}, src_ckpt)

    target = _build(_stage2_config())  # hidden_dim 8
    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    with pytest.raises(ValueError, match="shape mismatch"):
        _apply_init_modules(target, config)


def test_warmstart_from_bare_checkpoint_extra_key_raises(tmp_path: Path) -> None:
    """Verify a bare checkpoint containing unexpected extra parameter keys raises KeyError."""
    # EXTRA-KEY direction: a spurious bare key with no target counterpart makes the
    # re-prefixed set a SUPERSET of the target, which must hit the exact-key guard.
    source = _build(_stage2_config())
    bare = _bare_module1_state(source)
    bare["bogus_extra_param"] = torch.zeros(3)
    src_ckpt = tmp_path / "bare_extra.pt"
    torch.save({"model_state_dict": bare}, src_ckpt)

    target = _build(_stage2_config())
    config = {**_stage2_config(), "init_modules": {"module1": str(src_ckpt)}}
    with pytest.raises(KeyError, match="no matching target parameter"):
        _apply_init_modules(target, config)
