# TRAC: Tests for the init_modules extension to _gen_seed_config.generate (US-002 / D2).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Tests for the init_modules extension to _gen_seed_config.generate (US-002 / D2).

Covers:
  (a) init_modules mapping is written to the top-level config key.
  (b) Two configs from the same base with init_modules get INDEPENDENT dict objects.
  (c) generate(..., init_modules=None) produces no init_modules key.
  (d) CLI round-trips a JSON init_modules arg into the written yaml.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts" / "shell"))

import _gen_seed_config as gen_cfg  # noqa: E402


BASE = {"model_name": "residual_mlp", "seed": 0, "optimizer": {"lr": 1e-3}}


def test_init_modules_injected_at_top_level() -> None:
    """(a) A non-empty init_modules mapping appears at the config top level."""
    mapping = {"module1": "a.pt"}
    cfg = gen_cfg.generate(BASE, 1, satbudget=False, sweep=False, first_seed=0, init_modules=mapping)
    assert "init_modules" in cfg, f"init_modules key missing: {cfg}"
    assert cfg["init_modules"] == {"module1": "a.pt"}


def test_init_modules_independence_across_seeds() -> None:
    """(b) Two configs from the same base with init_modules each get independent dicts.

    Mutating one config's init_modules must not affect the other, and the objects must
    be distinct (not the same id).
    """
    mapping = {"module1": "a.pt"}
    cfg_a = gen_cfg.generate(BASE, 1, satbudget=False, sweep=False, first_seed=0, init_modules=mapping)
    cfg_b = gen_cfg.generate(BASE, 2, satbudget=False, sweep=False, first_seed=0, init_modules=mapping)

    assert cfg_a["init_modules"] is not cfg_b["init_modules"], (
        "init_modules dicts must be separate objects for each generated config"
    )

    cfg_a["init_modules"]["module2"] = "b.pt"
    assert "module2" not in cfg_b["init_modules"], (
        "mutating cfg_a's init_modules must not affect cfg_b's init_modules"
    )


def test_init_modules_absent_when_none() -> None:
    """(c) generate(..., init_modules=None) must not add an init_modules key."""
    cfg = gen_cfg.generate(BASE, 0, satbudget=False, sweep=False, first_seed=0, init_modules=None)
    assert "init_modules" not in cfg, f"init_modules must be absent when None: {cfg}"


def test_init_modules_absent_when_empty_dict() -> None:
    """generate(..., init_modules={}) must not add an init_modules key (falsy guard)."""
    cfg = gen_cfg.generate(BASE, 0, satbudget=False, sweep=False, first_seed=0, init_modules={})
    assert "init_modules" not in cfg, f"init_modules must be absent when empty: {cfg}"


def test_cli_roundtrip_init_modules_json(tmp_path: Path) -> None:
    """(d) CLI 7th arg JSON string is parsed and written into the yaml output."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(
        ["residual_mlp", "3", str(out), "0", "0", "0", '{"module1": "a.pt", "module2": "b.pt"}']
    )
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert cfg.get("init_modules") == {"module1": "a.pt", "module2": "b.pt"}, (
        f"unexpected init_modules in yaml output: {cfg}"
    )


def test_cli_empty_string_no_init_modules(tmp_path: Path) -> None:
    """CLI 7th arg of "" produces no init_modules key in the yaml output."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(["residual_mlp", "0", str(out), "0", "0", "0", ""])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert "init_modules" not in cfg, f"init_modules must be absent for empty string arg: {cfg}"


def test_cli_null_string_no_init_modules(tmp_path: Path) -> None:
    """CLI 7th arg of "null" produces no init_modules key in the yaml output."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(["residual_mlp", "0", str(out), "0", "0", "0", "null"])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert "init_modules" not in cfg, f"init_modules must be absent for null arg: {cfg}"


def test_cli_no_seventh_arg_backward_compat(tmp_path: Path) -> None:
    """Omitting the 7th arg entirely must work (backward compat with existing callers)."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(["residual_mlp", "0", str(out), "0", "0", "0"])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert "init_modules" not in cfg, f"init_modules must be absent when arg omitted: {cfg}"


# --- model_block (8th arg) coverage -----------------------------------------

def test_model_block_injected_at_top_level() -> None:
    """A non-empty model_block mapping appears at the config top-level model key."""
    cfg = gen_cfg.generate(BASE, 1, satbudget=False, sweep=False, first_seed=0, model_block={"hidden_dim": 128})
    assert cfg["model"] == {"hidden_dim": 128}


def test_model_block_independence_across_configs() -> None:
    """Two configs from the same base with model_block get independent dicts."""
    mb = {"hidden_dim": 128}
    cfg_a = gen_cfg.generate(BASE, 1, satbudget=False, sweep=False, first_seed=0, model_block=mb)
    cfg_b = gen_cfg.generate(BASE, 2, satbudget=False, sweep=False, first_seed=0, model_block=mb)
    assert cfg_a["model"] is not cfg_b["model"]
    cfg_a["model"]["extra"] = 1
    assert "extra" not in cfg_b["model"]


def test_model_block_absent_when_none_or_empty() -> None:
    """generate(..., model_block=None|{}) must not add a model key."""
    assert "model" not in gen_cfg.generate(BASE, 0, satbudget=False, sweep=False, first_seed=0, model_block=None)
    assert "model" not in gen_cfg.generate(BASE, 0, satbudget=False, sweep=False, first_seed=0, model_block={})


def test_cli_roundtrip_model_block_with_init_modules(tmp_path: Path) -> None:
    """CLI 7th (init_modules) + 8th (model) args both round-trip into the yaml."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(
        ["residual_mlp", "3", str(out), "0", "0", "0", '{"module1": "a.pt"}', '{"hidden_dim": 128}']
    )
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert cfg["init_modules"] == {"module1": "a.pt"}
    assert cfg["model"] == {"hidden_dim": 128}


def test_cli_model_block_with_sentinel_seventh_arg(tmp_path: Path) -> None:
    """A model block but NO init_modules: the 7th arg must be a sentinel so the 8th lands right."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(["residual_mlp", "0", str(out), "0", "0", "0", "", '{"hidden_dim": 128}'])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert "init_modules" not in cfg
    assert cfg["model"] == {"hidden_dim": 128}


def test_cli_no_eighth_arg_backward_compat(tmp_path: Path) -> None:
    """Omitting the 8th arg must add no model key (backward compat)."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(["residual_mlp", "0", str(out), "0", "0", "0", '{"module1": "a.pt"}'])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert "model" not in cfg, f"model must be absent when 8th arg omitted: {cfg}"


# --- fingerprint_init_modules (10th arg) coverage (2026-07-24, module-4 sweep-fingerprint fix) ---


def test_fingerprint_init_modules_merged_into_sweep_block() -> None:
    """A non-empty fingerprint_init_modules is merged into sweep, preserving enabled/first_seed."""
    cfg = gen_cfg.generate(
        BASE, 1, satbudget=False, sweep=True, first_seed=0,
        fingerprint_init_modules={"module1": "canon.pt"},
    )
    assert cfg["sweep"]["enabled"] is True
    assert cfg["sweep"]["first_seed"] == 0
    assert cfg["sweep"]["fingerprint_init_modules"] == {"module1": "canon.pt"}


def test_fingerprint_init_modules_creates_sweep_block_when_sweep_false() -> None:
    """fingerprint_init_modules must add a sweep block even when sweep=False (never depend on
    the sweep flag alone -- a caller could want the override without the normal sweep-enable)."""
    cfg = gen_cfg.generate(
        BASE, 0, satbudget=False, sweep=False, first_seed=0,
        fingerprint_init_modules={"module1": "canon.pt"},
    )
    assert cfg["sweep"] == {"fingerprint_init_modules": {"module1": "canon.pt"}}


def test_fingerprint_init_modules_independence_across_configs() -> None:
    """Two configs from the same base get INDEPENDENT fingerprint_init_modules dicts."""
    mapping = {"module1": "canon.pt"}
    cfg_a = gen_cfg.generate(BASE, 1, satbudget=False, sweep=True, first_seed=0, fingerprint_init_modules=mapping)
    cfg_b = gen_cfg.generate(BASE, 2, satbudget=False, sweep=True, first_seed=0, fingerprint_init_modules=mapping)
    assert cfg_a["sweep"]["fingerprint_init_modules"] is not cfg_b["sweep"]["fingerprint_init_modules"]
    cfg_a["sweep"]["fingerprint_init_modules"]["module2"] = "extra.pt"
    assert "module2" not in cfg_b["sweep"]["fingerprint_init_modules"]


def test_fingerprint_init_modules_absent_when_none_or_empty() -> None:
    """generate(..., fingerprint_init_modules=None|{}) must not touch the sweep block."""
    cfg_none = gen_cfg.generate(BASE, 0, satbudget=False, sweep=True, first_seed=0, fingerprint_init_modules=None)
    assert "fingerprint_init_modules" not in cfg_none["sweep"]
    cfg_empty = gen_cfg.generate(BASE, 0, satbudget=False, sweep=True, first_seed=0, fingerprint_init_modules={})
    assert "fingerprint_init_modules" not in cfg_empty["sweep"]


def test_cli_roundtrip_fingerprint_init_modules_json(tmp_path: Path) -> None:
    """(d)-analogue: CLI 10th arg JSON string round-trips into sweep.fingerprint_init_modules,
    merged alongside sweep.enabled from the sweep=1 flag."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(
        ["residual_mlp", "3", str(out), "0", "1", "0", "", "", "", '{"module1": "canon.pt"}']
    )
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert cfg["sweep"]["enabled"] is True
    assert cfg["sweep"]["fingerprint_init_modules"] == {"module1": "canon.pt"}


def test_cli_no_tenth_arg_backward_compat(tmp_path: Path) -> None:
    """Omitting the 10th arg entirely must work and add no fingerprint_init_modules key."""
    out = tmp_path / "cfg.yaml"
    rc = gen_cfg.main(["residual_mlp", "0", str(out), "0", "1", "0"])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert "fingerprint_init_modules" not in cfg["sweep"], f"must be absent when 10th arg omitted: {cfg}"
