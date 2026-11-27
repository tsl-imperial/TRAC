#!/usr/bin/env python3
# TRAC: Generate a per-seed dispatcher config (seed, optional satbudget + sweep block,.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Generate a per-seed dispatcher config (seed, optional satbudget + sweep block,
optional init_modules checkpoint mapping).

Called by run_phase4_baselines_multigpu.sh during config generation and unit-tested
directly, so the sweep-block injection is real code rather than an untested embedded
heredoc.

Usage:
  _gen_seed_config.py <name> <seed> <out_path> <satbudget:0|1> <sweep:0|1> <first_seed> [init_modules_json] [model_json] [constraint_weights_json] [fingerprint_init_modules_json]

The optional seventh argument is a JSON object mapping module prefix strings to
checkpoint paths (e.g. '{"module1":"a.pt"}'). Pass "", "{}", or "null" (or omit the
argument entirely) for no init_modules injection.

The optional eighth argument is a JSON object written verbatim to the config's top-level
model block (e.g. '{"hidden_dim":128}'), used to build a submodule at an explicit locked
capacity without setting use_saturation_budget. Pass "", "{}", or "null" (or omit it)
for no model block. Because model_json is the eighth positional argument and
init_modules_json is the seventh, a caller that wants a model block but NO init_modules
must pass the seventh argument as one of the sentinels "", "{}", or "null" so the eighth
lands in the right slot. Dropping the seventh would silently shift the model block into
the init_modules slot.

The optional ninth argument is a JSON object of locked stage-3 constraint-loss weights
(e.g. '{"equality_weight": 10.0, "inequality_weight": 1.0, "deviation_weight": 1.0}'),
merged into the config's constraint_loss block (weights win over the base config,
non-weight keys like v_max are preserved). The Module 3 dispatcher passes the lock from
configs/calibration/constraint_weights.yaml here. Same sentinel convention and same
positional-shift caveat as the earlier optional arguments.

The optional tenth argument is a JSON object mapping module prefix strings to checkpoint
paths, written to config["sweep"]["fingerprint_init_modules"] (merged into any injected
sweep block, never clobbering sweep.enabled/first_seed). train.py's sweep-entry validity
key folds this INSTEAD of init_modules when present. The Module 4 dispatcher uses this to
pin the sweep validity key to ONE canonical upstream checkpoint (seed 0's stage-3 output)
while each seed's init_modules still points at its OWN per-seed stage-3 checkpoint --
sweep-entry validity means "the checkpoint that produced the sweep is unchanged", which is
a different question from "what does this seed warm-start from". Same sentinel convention
and same positional-shift caveat as the earlier optional arguments.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import yaml


def generate(
    base: dict,
    seed: int,
    *,
    satbudget: bool,
    sweep: bool,
    first_seed: int,
    init_modules: dict | None = None,
    model_block: dict | None = None,
    constraint_weights: dict | None = None,
    fingerprint_init_modules: dict | None = None,
) -> dict:
    """Return the per-seed config derived from ``base``.

    Sets the seed, optionally flags ``use_saturation_budget``, and optionally injects a
    ``sweep`` block. ``first_seed`` (= SEEDS[0]) is stored so train.py's sweeping-seed
    detection aligns with the dispatcher's Phase A, so seed 0 sweeps and later seeds
    inherit regardless of the base config's own seed.

    When ``init_modules`` is a non-empty mapping it is written to the top level of the
    returned config as a freshly constructed dict so that two configs generated from the
    same base do not share the same nested object. When ``init_modules`` is None or
    empty, no ``init_modules`` key is added (backward compatible).

    When ``model_block`` is a non-empty mapping it is written to the top-level ``model``
    key as a freshly constructed dict (same independence reasoning as ``init_modules``),
    which builds the submodule at an explicit locked capacity without setting
    ``use_saturation_budget``. When None or empty, no ``model`` key is added.

    When ``constraint_weights`` is a non-empty mapping its keys are merged over the
    base config's ``constraint_loss`` block into a freshly constructed dict (weights
    win, other keys such as the bounds are preserved). When None or empty, the
    ``constraint_loss`` block is left untouched.

    When ``fingerprint_init_modules`` is a non-empty mapping it is merged into the
    ``sweep`` block as ``fingerprint_init_modules`` (creating the block if ``sweep`` was
    False), so train.py's sweep-entry validity key folds THIS mapping instead of
    ``init_modules``. Existing sweep keys (``enabled``, ``first_seed``) are preserved,
    never clobbered. When None or empty, no such key is added (backward compatible).

    Args:
        base: Base experiment configuration dictionary.
        seed: Random seed to assign to the generated config.
        satbudget: Whether to set ``use_saturation_budget: True``.
        sweep: Whether to inject the ``sweep`` block.
        first_seed: First seed in the dispatcher sequence stored as ``sweep.first_seed``.
        init_modules: Optional mapping of module prefix to warm-start checkpoint path.
        model_block: Optional explicit ``model`` configuration override mapping.
        constraint_weights: Optional locked constraint-loss weight overrides.
        fingerprint_init_modules: Optional canonical checkpoint mapping folded into the
            sweep validity fingerprint instead of ``init_modules``.

    Returns:
        Derived per-seed configuration dictionary.
    """
    cfg = copy.copy(base)
    cfg["seed"] = seed
    if satbudget:
        cfg["use_saturation_budget"] = True
    if sweep:
        cfg["sweep"] = {"enabled": True, "first_seed": first_seed}
    if init_modules:
        cfg["init_modules"] = copy.deepcopy(init_modules)
    if model_block:
        cfg["model"] = copy.deepcopy(model_block)
    if constraint_weights:
        merged = dict(cfg.get("constraint_loss") or {})
        merged.update({key: float(value) for key, value in constraint_weights.items()})
        cfg["constraint_loss"] = merged
    if fingerprint_init_modules:
        cfg["sweep"] = dict(cfg.get("sweep") or {})
        cfg["sweep"]["fingerprint_init_modules"] = copy.deepcopy(fingerprint_init_modules)
    return cfg


def main(argv: list[str] | None = None) -> int:
    """Parse positional CLI arguments and write the generated per-seed YAML config.

    Args:
        argv: Optional positional CLI argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status code (0 on success).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    name, seed_s, out = argv[0], argv[1], argv[2]
    satbudget = argv[3] == "1"
    sweep = argv[4] == "1"
    first_seed = int(argv[5])
    init_modules: dict | None = None
    if len(argv) >= 7 and argv[6] not in ("", "{}", "null"):
        init_modules = json.loads(argv[6])
    model_block: dict | None = None
    if len(argv) >= 8 and argv[7] not in ("", "{}", "null"):
        model_block = json.loads(argv[7])
    constraint_weights: dict | None = None
    if len(argv) >= 9 and argv[8] not in ("", "{}", "null"):
        constraint_weights = json.loads(argv[8])
    fingerprint_init_modules: dict | None = None
    if len(argv) >= 10 and argv[9] not in ("", "{}", "null"):
        fingerprint_init_modules = json.loads(argv[9])
    base = yaml.safe_load(Path(f"configs/experiments/{name}.yaml").read_text())
    cfg = generate(
        base,
        int(seed_s),
        satbudget=satbudget,
        sweep=sweep,
        first_seed=first_seed,
        init_modules=init_modules,
        model_block=model_block,
        constraint_weights=constraint_weights,
        fingerprint_init_modules=fingerprint_init_modules,
    )
    Path(out).write_text(yaml.safe_dump(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
