#!/usr/bin/env python
# TRAC: Evaluate every seed of each cascade stage and aggregate them into the stagewise.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Evaluate every seed of each cascade stage and aggregate them into the stagewise
ablation record the paper's cascade-progression table and figure read.

This replaces the hand-written stub that previously sat at
``artifacts/ablations/comparison.json`` (three records carrying literal ade_xy
values of 1.0 / 2.0 / 3.0). the retired ablation-suite script only ever aggregated
the three interaction-GRAPH candidates and is deprecated; it never covered the
cascade progression.

Two jobs, deliberately in one script so the aggregate can never be assembled from
records nobody can trace:

1. Per-seed evaluation. The multi-GPU dispatchers evaluate seed_0 only (fast
   promote/warm-start turnaround), so stages 3 and 4 had a single-seed number
   while the baselines already reported 3-seed means. Mixing those in one table is
   not defensible, so every seed is evaluated here.
2. Aggregation into per-stage mean/std over seeds, preserving the additive depth
   the rest of the pipeline emits (per_class, per_scene_type, physics_metrics,
   runtime_metrics, proxy_metrics).

Usage::

    PYTHONPATH=src python3 scripts/aggregate_stagewise.py --split test --data-root artifacts/

Design notes worth knowing before editing:

* **Eval configs are built from each seed's own training config**, not from the
  ``configs/experiments/*_{split}.yaml`` surfaces. Those surfaces carry a dead
  ``checkpoint_path: checkpoints/<stage>/checkpoint.pt`` (repo-root ``checkpoints/``
  holds no such file) and do not necessarily carry the locked capacity the
  checkpoint was trained under, which would fail the strict ``load_state_dict``.
  Rebuilding from ``seed_<n>/config.yaml`` is what the dispatcher post-step already
  does; this mirrors it.
* **Stages are keyed explicitly, never by ``model_name``.** The stage-4 training
  config declares ``model_name: module123_stage3`` with ``stage: stage4`` (the
  architecture is the same cascade; the stage selects the objective), so the
  existing ``full_cascade_finetune_val.json`` and ``module123_stage3_val.json``
  both carry ``model_name == "module123_stage3"`` and are distinguishable only by
  filename. ``build_model_from_config`` and ``_forward_batch`` treat all four
  cascade names identically, so this script overrides ``model_name`` to the stage
  key to make each record self-identifying.
* **Batch size is capped at 32 for eval.** The committed training batch (128 for
  module123_stage3) runs evaluate.py out of GPU memory: the BiLSTM pad-packed
  unpack allocates a dense tensor sized by the longest sequence, and long crossings
  co-batch with shuffle off (~41 GiB peak on a 24 GiB card). Batch size does not
  change eval metrics, only memory and speed.
* **Projection applies only at the end of Stage 4** (operator decision,
  2026-08-04). The ablation is entirely unprojected; the projected Stage 4 row is
  an additional headline row, produced with ``--include-projected``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "src"))

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import run_evaluation  # noqa: E402

from trac.utils import dump_json  # noqa: E402

import yaml  # noqa: E402

SCHEMA_VERSION = "2.0.0"

# Eval-only memory cap; see module docstring.
EVAL_BATCH_CAP = 32


@dataclass(frozen=True)
class StageSpec:
    """One row of the cascade-progression table.

    ``key`` is the canonical identity: it names the output eval JSONs, the record's
    ``model_name``, and the row in the aggregate. ``train_dir`` is the directory
    under ``artifacts/train/`` holding ``seed_*/checkpoint.pt``.
    """

    key: str
    train_dir: str
    label: str
    projected: bool = False
    # Projection regime, written explicitly into the eval config so a stage is not
    # dependent on model-name suffix parsing. `init` is where IPOPT starts,
    # `target` is what the objective is measured against; they are independent.
    projection_init: str = "model"
    projection_target: str = "model"
    # Per-channel control-effort weights on the projection objective. Default 0.0 is an
    # exact no-op, so every stage that does not opt in reproduces byte-identically and
    # existing artifacts stay valid. Selected values live on the `_ce` stages only.
    control_effort_weight_accel: float = 0.0
    control_effort_weight_yaw: float = 0.0


# The four unprojected ablation rows, in cascade order, plus the projected Stage 4
# headline row which is opt-in via --include-projected.
ABLATION_STAGES: tuple[StageSpec, ...] = (
    StageSpec("module1_stage1", "module1_stage1", "Module 1"),
    StageSpec("module12_stage2_geometric", "module12_stage2_geometric", "Module 1+2"),
    StageSpec("module123_stage3", "module123_stage3", "Module 1+2+3"),
    StageSpec("full_cascade_finetune", "full_cascade_finetune", "Joint fine-tune"),
)

PROJECTED_STAGE = StageSpec(
    "full_cascade_finetune_projected",
    "full_cascade_finetune",
    "Joint fine-tune + projection",
    projected=True,
)

# The cold-start counterpart of PROJECTED_STAGE. Same weights, same objective target
# (the cascade output); the only difference is that the NLP starts from the route
# prior instead of the cascade output. The `_cold` suffix on the stage key is what
# selects that in scripts/evaluate.py, so no extra config plumbing is needed.
#
# Running it as a stage means the warm-start comparison gets the same treatment as
# every other row: all three seeds, full metrics, and solver iteration counts --
# which the standalone comparison script only ever produced for one seed.
PROJECTED_COLD_STAGE = StageSpec(
    "full_cascade_finetune_projected_cold",
    "full_cascade_finetune",
    "Joint fine-tune + projection (cold start)",
    projected=True,
    projection_init="prior",
)

# Smoothed start: low-pass the cascade output until it is near the feasible set, then
# solve. Sits between warm (starts far outside the bounds, deep in the wrong basin)
# and cold (starts feasible but throws away everything the cascade learned).
# The HEADLINE row as of 2026-08-06: cold start plus the selected per-channel
# control-effort weights. Separate key from PROJECTED_COLD_STAGE deliberately, so the
# unregularised cold artifacts that carry the regime comparison are not overwritten.
#
# Weights selected on val by Jensen-Shannon divergence between the projected and
# ground-truth per-step control distributions, then confirmed jointly (the pair was
# never measured together until then). Joint beat both single-channel cells on every
# practical metric. See MEMORY/2026-08-06-control-effort-weight-selection.md.
PROJECTED_COLD_CE_STAGE = StageSpec(
    "full_cascade_finetune_projected_ce_cold",
    "full_cascade_finetune",
    "Joint fine-tune + projection (cold, control-effort)",
    projected=True,
    projection_init="prior",
    control_effort_weight_accel=3.0,
    control_effort_weight_yaw=0.5,
)

PROJECTED_SMOOTHED_STAGE = StageSpec(
    "full_cascade_finetune_projected_smoothed",
    "full_cascade_finetune",
    "Joint fine-tune + projection (smoothed start)",
    projected=True,
    projection_init="smoothed",
)

# Two-stage: minimise JERK from the route prior under the same constraints to get a
# provably feasible seed, then run the normal distance-to-cascade solve from there.
# Unlike `smoothed`, whose low-pass only approximately respects the bounds, this seed
# is a genuine solution of the same feasible set, so stage B starts strictly inside it.
PROJECTED_MINJERK_STAGE = StageSpec(
    "full_cascade_finetune_projected_minjerk",
    "full_cascade_finetune",
    "Joint fine-tune + projection (min-jerk seed)",
    projected=True,
    projection_init="minjerk",
)

# CONTROL: project the bare route prior instead of the cascade output. Isolates what
# the learned cascade contributes -- if the feasible trajectory nearest the prior
# scores like the one nearest the cascade output, the cascade adds nothing that
# survives feasibility enforcement. Uses the Stage-4 checkpoint only because the
# harness needs a model to run; the projected result depends on the prior alone.
PROJECTED_PRIOR_TARGET_STAGE = StageSpec(
    "full_cascade_finetune_projected_priortarget",
    "full_cascade_finetune",
    "Route prior + projection (control)",
    projected=True,
    projection_init="prior",
    projection_target="prior",
)


def _is_trained_ckpt(path: Path) -> bool:
    """Return whether a checkpoint exists and carries an ``epoch`` key.

    ``checkpoint.pt`` is the trained-completion marker, written only by the final
    copy in train.py; a crashed run leaves ``checkpoint_init.pt`` and no
    ``checkpoint.pt``. Every dispatcher gates on this predicate and so does
    ``run_baseline_suite._is_trained_ckpt``; keep them consistent.

    Args:
        path: Path to the candidate checkpoint file.

    Returns:
        True only if the checkpoint exists, loads cleanly, and contains ``"epoch"``.
    """
    if not path.exists():
        return False
    try:
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(payload, dict) and "epoch" in payload
    except Exception as exc:  # noqa: BLE001 - a corrupt checkpoint is "not trained"
        print(f"[stagewise] unreadable checkpoint {path}: {exc}", flush=True)
        return False


def build_seed_eval_config(seed_dir: Path, stage: StageSpec, split: str) -> dict[str, Any]:
    """Build an evaluation config derived from a seed's saved training ``config.yaml``.

    Args:
        seed_dir: Seed training directory containing ``config.yaml`` and ``checkpoint.pt``.
        stage: ``StageSpec`` identifying the stage key and projection settings.
        split: Dataset split to evaluate (e.g. ``"val"`` or ``"test"``).

    Returns:
        Evaluation configuration dictionary ready for ``run_evaluation``.
    """
    config_path = seed_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{seed_dir} has no config.yaml; cannot reconstruct the model the checkpoint "
            f"was trained under. Evaluating from a generic config risks a capacity mismatch."
        )
    config = yaml.safe_load(config_path.read_text())

    # Drop training-only blocks. init_modules is a warm-start instruction that would
    # overwrite the trained weights we are about to load; sweep is inert at eval but
    # its presence has gated behaviour elsewhere.
    config.pop("sweep", None)
    config.pop("init_modules", None)

    config["checkpoint_path"] = str(seed_dir / "checkpoint.pt")
    config["split"] = split
    config["model_name"] = stage.key
    config["batch_size"] = min(int(config.get("batch_size", EVAL_BATCH_CAP)), EVAL_BATCH_CAP)
    config["_config_path"] = str(config_path)
    if stage.projected:
        config["use_projection"] = True
        config["projection"] = {
            "enabled": True,
            "init": stage.projection_init,
            "target": stage.projection_target,
            # Written unconditionally: 0.0 is the exact no-op the projector already
            # documents, so unregularised stages are unchanged, and the weights are
            # recorded in the eval config rather than being implicit in the stage key.
            "control_effort_weight_accel": stage.control_effort_weight_accel,
            "control_effort_weight_yaw": stage.control_effort_weight_yaw,
        }
    return config


def _mean_std(values: list[float]) -> tuple[float | None, float | None, int]:
    """Compute sample mean and standard deviation over finite values.

    Safety proxies legitimately emit ``inf`` (min TTC / PET when no conflict occurs
    in a scene). Propagating that poisons a whole table cell to ``inf``; silently
    dropping it hides how many seeds contributed. So drop and report the count, and
    let the caller surface it.

    Args:
        values: Numeric values collected across seeds.

    Returns:
        Tuple of ``(mean, std, dropped_count)``, where ``mean`` and ``std`` are
        ``None`` when no finite values are present.
    """
    finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    dropped = len(values) - len(finite)
    if not finite:
        return None, None, dropped
    mean = sum(finite) / len(finite)
    if len(finite) == 1:
        return mean, 0.0, dropped
    var = sum((v - mean) ** 2 for v in finite) / (len(finite) - 1)
    return mean, math.sqrt(var), dropped


def aggregate_nested(records: list[dict[str, Any]], key: str) -> tuple[dict, dict, dict]:
    """Recursively compute mean and standard deviation of a nested metric block across seeds.

    Handles the arbitrarily-nested shapes the eval schema emits, e.g.
    ``proxy_metrics.emissions.error.per_class.<class_id>.co2_proxy``.

    Args:
        records: List of per-seed evaluation record dicts.
        key: Top-level block key to extract and aggregate (e.g. ``"metrics"``).

    Returns:
        Tuple of ``(mean_dict, std_dict, dropped_nonfinite_counts_dict)``.
    """
    blocks = [rec.get(key) or {} for rec in records]
    return _aggregate_dicts([b for b in blocks if isinstance(b, dict)])


def _aggregate_dicts(blocks: list[dict]) -> tuple[dict, dict, dict]:
    """Recursively aggregate a list of similarly structured metric dictionaries.

    Args:
        blocks: List of per-seed nested dictionaries.

    Returns:
        Tuple of ``(mean_out, std_out, dropped_out)`` dictionaries.
    """
    mean_out: dict[str, Any] = {}
    std_out: dict[str, Any] = {}
    dropped_out: dict[str, Any] = {}
    if not blocks:
        return mean_out, std_out, dropped_out

    all_keys: list[str] = []
    for block in blocks:
        for k in block:
            if k not in all_keys:
                all_keys.append(k)

    for k in all_keys:
        values = [b[k] for b in blocks if k in b]
        if all(isinstance(v, dict) for v in values):
            m, s, d = _aggregate_dicts(values)
            mean_out[k], std_out[k] = m, s
            if d:
                dropped_out[k] = d
            continue
        numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not numeric:
            continue
        m, s, d = _mean_std(numeric)
        if m is None:
            # Every seed was non-finite. Record it rather than dropping the key, so a
            # downstream table shows a hole instead of silently omitting the row.
            mean_out[k], std_out[k], dropped_out[k] = None, None, d
            continue
        mean_out[k], std_out[k] = m, s
        if d:
            dropped_out[k] = d
    return mean_out, std_out, dropped_out


def evaluate_stage(
    stage: StageSpec,
    *,
    split: str,
    train_root: Path,
    eval_dir: Path,
    data_root: str | None,
    device: str | None,
) -> dict[str, Any] | None:
    """Evaluate every trained seed of one stage and write its seed-aggregated record.

    Args:
        stage: ``StageSpec`` defining the stage key, training dir, and projection flags.
        split: Dataset split to evaluate on.
        train_root: Root directory containing per-stage training subdirectories.
        eval_dir: Directory where per-seed and aggregated eval JSONs are written.
        data_root: Optional dataset artifact root override.
        device: Optional Torch device override string.

    Returns:
        Aggregated stage record dictionary, or ``None`` if no trained seeds exist.
    """
    stage_dir = train_root / stage.train_dir
    seed_dirs = sorted(stage_dir.glob("seed_*")) if stage_dir.exists() else []
    if not seed_dirs:
        print(f"[stagewise] {stage.key}: no seed dirs under {stage_dir}; SKIPPING", flush=True)
        return None

    per_seed: list[dict[str, Any]] = []
    used: list[str] = []
    skipped: list[str] = []
    for seed_dir in seed_dirs:
        ckpt = seed_dir / "checkpoint.pt"
        if not _is_trained_ckpt(ckpt):
            reason = "missing epoch key (untrained/init)" if ckpt.exists() else "does not exist"
            print(f"[stagewise] {stage.key}/{seed_dir.name}: skip, checkpoint.pt {reason}", flush=True)
            skipped.append(seed_dir.name)
            continue

        config = build_seed_eval_config(seed_dir, stage, split)
        out_path = eval_dir / f"{stage.key}_{seed_dir.name}_{split}.json"
        print(f"[stagewise] {stage.key}/{seed_dir.name} -> {out_path.name}", flush=True)
        record = run_evaluation(
            config,
            output_path=out_path,
            device=device,
            dataset_root=data_root,
            split=split,
        )
        payload = record.to_dict()

        # The record must name the checkpoint we intended. A mismatch means the eval
        # config was rewritten underneath us and the number is not this seed's.
        written_ckpt = (payload.get("notes") or {}).get("checkpoint_path")
        if written_ckpt and Path(written_ckpt).resolve() != ckpt.resolve():
            raise RuntimeError(
                f"{stage.key}/{seed_dir.name}: eval record names checkpoint {written_ckpt!r} "
                f"but this seed's checkpoint is {ckpt}. Refusing to aggregate a record that "
                f"cannot be traced to the weights it claims to score."
            )
        if payload.get("split") != split:
            raise RuntimeError(
                f"{stage.key}/{seed_dir.name}: eval record reports split {payload.get('split')!r}, "
                f"expected {split!r}. Refusing to aggregate a mislabelled split."
            )
        per_seed.append(payload)
        used.append(seed_dir.name)

    if not per_seed:
        print(f"[stagewise] {stage.key}: no trained seeds; SKIPPING", flush=True)
        return None

    mean_metrics, std_metrics, dropped_metrics = aggregate_nested(per_seed, "metrics")
    record: dict[str, Any] = {
        "model_name": stage.key,
        "label": stage.label,
        "projected": stage.projected,
        "split": split,
        "num_seeds": len(per_seed),
        "seeds_used": used,
        "seeds_skipped": skipped,
        # `metrics` mirrors `mean` because every downstream consumer
        # (the retired figure and ablation table printers) reads
        # `record["metrics"]`. `mean`/`std` carry the seed statistics.
        "metrics": mean_metrics,
        "mean": mean_metrics,
        "std": std_metrics,
        "per_seed": per_seed,
    }
    if dropped_metrics:
        record["nonfinite_dropped"] = {"metrics": dropped_metrics}

    for block in ("per_class", "per_scene_type", "physics_metrics", "runtime_metrics", "proxy_metrics"):
        mean_block, std_block, dropped_block = aggregate_nested(per_seed, block)
        if mean_block:
            record[block] = mean_block
            record.setdefault("std_blocks", {})[block] = std_block
        if dropped_block:
            record.setdefault("nonfinite_dropped", {})[block] = dropped_block

    # Also publish the aggregate at the canonical per-stage path. The dispatcher
    # post-step writes a SINGLE-SEED record here (it evaluates seed_0 only), and
    # paper-revision/claim_to_evidence.md cites this path, so overwriting it with the
    # seed-aggregated record is the point: it replaces a one-seed number with the
    # 3-seed mean at the address the evidence map already resolves. The shape stays a
    # superset of the single-record schema, `metrics` is present for every existing
    # consumer, with `mean`/`std`/`per_seed` added.
    stage_path = eval_dir / f"{stage.key}_{split}.json"
    dump_json(stage_path, record)
    print(f"[stagewise] {stage.key}: aggregate over {len(per_seed)} seed(s) -> {stage_path.name}", flush=True)
    return record


def build_comparison(records: list[dict[str, Any]], split: str) -> dict[str, Any]:
    """Assemble the stagewise comparison artifact including the lowest-ADE winner.

    Args:
        records: List of per-stage aggregated evaluation record dicts.
        split: Dataset split label for the comparison artifact.

    Returns:
        Comparison payload dictionary matching ``SCHEMA_VERSION``.
    """
    unprojected = [r for r in records if not r.get("projected")]
    pool = unprojected or records
    winner = min(
        (r for r in pool if isinstance(r.get("metrics", {}).get("ade_xy"), (int, float))),
        key=lambda r: r["metrics"]["ade_xy"],
        default=None,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "num_records": len(records),
        "records": records,
        "winner": winner["model_name"] if winner else None,
        "winner_ade_xy": winner["metrics"]["ade_xy"] if winner else None,
    }


def print_table(records: list[dict[str, Any]]) -> None:
    """Print a summary table of stagewise ADE, FDE, and miss-rate metrics.

    Args:
        records: List of per-stage aggregated evaluation record dicts.
    """
    header = f"{'Stage':<34} | {'seeds':<5} | {'ADE':<16} | {'FDE':<10} | {'miss@1m':<8}"
    print(header)
    print("-" * len(header))
    for rec in records:
        mean, std = rec.get("mean", {}), rec.get("std", {})
        ade, ade_s = mean.get("ade_xy"), std.get("ade_xy")
        ade_str = f"{ade:.4f} +/- {ade_s:.4f}" if isinstance(ade, float) and isinstance(ade_s, float) else "N/A"
        fde = mean.get("fde_xy")
        fde_str = f"{fde:.2e}" if isinstance(fde, float) else "N/A"
        miss = mean.get("miss_at_1m")
        miss_str = f"{miss:.4f}" if isinstance(miss, float) else "N/A"
        print(f"{rec['model_name']:<34} | {rec['num_seeds']:<5} | {ade_str:<16} | {fde_str:<10} | {miss_str:<8}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the stagewise cascade ablation aggregator.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Aggregate the cascade-progression ablation across seeds")
    parser.add_argument("output", nargs="?", default="artifacts/ablations/comparison.json")
    parser.add_argument("--split", required=True, help="Dataset split to evaluate on (val or test)")
    parser.add_argument("--data-root", default=None, help="Dataset root directory")
    parser.add_argument("--train-root", default="artifacts/train", help="Root holding <stage>/seed_*/")
    parser.add_argument("--eval-dir", default="artifacts/eval", help="Where per-seed eval JSONs are written")
    parser.add_argument("--device", default=None, help="Device override (e.g. cpu, cuda:0)")
    parser.add_argument(
        "--include-projected",
        action="store_true",
        help="Additionally evaluate the projected Stage 4 headline row (CasADi NLP; requires casadi)",
    )
    parser.add_argument(
        "--include-projected-cold",
        action="store_true",
        help=(
            "Additionally evaluate the cold-started projection (same objective, NLP "
            "initialised from the route prior). Pair with --include-projected to get "
            "the warm-start comparison across all seeds."
        ),
    )
    parser.add_argument(
        "--include-projected-ce-cold",
        action="store_true",
        help=(
            "Additionally evaluate the HEADLINE row: cold start plus the selected "
            "per-channel control-effort weights (accel 3.0, yaw 0.5). Writes to its own "
            "`_ce_cold` keys, so it does not overwrite the unregularised cold artifacts."
        ),
    )
    parser.add_argument(
        "--include-projected-smoothed",
        action="store_true",
        help="Additionally evaluate the smoothed-start projection (low-passed cascade output as x0)",
    )
    parser.add_argument(
        "--include-projected-minjerk",
        action="store_true",
        help=(
            "Additionally evaluate the two-stage regime: minimise jerk from the route "
            "prior under the same constraints, then project onto the cascade output"
        ),
    )
    parser.add_argument(
        "--include-prior-projected",
        action="store_true",
        help=(
            "Additionally evaluate the CONTROL: project the route prior itself "
            "(objective target = prior), isolating the learned cascade's contribution"
        ),
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        metavar="KEY",
        help="Restrict to these stage keys (default: all four ablation stages)",
    )
    return parser.parse_args()


def main() -> int:
    """Evaluate all requested cascade stages across seeds and write the comparison JSON.

    Returns:
        Process exit status code (0 on success).
    """
    args = parse_args()
    # An explicit --split is mandatory: a config's own `split` is the TRAINING split,
    # so defaulting it would silently score train while labelling it val.
    stages = list(ABLATION_STAGES)
    if args.include_projected:
        stages.append(PROJECTED_STAGE)
    if args.include_projected_cold:
        stages.append(PROJECTED_COLD_STAGE)
    if args.include_projected_ce_cold:
        stages.append(PROJECTED_COLD_CE_STAGE)
    if args.include_projected_smoothed:
        stages.append(PROJECTED_SMOOTHED_STAGE)
    if args.include_projected_minjerk:
        stages.append(PROJECTED_MINJERK_STAGE)
    if args.include_prior_projected:
        stages.append(PROJECTED_PRIOR_TARGET_STAGE)
    if args.stages:
        wanted = set(args.stages)
        unknown = wanted - {s.key for s in stages}
        if unknown:
            raise SystemExit(f"[stagewise] unknown stage key(s): {sorted(unknown)}")
        stages = [s for s in stages if s.key in wanted]

    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_root = Path(args.train_root)

    records: list[dict[str, Any]] = []
    for stage in stages:
        record = evaluate_stage(
            stage,
            split=args.split,
            train_root=train_root,
            eval_dir=eval_dir,
            data_root=args.data_root,
            device=args.device,
        )
        if record is not None:
            records.append(record)

    if not records:
        raise SystemExit(
            "[stagewise] no stage produced a record; refusing to write an empty comparison "
            "that would look like a completed aggregation."
        )

    comparison = build_comparison(records, args.split)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(output, comparison)

    print()
    print_table(records)
    print()
    print(f"[stagewise] wrote {output} (split={args.split}, {len(records)} stages)")
    missing = [s.key for s in stages if s.key not in {r["model_name"] for r in records}]
    if missing:
        print(f"[stagewise] WARNING: no record for {missing} -- the table is INCOMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
