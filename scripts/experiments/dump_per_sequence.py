# TRAC: Re-run seed-0 evaluation for every row WITH --per-sequence-out.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Re-run seed-0 evaluation for every row WITH --per-sequence-out.

Needed because no per-sequence ADE exists anywhere: `aggregate_stagewise` and
`run_baseline_suite` never pass `per_sequence_path`, and `case_ids` comes out empty. The
proxy metrics did NOT need this (they are already per-trajectory), but the ADE
cumulative-distribution and ADE-versus-duration figures do.

Seed 0 only. A CDF over 3214 sequences is representative, and three seeds would add
bands without changing what the figure says.

CHECKPOINT SAFETY. Loading the wrong weights here would silently produce a plausible
figure from the wrong model. Two guards:
  1. The satbudget rule is reproduced exactly (5 parametric baselines live under
     `{name}_satbudget/seed_*` and need `use_saturation_budget`; `residual_mlp` is
     exempt and trains on its default path).
  2. Every resolved checkpoint path is checked against the one recorded in the EXISTING
     eval JSON for that model. A mismatch aborts rather than writing a dump.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "src"))

OUT = WS / "artifacts" / "per_sequence"
DETERMINISTIC = {"prior_only", "minimum_jerk", "kalman"}
SATBUDGET = {"trajectron_pp_strict", "trajectron_pp_native", "mtrajrec_strict",
             "mtrajrec_native", "transformer_interp"}
BASELINES = ["prior_only", "minimum_jerk", "kalman", "residual_mlp",
             "trajectron_pp_strict", "trajectron_pp_native", "mtrajrec_strict",
             "mtrajrec_native", "transformer_interp"]
STAGES = ["module1_stage1", "module12_stage2_geometric", "module123_stage3",
          "full_cascade_finetune", "full_cascade_finetune_projected_cold",
          "full_cascade_finetune_projected_ce_cold"]


def _recorded_ckpt(directory: Path, name: str, seed_tag: str = "seed_0") -> str | None:
    """Return the recorded checkpoint path from an existing eval JSON, if present.

    Args:
        directory: Directory containing saved evaluation JSON records.
        name: Model or baseline name stem.
        seed_tag: Seed suffix tag checked before the unseeded filename.

    Returns:
        Checkpoint path string from ``notes.checkpoint_path``, or ``None`` if absent.
    """
    for cand in (directory / f"{name}_{seed_tag}_test.json",
                 directory / f"{name}_test.json"):
        if cand.exists():
            return (json.loads(cand.read_text()).get("notes") or {}).get("checkpoint_path")
    return None


def main() -> None:
    """Run seed-0 evaluation with per-sequence dumps for requested baselines and stages."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these row names")
    args = ap.parse_args()

    from evaluate import run_evaluation
    from trac.utils import load_yaml
    import aggregate_stagewise as ag

    OUT.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []

    for name in BASELINES:
        if args.only and name not in args.only:
            continue
        cfg_path = WS / "configs" / "experiments" / f"{name}.yaml"
        if not cfg_path.exists():
            skipped.append((name, "no config")); continue
        cfg = load_yaml(str(cfg_path))
        cfg["_config_path"] = str(cfg_path)
        cfg["batch_size"] = min(int(cfg.get("batch_size", 32)), 32)

        if name not in DETERMINISTIC:
            suffix = "_satbudget" if name in SATBUDGET else ""
            ckpt = WS / "artifacts" / "train" / f"{name}{suffix}" / "seed_0" / "checkpoint.pt"
            if not ckpt.exists():
                skipped.append((name, f"no {ckpt}")); continue
            if name in SATBUDGET:
                cfg["use_saturation_budget"] = True
            cfg["checkpoint_path"] = str(ckpt)
            rec = _recorded_ckpt(WS / "artifacts" / "baselines", name)
            if rec and Path(rec).resolve() != ckpt.resolve():
                raise SystemExit(
                    f"[abort] {name}: resolved checkpoint {ckpt} does not match the one "
                    f"the existing eval used ({rec}). Refusing to dump from a different "
                    f"model than the published numbers came from.")
        print(f"[per-seq] {name}", flush=True)
        run_evaluation(cfg, device=None, dataset_root="artifacts/", split=args.split,
                       per_sequence_path=OUT / f"{name}_{args.split}.json")
        done.append(name)

    for key in STAGES:
        if args.only and key not in args.only:
            continue
        spec = next((s for s in list(ag.ABLATION_STAGES) + [
            ag.PROJECTED_STAGE, ag.PROJECTED_COLD_STAGE, ag.PROJECTED_COLD_CE_STAGE]
            if s.key == key), None)
        if spec is None:
            skipped.append((key, "no StageSpec")); continue
        seed_dir = WS / "artifacts" / "train" / spec.train_dir / "seed_0"
        if not (seed_dir / "checkpoint.pt").exists():
            skipped.append((key, "no seed_0 checkpoint")); continue
        cfg = ag.build_seed_eval_config(seed_dir, spec, args.split)
        print(f"[per-seq] {key}", flush=True)
        run_evaluation(cfg, device=None, dataset_root="artifacts/", split=args.split,
                       per_sequence_path=OUT / f"{key}_{args.split}.json")
        done.append(key)

    print(f"\ndumped {len(done)} rows -> {OUT}")
    for s in skipped:
        print(f"  SKIPPED {s[0]}: {s[1]}")


if __name__ == "__main__":
    main()
