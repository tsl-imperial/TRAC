#!/usr/bin/env python3
# TRAC: Lock the Module-2 GNN-architecture selection from TRAINED checkpoints only (US-008 / D5).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Lock the Module-2 GNN-architecture selection from TRAINED checkpoints only (US-008 / D5).

Phase 6 part 1 trains the three Stage-2 graph candidates (geometric, ttc, dist) over three
seeds (0, 1, 2). Seed s of each candidate warm-starts the corresponding frozen Module-1 seed.
The winner is the candidate with the LOWEST MEAN ADE over the three seeds,

    mean_ade(c) = mean over seeds of ADE(candidate c seed s)
    winner = argmin over candidates of mean_ade(c)

The per-seed paired delta over Module 1 is also computed and reported,

    delta(c, s) = ADE(M1 seed s) - ADE(candidate c seed s)
    mean_delta(c) = mean over seeds of delta(c, s)

Because every candidate is evaluated against the same set of Module-1 seeds, mean_delta(c)
equals a constant minus mean_ade(c), so argmax mean_delta and argmin mean_ade pick the same
winner. The delta is therefore an interpretability number (how much each candidate improves
over Module 1), not a separate ranking. Selecting over three seeds is more robust than the
old single-seed raw-ADE pick.

The locker NEVER selects from an untrained model. Every (candidate, seed) must present a
trained, epoch-bearing checkpoint AND an eval JSON, and every eval JSON must match both the
requested split and the per-seed checkpoint it was produced from, or the lock fails loud.

Usage:
  lock_gnn_selection.py --train-dir artifacts/train --eval-dir artifacts/eval --split val \
      --seeds 0,1,2 --output configs/calibration/module2_graph_selection.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

# Reuse the dispatchers' epoch-key gate so the locker cannot publish a selection that was
# derived from a crashed or never-trained checkpoint.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from promote_checkpoint import is_trained  # noqa: E402

# The three Stage-2 graph candidates, in canonical order. The iteration order is also the
# tie-break order, max() returns the first candidate at the maximal mean delta.
GRAPH_CANDIDATES = ["geometric", "ttc", "dist"]

# Fixed short -> graph_mode -> config mapping. This is the single source of truth for the
# winner_graph_mode and winner_config fields written into the lock artifact.
CANDIDATE_GRAPH_MODE = {
    "geometric": "geometric_static",
    "ttc": "spatiotemporal_ttc",
    "dist": "spatiotemporal_distance",
}
CANDIDATE_CONFIG = {
    "geometric": "configs/experiments/module12_stage2_geometric.yaml",
    "ttc": "configs/experiments/module12_stage2_spatiotemporal_ttc.yaml",
    "dist": "configs/experiments/module12_stage2_spatiotemporal_distance.yaml",
}

# Map each short candidate name to its training-dir basename. The dispatcher trains each
# candidate-seed into artifacts/train/module12_stage2_<cand_dir>/seed_<seed>/.
CANDIDATE_TRAIN_DIRNAME = {
    "geometric": "module12_stage2_geometric",
    "ttc": "module12_stage2_spatiotemporal_ttc",
    "dist": "module12_stage2_spatiotemporal_distance",
}

# Module-1 training-dir basename, used to resolve the per-seed M1 checkpoint each candidate
# seed warm-started from and to validate the M1 eval provenance.
M1_TRAIN_DIRNAME = "module1_stage1"


def parse_seeds(raw: str | list[int] | tuple[int, ...]) -> list[int]:
    """Parse a seed specification into a list of integers.

    Args:
        raw: Comma-separated seed string or iterable of integer seeds.

    Returns:
        List of parsed integer seeds.
    """
    if isinstance(raw, str):
        return [int(tok) for tok in raw.split(",") if tok.strip() != ""]
    return [int(s) for s in raw]


def _candidate_ckpt(train_dir: Path, candidate: str, seed: int) -> Path:
    """Resolve the per-seed checkpoint path for a Stage-2 GNN candidate.

    Args:
        train_dir: Root training directory.
        candidate: Short candidate name (e.g. ``"geometric"``, ``"ttc"``, ``"dist"``).
        seed: Seed index.

    Returns:
        Strict path to ``seed_<seed>/checkpoint.pt`` for the candidate.
    """
    return train_dir / CANDIDATE_TRAIN_DIRNAME[candidate] / f"seed_{seed}" / "checkpoint.pt"


def _m1_ckpt(train_dir: Path, seed: int) -> Path:
    """Resolve the per-seed Module-1 checkpoint path.

    Args:
        train_dir: Root training directory.
        seed: Seed index.

    Returns:
        Path to ``module1_stage1/seed_<seed>/checkpoint.pt``.
    """
    return train_dir / M1_TRAIN_DIRNAME / f"seed_{seed}" / "checkpoint.pt"


def _same_path(a: str | os.PathLike, b: str | os.PathLike) -> bool:
    """Check whether two filesystem paths refer to the same file after normalization.

    Args:
        a: First filesystem path.
        b: Second filesystem path.

    Returns:
        True if both paths resolve to the same real path.
    """
    return os.path.realpath(str(a)) == os.path.realpath(str(b))


def _read_ade(path: Path, *, expected_split: str, expected_ckpt: Path, what: str) -> float:
    """Read ``metrics.ade_xy`` from an eval JSON after validating split and provenance.

    Fails loud if the file is missing, the split does not match the requested split, the
    eval was produced from a different checkpoint than expected (stale eval reuse), or the
    ``ade_xy`` metric is absent.

    Args:
        path: Path to the evaluation JSON file.
        expected_split: Dataset split expected in the evaluation JSON.
        expected_ckpt: Checkpoint path expected in ``notes.checkpoint_path``.
        what: Human-readable label describing the evaluated model for error messages.

    Returns:
        Scalar ``ade_xy`` metric value as a float.
    """
    if not path.exists():
        raise SystemExit(
            f"[lock-gnn] REFUSE: missing eval JSON for {what} at {path}. "
            f"Train and evaluate first, then re-run the lock."
        )
    payload = json.loads(path.read_text())

    got_split = payload.get("split")
    if got_split != expected_split:
        raise SystemExit(
            f"[lock-gnn] REFUSE: eval JSON for {what} at {path} has split={got_split!r} "
            f"but the lock requested split={expected_split!r}. Re-evaluate on the requested "
            f"split, then re-run the lock."
        )

    got_ckpt = (payload.get("notes") or {}).get("checkpoint_path")
    if not got_ckpt or not _same_path(got_ckpt, expected_ckpt):
        raise SystemExit(
            f"[lock-gnn] REFUSE: eval JSON for {what} at {path} was produced from "
            f"checkpoint {got_ckpt!r}, not the expected {expected_ckpt}. This is a stale eval. "
            f"Re-evaluate the current checkpoint (or re-run the dispatcher with --force), then "
            f"re-run the lock."
        )

    metrics = payload.get("metrics", {}) or {}
    if "ade_xy" not in metrics:
        raise SystemExit(
            f"[lock-gnn] REFUSE: eval JSON for {what} at {path} has no metrics.ade_xy. "
            f"Re-evaluate the trained checkpoint, then re-run the lock."
        )
    return float(metrics["ade_xy"])


def _build_fingerprint(
    seeds: list[int],
    m1_per_seed_ade: dict[int, float],
    per_candidate_per_seed_ade: dict[str, dict[int, float]],
    winner_short: str,
) -> str:
    """Return a short stable fingerprint over the full per-seed selection inputs plus winner.

    The fingerprint is the first 16 hex chars of the sha256 of a canonical JSON string with
    sorted keys, so the same selection inputs always produce the same fingerprint.

    Args:
        seeds: List of evaluated seed indices.
        m1_per_seed_ade: Mapping from seed to Module-1 validation ADE.
        per_candidate_per_seed_ade: Nested mapping from candidate name and seed to ADE.
        winner_short: Short name of the winning candidate.

    Returns:
        16-character hexadecimal SHA-256 prefix fingerprint.
    """
    payload = {
        "seeds": sorted(seeds),
        "m1_per_seed_ade": {str(s): m1_per_seed_ade[s] for s in sorted(m1_per_seed_ade)},
        "per_candidate_per_seed_ade": {
            c: {str(s): per_candidate_per_seed_ade[c][s] for s in sorted(per_candidate_per_seed_ade[c])}
            for c in sorted(per_candidate_per_seed_ade)
        },
        "winner_short": winner_short,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _warn_on_aggregate_divergence(
    eval_dir: Path, split: str, m1_per_seed_ade: dict[int, float]
) -> None:
    """Warn (non-fatal) if the new seed-0 M1 ADE diverges from a legacy aggregate eval.

    The legacy aggregate ``artifacts/eval/module1_stage1_<split>.json`` (single-checkpoint eval,
    no per-seed suffix) is non-authoritative under the per-seed scheme. We only use it as a
    sanity cross-check, a stale aggregate from an older data build must NOT fail the lock.

    Args:
        eval_dir: Directory containing evaluation JSON files.
        split: Dataset split name.
        m1_per_seed_ade: Mapping from seed index to Module-1 ADE.
    """
    if 0 not in m1_per_seed_ade:
        return
    aggregate = eval_dir / f"module1_stage1_{split}.json"
    if not aggregate.exists():
        return
    try:
        agg_ade = float((json.loads(aggregate.read_text()).get("metrics", {}) or {})["ade_xy"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return
    new0 = m1_per_seed_ade[0]
    if abs(agg_ade - new0) / max(abs(new0), 1e-9) > 1e-3:
        print(
            f"[lock-gnn] WARNING: seed-0 M1 ADE {new0:.6f} diverges from the legacy aggregate "
            f"{aggregate.name} ({agg_ade:.6f}). The aggregate may be stale (older data build). "
            f"Selection proceeds from the per-seed evals.",
            flush=True,
        )


def lock_from_evals(
    train_dir: str | Path,
    eval_dir: str | Path,
    split: str = "val",
    seeds: str | list[int] | tuple[int, ...] = (0, 1, 2),
    output: str | Path = "configs/calibration/module2_graph_selection.yaml",
) -> dict:
    """Select the lowest-mean-ADE GNN candidate from trained checkpoints and write the lock.

    Every (candidate, seed) must present a trained checkpoint AND an eval JSON, and every M1
    seed must present an eval JSON. Any missing or untrained input fails loud (never select
    from untrained models).

    Args:
        train_dir: Root directory containing per-stage training checkpoints.
        eval_dir: Directory containing per-seed evaluation JSON files.
        split: Dataset split on which selection is performed.
        seeds: Seed indices as a CSV string or integer sequence.
        output: Output path for the YAML lock artifact.

    Returns:
        Lock dictionary written to ``output``.
    """
    train_dir = Path(train_dir)
    eval_dir = Path(eval_dir)
    seeds = parse_seeds(seeds)
    if not seeds:
        raise SystemExit("[lock-gnn] REFUSE: no seeds provided.")

    # Gate: every (candidate, seed) must have a trained, epoch-bearing checkpoint. Collect all
    # the missing ones first so the operator sees the full set in one shot.
    missing = [
        f"{candidate} seed {seed}"
        for candidate in GRAPH_CANDIDATES
        for seed in seeds
        if not is_trained(_candidate_ckpt(train_dir, candidate, seed))
    ]
    if missing:
        raise SystemExit(
            "[lock-gnn] REFUSE: the following candidate-seed pair(s) have no trained checkpoint "
            f"under {train_dir} (expected seed_<s>/checkpoint.pt): {', '.join(missing)}. Selection "
            f"from untrained models is forbidden. Train every pairing first, then re-run the lock."
        )

    # Read every per-seed candidate ADE, validating split + checkpoint provenance.
    per_candidate_per_seed_ade: dict[str, dict[int, float]] = {c: {} for c in GRAPH_CANDIDATES}
    for candidate in GRAPH_CANDIDATES:
        for seed in seeds:
            path = eval_dir / f"module12_stage2_{candidate}_seed{seed}_{split}.json"
            per_candidate_per_seed_ade[candidate][seed] = _read_ade(
                path,
                expected_split=split,
                expected_ckpt=_candidate_ckpt(train_dir, candidate, seed),
                what=f"candidate {candidate} seed {seed}",
            )

    # Read every per-seed Module-1 ADE (the paired baseline).
    m1_per_seed_ade: dict[int, float] = {}
    for seed in seeds:
        path = eval_dir / f"module1_stage1_seed{seed}_{split}.json"
        m1_per_seed_ade[seed] = _read_ade(
            path,
            expected_split=split,
            expected_ckpt=_m1_ckpt(train_dir, seed),
            what=f"module1 seed {seed}",
        )

    _warn_on_aggregate_divergence(eval_dir, split, m1_per_seed_ade)

    # Selection is by lowest mean ADE over seeds. The paired delta over Module 1 is reported
    # alongside. With a shared per-seed M1 baseline the two rank candidates identically
    # (mean_delta = const - mean_ade), so the delta does not change the winner. min() returns
    # the first candidate at the minimal mean ADE in canonical order (geometric, ttc, dist)
    # for the tie-break.
    per_candidate_mean_ade = {
        candidate: sum(per_candidate_per_seed_ade[candidate][s] for s in seeds) / len(seeds)
        for candidate in GRAPH_CANDIDATES
    }
    per_candidate_mean_delta = {
        candidate: sum(m1_per_seed_ade[s] - per_candidate_per_seed_ade[candidate][s] for s in seeds)
        / len(seeds)
        for candidate in GRAPH_CANDIDATES
    }
    winner_short = min(GRAPH_CANDIDATES, key=lambda c: per_candidate_mean_ade[c])

    lock = {
        "winner_short": winner_short,
        "winner_graph_mode": CANDIDATE_GRAPH_MODE[winner_short],
        "winner_config": CANDIDATE_CONFIG[winner_short],
        "seeds": list(seeds),
        "m1_per_seed_ade": {s: m1_per_seed_ade[s] for s in seeds},
        "per_candidate_per_seed_ade": {
            c: {s: per_candidate_per_seed_ade[c][s] for s in seeds} for c in GRAPH_CANDIDATES
        },
        "per_candidate_mean_ade": per_candidate_mean_ade,
        "per_candidate_mean_delta": per_candidate_mean_delta,
        "build_fingerprint": _build_fingerprint(
            seeds, m1_per_seed_ade, per_candidate_per_seed_ade, winner_short
        ),
    }

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(lock, sort_keys=False))
    print(
        f"[lock-gnn] winner={winner_short} graph_mode={lock['winner_graph_mode']} "
        f"mean_ade={per_candidate_mean_ade[winner_short]:.6f} "
        f"mean_delta={per_candidate_mean_delta[winner_short]:.6f} (over seeds {list(seeds)}) "
        f"-> {output_path}",
        flush=True,
    )
    return lock


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for locking the Module-2 GNN selection.

    Args:
        argv: Optional command-line argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(
        description="Lock the Module-2 GNN-architecture selection from trained checkpoints only"
    )
    parser.add_argument("--train-dir", default="artifacts/train", help="Training root dir")
    parser.add_argument("--eval-dir", default="artifacts/eval", help="Eval JSON dir")
    parser.add_argument("--split", default="val", help="Dataset split (default val)")
    parser.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds (default 0,1,2)")
    parser.add_argument(
        "--output",
        default="configs/calibration/module2_graph_selection.yaml",
        help="Lock artifact output path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run CLI entry point to validate evaluations and write the GNN selection lock.

    Args:
        argv: Optional command-line argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status code (0 on success).
    """
    args = parse_args(argv)
    lock_from_evals(
        args.train_dir, args.eval_dir, split=args.split, seeds=args.seeds, output=args.output
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
