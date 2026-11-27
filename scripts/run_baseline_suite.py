# TRAC: Module for run baseline suite (scripts/run_baseline_suite.py).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Import run_evaluation from the sibling evaluate.py script
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import run_evaluation  # noqa: E402

from trac.reporting import ResultsRecord
from trac.utils import dump_json, load_yaml

REQUIRED_BASELINES = [
    "prior_only", "minimum_jerk", "residual_mlp",
    "trajectron_pp_strict", "trajectron_pp_native",
    "mtrajrec_strict", "mtrajrec_native",
    "transformer_interp", "kalman",
]

DETERMINISTIC = {"prior_only", "minimum_jerk", "kalman"}

# Capacity-parametric methods whose paper checkpoints live under
# artifacts/train/{name}_satbudget/seed_*. In satbudget mode the top-level
# single eval is SKIPPED for these (it would load the BASE config with no
# checkpoint and, with use_saturation_budget, build an untrained satbudget-shaped
# model that writes a meaningless ADE); their authoritative per-seed satbudget
# numbers come from _aggregate_seeded.
_PARAMETRIC = {
    "trajectron_pp_strict", "trajectron_pp_native",
    "mtrajrec_strict", "mtrajrec_native",
    "transformer_interp",
}


def _is_trained_ckpt(path: Path) -> bool:
    """Check whether a checkpoint exists and contains an ``epoch`` key.

    Args:
        path: Path to the candidate checkpoint file.

    Returns:
        True only if ``path`` exists, loads cleanly, and is a dict with an ``epoch`` key.
    """
    if not path.exists():
        return False
    try:
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(d, dict) and "epoch" in d
    except Exception:
        return False


def _aggregate_train_timing(seed_dirs: list[Path]) -> dict | None:
    """Aggregate per-seed ``train_timing.json`` sidecars into mean/std training time.

    Args:
        seed_dirs: Seed training directories to inspect for ``train_timing.json``.

    Returns:
        Dictionary with per-seed entries, mean, std, and count, or ``None`` when no
        seed directory has a readable timing sidecar.
    """
    per_seed: list[dict] = []
    for seed_dir in seed_dirs:
        timing_path = seed_dir / "train_timing.json"
        if not timing_path.exists():
            print(
                f"[run_baseline_suite] no train_timing.json in {seed_dir}; "
                "excluded from training-time mean",
                flush=True,
            )
            continue
        try:
            timing = json.loads(timing_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[run_baseline_suite] unreadable train_timing.json in {seed_dir}: {exc}", flush=True)
            continue
        if not isinstance(timing.get("total_train_time_s"), (int, float)):
            print(f"[run_baseline_suite] train_timing.json in {seed_dir} lacks total_train_time_s", flush=True)
            continue
        per_seed.append({"seed_dir": seed_dir.name, **timing})
    if not per_seed:
        return None
    values = np.array([entry["total_train_time_s"] for entry in per_seed], dtype=float)
    return {
        "per_seed": per_seed,
        "mean_total_train_time_s": float(np.mean(values)),
        "std_total_train_time_s": float(np.std(values, ddof=0)),
        "n_seeds": int(values.size),
    }


def _aggregate_seeded(
    name: str,
    base_config_path: Path,
    output_dir: Path,
    split: str,
    device: str | None,
    data_root: str | None,
    checkpoint_suffix: str = "",
) -> dict:
    """Evaluate and aggregate per-seed records for a single baseline method.

    For deterministic baselines, runs a single evaluation. For learned baselines,
    globs ``artifacts/train/{name}/seed_*/`` (with optional ``checkpoint_suffix``),
    evaluates each trained seed, and computes mean/std metrics plus training timing.

    Args:
        name: Baseline method name.
        base_config_path: Path to the baseline experiment YAML config.
        output_dir: Directory where per-model/per-seed eval JSONs are written.
        split: Dataset split to evaluate on.
        device: Optional Torch device override string.
        data_root: Optional dataset artifact root override.
        checkpoint_suffix: Optional training directory suffix (e.g. ``"satbudget"``).

    Returns:
        Aggregated result dictionary with ``model_name``, ``per_seed``, ``mean``,
        ``std``, and ``train_time`` keys.
    """
    base_config = load_yaml(base_config_path)
    base_config["_config_path"] = str(base_config_path)

    if name in DETERMINISTIC:
        record = run_evaluation(
            base_config,
            output_path=output_dir / f"{name}_{split}.json",
            device=device,
            dataset_root=data_root,
            split=split,
        )
        keys = list(record.metrics.keys())
        return {
            "model_name": name,
            "per_seed": [record.to_dict()],
            "mean": dict(record.metrics),
            "std": {k: 0.0 for k in keys},
            # Deterministic baselines never train, so there is no timing sidecar.
            "train_time": None,
        }

    # Learned baseline: look for per-seed checkpoint dirs.
    # residual_mlp is capacity-EXEMPT: it trains on its DEFAULT path
    # (artifacts/train/residual_mlp/seed_*), never a _satbudget dir, so it must
    # ignore checkpoint_suffix and keep globbing its default seed dirs (see plan
    # D1 / MEMORY/baseline-fairness-decisions.md).
    _suffix = "" if name == "residual_mlp" else (f"_{checkpoint_suffix}" if checkpoint_suffix else "")
    _train_dir = Path(f"artifacts/train/{name}{_suffix}")
    seed_dirs = sorted(_train_dir.glob("seed_*/")) if _train_dir.exists() else []

    if not seed_dirs:
        # No seed dirs yet — fall back to single-config eval via config's checkpoint_path
        record = run_evaluation(
            base_config,
            output_path=output_dir / f"{name}_{split}.json",
            device=device,
            dataset_root=data_root,
            split=split,
        )
        keys = list(record.metrics.keys())
        return {
            "model_name": name,
            "per_seed": [record.to_dict()],
            "mean": dict(record.metrics),
            "std": {k: 0.0 for k in keys},
            "train_time": None,
        }

    per_seed_records: list[ResultsRecord] = []
    used_seed_dirs: list[Path] = []
    for seed_dir in seed_dirs:
        seed_config = dict(base_config)
        if checkpoint_suffix == "satbudget" and name != "residual_mlp":
            # Build the eval model at the saturation budget so the loaded
            # satbudget checkpoint shapes match the constructed model (LANDMINE B).
            # residual_mlp is capacity-exempt: the null-guard + _EXEMPT path still
            # builds it at default, and it has no _satbudget dir so it never
            # reaches this learned-baseline per-seed branch.
            seed_config["use_saturation_budget"] = True
        ckpt = seed_dir / "checkpoint.pt"
        if not _is_trained_ckpt(ckpt):
            reason = "missing epoch key (untrained/init)" if ckpt.exists() else "does not exist"
            print(f"[run_baseline_suite] skip {seed_dir.name}: checkpoint.pt {reason}", flush=True)
            continue
        seed_config["checkpoint_path"] = str(ckpt)
        record = run_evaluation(
            seed_config,
            output_path=output_dir / f"{name}_{seed_dir.name}_{split}.json",
            device=device,
            dataset_root=data_root,
            split=split,
        )
        per_seed_records.append(record)
        used_seed_dirs.append(seed_dir)

    keys = list(per_seed_records[0].metrics.keys()) if per_seed_records else []
    mean_metrics: dict[str, float] = {}
    std_metrics: dict[str, float] = {}
    for k in keys:
        values = np.array([r.metrics.get(k, 0.0) for r in per_seed_records], dtype=float)
        mean_metrics[k] = float(np.mean(values))
        std_metrics[k] = float(np.std(values, ddof=0))

    return {
        "model_name": name,
        "per_seed": [r.to_dict() for r in per_seed_records],
        "mean": mean_metrics,
        "std": std_metrics,
        # Seed-averaged training time from the train_timing.json sidecars of the
        # same seed dirs whose checkpoints were evaluated above (paper runtime table).
        "train_time": _aggregate_train_timing(used_seed_dirs),
    }


def aggregate_baseline_results(records: list[ResultsRecord]) -> dict[str, object]:
    """Pack a list of baseline ``ResultsRecord`` objects into a summary payload.

    Args:
        records: List of evaluated baseline result records.

    Returns:
        Dictionary containing ``models`` and serialized ``results`` lists.
    """
    return {
        "models": [record.model_name for record in records],
        "results": [record.to_dict() for record in records],
    }


def print_comparison_table(records: list[ResultsRecord]) -> None:
    """Print a formatted ASCII comparison table for baseline evaluation records.

    Args:
        records: List of ``ResultsRecord`` objects to display.
    """
    metric_keys = ["ADE", "FDE", "MaxSpeed", "EqConstraint"]
    header_model = "Model"
    col_widths = [max(len(header_model), max(len(r.model_name) for r in records))]
    col_widths += [max(len(k), 6) for k in metric_keys]

    def fmt(val: object) -> str:
        """Format a numeric metric value to 4 decimal places or ``"N/A"``.

        Args:
            val: Metric value to format.

        Returns:
            Formatted string representation.
        """
        if isinstance(val, (int, float)):
            return f"{val:.4f}"
        return "N/A"

    def get_metric(record: ResultsRecord, key: str) -> object:
        """Look up a metric key across all metric buckets of a ``ResultsRecord``.

        Args:
            record: Evaluation results record to inspect.
            key: Metric name to retrieve.

        Returns:
            Metric value if found, otherwise ``None``.
        """
        for bucket in (record.metrics, record.physics_metrics, record.runtime_metrics, record.proxy_metrics):
            if key in bucket:
                return bucket[key]
        return None

    header = f"{'Model':<{col_widths[0]}}"
    for i, k in enumerate(metric_keys):
        header += f" | {k:<{col_widths[i + 1]}}"
    separator = "-" * col_widths[0]
    for i in range(len(metric_keys)):
        separator += "-|-" + "-" * col_widths[i + 1]

    print(header)
    print(separator)
    for record in records:
        row = f"{record.model_name:<{col_widths[0]}}"
        for i, k in enumerate(metric_keys):
            val = get_metric(record, k)
            row += f" | {fmt(val):<{col_widths[i + 1]}}"
        print(row)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the baseline evaluation suite.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(description="Run baseline evaluation suite")
    parser.add_argument("output", nargs="?", default="artifacts/baselines/comparison.json")
    parser.add_argument("--data-root", type=str, default=None, help="Path to dataset root")
    parser.add_argument("--output-dir", type=str, default="artifacts/baselines", help="Directory for per-model eval JSONs")
    parser.add_argument("--split", type=str, default="val", help="Dataset split to evaluate on")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. cpu, cuda:0)")
    parser.add_argument(
        "--checkpoint-suffix",
        default="",
        dest="checkpoint_suffix",
        help="Suffix appended to artifacts/train/{name} when resolving seed dirs. "
             "Use 'satbudget' to select saturation-budget checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the baseline evaluation suite and write comparison.json.

    In satbudget mode (``--checkpoint-suffix satbudget``) the top-level single
    eval is SKIPPED for the parametric methods in ``_PARAMETRIC``: that call
    loads the BASE config with no checkpoint, so with ``use_saturation_budget``
    it would build an UNTRAINED satbudget-shaped model and write a meaningless
    ADE to the unsuffixed ``artifacts/eval/{name}_val.json``. Their authoritative
    per-seed satbudget numbers come from ``_aggregate_seeded`` (-> seeded_results
    -> comparison.json). Deterministic baselines and residual_mlp keep their
    top-level single eval, so ``print_comparison_table`` simply omits the
    skipped parametric rows.
    """
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[ResultsRecord] = []
    seeded_results: list[dict] = []

    total = len(REQUIRED_BASELINES)
    for idx, name in enumerate(REQUIRED_BASELINES, start=1):
        banner = f"[baseline-suite] {idx}/{total} {name} (split={args.split})"
        print("\n" + "=" * len(banner))
        print(banner)
        print("=" * len(banner), flush=True)

        config_path = Path("configs/experiments") / f"{name}.yaml"

        # The top-level single eval loads the BASE config, which carries no
        # checkpoint_path. For a LEARNED baseline that scores a randomly-initialised
        # model and writes it to artifacts/baselines/{name}_{split}.json next to the
        # real per-seed records -- which is exactly how residual_mlp_val.json came to
        # hold ADE 5.9475 (notes.checkpoint_path "none") beside trained seeds at
        # 4.62-4.66. Only the deterministic baselines, which carry no learned weights,
        # have a meaningful checkpoint-free eval. For every learned baseline the
        # authoritative numbers are the per-seed records from _aggregate_seeded, so
        # the top-level pass is skipped rather than left to produce a decoy.
        skip_top_level = name not in DETERMINISTIC
        if skip_top_level:
            reason = (
                f"satbudget mode: per-seed satbudget records sourced from _aggregate_seeded"
                if args.checkpoint_suffix == "satbudget" and name in _PARAMETRIC
                else "learned baseline: base config has no checkpoint, per-seed records are authoritative"
            )
            print(f"[baseline-suite] skip top-level single eval for {name} ({reason})", flush=True)
        else:
            config = load_yaml(config_path)
            config["_config_path"] = str(config_path)
            output_path = output_dir / f"{name}_{args.split}.json"
            record = run_evaluation(
                config,
                output_path=output_path,
                device=args.device,
                dataset_root=args.data_root,
                split=args.split,
            )
            records.append(record)

        seeded = _aggregate_seeded(
            name,
            config_path,
            output_dir,
            args.split,
            args.device,
            args.data_root,
            checkpoint_suffix=args.checkpoint_suffix,
        )
        seeded_results.append(seeded)

    print_comparison_table(records)

    payload = {
        "models": [r["model_name"] for r in seeded_results],
        "results": seeded_results,
    }
    dump_json(Path(args.output), payload)


if __name__ == "__main__":
    main()
