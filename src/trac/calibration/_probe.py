# TRAC: Subprocess batch-feasibility probe (spec 5, H4).
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Subprocess batch-feasibility probe (spec 5, H4).

Run as a module so it sees the real training memory peak for one batch size:

    python -m trac.calibration._probe --config <path> --data-root <path> \
        --batch N --margin-frac 0.90 --scan-k 8

It re-loads the YAML, builds the model at LOCKED capacity, reuses the SAME
``_build_dataloader``/dataset/collate path from ``scripts.train`` to assemble a
worst-case batch, runs a real forward + backward + ``optimizer.step``, and prints
a final-line JSON ``{"batch", "peak_reserved_bytes", "ok", "source"}`` measured
via ``torch.cuda.max_memory_reserved`` after ``reset_peak_memory_stats`` (spec
5.2). On a clean OOM it prints ``{"ok": false, "reason": "oom"}`` and exits
non-zero. On an import / setup failure it prints ``{"ok": false, "reason":
"import_error"}`` so the PARENT can tell an env regression apart from a true OOM
and RAISE instead of silently dropping the candidate.

``--self-check`` imports ``scripts.train._build_dataloader`` and prints
``{"import_ok": true}`` (exit 0), proving the child resolves ``scripts.train``
under the parent-pinned env without launching CUDA.

Path resolution is belt-and-suspenders: the parent pins ``PYTHONPATH`` to
``src`` plus the repo root, and this file additionally inserts the repo root and
``repo-root/src`` derived from ``__file__`` (mirrors ``scripts/tune_kalman.py``),
so ``from scripts.train import ...`` (a package import, since ``scripts/__init__.py``
exists) resolves regardless of the launching cwd.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Belt-and-suspenders sys.path: repo-root and repo-root/src derived from __file__.
# _probe.py = <repo>/src/trac/calibration/_probe.py
#   parents[0]=calibration  [1]=trac  [2]=src  [3]=<repo-root>
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _self_check() -> int:
    """Verify that ``scripts.train._build_dataloader`` imports cleanly.

    Returns:
        Exit code ``0`` when import succeeds, or ``1`` on import failure.
    """
    try:
        from scripts.train import _build_dataloader  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - report any import failure as a clean signal
        print(json.dumps({"import_ok": False, "reason": repr(exc)}))
        return 1
    print(json.dumps({"import_ok": True}))
    return 0


def _batch_context_volume(batch: dict) -> int:
    """Compute a cheap worst-case memory proxy: ``seq_len * (1 + num_context_agents)``.

    Args:
        batch: Collated batch dictionary from the training dataloader.

    Returns:
        Integer volume score used to pick the heaviest scanned batch.
    """
    import torch

    ego_mask = batch.get("ego_mask")
    seq_len = int(ego_mask.shape[1]) if isinstance(ego_mask, torch.Tensor) and ego_mask.ndim >= 2 else 0
    ctx = batch.get("context_priors_xy")
    num_agents = int(ctx.shape[1]) if isinstance(ctx, torch.Tensor) and ctx.ndim == 4 else 0
    return seq_len * (1 + num_agents)


def _probe_once(args: argparse.Namespace) -> int:
    """Run one forward-backward-step memory probe for the requested batch size.

    Args:
        args: Parsed CLI arguments specifying config, data root, batch size,
            scan depth, and optional device override.

    Returns:
        Process exit code: ``0`` on success, ``1`` on CUDA OOM, ``2`` on empty
        loader, or ``3`` on import/setup failure.
    """
    try:
        import torch

        from trac.models.capacity import build_model_from_config
        from trac.utils import assign_device, load_yaml
        from scripts.train import (
            _build_dataloader,
            _compute_batch_loss,
            _configure_for_stage,
            _move_batch_to_device,
            _stage_from_plan,
            build_optimizer,
            make_training_plan,
        )
    except Exception:  # noqa: BLE001 - any import/setup failure must be distinguishable from OOM
        print(json.dumps({"batch": args.batch, "ok": False, "reason": "import_error"}))
        return 3

    config = load_yaml(args.config)
    config["_config_path"] = str(args.config)
    config["batch_size"] = int(args.batch)
    config["num_workers"] = 0
    config["pin_memory"] = False

    device = assign_device(args.device or config.get("device"))
    model = build_model_from_config(config)
    plan = make_training_plan(config)
    stage = _stage_from_plan(plan, config)
    _configure_for_stage(model, stage)
    if hasattr(model, "to"):
        model.to(device)
    # The probe always runs a forward + backward + optimizer step, so the model
    # must be in train mode. _configure_for_stage leaves any non stage1-4 plan
    # (notably baselines with stage="baseline") in eval mode, under which a cuDNN
    # RNN backward raises "cudnn RNN backward can only be called in training mode".
    # run_training avoids this by calling model.train() at the top of every epoch;
    # the probe mirrors that single line here.
    if hasattr(model, "train"):
        model.train()
    optimizer = build_optimizer(model, config)

    loader = _build_dataloader(
        config, args.data_root, device,
        shuffle=False, num_workers=0, persistent_workers=False,
    )

    # Scan the first scan_k batches and keep the heaviest (worst-case) one.
    worst_batch = None
    worst_vol = -1
    for idx, batch in enumerate(loader):
        if idx >= int(args.scan_k):
            break
        vol = _batch_context_volume(batch)
        if vol > worst_vol:
            worst_vol = vol
            worst_batch = batch
    if worst_batch is None:
        print(json.dumps({"batch": args.batch, "ok": False, "reason": "empty_loader"}))
        return 2

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        moved = _move_batch_to_device(worst_batch, device)
        if optimizer is not None:
            optimizer.zero_grad()
        loss, _ = _compute_batch_loss(model, moved, stage, config)
        if optimizer is not None and getattr(loss, "requires_grad", False):
            loss.backward()
            optimizer.step()
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(json.dumps({"batch": args.batch, "ok": False, "reason": "oom"}))
            return 1
        raise

    peak = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    print(json.dumps({
        "batch": int(args.batch),
        "peak_reserved_bytes": peak,
        "ok": True,
        "source": "batch_scan_fallback",
    }))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the batch-feasibility probe.

    Args:
        argv: Optional list of CLI argument strings; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed ``argparse.Namespace`` with probe configuration fields.
    """
    parser = argparse.ArgumentParser(description="Batch-feasibility memory probe for hp_sweep")
    parser.add_argument("--config", default=None, help="Experiment YAML (required unless --self-check)")
    parser.add_argument("--data-root", default=None, help="Dataset root (required unless --self-check)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size to probe")
    parser.add_argument("--margin-frac", type=float, default=0.90, help="Accepted unused; parent enforces the cap")
    parser.add_argument("--scan-k", type=int, default=8, help="Number of leading batches scanned for the worst case")
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda:0)")
    parser.add_argument("--self-check", action="store_true", help="Import-resolution check; prints {import_ok:true}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the subprocess batch-feasibility probe CLI.

    Args:
        argv: Optional list of CLI argument strings; defaults to ``sys.argv[1:]``.

    Returns:
        Integer exit status code for the subprocess.
    """
    args = parse_args(argv)
    if args.self_check:
        return _self_check()
    if not args.config or not args.data_root:
        print(json.dumps({"ok": False, "reason": "missing_args"}))
        return 2
    return _probe_once(args)


if __name__ == "__main__":
    raise SystemExit(main())
