# TRAC: Per-(model, stage) training-hyperparameter sweep core: grid, selection, persistence.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Per-(model, stage) training-hyperparameter sweep core: grid, selection, persistence.

This module is deliberately pure and import-cheap. It defines the lr/batch grid
regimes, the best-cell selection rule, the data-fingerprint used to invalidate
stale swept values, and the atomic read/write of
``configs/calibration/swept_hyperparams.yaml``. It does NOT import
``scripts.train`` and does NOT touch CUDA, so it stays unit-testable on any host.

The batch-feasibility probe (the one piece that needs the real dataloader and a
GPU) lives in the sibling ``_probe`` module and is orchestrated by
``feasible_batches`` (added in the feasibility-probe slice). The sweep itself is
wired into ``scripts/train.py`` ``main()``; the orchestration lives there, not
here, so the parent import graph stays acyclic.

Distinct from the capacity sweep (``saturation_budgets.yaml``): capacity picks
``hidden_dim`` at Phase 3.9; this picks ``lr`` and ``batch_size`` at the locked
capacity.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Learning-rate ladders (spec 3.1). From-scratch training and joint fine-tuning
# use different ranges: a fine-tune starts from a trained cascade so its useful
# lr band is one notch lower.
_FROM_SCRATCH_LR: list[float] = [1e-4, 3e-4, 1e-3, 3e-3]
_FINE_TUNE_LR: list[float] = [3e-5, 1e-4, 3e-4, 1e-3]

# Default batch candidates before feasibility filtering (spec 3.3). Floor 32 is
# always retained so a sweep never ends up with an empty batch axis.
DEFAULT_BATCH_CANDIDATES: list[int] = [32, 64, 128, 256]
BATCH_FLOOR: int = 32

# Default schema for an empty swept_hyperparams.yaml.
_DEFAULT_DOC: dict[str, Any] = {"schema_version": 1, "data_fingerprint": None, "entries": {}}


@dataclass
class SweepResult:
    """The winning cell of a sweep plus the metadata needed to persist it.

    ``lr``/``batch_size``/``selected_val_ade`` describe the chosen cell.
    ``feasible_batch`` records the feasible batch candidate list the grid ran
    over, and the remaining fields are sweep-level provenance.
    """

    lr: float
    batch_size: int
    selected_val_ade: float
    feasible_batch: list[int] | None = None
    lr_grid: list[float] | None = None
    proxy_epochs: int | None = None
    device: str | None = None
    fingerprint_source: str | None = None


def _is_fine_tune_stage(stage: Any) -> bool:
    """Return whether ``stage`` corresponds to a joint fine-tuning stage.

    Args:
        stage: Stage identifier string or value.

    Returns:
        ``True`` for stage 4 or fine-tune stage names, ``False`` otherwise.
    """
    s = str(stage or "").lower()
    return s == "stage4" or "finetune" in s or "fine_tune" in s


def lr_grid_for(stage: Any) -> list[float]:
    """Return the lr ladder for a stage (spec 3.1).

    ``stage4`` and any ``full_cascade_finetune*`` stage use the fine-tune ladder;
    everything else (from-scratch training, baselines, Stages 1-3) uses the
    from-scratch ladder.

    Args:
        stage: Stage identifier selecting the learning-rate regime.

    Returns:
        List of candidate learning rates for the stage.
    """
    return list(_FINE_TUNE_LR if _is_fine_tune_stage(stage) else _FROM_SCRATCH_LR)


def grid_for(stage: Any, feasible_batches: list[int]) -> dict[str, list]:
    """Return the full feasible grid ``{"lr": [...], "batch": [...]}`` (spec 3.3).

    Args:
        stage: Stage identifier selecting the learning-rate ladder.
        feasible_batches: Feasible batch-size candidates for the target device.

    Returns:
        Dictionary with ``"lr"`` and ``"batch"`` candidate lists.
    """
    return {"lr": lr_grid_for(stage), "batch": list(feasible_batches)}


def persistence_key(model_name: str, stage: Any = None) -> str:
    """Return the ``(model, stage)`` persistence key.

    Cascade model names already encode their stage (``module1_stage1``,
    ``module12_stage2_*``, ``module123_stage3``, ``full_cascade_finetune``), so
    the key is the model name in the common case (matching the spec examples
    ``module1_stage1`` and ``residual_mlp``). A stage that is meaningful and not
    already reflected in the name is appended defensively.

    Args:
        model_name: Canonical model name from the experiment configuration.
        stage: Optional training stage name.

    Returns:
        Persistence key string used in ``swept_hyperparams.yaml``.
    """
    s = str(stage) if stage is not None else ""
    if s and s != "baseline" and s not in model_name:
        return f"{model_name}__{s}"
    return model_name


def select_best(
    cell_results: list[dict[str, Any]],
    *,
    lr_grid: list[float] | None = None,
    proxy_epochs: int | None = None,
    device: str | None = None,
    feasible_batch: list[int] | None = None,
    fingerprint_source: str | None = None,
) -> SweepResult:
    """Pick the winning cell (spec 4.2).

    Each cell result is ``{"lr": float, "batch": int, "val_ade_xy": float}``
    (best held-out val ade for that cell). Selection minimises ``val_ade_xy``;
    ties break toward the larger batch, then the lower lr, so the result is
    deterministic. Sweep-level metadata is attached when supplied.

    Args:
        cell_results: Non-empty list of evaluated sweep cell dictionaries.
        lr_grid: Optional learning-rate grid recorded for provenance.
        proxy_epochs: Optional proxy epoch count recorded for provenance.
        device: Optional device identifier recorded for provenance.
        feasible_batch: Optional feasible batch list recorded for provenance.
        fingerprint_source: Optional data-fingerprint source recorded for provenance.

    Returns:
        ``SweepResult`` for the winning hyperparameter cell.
    """
    if not cell_results:
        raise ValueError("select_best requires at least one cell result")

    def _key(cell: dict[str, Any]) -> tuple[float, int, float]:
        """Compute deterministic ranking key for a sweep cell.

        Args:
            cell: Sweep cell dict with ``val_ade_xy``, ``batch``, and ``lr``.

        Returns:
            Tuple ``(val_ade_xy, -batch, lr)`` minimised during selection.
        """
        return (float(cell["val_ade_xy"]), -int(cell["batch"]), float(cell["lr"]))

    winner = min(cell_results, key=_key)
    return SweepResult(
        lr=float(winner["lr"]),
        batch_size=int(winner["batch"]),
        selected_val_ade=float(winner["val_ade_xy"]),
        feasible_batch=feasible_batch,
        lr_grid=lr_grid,
        proxy_epochs=proxy_epochs,
        device=device,
        fingerprint_source=fingerprint_source,
    )


def entry_from_result(result: SweepResult) -> dict[str, Any]:
    """Convert a SweepResult into the persisted entry dict (without the fingerprint).

    ``write_entry`` stamps ``data_fingerprint`` onto the stored copy.

    Args:
        result: Winning ``SweepResult`` to serialise.

    Returns:
        YAML-serialisable dictionary of winning hyperparameters and provenance.
    """
    return {
        "lr": result.lr,
        "batch_size": result.batch_size,
        "selected_val_ade": result.selected_val_ade,
        "feasible_batch": result.feasible_batch,
        "lr_grid": result.lr_grid,
        "proxy_epochs": result.proxy_epochs,
        "device": result.device,
        "fingerprint_source": result.fingerprint_source,
    }


def data_fingerprint(track_store_dir: str | Path, splits_dir: str | Path) -> str | None:
    """Return a stable sha256 fingerprint of the dataset build, or None (H1).

    Hashes the EXACT bytes of ``<track_store_dir>/build_summary.json`` (already
    written ``sort_keys=True``, so stable) concatenated with the newline-joined
    sorted ``*.json`` basenames under ``splits_dir``. The split CONTENT can be
    large, so only the filename list is hashed, matching the cheap-invalidation
    intent. Returns ``None`` when ``build_summary.json`` is absent, which the
    caller treats as "no valid fingerprint -> any entry is stale".

    Args:
        track_store_dir: Directory containing ``build_summary.json``.
        splits_dir: Directory containing split JSON files.

    Returns:
        Hex-encoded SHA-256 fingerprint string, or ``None`` if build summary is missing.
    """
    summary = Path(track_store_dir) / "build_summary.json"
    if not summary.exists():
        return None
    raw = summary.read_bytes()
    splits = Path(splits_dir)
    basenames = sorted(p.name for p in splits.glob("*.json")) if splits.exists() else []
    payload = raw + b"\n" + "\n".join(basenames).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_entry_valid(entry: dict[str, Any] | None, current_fingerprint: str | None) -> bool:
    """Return whether ``entry`` matches ``current_fingerprint``.

    A ``None`` current fingerprint (no readable build summary) makes every entry
    stale, forcing a re-sweep (H1).

    Args:
        entry: Loaded sweep entry dictionary, or ``None``.
        current_fingerprint: Active dataset build fingerprint, or ``None``.

    Returns:
        ``True`` if ``entry`` is a dict whose ``data_fingerprint`` matches ``current_fingerprint``.
    """
    if not isinstance(entry, dict):
        return False
    if current_fingerprint is None:
        return False
    return entry.get("data_fingerprint") == current_fingerprint


def _load_doc(path: Path) -> dict[str, Any]:
    """Load and normalise a ``swept_hyperparams.yaml`` document from disk.

    Args:
        path: Path to the YAML persistence file.

    Returns:
        Normalised document mapping with ``schema_version``, ``data_fingerprint``,
        and ``entries`` keys.
    """
    if not path.exists():
        return {key: (dict(value) if isinstance(value, dict) else value) for key, value in _DEFAULT_DOC.items()}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected a mapping in {path}, got {type(loaded).__name__}")
    loaded.setdefault("schema_version", 1)
    loaded.setdefault("data_fingerprint", None)
    if not isinstance(loaded.get("entries"), dict):
        loaded["entries"] = {}
    return loaded


def load_entry(path: str | Path, key: str) -> dict[str, Any] | None:
    """Return the persisted entry for ``key``, or None if the file or key is absent.

    Args:
        path: Path to the YAML persistence file.
        key: Persistence key to look up under ``entries``.

    Returns:
        Shallow copy of the entry dictionary if present, otherwise ``None``.
    """
    path = Path(path)
    if not path.exists():
        return None
    doc = _load_doc(path)
    entry = doc.get("entries", {}).get(key)
    return dict(entry) if isinstance(entry, dict) else None


@contextlib.contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Exclusive interprocess lock via ``fcntl.flock`` on a sidecar lock file.

    Phase A of the dispatcher runs several seed-0 sweeps in parallel, each writing
    its own ``(model, stage)`` entry into the SAME ``swept_hyperparams.yaml``. The
    atomic temp-then-replace is crash-safe but NOT concurrency-safe on its own, so
    two racing read-modify-write cycles could drop one entry (lost update). This
    lock serialises the load-merge-replace across processes. On a platform without
    ``fcntl`` it degrades to a no-op (the atomic replace still prevents corruption).

    Args:
        lock_path: Path to the sidecar lock file.

    Yields:
        Control while the exclusive lock is held.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_entry(
    path: str | Path,
    key: str,
    entry: dict[str, Any],
    fingerprint: str | None,
) -> Path:
    """Concurrency-safe, crash-safe upsert of ``entries[key]`` (H5).

    Holds an exclusive interprocess lock around the whole load-merge-write so two
    parallel seed-0 sweeps cannot lose each other's entry, then writes to a sibling
    ``<name>.tmp.<pid>`` and ``os.replace``s it onto the target so a crash mid-write
    can never corrupt the source-of-truth artifact. The stored entry carries its own
    ``data_fingerprint`` so ``is_entry_valid`` can invalidate it independently.

    Args:
        path: Target YAML persistence file path.
        key: Persistence key under ``entries``.
        entry: Entry payload dictionary to store.
        fingerprint: Dataset build fingerprint stamped onto the entry and document.

    Returns:
        Resolved ``Path`` written to disk.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    with _file_lock(lock_path):
        doc = _load_doc(path)
        entries = dict(doc.get("entries") or {})
        stored = dict(entry)
        stored["data_fingerprint"] = fingerprint
        entries[key] = stored
        doc["entries"] = entries
        doc["data_fingerprint"] = fingerprint
        doc.setdefault("schema_version", 1)

        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        os.replace(tmp, path)
    return path


# --- batch feasibility probe orchestration (spec 5, H4) --------------------

_PROBE_MODULE = "trac.calibration._probe"


def _device_memory_cap(device: Any, margin_frac: float) -> float | None:
    """Return the byte budget ``margin_frac * total_device_memory`` for a CUDA device.

    Returns ``None`` for CPU / no-CUDA, signalling the caller to skip probing and
    return the candidates unfiltered (a probe cannot measure a GPU peak there).
    Torch is imported lazily so the grid/persistence core stays import-cheap.

    Args:
        device: Target PyTorch device or device string.
        margin_frac: Fraction of total CUDA memory permitted for the probe peak.

    Returns:
        Memory budget in bytes as a float, or ``None`` when not using CUDA.
    """
    import torch

    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    total = int(torch.cuda.get_device_properties(index).total_memory)
    return margin_frac * total


def _parse_probe_output(stdout: str | None) -> dict[str, Any] | None:
    """Return the LAST JSON object printed on stdout, or None if there is none.

    The child may emit dataloader / warning noise; only its final JSON line is
    the result, so scan for the last parseable dict.

    Args:
        stdout: Captured standard output text from the probe subprocess.

    Returns:
        Last parsed JSON dictionary found in ``stdout``, or ``None``.
    """
    last: dict[str, Any] | None = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            last = obj
    return last


def _run_probe(
    config_path: str,
    data_root: Any,
    batch: int,
    margin_frac: float,
    scan_k: int,
    env: dict[str, str],
    device: Any,
) -> dict[str, Any]:
    """Launch one probe child and return its parsed JSON result dict.

    Raises if the child produced NO JSON result line at all (a real failure to
    investigate, not a silent floor-32 fallback).

    Args:
        config_path: Path to the experiment YAML configuration file.
        data_root: Path to the dataset root directory.
        batch: Candidate batch size to probe.
        margin_frac: Memory margin fraction passed to the probe CLI.
        scan_k: Number of leading batches scanned for the worst-case volume.
        env: Environment variables dictionary for the child process.
        device: Target device object (checked for CUDA device index).

    Returns:
        Parsed JSON result dictionary emitted by the probe subprocess.
    """
    cmd = [
        sys.executable, "-m", _PROBE_MODULE,
        "--config", str(config_path),
        "--data-root", str(data_root),
        "--batch", str(batch),
        "--margin-frac", str(margin_frac),
        "--scan-k", str(scan_k),
    ]
    index = getattr(device, "index", None)
    if index is not None:
        cmd += ["--device", f"cuda:{index}"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    parsed = _parse_probe_output(proc.stdout)
    if parsed is None:
        raise RuntimeError(
            f"hp_sweep batch-feasibility probe for batch={batch} produced no JSON result line "
            f"(child exit {proc.returncode}). Treating as a failure to investigate, NOT an OOM. "
            f"stderr tail:\n{proc.stderr[-2000:]}"
        )
    return parsed


def feasible_batches(
    config: dict[str, Any],
    data_root: Any,
    device: Any,
    candidates: list[int] | None = None,
    *,
    margin_frac: float = 0.90,
    scan_k: int = 8,
) -> list[int]:
    """Return the batch sizes that fit under ``margin_frac`` of device memory (H4).

    For each candidate (plus the always-attempted floor 32) a separate
    ``-m trac.calibration._probe`` child runs a real forward + backward
    at the LOCKED capacity and reports its peak reserved bytes. The parent keeps
    candidates whose peak is at or below the cap.

    Failure handling (H4):
      - A child reporting ``reason == "import_error"`` RAISES (an env regression
        must not be swallowed as a false OOM that silently floors the sweep to 32).
      - A clean ``ok == false`` (true OOM / empty loader) drops that candidate.
      - A child emitting no JSON line at all RAISES (see ``_run_probe``).

    Floor 32 is always attempted, so the result is never empty. On CPU / no-CUDA
    the probe is skipped and the candidates are returned unfiltered (the chosen
    set is hardware-specific and recorded as such by the caller).

    Args:
        config: Loaded experiment configuration containing ``_config_path``.
        data_root: Path to the dataset root directory.
        device: Target PyTorch device or device string.
        candidates: Optional list of candidate batch sizes; defaults to ``DEFAULT_BATCH_CANDIDATES``.
        margin_frac: Fraction of GPU memory allowed for peak reserved bytes.
        scan_k: Number of leading dataloader batches scanned per probe.

    Returns:
        Sorted list of feasible batch sizes, guaranteed to contain at least ``BATCH_FLOOR``.
    """
    raw = candidates if candidates is not None else DEFAULT_BATCH_CANDIDATES
    probe_candidates = sorted({int(c) for c in raw} | {BATCH_FLOOR})

    cap = _device_memory_cap(device, margin_frac)
    if cap is None:
        return probe_candidates

    config_path = config.get("_config_path")
    if not config_path:
        raise ValueError(
            "feasible_batches requires config['_config_path'] to launch the probe child"
        )

    # Pin the child env so its `from scripts.train import ...` (a package import,
    # since scripts/__init__.py exists) resolves: src for the package and the
    # repo root for the scripts package.
    env = {**os.environ, "PYTHONPATH": "src" + os.pathsep + os.getcwd()}

    feasible: list[int] = []
    for n in probe_candidates:
        result = _run_probe(str(config_path), data_root, n, margin_frac, scan_k, env, device)
        if result.get("reason") == "import_error":
            raise RuntimeError(
                "hp_sweep feasibility probe child failed to import scripts.train "
                "(reason=import_error). This is an environment regression, NOT an OOM. "
                "Check that PYTHONPATH includes src and the repo root."
            )
        if not result.get("ok"):
            continue  # true OOM / empty loader -> drop this candidate
        peak = result.get("peak_reserved_bytes")
        if peak is None or float(peak) <= cap:
            feasible.append(n)

    return sorted(set(feasible)) if feasible else [BATCH_FLOOR]
