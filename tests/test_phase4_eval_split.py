# TRAC: Guards against the train-on-validation leak re-entering via the shell orchestrators.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Guards against the train-on-validation leak re-entering via the shell orchestrators.

The learned-baseline base configs train on the `train` split. Every eval invocation must
therefore pass an EXPLICIT `--split` so it scores on val/test rather than silently inheriting
the config's training split. These are source-level guards: a future eval call that drops
`--split`, or a sweep dispatcher that forgets to propagate `EVAL_SPLIT` to its tmux workers,
fails here instead of silently producing train-set numbers labeled as val.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_PHASE4_SHELLS = [
    "scripts/shell/run_phase4_baselines.sh",
    "scripts/shell/run_phase4_baselines_multigpu.sh",
]


@pytest.mark.parametrize("shell", _PHASE4_SHELLS)
def test_every_evaluate_call_passes_explicit_split(shell: str) -> None:
    """Verify every evaluate.py invocation in Phase-4 shell scripts passes an explicit --split flag."""
    lines = (_REPO / shell).read_text().splitlines()
    eval_idxs = [i for i, ln in enumerate(lines) if "scripts/evaluate.py" in ln]
    assert eval_idxs, f"no evaluate.py invocations found in {shell}"
    for i in eval_idxs:
        window = "\n".join(lines[i : i + 7])  # the call + its continuation flags
        assert "--split" in window, (
            f"{shell}:{i + 1} invokes evaluate.py without an explicit --split; after the "
            "baseline configs train on 'train' this would evaluate on the train set."
        )


def test_capacity_sweep_dispatcher_propagates_eval_split_to_workers() -> None:
    """The tmux worker panes re-exec via env.sh, so EVAL_SPLIT must be written into it;
    otherwise a non-default --eval-split is silently ignored in the (default) tmux path."""
    src = (_REPO / "scripts/shell/run_capacity_sweep_multigpu.sh").read_text()
    assert 'export EVAL_SPLIT=$(printf' in src, (
        "EVAL_SPLIT is not propagated into env.sh; tmux workers would fall back to the "
        "default split and ignore --eval-split."
    )
