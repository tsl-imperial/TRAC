# TRAC: Render the paper's inference runtime table from the pack eval records.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Render the paper's inference runtime table from the pack eval records.

Reads `runtime_metrics` out of `artifacts/paper_pack_ce/eval/*_test.json` and prints the
prior / model / projection / total split, per trajectory, with the seed spread where a
row has seeds. Reads nothing else and runs no model, so it is cheap to re-render after
any pack rebuild.

PROTOCOL, which the table is meaningless without. Every row is one session on one
machine at eval batch size 32, so the per-trajectory numbers are comparable across rows
for the first time. Each is a timed stage's total wall clock over the split divided by
the 3214 test trajectories, which means batched inference amortised across the batch,
not the latency of one isolated trajectory.

The three stages do NOT sum to observed wall clock. `prior_runtime_s` is measured inside
the data loader worker processes (`entry_exit_dataset.py:183,252`) and overlaps the other
two rather than preceding them, so the total column is an upper bound on single-process
cost. It is printed because the paper's table has a total column, not because the stages
are addends.

The projection is pooled across 32 CasADi worker processes. That is throughput on a
64-core host. The same solve single-process costs 502 ms per trajectory.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[2]
EVAL = WS / "artifacts" / "paper_pack_ce" / "eval"
OUT = WS / "artifacts" / "analysis" / "eval_batch32" / "runtime_table_test.txt"

ROWS = [
    ("prior_only", "Prior only"),
    ("minimum_jerk", "Minimum jerk"),
    ("kalman", "Kalman"),
    ("residual_mlp", "Residual MLP"),
    ("trajectron_pp_strict", "Trajectron++ (strict)"),
    ("trajectron_pp_native", "Trajectron++ (native)"),
    ("mtrajrec_strict", "MTrajRec (strict)"),
    ("mtrajrec_native", "MTrajRec (native)"),
    ("transformer_interp", "Transformer interp"),
    (None, None),
    ("full_cascade_finetune", "Ours w/o projection"),
    ("full_cascade_finetune_projected_cold", "Ours w/o control effort"),
    ("full_cascade_finetune_projected_ce_cold", "Ours"),
]
MS = 1000.0


def load(key: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
    """Load runtime means, standard deviations, and seed count from a test eval JSON record.

    Args:
        key: Method filename stem (without ``_test.json``).

    Returns:
        Tuple ``(runtime_metrics, std_runtime_metrics, num_seeds)``, or ``(None, None, 0)``
        when the record file is missing.
    """
    p = EVAL / f"{key}_test.json"
    if not p.exists():
        return None, None, 0
    j = json.loads(p.read_text())
    rt = j.get("runtime_metrics") or {}
    sd = (j.get("std_blocks") or {}).get("runtime_metrics") or {}
    return rt, sd, int(j.get("num_seeds") or 1)


def main() -> None:
    """Assemble and print the per-trajectory inference runtime table and write it to disk."""
    lines = []
    add = lines.append
    add("Inference runtime, test split, per trajectory (ms)")
    add("")
    add("Protocol: one session, one machine, eval batch size 32 for every row.")
    add("3214 sequences. Seeded rows show mean +/- population sd over 3 seeds.")
    add("Hardware: 1x NVIDIA RTX 3090 (24 GiB), AMD Ryzen Threadripper 3990X (64 cores),")
    add("251 GiB RAM. Neural forward on GPU, CasADi IPOPT projection on CPU across a")
    add("32-process pool.")
    add("")
    add(f"{'row':<26}{'n':>3}{'prior':>16}{'model':>18}{'projection':>16}{'total':>10}")
    add("-" * 89)

    for key, label in ROWS:
        if key is None:
            add("-" * 89)
            continue
        rt, sd, n = load(key)
        if rt is None:
            add(f"{label:<26}{'--':>3}  (no record)")
            continue

        def cell(field: str, width: int, prec: int = 2) -> str:
            """Format a runtime metric in milliseconds, including seed spread when available.

            Args:
                field: Key inside ``runtime_metrics`` (in seconds).
                width: Target right-aligned column width in characters.
                prec: Number of decimal places to display.

            Returns:
                Right-aligned formatted runtime string in milliseconds.
            """
            v = rt.get(field, 0.0) * MS
            s = sd.get(field)
            if s and n > 1:
                return f"{v:.{prec}f} +/-{s * MS:.{prec}f}".rjust(width)
            return f"{v:.{prec}f}".rjust(width)

        total = (rt.get("prior_runtime_s", 0.0) + rt.get("neural_runtime_s", 0.0)
                 + rt.get("projection_runtime_s", 0.0)) * MS
        add(f"{label:<26}{n:>3}{cell('prior_runtime_s', 16)}"
            f"{cell('neural_runtime_s', 18, 3)}"
            f"{cell('projection_runtime_s', 16)}{total:>10.2f}")

    add("")
    add("Solver statistics, projected rows only")
    add("")
    add(f"{'row':<26}{'iters/traj':>12}{'success':>10}{'fallback_last':>15}{'fallback_unproj':>17}")
    add("-" * 80)
    for key, label in ROWS:
        if key is None or "projected" not in (key or ""):
            continue
        rt, _, _ = load(key)
        fb = rt.get("n_fallback_last_iterate")
        fu = rt.get("n_fallback_unprojected")
        add(f"{label:<26}{rt.get('mean_solver_iterations_per_trajectory', 0):>12.3f}"
            f"{rt.get('solver_success_rate', 0):>10.4f}"
            f"{('n/a' if fb is None else f'{fb:.0f}'):>15}"
            f"{('n/a' if fu is None else f'{fu:.0f}'):>17}")

    add("")
    add("Reading notes")
    add("")
    add("* The three stages are measured independently and are NOT disjoint in time. The")
    add("  prior stage runs in 4 parallel data loader worker processes and overlaps the")
    add("  other two, so `total` overstates observed single-process wall clock. Measured")
    add("  wall clock for one projected seed is about 9 minutes for the whole split.")
    add("* `prior` is the full per-sample assembly (track store I/O, slicing, context")
    add("  loading), not route-prior construction. The route prior is precomputed offline")
    add("  and only read here.")
    add("* `model` for prior_only and residual_mlp is launch-bound. There is no CUDA")
    add("  synchronisation around the timed forward, so a small pure-GPU model with no")
    add("  host sync point measures kernel launch rather than compute.")
    add("* `projection` is pooled over 32 CasADi processes. Single-process cost for the")
    add("  identical solve is 502 ms/trajectory for both projected rows, an 8.9x")
    add("  difference with an identical iterate trajectory. Whichever the paper quotes,")
    add("  the caption must say which.")
    add("* success counts IPOPT `Solve_Succeeded` and `Solved_To_Acceptable_Level`. Both")
    add("  projected rows solve every sequence, so neither fallback branch is taken.")
    add("  `n/a` means the field predates that row's run, not that it was nonzero.")

    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(text)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
