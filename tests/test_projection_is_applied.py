# TRAC: The feasibility projection must be APPLIED, not merely measured.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""The feasibility projection must be APPLIED, not merely measured.

Regression guard for a bug that produced a silently invalid paper row: the
projection block sat at the END of the evaluation loop body, after every metric
had already been computed from the unprojected `pred_xy`, and it consumed only
`proj_result.diagnostics`. `proj_result.projected_state` was discarded.

The failure was invisible in isolation and damning side by side: a projected
evaluation returned metrics byte-identical to the unprojected one (ADE
2.082059621810913 in both) while reporting a max acceleration of 570 m/s^2
against the 5 m/s^2 bound the projector had just enforced. The only thing the
projected row measured was projection runtime.

These are source-structure assertions rather than behavioural ones. A behavioural
test would need to drive `run_evaluation` end to end against a real dataset,
which no fixture supports today. The defect was purely one of statement ORDER, so
order is what is pinned here. If a future refactor makes these assertions awkward,
replace them with an end-to-end test -- do not simply delete them.
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "scripts"))

import evaluate  # noqa: E402


def _run_evaluation_source() -> str:
    """Return the source code of ``evaluate.run_evaluation``.

    Returns:
        Source string of ``evaluate.run_evaluation``.
    """
    return inspect.getsource(evaluate.run_evaluation)


def test_projection_result_is_assigned_back_to_pred_xy() -> None:
    """The projected trajectory must replace the scored one."""
    source = _run_evaluation_source()
    assert re.search(r"pred_xy\s*=\s*proj_result\.projected_state", source), (
        "run_evaluation computes a projection but never assigns projected_state back "
        "to pred_xy. The projected row would be identical to the unprojected row."
    )


def test_projection_runs_before_displacement_metrics() -> None:
    """Ordering: project first, then score. This is the exact bug that shipped."""
    source = _run_evaluation_source()
    assign = source.index("pred_xy = proj_result.projected_state")
    scored = source.index("_displacement_metrics(pred_xy")
    assert assign < scored, (
        "the projection is applied AFTER displacement metrics are computed, so the "
        "reported ADE/FDE describe the unprojected trajectory"
    )


def test_projection_runs_before_physics_diagnostics() -> None:
    """Feasibility numbers must describe the projected trajectory.

    Otherwise the projected row reports the pre-projection constraint violations,
    which is how a 570 m/s^2 max acceleration survived a 5 m/s^2 bound.
    """
    source = _run_evaluation_source()
    assign = source.index("pred_xy = proj_result.projected_state")
    # Match the CALL, not the import of the same name near the top of the function.
    physics = source.index("diag = compute_constraint_diagnostics(")
    assert assign < physics, (
        "physics diagnostics are computed before the projection is applied, so the "
        "projected row reports pre-projection constraint violations"
    )


def test_warm_is_the_default_initialisation() -> None:
    """Absent any config, the NLP warm-starts from the cascade output."""
    assert evaluate._projection_init_source(
        {"projection": {"enabled": True}}, "full_cascade_finetune_projected"
    ) == "model"


def test_cold_suffix_selects_the_prior_initialisation() -> None:
    """The stage key alone drives the regime, so the aggregator needs no extra config."""
    assert evaluate._projection_init_source(
        {"projection": {"enabled": True}}, "full_cascade_finetune_projected_cold"
    ) == "prior"


def test_explicit_config_selects_the_prior_initialisation() -> None:
    """Verify that explicit projection.init='prior' selects prior initialisation."""
    assert evaluate._projection_init_source(
        {"projection": {"enabled": True, "init": "prior"}}, "anything_projected"
    ) == "prior"


def test_unknown_initialisation_is_rejected() -> None:
    """A typo must fail loudly rather than silently falling back to warm."""
    with pytest.raises(ValueError, match="projection.init must be one of"):
        evaluate._projection_init_source({"projection": {"init": "warm"}}, "x_projected")


def test_cold_model_name_still_counts_as_projected() -> None:
    """`_projected_cold` does not end in `_projected`; the enable check must still fire."""
    assert evaluate._projection_enabled(
        {"projection": {"enabled": True}}, "full_cascade_finetune_projected_cold"
    )


def test_cold_regime_keeps_the_cascade_output_as_objective_target() -> None:
    """The defining property of the ablation.

    Only ``init_state`` may vary between warm and cold. If the cold branch ever
    passes the prior as the first positional argument (the objective target), the
    two regimes stop solving the same problem and the iteration-count delta becomes
    uninterpretable -- the exact defect this comparison had before 2026-08-04.
    """
    source = _run_evaluation_source()
    # The objective target defaults to the cascade-derived state and is only replaced
    # when the TARGET axis explicitly asks for the prior -- never by an init choice.
    assert "proj_target_state = pre_projection_state_4d" in source
    assert 'if projection_target == "prior":' in source

    call = source.index("proj_result = projector.project(")
    call_end = source.index("init_state=proj_init_state", call)
    call_text = source[call:call_end]
    assert "proj_target_state," in call_text, (
        "the objective target must be passed positionally as the projection target"
    )

    # The init axis must only ever write proj_init_state, never the target.
    init_branch = source[source.index('if projection_init == "prior":'):call]
    assert "proj_init_state = derive_4d_state_from_positions" in init_branch
    assert "proj_target_state" not in init_branch, (
        "an initialisation branch reassigned the objective target; warm and cold would "
        "stop solving the same problem, which is the 2026-08-04 aliasing defect"
    )


def test_solver_iterations_are_accumulated() -> None:
    """Iteration counts are the load-independent half of the warm-start claim.

    Without these the projected evaluation cannot stand in for the standalone
    comparison script, which was the reason for wiring the regimes into eval.
    """
    source = _run_evaluation_source()
    for key in ("iterations", "n_samples_success", "n_samples_total"):
        assert f'"{key}"' in source, f"proj_accum must accumulate {key!r}"
    assert "mean_solver_iterations_per_trajectory" in source
    assert "solver_success_rate" in source


def test_projection_does_not_contaminate_neural_runtime() -> None:
    """Neural and projection runtime are reported separately and must stay separate."""
    source = _run_evaluation_source()
    neural_acc = source.index("total_neural_time += ")
    assign = source.index("pred_xy = proj_result.projected_state")
    assert neural_acc < assign, (
        "the projection runs inside the neural-timing window, so projection cost "
        "would be billed to neural inference time"
    )


def test_architecture_name_strips_every_regime_suffix() -> None:
    """Regime suffixes name an inference-time choice, never an architecture."""
    for key in (
        "full_cascade_finetune_projected_cold",
        "full_cascade_finetune_projected_smoothed",
        "full_cascade_finetune_projected_priortarget",
    ):
        assert evaluate.architecture_name(key) == "full_cascade_finetune_projected"
    # A plain name is untouched.
    assert evaluate.architecture_name("module1_stage1") == "module1_stage1"


def test_projection_target_defaults_to_the_model() -> None:
    """Verify that the projection objective target defaults to the model output."""
    assert evaluate._projection_target_source({"projection": {"enabled": True}}) == "model"


def test_projection_target_can_select_the_prior() -> None:
    """The control regime: project the route prior, not the cascade output."""
    assert evaluate._projection_target_source(
        {"projection": {"enabled": True, "target": "prior"}}
    ) == "prior"


def test_unknown_projection_target_is_rejected() -> None:
    """Verify that an invalid projection.target value raises ValueError."""
    with pytest.raises(ValueError, match="projection.target must be one of"):
        evaluate._projection_target_source({"projection": {"target": "cascade"}})


def test_target_and_init_are_independent_axes() -> None:
    """Both must be resolvable to every combination, or the regimes collapse.

    Guards against re-introducing the aliasing that made cold and warm solve two
    DIFFERENT problems rather than one problem from two starting points.
    """
    combos = {
        ("model", "model"),
        ("model", "prior"),
        ("model", "smoothed"),
        ("prior", "prior"),
    }
    for target, init in combos:
        cfg = {"projection": {"enabled": True, "target": target, "init": init}}
        assert evaluate._projection_target_source(cfg) == target
        assert evaluate._projection_init_source(cfg, "x_projected") == init


def test_minjerk_regime_suffix_is_stripped_for_architecture() -> None:
    """Regression: `_minjerk` was initially missing from the suffix list.

    An unstripped suffix fails `build_model_from_config` outright AND, worse, would
    miss `_forward_batch`'s cascade dispatch, silently skipping the boundary envelope.
    """
    assert evaluate.architecture_name(
        "full_cascade_finetune_projected_minjerk"
    ) == "full_cascade_finetune_projected"


def test_minjerk_is_a_valid_initialisation() -> None:
    """Verify that projection.init='minjerk' is accepted as a valid initialisation."""
    assert evaluate._projection_init_source(
        {"projection": {"enabled": True, "init": "minjerk"}}, "x_projected"
    ) == "minjerk"


def test_two_stage_runtime_includes_both_stages() -> None:
    """The min-jerk seed is part of the method's cost, not a free preprocessing step.

    Reporting only stage B's runtime would roughly halve the stated projection cost.
    """
    source = _run_evaluation_source()
    assert 'stage_a_accum["runtime_sec"]' in source
    combine = source.index('runtime_metrics["projection_runtime_s"] = (')
    tail = source[combine:combine + 300]
    assert 'proj_accum["projection_runtime_sec"] + stage_a_accum["runtime_sec"]' in tail, (
        "two-stage projection runtime must be the SUM of both stages"
    )
