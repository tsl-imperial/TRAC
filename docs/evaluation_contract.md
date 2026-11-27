# Evaluation Contract

This document defines the evaluation protocol shared across baselines, cascade ablations, feasibility projection variants, and downstream proxy metrics in TRAC.

## Baseline set

All models train and evaluate on the same preprocessed splits, metrics, and runtime accounting rules.

- **Deterministic classical baselines.** `prior_only`, `minimum_jerk`, and `kalman` (extended Kalman filter with Rauch-Tung-Striebel backward smoothing).
- **Learned baselines.** `residual_mlp`, `transformer_interp`, `trajectron_pp` (`strict` and `native` modes), and `mtrajrec` (`strict` and `native` modes).

## Learned-stage and projection comparisons

The evaluation harness supports stagewise evaluation across `module1_stage1`, `module12_stage2_geometric`, `module123_stage3`, `full_cascade_finetune` (TRAC without projection), `full_cascade_finetune_projected_cold` (TRAC without control-effort terms), and `full_cascade_finetune_projected_ce_cold` (full TRAC).

The manuscript treats the CasADi IPOPT feasibility projection as a core component of TRAC. In code, the projection runs as a separately invoked inference stage so its accuracy impact, solver diagnostics, and runtime can be measured independently from the neural cascade.

## Metric families

- **Reconstruction accuracy.** ADE, FDE, MDE, and Miss@1m computed on masked `[x, y]` positions.
- **Kinematic recovery and physical feasibility.** Derived speed and heading RMSE (`rmse_v`, `rmse_theta`), central-difference acceleration and yaw-rate quartiles, within-bounds percentages at 0.1 percent relative tolerance, and central bound-violation penalties.
- **Runtime accounting.** Shared per-sample assembly time, model forward or smoother solve time, and projection solve time are logged separately per trajectory.
- **Downstream proxies.** VT-Micro CO2 and fuel emissions proxies (`trac.eval.emissions_vtmicro`) and surrogate safety indicators (`trac.eval.safety_proxies`, including min-TTC clipped at 1.5 s and PET clipped at 5.0 s).

## Results schema

Every evaluation record conforms to the shared JSON structure defined in `trac.reporting.results_schema`, exposing `split`, `model_name`, `metrics`, `physics_metrics`, `runtime_metrics`, `proxy_metrics`, `case_ids`, and `notes`.

## Preprocessing filters

All baselines and TRAC stages evaluate on the same filtered ego population produced by three deterministic gates.

- **Stationary-agent gate.** Drops ego tracks whose net entry-to-exit displacement is at most `0.5` m and whose maximum instantaneous speed is at most `0.5` m/s.
- **Loitering-agent gate.** Drops ego tracks with total duration at least `60.0` s and mean path speed below `0.5` m/s (targeting vehicles circling or dwelling at near-zero speed over large cumulative path lengths).
- **Reconstruction-horizon cap.** Load-time filter in `EntryExitDataset` restricting ego manoeuvres to `ego_seq_length / frame_rate <= 60.0` s.

Removed counts for the stationary and loitering gates are logged independently in `build_summary.json` during preprocessing.
