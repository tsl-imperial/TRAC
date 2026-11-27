# TRAC

Kevin Yu<sup>1</sup>, Tao Guo<sup>2</sup>, Constantinos Antoniou<sup>2</sup>, Panagiotis Angeloudis<sup>1</sup>

<sup>1</sup>Imperial College London, UK &nbsp; <sup>2</sup>Technical University of Munich, Germany

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10--3.12-blue.svg" alt="Python 3.10 to 3.12"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/built%20with-PyTorch-ee4c2c.svg" alt="PyTorch"></a>
</p>

TRAC (Trajectory Reconstruction with Admissible Controls) is the official implementation of *"Vehicle Trajectory Reconstruction with Admissible Controls from Entry and Exit Observations at Intersections"*. Given only entry and exit boundary states of a motorised vehicle traversing an intersection or roundabout, TRAC combines a lanelet-map route prior, a three-stage neural residual cascade with a normalized quartic boundary envelope, and a lifted CasADi IPOPT feasibility projection to recover dense interior trajectories whose implied speed, acceleration, and yaw rate satisfy physical bounds.

<p align="center">
  <img src="assets/teaser.png" alt="TRAC roundabout reconstruction overview" width="100%">
  <br>
  <em>One car turning left through a roundabout observed only at entry and exit, comparing ground truth, existing approaches, and TRAC across spatial path, speed, and acceleration profiles.</em>
</p>

## Installation

```bash
git clone https://github.com/tsl-imperial/TRAC.git && cd TRAC
bash setup.sh                     # requires uv, macOS or Linux CPU
uv sync --frozen --extra cuda12   # Linux with CUDA 12 (versions used for the paper)
uv run pytest                     # fast CPU smoke test
```

Prefix commands below with `uv run`, or activate `.venv` first. On Linux x86_64, `uv sync` installs the `lanelet2` wheel from PyPI automatically. On macOS, `lanelet2` does not publish a PyPI wheel, so a separate conda-forge or system installation of `lanelet2` is required only if you run raw OSM map preprocessing (`scripts/build_lanelet_graphs.py`). All model training, evaluation, projection, and unit tests run without `lanelet2` once processed map graphs exist.

## Data and checkpoints

We do not redistribute the raw datasets. Request access to both drone datasets from levelXdata for non-commercial research use at [inD](https://levelxdata.com/ind-dataset/) and [rounD](https://levelxdata.com/round-dataset/). Place the extracted archives under `data/` using the layout below.

```text
data/
  inD-dataset/
    data/              # *_tracks.csv, *_tracksMeta.csv, *_recordingMeta.csv
    maps/
      lanelets/        # location*.osm
  rounD-dataset/
    data/              # *_tracks.csv, *_tracksMeta.csv, *_recordingMeta.csv
    maps/
      lanelets/        # location*.osm
```

After trimming 1 s from each end, dropping stationary and loitering ego vehicles, and applying the 60 s reconstruction-horizon cap, the merged dataset contains 21,424 entry-to-exit motorised vehicle trajectories stratified 70/15/15 by ego vehicle class (matching Table 1 of the paper).

| Dataset | Locations | Train | Val | Test | Total |
|---|---:|---:|---:|---:|---:|
| inD | 4 | 5,487 | 1,152 | 1,197 | 7,836 |
| rounD | 3 | 9,517 | 2,054 | 2,017 | 13,588 |
| **Total** | **7** | **15,004** | **3,206** | **3,214** | **21,424** |

Run the full preprocessing pipeline with a single command.

```bash
uv run ./run_all.sh --preprocess
```

You can also invoke each preprocessing script individually when developing or inspecting intermediate outputs.

```bash
uv run python scripts/build_lanelet_graphs.py data/inD-dataset/data data/inD-dataset/maps/lanelets --dataset-name ind --output-dir data/processed_maps/ind
uv run python scripts/build_entry_exit_dataset.py data/inD-dataset/data --dataset-name ind --artifacts-dir artifacts --graph-dir data/processed_maps/ind --context-prior-mode sidecar
uv run python scripts/build_splits.py --scene-index-dir artifacts/scene_index --output-dir artifacts/splits --seed 42
uv run python scripts/precompute_geometric_adjacency.py --config configs/experiments/module12_stage2_geometric.yaml --data-root artifacts/
```

Pretrained checkpoints are not tracked in this repository. All baseline and TRAC checkpoints are reproduced locally with `uv run ./run_all.sh --train-baselines --train-cascade` using the locked capacities, graph selection, and loss weights shipped under [configs/calibration/](configs/calibration/).

## Using the code

The snippet below runs the four TRAC stages (Module 1 residual BiLSTM, Module 2 spatio-temporal interaction block, 4D unicycle state derivation and Module 3 kinematic regularizer, and Module 4 CasADi IPOPT feasibility projection) on a synthetic ego trajectory.

```python
import torch
from trac.models import (
    EndpointResidualModel,
    InteractionGraphConfig,
    KinematicRegularizer,
    SpatioTemporalInteractionBlock,
    apply_boundary_envelope,
    derive_4d_state_from_positions,
)
from trac.optim import ProjectionBounds
from trac.optim.unicycle_projector import CasADiUnicycleProjector

dt = 0.04
steps = 50
tau = torch.linspace(0.0, 1.0, steps)
ego_prior_xy = torch.stack([20.0 * tau, 2.0 * torch.sin(torch.pi * tau)], dim=-1).unsqueeze(0)
ego_mask = torch.ones(1, steps, dtype=torch.bool)
ego_static = torch.tensor([[4.5, 1.8, 0.0]])  # [length_m, width_m, class_id]

m1 = EndpointResidualModel(hidden_dim=128)
m2 = SpatioTemporalInteractionBlock(InteractionGraphConfig(graph_mode="geometric_static", hidden_dim=24))
m3 = KinematicRegularizer(state_dim=4, hidden_dim=48)
projector = CasADiUnicycleProjector(
    bounds=ProjectionBounds(max_speed_mps=30.0, max_acceleration_mps2=5.0, max_yaw_rate_radps=float(torch.pi / 4)),
    control_effort_weight_accel=3.0,
    control_effort_weight_yaw=0.5,
)

with torch.no_grad():
    m1_out = m1(ego_prior_xy, ego_mask=ego_mask, ego_static_features=ego_static)
    m2_out = m2(
        ego_positions_xy=m1_out["corrected_ego_xy"],
        ego_mask=ego_mask,
        ego_prior_xy=ego_prior_xy,
        context_prior_xy=torch.zeros(1, 0, steps, 2),
        dt=dt,
    )
    m2_xy, _ = apply_boundary_envelope(m1_out["corrected_ego_xy"], m2_out["ego_interaction_residual_xy"], mask=ego_mask)
    state_4d = derive_4d_state_from_positions(m2_xy, mask=ego_mask, dt=dt)
    smoothed_4d = m3(state_4d, mask=ego_mask)["smoothed_state"]
    init_4d = derive_4d_state_from_positions(ego_prior_xy, mask=ego_mask, dt=dt)
    projected = projector.project(
        smoothed_4d,
        mask=ego_mask,
        start_state=smoothed_4d[:, 0],
        end_state=smoothed_4d[:, -1],
        dt=dt,
        init_state=init_4d,
    )
```

For config-driven training and evaluation of a single experiment YAML under [configs/experiments/](configs/experiments/), invoke `scripts/train.py` and `scripts/evaluate.py` directly.

```bash
uv run python scripts/train.py --config configs/experiments/module1_stage1.yaml --data-root artifacts/ --output-dir artifacts/train/module1_stage1_demo
uv run python scripts/evaluate.py --config configs/experiments/module1_stage1_test.yaml --data-root artifacts/ --checkpoint artifacts/train/module1_stage1_demo/checkpoint.pt --output artifacts/eval/module1_stage1_demo_test.json
```

## Reproducing the paper

Run [run_all.sh](run_all.sh) from the repository root inside the project environment. Each flag runs the prerequisites its table or figure requires, and shared stages execute at most once when flags are combined. Pass `--dry-run` to inspect the exact command sequence without running anything, and `--help` to view GPU, seed, and projection-worker overrides.

```bash
uv run ./run_all.sh --dry-run --all
uv run ./run_all.sh --gpus 0 --seeds 0,1,2 --projection-workers 32 --table2 --fig3
```

| Paper item | Command | Output | Hardware / runtime |
|---|---|---|---|
| Table 1, dataset and split summary | `uv run ./run_all.sh --table1` | `artifacts/analysis/dataset_split_counts/split_counts.{json,txt}` | CPU, under 1 min after preprocessing |
| Table 2, test reconstruction accuracy | `uv run ./run_all.sh --table2` | `artifacts/analysis/headline_test.json` | GPU + 32 CPU workers, ~9 min/seed projected eval after training |
| Table 3, implied-control quartiles and bounds | `uv run ./run_all.sh --table3` | `artifacts/analysis/per_step_controls/`, `artifacts/analysis/central_violation/` | GPU + 32 CPU workers, ~1 h after training |
| Table 4, downstream emissions and safety proxies | `uv run ./run_all.sh --table4` | `artifacts/analysis/headline_test.json` | Shared with Table 2 |
| Table 5, hyperparameter grids and selected values | `uv run ./run_all.sh --table5` | `artifacts/analysis/hyperparameters_summary.json` | CPU, under 1 min (exports locked `configs/calibration/*.yaml`) |
| Table 6, stagewise cascade ablation | `uv run ./run_all.sh --table6` | `artifacts/eval/stagewise_test.json`, `artifacts/analysis/central_violation_stages_test.json` | GPU + 32 CPU workers, ~20 min after cascade training |
| Table 7, inference runtime breakdown | `uv run ./run_all.sh --table7` | `artifacts/analysis/eval_batch32/runtime_table_test.txt` | Idle GPU + 32 CPU workers, ~1 h for full batch-32 test pass |
| Figure 1, roundabout teaser | `uv run ./run_all.sh --fig1` | `artifacts/figures/teaser_clear.{pdf,png}` | GPU + CPU, ~5 min after test eval |
| Figure 2, reconstruction pipeline diagram | Drawn in LaTeX (TikZ) | No code artifact | Not applicable |
| Figure 3, ADE CDF and ADE vs duration | `uv run ./run_all.sh --fig3` | `artifacts/figures/fig3_ade_cdf.pdf`, `artifacts/figures/fig6_ade_vs_duration.pdf` | CPU after per-sequence export |
| Figure 4, speed and acceleration profiles | `uv run ./run_all.sh --fig4` | `artifacts/figures/fig2_control_profiles.pdf` | GPU + CPU, ~5 min after per-sequence export |
| Figure 5, constraint satisfaction curves | `uv run ./run_all.sh --fig5` | `artifacts/figures/fig4_constraint_satisfaction.pdf` | GPU + 32 CPU workers, ~15 min after training |
| Figure 6, qualitative percentile casebook | `uv run ./run_all.sh --fig6` | `artifacts/figures/fig1_qualitative_overlay.pdf` | Shared with Figure 4 |

Run `--table7` alone on an idle machine when reproducing timing measurements because it reports wall-clock inference latency. Passing `--all` executes Table 7 last.

## Smoke test

The default pytest suite runs the fast CPU tier in under 10 minutes without external datasets or a GPU, exercising data collation, route priors, boundary envelopes, Modules 1 to 3, baselines, physics losses, emissions and safety proxies, and CasADi IPOPT projection on synthetic fixtures.

```bash
uv run pytest
```

Run the slow end-to-end integration tier explicitly when needed.

```bash
uv run pytest -m slow
```

## Hardware and runtime

Reference evaluation and timing measurements in the paper were collected in one session at evaluation batch size 32 across the 3,214 test trajectories on a single workstation with 1 NVIDIA RTX 3090 GPU (24 GiB VRAM), a 64-core AMD Ryzen Threadripper 3990X CPU, and 251 GiB RAM.

Per-trajectory inference costs for TRAC break down into roughly 32.9 ms for shared per-sample assembly (track-store reads, slicing, context loading, and precomputed route-prior reads across 4 DataLoader workers), 97.2 ms for the neural cascade forward pass on GPU (processing ego and all overlapping context agents through the shared Module 1 encoder), and 55.5 ms for the CasADi IPOPT projection amortised over a 32-process CPU pool. On a single CPU process, the identical IPOPT solve costs 502 ms per trajectory. Because assembly overlaps with neural inference and projection during batched evaluation, one full projected test seed finishes in roughly 9 minutes of measured wall clock on the reference workstation.

The CasADi worker pool spawns independent processes with roughly 2 GiB baseline RAM per worker, so tune `--projection-workers` (or `TRAC_PROJECTION_WORKERS`) to fit available system memory. Multi-GPU training dispatchers under [scripts/shell/](scripts/shell/) (`run_phase4_baselines_multigpu.sh`, `run_module1_multigpu.sh`, `run_module2_multigpu.sh`, `run_module3_multigpu.sh`, `run_stage4_multigpu.sh`) balance seed jobs across multiple CUDA devices via `--gpus 0,1`.

## Determinism and seeds

Every training entry point calls `trac.utils.seed_everything`, which seeds Python `random`, NumPy, PyTorch CPU, and PyTorch CUDA random number generators. The dataset split manifest is generated once with `--seed 42` and shared identically across all methods and seeds. Every learned baseline and TRAC stage is trained across three independent seeds (`0, 1, 2`), and paper tables report mean and standard deviation across those three seeds.

Classical baselines (`prior_only`, `minimum_jerk`, `kalman`) and the CasADi IPOPT feasibility projection are deterministic given fixed inputs and solver tolerances. Evaluation draws no random samples. Small run-to-run numerical differences can still occur during GPU training due to non-deterministic cuDNN and CUDA atomic reductions and asynchronous DataLoader prefetching, and these variations remain within the reported cross-seed standard deviations.

## Repository layout

```text
TRAC/
  assets/               # README teaser figure
  configs/
    calibration/        # Locked capacity grids, saturation budgets, graph lock, loss weights
    experiments/        # Per-model and per-stage YAML configs
    figure_style.yaml   # Publication matplotlib style settings
  docs/                 # Data, model, interaction, evaluation contracts, and third-party licences
  scripts/
    experiments/        # Table assembly, control statistics, and figure rendering scripts
    shell/              # Preprocessing and multi-GPU training orchestrators
    train.py            # Single-config training CLI
    evaluate.py         # Single-config evaluation CLI
  src/trac/
    baselines/          # Prior-only, minimum-jerk, EKF-RTS, Residual MLP, Trajectron++, MTrajRec, Transformer
    calibration/        # Hyperparameter and loss-weight sweep helpers
    data/               # Preprocessing, HDF5 track store, dataset loader, collation
    eval/               # VT-Micro emissions, safety proxies, breakdowns, diagnostics
    losses/             # Physics regularization and kinematic smoothness losses
    models/             # Modules 1 to 3, boundary envelope, 4D state derivation, capacity mapping
    optim/              # Feasibility problem builder and lifted CasADi IPOPT unicycle projector
    priors/             # Lanelet graph builder, endpoint matching, Catmull-Rom / Bezier route priors
    reporting/          # Shared evaluation results schema
    visualization/      # Figure styling helpers
  tests/                # Unit and integration pytest suite
  third_party/          # Vendored upstream baseline code (Trajectron++, MTrajRec) with licences
  run_all.sh            # Top-level reproduction runner
  setup.sh              # Fresh-clone environment setup script
```

## Licence

This repository is released under the MIT Licence, see [LICENSE](LICENSE). Vendored third-party baseline code retains its upstream MIT licence as summarised below and documented in [docs/third_party_licences.md](docs/third_party_licences.md).

| Component | Upstream | Licence | Pinned commit | Licence file |
|---|---|---|---|---|
| Trajectron++ | [StanfordASL/Trajectron-plus-plus](https://github.com/StanfordASL/Trajectron-plus-plus) | MIT | `1031c7bd1a444273af378c1ec1dcca907ba59830` | [third_party/trajectron_pp/LICENSE](third_party/trajectron_pp/LICENSE) |
| MTrajRec | [huiminren/MTrajRec](https://github.com/huiminren/MTrajRec) | MIT | `f9c1f24311d77c68b1000bc6bb62e26d09841390` | [third_party/mtrajrec/LICENSE](third_party/mtrajrec/LICENSE) |

The inD and rounD datasets are governed by their own non-commercial research licences from levelXdata and are not included in this repository.

## Contact

For bug reports, reproduction questions, or feature requests, please open an issue on [GitHub Issues](https://github.com/tsl-imperial/TRAC/issues). This work was developed at the Transport Systems and Logistics Laboratory, Imperial College London, in collaboration with the Chair of Transportation Systems Engineering, Technical University of Munich.
