# TRAC: Regression test: the hp_sweep batch-feasibility probe must run its forward +.
#
# Copyright (c) 2026 Kevin Yu, Tao Guo, Constantinos Antoniou, Panagiotis Angeloudis
# SPDX-License-Identifier: MIT
#
# Part of the code release for:
#   K. Yu, T. Guo, C. Antoniou, P. Angeloudis. "Vehicle Trajectory Reconstruction with
#   Admissible Controls from Entry and Exit Observations at Intersections."

"""Regression test: the hp_sweep batch-feasibility probe must run its forward +
backward with the model in train mode.

Root cause it guards (2026-06-09): baselines run with stage="baseline", and
scripts.train._configure_for_stage leaves any non stage1-4 plan in eval mode. The
probe does a real loss.backward(), and a model left in eval mode makes cuDNN RNN
backward raise "cudnn RNN backward can only be called in training mode", which
sank the trajectron_pp and mtrajrec Phase S sweeps while the MLP and attention
methods (which have no cuDNN RNN) passed. The fix mirrors run_training by forcing
model.train() before the probe step.

CPU-only: cuDNN RNN backward only raises on GPU, so this test does not reproduce
the exact RuntimeError. It instead pins the fix mechanism (the model is in train
mode at the moment the probe computes the loss it backpropagates) plus the
underlying _configure_for_stage behaviour that creates the requirement.
"""
from __future__ import annotations

import argparse
from typing import Any

import pytest
import torch
import torch.nn as nn

import trac.models.capacity as capacity_mod
import trac.utils as utils_mod
import scripts.train as train_mod
from trac.calibration import _probe


def test_configure_for_stage_baseline_leaves_model_in_eval() -> None:
    """The root cause: stage="baseline" maps to eval mode via the fallback branch,
    so the probe has to re-enable train mode itself before the backward pass."""
    model = nn.LSTM(2, 3, batch_first=True)
    model.train()
    train_mod._configure_for_stage(model, "baseline")
    assert model.training is False


class _RNNProbeModel(nn.Module):
    """Tiny RNN-bearing model standing in for the trajectron_pp / mtrajrec adapters."""

    def __init__(self) -> None:
        """Initialise the LSTM and linear projection layers."""
        super().__init__()
        self.rnn = nn.LSTM(2, 3, batch_first=True)
        self.head = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - the fake loss does not call forward
        """Run the LSTM and linear head over an input sequence.

        Args:
            x: Input sequence tensor of shape ``(B, T, 2)``.

        Returns:
            Output tensor of shape ``(B, T, 1)``.
        """
        out, _ = self.rnn(x)
        return self.head(out)


def test_probe_runs_backward_in_train_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the stage resolved to "baseline" (which _configure_for_stage maps to
    eval), the probe must still be in train mode when it computes the loss it
    backpropagates. Removing the probe's model.train() flips this to False."""
    model = _RNNProbeModel()
    captured: dict[str, bool] = {}

    def fake_loss(
        m: nn.Module,
        batch: dict[str, Any],
        stage: str,
        config: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Record whether the model is in train mode and return a differentiable loss.

        Args:
            m: Model under test.
            batch: Synthetic batch dictionary.
            stage: Training stage identifier.
            config: Configuration mapping.

        Returns:
            Tuple of scalar loss tensor and empty metrics dictionary.
        """
        captured["training"] = m.training
        loss = sum(p.sum() for p in m.parameters())
        return loss, {}

    monkeypatch.setattr(capacity_mod, "build_model_from_config", lambda config: model)
    monkeypatch.setattr(utils_mod, "assign_device", lambda spec: torch.device("cpu"))
    monkeypatch.setattr(utils_mod, "load_yaml", lambda path: {})
    monkeypatch.setattr(train_mod, "make_training_plan", lambda config: object())
    monkeypatch.setattr(train_mod, "_stage_from_plan", lambda plan, config: "baseline")
    monkeypatch.setattr(train_mod, "_build_dataloader", lambda *a, **k: [{}])
    monkeypatch.setattr(
        train_mod, "build_optimizer", lambda m, config: torch.optim.SGD(m.parameters(), lr=0.0)
    )
    monkeypatch.setattr(train_mod, "_compute_batch_loss", fake_loss)

    args = argparse.Namespace(
        config="cfg.yaml",
        data_root="artifacts/",
        batch=32,
        margin_frac=0.9,
        scan_k=8,
        device="cpu",
        self_check=False,
    )
    rc = _probe._probe_once(args)

    assert rc == 0
    assert captured.get("training") is True
