#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step160 model-only ablations around the frozen HISMAC implementation."""

import importlib.util
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


VARIANTS_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.dirname(VARIANTS_DIR)
BASE_MODEL = os.path.join(MODELS_DIR, "hismac.py")

spec = importlib.util.spec_from_file_location(
    "step160_base_hippo", BASE_MODEL
)
_base = importlib.util.module_from_spec(spec)
sys.modules["step160_base_hippo"] = _base
spec.loader.exec_module(_base)

HippoConfig = _base.HippoConfig
BaseHippoSNNModel = _base.HippoSNNModel


class _ECBranchAblation(BaseHippoSNNModel):
    branch_mode = None

    def _prepare_ec_dg(self, ec):
        ec_coarse = self.dg_prepool(
            ec.transpose(1, 2)
        ).transpose(1, 2)
        ec_fine = self.dg_prepool_fine(
            ec.transpose(1, 2)
        ).transpose(1, 2)
        ec_fine = F.avg_pool1d(
            ec_fine.transpose(1, 2),
            kernel_size=2,
            stride=2,
        ).transpose(1, 2)
        if self.branch_mode == "coarse":
            return ec_coarse
        if self.branch_mode == "fine":
            return self.fine_proj(ec_fine)
        raise ValueError("Unknown EC branch mode")

    def forward(self, x, profile=False):
        ec = self.ec(x)
        ec_dg = self._prepare_ec_dg(ec)
        dg_out = self.dg(ec_dg)
        dg_features = dg_out["dg_features"]

        if self.ec_to_ca3 is not None:
            ec_ca3 = self.ec_to_ca3(ec_dg)
            ca3_in = torch.cat([dg_features, ec_ca3], dim=-1)
        else:
            ca3_in = dg_features
        ca3 = self.ca3(ca3_in)

        if self.ec_to_ca1 is not None:
            ec_ca1 = self.ec_to_ca1(ec[:, -1:, :])
            ca1_in = torch.cat([ca3[:, -1:, :], ec_ca1], dim=-1)
        else:
            ca1_in = ca3[:, -1:, :]
        ca1_out = self.ca1(ca1_in)

        return {
            "logits": ca1_out["logits"],
            "base_logits": ca1_out["base_logits"],
            "mode_logits": ca1_out["mode_logits"],
            "entropy": ca1_out["entropy"],
            "entropy_t": ca1_out["entropy_t"],
            "should_update": ca1_out["should_update"],
            "ca1_signal": ca1_out["ca1_signal"],
            "ec": ec,
            "ec_dg": ec_dg,
            "dg_features": dg_features,
            "spikes": dg_out["spikes"],
            "spike_counts": dg_out["spike_counts"],
            "membrane": dg_out["membrane"],
            "thresholds": dg_out["thresholds"],
            "spike_rate": dg_out["spike_rate"],
            "ca3": ca3,
        }


class CoarseOnlyHippoSNNModel(_ECBranchAblation):
    branch_mode = "coarse"


class FineOnlyHippoSNNModel(_ECBranchAblation):
    branch_mode = "fine"


class MeanPoolProjection(nn.Module):
    """Mean over time followed by a trainable 160-to-128 projection."""

    def __init__(self, input_dim, hidden_dim):
        super(MeanPoolProjection, self).__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        pooled = x.mean(dim=1)
        return self.proj(pooled).unsqueeze(1)


class MeanPoolCA3HippoSNNModel(BaseHippoSNNModel):
    """Replace the recurrent CA3 with mean pooling and one linear map."""

    def __init__(self, cfg):
        super(MeanPoolCA3HippoSNNModel, self).__init__(cfg)
        ca3_input_dim = self.dg.output_dim + max(
            0, cfg.ec_to_ca3_dim
        )
        self.ca3 = MeanPoolProjection(ca3_input_dim, cfg.ca3_hidden)


def count_active_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    if isinstance(model, CoarseOnlyHippoSNNModel):
        unused = list(model.dg_prepool_fine.parameters())
        unused += list(model.fine_proj.parameters())
        return int(total - sum(parameter.numel() for parameter in unused))
    if isinstance(model, FineOnlyHippoSNNModel):
        unused = list(model.dg_prepool.parameters())
        return int(total - sum(parameter.numel() for parameter in unused))
    return int(total)

