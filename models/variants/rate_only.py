#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parameter-matched rate-only DG readout for the step133 ablation.

This file does not modify ``HippoModel_patched.py``.  It imports that model
unchanged, replaces the DG module after construction, and copies the original
DG state dict.  Spiking dynamics, thresholds, resets, surrogate gradients, the
128-dimensional sliding firing rate, and all downstream EC/CA3/CA1 paths stay
intact.  The only architectural change is that the existing 32-dimensional
``mem_proj`` readout receives the same 128-dimensional sliding firing-rate
tensor as the first DG branch instead of the membrane trace.
"""

import importlib.util
import os

import torch
import torch.nn as nn

_BASE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "hismac.py",
)
_spec = importlib.util.spec_from_file_location("hippo_base_for_rate_only", _BASE_PATH)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

# Re-export the original public surface used by run_hippo_full_metrics.py.
for _key, _value in vars(_base).items():
    if not _key.startswith("__"):
        globals().setdefault(_key, _value)


class RateOnlyDG(_base.DGSNNPatternSeparator):
    """Original spiking DG with its existing 128->32 readout fed by rates."""

    def forward(self, ec):
        batch, seq_len, _ = ec.shape
        device = ec.device

        v = torch.zeros(batch, self.cfg.dg_neurons, device=device)
        adaptive_add = torch.zeros_like(v)
        refractory = (
            torch.zeros_like(v) if self.cfg.dg_refractory_steps > 0 else None
        )

        tau = self.tau.to(device)
        base_v_th = self.base_v_th.to(device)
        current_seq = self.input_current(ec)
        spikes = ec.new_zeros(batch, seq_len, self.cfg.dg_neurons)

        need_membrane = (
            self.cfg.dg_use_membrane_trace or self.cfg.dg_return_diagnostics
        )
        need_thresholds = self.cfg.dg_return_diagnostics
        membrane = (
            ec.new_zeros(batch, seq_len, self.cfg.dg_neurons)
            if need_membrane
            else None
        )
        thresholds = (
            ec.new_zeros(batch, seq_len, self.cfg.dg_neurons)
            if need_thresholds
            else None
        )

        for t in range(seq_len):
            current = current_seq[:, t]
            v = v + (-v / tau + current) * self.cfg.dg_dt

            if self.cfg.dg_adaptive_threshold:
                v_th = base_v_th + adaptive_add
            else:
                v_th = base_v_th.expand_as(v)

            if self.cfg.dg_refractory_steps > 0:
                can_spike = (refractory <= 0).float()
            else:
                can_spike = 1.0

            spike = _base.spike_fn(v, v_th) * can_spike
            spikes[:, t, :] = spike

            if need_membrane:
                membrane[:, t, :] = v
            if need_thresholds:
                thresholds[:, t, :] = v_th

            v = v - spike * v_th

            if self.cfg.dg_adaptive_threshold:
                adaptive_add = (
                    self.cfg.dg_threshold_decay * adaptive_add
                    + self.cfg.dg_threshold_beta * spike
                )

            if self.cfg.dg_refractory_steps > 0:
                refractory = torch.clamp(refractory - 1, min=0)
                refractory = torch.where(
                    spike > 0,
                    torch.full_like(
                        refractory, float(self.cfg.dg_refractory_steps)
                    ),
                    refractory,
                )

        spike_counts = _base.sliding_spike_count(
            spikes, self.cfg.spike_count_window
        )

        if self.cfg.dg_use_membrane_trace:
            # Step133: reuse the existing projection and its dimensions.
            rate_small = self.mem_proj(spike_counts)
            dg_features = torch.cat([spike_counts, rate_small], dim=-1)
        else:
            dg_features = spike_counts

        dg_features = self.norm(dg_features)
        spike_rate = spikes.mean()

        if not self.cfg.dg_return_diagnostics:
            spikes_out = None
            spike_counts_out = None
            membrane_out = None
            thresholds_out = None
        else:
            spikes_out = spikes
            spike_counts_out = spike_counts
            membrane_out = membrane
            thresholds_out = thresholds

        return {
            "dg_features": dg_features,
            "spikes": spikes_out,
            "spike_counts": spike_counts_out,
            "membrane": membrane_out,
            "thresholds": thresholds_out,
            "spike_rate": spike_rate,
        }


class HippoSNNModel(_base.HippoSNNModel):
    def __init__(self, cfg, *args, **kwargs):
        super(HippoSNNModel, self).__init__(cfg, *args, **kwargs)

        # Preserve the global RNG stream so data order matches the S arm.
        rng = torch.get_rng_state()
        try:
            dg = RateOnlyDG(cfg)
        finally:
            torch.set_rng_state(rng)

        dg = dg.to(next(self.parameters()).device)
        dg.load_state_dict(self.dg.state_dict())
        self.dg = dg
