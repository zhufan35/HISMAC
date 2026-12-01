#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C0 arm for step38 experiment A: a continuous leaky-integrator DG.

This file does NOT modify the original model.  It imports `HippoModel_patched.py`
unchanged, re-exports everything, and then redefines `HippoSNNModel` so that the
DG module is replaced *after* construction by a continuous leaky integrator that
has the same parameter shapes and is initialised by copying the original DG's
parameters.  Consequences:

  * EC / CA3 / CA1 / heads are bit-identical to the S arm;
  * the DG parameters start from exactly the same values;
  * the only differences are: no threshold, no spike, no reset, no surrogate
    gradient, and the pooled branch is GELU(v) instead of a windowed firing rate;
    with `--spike-sparsity-weight 0` the firing-rate regulariser is also absent.

Definition (fixed before running, per step38 section 3.A1):
    I_t     = W_dg z_t
    v_t     = rho * v_{t-1} + dt * I_t,        rho = 1 - dt/tau
    r_t     = GELU(v_t)
    f_t     = LN([ AvgPool^causal_8(r)_t ; W_m v_t ])      in R^160
"""

import importlib.util
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "hismac.py",
)
_spec = importlib.util.spec_from_file_location("hippo_base_for_c0", _BASE_PATH)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

# re-export the original public surface (HippoConfig, CA3Memory, ...)
for _k, _v in vars(_base).items():
    if not _k.startswith("__"):
        globals().setdefault(_k, _v)


class ContinuousDG(nn.Module):
    """Same shapes and same recurrence as the LIF module, minus spike dynamics."""

    def __init__(self, cfg):
        super(ContinuousDG, self).__init__()
        self.cfg = cfg
        self.input_current = nn.Linear(cfg.ec_dim, cfg.dg_neurons, bias=False)
        self.register_buffer("tau", torch.tensor(float(cfg.dg_tau)))
        self.register_buffer("base_v_th", torch.tensor(float(cfg.dg_v_th)))
        if cfg.dg_use_membrane_trace:
            self.mem_proj = nn.Linear(cfg.dg_neurons, cfg.dg_mem_dim)
            out_dim = cfg.dg_neurons + cfg.dg_mem_dim
        else:
            self.mem_proj = None
            out_dim = cfg.dg_neurons
        self.output_dim = out_dim
        self.norm = nn.LayerNorm(out_dim) if cfg.dg_layernorm else nn.Identity()

    def forward(self, ec):
        batch, seq_len, _ = ec.shape
        device = ec.device
        rho = 1.0 - float(self.cfg.dg_dt) / float(self.cfg.dg_tau)
        dt = float(self.cfg.dg_dt)

        current_seq = self.input_current(ec)
        v = torch.zeros(batch, self.cfg.dg_neurons, device=device)
        # Build the state trace by in-place assignment into a preallocated tensor,
        # exactly as the original LIF module does.  Collecting 128 tensors in a
        # Python list and stacking them produced an autograd graph whose backward
        # traversal exhausted the interpreter stack (RecursionError, then a hard
        # crash once the recursion limit was raised); the in-place form keeps the
        # graph shape identical to the module that already trains successfully.
        membrane = ec.new_zeros(batch, seq_len, self.cfg.dg_neurons)
        for t in range(seq_len):
            v = rho * v + dt * current_seq[:, t]
            membrane[:, t, :] = v

        r = F.gelu(membrane)
        x = r.transpose(1, 2)                            # (B, N, T)
        w = int(self.cfg.spike_count_window)
        if w > 1:
            x = F.pad(x, (w - 1, 0))
            x = F.avg_pool1d(x, kernel_size=w, stride=1)
        r_bar = x.transpose(1, 2)                        # (B, T, N)

        if self.mem_proj is not None:
            feats = torch.cat([r_bar, self.mem_proj(membrane)], dim=-1)
        else:
            feats = r_bar
        feats = self.norm(feats)
        return {"dg_features": feats, "spikes": None, "spike_counts": None,
                "membrane": None, "thresholds": None,
                "spike_rate": r.mean()}


class HippoSNNModel(_base.HippoSNNModel):
    def __init__(self, cfg, *a, **k):
        super(HippoSNNModel, self).__init__(cfg, *a, **k)
        # build the replacement under a forked RNG stream so the global stream --
        # and therefore the data order -- stays identical to the S arm
        rng = torch.get_rng_state()
        try:
            dg = ContinuousDG(cfg)
        finally:
            torch.set_rng_state(rng)
        dg = dg.to(next(self.parameters()).device)
        # copy the original DG parameters so both arms start from the same values
        dg.load_state_dict(self.dg.state_dict())
        self.dg = dg
