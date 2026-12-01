#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
hippo_base_model.py
===================

Canonical hippocampus-inspired SNN model backbone.

Design target
-------------
EC -> DG -> CA3 -> CA1 main stream, with residual bypasses:
    1. EC -> DG -> CA3 -> CA1
    2. EC -> CA3
    3. EC -> CA1

Biological mapping
------------------
EC  : sensory/environmental input projection.
DG  : sparse SNN pattern separation with contextual membrane dynamics.
CA3 : recurrent temporal memory, implemented as GRU by default.
CA1 : readout, uncertainty/gating signal, and mode soft-label learning.

Key principles
--------------
1. DG must be SNN-based.
2. DG output is not raw spikes; it is a sliding spike-count representation.
3. DG preserves contextual dependence: same current input A can produce different
   DG features after different prefixes, e.g. D-A vs B-A, via membrane state.
4. CA1 provides both prediction logits and auxiliary mode prediction.
5. CA1 exposes entropy-based update gating for online/selective learning.

This file only defines the model. Training loops should consume the returned
outputs and decide whether to update parameters based on outputs["should_update"].




"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Config
# ============================================================

@dataclass
class HippoConfig:
    # input/output
    input_dim: int = 1               # contextual parity: 1; HAR/PAMAP2: sensor channels
    num_classes: int = 2             # contextual parity: 2; HAR: activity classes
    mode_dim: int = 4                # contextual parity mode: 2; can be changed for soft labels

    # EC
    ec_dim: int = 64
    ec_dropout: float = 0.1

    # DG / SNN
    dg_neurons: int = 128
    dg_tau: float = 1.5
    dg_dt: float = 0.05
    dg_v_th: float = 0.08
    dg_adaptive_threshold: bool = True
    dg_threshold_beta: float = 0.02      # threshold increase after spike
    dg_threshold_decay: float = 0.95     # adaptive threshold decay
    dg_refractory_steps: int = 0
    spike_count_window: int = 8
    dg_use_membrane_trace: bool = True
    dg_layernorm: bool = True
    dg_return_diagnostics: bool = False
    dg_time_stride: int = 1
    dg_detach_interval: int = 32
    dg_mem_dim: int = 32

    # residual dimensions
    ec_to_ca3_dim: int = 16
    ec_to_ca1_dim: int = 16

    # CA3
    ca3_type: str = "gru"               # "gru" or "lstm"
    ca3_hidden: int = 128
    ca3_layers: int = 1
    ca3_dropout: float = 0.0

    # CA1
    ca1_hidden: int = 96
    ca1_layers: int = 2
    ca1_dropout: float = 0.1
    use_ca1_correction: bool = True      # CA1 can learn a corrective delta on logits
    ca1_ablation_mode: str = "full"     # "full", "base_only", "ungated"

    # gating
    entropy_threshold: float = 0.32
    gate_mode: str = "hard"             # "hard", "none"; training loop may add adaptive gate

    # loss weights, used by compute_loss helper
    aux_mode_weight: float = 0.10
    spike_sparsity_weight: float = 1e-3
    ca1_signal_sparsity_weight: float = 1e-2


# ============================================================
# Surrogate spike function
# ============================================================

class SurrogateSpike(torch.autograd.Function):
    """Rectangular-window surrogate gradient around threshold."""

    @staticmethod
    def forward(ctx, v: torch.Tensor, v_th: torch.Tensor) -> torch.Tensor:
        spike = (v >= v_th).float()
        ctx.save_for_backward(v, v_th)
        return spike

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        v, v_th = ctx.saved_tensors
        grad = ((v - v_th).abs() < 0.3).float()
        return grad_output * grad, None


spike_fn = SurrogateSpike.apply


# ============================================================
# Utility: sliding spike count
# ============================================================

def sliding_spike_count(spikes: torch.Tensor, window_len: int) -> torch.Tensor:
    """
    Convert raw spike trains into local firing-count features.

    Args:
        spikes: [B, T, N] binary spike tensor.
        window_len: number of recent timesteps counted at each t.

    Returns:
        counts: [B, T, N], normalized spike counts in [0, 1].
    """
    if window_len <= 1:
        return spikes

    # AvgPool1d over time. Padding is left-only to avoid future leakage.
    x = spikes.transpose(1, 2)  # [B, N, T]
    x = F.pad(x, (window_len - 1, 0))
    counts = F.avg_pool1d(x, kernel_size=window_len, stride=1)
    return counts.transpose(1, 2)


# ============================================================
# EC module
# ============================================================

class ECEncoder(nn.Module):
    """
    Entorhinal cortex encoder.

    Maps external/environmental time-series input into a shared latent stream.
    """

    def __init__(self, cfg: HippoConfig):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.ec_dim),
            nn.LayerNorm(cfg.ec_dim),
            nn.GELU(),
            nn.Dropout(cfg.ec_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B, T] for binary tasks or [B, T, C] for sensor tasks.
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        return self.proj(x)


# ============================================================
# DG: SNN pattern separator
# ============================================================

class DGSNNPatternSeparator(nn.Module):
    """
    Dentate gyrus module.

    The DG is an SNN. It maintains membrane potential over time, so the same
    current input can lead to different output features under different prior
    contexts. The exported DG representation is a sliding spike-count code,
    optionally concatenated with membrane trace.
    """

    def __init__(self, cfg: HippoConfig):
        super().__init__()
        self.cfg = cfg
        self.input_current = nn.Linear(cfg.ec_dim, cfg.dg_neurons, bias=False)

        self.register_buffer("tau", torch.tensor(float(cfg.dg_tau)))
        self.register_buffer("base_v_th", torch.tensor(float(cfg.dg_v_th)))

        out_dim = cfg.dg_neurons
        
        # Model detail retained from the formal implementation.
        if cfg.dg_use_membrane_trace:
            self.mem_proj = nn.Linear(cfg.dg_neurons, cfg.dg_mem_dim)
            out_dim = cfg.dg_neurons + cfg.dg_mem_dim
        else:
            self.mem_proj = None
            out_dim = cfg.dg_neurons
            
        # if cfg.dg_use_membrane_trace:
        #     out_dim += cfg.dg_neurons
        self.output_dim = out_dim
        

        self.norm = nn.LayerNorm(out_dim) if cfg.dg_layernorm else nn.Identity()

    def forward(self, ec: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch, seq_len, _ = ec.shape
        device = ec.device

        v = torch.zeros(batch, self.cfg.dg_neurons, device=device)
        adaptive_add = torch.zeros_like(v)
        refractory = torch.zeros_like(v) if self.cfg.dg_refractory_steps > 0 else None

        tau = self.tau.to(device)
        base_v_th = self.base_v_th.to(device)

        current_seq = self.input_current(ec)

        spikes = ec.new_zeros(batch, seq_len, self.cfg.dg_neurons)

        need_membrane = self.cfg.dg_use_membrane_trace or self.cfg.dg_return_diagnostics
        need_thresholds = self.cfg.dg_return_diagnostics

        membrane = ec.new_zeros(batch, seq_len, self.cfg.dg_neurons) if need_membrane else None
        thresholds = ec.new_zeros(batch, seq_len, self.cfg.dg_neurons) if need_thresholds else None

        for t in range(seq_len):
            current = current_seq[:, t]

            dv = (-v / tau + current) * self.cfg.dg_dt
            v = v + dv

            if self.cfg.dg_adaptive_threshold:
                v_th = base_v_th + adaptive_add
            else:
                v_th = base_v_th.expand_as(v)

            if self.cfg.dg_refractory_steps > 0:
                can_spike = (refractory <= 0).float()
            else:
                can_spike = 1.0

            spike = spike_fn(v, v_th) * can_spike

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
                    torch.full_like(refractory, float(self.cfg.dg_refractory_steps)),
                    refractory,
                )

        spike_counts = sliding_spike_count(spikes, self.cfg.spike_count_window)

        # Model detail retained from the formal implementation.
        # if self.cfg.dg_use_membrane_trace:
        #     dg_features = torch.cat([spike_counts, membrane], dim=-1)
        # else:
        #     dg_features = spike_counts
        
        if self.cfg.dg_use_membrane_trace:
            membrane_small = self.mem_proj(membrane)
            dg_features = torch.cat([spike_counts, membrane_small], dim=-1)
        else:
            dg_features = spike_counts
        # 
        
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



# ============================================================
# CA3 recurrent memory
# ============================================================

class CA3SSMMemory(nn.Module):
    def __init__(self, input_dim, cfg):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, cfg.ca3_hidden)
        self.dwconv = nn.Conv1d(
            cfg.ca3_hidden,
            cfg.ca3_hidden,
            kernel_size=7,
            padding=3,
            groups=cfg.ca3_hidden,
        )
        self.gate = nn.Sequential(
            nn.Linear(cfg.ca3_hidden, cfg.ca3_hidden),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(cfg.ca3_hidden, cfg.ca3_hidden)
        self.norm = nn.LayerNorm(cfg.ca3_hidden)

    def forward(self, x):
        z = self.in_proj(x)              # [B,T,H]
        u = self.dwconv(z.transpose(1, 2)).transpose(1, 2)
        g = self.gate(z)
        y = self.out_proj(u * g)
        return self.norm(y + z)
    
    
class CA3Memory(nn.Module):
    """
    CA3 temporal memory.

    Receives DG pattern-separated features plus EC->CA3 residual stream.
    """

    def __init__(self, input_dim: int, cfg: HippoConfig):
        super().__init__()
        self.cfg = cfg
        rnn_dropout = cfg.ca3_dropout if cfg.ca3_layers > 1 else 0.0

        if cfg.ca3_type.lower() == "gru":
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=cfg.ca3_hidden,
                num_layers=cfg.ca3_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        elif cfg.ca3_type.lower() == "lstm":
            self.rnn = nn.LSTM(
                input_size=input_dim,
                hidden_size=cfg.ca3_hidden,
                num_layers=cfg.ca3_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        elif cfg.ca3_type.lower() == "ssm":
            self.rnn = CA3SSMMemory(input_dim, cfg)
        else:
            raise ValueError(f"Unsupported ca3_type: {cfg.ca3_type}")

        self.norm = nn.LayerNorm(cfg.ca3_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.ca3_type.lower() in ["gru", "lstm"]:
            h, _ = self.rnn(x)
            return self.norm(h)

        elif self.cfg.ca3_type.lower() == "ssm":
            return self.rnn(x)

        else:
            raise ValueError(f"Unsupported ca3_type: {self.cfg.ca3_type}")


# ============================================================
# CA1 readout / gate / mode learner
# ============================================================

class CA1ReadoutGate(nn.Module):
    """
    CA1 module.

    Functions:
    1. Predict task label at each timestep or sequence level, depending on head use.
    2. Predict mode soft labels, allowing the model to learn latent task structure.
    3. Produce CA1 signal and entropy for selective update/gating.
    """

    def __init__(self, input_dim: int, cfg: HippoConfig):
        super().__init__()
        self.cfg = cfg

        layers = []
        dim = input_dim
        for _ in range(cfg.ca1_layers):
            layers.extend([
                nn.Linear(dim, cfg.ca1_hidden),
                nn.LayerNorm(cfg.ca1_hidden),
                nn.GELU(),
                nn.Dropout(cfg.ca1_dropout),
            ])
            dim = cfg.ca1_hidden
        self.shared = nn.Sequential(*layers)

        if cfg.ca1_ablation_mode not in ("full", "base_only", "ungated"):
            raise ValueError(
                "Unsupported ca1_ablation_mode: %s"
                % cfg.ca1_ablation_mode
            )

        self.base_head = nn.Linear(cfg.ca1_hidden, cfg.num_classes)
        # The ablated branches are omitted rather than instantiated and left
        # unused, so their parameter counts reflect the actual computation.
        if cfg.ca1_ablation_mode != "base_only":
            self.delta_head = nn.Linear(cfg.ca1_hidden, cfg.num_classes)
        else:
            self.delta_head = None
        if cfg.ca1_ablation_mode == "full":
            self.ca1_signal = nn.Linear(cfg.ca1_hidden, 1)
        else:
            self.ca1_signal = None

        # Sequence-level mode head. Uses pooled CA1 representation.
        self.mode_head = nn.Linear(cfg.ca1_hidden, cfg.mode_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.shared(x)

        base_logits = self.base_head(z)

        if self.cfg.ca1_ablation_mode == "full":
            signal = torch.sigmoid(self.ca1_signal(z))
            if self.cfg.use_ca1_correction:
                logits = base_logits + signal * self.delta_head(z)
            else:
                logits = base_logits
        elif self.cfg.ca1_ablation_mode == "ungated":
            signal = torch.ones_like(base_logits[..., :1])
            logits = base_logits + self.delta_head(z)
        else:
            signal = torch.zeros_like(base_logits[..., :1])
            logits = base_logits

        # Use final timestep as compact sequence summary for contextual parity.
        # For HAR, a training script can also pool externally if desired.
        seq_summary = z[:, -1]
        mode_logits = self.mode_head(seq_summary)

        probs = F.softmax(logits, dim=-1)
        entropy_t = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)  # [B, T]
        entropy = entropy_t.mean()

        if self.cfg.gate_mode == "none":
            should_update = torch.tensor(True, device=x.device)
        elif self.cfg.gate_mode == "hard":
            should_update = entropy > self.cfg.entropy_threshold
        else:
            raise ValueError(f"Unsupported gate_mode: {self.cfg.gate_mode}")

        return {
            "logits": logits,
            "base_logits": base_logits,
            "ca1_signal": signal,
            "mode_logits": mode_logits,
            "entropy_t": entropy_t,
            "entropy": entropy,
            "should_update": should_update,
        }


# ============================================================
# Canonical Hippo model
# ============================================================

class HippoSNNModel(nn.Module):
    """
    Canonical model for the next experimental round.

    Flow:
        EC(x)
          DG(SNN, membrane, sliding spike count) -> CA3 -> CA1.
          EC->CA3 residual -> CA3.
          EC->CA1 residual -> CA1.
                                                       logits/mode/gate
    """

    def __init__(self, cfg: HippoConfig):
        super().__init__()
        self.cfg = cfg

        self.ec = ECEncoder(cfg)
        self.dg_prepool = nn.Conv1d(
            cfg.ec_dim,
            cfg.ec_dim,
            kernel_size=5,
            stride=4,
            padding=2,
            groups=cfg.ec_dim,
        )
        self.dg_prepool_fine = nn.Conv1d(
            cfg.ec_dim,
            cfg.ec_dim,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=cfg.ec_dim,
        )

        self.fine_proj = nn.Linear(cfg.ec_dim, cfg.ec_dim)
        
        self.dg = DGSNNPatternSeparator(cfg)

        # Optional EC -> CA3 residual.  Do not instantiate Linear/LayerNorm with
        # out_features=0: on CUDA this can trigger invalid kernel launches,
        # often reported later at loss.backward().
        if cfg.ec_to_ca3_dim > 0:
            self.ec_to_ca3 = nn.Sequential(
                nn.Linear(cfg.ec_dim, cfg.ec_to_ca3_dim),
                nn.LayerNorm(cfg.ec_to_ca3_dim),
                nn.GELU(),
            )
        else:
            self.ec_to_ca3 = None
        ca3_input_dim = self.dg.output_dim + max(0, cfg.ec_to_ca3_dim)
        self.ca3 = CA3Memory(ca3_input_dim, cfg)

        # Optional EC -> CA1 residual.
        if cfg.ec_to_ca1_dim > 0:
            self.ec_to_ca1 = nn.Sequential(
                nn.Linear(cfg.ec_dim, cfg.ec_to_ca1_dim),
                nn.LayerNorm(cfg.ec_to_ca1_dim),
                nn.GELU(),
            )
        else:
            self.ec_to_ca1 = None
        ca1_input_dim = cfg.ca3_hidden + max(0, cfg.ec_to_ca1_dim)
        self.ca1 = CA1ReadoutGate(ca1_input_dim, cfg)

    def forward(self, x: torch.Tensor, profile: bool = False) -> Dict[str, torch.Tensor]:

        ec = self.ec(x)

        ec_coarse = self.dg_prepool(ec.transpose(1, 2)).transpose(1, 2)
        # Model detail retained from the formal implementation.
        ec_fine = self.dg_prepool_fine(ec.transpose(1, 2)).transpose(1, 2)  # [B,256,C]
        # Model detail retained from the formal implementation.
        ec_fine = F.avg_pool1d(
            ec_fine.transpose(1, 2),
            kernel_size=2,
            stride=2
        ).transpose(1, 2)
        
        ec_dg = ec_coarse + self.fine_proj(ec_fine)
        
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

        out = {
            "logits": ca1_out["logits"],
            "base_logits": ca1_out["base_logits"],
            "mode_logits": ca1_out["mode_logits"],
            "entropy": ca1_out["entropy"],
            "entropy_t": ca1_out["entropy_t"],
            "should_update": ca1_out["should_update"],
            "ca1_signal": ca1_out["ca1_signal"],
            "ec": ec,
            "dg_features": dg_features,
            "spikes": dg_out["spikes"],
            "spike_counts": dg_out["spike_counts"],
            "membrane": dg_out["membrane"],
            "thresholds": dg_out["thresholds"],
            "spike_rate": dg_out["spike_rate"],
            "ca3": ca3,
        }

        return out

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        mode_targets: Optional[torch.Tensor] = None,
        mode_soft_targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Standard loss helper.

        For contextual parity:
            targets: [B, T]
            mode_targets: [B] hard mode label, or mode_soft_targets: [B, mode_dim]

        For HAR sequence classification:
            If outputs["logits"] is [B, T, C], the caller may either supervise all
            timesteps or pass targets expanded to [B, T]. A separate experiment
            script can also use outputs["logits"][:, -1] for sequence-level loss.
        """
        logits = outputs["logits"]

        if targets.dim() == 1:
            if logits.dim() == 3:
                main_loss = F.cross_entropy(logits[:, -1, :], targets)
            elif logits.dim() == 2:
                main_loss = F.cross_entropy(logits, targets)
            else:
                raise ValueError(f"Unsupported logits shape: {logits.shape}")
        else:
            main_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )
        # else:
        #     main_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        aux_loss = torch.zeros((), device=logits.device)
        if mode_soft_targets is not None:
            log_probs = F.log_softmax(outputs["mode_logits"], dim=-1)
            aux_loss = F.kl_div(log_probs, mode_soft_targets, reduction="batchmean")
        elif mode_targets is not None:
            aux_loss = F.cross_entropy(outputs["mode_logits"], mode_targets)

        spike_sparsity_loss = outputs["spike_rate"]
        ca1_signal_sparsity_loss = outputs["ca1_signal"].mean()

        total = (
            main_loss
            + self.cfg.aux_mode_weight * aux_loss
            + self.cfg.spike_sparsity_weight * spike_sparsity_loss
            + self.cfg.ca1_signal_sparsity_weight * ca1_signal_sparsity_loss
        )

        return {
            "loss": total,
            "main_loss": main_loss,
            "aux_mode_loss": aux_loss,
            "spike_sparsity_loss": spike_sparsity_loss,
            "ca1_signal_sparsity_loss": ca1_signal_sparsity_loss,
        }


# ============================================================
# Diagnostic helper: D-A vs B-A contextual separation
# ============================================================

@torch.no_grad()
def dg_context_separation_test(
    model: HippoSNNModel,
    prefix_a: torch.Tensor,
    prefix_b: torch.Tensor,
    shared_suffix: torch.Tensor,
) -> Dict[str, float]:
    """
    Tests whether DG gives different features for the same suffix A under
    different historical prefixes, e.g. D-A vs B-A.

    Args:
        prefix_a: [B, T1] or [B, T1, C]
        prefix_b: [B, T1] or [B, T1, C]
        shared_suffix: [B, T2] or [B, T2, C], identical current input after prefixes.

    Returns:
        L2 and cosine distance between DG features over the shared suffix.
    """
    model.eval()
# 
    xa = torch.cat([prefix_a, shared_suffix], dim=1)
    xb = torch.cat([prefix_b, shared_suffix], dim=1)

    out_a = model(xa)["dg_features"][:, -shared_suffix.size(1):]
    out_b = model(xb)["dg_features"][:, -shared_suffix.size(1):]

    flat_a = out_a.reshape(out_a.size(0), -1)
    flat_b = out_b.reshape(out_b.size(0), -1)

    l2 = torch.norm(flat_a - flat_b, dim=-1).mean().item()
    cosine = F.cosine_similarity(flat_a, flat_b, dim=-1).mean().item()

    return {
        "dg_context_l2": l2,
        "dg_context_cosine": cosine,
    }


if __name__ == "__main__":
    cfg = HippoConfig(input_dim=1, num_classes=2, mode_dim=2)
    model = HippoSNNModel(cfg)

    x = torch.randint(0, 2, (8, 30)).float()
    y = torch.randint(0, 2, (8, 30)).long()
    mode = torch.randint(0, 2, (8,)).long()

    outputs = model(x)
    losses = model.compute_loss(outputs, y, mode_targets=mode)

    print("logits:", tuple(outputs["logits"].shape))
    print("mode_logits:", tuple(outputs["mode_logits"].shape))
    print("dg_features:", tuple(outputs["dg_features"].shape))
    print("loss:", float(losses["loss"]))
    print("entropy:", float(outputs["entropy"]))
    print("should_update:", bool(outputs["should_update"]))
