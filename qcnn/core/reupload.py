"""Re-upload the pooled input angles before the final eight-qubit stage."""

from __future__ import annotations

import torch
from torch import nn

from .tn_core import QuantumTNCore, _pure_to_density


class ReuploadQuantumTNCore(QuantumTNCore):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reupload_scale = nn.Parameter(torch.zeros(self.final_qubits))
        self.param_scale = 1.0  # reupload_scale is used as param_scale * stored (fusion_model.scale_learning_rate)

    def forward(self, qubits):
        return self.forward_levels(qubits)[0]

    def forward_levels(self, qubits, keep=(), rho=None):
        """The core output, and the one-qubit states after each tree level whose qubit count is in `keep`.

        rho, if given, replaces the encoded pixel states as the tree input (one 2x2 state per site, in the same site
        order as qubits); the re-upload angles still come from qubits. Without rho nothing changes."""
        if rho is None:
            rho = _pure_to_density(qubits)
        kept = {}
        for block in self.blocks:
            rho = block(rho)
            if rho.shape[1] in keep:
                kept[rho.shape[1]] = rho
        # Magnitudes, because the amplitude of |1> can carry a position phase. Both are non-negative without it.
        angles = 2 * torch.atan2(qubits[..., 1].abs(), qubits[..., 0].abs())
        # Pooling pairs adjacent sites and keeps the left site at every level, so
        # final qubit q represents the contiguous input interval for that subtree.
        # Average each such interval to align the reupload angle with its core qubit.
        angles = angles.reshape(angles.shape[0], self.final_qubits, -1).mean(dim=2)
        scale = self.reupload_scale if self.param_scale == 1.0 else self.reupload_scale * self.param_scale
        angles = angles * scale[None, :]
        c = torch.cos(angles / 2)
        s = torch.sin(angles / 2)
        gate = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2).to(rho.dtype)
        rho = gate @ rho @ gate.conj().transpose(-1, -2)
        return self.merge_stage(rho), kept
