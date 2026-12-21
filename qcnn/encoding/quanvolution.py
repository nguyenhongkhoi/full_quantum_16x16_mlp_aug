"""Three 9-qubit quanvolution stages with residual angle updates."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..layers.gates import apply_one_qubit, bloch_of_qubits, cis, cz_signs, grid_edges, rotation_matrices


def front_circuit_parameters(front: Optional[nn.Module]) -> int:
    """Trainable circuit angles of a QuantumFront (its Linear readouts are classical); 0 for other front ends."""
    if not isinstance(front, QuantumFront):
        return 0
    return sum(stage.angles.numel() for stage in front.stages if isinstance(stage.angles, nn.Parameter))


PATCH_QUBITS = 9  # the 3x3 window, row-major; qubit 0 is the most significant bit of the state index


class QuantumConvStage(nn.Module):
    """One quantum 'convolution': for every pixel, a 9-qubit circuit on its 3x3 window, shared by all pixels.

    Each window qubit starts as RZ(pi phi) RY(pi theta)|0> of its pixel (outside the image: |0>). Then L layers,
    each: one rotation RZ RY RZ per qubit (own angles), then CZ on the 12 grid edges. X, Y, Z of all 9 qubits
    (27 values, exact) go through a Linear(27, 2) that starts at 0: theta += out[0], phi += out[1].
    """

    def __init__(self):
        super().__init__()
        self.angles = nn.Parameter(torch.empty(4, PATCH_QUBITS, 3).uniform_(-math.pi, math.pi))
        self.readout = last = nn.Linear(3 * PATCH_QUBITS, 2)
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()
        self.register_buffer("signs", cz_signs(PATCH_QUBITS, grid_edges()), persistent=False)

    def features(self, theta: torch.Tensor, phi: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """theta, phi (batch, H*W) -> (batch, H*W, 27) measured values of each pixel's window circuit."""
        batch = theta.shape[0]
        windows = [F.unfold(x.reshape(batch, 1, height, width), 3, padding=1)  # (batch, 9, H*W)
                   .transpose(1, 2).reshape(-1, PATCH_QUBITS) for x in (theta, phi)]
        theta_w, phi_w = windows
        amp0 = cis(torch.cos(torch.pi * theta_w / 2), torch.zeros_like(phi_w))
        amp1 = cis(torch.sin(torch.pi * theta_w / 2), torch.pi * phi_w)
        qubits = torch.stack((amp0, amp1), dim=-1)  # (n, 9, 2)
        gates = rotation_matrices(self.angles)  # (L, 9, 2, 2)
        # The first rotation layer acts on a product state, so apply it to each qubit before the tensor product.
        qubits = torch.einsum("qab,nqb->nqa", gates[0], qubits)
        state = qubits[:, 0]
        for qubit in range(1, PATCH_QUBITS):
            state = (state[:, :, None] * qubits[:, qubit, None, :]).reshape(state.shape[0], -1)
        signs = self.signs.to(state.dtype)
        for layer in range(gates.shape[0]):
            if layer > 0:
                for qubit in range(PATCH_QUBITS):
                    state = apply_one_qubit(state, gates[layer, qubit], qubit, PATCH_QUBITS)
            state = state * signs
        return bloch_of_qubits(state, PATCH_QUBITS).reshape(batch, height * width, -1)

    def forward(self, theta, phi, height, width):
        out = self.readout(self.features(theta, phi, height, width))
        return theta + out[..., 0], phi + out[..., 1]


class QuantumFront(nn.Module):

    def __init__(self, height, width):
        super().__init__()
        self.height, self.width = height, width
        with torch.random.fork_rng(devices=[]):
            self.stages = nn.ModuleList([QuantumConvStage() for _ in range(3)])

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta, phi = values, torch.zeros_like(values)
        for stage in self.stages:
            if self.training and torch.is_grad_enabled():
                # Recompute the 9-qubit states in backward instead of keeping them (about 64 MB per state for a
                # batch of 64); the result does not change.
                theta, phi = checkpoint(stage, theta, phi, self.height, self.width, use_reentrant=False,
                                        preserve_rng_state=False)
            else:
                theta, phi = stage(theta, phi, self.height, self.width)
        return theta, phi
