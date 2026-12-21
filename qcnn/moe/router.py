"""S1 quantum router."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ..layers.gates import apply_one_qubit, apply_one_qubit_batched, apply_two_qubit, z_expectation
from ..layers.unitary import LearnedUnitary1Q, LearnedUnitary2Q


def pooled_cells(theta: torch.Tensor, phi: torch.Tensor, height: int, width: int,
                 grid: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """theta, phi (batch, H*W) theo hàng -> (batch, gh*gw) mỗi cái: trung bình từng ô của lưới."""
    batch = theta.shape[0]
    maps = torch.stack((theta, phi), dim=1).reshape(batch, 2, height, width)
    pooled = F.adaptive_avg_pool2d(maps, tuple(grid)).flatten(2)  # (batch, 2, cells)
    return pooled[:, 0], pooled[:, 1]


def encoding_gates(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """(...,) -> (..., 2, 2): RZ(pi*phi) RY(pi*theta), bỏ pha toàn cục (RZ = diag(1, e^{i pi phi}))."""
    c = torch.cos(torch.pi * theta / 2)
    s = torch.sin(torch.pi * theta / 2)
    phase = torch.polar(torch.ones_like(phi), torch.pi * phi)
    zero = torch.zeros_like(c)
    top = torch.stack((torch.complex(c, zero), torch.complex(-s, zero)), dim=-1)
    bottom = torch.stack((phase * s, phase * c), dim=-1)
    return torch.stack((top, bottom), dim=-2)


class QuantumRouter(nn.Module):
    def __init__(self, experts: int, grid: Sequence[int] = (4, 4), qubits: int = 8, layers: int = 1,
                 init_scale: float = 0.01):
        super().__init__()
        cells = grid[0] * grid[1]
        if qubits < 3 or cells % qubits:
            raise ValueError(f"router: {cells} cells cannot be spread evenly over {qubits} qubits (need Q >= 3)")
        if not 1 <= experts <= qubits:
            raise ValueError(f"router: {experts} experts need at most {qubits} qubits")
        if layers < 1:
            raise ValueError("router layers must be at least 1")
        self.experts, self.grid, self.qubits, self.layers = experts, tuple(grid), qubits, layers
        self.rounds = cells // qubits
        self.readout_qubits = [(e * qubits) // experts for e in range(experts)]
        total_layers = self.rounds * layers
        self.rotations = nn.ModuleList([
            nn.ModuleList([LearnedUnitary1Q(init_scale=init_scale) for _ in range(qubits)])
            for _ in range(total_layers)])
        self.entanglers = nn.ModuleList([
            nn.ModuleList([LearnedUnitary2Q(init_scale=init_scale) for _ in range(qubits)])
            for _ in range(total_layers)])
        # Hệ số đọc ra (cổ điển), khởi tạo 0: lúc đầu mọi logit cổng = 0, g đều.
        self.scale = nn.Parameter(torch.zeros(experts))

    def circuit_parameters(self) -> int:
        return sum(parameter.numel() for name, parameter in self.named_parameters() if name != "scale")

    def _layer(self, state: torch.Tensor, index: int) -> torch.Tensor:
        q = self.qubits
        for qubit, gate in enumerate(self.rotations[index]):
            state = apply_one_qubit(state, gate(), qubit, q)
        reach = (index % (q - 1)) + 1
        for first, gate in enumerate(self.entanglers[index]):
            state = apply_two_qubit(state, gate(), first, (first + reach) % q, q)
        return state

    def expectations(self, theta_cells: torch.Tensor, phi_cells: torch.Tensor) -> torch.Tensor:
        """(batch, cells) mỗi cái -> (batch, E) giá trị <Z> của các qubit đọc ra (chính xác)."""
        batch, q = theta_cells.shape[0], self.qubits
        state = torch.zeros(batch, 2 ** q, dtype=torch.complex64, device=theta_cells.device)
        state[:, 0] = 1
        gates = encoding_gates(theta_cells.float(), phi_cells.float())  # (batch, cells, 2, 2)
        index = 0
        for round_ in range(self.rounds):
            for qubit in range(q):
                state = apply_one_qubit_batched(state, gates[:, round_ * q + qubit], qubit, q)
            for _ in range(self.layers):
                state = self._layer(state, index)
                index += 1
        return torch.stack([z_expectation(state, qubit, q) for qubit in self.readout_qubits], dim=1)

    def forward(self, theta_cells: torch.Tensor, phi_cells: torch.Tensor) -> torch.Tensor:
        return self.expectations(theta_cells, phi_cells) * self.scale
