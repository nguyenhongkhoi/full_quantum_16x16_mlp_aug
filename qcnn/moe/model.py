"""S1: shared quanvolution encoder, three trees and a quantum router."""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..core.reupload import ReuploadQuantumTNCore
from ..core.scan import SPATIAL_ORDERS, spatial_permutation
from ..encoding.angle import angle_ry_encode
from ..encoding.preprocessing import preprocess_full_quantum
from ..encoding.quanvolution import QuantumFront, front_circuit_parameters
from ..layers.counting import free_parameter_count
from ..layers.density import bloch
from ..layers.pauli import PauliFeatures
from .heads import FINAL_QUBITS, SameAxisLinear
from .router import QuantumRouter, pooled_cells

TARGET_SIZE = (16, 16)


def mix_logits(expert_logits, gates):
    return (gates[:, :, None] * expert_logits).sum(dim=1)


class MoEQCNN(nn.Module):
    """S1 with separate tree weights and same-axis readout."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.orders = orders = SPATIAL_ORDERS
        self.side_level = 32
        self.router_grid = (4, 4)
        # Preserve initialisation order and checkpoint keys.
        self.register_buffer("site_permutations", torch.stack([
            spatial_permutation(*TARGET_SIZE, order) for order in orders
        ]), persistent=False)
        self.cores = nn.ModuleList([
            ReuploadQuantumTNCore(input_sites=TARGET_SIZE[0] * TARGET_SIZE[1], final_qubits=FINAL_QUBITS,
                                  init_scale=0.01, n_layers=4)
            for _ in orders
        ])

        self.pauli = PauliFeatures(FINAL_QUBITS)
        self.projections = nn.ModuleList([
            SameAxisLinear(3 * self.side_level, num_classes, "XYZ") for _ in orders
        ])
        self.front = QuantumFront(*TARGET_SIZE)
        with torch.random.fork_rng(devices=[]):
            self.router = QuantumRouter(len(orders), self.router_grid)
        self.last = {}

    def gates(self, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """(batch, E) trọng số trộn, tổng 1."""
        theta_cells, phi_cells = pooled_cells(theta, phi, *TARGET_SIZE, self.router_grid)
        logits = self.router(theta_cells, phi_cells)
        return logits.softmax(dim=1)

    def encode(self, images: torch.Tensor):
        values = preprocess_full_quantum(images, TARGET_SIZE, grayscale=True, mode="resize")

        theta, phi = self.front(values)
        states = angle_ry_encode(theta, clamp=False)
        phase = torch.polar(torch.ones_like(phi), torch.pi * phi)
        qubits = torch.stack((states[..., 0], states[..., 1] * phase), dim=-1)
        return theta, phi, qubits

    def forward(self, images: torch.Tensor, mode: str = "soft") -> torch.Tensor:
        theta, phi, qubits = self.encode(images)
        gates = self.gates(theta, phi)

        branches = []
        for index, (core, projection) in enumerate(zip(self.cores, self.projections)):
            permutation = self.site_permutations[index]
            branch_qubits = qubits.index_select(1, permutation)
            if self.training:
                features = checkpoint(self._features, core, branch_qubits, use_reentrant=False,
                                      preserve_rng_state=False)
            else:
                features = self._features(core, branch_qubits)
            branches.append(projection(features))
        expert_logits = torch.stack(branches, dim=1)  # (batch, E, C)
        self.last = {"gates": gates, "expert_logits": expert_logits}
        return self.combine(expert_logits, gates, mode)

    def combine(self, expert_logits: torch.Tensor, gates: torch.Tensor, mode: str = "soft") -> torch.Tensor:
        """Đầu ra theo chế độ: soft, top1, uniform, tree<i>."""
        experts = expert_logits.shape[1]
        if mode == "soft":
            return mix_logits(expert_logits, gates)
        if mode == "uniform":
            return mix_logits(expert_logits, torch.full_like(gates, 1.0 / experts))
        if mode == "top1":
            chosen = gates.argmax(dim=1)
        elif mode.startswith("tree") and mode[4:].isdigit() and int(mode[4:]) < experts:
            chosen = torch.full_like(gates[:, 0], int(mode[4:]), dtype=torch.long)
        else:
            raise ValueError(f"Unknown mode {mode!r}; use soft, top1, uniform or tree0..tree{experts - 1}")
        one_hot = F.one_hot(chosen, experts).to(gates.dtype)
        return mix_logits(expert_logits, one_hot)

    def _features(self, core, qubits):
        joint, kept = core.forward_levels(qubits, keep=(self.side_level,))
        return torch.cat((self.pauli(joint), bloch(kept[self.side_level])), dim=1)

    # ---- loss phụ của router ----
    def aux_loss(self, balance_weight: float = 0.0, entropy_weight: float = 0.0) -> torch.Tensor:
        """Sau một forward khi train.

        balance = E * sum_e (trung bình batch của g_e)^2 - 1: bằng 0 khi các cây được dùng đều, E - 1 khi mọi ảnh
        dồn vào một cây (dạng mềm của loss cân bằng tải Switch Transformer).
        entropy = trung bình entropy của g mỗi ảnh / log E (0..1): weight > 0 ép mỗi ảnh chọn rõ một cây (giúp top1),
        weight < 0 làm ngược lại."""
        gates = self.last.get("gates")
        if gates is None or self.router is None or (balance_weight == 0 and entropy_weight == 0):
            return torch.zeros((), device=gates.device if gates is not None else None)
        experts = gates.shape[1]
        balance = experts * gates.mean(dim=0).pow(2).sum() - 1
        entropy = -(gates * gates.clamp_min(1e-12).log()).sum(dim=1).mean() / math.log(experts)
        return balance_weight * balance + entropy_weight * entropy

    # ---- đếm tham số ----
    def count_parameters(self) -> Dict[str, float]:
        quantum = sum(parameter.numel() for parameter in self.cores.parameters())

        head = sum(p.numel() for p in self.projections.parameters())
        front = sum(p.numel() for p in self.front.parameters())
        front_quantum = front_circuit_parameters(self.front)
        router = sum(p.numel() for p in self.router.parameters())
        router_quantum = self.router.circuit_parameters()
        total = quantum + front + head + router
        counts = {"quantum": quantum, "front": front, "front_quantum": front_quantum, "head": head,
                  "router": router, "router_quantum": router_quantum, "total": total,
                  "quantum_share": (quantum + front_quantum + router_quantum) / total}
        # Đếm đúng (2026-11-20): bậc tự do thật của các unitary học được; các khóa cũ ở trên giữ nguyên (đếm thừa).
        router_classical = router - router_quantum  # hệ số đọc ra của router quantum, hoặc cả router cổ điển
        for suffix, drop in (("free", False), ("free_nophase", True)):
            trees = free_parameter_count(self.cores, drop)
            router_circuit = 0 if router_quantum == 0 else free_parameter_count(self.router, drop) - router_classical
            total_free = trees + front + head + router_classical + router_circuit
            counts.update({f"quantum_{suffix}": trees, f"router_quantum_{suffix}": router_circuit,
                           f"total_{suffix}": total_free,
                           f"quantum_share_{suffix}": (trees + front_quantum + router_circuit) / total_free})
        return counts
