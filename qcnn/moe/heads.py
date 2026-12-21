"""Same-axis readout for S1."""
from __future__ import annotations

from itertools import combinations

import torch
from torch import nn


FINAL_QUBITS = 8


PAIRS = FINAL_QUBITS * (FINAL_QUBITS - 1) // 2


BRANCH_FEATURES = 3 * FINAL_QUBITS + 9 * PAIRS


AXES = "XYZ"


def observable_index(term: str, qubits: int = FINAL_QUBITS) -> int:
    """Vị trí của một quan sát trong đặc trưng PauliFeatures: "Z3" (một qubit) hoặc "X0Z5" (cặp)."""
    term = term.strip().upper()
    parts = [(term[i], int(term[i + 1])) for i in range(0, len(term), 2)] if len(term) in (2, 4) else []
    if not parts or any(axis not in AXES or not 0 <= qubit < qubits for axis, qubit in parts):
        raise ValueError(f"Bad observable {term!r}: use e.g. Z3 or X0Z5 (axes X/Y/Z, qubits 0-{qubits - 1})")
    if len(parts) == 1:
        axis, qubit = parts[0]
        return AXES.index(axis) * qubits + qubit
    (axis_i, first), (axis_j, second) = parts
    if first == second:
        raise ValueError(f"Bad observable {term!r}: the two qubits must differ")
    if first > second:
        (axis_i, first), (axis_j, second) = (axis_j, second), (axis_i, first)
    pair = list(combinations(range(qubits), 2)).index((first, second))
    return 3 * qubits + 9 * pair + 3 * AXES.index(axis_i) + AXES.index(axis_j)


def same_axis_pair_indices(axes: str) -> list:
    """Vị trí của tương quan cùng trục A_i A_j (A thuộc `axes`) của 28 cặp trong vector PauliFeatures."""
    return [observable_index(f"{axis}{i}{axis}{j}") for i, j in combinations(range(FINAL_QUBITS), 2) for axis in axes]


class SameAxisLinear(nn.Module):
    def __init__(self, side_features: int, num_classes: int, axes: str):
        super().__init__()
        index = list(range(3 * FINAL_QUBITS)) + same_axis_pair_indices(axes) + \
            list(range(BRANCH_FEATURES, BRANCH_FEATURES + side_features))
        self.register_buffer("index", torch.tensor(index), persistent=False)
        self.linear = nn.Linear(len(index), num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features.index_select(1, self.index))
