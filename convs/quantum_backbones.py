"""Small backbones for the plasticity study, plain PyTorch (no quantum library needed).

vqc_su4  : linear VQC after Kiwit et al. 2025 / Shen et al. 2024. FRQI encoding of a 32x32 image on 11 qubits
           (10 position qubits, 1 colour qubit), then `layers` ladders of general two-qubit gates
           U = exp(i sum_k theta_k G_k) on neighbouring qubits (0,1), (1,2), ..., (9,10); G_k are the 15
           non-identity Pauli products, so 15 angles per gate and 150 per ladder. Features: probabilities of
           the last 4 qubits (16 numbers), times 16 so that they average to 1.
vqc_free : the same circuit shape with every gate replaced by a free real 4x4 matrix (16 numbers, no
           unitarity); the final state vector is normalised before reading the same 16 probabilities.
           Isolates the effect of the unitary constraint.
mlp16    : classical control of similar size: 4x4 average pooling to 8x8, Linear(64,h), ReLU, Linear(h,16).
           h = 15 gives 1,231 parameters (close to vqc_su4 with 8 ladders, 1,200).
Inputs arrive normalised by the dataset transform; the quantum models undo it to get pixels in [0, 1].
"""
import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

N_QUBITS = 11
READOUT = 4
STATS = {"fashionmnist": (0.2860, 0.3530), "mnist": (0.1307, 0.3081)}


def _pauli_generators():
    i = torch.eye(2, dtype=torch.complex64)
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
    z = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64)
    mats = [i, x, y, z]
    gens = [torch.kron(mats[a], mats[b]) for a, b in itertools.product(range(4), range(4)) if (a, b) != (0, 0)]
    return torch.stack(gens)  # [15, 4, 4]


def frqi_state(images):
    """images [B, 1, 32, 32] with pixels in [0, 1] -> state [B, 1024, 2] (position index, colour qubit)."""
    theta = images.reshape(images.shape[0], -1).clamp(0, 1) * (math.pi / 2)
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1) / 32.0


def apply_pair(state, gate, q):
    """Apply a 4x4 gate to qubits (q, q+1) of state [B, 2, ..., 2] (N_QUBITS axes after the batch)."""
    b = state.shape[0]
    s = state.reshape(b, 2 ** q, 4, 2 ** (N_QUBITS - q - 2))
    s = torch.einsum("ij,bajc->baic", gate, s)
    return s.reshape(b, -1)


class _Ladder(nn.Module):
    def __init__(self, dataset, layers, scale):
        super().__init__()
        self.mean, self.std = STATS.get(dataset, (0.0, 1.0))
        self.layers = layers
        self.scale = scale
        self.out_dim = 2 ** READOUT

    def pixels(self, x):
        return (x * self.std + self.mean).clamp(0, 1)

    def gates(self):
        raise NotImplementedError

    def forward(self, x):
        state = frqi_state(self.pixels(x)).reshape(x.shape[0], -1)
        state = state.to(self.state_dtype)
        k = 0
        gates = self.gates()
        for _ in range(self.layers):
            for q in range(N_QUBITS - 1):
                state = apply_pair(state, gates[k], q)
                k += 1
        state = self.finish(state)
        probs = (state.abs() ** 2).reshape(x.shape[0], -1, 2 ** READOUT).sum(dim=1)
        features = probs * self.scale
        return {"fmaps": [], "features": features}

    def finish(self, state):
        return state


class VQCSU4(_Ladder):
    state_dtype = torch.complex64

    def __init__(self, dataset="fashionmnist", layers=8, scale=16.0, init_std=0.01):
        super().__init__(dataset, layers, scale)
        n_gates = layers * (N_QUBITS - 1)
        self.theta = nn.Parameter(init_std * torch.randn(n_gates, 15))
        self.register_buffer("generators", _pauli_generators(), persistent=False)

    def gates(self):
        h = torch.einsum("gk,kij->gij", self.theta.to(torch.complex64), self.generators)
        return torch.matrix_exp(1j * h)


class VQCFree(_Ladder):
    state_dtype = torch.float32

    def __init__(self, dataset="fashionmnist", layers=8, scale=16.0, init_std=0.01):
        super().__init__(dataset, layers, scale)
        n_gates = layers * (N_QUBITS - 1)
        self.weight = nn.Parameter(torch.eye(4).repeat(n_gates, 1, 1) + init_std * torch.randn(n_gates, 4, 4))

    def gates(self):
        return self.weight

    def finish(self, state):
        return state / state.norm(dim=1, keepdim=True).clamp_min(1e-12)


class MLP16(nn.Module):
    def __init__(self, hidden=15):
        super().__init__()
        self.fc1 = nn.Linear(64, hidden)
        self.fc2 = nn.Linear(hidden, 16)
        self.out_dim = 16

    def forward(self, x):
        h = F.avg_pool2d(x, 4).reshape(x.shape[0], -1)
        return {"fmaps": [], "features": self.fc2(F.relu(self.fc1(h)))}


def build(name, args):
    dataset = args.get("dataset", "fashionmnist").lower()
    layers = int(args.get("vqc_layers", 8))
    if name == "vqc_su4":
        return VQCSU4(dataset, layers)
    if name == "vqc_free":
        return VQCFree(dataset, layers)
    if name == "mlp16":
        return MLP16(int(args.get("mlp_hidden", 15)))
    raise NotImplementedError(name)
