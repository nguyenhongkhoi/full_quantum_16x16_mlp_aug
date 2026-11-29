"""Cây QCNN bond 2 qubit (--bond 2, B2; thêm 2026-11-30).

Cây cũ (bond 1, QuantumConvPoolBlock): mỗi nút nhận 2 qubit độc lập, áp U_conv rồi U_pool lên CÙNG cặp đó (tích hai
unitary 2 qubit vẫn là một unitary 2 qubit: thừa 16 bậc tự do mỗi tầng), lấy vết bỏ 1 qubit, chuyển lên tầng trên
đúng 1 qubit (3 số Bloch).

Cây B2: đơn vị chuyển giữa các tầng là một KHỐI 2 qubit (ma trận mật độ 4x4, 15 số thực, có thể vướng víu bên trong).
Mỗi nút nhận 2 khối (x0 x1 | y0 y1) = 4 qubit, rồi:
    1. U_cross trên (x1, y0)        (cổng chéo giữa hai khối, đặt TRƯỚC)
    2. U_left trên (x0, x1), U_right trên (y0, y1)
    3. lấy vết bỏ x1, y0; khối mới = (x0, y1)
Vì sao thứ tự này: nếu lấy vết một qubit trước khi nó tương tác với khối bên kia thì khối đó chỉ đóng góp marginal 1
qubit, tức bond thực tế vẫn 1. Ở đây cả 4 qubit đều ảnh hưởng tới 2 qubit giữ lại (x1 qua U_cross rồi U_left vào x0;
y0 qua U_cross rồi U_right vào y1). Không cổng nào thừa: cổng cuối cùng chạm tới khối (x0, y1) là U_left trên x0 và
U_right trên y1 (hai cặp khác nhau), nên cổng đầu của tầng sau (U_cross trên một cặp chéo) không gộp được vào chúng.
3 unitary 2 qubit mỗi tầng (dùng chung cho mọi nút của tầng, như cây cũ): 48 bậc tự do mỗi tầng (cây cũ 32, có tác
dụng 16).

Lá: 256 qubit pixel (tích các trạng thái thuần) ghép thành 128 khối theo thứ tự quét (site 2k, 2k+1). 5 tầng:
128 -> 64 -> 32 -> 16 -> 8 -> 4 khối = 8 qubit; số qubit mỗi tầng giống cây cũ (256, 128, 64, 32, 16, 8), nên
--side-level 32 vẫn đọc 32 qubit (16 khối, X Y Z của từng qubit = 96 đặc trưng, như cũ).
Sau đó re-upload RY(s_q * góc TB) lên 8 qubit cuối (như ReuploadQuantumTNCore; qubit 2k, 2k+1 của khối k lấy góc TB của
nửa đầu / nửa sau đoạn site mà khối phủ), rồi khối strongly entangling 8 qubit cuối (giống hệt cây cũ).

Mô phỏng CHÍNH XÁC: các khối cùng tầng luôn độc lập (mỗi nút chỉ tác động lên 2 khối của nó, qubit bỏ đi không dùng
lại), nên chỉ cần ma trận 16x16 mỗi nút; test_bond2.py so với mô phỏng statevector đầy đủ.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..layers.unitary import LearnedUnitary2Q
from .tn_core import StronglyEntanglingCore, _pure_to_density, apply_two_qubit_gate


def _kron_blocks(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """(N, a, a), (N, b, b) -> (N, ab, ab): left (x) right, left là các qubit có chỉ số nhỏ."""
    n, a, b = left.shape[0], left.shape[-1], right.shape[-1]
    return torch.einsum("nij,nkl->nikjl", left, right).reshape(n, a * b, a * b)


def _clean(rho: torch.Tensor) -> torch.Tensor:
    trace = rho.diagonal(dim1=-2, dim2=-1).sum(dim=-1).real.clamp_min(1e-8)
    rho = rho / trace[..., None, None]
    return 0.5 * (rho + rho.conj().transpose(-1, -2))


def block_marginals(blocks: torch.Tensor) -> torch.Tensor:
    """(batch, M, 4, 4) khối 2 qubit -> (batch, 2M, 2, 2) ma trận mật độ từng qubit, thứ tự q0, q1 của khối 0, ..."""
    batch, m = blocks.shape[:2]
    t = blocks.reshape(batch, m, 2, 2, 2, 2)  # [i0, i1, j0, j1]
    first = torch.einsum("bmaxcx->bmac", t)
    second = torch.einsum("bmxaxc->bmac", t)
    return torch.stack((first, second), dim=2).reshape(batch, 2 * m, 2, 2)


class Bond2Level(nn.Module):
    def __init__(self, init_scale: float = 1e-2):
        super().__init__()
        self.cross = LearnedUnitary2Q(init_scale=init_scale)
        self.left = LearnedUnitary2Q(init_scale=init_scale)
        self.right = LearnedUnitary2Q(init_scale=init_scale)

    def forward(self, blocks: torch.Tensor) -> torch.Tensor:
        """(batch, M, 4, 4) -> (batch, M/2, 4, 4)."""
        batch, m = blocks.shape[:2]
        if m % 2:
            raise ValueError(f"Bond2Level needs an even block count, got {m}")
        left = blocks[:, 0::2].reshape(-1, 4, 4)
        right = blocks[:, 1::2].reshape(-1, 4, 4)
        rho = _kron_blocks(left, right)  # qubits 0 1 | 2 3 = x0 x1 | y0 y1
        rho = apply_two_qubit_gate(rho, self.cross(), 1, 2, 4)
        rho = apply_two_qubit_gate(rho, self.left(), 0, 1, 4)
        rho = apply_two_qubit_gate(rho, self.right(), 2, 3, 4)
        t = rho.reshape(-1, 2, 2, 2, 2, 2, 2, 2, 2)  # [a b c d, A B C D]
        kept = torch.einsum("nabcdebcf->nadef", t).reshape(batch, m // 2, 4, 4)  # trace b = x1, c = y0
        return _clean(kept)


class Bond2QuantumTNCore(nn.Module):
    """Cùng giao diện ReuploadQuantumTNCore (forward_levels, merge_stage, reupload_scale) cho MoEQCNN."""

    def __init__(self, input_sites: int, final_qubits: int = 8, init_scale: float = 1e-2, n_layers: int = 4,
                 **_unused):
        super().__init__()
        if final_qubits % 2 or input_sites % 2:
            raise ValueError("--bond 2 needs even input_sites and final_qubits")
        ratio = input_sites / final_qubits
        if int(ratio) != ratio or int(ratio) & (int(ratio) - 1) or ratio < 2:
            raise ValueError("input_sites / final_qubits must be a power of two >= 2")
        self.input_sites, self.final_qubits = input_sites, final_qubits
        self.blocks = nn.ModuleList([Bond2Level(init_scale) for _ in range(int(math.log2(ratio)))])
        self.merge_stage = StronglyEntanglingCore(final_qubits=final_qubits, n_layers=n_layers, init_scale=init_scale)
        self.reupload_scale = nn.Parameter(torch.zeros(final_qubits))
        self.param_scale = 1.0

    def forward(self, qubits):
        return self.forward_levels(qubits)[0]

    def forward_levels(self, qubits, keep=(), rho=None):
        """qubits (batch, sites, 2) thuần; rho (batch, sites, 2, 2) nếu có thay cho trạng thái lá.
        Trả về (ma trận mật độ chung 8 qubit sau khối cuối, {số qubit của tầng: (batch, qubit, 2, 2)})."""
        if rho is None:
            rho = _pure_to_density(qubits)
        batch, sites = rho.shape[:2]
        if sites != self.input_sites:
            raise ValueError(f"Expected {self.input_sites} sites, got {sites}")
        blocks = _kron_blocks(rho[:, 0::2].reshape(-1, 2, 2), rho[:, 1::2].reshape(-1, 2, 2)).reshape(
            batch, sites // 2, 4, 4)
        kept = {}
        for level in self.blocks:
            blocks = level(blocks)
            if 2 * blocks.shape[1] in keep:
                kept[2 * blocks.shape[1]] = block_marginals(blocks)
        # Re-upload: qubit q của 8 qubit cuối nhận góc TB của đoạn site thứ q (8 đoạn liên tiếp, như cây cũ).
        angles = 2 * torch.atan2(qubits[..., 1].abs(), qubits[..., 0].abs())
        angles = angles.reshape(batch, self.final_qubits, -1).mean(dim=2)
        scale = self.reupload_scale if self.param_scale == 1.0 else self.reupload_scale * self.param_scale
        angles = angles * scale[None, :]
        c, s = torch.cos(angles / 2), torch.sin(angles / 2)
        gate = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2).to(blocks.dtype)  # (b, q, 2, 2)
        pair = torch.einsum("bkij,bkab->bkiajb", gate[:, 0::2], gate[:, 1::2]).reshape(batch, -1, 4, 4)
        blocks = pair @ blocks @ pair.conj().transpose(-1, -2)
        joint = blocks[:, 0]
        for index in range(1, blocks.shape[1]):
            joint = _kron_blocks(joint, blocks[:, index])
        return self.merge_stage.evolve(joint), kept

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
