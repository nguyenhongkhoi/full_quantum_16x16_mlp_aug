"""Kiểm tra cây bond 2 (--bond 2, qcnn/core/bond2.py). Chạy trên máy train (CPU, vài giây):
    python .\\test_bond2.py
Phải kết thúc bằng "ALL BOND2 TESTS PASSED".

1. Cây B2 nhỏ (16 site, 4 qubit cuối, cổng ngẫu nhiên lớn, re-upload khác 0) so với mô phỏng statevector đầy đủ
   16 qubit (complex128): ma trận mật độ chung sau khối cuối và marginal từng qubit của tầng giữa phải trùng.
2. Số tham số FREE: S1 (bond 1) vẫn 9.389; B2 samebasis + router quantum = 9.629 (mỗi cây 888 = 5 tầng x 48 +
   re-upload 8 + khối cuối 640); --bond 2 không đổi số tham số khi đổi --orders.
3. Model B2 đầy đủ (256 site): forward train + backward, mọi tham số có gradient; đầu ra hữu hạn; tổng xác suất 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from qcnn import build_model
from qcnn.core.bond2 import Bond2QuantumTNCore

S1_ARGS = dict(front="qconv4x3", orders=["row", "column", "morton"], side_level=32, expert_head="samebasis",
               router="quantum", router_source="encoder", router_grid=[4, 4], router_qubits=8, router_layers=1,
               router_ansatz="se", router_init_scale=0.01, mix="logits", gate_noise=0.0, dropout=0.0)


def apply_gate(psi: torch.Tensor, gate: torch.Tensor, qubits: list, n: int) -> torch.Tensor:
    """Statevector (2^n,), qubit 0 = most significant; gate on `qubits` (its first qubit = qubits[0])."""
    k = len(qubits)
    t = psi.reshape([2] * n)
    t = t.movedim(qubits, list(range(k)))
    shape = t.shape
    t = (gate @ t.reshape(2 ** k, -1)).reshape(shape)
    return t.movedim(list(range(k)), qubits).reshape(-1)


def reduced(psi: torch.Tensor, keep: list, n: int) -> torch.Tensor:
    t = psi.reshape([2] * n).movedim(keep, list(range(len(keep)))).reshape(2 ** len(keep), -1)
    return t @ t.conj().T


def test_exact_small():
    print("[-] B2 core vs full statevector (16 qubits)")
    torch.manual_seed(3)
    n, final = 16, 4
    core = Bond2QuantumTNCore(input_sites=n, final_qubits=final, init_scale=0.7, n_layers=2)
    with torch.no_grad():
        core.reupload_scale.copy_(torch.randn(final))
    raw = torch.randn(1, n, 2, dtype=torch.complex64)
    qubits = raw / raw.abs().pow(2).sum(-1, keepdim=True).sqrt()
    with torch.no_grad():
        joint, kept = core.forward_levels(qubits, keep=(8,))

    psi = qubits[0, 0].to(torch.complex128)
    for site in range(1, n):
        psi = torch.kron(psi, qubits[0, site].to(torch.complex128))
    alive = list(range(n))
    blocks = [(alive[2 * i], alive[2 * i + 1]) for i in range(n // 2)]
    mid = None
    with torch.no_grad():
        for level in core.blocks:
            cross, left, right = (g().to(torch.complex128) for g in (level.cross, level.left, level.right))
            new = []
            for (x0, x1), (y0, y1) in zip(blocks[0::2], blocks[1::2]):
                psi = apply_gate(psi, cross, [x1, y0], n)
                psi = apply_gate(psi, left, [x0, x1], n)
                psi = apply_gate(psi, right, [y0, y1], n)
                new.append((x0, y1))
            blocks = new
            if 2 * len(blocks) == 8:
                mid = [reduced(psi, [q], n) for b in blocks for q in b]
        alive = [q for b in blocks for q in b]
        angles = 2 * torch.atan2(qubits[0, :, 1].abs(), qubits[0, :, 0].abs()).double()
        angles = angles.reshape(final, -1).mean(dim=1) * core.reupload_scale.double()
        for q, angle in zip(alive, angles):
            c, s = torch.cos(angle / 2), torch.sin(angle / 2)
            psi = apply_gate(psi, torch.tensor([[c, -s], [s, c]], dtype=torch.complex128), [q], n)
        expected = core.merge_stage.evolve(reduced(psi, alive, n)[None].to(torch.complex64))
    err_joint = (joint - expected).abs().max().item()
    err_mid = max((kept[8][0, i] - mid[i].to(torch.complex64)).abs().max().item() for i in range(8))
    print(f"    max |diff| joint {err_joint:.2e}, level-8 marginals {err_mid:.2e}")
    assert err_joint < 1e-4 and err_mid < 1e-4, "B2 core does not match the full statevector simulation"
    print("    OK")


def test_parameters():
    print("[-] Parameter counts (FREE)")
    s1 = build_model(dict(S1_ARGS)).count_parameters()
    assert s1["total_free"] == 9389, s1["total_free"]
    b2 = build_model(dict(S1_ARGS, bond=2)).count_parameters()
    b2o = build_model(dict(S1_ARGS, bond=2, orders=["row", "morton", "morton_shift4"])).count_parameters()
    print(f"    S1 {s1['total_free']} (trees {s1['quantum_free']}) | B2 {b2['total_free']} (trees {b2['quantum_free']},"
          f" no phase {b2['total_free_nophase']}) | B2 row morton morton_shift4 {b2o['total_free']}")
    assert b2["quantum_free"] == 3 * 888, b2["quantum_free"]
    assert b2["total_free"] == 9629, b2["total_free"]
    assert b2o["total_free"] == 9629
    print("    OK")


def test_forward_backward():
    print("[-] B2 full model forward / backward (batch 2)")
    torch.manual_seed(0)
    model = build_model(dict(S1_ARGS, bond=2, orders=["row", "morton", "morton_shift4"]))
    model.train()
    images = torch.rand(2, 1, 28, 28)
    output = model(images, mode="soft")
    assert torch.isfinite(output).all()
    loss = torch.nn.functional.cross_entropy(output, torch.tensor([1, 7]))
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient: {missing[:5]}"
    with torch.no_grad():
        model.eval()
        probs = model(images, mode="soft").softmax(1)
    assert torch.allclose(probs.sum(1), torch.ones(2), atol=1e-5)
    print(f"    loss {loss.item():.4f}, all {sum(1 for _ in model.parameters())} parameter tensors have gradients")
    print("    OK")


if __name__ == "__main__":
    test_exact_small()
    test_parameters()
    test_forward_backward()
    print("ALL BOND2 TESTS PASSED")
