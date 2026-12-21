"""S1 model checks using synthetic inputs."""
import math

import torch
from torch.nn import functional as F

from qcnn import S1, build_model
from qcnn.moe.router import QuantumRouter


def test_s1():
    torch.manual_seed(0)
    model = build_model({})
    counts = model.count_parameters()
    assert counts["total"] == 12109
    assert counts["total_free"] == 9389
    assert counts["total_free_nophase"] == 9135
    assert all(head.linear.in_features == 204 for head in model.projections)
    x = torch.rand(2, 1, 28, 28)
    y = model(x)
    assert y.shape == (2, 10)
    gates = model.last["gates"]
    logits = model.last["expert_logits"]
    torch.testing.assert_close(gates, torch.full_like(gates, 1 / 3))
    torch.testing.assert_close(y, logits.mean(1))
    (F.cross_entropy(y, torch.tensor([0, 1])) + model.aux_loss(0.01)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    restored = build_model(S1)
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored.eval()(x), y)


def dense_one(gate: torch.Tensor, qubit: int, qubits: int) -> torch.Tensor:
    out = torch.ones(1, 1, dtype=torch.complex128)
    for q in range(qubits):
        out = torch.kron(out, gate.to(torch.complex128) if q == qubit else torch.eye(2, dtype=torch.complex128))
    return out


def dense_two(gate: torch.Tensor, first: int, second: int, qubits: int) -> torch.Tensor:
    dim = 2 ** qubits
    matrix = torch.zeros(dim, dim, dtype=torch.complex128)
    sf, ss = qubits - 1 - first, qubits - 1 - second
    for column in range(dim):
        a = 2 * ((column >> sf) & 1) + ((column >> ss) & 1)
        rest = column & ~(1 << sf) & ~(1 << ss)
        for out in range(4):
            row = rest | ((out >> 1) << sf) | ((out & 1) << ss)
            matrix[row, column] += complex(gate[out, a])
    return matrix


def dense_router(router: QuantumRouter, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    q = router.qubits
    dim = 2 ** q
    results = []
    with torch.no_grad():
        for sample in range(theta.shape[0]):
            state = torch.zeros(dim, dtype=torch.complex128)
            state[0] = 1
            index = 0
            for round_ in range(router.rounds):
                for qubit in range(q):
                    t, p = float(theta[sample, round_ * q + qubit]), float(phi[sample, round_ * q + qubit])
                    ry = torch.tensor([[math.cos(math.pi * t / 2), -math.sin(math.pi * t / 2)],
                                       [math.sin(math.pi * t / 2), math.cos(math.pi * t / 2)]], dtype=torch.complex128)
                    rz = torch.diag(torch.tensor([1, complex(math.cos(math.pi * p), math.sin(math.pi * p))]))
                    state = dense_one(rz @ ry, qubit, q) @ state
                for _ in range(router.layers):
                    for qubit in range(q):
                        state = dense_one(router.rotations[index][qubit](), qubit, q) @ state
                    reach = (index % (q - 1)) + 1
                    for first in range(q):
                        gate = router.entanglers[index][first]()
                        state = dense_two(gate, first, (first + reach) % q, q) @ state
                    index += 1
            probabilities = state.abs() ** 2
            z = [sum(float(probabilities[k]) * (1 - 2 * ((k >> (q - 1 - qubit)) & 1)) for k in range(dim))
                 for qubit in router.readout_qubits]
            results.append(z)
    return torch.tensor(results)


def test_router_dense():
    print("[-] Quantum router <Z> against a dense matrix simulation")
    generator = torch.Generator().manual_seed(3)
    for qubits, grid in ((3, (2, 3)), (4, (2, 4))):
        torch.manual_seed(5)
        router = QuantumRouter(experts=3, grid=grid, qubits=qubits, layers=2, init_scale=0.7)
        cells = grid[0] * grid[1]
        theta = torch.rand(3, cells, generator=generator) * 1.5 - 0.2
        phi = torch.rand(3, cells, generator=generator) - 0.5
        with torch.no_grad():
            got = router.expectations(theta, phi).double()
        expected = dense_router(router, theta, phi)
        difference = (got - expected).abs().max().item()
        print(f"    Q={qubits} grid={grid} layers=2: max |difference| = {difference:.2e}")
        assert difference < 1e-5, difference
        assert expected.abs().max() > 1e-3, "trivial test"
    print("    [PASS]")


if __name__ == "__main__":
    test_router_dense()
    test_s1()
    print("S1 checks passed")
