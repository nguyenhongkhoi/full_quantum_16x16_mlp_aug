"""Checks before the queue: parameter counts, unitarity, finite gradients, step time on the GPU."""
import sys
import time

import torch

sys.path.insert(0, ".")
from convs.quantum_backbones import VQCSU4, VQCFree, MLP16, frqi_state, apply_pair, N_QUBITS  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print("{} {} {}".format("PASS" if cond else "FAIL", name, detail))


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
x = (torch.rand(128, 1, 32, 32, device=device) - 0.2860) / 0.3530  # normalised like the dataset

counts = {"vqc_su4": (VQCSU4(), 1200), "vqc_free": (VQCFree(), 1280), "mlp16": (MLP16(), 1231)}
for name, (model, expected) in counts.items():
    model = model.to(device)
    n = sum(p.numel() for p in model.parameters())
    check(name + " parameters", n == expected, "{} (expected {})".format(n, expected))
    out = model(x)["features"]
    check(name + " output shape", tuple(out.shape) == (128, 16), str(tuple(out.shape)))
    if name != "mlp16":
        check(name + " probabilities sum to 16", torch.allclose(out.sum(1), torch.full((128,), 16.0, device=device), atol=1e-3),
              "{:.6f}".format(float(out.sum(1).mean())))
    loss = out.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    check(name + " gradients finite and nonzero", all(g is not None and torch.isfinite(g).all() for g in grads)
          and sum(float(g.abs().sum()) for g in grads) > 0)
    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.time()
    for _ in range(10):
        model.zero_grad()
        model(x)["features"].pow(2).mean().backward()
    torch.cuda.synchronize() if device == "cuda" else None
    print("TIME {} {:.1f} ms per forward+backward, batch 128".format(name, (time.time() - t0) * 100))

# unitarity of the SU(4) gates and norm preservation of the full circuit
vqc = VQCSU4(init_std=1.0).to(device)
gates = vqc.gates()
eye = torch.eye(4, dtype=torch.complex64, device=device)
err = float((gates @ gates.conj().transpose(-1, -2) - eye).abs().max())
check("SU(4) gates unitary (random angles)", err < 1e-5, "max error {:.2e}".format(err))
det = torch.linalg.det(gates)
check("SU(4) determinant 1", float((det - 1).abs().max()) < 1e-4, "max |det-1| {:.2e}".format(float((det - 1).abs().max())))
state = frqi_state(vqc.pixels(x)).reshape(128, -1).to(torch.complex64)
check("FRQI state normalised", float((state.abs().pow(2).sum(1) - 1).abs().max()) < 1e-5)
for q in range(N_QUBITS - 1):
    state = apply_pair(state, gates[q], q)
check("norm kept by a ladder", float((state.abs().pow(2).sum(1) - 1).abs().max()) < 1e-4)
print("BACKBONE_CHECKS_PASS" if ok else "BACKBONE_CHECKS_FAIL")
sys.exit(0 if ok else 1)
