"""Kiểm S1Fast cho cùng logit và cùng gradient với model S1 gốc (qcnn.moe.model), kể cả sau khi làm lệch tham số."""
import torch

from s1_fast import CNNFast, ORDERS, S1Fast, original, pack
from qcnn.encoding.preprocessing import preprocess_full_quantum

torch.set_num_threads(8)
seeds, B = (0, 1), 3
images = torch.rand(len(seeds), B, 1, 28, 28)
fast, refs = S1Fast(seeds), [original(s) for s in seeds]
for i, ref in enumerate(refs):  # đưa tham số ra xa khởi tạo để kiểm mọi nhánh
    torch.manual_seed(50 + i)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.3 * torch.randn_like(p))
    for name, value in pack(ref).items():
        with torch.no_grad():
            if name == "tree":
                for k in range(5):
                    getattr(fast, f"tree{k}")[i] = value[:, k][:, None]
            else:
                getattr(fast, name)[i] = value
x = torch.stack([preprocess_full_quantum(im, (16, 16)) for im in images]).reshape(len(seeds), B, 1, 16, 16)
out = fast(x)
(out.square().mean() * len(seeds) + 0.01 * fast.aux()).backward()
worst = 0.0
for i, ref in enumerate(refs):
    ref.train()
    o = ref(images[i])
    (o.square().mean() + ref.aux_loss(0.01)).backward()
    d = (o - out[i]).abs().max().item()
    g = max((ref.front.stages[1].angles.grad - fast.enc_angles.grad[i, 1]).abs().max().item(),
            (ref.cores[2].blocks[1].conv.raw_real.grad - fast.tree1.grad[i, 2, 0, 0, 0]).abs().max().item(),
            (ref.cores[1].merge_stage.entanglers[2][5].raw_imag.grad - fast.ent.grad[i, 1, 2, 5, 1]).abs().max().item(),
            (ref.router.entanglers[1][3].raw_real.grad - fast.r_ent.grad[i, 1, 3, 0]).abs().max().item(),
            (ref.cores[0].reupload_scale.grad - fast.reup.grad[i, 0]).abs().max().item())
    print(f"seed {seeds[i]}: |logit diff| {d:.2e} (|logit| {o.abs().max():.2f}), |grad diff| {g:.2e} "
          f"(|grad| {ref.front.stages[0].angles.grad.abs().max():.2e})")
    worst = max(worst, d, g)
print("S1 free parameters", fast.free_parameters())
base = S1Fast(seeds)(x)
for kw in (dict(kappa=1.1), dict(kappa=0.0), dict(unshare=True), dict(wide=True), dict(front="deep6")):
    m = S1Fast(seeds, **kw)
    print(kw, "free", m.free_parameters(), "init |logit - S1|", f"{(m(x) - base).abs().max():.2e}")
    if kw.get("kappa", 1) != 1:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n.endswith("_s"):
                    p.add_(torch.randn_like(p))
        print("   kappa max after noise", f"{m.kappas().max():.4f}", "finite", bool(torch.isfinite(m(x)).all()))
from classical_cnn.models import SmallCNN  # noqa: E402
c = CNNFast(seeds, (14, 20)).train()
torch.manual_seed(1)
r = SmallCNN(widths=(14, 20)).train()
print("cnn diff", f"{(c(x)[1] - r(images[1])).abs().max():.2e}", c.free_parameters())
print("PASS" if worst < 2e-4 else "FAIL", worst)
