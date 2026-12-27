"""Train S1 / S1 nới một ràng buộc / CNN trên Fashion-MNIST 16x16, nhiều seed cùng lúc. Chỉ dùng train 50k + val 10k.

Công thức train như train.py của S1: split seed 20260911, aug xoay +-5 độ dịch +-0,05, batch 64, Adam, ReduceLROnPlateau
(factor 0,5, patience 3) theo val loss RIÊNG từng seed, router balance 0,01. Khác: aug làm trên GPU, số epoch cố định,
không dừng sớm. Bản chọn = epoch có val acc cao nhất.
Đầu ra (--out/<group>): history.csv (mỗi epoch mỗi seed một dòng), config.json, best.pt, last.pt (để chạy tiếp).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from s1_fast import CNNFast, S1Fast

GROUPS = {
    "s1": {}, "s1_lr3e-3": dict(lr=3e-3),
    "kappa1.1": dict(kappa=1.1), "kappa1.5": dict(kappa=1.5), "kappa_free": dict(kappa=0.0),
    "wide": dict(wide=True), "unshare": dict(unshare=True), "front_cnn": dict(front="deep6"),
    "cnn9k": dict(widths=(14, 20)), "cnn9k_lr3e-3": dict(widths=(14, 20), lr=3e-3),
    "cnn12k": dict(widths=(11, 24)), "cnn12k_lr3e-3": dict(widths=(11, 24), lr=3e-3),
    "cnn33k": dict(widths=(21, 39)), "cnn33k_lr3e-3": dict(widths=(21, 39), lr=3e-3),
}


def make_model(group, seeds):
    kw = {k: v for k, v in GROUPS[group].items() if k != "lr"}
    return CNNFast(seeds, kw["widths"]) if "widths" in kw else S1Fast(seeds, **kw)


def load(root, device):
    from torchvision import datasets
    d = datasets.FashionMNIST(root, train=True, download=False)
    x, y = d.data.float().div(255).to(device), d.targets.to(device)
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(20260911)).to(device)
    return x[order[10_000:]], y[order[10_000:]], x[order[:10_000]], y[order[:10_000]]


def small(x):
    """(..., 28, 28) -> (..., 1, 16, 16) như preprocess_full_quantum."""
    out = F.interpolate(x.reshape(-1, 1, 28, 28), size=(16, 16), mode="bilinear", align_corners=False)
    return out.clamp(0, 1).reshape(*x.shape[:-2], 1, 16, 16)


def augment(x, gen, degrees=5.0, translate=0.05):
    """(N, 28, 28): xoay U(-5, 5) độ, dịch số nguyên pixel như torchvision RandomAffine, nội suy bilinear, nền 0."""
    n = x.shape[0]
    a = (torch.rand(n, device=x.device, generator=gen) * 2 - 1) * math.radians(degrees)
    t = ((torch.rand(n, 2, device=x.device, generator=gen) * 2 - 1) * translate * 28).round() * 2 / 28
    c, s = torch.cos(a), torch.sin(a)
    inv = torch.stack((torch.stack((c, s, -c * t[:, 0] - s * t[:, 1]), -1),
                       torch.stack((-s, c, s * t[:, 0] - c * t[:, 1]), -1)), -2)
    grid = F.affine_grid(inv, (n, 1, 28, 28), align_corners=False)
    return F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]


@torch.no_grad()
def evaluate(model, x16, y, batch):
    """-> loss, acc mỗi seed trên cùng một tập."""
    model.eval()
    M = model.M
    loss, hit = torch.zeros(M, device=y.device), torch.zeros(M, device=y.device)
    for i in range(0, len(y), batch):
        b, t = x16[i:i + batch], y[i:i + batch]
        o = model(b[None].expand(M, *b.shape))
        loss += F.cross_entropy(o.reshape(-1, 10), t.repeat(M), reduction="none").reshape(M, -1).sum(1)
        hit += (o.argmax(-1) == t).sum(1)
    return loss / len(y), hit / len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, choices=list(GROUPS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=250)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit-steps", type=int, default=0, help="chỉ chạy N bước mỗi epoch (smoke / đo tốc độ)")
    p.add_argument("--save-memory", action="store_true", help="tính lại encoder khi backward")
    a = p.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(a.out) / a.group
    out.mkdir(parents=True, exist_ok=True)
    lr0 = a.lr or GROUPS[a.group].get("lr", 1e-3)
    model = make_model(a.group, a.seeds).to(dev)
    model.save_memory = a.save_memory
    M = model.M
    names, params = zip(*model.named_parameters())
    (out / "config.json").write_text(json.dumps({**vars(a), "lr": lr0, "free_parameters": model.free_parameters()}, indent=1))
    print(a.group, "free parameters", model.free_parameters(), "lr", lr0, flush=True)
    xt, yt, xv, yv = load(a.data, dev)
    xv16 = small(xv)
    lr = torch.full((M,), lr0, device=dev)
    m1, m2 = [torch.zeros_like(q) for q in params], [torch.zeros_like(q) for q in params]
    best_loss, bad, step, first, rows = torch.full((M,), float("inf")), [0] * M, 0, 1, []
    best_acc, best = [-1.0] * M, {k: v.clone() for k, v in model.state_dict().items()}
    if (out / "last.pt").exists():
        s = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        m1, m2, lr, best_loss, bad, step, rows = s["m1"], s["m2"], s["lr"], s["best_loss"].cpu(), s["bad"], s["step"], s["rows"]
        best_acc, best, first = s["best_acc"], s["best"], s["epoch"] + 1
        print("resume from epoch", first, flush=True)
    N = len(yt)
    steps = a.limit_steps or (N + a.batch - 1) // a.batch
    per_model = lambda v, q: v.reshape(M, *([1] * (q.dim() - 1)))  # noqa: E731
    for epoch in range(first, a.epochs + 1):
        t0 = time.time()
        model.train()
        orders = torch.stack([torch.randperm(N, generator=torch.Generator().manual_seed(s * 1000 + epoch)) for s in a.seeds]).to(dev)
        gen = torch.Generator(device=dev).manual_seed(a.seeds[0] * 1000 + epoch)
        tot, hit, seen = torch.zeros(M, device=dev), torch.zeros(M, device=dev), 0
        for i in range(steps):
            idx = orders[:, i * a.batch:(i + 1) * a.batch]
            B = idx.shape[1]
            x = small(augment(xt[idx.reshape(-1)], gen)).reshape(M, B, 1, 16, 16)
            y = yt[idx]
            o = model(x)
            ce = F.cross_entropy(o.reshape(-1, 10), y.reshape(-1), reduction="none").reshape(M, B)
            grads = torch.autograd.grad(ce.mean(1).sum() + 0.01 * model.aux(), params)
            step += 1
            with torch.no_grad():  # Adam mặc định, lr riêng từng seed
                torch._foreach_lerp_(m1, grads, 0.1)
                torch._foreach_mul_(m2, 0.999)
                torch._foreach_addcmul_(m2, grads, grads, 0.001)
                c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
                for q, u, v in zip(params, m1, m2):
                    q.sub_(per_model(lr / c1, q) * u / ((v / c2).sqrt() + 1e-8))
                tot += ce.sum(1)
                hit += (o.argmax(-1) == y).sum(1)
                seen += B
        t1 = time.time()
        vl, va = evaluate(model, xv16, yv, a.eval_batch)
        vl, va, tl, ta = vl.cpu(), va.cpu(), (tot / seen).cpu(), (hit / seen).cpu()
        kap = model.kappas()
        now = {k: v for k, v in model.state_dict().items()}
        for j, seed in enumerate(a.seeds):
            rows.append([a.group, seed, epoch, f"{lr[j].item():.3g}", round(tl[j].item(), 6), round(ta[j].item(), 6),
                         round(vl[j].item(), 6), round(va[j].item(), 6), round(kap[j].median().item(), 4),
                         round(kap[j].max().item(), 4), round(time.time() - t0, 1)])
            if va[j] > best_acc[j]:
                best_acc[j] = va[j].item()
                for k, v in now.items():
                    part = v.shape[0] // M if v.shape[0] != M else 1  # thống kê BN: M * số kênh
                    best[k][j * part:(j + 1) * part] = v[j * part:(j + 1) * part]
            if vl[j] < best_loss[j] * (1 - 1e-4):
                best_loss[j], bad[j] = vl[j], 0
            else:
                bad[j] += 1
                if bad[j] > 3:
                    lr[j], bad[j] = max(lr[j].item() * 0.5, 1e-6), 0
        with (out / "history.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("group seed epoch lr train_loss train_acc_aug val_loss val_acc kappa_median kappa_max sec".split())
            w.writerows(rows)
        torch.save(dict(model=now, m1=m1, m2=m2, lr=lr, best_loss=best_loss, bad=bad, step=step, rows=rows,
                        best_acc=best_acc, best=best, epoch=epoch), out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")
        torch.save(dict(model=best, best_acc=best_acc, seeds=a.seeds, group=a.group), out / "best.pt")
        print(f"ep {epoch} train {ta.mean() * 100:.2f} val {' '.join(f'{v * 100:.2f}' for v in va)} mean {va.mean() * 100:.2f} "
              f"| kappa {kap.median():.3f}/{kap.max():.3f} | {t1 - t0:.0f}+{time.time() - t1:.0f}s "
              f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G", flush=True)
        if not torch.isfinite(vl).all():
            print("LOI: loss khong huu han", flush=True)
            break
    (out / "DONE").write_text(time.strftime("%d/%m %H:%M:%S"))
    print("RUN_DONE", a.group, "best val", " ".join(f"{b * 100:.2f}" for b in best_acc), flush=True)


if __name__ == "__main__":
    main()
