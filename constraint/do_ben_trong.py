"""Đo bên trong model đã train xong (last.pt): thông tin lớp mất ở tầng nào. Chỉ dùng train 50k và val 10k.

python do_ben_trong.py --data ... --out <thư mục có các nhóm> [--names s1 wide ...]
Ghi <nhóm>/do.csv: seed, stage, dims, metric, value
  clean     acc / loss trên 10k ảnh train KHÔNG aug và trên val (học thiếu hay học tủ)
  probe     val acc của softmax tuyến tính train trên đặc trưng của từng tầng (mọi quan sát của mỗi nút, gộp 3 cây)
  probe_mlp như trên, MLP 256 ẩn: phần thông tin có nhưng phép đọc tuyến tính không lấy được
  pca       softmax tuyến tính trên PCA của ảnh 16x16 với CÙNG số chiều (mốc so)
  purity    Tr rho^2 trung bình của một nút (1 = thuần; thấp = thông tin đã sang qubit bị bỏ)
  dist      khoảng cách vết trung bình giữa trạng thái trung bình của hai lớp, trung bình trên các nút
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F

from run_fashion import evaluate, load, make_model, small


def pauli_vectors(rho):
    """(..., D, D) -> (..., D^2 - 1) giá trị kỳ vọng Pauli."""
    D = rho.shape[-1]
    one = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                       dtype=rho.dtype, device=rho.device)
    if D == 2:
        ops = one[1:]
    else:
        ops = torch.stack([torch.kron(one[a], one[b]) for a, b in product(range(4), repeat=2)][1:])
    return torch.einsum("...ij,pji->...p", rho, ops).real


@torch.no_grad()
def features(model, x, batch=250):
    """-> dict tầng -> (M, N, d) và thống kê trạng thái."""
    model.eval()
    M, bags, pure = model.M, {}, {}
    for i in range(0, len(x), batch):
        b = x[i:i + batch]
        _, levels, last = model(b[None].expand(M, *b.shape), keep_levels=True)
        B = len(b)
        if last.dim() == 4:  # S1
            for k, rho in enumerate(levels):
                n = rho.shape[3]
                if k == 0:
                    rho = rho[:, :1]  # ba cây cùng một đầu vào, khác thứ tự
                f = pauli_vectors(rho)
                bags.setdefault(f"tree_{n}", []).append(f.transpose(1, 2).reshape(M, B, -1).half())
                pure.setdefault(f"tree_{n}", []).append((rho.abs() ** 2).sum((-1, -2)).mean((1, 3)))
            bags.setdefault("root", []).append(last[..., :108].transpose(1, 2).reshape(M, B, -1).half())
            bags.setdefault("head_input", []).append(last.transpose(1, 2).reshape(M, B, -1).half())
        else:
            for name, f in zip(("conv1", "conv2", "hidden"), levels):
                bags.setdefault(name, []).append(f)
    return {k: torch.cat(v, 1) for k, v in bags.items()}, {k: torch.cat(v, 1).mean(1) for k, v in pure.items()}


def probe(ft, yt, fv, yv, hidden=0, epochs=15, batch=500, whiten=True):
    """ft (M, N, d) -> val acc (M,): softmax tuyến tính hoặc MLP trên đặc trưng chuẩn hóa, Adam + cosine."""
    M, N, d = ft.shape
    part = ft[:, :10_000].float()
    mu, sd = part.mean(1, keepdim=True), part.std(1, keepdim=True) + 1e-3
    if not whiten:  # PCA: giữ tỉ lệ giữa các chiều, chỉ chia một số chung
        sd = sd.pow(2).mean(-1, keepdim=True).sqrt()
    g = torch.Generator(device=ft.device).manual_seed(0)
    sizes = [d, hidden, 10] if hidden else [d, 10]
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        w = torch.randn(M, a, b, device=ft.device, generator=g) / a ** 0.5
        ps += [w if hidden else w * 0, torch.zeros(M, 1, b, device=ft.device)]
    ps = [p.requires_grad_() for p in ps]

    def net(f):
        f = (f.float() - mu) / sd
        for i in range(0, len(ps), 2):
            f = torch.baddbmm(ps[i + 1], f, ps[i])
            if i + 2 < len(ps):
                f = F.gelu(f)
        return f
    opt = torch.optim.Adam(ps, lr=2e-3, weight_decay=1e-5)
    total = epochs * (N // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    for _ in range(epochs):
        order = torch.randperm(N, device=ft.device, generator=g)
        for i in range(N // batch):
            idx = order[i * batch:(i + 1) * batch]
            loss = F.cross_entropy(net(ft[:, idx]).reshape(-1, 10), yt[idx].repeat(M), reduction="sum") / batch
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return (net(fv).argmax(-1) == yv).float().mean(1)


def class_distance(f, y):
    """f (M, N, 3 nhóm tọa độ Pauli của mỗi nút 1 qubit) -> khoảng cách vết trung bình giữa các lớp (M,)."""
    M, N, d = f.shape
    v = torch.stack([f[:, y == c].float().mean(1) for c in range(10)], 1).reshape(M, 10, d // 3, 3)
    diff = (v[:, :, None] - v[:, None]).norm(dim=-1) / 2  # qubit đơn: vết = nửa độ dài hiệu Bloch
    return diff.mean(-1).sum((1, 2)) / 90


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--names", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    dev = torch.device("cuda")
    xt, yt, xv, yv = load(a.data, dev)
    if a.limit:
        xt, yt = xt[:a.limit], yt[:a.limit]
    xt, xv = small(xt), small(xv)
    flat, flatv = xt.reshape(len(xt), -1), xv.reshape(len(xv), -1)
    mean = flat.mean(0)
    _, vec = torch.linalg.eigh(torch.cov(flat.T))
    vec = vec.flip(1)
    pca_cache = {}
    names = a.names or [q.parent.name for q in sorted(Path(a.out).glob("*/DONE"))]
    for name in names:
        folder = Path(a.out) / name
        if (folder / "do.csv").exists() or not (folder / "last.pt").exists():
            continue
        s = torch.load(folder / "last.pt", map_location=dev, weights_only=False)
        model = make_model(s["group"], s["seeds"]).to(dev)
        model.load_state_dict(s["model"])
        rows = []

        def add(stage, dims, metric, values):
            rows.extend([name, seed, stage, dims, metric, round(float(v), 6)] for seed, v in zip(s["seeds"], values))
        for label, x, y in (("train", xt[:10_000], yt[:10_000]), ("val", xv, yv)):
            loss, acc = evaluate(model, x, y, 250)
            add(label, 0, "clean_loss", loss)
            add(label, 0, "clean_acc", acc)
        ft, _ = features(model, xt)
        fv, pure = features(model, xv)
        for stage in ft:
            d = ft[stage].shape[-1]
            add(stage, d, "probe", probe(ft[stage], yt, fv[stage], yv))
            add(stage, d, "probe_mlp", probe(ft[stage], yt, fv[stage], yv, hidden=256))
            k = min(d, 256)
            if k not in pca_cache:
                pca_cache[k] = probe(((flat - mean) @ vec[:, :k])[None], yt, ((flatv - mean) @ vec[:, :k])[None], yv, whiten=False)[0]
            add(stage, k, "pca", [pca_cache[k]] * model.M)
            if stage in pure:
                add(stage, d, "purity", pure[stage])
                if (d // 3) % int(stage[5:]) == 0 and d // int(stage[5:]) in (3, 9):
                    add(stage, d, "dist", class_distance(fv[stage], yv))
        with (folder / "do.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow("name seed stage dims metric value".split())
            w.writerows(rows)
        print("DO_DONE", name, flush=True)
        for r in rows:
            if r[1] == s["seeds"][0]:
                print("  ", *r[2:], flush=True)
        del ft, fv, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
