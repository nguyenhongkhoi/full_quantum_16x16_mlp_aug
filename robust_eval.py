"""Đánh giá thêm (không train) trên tập VALIDATION cố định: QCNN (train.py) và CNN (classical_cnn) dùng chung code.

Phần (--part):
  attack   tấn công đối kháng L-inf trên ảnh 28x28 [0, 1]: FGSM và PGD (--pgd-steps bước, bước 2,5*eps/steps,
           khởi tạo ngẫu nhiên), các eps trong --eps. Đo trên --attack-samples ảnh val đầu.
  calib    calibration trên đủ 10.000 ảnh val sạch: ECE (15 ô đều), MCE, NLL, Brier, độ tin TB, acc.
  corrupt  dữ liệu lệch trên --corrupt-samples ảnh val đầu: xoay +-10/15/20/30 độ (TB hai chiều), dịch 2/3/4 px
           (TB 4 hướng), nhiễu Gauss sigma 0,1/0,2/0,3 (cắt về [0, 1], seed cố định), làm mờ Gauss sigma 0,5/1/1,5.

Ảnh val không aug, cùng split với train (split-seed trong checkpoint). Model nạp từ checkpoint (mặc định MAX =
model_best_val_acc.pt). QCNN dùng đầu ra soft. Kết quả: <out-dir>/<label>_<part>.json; file đã có thì bỏ qua (chạy
lại là chạy tiếp), --force để tính lại.

Gradient qua QCNN: model đặt train() để bật gradient checkpointing (chỉ tiết kiệm bộ nhớ, kết quả như eval);
BatchNorm / Dropout giữ eval; gate noise phải = 0. Script tự kiểm logit train() và eval() trùng nhau trên 1 batch.

  python .\\robust_eval.py --part attack --model S1_mnist_s1=.\\runs\\mnist_S1_samebasis_seed1\\model_best_val_acc.pt `
      --model CNN1420_mnist=.\\classical_cnn\\runs\\w14_20_lr0.003_seed0\\model_best_val_acc.pt --out-dir .\\robust
"""
from __future__ import annotations

import argparse
import importlib.util
import json

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from qcnn import build_model as build_qcnn
from qcnn.data import DATASETS


def _load_cnn_module():
    spec = importlib.util.spec_from_file_location("classical_cnn_models", ROOT / "classical_cnn" / "models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CNN_MODELS = _load_cnn_module()
PARTS = ("attack", "calib", "corrupt")


# ---------------------------------------------------------------- model
def load_model(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    args = dict(state["config"]["args"])
    if "expert_head" in args:
        kind, model = "qcnn", build_qcnn(args)
        if float(args.get("gate_noise", 0.0)) != 0.0:
            raise SystemExit(f"{path}: gate_noise != 0, train() would add noise; not supported")
    else:
        kind, model = "cnn", CNN_MODELS.build_model(args)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()
    info = {"checkpoint": str(path), "kind": kind, "epoch": state.get("epoch"),
            "val_acc_saved": state.get("val_acc"), "dataset": args.get("dataset", "mnist"),
            "split_seed": int(args.get("split_seed", 20260911)), "params": model.count_parameters()}
    return model, info


def forward(model, images: torch.Tensor) -> torch.Tensor:
    return model(images, mode="soft") if hasattr(model, "orders") else model(images)


def grad_mode(model) -> None:
    """train() (QCNN: gradient checkpointing) but BatchNorm / Dropout stay in eval."""
    model.train()
    for module in model.modules():
        if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.Dropout)):
            module.eval()


def check_grad_mode(model, images: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        a = forward(model, images)
    grad_mode(model)
    with torch.enable_grad():
        b = forward(model, images.clone().requires_grad_(True))
    model.eval()
    return (a - b.detach()).abs().max().item()


# ---------------------------------------------------------------- data
def val_loader(dataset: str, data_root: str, split_seed: int, count: int, batch_size: int, device):
    order = torch.randperm(60_000, generator=torch.Generator().manual_seed(split_seed)).tolist()
    indices = order[:10_000][:count] if count > 0 else order[:10_000]
    base = DATASETS[dataset](root=data_root, train=True, download=True, transform=transforms.ToTensor())
    return DataLoader(Subset(base, indices), batch_size=batch_size, shuffle=False, num_workers=0,
                      pin_memory=device.type == "cuda")


# ---------------------------------------------------------------- part: attack
def attack_batch(model, images, labels, eps: float, steps: int, generator) -> torch.Tensor:
    """steps = 0: FGSM; else PGD L-inf with random start. Returns adversarial images."""
    if steps == 0:
        x = images.clone().requires_grad_(True)
        loss = F.cross_entropy(forward(model, x), labels)
        grad, = torch.autograd.grad(loss, x)
        return (images + eps * grad.sign()).clamp(0, 1).detach()
    alpha = 2.5 * eps / steps
    noise = (torch.rand(images.shape, generator=generator) * 2 - 1).to(images.device) * eps
    x = (images + noise).clamp(0, 1)
    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        loss = F.cross_entropy(forward(model, x), labels)
        grad, = torch.autograd.grad(loss, x)
        x = x.detach() + alpha * grad.sign()
        x = torch.min(torch.max(x, images - eps), images + eps).clamp(0, 1)
    return x.detach()


def run_attack(model, loader, device, eps_list, steps: int, log) -> dict:
    generator = torch.Generator().manual_seed(0)
    first = next(iter(loader))[0][:8].to(device)
    diff = check_grad_mode(model, first)
    log(f"  check train() vs eval() logits max |diff| = {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("train() and eval() outputs differ; attack would be wrong")
    attacks = [("fgsm", 0)] + ([(f"pgd{steps}", steps)] if steps > 0 else [])
    correct = {"clean": 0}
    for name, _ in attacks:
        for eps in eps_list:
            correct[f"{name}_eps{eps:g}"] = 0
    total = 0
    t0 = time.time()
    for index, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)
        model.eval()
        with torch.no_grad():
            correct["clean"] += (forward(model, images).argmax(1) == labels).sum().item()
        for name, n_steps in attacks:
            for eps in eps_list:
                grad_mode(model)
                adv = attack_batch(model, images, labels, eps, n_steps, generator)
                model.eval()
                with torch.no_grad():
                    correct[f"{name}_eps{eps:g}"] += (forward(model, adv).argmax(1) == labels).sum().item()
        total += labels.numel()
        log(f"  attack batch {index}/{len(loader)} | clean {correct['clean'] / total * 100:.2f} | "
            + " ".join(f"{k} {v / total * 100:.2f}" for k, v in correct.items() if k != "clean")
            + f" | {time.time() - t0:.0f}s")
    model.eval()
    return {"samples": total, "eps": eps_list, "pgd_steps": steps, "grad_mode_max_diff": diff,
            "acc": {k: v / total for k, v in correct.items()}}


# ---------------------------------------------------------------- part: calib
def run_calib(model, loader, device, bins: int, log) -> dict:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, target in loader:
            probs.append(forward(model, images.to(device)).float().softmax(1).cpu())
            labels.append(target)
    probs, labels = torch.cat(probs), torch.cat(labels)
    conf, pred = probs.max(1)
    right = (pred == labels).float()
    edges = torch.linspace(0, 1, bins + 1)
    ece, mce, table = 0.0, 0.0, []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (conf > low) & (conf <= high)
        n = int(mask.sum())
        if n == 0:
            table.append({"low": low.item(), "high": high.item(), "count": 0})
            continue
        gap = abs(right[mask].mean().item() - conf[mask].mean().item())
        ece += n / len(conf) * gap
        mce = max(mce, gap)
        table.append({"low": low.item(), "high": high.item(), "count": n, "acc": right[mask].mean().item(),
                      "conf": conf[mask].mean().item()})
    nll = F.nll_loss(probs.clamp_min(1e-12).log(), labels).item()
    brier = ((probs - F.one_hot(labels, probs.shape[1]).float()) ** 2).sum(1).mean().item()
    result = {"samples": len(labels), "bins": bins, "acc": right.mean().item(), "mean_conf": conf.mean().item(),
              "ece": ece, "mce": mce, "nll": nll, "brier": brier, "reliability": table}
    log(f"  calib acc {result['acc'] * 100:.2f} | ECE {ece * 100:.2f} | MCE {mce * 100:.2f} | NLL {nll:.4f} | "
        f"Brier {brier:.4f} | mean conf {result['mean_conf'] * 100:.2f}")
    return result


# ---------------------------------------------------------------- part: corrupt
def corruptions():
    """name -> list of functions (images (B,1,28,28) -> images); the accuracy of a name is the mean over its list."""
    def rot(angle):
        return lambda x: TF.rotate(x, angle, interpolation=InterpolationMode.BILINEAR, fill=0.0)

    def shift(dx, dy):
        return lambda x: TF.affine(x, angle=0.0, translate=[dx, dy], scale=1.0, shear=[0.0, 0.0],
                                   interpolation=InterpolationMode.BILINEAR, fill=0.0)

    def noise(sigma):
        def apply(x):
            g = torch.Generator().manual_seed(int(sigma * 1000) + x.shape[0])
            return (x + sigma * torch.randn(x.shape, generator=g).to(x.device)).clamp(0, 1)
        return apply

    def blur(sigma):
        return lambda x: TF.gaussian_blur(x, kernel_size=7, sigma=sigma)

    table = {"clean": [lambda x: x]}
    for angle in (10, 15, 20, 30):
        table[f"rotate{angle}"] = [rot(angle), rot(-angle)]
    for px in (2, 3, 4):
        table[f"shift{px}px"] = [shift(px, 0), shift(-px, 0), shift(0, px), shift(0, -px)]
    for sigma in (0.1, 0.2, 0.3):
        table[f"noise{sigma:g}"] = [noise(sigma)]
    for sigma in (0.5, 1.0, 1.5):
        table[f"blur{sigma:g}"] = [blur(sigma)]
    return table


def run_corrupt(model, loader, device, log) -> dict:
    model.eval()
    table = corruptions()
    correct = {name: [0] * len(funcs) for name, funcs in table.items()}
    total = 0
    t0 = time.time()
    with torch.no_grad():
        for index, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            for name, funcs in table.items():
                for k, func in enumerate(funcs):
                    correct[name][k] += (forward(model, func(images)).argmax(1) == labels).sum().item()
            total += labels.numel()
            if index % 10 == 0 or index == len(loader):
                log(f"  corrupt batch {index}/{len(loader)} | {time.time() - t0:.0f}s")
    acc = {name: sum(v) / (len(v) * total) for name, v in correct.items()}
    detail = {name: [c / total for c in v] for name, v in correct.items()}
    log("  " + " | ".join(f"{k} {v * 100:.2f}" for k, v in acc.items()))
    return {"samples": total, "acc": acc, "acc_each_direction": detail}


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=PARTS, nargs="+", required=True)
    parser.add_argument("--model", nargs="+", required=True, metavar="LABEL=CHECKPOINT",
                        help="Each: label=path to model_best_val_acc.pt (QCNN or CNN)")
    parser.add_argument("--data-root", default="./mnist_data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--attack-batch-size", type=int, default=32, help="Smaller: backward through the QCNN")
    parser.add_argument("--attack-samples", type=int, default=2000, help="First N val images for attacks")
    parser.add_argument("--corrupt-samples", type=int, default=5000, help="First N val images for corruptions")
    parser.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1])
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--bins", type=int, default=15)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test: cap every part at N val images")
    parser.add_argument("--out-dir", default="./robust")
    parser.add_argument("--force", action="store_true", help="Recompute even if the JSON exists")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / "robust_log.txt").open("a", encoding="utf-8")

    def log(text: str) -> None:
        print(text, flush=True)
        log_file.write(text + "\n")
        log_file.flush()

    device = torch.device(args.device)
    log(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} robust_eval.py {' '.join(sys.argv[1:])}")
    for spec in args.model:
        label, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--model needs LABEL=CHECKPOINT, got {spec!r}")
        todo = [p for p in args.part if args.force or not (out_dir / f"{label}_{p}.json").exists()]
        if not todo:
            log(f"[skip] {label}: {', '.join(args.part)} already done")
            continue
        model, info = load_model(Path(path).resolve(), device)
        log(f"[{label}] {info['kind']} {info['dataset']} epoch {info['epoch']} params {info['params'].get('total_free', info['params']['total'])} "
            f"<- {info['checkpoint']}")

        def cap(n: int) -> int:
            return min(n, args.limit) if args.limit else n

        for part in todo:
            t0 = time.time()
            if part == "attack":
                loader = val_loader(info["dataset"], args.data_root, info["split_seed"], cap(args.attack_samples),
                                    args.attack_batch_size, device)
                result = run_attack(model, loader, device, args.eps, args.pgd_steps, log)
            elif part == "calib":
                loader = val_loader(info["dataset"], args.data_root, info["split_seed"], cap(10_000),
                                    args.batch_size, device)
                result = run_calib(model, loader, device, args.bins, log)
            else:
                loader = val_loader(info["dataset"], args.data_root, info["split_seed"], cap(args.corrupt_samples),
                                    args.batch_size, device)
                result = run_corrupt(model, loader, device, log)
            result.update({"label": label, "part": part, "model": info, "seconds": round(time.time() - t0, 1),
                           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
            with (out_dir / f"{label}_{part}.json").open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            log(f"[{label}] {part} done in {result['seconds']:.0f}s -> {label}_{part}.json")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    log_file.close()


if __name__ == "__main__":
    main()
