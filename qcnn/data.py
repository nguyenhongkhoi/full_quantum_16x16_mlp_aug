"""Dữ liệu: seed, MNIST / Fashion-MNIST, split cố định 50.000 train / 10.000 validation, augmentation."""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset
from torchvision import datasets, transforms


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 10 lớp. mnist / fashion: ảnh xám 28x28. cifar10 / svhn: ảnh màu 32x32, chuyển xám ngay khi nạp (Grayscale,
# trọng số ITU-R 601 như rgb_to_grayscale của model) -> mọi model (QCNN và CNN) nhận cùng ảnh 1 kênh; model tự
# resize về 16x16. svhn: chỉ dùng tập "train" (73.257 ảnh), không dùng "extra"; nhãn 0-9 (torchvision đổi 10 -> 0).
DATASETS = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST,
            "cifar10": datasets.CIFAR10, "svhn": datasets.SVHN}


DATASET_NAMES = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10 (gray)", "svhn": "SVHN (gray)"}


# Số ảnh tập train chính thức; 10.000 ảnh đầu của một hoán vị cố định (split-seed) là validation, còn lại train.
# mnist / fashion: 60.000 -> 50.000 / 10.000 (như cũ); cifar10: 50.000 -> 40.000 / 10.000; svhn: 73.257 -> 63.257 / 10.000.
TRAIN_POOL = {"mnist": 60_000, "fashion": 60_000, "cifar10": 50_000, "svhn": 73_257}
COLOR_DATASETS = ("cifar10", "svhn")


def split_indices(dataset: str, split_seed: int) -> tuple[list[int], list[int]]:
    """(validation, train) chỉ số trong tập train chính thức; mnist / fashion giống hệt bản cũ (randperm 60.000)."""
    order = torch.randperm(TRAIN_POOL[dataset], generator=torch.Generator().manual_seed(split_seed)).tolist()
    return order[:10_000], order[10_000:]


def image_transform(dataset: str, augment=None):
    """[Grayscale nếu ảnh màu] -> [augment] -> ToTensor. Ảnh ra (1, H, W) trong [0, 1]."""
    steps = [transforms.Grayscale(num_output_channels=1)] if dataset in COLOR_DATASETS else []
    if augment is not None:
        steps.append(augment)
    steps.append(transforms.ToTensor())
    return steps[0] if len(steps) == 1 else transforms.Compose(steps)


def load_dataset(dataset: str, root: str, train: bool, transform):
    """Tập train / test chính thức (tự tải). SVHN dùng split= thay cho train=."""
    if dataset == "svhn":
        return datasets.SVHN(root=root, split="train" if train else "test", download=True, transform=transform)
    return DATASETS[dataset](root=root, train=train, download=True, transform=transform)


AUG_INTERPOLATION = {
    "bilinear": transforms.InterpolationMode.BILINEAR,
    "nearest": transforms.InterpolationMode.NEAREST,
}


def make_loaders(args: argparse.Namespace, device: torch.device):
    # Chia cố định: 10.000 validation, phần còn lại của tập train chính thức là train (MNIST: 50.000 / 10.000)
    dataset = getattr(args, "dataset", "mnist")
    validation_indices, train_indices = split_indices(dataset, args.split_seed)
    limit = getattr(args, "limit_samples", 0) or 0
    if limit > 0:  # smoke test: chỉ dùng `limit` ảnh đầu của train và của validation
        train_indices, validation_indices = train_indices[:limit], validation_indices[:limit]
    train_samples = getattr(args, "train_samples", 0) or 0
    if train_samples > 0:  # ít dữ liệu: chỉ N ảnh train đầu (split cố định); validation giữ đủ
        train_indices = train_indices[:train_samples]

    has_aug = args.aug_degrees > 0 or args.aug_translate > 0
    augment = None
    if has_aug:
        augment = transforms.RandomAffine(
            degrees=args.aug_degrees,
            translate=(args.aug_translate, args.aug_translate),
            interpolation=AUG_INTERPOLATION[args.aug_interpolation],
            fill=0,
        )
    train_transform = image_transform(dataset, augment)
    validation_transform = image_transform(dataset)

    train_base = load_dataset(dataset, args.data_root, True, train_transform)
    validation_base = load_dataset(dataset, args.data_root, True, validation_transform)

    pin = device.type == "cuda"
    train_generator = torch.Generator().manual_seed(args.seed)

    train_subset = Subset(train_base, train_indices)
    epoch_samples = getattr(args, "epoch_samples", 0) or 0
    if epoch_samples > len(train_subset):
        # Tập train nhỏ: mỗi epoch rút epoch_samples ảnh (lặp nhiều hoán vị của tập nhỏ, aug khác nhau mỗi lần)
        # để số bước mỗi epoch không quá ít. Mặc định 0: như cũ (shuffle=True).
        sampler = RandomSampler(train_subset, replacement=False, num_samples=epoch_samples, generator=train_generator)
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.num_workers, pin_memory=pin)
    else:
        train_loader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=train_generator,
            num_workers=args.num_workers,
            pin_memory=pin,
        )
    validation_loader = DataLoader(
        Subset(validation_base, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    return train_loader, validation_loader
