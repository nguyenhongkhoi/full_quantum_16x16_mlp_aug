"""Tải trước một bộ dữ liệu (train + test chính thức) vào --data-root, in số ảnh và cỡ ảnh sau tiền xử lý.

    python .\\download_data.py --dataset cifar10 --data-root .\\mnist_data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from qcnn.data import DATASETS, TRAIN_POOL, image_transform, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--data-root", default="./mnist_data")
    args = parser.parse_args()
    train = load_dataset(args.dataset, args.data_root, True, image_transform(args.dataset))
    test = load_dataset(args.dataset, args.data_root, False, image_transform(args.dataset))
    image, label = train[0]
    assert len(train) == TRAIN_POOL[args.dataset], (len(train), TRAIN_POOL[args.dataset])
    labels = sorted({int(test[i][1]) for i in range(0, len(test), max(1, len(test) // 500))})
    print(f"{args.dataset}: train {len(train)} test {len(test)}; image {tuple(image.shape)} "
          f"min {image.min():.3f} max {image.max():.3f}; label example {label}; test labels seen {labels}")
    assert image.shape[0] == 1 and labels == list(range(10)), "expected 1-channel images and labels 0..9"
    print("DOWNLOAD OK")


if __name__ == "__main__":
    main()
