"""Average a trained S1 router's softmax weights on unaugmented training images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from qcnn import build_model
from qcnn.data import image_transform, load_dataset, split_indices


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]["args"]
    model = build_model(config)
    if model.router is None or model.fusion is not None:
        parser.error("the checkpoint must have a trained router and a mixture of experts")
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(args.device)
    model.to(device).eval()

    dataset = config.get("dataset", "mnist")
    split_seed = config["split_seed"]
    _, train_indices = split_indices(dataset, split_seed)
    for key in ("limit_samples", "train_samples"):
        limit = config.get(key) or 0
        if limit > 0:
            train_indices = train_indices[:limit]
    train = load_dataset(dataset, args.data_root, train=True, transform=image_transform(dataset))
    loader = DataLoader(Subset(train, train_indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    gate_sum = torch.zeros(len(model.orders), dtype=torch.float64, device=device)
    count = 0
    for images, _ in loader:
        values, theta, phi, _, _ = model.encode(images.to(device, non_blocking=device.type == "cuda"))
        if model.router_source == "pixels":
            theta, phi = values, torch.zeros_like(values)
        gates = model.gates(theta, phi)
        gate_sum += gates.sum(dim=0, dtype=torch.float64)
        count += gates.shape[0]

    weights = (gate_sum / count).tolist()
    artifact = {"checkpoint": str(args.checkpoint.resolve()), "epoch": checkpoint.get("epoch"),
                "dataset": dataset, "split_seed": split_seed, "samples": count, "augmentation": False,
                "orders": model.orders, "weights": weights}
    result = json.dumps(artifact, indent=2, allow_nan=False)
    args.output.write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
