"""Compare transplanting each trained final block into every S1 tree on validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from qcnn import build_model
from qcnn.data import image_transform, load_dataset, split_indices
from qcnn.evaluation import collect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = source["config"]["args"]
    dataset = config.get("dataset", "mnist")
    orders = tuple(config["orders"])
    if (dataset, orders, config["split_seed"]) != ("mnist", ("row", "column", "morton"), 20260911):
        parser.error("expected the S1 MNIST checkpoint with the standard scan order and validation split")

    device = torch.device(args.device)
    indices, _ = split_indices(dataset, config["split_seed"])
    images = load_dataset(dataset, args.data_root, train=True, transform=image_transform(dataset))
    loader = DataLoader(Subset(images, indices), batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    baseline = build_model(config)
    baseline.load_state_dict(source["model_state_dict"])
    shared_config = {**config, "share_final": True}
    shared = build_model(shared_config)
    shared.load_state_dict(source["model_state_dict"])
    baseline_free = baseline.count_parameters()["total_free"]
    shared_free = shared.count_parameters()["total_free"]
    if (baseline_free, shared_free) != (9389, 8109):
        parser.error(f"expected the S1 baseline and shared S1 to have 9389 and 8109 FREE, got {baseline_free}, {shared_free}")

    def evaluate(model, name: str, total_free: int) -> dict:
        data = collect(model, loader, device)
        correct = int((data["outputs"].argmax(dim=1) == data["labels"]).sum())
        result = {"name": name, "total_free": total_free, "correct": correct,
                  "val_acc": correct / len(indices), "val_loss": data["losses"].mean().item()}
        print(json.dumps(result, allow_nan=False), flush=True)
        return result

    measurements = [evaluate(baseline.to(device), "original", baseline_free)]
    baseline.to("cpu")
    shared.to(device)
    for index, order in enumerate(orders):
        shared.cores[0].merge_stage.load_state_dict(baseline.cores[index].merge_stage.state_dict())
        measurements.append(evaluate(shared, order, shared_free))
    winner = max(measurements[1:], key=lambda row: (row["correct"], -row["val_loss"]))
    shared.to("cpu")
    shared.cores[0].merge_stage.load_state_dict(baseline.cores[orders.index(winner["name"])].merge_stage.state_dict())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": source.get("epoch"), "model_state_dict": shared.state_dict(),
                "config": {"args": shared_config}}, args.out_dir / "selected_transfer.pt")
    report = {"checkpoint": str(args.checkpoint.resolve()), "source_epoch": source.get("epoch"),
              "validation_size": len(indices), "winner": winner["name"], "measurements": measurements}
    (args.out_dir / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
