"""Evaluate a fixed balanced validation panel at recorded Fashion rotations."""
import argparse
import csv
import itertools
from pathlib import Path
import time

import numpy as np
import torch
from torchvision.datasets import FashionMNIST
from torchvision.transforms.functional import rotate, to_tensor

from qcnn.moe.model import MoEQCNN


def load_model(path, backbone):
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    kwargs = dict(expert_head="samebasis", router="quantum")
    if backbone == "fusion20":
        kwargs = dict(expert_head="tensor-fusion", router="none", head_activation="gelu",
                      share_gates=True, share_tree=True, head_rank=20, hidden=20)
    model = MoEQCNN(num_classes=10, front="qconv4x3", side_level=32, dropout=0.0,
                    orders=("row", "column", "morton"), **kwargs)
    prefix = "net.model."
    weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not weights:
        raise ValueError(f"Unexpected model keys: {list(state)[:3]}")
    model.load_state_dict(weights, strict=True)
    return model.eval()


def panel(dataset, seed, per_class):
    # Mammoth get_validation_indexes uses a freshly seeded permutation for each class.
    groups = []
    for label in range(10):
        ids = torch.where(dataset.targets == label)[0]
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
        assert per_class <= len(ids) // 10
        groups.append(ids[order[:per_class]])
    return torch.stack(groups, dim=1).flatten()


def gap(scores, labels):
    target = scores.gather(1, labels[:, None]).flatten()
    rivals = scores.scatter(1, labels[:, None], -torch.inf)
    return target - rivals.amax(1)


@torch.inference_mode()
def evaluate(model, dataset, ids, angle, batch_size):
    labels = dataset.targets[ids]
    sums = torch.zeros(3, 10, 256, 256, dtype=torch.complex64)
    logits = []
    states = []

    def capture(module, inputs):
        states.append(inputs[0].detach())

    hook = model.pauli.register_forward_pre_hook(capture)
    started = time.monotonic()
    try:
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            images = torch.stack([to_tensor(rotate(dataset[int(i)][0], angle)) for i in batch])
            logits.append(model(images))
            assert len(states) == 3
            for branch, rho in enumerate(states):
                sums[branch].index_add_(0, dataset.targets[batch], rho)
            states.clear()
            if start == 0 or (start + len(batch)) % 100 == 0:
                print(f"angle={angle:.6f} samples={start + len(batch)} seconds={time.monotonic()-started:.2f}")
    finally:
        hook.remove()
    means = sums / torch.bincount(labels)[None, :, None, None]
    trace = means.diagonal(dim1=-2, dim2=-1).sum(-1)
    torch.testing.assert_close(trace, torch.ones_like(trace), atol=1e-4, rtol=1e-4)
    scores = torch.cat(logits)
    assert torch.isfinite(scores).all()
    return scores, means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=["s1", "fusion20"], required=True)
    parser.add_argument("--tasks", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-class", type=int, choices=range(1, 601), default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = load_model(args.checkpoint, args.backbone)
    dataset = FashionMNIST(args.data, train=True, download=False)
    ids = panel(dataset, args.seed, args.per_class)
    labels = dataset.targets[ids]
    angles = np.random.RandomState(args.seed).uniform(0, 180, 20)
    args.out.mkdir(parents=True, exist_ok=False)
    print(args)
    with (args.out / "summary.csv").open("w", newline="") as summary, (
        args.out / "trace.csv"
    ).open("w", newline="") as distances:
        metrics = csv.writer(summary)
        pairs = csv.writer(distances)
        metrics.writerow(["task", "angle", "n", "accuracy", "mean", "q1", "median",
                          "normalized_logit_mean", "correct_margin_below_0.1"])
        pairs.writerow(["task", "branch", "class_a", "class_b", "trace_distance"])
        baseline = None
        for task in args.tasks:
            angle = float(angles[task - 1])
            scores, means = evaluate(model, dataset, ids, angle, args.batch_size)
            margin = gap(scores.softmax(1), labels)
            centered = scores - scores.mean(1, keepdim=True)
            normalized = gap(torch.nn.functional.normalize(centered), labels)
            correct = scores.argmax(1) == labels
            np.savez(args.out / f"task_{task}.npz", indices=ids.numpy(), labels=labels.numpy(),
                     logits=scores.numpy(), margin=margin.numpy(), normalized=normalized.numpy())
            row = [task, angle, len(ids), correct.float().mean().item(), margin.mean().item(),
                   margin.quantile(.25).item(), margin.quantile(.5).item(), normalized.mean().item(),
                   int((correct & (margin < .1)).sum())]
            metrics.writerow(row)
            summary.flush()
            print("SUMMARY", row)
            if baseline is None:
                baseline = (correct, margin)
            else:
                old_correct, old_margin = baseline
                print("PAIRED", args.tasks[0], task, "lost", int((old_correct & ~correct).sum()),
                      "gained", int((~old_correct & correct).sum()),
                      "both_correct_margin_down", int((old_correct & correct & (margin < old_margin)).sum()))
            for branch, rho in zip(model.orders, means):
                for a, b in itertools.combinations(range(10), 2):
                    distance = torch.linalg.eigvalsh(rho[a] - rho[b]).abs().sum() / 2
                    pairs.writerow([task, branch, a, b, distance.item()])
            distances.flush()
    print("ALL_DONE")


if __name__ == "__main__":
    main()
