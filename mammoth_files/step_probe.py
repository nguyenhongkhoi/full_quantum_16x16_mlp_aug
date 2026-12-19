"""Independent one-step ER trials from the same S1 Adam checkpoint."""
import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST
from torchvision.transforms.functional import rotate, to_tensor

from fashion_margins import gap, load_model, panel


def images(dataset, indices, angle):
    return torch.stack([to_tensor(rotate(dataset[int(i)][0], float(angle))) for i in indices])


def average_precision(scores, lost):
    if not lost.any():
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ranked = lost[order]
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    tp = np.cumsum(ranked)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (1 + ends)) / tp[-1])


def metrics(rows):
    values = np.concatenate(rows)
    y = values[:, 0].astype(bool)
    return [len(y), int(y.sum()), *(average_precision(s, y) for s in values[:, 1:].T)]


@torch.no_grad()
def interpolate(model, start, delta, scale):
    for param, original, change in zip(model.parameters(), start, delta):
        param.copy_(original + scale * change)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--epsilon", type=float, default=.05)
    parser.add_argument("--task", type=int, default=1, choices=range(1,20))
    parser.add_argument("--backbone", choices=["s1","cnn"], default="s1")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--threads",type=int,default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if args.backbone == "cnn":
        from margin_audit import cnn_model
        model = cnn_model(args.checkpoint)
        def cnn_forward(x):
            return model.head(model.core(F.interpolate(x,size=(16,16),mode="bilinear",align_corners=False)))
        model.forward = cnn_forward
    else:
        model = load_model(args.checkpoint,"s1")
    model.to(args.device)
    buffers = [(b,b.detach().clone()) for b in model.buffers() if b.is_floating_point() and args.backbone=="cnn"]
    counters = [(b,b.clone()) for b in model.buffers() if args.backbone=="cnn" and not b.is_floating_point()]
    start = [p.detach().clone() for p in model.parameters()]
    dataset = FashionMNIST(args.data, train=True, download=False)
    angles = np.random.RandomState(args.seed).uniform(0, 180, 20)
    ids = panel(dataset, args.seed, args.per_class)
    old = images(dataset, ids, angles[0]).to(args.device)
    labels = dataset.targets[ids].to(args.device)
    train_mask = torch.ones(len(dataset), dtype=torch.bool)
    train_mask[panel(dataset, args.seed, 600)] = False
    pool = torch.where(train_mask)[0]
    replay = state["buffer"]
    assert len(replay["examples"]) == 5120
    args.out.mkdir(parents=True, exist_ok=False)
    print(args, args.device, flush=True)

    @torch.no_grad()
    def predict():
        return torch.cat([model(x) for x in old.split(args.batch)])

    before = predict()
    correct = before.argmax(1) == labels
    probability = gap(before.softmax(1), labels)
    logits = gap(before, labels)
    print("BASE", int(correct.sum()), len(ids), "mean_margin", probability.mean().item())
    if args.per_class == 50 and args.task==1 and args.seed==0 and args.backbone=="s1":
        assert int(correct.sum()) == 403, "Unexpected validation panel or checkpoint"
    np.savez(args.out / "base.npz", ids=ids.numpy(), labels=labels.cpu().numpy(), logits=before.cpu().numpy())
    rows = []
    unique, switched = set(), set()
    n_switch = misses = false_alerts = ties = 0
    if args.reference:
        with np.load(args.reference / "base.npz") as ref:
            np.testing.assert_array_equal(ids.numpy(), ref["ids"])
            np.testing.assert_array_equal(labels.cpu().numpy(), ref["labels"])
            np.testing.assert_allclose(before.cpu().numpy(), ref["logits"], atol=1e-4)
    t0 = time.monotonic()
    with (args.out / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trials", "correct_exposures", "flips", "AP_probability_margin",
                         "AP_logit_margin", "AP_predicted_margin", "AP_risk_ratio",
                         "AP_predicted_probability_margin", "precision_at_zero", "recall_at_zero",
                         "AP_all", "switched_events", "unique_flips", "unique_switched",
                         "missed_all", "false_all", "after_top_ties", "seconds"])
        tp = alerts = 0
        for trial in range(1, args.trials + 1):
            with torch.no_grad():
                for param, original in zip(model.parameters(), start):
                    param.copy_(original)
                for buf, original in buffers+counters:
                    buf.copy_(original)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
            assert all(optimizer.state[p]["exp_avg"].shape == p.shape for p in model.parameters())
            current = pool[torch.randperm(len(pool), generator=rng)[:args.batch]]
            chosen = torch.randperm(len(replay["labels"]), generator=rng)[:args.batch]
            x = torch.cat([images(dataset, current, angles[args.task]), replay["examples"][chosen]]).to(args.device)
            y = torch.cat([dataset.targets[current], replay["labels"][chosen]]).long().to(args.device)
            optimizer.zero_grad(set_to_none=True)
            model.train()
            loss = F.cross_entropy(model(x), y)
            if args.backbone == "s1":
                loss = loss + model.aux_loss(balance_weight=.01)
            loss.backward()
            optimizer.step()
            delta = [p.detach() - base for p, base in zip(model.parameters(), start)]
            # Include the actual BatchNorm running-stat change in the CNN step.
            db = [b.detach()-old_b for b,old_b in buffers]
            def set_step(scale):
                interpolate(model,start,delta,scale)
                for (buf,old_b),change_b in zip(buffers,db):
                    buf.copy_(old_b+scale*change_b)
            model.eval()
            # Only evaluate local probes along the candidate step before scoring the full step.
            h = args.epsilon
            set_step(h)
            plus = predict()
            set_step(-h)
            minus = predict()
            rival = before.scatter(1, labels[:, None], -torch.inf).argmax(1)
            index = torch.arange(len(ids), device=labels.device)
            derivative = (plus - minus) / (2 * h)
            change = derivative[index, labels] - derivative[index, rival]
            forecast = logits + change
            q = gap(before + derivative, labels)
            assert torch.isfinite(q).all() and (q <= forecast + 1e-5).all()
            ratio = -change / logits.clamp_min(1e-8)
            prob_forecast = probability + (gap(plus.softmax(1), labels) - gap(minus.softmax(1), labels)) / (2 * h)
            set_step(1)
            after = predict()
            assert torch.isfinite(after).all() and torch.isfinite(forecast).all()
            flipped = after.argmax(1) != labels
            if args.reference and (args.reference / f"step_{trial}.npz").exists():
                with np.load(args.reference / f"step_{trial}.npz") as ref:
                    np.testing.assert_array_equal(current.numpy(), ref["train"])
                    np.testing.assert_array_equal(chosen.numpy(), ref["replay"])
                    print("REF_MAX_ERROR", trial, np.abs(after.cpu().numpy()-ref["after"]).max(),
                          "argmax_diff", (after.cpu().numpy().argmax(1) != ref["after"].argmax(1)).sum())
            lost = correct & flipped
            changed = lost & (rival != after.argmax(1))
            unique.update(ids[lost.cpu()].tolist())
            switched.update(ids[changed.cpu()].tolist())
            n_switch += int(changed.sum())
            misses += int((lost & (q > 0)).sum())
            false_alerts += int((correct & ~flipped & (q <= 0)).sum())
            ties += int((correct & ((after == after.amax(1, keepdim=True)).sum(1) > 1)).sum())
            alert = correct & (forecast <= 0)
            tp += int((alert & flipped).sum())
            alerts += int(alert.sum())
            row = torch.stack([flipped.float(), -probability, -logits, -forecast, ratio, -prob_forecast, -q], dim=1)
            rows.append(row[correct].cpu().numpy())
            np.savez(args.out / f"step_{trial}.npz", train=current.numpy(), replay=chosen.numpy(),
                     forecast=forecast.cpu().numpy(), ratio=ratio.cpu().numpy(), after=after.cpu().numpy(),
                     probability_forecast=prob_forecast.cpu().numpy(), derivative=derivative.cpu().numpy(),
                     rival=rival.cpu().numpy(), q=q.cpu().numpy())
            result = metrics(rows)
            output = [trial, *result[:-1], tp / alerts if alerts else None, tp / result[1] if result[1] else None,
                      result[-1], n_switch, len(unique), len(switched), misses, false_alerts, ties,
                      round(time.monotonic() - t0, 2)]
            print("TRIAL", output, flush=True)
            writer.writerow(output)
            f.flush()
    print("ALL_DONE")


if __name__ == "__main__":
    main()
