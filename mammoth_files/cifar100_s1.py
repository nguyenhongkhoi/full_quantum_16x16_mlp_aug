"""CIFAR-100 Class-IL: original WSC DataManager, small fixed-budget S1 replay."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qcnn.moe.model import MoEQCNN
from tree_trace import TreeTrace, append

UPSTREAM = "026c54e98773a2348b2cfb556b590f1bcbe54144"


def buffer_after(targets, pool, seen, rng):
    # Only examples still in memory or just trained are eligible.
    quota = np.full(seen, 400 // seen)
    quota[rng.permutation(seen)[:400 % seen]] += 1
    keep = np.concatenate([rng.choice(pool[targets[pool] == c], int(n), replace=False)
                           for c, n in enumerate(quota)])
    assert len(np.unique(keep)) == 400
    assert np.array_equal(np.bincount(targets[keep], minlength=seen), quota)
    return keep


def schedule(dm, seed):
    assert dm.nb_tasks == 10 and sorted(dm._class_order) == list(range(100))
    y = dm._train_targets
    assert np.all(np.bincount(y) == 500)
    rng = np.random.RandomState(seed)
    indices = np.stack([rng.permutation(np.flatnonzero(y == c)) for c in range(100)])
    val = indices[:, :10].copy()
    memory = np.empty(0, dtype=int)
    plan = []
    for t in range(dm.nb_tasks):
        assert dm.get_task_size(t) == 10
        end = dm.get_accumulate_tasksize(t)
        n = 60 if t == 0 else 20
        new = indices[end-10:end, 10:10+n].flatten()
        pool = np.concatenate([new, memory])
        assert len(pool) == len(np.unique(pool)) == 600
        assert np.all(y[memory] < end-10)
        assert not np.intersect1d(pool, val).size
        plan.append((end, new, memory, val[:end].flatten()))
        if end < 100:
            memory = buffer_after(y, pool, end, rng)
    assert len(np.unique(np.concatenate([p[1] for p in plan]))) == 2400
    return plan


def save_split(dm, plan):
    for t, (seen, new, replay, val) in enumerate(plan, 1):
        labels = dm._class_order[seen-10:seen]
        print(f"[PLAN] task={t} classes={labels} new={len(new)} replay={len(replay)} val={len(val)}")
        append("classes.csv", "task mapped original",
               ((t, c, dm._class_order[c]) for c in range(seen-10, seen)))
        for kind, ids in (("new", new), ("replay", replay), ("validation", val)):
            append("split.csv", "task role train_index mapped original",
                   ((t, i, dm._train_targets[i], dm._class_order[dm._train_targets[i]]) for i in ids))


def loaders(dm, task, batch, seed):
    seen, new, replay, val = task
    x, y = dm._train_data, dm._train_targets
    try:
        dm._train_data, dm._train_targets = x[new], y[new]
        old = (x[replay], y[replay]) if len(replay) else None
        train = dm.get_dataset(range(seen-10, seen), "train", "train", appendent=old)
        dm._train_data, dm._train_targets = x[val], y[val]
        valid = dm.get_dataset(range(seen), "train", "test")
    finally:
        dm._train_data, dm._train_targets = x, y
    assert len(train) == 600 and len(valid) == seen * 10
    assert np.array_equal(train.labels, y[np.concatenate([new, replay])])
    return (DataLoader(train, batch, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            DataLoader(valid, batch, shuffle=False))


@torch.no_grad()
def validate(model, loader, seen):
    model.eval()
    hits = torch.zeros(seen // 10, dtype=torch.long)
    for _, x, y in loader:
        pred = model(x.cuda())[:, :seen].argmax(1).cpu()
        hits += torch.bincount(y[pred == y] // 10, minlength=len(hits))
    return hits.numpy() / 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsc", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    assert args.batch_size == 32
    src = args.wsc.resolve()
    rev = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if rev != UPSTREAM:
        raise RuntimeError("WSC checkout mismatch")
    sys.path.insert(0, str(src))
    from utils.data_manager import DataManager
    if args.prepare:
        from torchvision.datasets import CIFAR100
        from torchvision.datasets.utils import check_integrity, extract_archive
        archive = Path("data") / CIFAR100.filename
        if not check_integrity(str(archive), CIFAR100.tgz_md5):
            print("[DATA] Download CIFAR-100")
            subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "--max-time", "1800",
                            "-o", str(archive), CIFAR100.url], check=True)
        if not check_integrity(str(archive), CIFAR100.tgz_md5):
            raise RuntimeError("Invalid CIFAR-100 archive")
        extract_archive(str(archive), "data")
    cfg = json.loads((src / "exps/wsc_memory/wsc_400.json").read_text())
    split_seed = cfg["seed"][0]
    assert (cfg["dataset"], cfg["shuffle"], cfg["init_cls"], cfg["increment"], split_seed) == (
        "cifar100", True, 10, 10, 1993)
    dm = DataManager(cfg["dataset"], cfg["shuffle"], split_seed, cfg["init_cls"], cfg["increment"])
    # Keep upstream augmentations and ToTensor, skip RGB normalization before S1.
    dm._common_trsf = []
    plan = schedule(dm, split_seed)
    if args.prepare:
        Path("logs").mkdir()
        save_split(dm, plan)
        for t, task in enumerate(plan, 1):
            train, val = loaders(dm, task, args.batch_size, args.seed + t)
            assert len(train) == 19 and len(val.dataset) == t * 100
        print("PREPARED")
        return

    if Path("logs/columns.csv").exists():
        raise RuntimeError("Refusing to mix two runs")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.environ["S1_CONTRIB"] = "10"
    model = MoEQCNN(num_classes=100, front="qconv4x3", orders=("row", "column", "morton"),
                    expert_head="samebasis", side_level=32, router="quantum", dropout=0.0).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    trace = TreeTrace(model)
    config = dict(wsc_commit=rev, split_seed=split_seed, seed=args.seed, lr=args.lr,
                  batch_size=args.batch_size, epochs=1, classes=dm._class_order, balance=0.01,
                  replay=400, new_first=600, new_later=200, validation_per_class=10)
    Path("logs/config.json").write_text(json.dumps(config, indent=2))
    scores = []
    for t, task in enumerate(plan, 1):
        seen = task[0]
        train, valid = loaders(dm, task, args.batch_size, args.seed + t)
        trace.start(t)
        model.train()
        print(f"[START] task={t} active={seen} new={len(task[1])} replay={len(task[2])}")
        count = 0
        for step, (_, x, y) in enumerate(train, 1):
            opt.zero_grad(set_to_none=True)
            logits = model(x.cuda())[:, :seen]
            loss = F.cross_entropy(logits, y.cuda()) + model.aux_loss(balance_weight=0.01)
            loss.backward()
            trace.capture_gradient()
            opt.step()
            trace.record(opt, step)
            count += len(y)
            append("loss.csv", "task step n loss", [(t, step, len(y), loss.item())])
            if step in (1, 10, 19):
                print(f"[STEP] task={t} step={step} loss={loss.item():.6f}")
        assert count == 600 and step == 19
        trace.finish(opt, step)
        acc = validate(model, valid, seen)
        scores.append(acc)
        append("validation.csv", "task eval_task accuracy", ((t, j+1, a) for j, a in enumerate(acc)))
        forgetting = np.mean([max(row[j] for row in scores[j:-1]) - acc[j]
                              for j in range(t-1)]) if t > 1 else None
        append("metrics.csv", "task seen accuracy new_acc forgetting",
               [(t, seen, acc.mean(), acc[-1], forgetting)])
        torch.save(dict(task=t, config=config, model=model.state_dict(), optimizer=opt.state_dict()),
                   f"logs/task_{t:02}.pt")
        print(f"[VAL] task={t} acc={acc.mean():.4f} forgetting={forgetting}")
    print("ALL_DONE")


if __name__ == "__main__":
    main()
