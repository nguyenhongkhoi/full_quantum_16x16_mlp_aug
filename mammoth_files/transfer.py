"""S1 Class-IL tasks 2..11. Keep the best validation checkpoint per task."""
import argparse
import json
import subprocess
import copy
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms as T

import tree_trace
from cifar100_s1 import buffer_after, UPSTREAM, MoEQCNN, TreeTrace, append


def data(a):
    gen = torch.Generator().manual_seed(20260911)
    order = torch.randperm(50000, generator=gen).numpy()
    rng = np.random.RandomState(a.seed)
    assert subprocess.check_output(['git','-C',str(a.wsc),'rev-parse','HEAD'], text=True).strip() == UPSTREAM
    config = json.loads((a.wsc / 'exps/wsc_memory/wsc_400.json').read_text())
    assert config['shuffle'] and config['init_cls'] == 10 and config['seed'][0] == 1993
    classes = np.random.RandomState(config['seed'][0]).permutation(100)
    assert config['increment'] == 10 and config['dataset'] == 'cifar100'
    old = datasets.CIFAR10(a.old, train=True, download=False)
    new = datasets.CIFAR100(a.new, train=True, download=False)
    inverse = np.argsort(classes)
    new.targets = (10 + inverse[np.asarray(new.targets)]).tolist()
    labels = np.array(old.targets + new.targets)
    samples = ConcatDataset([old, new])
    valid = ConcatDataset([copy.copy(old), copy.copy(new)])
    augment = T.RandomAffine(5, translate=(.05, .05), interpolation=T.InterpolationMode.BILINEAR)
    for ds in samples.datasets:
        ds.transform = T.Compose([T.Grayscale(), augment, T.ToTensor()])
    for ds in valid.datasets:
        ds.transform = T.Compose([T.Grayscale(), T.ToTensor()])
    replay, val = [], []
    for c in range(10):
        v, t = order[:10000], order[10000:]
        val.extend(rng.choice(v[labels[v] == c], 10, replace=False))
        replay.extend(rng.choice(t[labels[t] == c], 40, replace=False))
    replay = np.array(replay)
    split = np.random.RandomState(1993)
    for task in range(2, 12):
        tree_trace.OUT = Path(f'logs/task_{task:02}')
        tree_trace.OUT.mkdir()
        seen = 10 * task
        fresh = []
        for c in range(seen-10, seen):
            idx = split.permutation(np.flatnonzero(labels == c))
            val.extend(idx[:10])
            fresh.extend(idx[10:30])
        pool = np.concatenate([fresh, replay])
        assert len(replay) == 400 and len(fresh) == 200 and len(np.unique(pool)) == 600
        assert not np.intersect1d(pool, val).size and max(labels[replay]) < seen-10
        assert np.ptp(np.bincount(labels[replay], minlength=seen-10)) <= 1
        assert np.all(np.bincount(labels[val]) == 10)
        append('classes.csv', 'label dataset original name',
               ((c, 'CIFAR10', c, old.classes[c]) if c < 10 else
                (c, 'CIFAR100', classes[c-10], new.classes[classes[c-10]]) for c in range(seen)))
        for role, ids in [('new', fresh), ('replay', replay), ('validation', val)]:
            append('split.csv', 'role dataset train_index label',
                   ((role, 'CIFAR10' if i < 50000 else 'CIFAR100', i % 50000, labels[i]) for i in ids))
        yield (task, DataLoader(Subset(samples, pool), a.batch_size, shuffle=True),
               DataLoader(Subset(valid, list(val)), a.batch_size))
        if task < 11:
            replay = buffer_after(labels, pool, seen, rng)


@torch.no_grad()
def validate(model, loader, epoch, task):
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.cuda()).cpu())
        targets.append(y)
    z, y = torch.cat(logits), torch.cat(targets)
    assert z.shape == (100*task, 10*task) and (y.bincount() == 10).all()
    loss = nn.functional.cross_entropy(z, y, reduction="none")
    hit = (z.argmax(1) == y).float()
    old = y < 10*(task-1)
    vals = [x.item() for x in (loss.mean(), loss[old].mean(), loss[~old].mean(),
                                hit.mean(), hit[old].mean(), hit[~old].mean(),
                                (z[old, :-10].argmax(1) == y[old]).float().mean())]
    assert np.isfinite(vals).all()
    append("validation.csv", "epoch ce old_ce new_ce acc old_acc new_acc old_masked_acc", [(epoch, *vals)])
    append("accuracy.csv", "epoch eval_task acc", ((epoch, j+1, hit[y//10 == j].mean().item()) for j in range(task)))
    print("[VAL]", task, epoch, vals)
    return vals[0]


def trend(trace, epoch):
    for tree in trace.model.orders:
        idx = [i for i, k in enumerate(trace.names) if k[0] == tree and k[-1] not in ("null", "mirror")]
        score = trace.warm_score[idx]
        ranked = np.argsort(-score, kind="stable")
        top = ranked[:162]
        share = score[top].sum() / max(score.sum(), 1e-40)
        keys = {k[:-1]: i for i, k in enumerate(trace.names)}
        held = np.stack(trace.contrib[10:])
        c = held[:, idx].copy()
        for col, i in enumerate(idx):
            _, gate, tensor, u, v, kind = trace.names[i]
            if kind in ("real", "imag"):
                c[:, col] += held[:, keys[tree, gate, tensor, v, u]]
        pos = c.clip(min=0)
        frac = pos[:, top].sum() / max(pos.sum(), 1e-40)
        append("trend.csv", "epoch tree wsc_share10 positive_C_share top_net_C rest_net_C total_net_C",
               [(epoch, tree, share, frac, c[:, top].sum(), c[:, ranked[162:]].sum(), c.sum())])
        print(f"[TREND] epoch={epoch} tree={tree} WSC={share:.3%} positive_C={frac:.3%}")


def main():
    p = argparse.ArgumentParser()
    for key in ['old', 'new', 'checkpoint', 'wsc']:
        p.add_argument('--'+key, required=True, type=Path)
    for key, typ in [('seed', int), ('batch-size', int), ('lr', float), ('epochs', int)]:
        p.add_argument('--'+key, type=typ, required=True)
    a = p.parse_args()
    print(a.seed, a.batch_size, a.lr, a.epochs)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    Path('logs').mkdir()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    cfg = ck['config']['args']
    assert (cfg['dataset'], cfg['split_seed'], ck['epoch']) == ('cifar10', 20260911, 48)
    print("[TASK1]", ck['epoch'], ck['val_acc'], ck['val_loss'])
    model = MoEQCNN(num_classes=10, front="qconv4x3", orders=("row", "column", "morton"),
                    expert_head="samebasis", side_level=32, router="quantum", mix="logits", dropout=0.)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    assert a.epochs == 20 and a.batch_size == 32
    os.environ['S1_CONTRIB'] = '1'
    for task, train, valid in data(a):
        print('[START]', task, 'fresh=200 replay=400')
        assert len(train) == 19
        with torch.no_grad():
            for head in model.projections:
                old = head.linear
                n = 10*(task-1)
                assert old.weight.shape == (n, 204)
                head.linear = nn.Linear(204, n+10).to(old.weight.device)
                head.linear.weight[:n].copy_(old.weight)
                head.linear.bias[:n].copy_(old.bias)
        model.cuda()
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        trace = TreeTrace(model)
        validate(model, valid, 0, task)
        best, best_epoch = float('inf'), 0
        path = tree_trace.OUT / 'best.pt'
        for epoch in range(1, a.epochs+1):
            model.train()
            trace.start(epoch)
            for step, (x, y) in enumerate(train, 1):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x.cuda()), y.cuda()) + model.aux_loss(balance_weight=.01)
                loss.backward()
                trace.capture_gradient()
                opt.step()
                trace.record(opt, step)
                append('loss.csv', 'epoch step n new loss',
                       [(epoch, step, len(y), int((y >= n).sum()), loss.item())])
            trace.finish(opt, step)
            trend(trace, epoch)
            ce = validate(model, valid, epoch, task)
            if ce < best:
                best, best_epoch = ce, epoch
                torch.save(dict(task=task, epoch=epoch, model=model.state_dict(), ce=ce), path)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
        print('[SELECTED]', task, best_epoch, best)
        append('selection.csv', 'task epoch ce', [(task, best_epoch, best)])
    print('ALL_DONE')


if __name__ == '__main__':
    main()
