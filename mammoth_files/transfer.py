"""S1 task 2. TreeTrace windows are epochs of this single transfer task."""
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

from cifar100_s1 import UPSTREAM, MoEQCNN, TreeTrace, append


def data(a):
    gen = torch.Generator().manual_seed(20260911)
    order = torch.randperm(50000, generator=gen).numpy()
    rng = np.random.RandomState(a.seed)
    assert subprocess.check_output(['git','-C',str(a.wsc),'rev-parse','HEAD'], text=True).strip() == UPSTREAM
    config = json.loads((a.wsc / 'exps/wsc_memory/wsc_400.json').read_text())
    assert config['shuffle'] and config['init_cls'] == 10 and config['seed'][0] == 1993
    classes = np.random.RandomState(config['seed'][0]).permutation(100)[:10]
    train, valid = [], []
    augment = T.RandomAffine(5, translate=(.05, .05), interpolation=T.InterpolationMode.BILINEAR)
    for offset, dataset, root in [(0, datasets.CIFAR10, a.old), (10, datasets.CIFAR100, a.new)]:
        ds = dataset(root, train=True, download=False)
        y = np.array(ds.targets)
        tr, va = [], []
        split = np.random.RandomState(1993)
        for j, c in enumerate(classes if offset else range(10)):
            if offset:
                idx = split.permutation(np.flatnonzero(y == c))
                v, t = idx[:10], idx[10:30]
            else:
                v, t = order[:10000], order[10000:]
                v, t = rng.choice(v[y[v] == c], 10, replace=False), rng.choice(t[y[t] == c], 40, replace=False)
            assert not np.intersect1d(t, v).size
            append("classes.csv", "dataset original name label", [(dataset.__name__, c, ds.classes[c], offset+j)])
            for role, ids in [('validation', v), ('new' if offset else 'replay', t)]:
                append("split.csv", "dataset role index original label",
                       ((dataset.__name__, role, i, c, offset+j) for i in ids))
            tr.extend(t)
            va.extend(v)
            for i in [*t, *v]:
                ds.targets[i] = offset+j
        val = copy.copy(ds)
        ds.transform = T.Compose([T.Grayscale(), augment, T.ToTensor()])
        val.transform = T.Compose([T.Grayscale(), T.ToTensor()])
        train.append(Subset(ds, tr))
        valid.append(Subset(val, va))
    assert list(map(len, train)) == [400, 200] and list(map(len, valid)) == [100, 100]
    print("WSC classes", classes.tolist())
    return DataLoader(ConcatDataset(train), a.batch_size, shuffle=True), DataLoader(ConcatDataset(valid), a.batch_size)


@torch.no_grad()
def validate(model, loader, epoch):
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.cuda()).cpu())
        targets.append(y)
    z, y = torch.cat(logits), torch.cat(targets)
    assert z.shape == (200, 20) and (y.bincount() == 10).all()
    loss = nn.functional.cross_entropy(z, y, reduction="none")
    hit = (z.argmax(1) == y).float()
    old = y < 10
    vals = [x.item() for x in (loss.mean(), loss[old].mean(), loss[~old].mean(),
                                hit.mean(), hit[old].mean(), hit[~old].mean(),
                                (z[old, :10].argmax(1) == y[old]).float().mean())]
    append("validation.csv", "epoch ce old_ce new_ce acc old_acc new_acc old_masked_acc", [(epoch, *vals)])
    print("[VAL]", epoch, vals)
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
    for key, typ in [('seed', int), ('batch-size', int), ('lr', float), ('epochs', int), ('patience', int)]:
        p.add_argument('--'+key, type=typ, required=True)
    a = p.parse_args()
    print(a.seed, a.batch_size, a.lr, a.epochs, a.patience)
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
    with torch.no_grad():
        for head in model.projections:
            old = head.linear
            assert old.weight.shape == (10, 204)
            head.linear = nn.Linear(204, 20)
            head.linear.weight[:10].copy_(old.weight)
            head.linear.bias[:10].copy_(old.bias)
    train, valid = data(a)
    assert len(train) == 19
    model.cuda()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    os.environ['S1_CONTRIB'] = '1'
    trace = TreeTrace(model)
    best = validate(model, valid, 0)
    reference, stale = best, 0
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
            append('loss.csv', 'epoch step n new loss', [(epoch, step, len(y), int((y >= 10).sum()), loss.item())])
        trace.finish(opt, step)
        trend(trace, epoch)
        ce = validate(model, valid, epoch)
        if ce < best:
            best = ce
            torch.save(dict(epoch=epoch, model=model.state_dict(), ce=ce), 'logs/best.pt')
        if ce < reference - 1e-4:
            reference, stale = ce, 0
        else:
            stale += 1
        if stale >= a.patience:
            print('EARLY_STOP', epoch)
            break
    print('ALL_DONE')


if __name__ == '__main__':
    main()
