"""Rotated Fashion-MNIST after full S1 pretraining. Domain-IL, fixed replay."""
import argparse
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FashionMNIST
from torchvision.transforms.functional import rotate, to_tensor

import tree_trace
from tree_trace import TreeTrace, append
from qcnn.moe.model import MoEQCNN
from transfer import trend


def data(a):
    ds = FashionMNIST(a.data, train=True, download=False)
    y = np.asarray(ds.targets)
    assert len(y) == 60000
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(20260911)).numpy()
    va, tr = order[:10000], order[10000:]
    rng = np.random.RandomState(a.seed)
    angles = [0.] + np.random.RandomState(a.seed).uniform(0, 180, 20).tolist()
    # Same held-out IDs at all rotations, disjoint from checkpoint training.
    val = np.stack([rng.choice(va[y[va] == c], 10, replace=False) for c in range(10)]).flatten()
    plan = np.stack([rng.choice(tr[y[tr] == c], 440, replace=False) for c in range(10)])
    assert len(np.unique(plan)) == 4400 and not np.intersect1d(plan, va).size
    memory = [plan[:, :40]]
    def images(ids, domain):
        return torch.stack([to_tensor(rotate(ds[int(i)][0], angles[domain])) for i in ids])
    held = [images(val, 0)]
    for domain in range(1, 21):
        task = domain + 1
        tree_trace.OUT = Path(f'logs/task_{task:02}')
        tree_trace.OUT.mkdir()
        fresh = plan[:, 40+20*(domain-1):40+20*domain]
        batches = memory + [fresh]
        ids = np.concatenate([b.flatten() for b in batches])
        assert len(ids) == len(np.unique(ids)) == 600
        assert np.all(np.bincount(y[ids]) == 60)
        append('split.csv', 'role source_task degrees train_index label',
               (('new' if j == domain else 'replay', j+1, angles[j], i, y[i])
                for j, b in enumerate(batches) for i in b.flatten()))
        append('validation_ids.csv', 'source_task degrees train_index label',
               ((j+1, angles[j], i, y[i]) for j in range(task) for i in val))
        x = torch.cat([images(b.flatten(), j) for j, b in enumerate(batches)])
        held.append(images(val, domain))
        train = TensorDataset(x, torch.tensor(y[ids]), torch.arange(600) >= 400)
        valid = TensorDataset(torch.cat(held), torch.tensor(y[val]).repeat(task))
        print('[ROTATION]', task, angles[domain])
        yield task, DataLoader(train, a.batch_size, shuffle=True), DataLoader(valid, a.batch_size)
        # 40 exemplars per class, distributed across all domains seen so far.
        memory = [b[:, :40//task + int(j < 40 % task)] for j,b in enumerate(batches)]
        assert sum(b.size for b in memory) == 400


@torch.no_grad()
def validate(model, loader, epoch, task):
    model.eval()
    z = torch.cat([model(x.cuda()).cpu() for x, _ in loader])
    y = loader.dataset.tensors[1]
    assert z.shape == (task * 100, 10)
    ce = nn.functional.cross_entropy(z, y, reduction='none').view(task, 100).mean(1)
    acc = (z.argmax(1) == y).float().view(task, 100).mean(1)
    assert torch.isfinite(ce).all()
    append('accuracy.csv', 'epoch eval_task acc ce',
           ((epoch, j+1, acc[j].item(), ce[j].item()) for j in range(task)))
    vals = [v.item() for v in (ce.mean(), ce[:-1].mean(), ce[-1], acc.mean(), acc[:-1].mean(), acc[-1], acc[0])]
    append('validation.csv', 'epoch ce old_ce new_ce acc old_acc new_acc original_acc', [(epoch, *vals)])
    print('[VAL]', task, epoch, vals)
    return vals[0]


def main():
    p = argparse.ArgumentParser()
    for key in ['data', 'checkpoint']:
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
    assert (cfg['dataset'], cfg['split_seed'], ck['epoch']) == ('fashion', 20260911, 68)
    assert cfg['epochs'] == 100 and not any(cfg[k] for k in ('limit_samples', 'train_samples', 'epoch_samples'))
    print("[TASK1]", ck['epoch'], ck['val_acc'], ck['val_loss'])
    model = MoEQCNN(num_classes=10, front="qconv4x3", orders=("row", "column", "morton"),
                    expert_head="samebasis", side_level=32, router="quantum", mix="logits", dropout=0.)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    assert a.epochs == 20 and a.batch_size == 32
    os.environ['S1_CONTRIB'] = '1'
    for task, train, valid in data(a):
        print('[START]', task, 'fresh=200 replay=400')
        assert len(train) == 19
        model.cuda()
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        trace = TreeTrace(model)
        validate(model, valid, 0, task)
        best, best_epoch = float('inf'), 0
        path = tree_trace.OUT / 'best.pt'
        for epoch in range(1, a.epochs+1):
            model.train()
            trace.start(epoch)
            for step, (x, y, is_new) in enumerate(train, 1):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x.cuda()), y.cuda()) + model.aux_loss(balance_weight=.01)
                loss.backward()
                trace.capture_gradient()
                opt.step()
                trace.record(opt, step)
                append('loss.csv', 'epoch step n new loss',
                       [(epoch, step, len(y), int(is_new.sum()), loss.item())])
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
