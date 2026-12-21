"""Pretrained S1 (CIFAR-10) then ten CIFAR-100 tasks: 500 new + 1000 replay images, 70 epochs.

Recipe of later tasks in weight-space-consolidation 026c54e (models/wsc.py): SGD lr 0.1, momentum 0.9,
weight decay 2e-4, milestones 30/50, gamma 0.1, batch 128, crop + flip + brightness, last epoch kept.
Passive audit only: no resets, no weight averaging. The data plan never depends on training, so an
interrupted run restarts at the first unfinished task.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms as T

from qcnn.moe.model import MoEQCNN
from tree_trace import coordinates

NEW, REPLAY, VAL, PROBE = 50, 1000, 20, 10  # per class, total, per class, per class
MICRO = 64  # two micro-batches make one batch of 128


def plan(a):
    """Yield task, datasets indices. Label 0-9 is CIFAR-10, 10-109 the shuffled CIFAR-100 classes."""
    cfg = json.loads((a.wsc / 'exps/wsc_memory/wsc_400.json').read_text())
    assert (cfg['dataset'], cfg['shuffle'], cfg['init_cls'], cfg['increment'], cfg['seed'][0]) == (
        'cifar100', True, 10, 10, 1993)
    classes = np.random.RandomState(1993).permutation(100)
    old = datasets.CIFAR10(a.old, train=True, download=False)
    new = datasets.CIFAR100(a.new, train=True, download=False)
    new.targets = (10 + np.argsort(classes)[np.asarray(new.targets)]).tolist()
    y = np.array(old.targets + new.targets)
    raw = ConcatDataset([old, new])
    order = torch.randperm(50000, generator=torch.Generator().manual_seed(20260911)).numpy()
    rng, split = np.random.RandomState(a.seed), np.random.RandomState(1993)
    replay, val, probe = [], [], []
    for c in range(10):  # held-out images come from the checkpoint's own validation split
        v, t = order[:10000], order[10000:]
        ids = rng.choice(v[y[v] == c], VAL + PROBE, replace=False)
        val.extend(ids[:VAL])
        probe.extend(ids[VAL:])
        replay.extend(rng.choice(t[y[t] == c], REPLAY // 10, replace=False))
    replay = np.array(replay)
    tasks = []
    for task in range(2, 12):
        seen = 10 * task
        fresh = []
        for c in range(seen - 10, seen):
            ids = split.permutation(np.flatnonzero(y == c))
            val.extend(ids[:VAL])
            probe.extend(ids[VAL:VAL + PROBE])
            fresh.extend(ids[VAL + PROBE:VAL + PROBE + NEW])
        pool = np.concatenate([fresh, replay])
        assert len(np.unique(pool)) == 1500 and y[replay].max() < seen - 10
        assert not np.intersect1d(pool, val + probe).size and not np.intersect1d(val, probe).size
        assert (np.bincount(y[val]) == VAL).all() and len(np.bincount(y[val])) == seen
        tasks.append((task, pool, np.array(val), rng.choice(probe, MICRO, replace=False)))
        quota = np.full(seen, REPLAY // seen)
        quota[rng.permutation(seen)[:REPLAY % seen]] += 1
        replay = np.concatenate([rng.choice(pool[y[pool] == c], n, replace=False) for c, n in enumerate(quota)])
    return raw, y, tasks


def tensors(raw, y, ids):
    tf = T.Compose([T.Grayscale(), T.ToTensor()])
    return torch.stack([tf(raw[int(i)][0]) for i in ids]).cuda(), torch.tensor(y[ids]).cuda()


class Trained(torch.utils.data.Dataset):
    tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ColorJitter(brightness=63 / 255),
                    T.Grayscale(), T.ToTensor()])

    def __init__(self, raw, y, ids):
        self.images, self.y = [raw[int(i)][0] for i in ids], y[ids]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(self.images[i]), int(self.y[i])


def flat(ps, grad=False):
    return torch.cat([(p.grad if grad else p).detach().flatten() for p in ps]).clone()


def backward(model, x, y):
    """One batch in micro-batches; the model has no batch statistics except the router balance term."""
    total, hits = 0., 0
    for i in range(0, len(y), MICRO):
        xb, yb = x[i:i + MICRO].cuda(), y[i:i + MICRO].cuda()
        z = model(xb)
        loss = nn.functional.cross_entropy(z, yb) + model.aux_loss(balance_weight=.01)
        (loss * len(yb) / len(y)).backward()
        total += loss.item() * len(yb)
        hits += (z.argmax(1) == yb).sum().item()
    return total, hits


@torch.no_grad()
def validate(model, x, y, task):
    model.eval()
    z = torch.cat([model(b) for b in x.split(200)])
    ce = nn.functional.cross_entropy(z, y, reduction='none')
    hit, old = (z.argmax(1) == y).float(), y < 10 * (task - 1)
    by_task = [hit[y // 10 == j].mean().item() for j in range(task)]
    assert torch.isfinite(ce).all()
    return [v.item() for v in (ce.mean(), hit.mean(), hit[old].mean(), hit[~old].mean())], by_task


def run_task(model, a, raw, y, spec, epochs):
    task, pool, val, probe = spec
    out = Path(f'logs/task_{task:02}')
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + task)
    np.random.seed(a.seed + task)
    with torch.no_grad():
        for head in model.projections:
            old, n = head.linear, 10 * (task - 1)
            assert old.weight.shape == (n, 204)
            head.linear = nn.Linear(204, n + 10).to(old.weight.device)
            head.linear.weight[:n].copy_(old.weight)
            head.linear.bias[:n].copy_(old.bias)
    model.cuda()
    loader = DataLoader(Trained(raw, y, pool), 128, shuffle=True)
    vx, vy = tensors(raw, y, val)
    px, py = tensors(raw, y, probe)
    named = [(k, p) for k, p in model.named_parameters() if not k.startswith('projections')]
    ps = [p for _, p in named]
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=.9, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [30, 50], .1)
    x0 = flat(ps)
    m, v, t = torch.zeros_like(x0), torch.zeros_like(x0), 0
    log = {k: [] for k in ('value', 'path', 'rms_g', 'score', 'c_train', 'c_probe')}
    rows, start = [], validate(model, vx, vy, task)
    rows.append([0, 0, '', '', *start[0], *start[1]])
    print('[VAL]', task, 0, start[0], flush=True)
    for epoch in range(1, epochs + 1):
        clock = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        backward(model, px, py)  # held-out gradient at the start of the epoch, measurement only
        gp, begin = flat(ps, True), flat(ps)
        path, sq, ct = (torch.zeros_like(x0) for _ in range(3))
        loss = hits = steps = 0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            dl, dh = backward(model, xb, yb)
            loss, hits, steps, t = loss + dl, hits + dh, steps + 1, t + 1
            g, before = flat(ps, True), flat(ps)
            m.mul_(.9).add_(g.abs(), alpha=.1)  # importance score of models/wsc.py
            v.mul_(.999).addcmul_(g, g, value=.001)
            opt.step()
            d = flat(ps) - before
            path += d.abs()
            sq += g * g
            ct -= g * d
        lr = opt.param_groups[0]['lr']
        sched.step()
        now = flat(ps)
        for k, q in dict(value=now, path=path, rms_g=(sq / steps).sqrt(), c_train=ct, c_probe=-gp * (now - begin),
                         score=m / (1 - .9 ** t) * v / (1 - .999 ** t)).items():
            assert torch.isfinite(q).all()
            log[k].append(q.cpu().numpy())
        res, by_task = validate(model, vx, vy, task)
        rows.append([epoch, lr, loss / len(pool), hits / len(pool), *res, *by_task])
        with (out / 'epochs.csv').open('w', newline='') as f:
            csv.writer(f).writerows([['epoch', 'lr', 'train_ce', 'train_acc', 'val_ce', 'val_acc', 'old_acc',
                                      'new_acc', *(f'acc_task{j + 1}' for j in range(task))], *rows])
        print(f'[EPOCH] task={task} {epoch}/{epochs} train_ce={loss / len(pool):.4f} train_acc={hits / len(pool):.4f} '
              f'val_ce={res[0]:.4f} val_acc={res[1]:.4f} old={res[2]:.4f} new={res[3]:.4f} '
              f's={time.time() - clock:.1f}', flush=True)
    np.savez_compressed(out / 'trace.npz', start=x0.cpu().numpy(), **{k: np.stack(q) for k, q in log.items()})
    tmp = out / 'last.tmp'
    torch.save(dict(task=task, model=model.state_dict(), val=res), tmp)
    tmp.replace(out / 'last.pt')
    print(f'[TASK] {task} val_acc={res[1]:.4f} peak_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f}', flush=True)


def main():
    p = argparse.ArgumentParser()
    for key in ('old', 'new', 'checkpoint', 'wsc'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=.1)
    p.add_argument('--epochs', type=int, default=70)
    p.add_argument('--tasks', type=int, default=10)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    cfg = ck['config']['args']
    assert (cfg['dataset'], cfg['split_seed'], ck['epoch']) == ('cifar10', 20260911, 48)
    print('[TASK1]', ck['epoch'], ck['val_acc'], ck['val_loss'])
    model = MoEQCNN(num_classes=10, front='qconv4x3', orders=('row', 'column', 'morton'), expert_head='samebasis',
                    side_level=32, router='quantum', mix='logits', dropout=0.)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    raw, y, tasks = plan(a)
    Path('logs').mkdir(exist_ok=True)
    keys = []
    for k, q in model.named_parameters():
        if not k.startswith('projections') and not k.startswith('cores'):
            keys += [[k, '', '', '', '', '']] * q.numel()
    cores = [['cores', *c] for c in coordinates(model)]
    order = [k.split('.')[0] for k, _ in model.named_parameters() if not k.startswith('projections')]
    assert order == sorted(order, key=lambda k: k != 'cores')  # cores are stored first
    with open('logs/columns.csv', 'w', newline='') as f:
        csv.writer(f).writerows([['id', 'module', 'tree', 'gate', 'tensor', 'i', 'j', 'kind'],
                                 *([i, *row] for i, row in enumerate(cores + [[k[0], *[''] * 6][:7] for k in keys]))])
    with open('logs/split.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['task', 'role', 'index', 'label'])
        for task, pool, val, probe in tasks:
            for role, ids in (('new', pool[:500]), ('replay', pool[500:]), ('validation', val), ('probe', probe)):
                w.writerows((task, role, i, y[i]) for i in ids)
    for spec in tasks[:a.tasks]:
        done = Path(f'logs/task_{spec[0]:02}/last.pt')
        if done.exists():
            state = torch.load(done, map_location='cpu', weights_only=True)['model']
            for i, head in enumerate(model.projections):
                head.linear = nn.Linear(204, state[f'projections.{i}.linear.bias'].numel())
            model.load_state_dict(state, strict=True)
            print('[RESUME] finished task', spec[0])
            continue
        run_task(model, a, raw, y, spec, a.epochs)
    print('ALL_DONE')


if __name__ == '__main__':
    main()
