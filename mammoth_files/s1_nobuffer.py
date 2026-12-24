"""Pretrained S1, then 20 rotated Fashion-MNIST tasks WITHOUT replay: 1500 new images per task, no old images.

Same recipe as s1_1500.py --dataset fashion (run s1_fashion_main): checkpoint, angles, augmentation, SGD momentum 0.9,
weight decay 2e-4, LR milestones 30/50, batch 128, fresh optimizer per task, continue from the last epoch.
Changed: 1500 new + 0 replay (was 500 + 1000), and early stopping: a task ends after `patience` epochs in a row in
which neither the validation loss reached a new minimum nor the validation accuracy a new maximum (max 70 epochs).

Early stopping looks only at the current angle: 1000 held-out training images (100 per class), never trained on.
After every task the same 1000 images are evaluated at every angle seen so far -> matrix.csv, a(i, j).
Saved per task: last.pt (end of task, the next task starts from it), best.pt (lowest validation loss), epochs.csv, trace.npz.
--model cnn: same protocol for the same-size classical CNN (SmallCNN 14-20, 9,378 parameters, own Fashion checkpoint);
its batch of 128 is not split into micro-batches because of BatchNorm.
--eval-seen: also evaluate every angle seen so far before training (epoch 0) and after every epoch -> seen.csv.
This only reads the model, so training is unchanged.
--only 2 9 --source RUN: train just these tasks, each from last.pt of the previous task in RUN (waits until it exists).
Run again in the same folder to resume at the first unfinished task.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms.functional import rotate

from qcnn.moe.model import MoEQCNN
from cnn_models import build_model as build_cnn
from s1_1500 import PROBE, VAL, Trained, backward, flat, tensors, validate
from tree_trace import coordinates

TASKS, NEW, STOP = 20, 150, 100  # new images per class and task; validation images per class


def plan(root, seed):
    """Sample index = domain * n + train index; domain 0 is upright (task 1, the checkpoint)."""
    ds = datasets.FashionMNIST(root, train=True, download=False)
    label = np.asarray(ds.targets)
    n = len(label)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(20260911)).numpy()
    va, tr = order[:10000], order[10000:]
    rng = np.random.RandomState(seed)
    angles = [0.] + np.random.RandomState(seed).uniform(0, 180, TASKS).tolist()
    # first draw as in s1_1500.fashion_plan, so `small` is the validation set of s1_fashion_main
    held = np.stack([rng.choice(va[label[va] == c], VAL + PROBE, replace=False) for c in range(10)])
    small = held[:, :VAL].flatten()
    rest = np.setdiff1d(va, held)
    stop = np.concatenate([rng.choice(rest[label[rest] == c], STOP, replace=False) for c in range(10)])
    draw = np.stack([rng.choice(tr[label[tr] == c], TASKS * NEW, replace=False) for c in range(10)])
    pools = [draw[:, NEW * d:NEW * (d + 1)].flatten() + (d + 1) * n for d in range(TASKS)]
    everything = np.concatenate(pools) % n
    assert len(np.unique(everything)) == TASKS * NEW * 10 and not np.intersect1d(everything, va).size
    assert all(len(p) == 1500 and (np.bincount(label[p % n]) == NEW).all() for p in pools)
    assert not np.intersect1d(stop, held).size and (np.bincount(label[stop]) == STOP).all()
    image = lambda i: rotate(ds[int(i) % n][0], angles[int(i) // n])
    return image, np.tile(label, TASKS + 1), n, angles, pools, stop, small


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    z = torch.cat([model(b) for b in x.split(200)])
    loss = nn.functional.cross_entropy(z, y).item()
    assert np.isfinite(loss)
    return loss, (z.argmax(1) == y).float().mean().item()


def step_cnn(model, x, y):
    """Whole batch at once (BatchNorm); same return values as s1_1500.backward."""
    x, y = x.cuda(), y.cuda()
    z = model(x)
    loss = nn.functional.cross_entropy(z, y)
    loss.backward()
    return loss.item() * len(y), (z.argmax(1) == y).sum().item()


def save(path, **state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def write(path, rows):
    with path.open('w', newline='') as f:
        csv.writer(f).writerows(rows)


def run_task(model, a, image, y, n, pool, stop, d):
    task = d + 1
    out = Path(f'logs/task_{task:02}')
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed + task)
    np.random.seed(a.seed + task)
    loader = DataLoader(Trained(image, y, pool, True), 128, shuffle=True)
    vx, vy = tensors(image, y, stop + d * n)
    seen = [tensors(image, y, stop + j * n) for j in range(d + 1)] if a.eval_seen else []
    look = lambda e: [[e, j + 1, *evaluate(model, *s)] for j, s in enumerate(seen)]
    ps = [p for k, p in model.named_parameters() if not k.startswith('projections')]
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=.9, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [30, 50], .1)
    x0 = flat(ps)
    m, v, t = torch.zeros_like(x0), torch.zeros_like(x0), 0
    log = {k: [] for k in ('value', 'path', 'rms_g', 'score', 'c_train')}
    loss, acc = evaluate(model, vx, vy)
    print(f'[START] task={task} val_ce={loss:.4f} val_acc={acc:.4f}', flush=True)
    rows = [['epoch', 'lr', 'train_ce', 'train_acc', 'val_ce', 'val_acc', 'stale', 'seconds'],
            [0, 0, '', '', loss, acc, 0, 0]]
    track = look(0)
    best_loss, best_acc, best_epoch, stale, reason = float('inf'), -1., 0, 0, 'max_epochs'
    for epoch in range(1, a.epochs + 1):
        clock = time.time()
        model.train()
        path, sq, ct = (torch.zeros_like(x0) for _ in range(3))
        total = hits = steps = 0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            dl, dh = (backward if a.model == 's1' else step_cnn)(model, xb, yb)
            total, hits, steps, t = total + dl, hits + dh, steps + 1, t + 1
            g, before = flat(ps, True), flat(ps)
            m.mul_(.9).add_(g.abs(), alpha=.1)  # importance score of models/wsc.py
            v.mul_(.999).addcmul_(g, g, value=.001)
            opt.step()
            delta = flat(ps) - before
            path += delta.abs()
            sq += g * g
            ct -= g * delta
        lr = opt.param_groups[0]['lr']
        sched.step()
        for k, q in dict(value=flat(ps), path=path, rms_g=(sq / steps).sqrt(), c_train=ct,
                         score=m / (1 - .9 ** t) * v / (1 - .999 ** t)).items():
            assert torch.isfinite(q).all()
            log[k].append(q.cpu().numpy())
        loss, acc = evaluate(model, vx, vy)
        stale = 0 if loss < best_loss or acc > best_acc else stale + 1
        best_acc = max(best_acc, acc)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            save(out / 'best.pt', task=task, epoch=epoch, model=model.state_dict(), val_ce=loss, val_acc=acc)
        rows.append([epoch, lr, total / len(pool), hits / len(pool), loss, acc, stale, time.time() - clock])
        write(out / 'epochs.csv', rows)
        if seen:
            track += look(epoch)
            write(out / 'seen.csv', [['epoch', 'angle_task', 'val_ce', 'val_acc'], *track])
        print(f'[EPOCH] task={task} {epoch}/{a.epochs} train_ce={total / len(pool):.4f} '
              f'train_acc={hits / len(pool):.4f} val_ce={loss:.4f} val_acc={acc:.4f} stale={stale} '
              f's={time.time() - clock:.1f}', flush=True)
        if stale >= a.patience:
            reason = 'early_stop'
            break
    np.savez_compressed(out / 'trace.npz', start=x0.cpu().numpy(), **{k: np.stack(q) for k, q in log.items()})
    after = [evaluate(model, *tensors(image, y, stop + j * n)) for j in range(d + 1)]
    write(out / 'after.csv', [['angle_task', 'val_ce', 'val_acc'], *([j + 1, *r] for j, r in enumerate(after))])
    save(out / 'last.pt', task=task, epoch=epoch, reason=reason, best_epoch=best_epoch, model=model.state_dict(),
         after=after)
    accs = [r[1] for r in after]
    print(f'[TASK] {task} stop={reason} epochs={epoch} best_epoch={best_epoch} new={accs[-1]:.4f} '
          f'old={np.mean(accs[:-1]):.4f} mean={np.mean(accs):.4f} '
          f'peak_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f}', flush=True)


def summary(base):
    rows = [['after_task', 'angle_task', 'val_ce', 'val_acc'], [1, 1, *base]]
    for f in sorted(Path('logs').glob('task_*/after.csv')):
        with f.open(newline='') as h:
            rows += [[int(f.parent.name[5:]), *r] for r in list(csv.reader(h))[1:]]
    write(Path('logs/matrix.csv'), rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=('s1', 'cnn'), default='s1')
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--epochs', type=int, default=70)
    p.add_argument('--patience', type=int, default=7)
    p.add_argument('--tasks', type=int, default=TASKS)
    p.add_argument('--eval-seen', action='store_true')
    p.add_argument('--only', type=int, nargs='+', default=[])
    p.add_argument('--source', type=Path)
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    cfg = ck['config']['args']
    assert (cfg['dataset'], cfg['split_seed']) == ('fashion', 20260911)
    print('[TASK1]', ck['epoch'], ck['val_acc'], ck['val_loss'])
    if a.model == 's1':
        assert ck['epoch'] == 68
        model = MoEQCNN(num_classes=10, front='qconv4x3', orders=('row', 'column', 'morton'), expert_head='samebasis',
                        side_level=32, router='quantum', mix='logits', dropout=0.)
    else:
        model = build_cnn(cfg)
        assert sum(p.numel() for p in model.parameters()) == 9378 and not cfg.get('dropout')
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.cuda()
    image, y, n, angles, pools, stop, small = plan(a.data, a.seed)
    print('[ANGLES]', [round(x, 2) for x in angles])
    Path('logs').mkdir(exist_ok=True)
    Path('logs/config.json').write_text(json.dumps({**vars(a), 'angles': angles, 'new': 1500, 'replay': 0},
                                                   default=str, indent=1))
    np.savez_compressed('logs/split.npz', pools=np.stack(pools), stop=stop)
    if a.model == 's1':
        write(Path('logs/columns.csv'), [['id', 'tree', 'gate', 'tensor', 'i', 'j', 'kind'],
                                         *([i, *c] for i, c in enumerate(coordinates(model)))])
    else:
        write(Path('logs/columns.csv'), [['tensor', 'size'], *([k, q.numel()] for k, q in model.named_parameters())])
    if a.model == 's1':
        # reproduces the "[VAL] 2 0" line of s1_fashion_main: 3.40623, 0.4625, 0.91, 0.015
        sx, sy = tensors(image, y, np.concatenate([small, small + n]))
        group = torch.arange(2).repeat_interleave(len(small)).cuda()
        print('[CHECK]', validate(model, sx, sy, group, 2)[0])
    base = evaluate(model, *tensors(image, y, stop))
    print('[BASE] task 1 on the 1000 images', base, flush=True)
    for d in [t - 1 for t in a.only] or range(1, a.tasks + 1):
        done = Path(f'logs/task_{d + 1:02}/last.pt')
        if done.exists():
            model.load_state_dict(torch.load(done, map_location='cpu', weights_only=True)['model'], strict=True)
            print('[RESUME] finished task', d + 1)
            continue
        if a.only and d > 1:
            prev = a.source / f'logs/task_{d:02}/last.pt'
            print('[WAIT]', prev, flush=True)
            while not prev.exists() or time.time() - prev.stat().st_mtime < 60:
                time.sleep(30)
            state = torch.load(prev, map_location='cpu', weights_only=True)
            assert state['task'] == d
            model.load_state_dict(state['model'], strict=True)
        elif a.only:
            model.load_state_dict(ck['model_state_dict'], strict=True)
        run_task(model, a, image, y, n, pools[d - 1], stop, d)
        summary(base)
    print('ALL_DONE')


if __name__ == '__main__':
    main()
