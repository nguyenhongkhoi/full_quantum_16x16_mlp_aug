"""Validate a frozen QCNN parameter split picked from task-2 WSC scores."""

import argparse
import copy
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from s1_1500 import MoEQCNN, Trained, backward, fashion_plan, flat, tensors, validate
from tree_trace import coordinates


def csv_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def output_row(path, header, row):
    new = not path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(header)
        writer.writerow(row)
    print(f'[{path.stem.upper()}]', *row, flush=True)


def build_groups(model, columns, score, seed):
    keys = list(coordinates(model))
    actual = [(r['tree'], r['gate'], r['tensor'], r['i'], r['j'], r['kind'])
              for r in columns[:len(keys)]]
    assert actual == [tuple(map(str, key)) for key in keys]
    assert [int(r['id']) for r in columns[:len(keys)]] == list(range(len(keys)))
    indexed = {key[:-1]: i for i, key in enumerate(keys)}
    groups = {name: np.zeros(len(keys), dtype=bool) for name in ('all', 'top20', 'bottom80', 'random20')}
    rng = np.random.default_rng(seed)
    for order in model.orders:
        eligible = [i for i, key in enumerate(keys)
                    if key[0] == order and key[-1] in ('diag', 'real', 'imag')]
        assert len(eligible) == 800
        ranked = sorted(eligible, key=lambda i: -score[i])
        top = set(ranked[:160])
        random = set(rng.choice(eligible, 160, replace=False).tolist())
        for i in eligible:
            tree, gate, tensor, row, col, _ = keys[i]
            pair = [i] if row == col else [i, indexed[tree, gate, tensor, col, row]]
            groups['all'][pair] = True
            groups['top20' if i in top else 'bottom80'][pair] = True
            if i in random:
                groups['random20'][pair] = True
        for rank, i in enumerate(ranked, 1):
            output_row_quiet = (order, i, rank, *keys[i][1:], float(score[i]), int(i in random))
            yield output_row_quiet, None
    assert (groups['top20'] | groups['bottom80'] == groups['all']).all()
    assert not (groups['top20'] & groups['bottom80']).any()
    yield None, {name: torch.from_numpy(mask).cuda() for name, mask in groups.items()}


@torch.no_grad()
def replace_core(params, values):
    for parameter, value in zip(params, values.split([p.numel() for p in params])):
        parameter.copy_(value.view_as(parameter))


def freeze_core(params, allowed, opt):
    """Restore frozen raw slots after SGD and clear their momentum."""
    fixed = []
    offset = 0
    for parameter in params:
        count = parameter.numel()
        mask = ~allowed[offset:offset + count].reshape_as(parameter)
        offset += count
        fixed.append((parameter, mask, parameter.detach().clone()))

    @torch.no_grad()
    def restore():
        for parameter, mask, anchor in fixed:
            parameter.copy_(torch.where(mask, anchor, parameter))
            momentum = opt.state[parameter].get('momentum_buffer')
            if momentum is not None:
                momentum.masked_fill_(mask, 0)

    return restore


def train_epoch(model, loader, opt, restore=None):
    clock = perf_counter()
    model.train()
    loss = hits = 0
    for x, y in loader:
        opt.zero_grad(set_to_none=True)
        batch_loss, batch_hits = backward(model, x, y)
        opt.step()
        if restore is not None:
            restore()
        loss += batch_loss
        hits += batch_hits
    return loss / len(loader.dataset), hits / len(loader.dataset), round(perf_counter() - clock, 1)


def main():
    parser = argparse.ArgumentParser()
    for key in ('old', 'checkpoint', 'source'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=.01)
    args = parser.parse_args()
    if not 10 < args.epochs <= 70:
        parser.error('--epochs must be between 11 and 70')
    logs = args.source / 'logs'
    columns = csv_rows(logs / 'columns.csv')
    source = logs / 'task_02'
    recorded = csv_rows(source / 'epochs.csv')
    assert [int(r['epoch']) for r in recorded] == list(range(71))
    model = MoEQCNN(num_classes=10, front='qconv4x3', orders=('row', 'column', 'morton'),
                    expert_head='samebasis', side_level=32, router='quantum', mix='logits', dropout=0.).cuda()
    params = list(model.cores.parameters())
    n = sum(p.numel() for p in params)
    with np.load(source / 'trace.npz', allow_pickle=False) as z:
        assert z['score'].shape == (70, len(columns)) and z['value'].shape == z['score'].shape
        assert np.isfinite(z['score'][:10]).all()
        score = z['score'][:10].astype(np.float64).mean(axis=0)
        before = torch.from_numpy(z['start'][:n].copy()).cuda()
        warm_reference = torch.from_numpy(z['value'][9, :n].copy()).cuda()
        after = torch.from_numpy(z['value'][-1, :n].copy()).cuda()
    with Path('groups.csv').open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('tree', 'id', 'rank', 'gate', 'tensor', 'i', 'j', 'kind', 'wsc_early', 'random20'))
        for row, masks in build_groups(model, columns, score, args.seed):
            if row is not None:
                writer.writerow(row)
    groups = masks

    image, labels, domains, tasks = fashion_plan(args)
    task, pool, val, probe = tasks[0]
    assert task == 2
    original = [r for r in csv_rows(logs / 'split.csv') if r['task'] == '2']
    for role, ids in (('new', pool[:500]), ('replay', pool[500:]), ('validation', val), ('probe', probe)):
        entries = [(int(r['index']), int(r['group']), int(r['label'])) for r in original if r['role'] == role]
        assert entries == [(int(i), int(domains[i]), int(labels[i])) for i in ids], role
    vx, vy = tensors(image, labels, val)
    group = torch.tensor(domains[val], device=vx.device)
    metrics = ('val_ce', 'val_acc', 'old_acc', 'new_acc')

    def evaluate():
        return validate(model, vx, vy, group, task)[0]

    model.load_state_dict(torch.load(source / 'last.pt', map_location='cpu', weights_only=True)['model'])
    torch.testing.assert_close(flat(params), after, rtol=0, atol=0)
    full = evaluate()
    np.testing.assert_allclose(full, [float(recorded[-1][key]) for key in metrics], rtol=1e-5, atol=1e-5)
    for name, values in (
        ('full_epoch70', after),
        ('retain_top20_update', torch.where(groups['bottom80'], before, after)),
        ('retain_bottom80_update', torch.where(groups['top20'], before, after)),
        ('retain_random20_update', torch.where(groups['all'] & ~groups['random20'], before, after)),
        ('restore_all_eligible', torch.where(groups['all'], before, after)),
        ('zero_bottom80_coefficients', after.masked_fill(groups['bottom80'], 0)),
    ):
        replace_core(params, values)
        output_row(Path('ablation.csv'), ('variant', *metrics), (name, *evaluate()))
    print('ABLATION_DONE', flush=True)

    original_state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    model.load_state_dict(original_state)
    torch.testing.assert_close(flat(params), before, rtol=0, atol=0)
    initial = evaluate()
    np.testing.assert_allclose(initial, [float(recorded[0][key]) for key in metrics], rtol=1e-5, atol=1e-5)
    dataset = Trained(image, labels, pool, True)
    loader = DataLoader(dataset, 128, shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, weight_decay=2e-4)
    header = ('variant', 'epoch', 'lr', 'train_ce', 'train_acc', *metrics, 'seconds')

    def record(name, epoch, train):
        loss, acc, seconds = train
        output_row(Path('training.csv'), header, (name, epoch, opt.param_groups[0]['lr'],
                                                   loss, acc, *evaluate(), seconds))

    torch.manual_seed(args.seed + task)
    np.random.seed(args.seed + task)
    px, py = tensors(image, labels, probe)
    record('warmup', 0, ('', '', ''))
    for epoch in range(1, 11):
        model.train()
        opt.zero_grad(set_to_none=True)
        backward(model, px, py)
        record('warmup', epoch, train_epoch(model, loader, opt))
    print('[WARMUP] max_abs_core_difference_vs_original',
          (flat(params) - warm_reference).abs().max().item(), flush=True)
    warm_model = copy.deepcopy(model.state_dict())
    warm_opt = copy.deepcopy(opt.state_dict())
    torch.save({'model': warm_model, 'optimizer': warm_opt, 'epoch': 10}, 'warmup_epoch10.pt')

    core_ids = {id(param) for param in params}
    for param in model.parameters():
        param.requires_grad_(id(param) in core_ids)
    for name in ('all', 'top20', 'random20', 'bottom80'):
        model.load_state_dict(warm_model)
        opt.load_state_dict(copy.deepcopy(warm_opt))
        restore = freeze_core(params, groups[name], opt)
        record(name, 10, ('', '', ''))
        for epoch in range(11, args.epochs + 1):
            torch.manual_seed(args.seed * 1000 + 100 + epoch)
            for settings in opt.param_groups:
                settings['lr'] = args.lr * .1 ** (int(epoch > 30) + int(epoch > 50))
            record(name, epoch, train_epoch(model, loader, opt, restore))
        end = flat(params)
        fixed = ~groups[name]
        anchor = torch.cat([warm_model[k].flatten() for k, _ in model.named_parameters() if k.startswith('cores.')])
        torch.testing.assert_close(end[fixed], anchor[fixed], rtol=0, atol=0)
        torch.save({'model': model.state_dict(), 'variant': name, 'epoch': args.epochs}, f'{name}.pt')
    print('ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
