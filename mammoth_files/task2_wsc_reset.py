"""Step 1 of the WSC plan on S1, rotated Fashion-MNIST task 2, seed 0.

Arms
  A   no reset (main control of this script).
  B   WSC reset at the end of epoch 16: per tree, keep the top 20% of the 800 generator coordinates by the
      code score EMA|g| * EMA g^2 (s1_1500.py, upstream models/wsc.py), blend the other 80% with the
      task-start weights: theta = alpha * theta + (1 - alpha) * theta_prev, alpha = 0.5.
  E   same blend, but the kept 20% is a random group of the same size per tree (same draws as task2_top20.py).
  N0  no replay: the 500 new images only, from epoch 0, same optimizer and LR schedule.

A, B and E branch from one epoch-16 state (model and SGD momentum). After the branch the torch seed is set
per epoch, so every arm sees the same batch order and augmentation; training.csv records a checksum of both.
Epochs 1-16 repeat run_task of s1_1500.py, so the epoch-16 state can be compared with the source run.

H = (A + A^dagger)/2 for every gate, so an off-diagonal coordinate of H depends on two raw entries:
Re H_ij = (raw_real_ij + raw_real_ji)/2, Im H_ij = (raw_imag_ij - raw_imag_ji)/2. Both entries are kept or
blended together. Momentum buffers are left as they are (upstream does the same).

"SWA, LR schedule kept": the uniform average of the weights saved every 5 epochs after the reset (epochs
20, 25, ..., 70), computed offline from the same run. Upstream WSC also switches to SWALR at the reset; that
is a different configuration and is not run here.

Outputs (working directory): groups.csv, overlap.csv, bigval_ids.csv, checks.csv, budget.csv, summary.csv,
paired.csv, warm/ and arms/<arm>/ with training.csv, points.csv, preds.npz (logits per image),
snapshots.pt, done.json. --selftest runs the reset checks on a perturbed model without data or training.
"""
import argparse
import copy
import csv
import json
import shutil
import zlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from s1_1500 import PROBE, VAL, MoEQCNN, Trained, backward, fashion_plan, flat, tensors
from tree_trace import coordinates

TASK = 2
SPLIT_SEED = 20260911
ELIGIBLE = ('diag', 'real', 'imag')
TOL = 1e-6
POINT_FIELDS = ('arm', 'point', 'set', 'n_old', 'n_new', 'correct', 'correct_old', 'correct_new',
                'acc', 'old_acc', 'new_acc', 'ce', 'ce_old', 'ce_new')
TRAIN_FIELDS = ('arm', 'epoch', 'lr', 'steps', 'samples', 'new_seen', 'train_ce', 'train_acc',
                'val_ce', 'val_acc', 'old_acc', 'new_acc', 'ce_old', 'ce_new', 'correct_old', 'correct_new',
                'order_crc', 'aug_sum', 'seconds')
CHECK_FIELDS = ('stage', 'check', 'value', 'limit', 'ok')


# ---------------------------------------------------------------- small helpers
def csv_rows(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


class Table:
    """CSV written row by row, flushed each time, echoed to the log."""

    def __init__(self, path, fields, echo=True):
        self.path, self.fields, self.echo = Path(path), fields, echo
        new = not self.path.exists()
        self.handle = self.path.open('a', newline='')
        self.writer = csv.writer(self.handle)
        if new:
            self.writer.writerow(fields)

    def add(self, *row):
        assert len(row) == len(self.fields), (self.path, row)
        self.writer.writerow(row)
        self.handle.flush()
        if self.echo:
            print(f'[{self.path.stem.upper()}]', *row, flush=True)


def build_model():
    return MoEQCNN(num_classes=10, front='qconv4x3', orders=('row', 'column', 'morton'), expert_head='samebasis',
                   side_level=32, router='quantum', mix='logits', dropout=0.)


def lr_at(base, epoch):
    """MultiStepLR(milestones 30, 50, gamma 0.1) of s1_1500.py, as the LR used during `epoch` (1-based)."""
    return base * .1 ** (int(epoch > 30) + int(epoch > 50))


def set_lr(opt, value):
    for group in opt.param_groups:
        group['lr'] = value


@torch.no_grad()
def replace_core(params, values):
    for parameter, value in zip(params, values.split([p.numel() for p in params])):
        parameter.copy_(value.view_as(parameter))


class Indexed(Dataset):
    """Adds the pool position to each sample. No randomness, so batches match the plain dataset."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, y, i


class Moments:
    """EMA|g|, EMA g and EMA g^2 of the core gradients, bias corrected like s1_1500.py."""

    def __init__(self, params, state=None):
        self.params = params
        zero = torch.zeros_like(flat(params))
        self.m, self.ms, self.v, self.t = zero.clone(), zero.clone(), zero.clone(), 0
        if state is not None:
            self.m, self.ms, self.v, self.t = state['m'], state['ms'], state['v'], int(state['t'])

    def update(self):
        g = flat(self.params, True)
        self.m.mul_(.9).add_(g.abs(), alpha=.1)
        self.ms.mul_(.9).add_(g, alpha=.1)
        self.v.mul_(.999).addcmul_(g, g, value=.001)
        self.t += 1

    def scores(self):
        m_hat = 1 - .9 ** self.t
        v_hat = self.v / (1 - .999 ** self.t)
        code = self.m / m_hat * v_hat   # EMA|g| * EMA g^2, as in the code
        paper = (self.ms / m_hat).abs() * v_hat   # |EMA g| * EMA g^2, eq. (4) of the paper
        return code.double().cpu().numpy(), paper.double().cpu().numpy()

    def state(self):
        return dict(m=self.m, ms=self.ms, v=self.v, t=self.t)


# ---------------------------------------------------------------- coordinates, groups, blend
def coordinate_table(model):
    """Keys of tree_trace.coordinates, the mirror raw entry of each off-diagonal key, and gate offsets."""
    keys = list(coordinates(model))
    params = list(model.cores.parameters())
    assert len(keys) == sum(p.numel() for p in params)
    index = {key[:-1]: i for i, key in enumerate(keys)}
    mirror = np.full(len(keys), -1)
    for i, (tree, gate, tensor, row, col, kind) in enumerate(keys):
        if kind in ('real', 'imag', 'mirror'):
            mirror[i] = index[tree, gate, tensor, col, row]
    paired = mirror >= 0
    assert (mirror[mirror[paired]] == np.flatnonzero(paired)).all()
    gates, offset = {}, 0
    for order, core in zip(model.orders, model.cores):
        for name, parameter in core.named_parameters():
            gate, _, tensor = name.rpartition('.')
            if gate:
                gates.setdefault((order, gate), {})[tensor] = (offset, parameter.shape[0])
            offset += parameter.numel()
    assert all(set(v) == {'raw_real', 'raw_imag'} for v in gates.values())
    return keys, mirror, gates


def select(keys, mirror, orders, score, keep, seed):
    """Per tree: kept top group by score and a random group of the same size, pairs expanded.

    The random draws repeat task2_top20.py (default_rng(seed), one rng.choice per tree in tree order)."""
    rng = np.random.default_rng(seed)
    n = len(keys)
    eligible_all = np.zeros(n, bool)
    keep_top, keep_random = np.zeros(n, bool), np.zeros(n, bool)
    rank = np.zeros(n, int)
    for order in orders:
        eligible = [i for i, key in enumerate(keys) if key[0] == order and key[-1] in ELIGIBLE]
        assert len(eligible) == 800, (order, len(eligible))
        count = int(round(keep * len(eligible)))
        ranked = sorted(eligible, key=lambda i: -score[i])
        top = set(ranked[:count])
        chosen = set(rng.choice(eligible, count, replace=False).tolist())
        for r, i in enumerate(ranked, 1):
            rank[i] = r
        for i in eligible:
            pair = [i] if mirror[i] < 0 else [i, mirror[i]]
            eligible_all[pair] = True
            keep_top[pair] |= i in top
            keep_random[pair] |= i in chosen
    return eligible_all, keep_top, keep_random, rank


def blend_vector(cur, prev, mask, alpha):
    return torch.where(mask, alpha * cur + (1 - alpha) * prev, cur)


def hermitian(vector, gates):
    """H = (A + A^dagger)/2 of every gate, in complex128, from a flat core vector."""
    vector = vector.detach().double().cpu()
    out = {}
    for key, parts in gates.items():
        (offset_r, d), (offset_i, _) = parts['raw_real'], parts['raw_imag']
        a = torch.complex(vector[offset_r:offset_r + d * d].view(d, d), vector[offset_i:offset_i + d * d].view(d, d))
        out[key] = .5 * (a + a.conj().T)
    return out


def coordinate_values(h, keys, ids):
    """Value of H addressed by each eligible key: diag/real -> Re H_ij, imag -> Im H_ij."""
    out = np.empty(len(ids))
    for n, i in enumerate(ids):
        tree, gate, tensor, row, col, kind = keys[i]
        entry = h[tree, gate][row, col]
        out[n] = (entry.imag if kind == 'imag' else entry.real).item()
    return out


def reset_checks(stage, keys, mirror, gates, eligible, keep, cur, prev, after, alpha, checks):
    """Raw-entry and H-level checks of one reset. Returns True when every check passes."""
    reset = eligible & ~keep
    cur64, prev64, after64 = (t.detach().double().cpu().numpy() for t in (cur, prev, after))
    expected = alpha * cur64 + (1 - alpha) * prev64
    ok = True

    def add(name, value, limit, passed):
        nonlocal ok
        ok &= bool(passed)
        checks.add(stage, name, value, limit, int(bool(passed)))

    paired = mirror >= 0
    add('pairs_same_group', int((reset[paired] != reset[mirror[paired]]).sum()), 0,
        (reset[paired] == reset[mirror[paired]]).all())
    for order in dict.fromkeys(k[0] for k in keys):
        tree = np.array([k[0] == order for k in keys])
        coords = tree & eligible & np.array([k[-1] in ELIGIBLE for k in keys])
        add(f'kept_coordinates_{order}', int((coords & keep).sum()), 160, (coords & keep).sum() == 160)
        add(f'reset_coordinates_{order}', int((coords & ~keep).sum()), 640, (coords & ~keep).sum() == 640)
    kept_change = np.abs(after64[~reset] - cur64[~reset]).max()
    add('raw_unchanged_outside_reset_max_abs', kept_change, 0, kept_change == 0)
    formula = np.abs(after64[reset] - expected[reset]).max()
    add('raw_reset_vs_formula_max_abs', formula, TOL, formula <= TOL)
    movable = np.abs(cur64[reset] - prev64[reset]) > TOL   # a smaller gap can round back to the current value
    moved = after64[reset] != cur64[reset]
    add('raw_reset_entries_moved', int(moved.sum()), int(movable.sum()), moved.sum() > 0 and
        (moved | ~movable).all())

    ids = [i for i, k in enumerate(keys) if eligible[i] and k[-1] in ELIGIBLE]
    kept_ids = [i for i in ids if keep[i]]
    reset_ids = [i for i in ids if not keep[i]]
    h_cur, h_prev, h_after = (hermitian(v, gates) for v in (cur, prev, after))
    for label, part in (('kept', kept_ids), ('reset', reset_ids)):
        c, p, a = (coordinate_values(h, keys, part) for h in (h_cur, h_prev, h_after))
        if label == 'kept':
            value = np.abs(a - c).max()
            add('H_kept_vs_current_max_abs', value, TOL, value <= TOL)
        else:
            value = np.abs(a - (alpha * c + (1 - alpha) * p)).max()
            add('H_reset_vs_formula_max_abs', value, TOL, value <= TOL)
            moved_h = np.abs(a - c).max()
            add('H_reset_max_move', moved_h, 0, moved_h > 0)
    herm = max((h - h.conj().T).abs().max().item() for h in h_after.values())
    add('H_after_hermitian_max_abs', herm, TOL, herm <= TOL)

    # Information only: blending the upper raw entry alone, and the upstream boolean-index update.
    upper_only = reset & np.array([k[-1] in ELIGIBLE for k in keys])
    one_sided = blend_vector(cur, prev, torch.as_tensor(upper_only, device=cur.device), alpha)
    c, p, a = (coordinate_values(hermitian(v, gates), keys, reset_ids) for v in (cur, prev, one_sided))
    gap = np.abs(a - (alpha * c + (1 - alpha) * p)).max()
    checks.add(stage, 'info_upper_entry_only_H_vs_formula_max_abs', gap, TOL, -1)
    probe = cur.clone()
    mask = torch.as_tensor(reset, device=cur.device)
    probe[mask].mul_(alpha).add_(prev[mask], alpha=1 - alpha)   # upstream _pre_swa_trim pattern
    checks.add(stage, 'info_upstream_boolean_index_update_max_change', (probe - cur).abs().max().item(), 0, -1)
    return ok


def gradient_pair_checks(stage, keys, mirror, grad, checks):
    """Equal raw_real gradients, opposite raw_imag gradients for each pair, zero on raw_imag diagonals."""
    g = grad.detach().double().cpu().numpy()
    scale = np.abs(g).max()
    real = np.array([k[2] == 'raw_real' and k[-1] in ('real', 'mirror') for k in keys])
    imag = np.array([k[2] == 'raw_imag' and k[-1] in ('imag', 'mirror') for k in keys])
    null = np.array([k[-1] == 'null' for k in keys])
    ok = scale > 0
    checks.add(stage, 'grad_max_abs', scale, 0, int(scale > 0))
    for name, value in (('grad_real_pair_max_rel', np.abs(g[real] - g[mirror[real]]).max() / scale),
                        ('grad_imag_pair_max_rel', np.abs(g[imag] + g[mirror[imag]]).max() / scale),
                        ('grad_null_max_rel', np.abs(g[null]).max() / scale)):
        ok &= value <= TOL
        checks.add(stage, name, value, TOL, int(value <= TOL))
    return ok


def score_pair_check(stage, mirror, score, checks):
    paired = mirror >= 0
    value = (np.abs(score[paired] - score[mirror[paired]]) / max(score.max(), 1e-300)).max()
    checks.add(stage, 'score_pair_max_rel', value, TOL, int(value <= TOL))
    return value <= TOL


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def logits_of(model, x):
    model.eval()
    z = torch.cat([model(b) for b in x.split(200)]).float()
    assert torch.isfinite(z).all()
    return z


def metrics(z, y, old):
    ce = nn.functional.cross_entropy(z, y, reduction='none')
    hit = z.argmax(1) == y
    new = ~old
    mean = lambda t, m: t[m].float().mean().item()
    return dict(n_old=int(old.sum()), n_new=int(new.sum()), correct=int(hit.sum()), correct_old=int(hit[old].sum()),
                correct_new=int(hit[new].sum()), acc=hit.float().mean().item(), old_acc=mean(hit, old),
                new_acc=mean(hit, new), ce=ce.mean().item(), ce_old=mean(ce, old), ce_new=mean(ce, new))


def record_point(model, sets, arm, point, table, preds, names=('small', 'big')):
    out = {}
    for name in names:
        x, y, old = sets[name]
        z = logits_of(model, x)
        preds[f'{name}_{point}'] = z.cpu().numpy().astype(np.float32)
        out[name] = m = metrics(z, y, old)
        table.add(arm, point, name, *(m[k] for k in POINT_FIELDS[3:]))
    return out


def run_epoch(model, loader, opt, moments=None):
    clock = perf_counter()
    model.train()
    loss = hits = steps = samples = new_seen = 0
    crc, aug = 0, 0.
    for xb, yb, ib in loader:
        opt.zero_grad(set_to_none=True)
        batch_loss, batch_hits = backward(model, xb, yb)
        if moments is not None:
            moments.update()
        opt.step()
        loss, hits, steps, samples = loss + batch_loss, hits + batch_hits, steps + 1, samples + len(yb)
        new_seen += int((ib < 500).sum())
        crc = zlib.crc32(ib.numpy().astype(np.int64).tobytes(), crc)
        aug += float(xb.double().sum())
    return dict(train_ce=loss / samples, train_acc=hits / samples, steps=steps, samples=samples, new_seen=new_seen,
                order_crc=crc, aug_sum=f'{aug:.6f}', seconds=round(perf_counter() - clock, 1))


def train_row(table, arm, epoch, lr, stats, small):
    table.add(arm, epoch, lr, stats['steps'], stats['samples'], stats['new_seen'], stats['train_ce'],
              stats['train_acc'], small['ce'], small['acc'], small['old_acc'], small['new_acc'], small['ce_old'],
              small['ce_new'], small['correct_old'], small['correct_new'], stats['order_crc'], stats['aug_sum'],
              stats['seconds'])


def average_states(states, model):
    names = [k for k, _ in model.named_parameters()]
    out = copy.deepcopy(states[-1])
    for k in names:
        out[k] = torch.stack([s[k].double() for s in states]).mean(0).to(states[-1][k].dtype)
    return out


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------- data
def big_validation(a, labels, tasks, per_class):
    """Images of the Fashion validation split that no task uses for training, replay, probe or small validation.

    Repeats the held-out draw of fashion_plan so the whole held group (small validation and probe pools of all
    angles) is excluded. The same base images are used at angle 0 (old) and at the task-2 angle (new)."""
    n = 60000
    label = labels[:n]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    va = order[:10000]
    rng = np.random.RandomState(a.seed)
    held = np.stack([rng.choice(va[label[va] == c], VAL + PROBE, replace=False) for c in range(10)])
    task, pool, val, probe = tasks[0]
    assert np.array_equal(val[:10 * VAL] % n, held[:, :VAL].flatten()), 'held-out draw does not match fashion_plan'
    used = set(held.flatten().tolist())
    for _, p, v, q in tasks:
        used |= set((np.concatenate([p, v, q]) % n).tolist())
    pick = np.random.RandomState(SPLIT_SEED + 1000 + a.seed)
    base = []
    for c in range(10):
        free = np.array(sorted(set(va[label[va] == c].tolist()) - used))
        assert len(free) >= per_class, (c, len(free))
        base.append(pick.choice(free, per_class, replace=False))
    base = np.concatenate(base)
    assert not set(base.tolist()) & used
    ids = np.concatenate([base, base + (TASK - 1) * n])
    return ids, base


# ---------------------------------------------------------------- self test (no data, no training)
def selftest(a):
    torch.manual_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model().to(device)
    if a.checkpoint:
        state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
        model.load_state_dict(state, strict=True)
    params = list(model.cores.parameters())
    keys, mirror, gates = coordinate_table(model)
    checks = Table(Path('selftest_checks.csv'), CHECK_FIELDS)
    model.train()
    x, y = torch.rand(16, 1, 28, 28, device=device), torch.randint(0, 10, (16,), device=device)
    model.zero_grad(set_to_none=True)
    nn.functional.cross_entropy(model(x), y).backward()
    grad = flat(params, True)
    ok = gradient_pair_checks('selftest', keys, mirror, grad, checks)
    score = (grad.abs() ** 3).double().cpu().numpy()   # same pair structure as EMA|g| * EMA g^2
    ok &= score_pair_check('selftest', mirror, score, checks)
    eligible, keep_top, keep_random, _ = select(keys, mirror, model.orders, score, a.keep, a.seed)
    prev = flat(params)
    cur = prev + .05 * torch.randn_like(prev)
    for arm, keep in (('B', keep_top), ('E', keep_random)):
        mask = torch.as_tensor(eligible & ~keep, device=cur.device)
        after = blend_vector(cur, prev, mask, a.alpha)
        ok &= reset_checks(f'selftest_{arm}', keys, mirror, gates, eligible, keep, cur, prev, after, a.alpha, checks)
    print('SELFTEST_PASS' if ok else 'SELFTEST_FAIL', flush=True)
    raise SystemExit(0 if ok else 1)


# ---------------------------------------------------------------- summary
def summarize(arms, reset_epoch, epochs):
    for name in ('summary.csv', 'paired.csv'):
        Path(name).unlink(missing_ok=True)
    pre_point, post_point, end_point = f'e{reset_epoch:02}', f'e{reset_epoch:02}post', f'e{epochs:02}'
    rows = []
    for path in [Path('warm/points.csv')] + [Path('arms') / arm / 'points.csv' for arm in arms]:
        if path.exists():
            rows += csv_rows(path)
    table = {(r['arm'], r['point'], r['set']): r for r in rows}
    out = Table(Path('summary.csv'), ('arm', 'set', 'stage', 'acc', 'old_acc', 'new_acc', 'correct', 'correct_old',
                                      'correct_new', 'n_old', 'n_new', 'ce', 'ce_old', 'ce_new'), echo=False)
    stages = ((pre_point, f'before reset (epoch {reset_epoch})'), (post_point, 'right after reset'),
              (end_point, f'epoch {epochs}'), ('swa', 'SWA, LR schedule kept'))
    for arm in arms:
        for name in ('small', 'big'):
            for point, label in stages:
                source = 'warm' if point == pre_point and arm != 'N0' else arm
                r = table.get((source, point, name))
                if r is None:
                    continue
                out.add(arm, name, label, *(r[k] for k in ('acc', 'old_acc', 'new_acc', 'correct', 'correct_old',
                                                          'correct_new', 'n_old', 'n_new', 'ce', 'ce_old', 'ce_new')))
            post, end = table.get((arm, post_point, name)), table.get((arm, end_point, name))
            pre = table.get(('warm' if arm != 'N0' else arm, pre_point, name))
            for label, x, y in (('drop at reset (after - before)', post, pre),
                                (f'relearning (epoch {epochs} - after reset)', end, post)):
                if x is None or y is None:
                    continue
                out.add(arm, name, label, *(float(x[k]) - float(y[k]) for k in ('acc', 'old_acc', 'new_acc')),
                        *(int(x[k]) - int(y[k]) for k in ('correct', 'correct_old', 'correct_new')),
                        x['n_old'], x['n_new'], *(float(x[k]) - float(y[k]) for k in ('ce', 'ce_old', 'ce_new')))
    out.handle.close()

    rng = np.random.default_rng(0)
    paired = Table(Path('paired.csv'), ('set', 'point', 'arm', 'control', 'subset', 'n', 'diff', 'ci_low', 'ci_high',
                                        'only_arm_right', 'only_control_right'), echo=False)
    preds = {}
    for arm in arms:
        path = Path('arms') / arm / 'preds.npz'
        if path.exists():
            with np.load(path) as z:
                preds[arm] = {k: z[k] for k in z.files}
    with np.load('warm/preds.npz') as z:
        meta = {k: z[k] for k in z.files}
    for name in ('small', 'big'):
        y, old = meta[f'{name}_labels'], meta[f'{name}_old']
        for point in (post_point, end_point, 'swa'):
            for arm, control in (('B', 'A'), ('E', 'A'), ('B', 'E'), ('N0', 'A')):
                if arm not in preds or control not in preds or f'{name}_{point}' not in preds[arm]:
                    continue
                if f'{name}_{point}' not in preds[control]:
                    continue
                hit_a = preds[arm][f'{name}_{point}'].argmax(1) == y
                hit_c = preds[control][f'{name}_{point}'].argmax(1) == y
                for subset, mask in (('all', np.ones_like(old)), ('old', old), ('new', ~old)):
                    d = hit_a[mask].astype(float) - hit_c[mask].astype(float)
                    if subset == 'all':   # resample within each angle, keeping the group sizes
                        parts = (hit_a[old].astype(float) - hit_c[old], hit_a[~old].astype(float) - hit_c[~old])
                        draws = np.array([np.concatenate([p[rng.integers(0, len(p), len(p))] for p in parts]).mean()
                                          for _ in range(10000)])
                    else:
                        draws = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
                    low, high = np.percentile(draws, [2.5, 97.5])
                    paired.add(name, point, arm, control, subset, int(mask.sum()), d.mean(), low, high,
                               int((d > 0).sum()), int((d < 0).sum()))
    paired.handle.close()
    print('SUMMARY_DONE', flush=True)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--old', type=Path, help='folder that holds FashionMNIST/raw')
    p.add_argument('--checkpoint', type=Path, help='Fashion-MNIST S1 checkpoint (task 1)')
    p.add_argument('--source', type=Path, help='s1_1500.py Fashion run with logs/task_02 (trace.npz, epochs.csv)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--epochs', type=int, default=70)
    p.add_argument('--reset-epoch', type=int, default=16)
    p.add_argument('--alpha', type=float, default=.5)
    p.add_argument('--keep', type=float, default=.2)
    p.add_argument('--every', type=int, default=5, help='snapshot interval after the reset, for SWA')
    p.add_argument('--big-per-class', type=int, default=200, help='large validation: images per class per angle')
    p.add_argument('--arms', default='A,B,E,N0')
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--summary-only', action='store_true')
    a = p.parse_args()
    arms = a.arms.split(',')
    assert set(arms) <= {'A', 'B', 'E', 'N0'} and len(set(arms)) == len(arms)
    assert a.keep == .2 and 0 < a.alpha < 1 and 0 < a.reset_epoch < a.epochs and a.epochs % a.every == 0
    if a.selftest:
        selftest(a)
    if a.summary_only:
        summarize(arms, a.reset_epoch, a.epochs)
        return
    for key in ('old', 'checkpoint', 'source'):
        if getattr(a, key) is None:
            p.error(f'--{key} is required')

    R, E = a.reset_epoch, a.epochs
    logs = a.source / 'logs'
    source = logs / 'task_02'
    recorded = csv_rows(source / 'epochs.csv')
    assert [int(r['epoch']) for r in recorded] == list(range(71))
    assert abs(float(recorded[1]['lr']) - a.lr) < 1e-12, f"source run used lr {recorded[1]['lr']}"
    model = build_model().cuda()
    params = list(model.cores.parameters())
    n_core = sum(p.numel() for p in params)
    keys, mirror, gates = coordinate_table(model)
    columns = csv_rows(logs / 'columns.csv')
    assert [(r['tree'], r['gate'], r['tensor'], r['i'], r['j'], r['kind']) for r in columns[:len(keys)]] == \
        [tuple(map(str, k)) for k in keys]
    with np.load(source / 'trace.npz', allow_pickle=False) as z:
        start = torch.from_numpy(z['start'][:n_core].copy()).cuda()
        trace_value = z['value'][R - 1, :n_core].astype(np.float64)
        trace_score = z['score'][R - 1, :n_core].astype(np.float64)
        early = z['score'][:10, :n_core].astype(np.float64).mean(axis=0)

    image, labels, domains, tasks = fashion_plan(a)
    task, pool, val, probe = tasks[0]
    assert task == TASK
    original = [r for r in csv_rows(logs / 'split.csv') if r['task'] == str(TASK)]
    for role, ids in (('new', pool[:500]), ('replay', pool[500:]), ('validation', val), ('probe', probe)):
        entries = [(int(r['index']), int(r['group']), int(r['label'])) for r in original if r['role'] == role]
        assert entries == [(int(i), int(domains[i]), int(labels[i])) for i in ids], role
    big_ids, big_base = big_validation(a, labels, tasks, a.big_per_class)
    if not Path('bigval_ids.csv').exists():
        with Path('bigval_ids.csv').open('w', newline='') as handle:
            w = csv.writer(handle)
            w.writerow(('id', 'base_index', 'domain', 'label'))
            w.writerows((int(i), int(i) % 60000, int(domains[i]), int(labels[i])) for i in big_ids)
    sets = {}
    for name, ids in (('small', val), ('big', big_ids)):
        x, y = tensors(image, labels, ids)
        sets[name] = (x, y, torch.tensor(domains[ids], device=x.device) < TASK - 1)
    px, py = tensors(image, labels, probe)
    original_state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    model.load_state_dict(original_state)
    torch.testing.assert_close(flat(params), start, rtol=0, atol=0)   # theta_prev of the blend
    checks = Table(Path('checks.csv'), CHECK_FIELDS)
    budget = Table(Path('budget.csv'), ('arm', 'epochs', 'sgd_steps', 'samples_seen', 'new_exposures',
                                        'new_images', 'new_per_image', 'replay_exposures', 'replay_images',
                                        'replay_per_image', 'new_share_of_samples'))

    def fresh_optimizer():
        return torch.optim.SGD(model.parameters(), lr=a.lr, momentum=.9, weight_decay=2e-4)

    def new_loader(ids):
        return DataLoader(Indexed(Trained(image, labels, ids, True)), 128, shuffle=True)

    # ------------------------------------------------ warm-up, epochs 1..R, shared by A, B and E
    warm_dir = Path('warm')
    warm_file = warm_dir / 'warm.pt'
    if not warm_file.exists():
        shutil.rmtree(warm_dir, ignore_errors=True)
        warm_dir.mkdir()
        model.load_state_dict(original_state)
        torch.testing.assert_close(flat(params), start, rtol=0, atol=0)
        opt = fresh_optimizer()
        loader = new_loader(pool)
        points, train = Table(warm_dir / 'points.csv', POINT_FIELDS), Table(warm_dir / 'training.csv', TRAIN_FIELDS)
        preds = {f'{k}_labels': sets[k][1].cpu().numpy() for k in sets}
        preds.update({f'{k}_old': sets[k][2].cpu().numpy() for k in sets})
        preds.update(small_ids=val, big_ids=big_ids)
        torch.manual_seed(a.seed + TASK)   # as run_task in s1_1500.py
        np.random.seed(a.seed + TASK)
        first = record_point(model, sets, 'warm', 'e00', points, preds)['small']
        np.testing.assert_allclose([first[k] for k in ('ce', 'acc', 'old_acc', 'new_acc')],
                                   [float(recorded[0][k]) for k in ('val_ce', 'val_acc', 'old_acc', 'new_acc')],
                                   rtol=1e-5, atol=1e-5)
        moments = Moments(params)
        totals = dict(steps=0, samples=0, new_seen=0)
        for epoch in range(1, R + 1):
            set_lr(opt, lr_at(a.lr, epoch))
            model.train()
            opt.zero_grad(set_to_none=True)
            backward(model, px, py)   # the source run's probe pass, kept so batches match it
            stats = run_epoch(model, loader, opt, moments)
            for k in totals:
                totals[k] += stats[k]
            small = metrics(logits_of(model, sets['small'][0]), sets['small'][1], sets['small'][2])
            train_row(train, 'warm', epoch, lr_at(a.lr, epoch), stats, small)
        reached = record_point(model, sets, 'warm', f'e{R:02}', points, preds)['small']
        np.savez_compressed(warm_dir / 'preds.npz', **preds)
        value = flat(params).double().cpu().numpy()
        code, paper = moments.scores()
        diff = np.abs(value - trace_value).max()
        checks.add('warm', 'repro_core_values_vs_source_max_abs', diff, 1e-5, int(diff <= 1e-5))
        rel = (np.abs(code - trace_score) / np.maximum(np.abs(trace_score), 1e-30)).max()
        checks.add('warm', 'repro_score_vs_source_max_rel', rel, 1e-4, int(rel <= 1e-4))
        for k_ours, k_src in (('ce', 'val_ce'), ('acc', 'val_acc'), ('old_acc', 'old_acc'), ('new_acc', 'new_acc')):
            gap = abs(reached[k_ours] - float(recorded[R][k_src]))
            checks.add('warm', f'repro_small_{k_ours}_vs_source', gap, 1e-5, int(gap <= 1e-5))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), moments=moments.state(), epoch=R,
                        totals=totals), warm_file)
        print('[WARM] saved', warm_file, flush=True)
    warm = torch.load(warm_file, map_location='cuda', weights_only=True)
    moments = Moments(params, warm['moments'])
    code, paper = moments.scores()

    # ------------------------------------------------ groups and pre-launch checks on the real state
    eligible, keep_top, keep_random, rank = select(keys, mirror, model.orders, code, a.keep, a.seed)
    _, keep_paper, _, _ = select(keys, mirror, model.orders, paper, a.keep, a.seed)
    _, keep_early, _, _ = select(keys, mirror, model.orders, early, a.keep, a.seed)
    if not Path('groups.csv').exists():
        with Path('groups.csv').open('w', newline='') as handle:
            w = csv.writer(handle)
            w.writerow(('tree', 'id', 'gate', 'tensor', 'i', 'j', 'kind', 'rank_code', 'score_code', 'score_paper',
                        'score_early_1_10', 'keep_B', 'keep_E', 'keep_paper', 'keep_early'))
            for i, k in enumerate(keys):
                if k[-1] in ELIGIBLE:
                    w.writerow((k[0], i, *k[1:], rank[i], code[i], paper[i], early[i], int(keep_top[i]),
                                int(keep_random[i]), int(keep_paper[i]), int(keep_early[i])))
        with Path('overlap.csv').open('w', newline='') as handle:
            w = csv.writer(handle)
            w.writerow(('tree', 'kept_B', 'B_and_paper_score', 'B_and_early_1_10', 'B_and_E', 'paper_and_early'))
            for order in model.orders:
                c = np.array([k[0] == order and k[-1] in ELIGIBLE for k in keys])
                w.writerow((order, int((c & keep_top).sum()), int((c & keep_top & keep_paper).sum()),
                            int((c & keep_top & keep_early).sum()), int((c & keep_top & keep_random).sum()),
                            int((c & keep_paper & keep_early).sum())))
    model.load_state_dict(warm['model'])
    model.train()
    model.zero_grad(set_to_none=True)
    backward(model, px, py)
    ok = gradient_pair_checks('epoch16', keys, mirror, flat(params, True), checks)
    model.zero_grad(set_to_none=True)
    ok &= score_pair_check('epoch16', mirror, code, checks)
    cur = flat(params)
    for arm, keep in (('B', keep_top), ('E', keep_random)):
        if arm in arms:
            after = blend_vector(cur, start, torch.as_tensor(eligible & ~keep, device=cur.device), a.alpha)
            ok &= reset_checks(f'prelaunch_{arm}', keys, mirror, gates, eligible, keep, cur, start, after, a.alpha,
                               checks)
    if not ok:
        print('CHECKS_FAIL', flush=True)
        raise SystemExit(1)
    print('CHECKS_PASS', flush=True)

    # ------------------------------------------------ arms
    for arm in arms:
        out = Path('arms') / arm
        if (out / 'done.json').exists():
            print('[SKIP] finished arm', arm, flush=True)
            continue
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        points, train = Table(out / 'points.csv', POINT_FIELDS), Table(out / 'training.csv', TRAIN_FIELDS)
        preds, snapshots = {}, {}
        opt = fresh_optimizer()
        if arm == 'N0':
            model.load_state_dict(original_state)
            loader = new_loader(pool[:500])
            torch.manual_seed(a.seed + TASK)
            np.random.seed(a.seed + TASK)
            record_point(model, sets, arm, 'e00', points, preds)
            totals, first_epoch = dict(steps=0, samples=0, new_seen=0), 1
        else:
            model.load_state_dict(warm['model'])
            opt.load_state_dict(copy.deepcopy(warm['opt']))
            loader = new_loader(pool)
            totals, first_epoch = dict(warm['totals']), R + 1
            if arm != 'A':
                keep = keep_top if arm == 'B' else keep_random
                cur = flat(params)
                after = blend_vector(cur, start, torch.as_tensor(eligible & ~keep, device=cur.device), a.alpha)
                replace_core(params, after)
                done_ok = reset_checks(f'applied_{arm}', keys, mirror, gates, eligible, keep, cur, start,
                                       flat(params), a.alpha, checks)
                assert done_ok, f'reset of arm {arm} failed its checks'
            snapshots[R] = cpu_state(model)
            record_point(model, sets, arm, f'e{R:02}post', points, preds)
        for epoch in range(first_epoch, E + 1):
            if arm != 'N0':
                torch.manual_seed(a.seed * 1000 + 100 + epoch)   # same batches and augmentation in A, B, E
            lr = lr_at(a.lr, epoch)
            set_lr(opt, lr)
            stats = run_epoch(model, loader, opt)
            for k in totals:
                totals[k] += stats[k]
            small = metrics(logits_of(model, sets['small'][0]), sets['small'][1], sets['small'][2])
            train_row(train, arm, epoch, lr, stats, small)
            if arm == 'N0' and epoch == R:
                record_point(model, sets, arm, f'e{R:02}', points, preds)
            if epoch > R and epoch % a.every == 0:
                snapshots[epoch] = cpu_state(model)
                record_point(model, sets, arm, f'e{epoch:02}', points, preds)
        averaged = [e for e in sorted(snapshots) if e > R]
        model.load_state_dict(average_states([snapshots[e] for e in averaged], model))
        record_point(model, sets, arm, 'swa', points, preds)
        np.savez_compressed(out / 'preds.npz', **preds)
        torch.save(dict(snapshots=snapshots, swa_epochs=averaged), out / 'snapshots.pt')
        n_new, n_replay = 500, (0 if arm == 'N0' else len(pool) - 500)
        replay_seen = totals['samples'] - totals['new_seen']
        assert totals['new_seen'] == E * n_new and replay_seen == E * n_replay, totals
        budget.add(arm, E, totals['steps'], totals['samples'], totals['new_seen'], n_new, totals['new_seen'] / n_new,
                   replay_seen, n_replay, replay_seen / n_replay if n_replay else 0,
                   totals['new_seen'] / totals['samples'])
        (out / 'done.json').write_text(json.dumps(dict(arm=arm, totals=totals, swa_epochs=averaged)))
        print('[ARM_DONE]', arm, flush=True)

    same = [a_ for a_ in ('A', 'B', 'E') if (Path('arms') / a_ / 'training.csv').exists()]
    if len(same) > 1:
        orders = {arm: [(r['epoch'], r['order_crc'], r['aug_sum']) for r in csv_rows(Path('arms') / arm / 'training.csv')]
                  for arm in same}
        match = all(orders[arm] == orders[same[0]] for arm in same)
        checks.add('arms', 'same_batches_and_augmentation_' + '_'.join(same), int(match), 1, int(match))
        print('BATCH_ORDER_SAME' if match else 'BATCH_ORDER_DIFFERENT', flush=True)
    summarize(arms, R, E)
    print('ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
