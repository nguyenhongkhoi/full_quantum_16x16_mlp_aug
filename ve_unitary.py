"""Ve thi nghiem tach vai tro cua unitary: python ve_unitary.py <D_unitary> <B_3000task>  -> PDF + PNG trong D_unitary."""
import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
D, B = sys.argv[1:3]
TEN = {'qnn': 'QNN như bài (3 seed)', 'free_proj': 'Cổng tự do, kéo về unitary', 'free_norm': 'Cổng tự do',
       'free_fro': 'Cổng tự do, khóa độ lớn trọng số', 'cnn': 'CNN 4.082 tham số'}
MAU = {'qnn': '#2a78d6', 'free_proj': '#1baf7a', 'free_norm': '#eb6834', 'free_fro': '#e87ba4', 'cnn': '#4a3aa7'}
KIEU = {'qnn': '-', 'free_proj': '--', 'free_norm': '-', 'free_fro': '-.', 'cnn': ':'}
W = 50


def doc(thu_muc, ten, cot, he=1.0):
    o = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(os.path.join(thu_muc, ten))):
        if r.get(cot, '') not in ('', 'nan'):
            o[r['model']][r['seed']][int(r['task'])] = he * float(r[cot])
    return {m: (np.array(sorted(next(iter(s.values())))), np.array([[v[t] for t in sorted(v)] for v in s.values()])) for m, s in o.items()}


def truot(y, w):
    c = np.cumsum(np.pad(y, ((0, 0), (1, 0))), 1)
    return (c[:, w:] - c[:, :-w]) / w


def duong(ax, m, t, y, w=1):
    y, t = truot(y, w), t[w - 1:]
    ax.fill_between(t, y.min(0), y.max(0), color=MAU[m], alpha=.13, lw=0)
    ax.plot(t, y.mean(0), color=MAU[m], ls=KIEU[m], lw=2, label=TEN[m])


def trang(ax, nhan=None):
    ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False); ax.set_xlabel('Task thứ mấy')
    if nhan:
        ax.set_ylabel(nhan)


def luu(fig, axs, ten, tua):
    h, l = max((a.get_legend_handles_labels() for a in axs), key=lambda p: len(p[0]))
    fig.suptitle(tua, fontsize=11)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9)
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(D, f'{ten}.{e}'), dpi=150)
    plt.close(fig)


u = {lr: os.path.join(D, f'uni_lr{lr}', 'uni') for lr in ('1e-3', '3e-4', '1e-4')}
c3 = os.path.join(D, 'cnn_lr1e-3', 'cnn')
acc = {**doc(os.path.join(B, 'qnn'), 'acc.csv', 'test_acc', 100), **doc(u['1e-3'], 'acc.csv', 'test_acc', 100), **doc(c3, 'acc.csv', 'test_acc', 100)}
phu = 'Split CIFAR-100, 2 lớp mỗi task, 5 seed; dải mờ = seed thấp nhất đến cao nhất'
for ten, het in (('1_accuracy_task_moi', 3000), ('1b_accuracy_600_task_dau', 600)):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m in TEN:
        t, y = acc[m]
        duong(ax, m, t[:het], y[:, :het], W)
    trang(ax, f'Accuracy task vừa học (%), TB trượt {W} task'); ax.set_ylim(45, 77)
    luu(fig, [ax], ten, f'Accuracy task mới, learning rate 0,001\n{phu}')

fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
for ax, (lr, p) in zip(axs, u.items()):
    a = doc(p, 'acc.csv', 'test_acc', 100)
    for m in ('free_proj', 'free_norm'):
        duong(ax, m, *a[m], 150)
    ax.set_title(f'Learning rate {lr}', fontsize=10); trang(ax); ax.set_ylim(45, 77)
axs[0].set_ylabel('Accuracy task vừa học (%), TB trượt 150 task')
luu(fig, axs, '2_accuracy_theo_learning_rate', f'Có và không có ràng buộc unitary, cùng số tham số\n{phu}')

fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
for ax, (lr, p) in zip(axs, u.items()):
    f = doc(p, 'diag.csv', 'fid_out')
    for m in ('free_proj', 'free_norm', 'free_fro'):
        if m in f:
            t, y = f[m]
            y = np.log10(np.clip(1 - y, 1e-7, None))
            duong(ax, m, t, y, 5)
    ax.set_title(f'Learning rate {lr}', fontsize=10); trang(ax)
axs[0].set_yticks(range(-7, 1), [f'$10^{{{i}}}$' for i in range(-7, 1)]); axs[0].set_ylabel('Độ khác nhau giữa trạng thái của 64 ảnh')
luu(fig, axs, '3_trang_thai_bi_ep_chung', f'Càng thấp thì mọi ảnh càng bị ép về cùng một trạng thái (1 − độ trùng trung bình)\n{phu}')

fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, cot, nhan in ((axs[0], 'eff_rank', 'Hạng hiệu dụng của Fisher'), (axs[1], 'norm_body', 'Độ lớn trọng số thân, gấp mấy lần lúc đầu')):
    d = {**doc(os.path.join(B, 'qnn'), 'diag.csv', cot), **doc(u['1e-3'], 'diag.csv', cot), **doc(c3, 'diag.csv', cot)}
    for m in TEN:
        t, y = d[m]
        duong(ax, m, t, y / y[:, :1] if cot == 'norm_body' else y, 1 if cot == 'norm_body' else 10)
    trang(ax, nhan)
luu(fig, axs, '4_hang_va_trong_so', f'Learning rate 0,001. {phu}')

print('Thu tu: task dau tien 1-fid < 0,01 (do moi 5 task) so voi TB truot 50 task <= 55%')
for lr, p in u.items():
    a, f = doc(p, 'acc.csv', 'test_acc', 100), doc(p, 'diag.csv', 'fid_out')
    for m in a:
        if m == 'free_proj':
            continue
        s = truot(a[m][1], W); t, y = f[m]
        dau = lambda x, tt: [int(tt[np.argmax(r)]) if r.any() else None for r in x]
        print(lr, m, 'ep', dau(1 - y < .01, t), 'sup', dau(s <= 55, a[m][0][W - 1:]))
        i = np.isin(a[m][0], t[1:]); g = 1 - y[:, 1:] < .01; z = a[m][1][:, i]
        if g.any() and (~g).any():
            print('   acc khi bi ep %.1f (n=%d) | khi khong %.1f (n=%d)' % (z[g].mean(), g.sum(), z[~g].mean(), (~g).sum()))
