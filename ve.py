"""Ve ket qua: python ve.py <thu muc run> [cua so]  -> hinh PDF + PNG va bang tom tat theo nguong da chot."""
import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEN = {'qnn': 'QNN không head (như bài)', 'qnn_head': 'QNN + head tuyến tính',
       'mlp': 'MLP 329 nghìn tham số (như bài)', 'mlp4': 'MLP 4 nghìn tham số'}
MAU = {'qnn': '#2a78d6', 'qnn_head': '#eb6834', 'mlp': '#4a3aa7', 'mlp4': '#1baf7a'}
KIEU = {'qnn': '-', 'qnn_head': '-', 'mlp': '--', 'mlp4': ':'}


def doc(run, ten, cot):
    out = defaultdict(dict)                                    # model -> seed -> {task: gia tri}
    for g in ('qnn', 'mlp', 'mlp4'):
        p = os.path.join(run, g, ten)
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                if r[cot] != '':
                    out[r['model']].setdefault(int(r['seed']), {})[int(r['task'])] = float(r[cot])
    return {m: (np.array(sorted(next(iter(s.values())))), np.array([[v[t] for t in sorted(v)] for v in s.values()]))
            for m, s in out.items()}


def muot(y, w):
    return np.apply_along_axis(lambda a: np.convolve(a, np.ones(w) / w, 'valid'), 1, y) if w > 1 else y


def ve(d, w, nhan, ten, run, log=False, bo=()):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for m in TEN:
        if m not in d or m in bo:
            continue
        t, y = d[m]
        k = min(w, max(1, len(t) // 4))
        y, t = muot(y, k), t[k - 1:]
        ax.fill_between(t, y.min(0), y.max(0), color=MAU[m], alpha=.15, lw=0)
        ax.plot(t, y.mean(0), color=MAU[m], ls=KIEU[m], lw=2, label=TEN[m])
    if log:
        ax.set_yscale('log')
    ax.set_xlabel('Task thứ mấy'); ax.set_ylabel(nhan)
    ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.2), ncol=2)
    fig.tight_layout()
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(run, f'{ten}.{e}'), dpi=160)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    run, w = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
    acc = {m: (t, 100 * y) for m, (t, y) in doc(run, 'acc.csv', 'test_acc').items()}
    ve(acc, w, f'Accuracy task vừa học (%), TB trượt {w} task', '1_accuracy_task_moi', run)
    d5 = max(1, w // 5)                                        # diag do moi 5 task
    ve(doc(run, 'diag.csv', 'fim_emp'), d5, 'Vết ma trận Fisher', '2_fisher', run, log=True)
    ve(doc(run, 'diag.csv', 'eff_rank'), d5, 'Hạng hiệu dụng của Fisher', '3_hang_hieu_dung', run)
    ve(doc(run, 'diag.csv', 'norm_body'), 1, 'Độ lớn trọng số thân', '4_trong_so_than', run, log=True)
    ve(doc(run, 'diag.csv', 'norm_head'), 1, 'Độ lớn trọng số head', '5_trong_so_head', run, log=True, bo=('qnn',))
    n = min(len(t) for t, _ in acc.values())
    print('so task chung', n)
    a, b = slice(50, 150), slice(n - 100, n)
    for m, (t, y) in acc.items():
        print(m, 'task 1-50', y[:, :50].mean(1).round(1), '| 51-150', y[:, a].mean(1).round(1), '| 100 cuoi', y[:, b].mean(1).round(1))
    if n >= 250 and {'qnn', 'qnn_head'} <= acc.keys():
        e = acc['qnn'][1][:, :n] - acc['qnn_head'][1][:, :n]
        print('E(100 cuoi) - E(51-150) tung seed', (e[:, b].mean(1) - e[:, a].mean(1)).round(2), 'nguong >= 3 o ca 3 seed')


main()
