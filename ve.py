"""Ve ket qua: python ve.py <thu muc run> [cua so] [model,model,...]  -> hinh PDF + PNG va bang tom tat theo nguong da chot."""
import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TEN = {'qnn': 'QNN không head (như bài)', 'qnn_head': 'QNN + head tuyến tính',
       'free_norm': 'Cổng tự do, chuẩn hóa trạng thái', 'free': 'Cổng tự do, không chuẩn hóa',
       'mlp': 'MLP 329 nghìn tham số (như bài)', 'mlp4': 'MLP 4 nghìn tham số'}
MAU = {'free_norm': '#eb6834', 'free': '#1baf7a', 'qnn': '#2a78d6', 'qnn_head': '#eb6834', 'mlp': '#4a3aa7', 'mlp4': '#1baf7a'}
KIEU = {'free_norm': '-', 'free': ':', 'qnn': '-', 'qnn_head': '-', 'mlp': '--', 'mlp4': ':'}


CHON = sys.argv[3].split(',') if len(sys.argv) > 3 else []


def doc(run, ten, cot):
    out = defaultdict(dict)                                    # model -> seed -> {task: gia tri}
    for g in ('qnn', 'free', 'mlp', 'mlp4'):
        p = os.path.join(run, g, ten)
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                if r.get(cot, '') not in ('', 'nan') and r.get('loss_last_epoch') != 'nan' and (not CHON or r['model'] in CHON):
                    out[r['model']].setdefault(int(r['seed']), {})[int(r['task'])] = float(r[cot])
    kq = {}
    for m, s in out.items():                                   # chi giu cac task ma moi seed con so huu han
        t = sorted(set.intersection(*(set(v) for v in s.values())))
        kq[m] = (np.array(t), np.array([[v[i] for i in t] for v in s.values()]))
    return kq


def muot(y, w):
    return np.apply_along_axis(lambda a: np.convolve(a, np.ones(w) / w, 'valid'), 1, y) if w > 1 else y


def ve(d, w, nhan, ten, run, log=False, bo=(), toi=None):
    if toi:
        d = {m: (t[t <= toi], y[:, t <= toi]) for m, (t, y) in d.items()}
    if not [m for m in TEN if m in d and m not in bo]:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for m in TEN:
        if m not in d or m in bo:
            continue
        t, y = d[m]
        k = w if len(t) >= 2 * w else max(1, len(t) // 4)
        y, t = muot(y, k), t[k - 1:]
        ax.fill_between(t, y.min(0), y.max(0), color=MAU[m], alpha=.15, lw=0)
        ax.plot(t, y.mean(0), color=MAU[m], ls=KIEU[m], lw=2, label=TEN[m])
    if log:
        ax.set_yscale('log')
    ax.set_xlabel('Task thứ mấy'); ax.set_ylabel(nhan)
    ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.25), ncol=2)
    het = max(d[m][0][-1] for m in TEN if m in d and m not in bo)
    dut = [f'{TEN[m]}: dừng vẽ ở task {d[m][0][-1]}, sau đó có seed bị nổ số (nan)' for m in TEN if m in d and m not in bo and d[m][0][-1] < .98 * het]
    if dut:
        ax.set_title('\n'.join(dut), fontsize=9, loc='right', color='#52514e')
    ax.set_ylim(bottom=None if log or 'Acc' in nhan else 0)
    fig.tight_layout()
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(run, f'{ten}.{e}'), dpi=160)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    run, w = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
    acc = {m: (t, 100 * y) for m, (t, y) in doc(run, 'acc.csv', 'test_acc').items()}
    ve(acc, w, f'Accuracy task vừa học (%), TB trượt {w} task', '1_accuracy_task_moi', run)
    if 'free_norm' in acc:
        ve(acc, 40, 'Accuracy task vừa học (%), TB trượt 40 task', '1b_accuracy_420_task_dau', run, toi=420)
    d5 = max(1, w // 5)                                        # diag do moi 5 task
    ve(doc(run, 'diag.csv', 'fim_emp'), d5, 'Vết ma trận Fisher', '2_fisher', run, log=True)
    ve(doc(run, 'diag.csv', 'eff_rank'), d5, 'Hạng hiệu dụng của Fisher', '3_hang_hieu_dung', run)
    than = {m: (t, y / y[:, :1]) for m, (t, y) in doc(run, 'diag.csv', 'norm_body').items()}
    ve(than, 1, 'Độ lớn trọng số thân, gấp mấy lần lúc đầu', '4_trong_so_than', run)
    ve(doc(run, 'diag.csv', 'norm_head'), 1, 'Độ lớn trọng số head', '5_trong_so_head', run, bo=('qnn', 'free', 'free_norm'))
    lu = {m: v for m, v in doc(run, 'diag.csv', 'lech_unitary').items() if m.startswith('free')}
    if lu:
        ve(lu, 1, 'Độ lệch khỏi unitary, TB các cổng', '6_lech_unitary', run)
    n = min(len(t) for t, _ in acc.values())
    for m, (t, y) in acc.items():
        print(m, 'so task', len(t), '| task 1-50', y[:, :50].mean(1).round(1), '| 51-150', y[:, 50:150].mean(1).round(1), '| 100 cuoi', y[:, -100:].mean(1).round(1))
    a, b = slice(50, 150), slice(n - 100, n)
    if n >= 250 and {'qnn', 'qnn_head'} <= acc.keys():
        e = acc['qnn'][1][:, :n] - acc['qnn_head'][1][:, :n]
        print('E(100 cuoi) - E(51-150) tung seed', (e[:, b].mean(1) - e[:, a].mean(1)).round(2), 'nguong >= 3 o ca 3 seed')


main()
