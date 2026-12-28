"""Tong hop va ve ke hoach E: python ve_bai.py <E_bai> <D_unitary> <B_3000task>
Bang nguong -> E_bai/tong_hop.csv; hinh PDF + PNG trong E_bai. Nhom nao chua co so thi bo qua."""
import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
E, DU, B = sys.argv[1:4]
W = 50
TEN = {'qnn': 'QNN như bài', 'free_proj': 'Kéo về unitary mỗi bước', 'free_norm': 'Cổng tự do', 'free_fro': 'Cổng tự do, khóa độ lớn',
       'clip_1.05': 'Độ méo tối đa 1,05', 'clip_1.1': 'Độ méo tối đa 1,1', 'clip_1.2': 'Độ méo tối đa 1,2', 'clip_1.5': 'Độ méo tối đa 1,5',
       'clip_2': 'Độ méo tối đa 2', 'clip_3': 'Độ méo tối đa 3', 'clip_4': 'Độ méo tối đa 4',
       'spec_1.2': 'Phổ cố định, độ méo 1,2', 'spec_1.5': 'Phổ cố định, độ méo 1,5',
       'rescue': 'Tự do, từ task 500 giữ unitary', 'rescue1': 'Tự do, kéo về unitary một lần ở task 500', 'release': 'Unitary, từ task 500 thả tự do',
       'free': 'Tự do', 'fro': 'Khóa độ lớn thân', 'orth': 'Thân trực giao', 'orth_all': 'Thân và head trực giao'}
MAU = {'qnn': '#2a78d6', 'free_proj': '#1baf7a', 'free_norm': '#eb6834', 'free_fro': '#e87ba4',
       'clip_1.05': '#9ec5f4', 'clip_1.1': '#5598e7', 'clip_1.2': '#256abf', 'clip_1.5': '#0d366b', 'spec_1.2': '#eda100', 'spec_1.5': '#8a5a00',
       'rescue': '#1baf7a', 'rescue1': '#4a3aa7', 'release': '#eb6834',
       'free': '#eb6834', 'fro': '#e87ba4', 'orth': '#1baf7a', 'orth_all': '#4a3aa7'}
KIEU = defaultdict(lambda: '-', free_proj='--', free_fro='-.', fro='-.', orth='--', orth_all=':', rescue1='--')
KIEU.update({'spec_1.2': '--', 'spec_1.5': '--', 'release': '-.'})


def doc(tm, ten='acc.csv', cot='test_acc', he=100.0):
    o, f = defaultdict(lambda: defaultdict(dict)), os.path.join(tm, ten)
    if os.path.exists(f):
        for r in csv.DictReader(open(f)):
            if r.get(cot, '') not in ('', 'nan'):
                o[r['model']][int(r['seed'])][int(r['task'])] = he * float(r[cot])
    return {m: (np.array(sorted(next(iter(s.values())))), sorted(s), np.array([[s[k][t] for t in sorted(s[k])] for k in sorted(s)])) for m, s in o.items()}


def truot(y, w):
    c = np.cumsum(np.pad(y, ((0, 0), (1, 0))), 1)
    return (c[:, w:] - c[:, :-w]) / w


def duong(ax, m, d, w=W, nhan=None, het=None):
    t, _, y = d
    y, t = y[:, :het], t[:het]
    if len(t) < w:
        return
    y, t = truot(y, w), t[w - 1:]
    ax.fill_between(t, y.min(0), y.max(0), color=MAU[m], alpha=.12, lw=0)
    ax.plot(t, y.mean(0), color=MAU[m], ls=KIEU[m], lw=2, label=nhan or TEN[m])


def trang(ax, nhan=None, tua=None, acc=True):
    ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False); ax.set_xlabel('Task thứ mấy')
    if acc: ax.set_ylim(45, 82)
    if nhan: ax.set_ylabel(nhan)
    if tua: ax.set_title(tua, fontsize=10)


def luu(fig, axs, ten, tua, cot=3, duoi=.15):
    nh = {}
    for a in axs:
        for h, l in zip(*a.get_legend_handles_labels()):
            nh.setdefault(l, h)
    fig.suptitle(tua, fontsize=11); fig.tight_layout(rect=(0, duoi, 1, 1))
    fig.legend(nh.values(), nh.keys(), loc='lower center', ncol=cot, frameon=False, fontsize=9)
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(E, f'{ten}.{e}'), dpi=150)
    plt.close(fig)


JOBS = ['e1_lr1e-3', 'switch_lr1e-3', 'mlpo_lr1e-3', 'mlpo_lr3e-4', 'cnno_lr1e-3', 'cnno_lr3e-4', 'fashion_uni', 'fashion_mlpo',
        'resetopt_uni', 'sgd_uni', 'depth10_uni', 'depth60_uni', 'mlpo4_lr1e-3', 'depth10_clip', 'depth60_clip']
A = {j: doc(os.path.join(E, j)) for j in JOBS}
ref = doc(os.path.join(DU, 'uni_lr1e-3', 'uni'))
q1, q2 = doc(os.path.join(B, 'qnn')).get('qnn'), doc(os.path.join(E, 'qnn_seed4546')).get('qnn')
if q1 and q2 and len(q1[0]) == len(q2[0]):
    ref['qnn'] = (q1[0], q1[1] + q2[1], np.concatenate([q1[2], q2[2]]))
elif q1:
    ref['qnn'] = q1
if 'qnn' in ref:
    TEN['qnn'] = f"QNN như bài ({len(ref['qnn'][1])} seed)"

# ---------- bang nguong ----------
rows = []
for j, d in list(A.items()) + [('D_lr1e-3', ref)]:
    for m, (t, s, y) in d.items():
        dau, cuoi = np.maximum(y[:, :50].mean(1), y[:, 50:100].mean(1)), y[:, -100:].mean(1)
        kl = 'SỤP' if (cuoi <= 55).all() else 'GIỮ' if (dau - cuoi <= 3).all() else 'lẫn lộn'
        rows.append([j, m, len(s), t[-1], ' '.join(f'{v:.1f}' for v in dau), ' '.join(f'{v:.1f}' for v in cuoi),
                     f'{dau.mean():.1f}', f'{cuoi.mean():.1f}', 'có' if (dau >= 65).all() else 'không', kl])
csv.writer(open(os.path.join(E, 'tong_hop.csv'), 'w', newline='', encoding='utf-8-sig')).writerows(
    [['nhom', 'model', 'so_seed', 'task_cuoi', 'dau_tung_seed', 'cuoi_tung_seed', 'dau_TB', 'cuoi_TB', 'hop_le', 'ket_luan']] + rows)
for r in rows:
    print(' | '.join(map(str, r)))
for m, (t, s, y) in A['switch_lr1e-3'].items():
    f = lambda a, b: ' '.join(f'{v:.1f}' for v in y[:, a - 1:b].mean(1))
    print('DOI CHE DO', m, '| 401-500:', f(401, 500), '| 501-550:', f(501, 550), '| 1401-1500:', f(1401, 1500))

phu = '5 seed; dải mờ = seed thấp nhất đến cao nhất'
nhan = f'Accuracy task vừa học (%)\nTB trượt {W} task'
if A['e1_lr1e-3']:
    het = len(A['e1_lr1e-3']['clip_1.05'][0])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for m in ('free_proj', 'free_norm'):
        duong(ax, m, ref[m], het=het)
    for m, d in A['e1_lr1e-3'].items():
        duong(ax, m, d)
    trang(ax, nhan)
    luu(fig, [ax], '5_khoa_do_meo_cua_cong', f'Cổng không unitary nhưng khóa độ méo (tỉ số kéo giãn lớn nhất / nhỏ nhất)\nSplit CIFAR-100, {phu}', duoi=.17)
if A['switch_lr1e-3']:
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    f = doc(os.path.join(E, 'switch_lr1e-3'), 'diag.csv', 'fid_out', 1)
    for m, d in A['switch_lr1e-3'].items():
        duong(axs[0], m, d, 25)
        t, s, y = f[m]
        duong(axs[1], m, (t, s, np.log10(np.clip(1 - y, 1e-7, None))), 3)
    for ax in axs:
        ax.axvline(500, color='#52514e', lw=1, ls=':')
    trang(axs[0], 'Accuracy task vừa học (%)\nTB của 25 task gần nhất'); trang(axs[1], 'Độ khác nhau giữa\ntrạng thái của 64 ảnh', acc=False)
    axs[0].set_xlabel('')
    axs[1].set_yticks(range(-7, 1), [f'$10^{{{i}}}$' for i in range(-7, 1)])
    luu(fig, axs, '6_bat_tat_unitary', f'Bật hoặc tắt ràng buộc unitary ở task 500\nSplit CIFAR-100, {phu}', 2, .09)
for lr in ('1e-3', '3e-4'):
    if A[f'mlpo_lr{lr}'] and A[f'cnno_lr{lr}']:
        q = ref if lr == '1e-3' else {'free_proj': doc(os.path.join(DU, 'uni_lr3e-4', 'uni'))['free_proj']}
        o = [('mlpo', 'MLP 328.706 tham số'), ('cnno', 'CNN 4.082 tham số')]
        if A.get(f'mlpo4_lr{lr}'):
            o.insert(1, ('mlpo4', 'MLP 4.110 tham số (ngang mạch lượng tử)'))
        fig, axs = plt.subplots(1, len(o), figsize=(2 + 5 * len(o), 5), sharey=True)
        for ax, (n, tua) in zip(axs, o):
            k = 'qnn' if 'qnn' in q else 'free_proj'
            d = q[k]
            y = truot(d[2], W)
            ax.plot(d[0][W - 1:], y.mean(0), color=MAU['qnn'], lw=2, label=TEN['qnn'] if k == 'qnn' else 'Mạch lượng tử unitary')
            for m in ('free', 'fro', 'orth', 'orth_all'):
                duong(ax, m, A[f'{n}_lr{lr}'][m])
            trang(ax, nhan if n == 'mlpo' else None, tua)
        luu(fig, axs, f'7_mang_co_dien_truc_giao_lr{lr}', f'Mạng cổ điển có và không có trọng số trực giao, learning rate {lr}\nSplit CIFAR-100, {phu}')
co = [(j, t) for j, t in (('fashion_uni', 'Fashion-MNIST hoán vị pixel'), ('resetopt_uni', 'Reset Adam mỗi task'), ('sgd_uni', 'SGD thay cho Adam'),
                          ('depth10_uni', 'Mạch 10 lớp'), ('depth60_uni', 'Mạch 60 lớp')) if A[j]]
if co:
    hang = 2 if len(co) > 2 else 1
    fig, axs = plt.subplots(hang, 3, figsize=(13, 3.9 * hang + .5), sharey=False)
    axs = axs.ravel()
    for ax, (j, tua) in zip(axs, [('goc', 'Bản gốc: CIFAR-100, Adam, 30 lớp')] + co):
        for m in ('free_proj', 'free_norm', 'free_fro'):
            duong(ax, m, (ref if j == 'goc' else A[j])[m])
        trang(ax, tua=tua, acc=j != 'fashion_uni')
    for ax in axs[len(co) + 1:]:
        ax.axis('off')
    for ax in axs[::3]:
        ax.set_ylabel(nhan)
    luu(fig, axs, '8_do_ben', f'Vai trò của unitary ở các điều kiện khác, {phu}\n(trục dọc của Fashion-MNIST khác các ô còn lại)', 3, .13 / hang)
# ---------- 9: nguong do meo theo do sau ----------
sau = [(10, 'depth10_clip', 'depth10_uni', '#9ec5f4', 'o'), (30, 'e1_lr1e-3', None, '#2a78d6', 's'), (60, 'depth60_clip', 'depth60_uni', '#0d366b', '^')]
if A['depth10_clip']:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for L, j, u, mau, dau in sau:
        d = {float(m[5:]): x for m, x in A[j].items() if m.startswith('clip_')}
        goc = (A[u] if u else ref).get('free_proj')
        if not d or (L == 60 and len(next(iter(d.values()))[0]) < 1000):
            continue
        if goc:
            d[1.0] = goc
        c = sorted(d)
        y = np.array([d[k][2][:, -100:].mean(1) for k in c])
        ax.plot(c, y.mean(1), color=mau, lw=2, marker=dau, ms=8, label=f'Mạch {L} lớp')
        for k, v in zip(c, y):
            ax.scatter([k] * len(v), v, s=14, color=mau, alpha=.5, lw=0)
    ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks([1, 1.1, 1.2, 1.5, 2, 3, 4], ['1\n(unitary)', '1,1', '1,2', '1,5', '2', '3', '4'])
    trang(ax, 'Accuracy 100 task cuối (%)'); ax.set_xlabel('Độ méo tối đa cho phép của mỗi cổng')
    ax.axhline(50, color='#8a8984', lw=1, ls=':'); ax.text(4, 50.4, 'đoán bừa', ha='right', fontsize=8, color='#52514e')
    luu(fig, [ax], '9_nguong_do_meo_theo_do_sau', 'Mạch càng sâu thì chịu được độ méo mỗi cổng càng nhỏ?\nSplit CIFAR-100, chấm nhỏ = từng seed', duoi=.08)
