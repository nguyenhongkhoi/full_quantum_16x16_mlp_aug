"""python ve_s1.py <thư mục có các nhóm (history.csv, do.csv)>  ->  tong_hop.csv, hình 1-4 PDF + PNG trong thư mục đó."""
import csv, os, sys
from collections import defaultdict
from glob import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
D = sys.argv[1]
S1 = ['s1', 'wide', 'kappa_free', 'kappa1.1', 'unshare', 'front_cnn']
CNN = ['cnn9k', 'cnn12k', 'cnn33k']
CO = {'s1': 9389, 'wide': 12077, 'kappa_free': 11567, 'kappa1.1': 11567, 'unshare': 32717, 'front_cnn': 9397,
      'cnn9k': 9378, 'cnn12k': 12070, 'cnn33k': 32515}
CUNG_CO = {'s1': 'cnn9k', 'front_cnn': 'cnn9k', 'wide': 'cnn12k', 'kappa_free': 'cnn12k', 'kappa1.1': 'cnn12k', 'unshare': 'cnn33k'}
TEN = {'s1': 'S1 gốc', 'wide': 'Nút cây giữ 2 qubit', 'kappa_free': 'Cổng ma trận bất kỳ', 'kappa1.1': 'Cổng gần unitary (méo ≤ 1,1)',
       'unshare': 'Mỗi nút một cặp cổng riêng', 'front_cnn': 'Encoder conv cổ điển', 'cnn9k': 'CNN 9.378 tham số',
       'cnn12k': 'CNN 12.070 tham số', 'cnn33k': 'CNN 32.515 tham số'}
MAU = {'s1': '#2a78d6', 'wide': '#1baf7a', 'kappa_free': '#eb6834', 'kappa1.1': '#eda100', 'unshare': '#4a3aa7', 'front_cnn': '#e87ba4',
       'cnn9k': '#52514e', 'cnn12k': '#7d7c78', 'cnn33k': '#a9a8a3'}
EPOCH = 30
KIEU = defaultdict(lambda: '-', cnn12k='--', cnn33k=':')


def doc(ten, tep):
    f = os.path.join(D, ten, tep)
    return list(csv.DictReader(open(f, encoding='utf-8'))) if os.path.exists(f) else []


def duong(ten_ds, cot):
    """-> epoch, {seed: mảng}, gộp các đợt seed; chỉ lấy số epoch chung."""
    o = defaultdict(dict)
    for t in ten_ds:
        for r in doc(t, 'history.csv'):
            o[int(r['seed'])][int(r['epoch'])] = float(r[cot])
    return {s: np.array([v[e] for e in sorted(v)]) for s, v in o.items()}


def cuoi(d):
    return {s: 100 * v[-3:].mean() for s, v in d.items()}


def thu_muc(g):
    return [f'{g}_{dot}' for dot in ('s0', 's12', 's34')]


kq, lr_cnn, nguon = {}, {}, {}
for g in CNN:
    c = {}
    for p in glob(os.path.join(D, f'{g}_lr*')):
        n = os.path.basename(p)
        if os.path.isdir(p):
            v = duong([n], 'val_acc')
            if v:
                c[n] = cuoi(v)
    if c:
        lr_cnn[g] = max(c, key=lambda n: np.mean(list(c[n].values())))
        kq[g], nguon[g] = c[lr_cnn[g]], [lr_cnn[g]]
for g in S1:
    v = duong(thu_muc(g), 'val_acc')
    if v:
        nguon[g] = thu_muc(g)
        xong = {s: x for s, x in v.items() if len(x) >= EPOCH}  # seed chạy dở chỉ có mặt ở hình 2
        if xong:
            kq[g] = cuoi(xong)
print('lr CNN chọn:', lr_cnn)


def do(g, chi_so, tang=None):
    o = defaultdict(list)
    for t in nguon.get(g, []):
        for r in doc(t, 'do.csv'):
            if r['metric'] == chi_so and tang in (None, r['stage']):
                o[r['stage']].append(float(r['value']))
    return o


# ---- bảng ngưỡng ----
dong = []
G = np.mean(list(kq['cnn9k'].values())) - np.mean(list(kq['s1'].values())) if {'cnn9k', 's1'} <= set(kq) else None
for g in S1 + CNN:
    if g not in kq:
        continue
    v = kq[g]
    r = {'nhom': g, 'tham_so': CO[g], 'so_seed': len(v), 'val_acc': round(np.mean(list(v.values())), 2),
         'do_lech': round(np.std(list(v.values()), ddof=1), 2) if len(v) > 1 else '',
         'tung_seed': ' '.join(f'{s}:{x:.2f}' for s, x in sorted(v.items())),
         'train_sach': round(100 * np.mean(do(g, 'clean_acc').get('train', [np.nan])), 2)}
    if g in S1[1:] and 's1' in kq:
        d = [v[s] - kq['s1'][s] for s in v if s in kq['s1']]
        r['D'], r['so_seed_duong'] = round(np.mean(d), 2), f'{sum(x > 0 for x in d)}/{len(d)}'
        if G is not None and CUNG_CO[g] in kq:
            R = 1 - (np.mean(list(kq[CUNG_CO[g]].values())) - np.mean(list(v.values()))) / G
            r['R'] = round(R, 2) if G >= 0.3 else 'G<0,3'
            r['ket_luan'] = ('không phải' if np.mean(d) < .3 else 'không đều giữa các seed' if min(d) <= 0 else
                             'THỦ PHẠM CHÍNH' if G >= .3 and R >= .5 else 'chỉ nhờ thêm tham số' if G >= .3 else 'có ích, không có khoảng cách')
            if len(d) < 5:
                r['ket_luan'] = f'TẠM ({len(d)} seed): ' + r['ket_luan']
    dong.append(r)
cot = ['nhom', 'tham_so', 'so_seed', 'val_acc', 'do_lech', 'train_sach', 'D', 'so_seed_duong', 'R', 'ket_luan', 'tung_seed']
with open(os.path.join(D, 'tong_hop.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, cot); w.writeheader(); w.writerows(dong)
print('G = CNN 9k - S1 =', None if G is None else round(G, 2))
for r in dong:
    print(*(f'{k}={r.get(k, "")}' for k in cot))


def luu(fig, ten):
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(D, f'{ten}.{e}'), dpi=150)
    plt.close(fig)


def sach(ax):
    ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False)


# ---- 1: accuracy theo số tham số ----
fig, ax = plt.subplots(figsize=(9, 5.4))
c = [g for g in CNN if g in kq]
if c:
    ax.plot([CO[g] for g in c], [np.mean(list(kq[g].values())) for g in c], color='#52514e', lw=2, marker='s', ms=8, label='CNN (3 cỡ)', zorder=3)
    for g in c:
        ax.scatter([CO[g]] * len(kq[g]), list(kq[g].values()), s=14, color='#52514e', alpha=.45, lw=0)
for g in S1:
    if g in kq:
        lech = {'front_cnn': .965, 'kappa1.1': .965}.get(g, 1)  # tránh đè lên bản cùng số tham số
        v = list(kq[g].values())
        ax.scatter([CO[g] * lech] * len(v), v, s=14, color=MAU[g], alpha=.45, lw=0)
        ax.scatter(CO[g] * lech, np.mean(v), s=110, color=MAU[g], edgecolor='white', lw=1.5, zorder=4, label=f'{TEN[g]} ({len(v)} seed)')
ax.set_xscale('log'); ax.set_xticks([9000, 12000, 20000, 33000]); ax.set_xticklabels(['9.000', '12.000', '20.000', '33.000']); ax.minorticks_off()
ax.set_xlabel('Số tham số tự do'); ax.set_ylabel('Accuracy trên validation (%)\ntrung bình 3 epoch cuối'); sach(ax)
ax.set_title('Fashion-MNIST 16×16: nới từng ràng buộc của S1, so với CNN cùng cỡ', fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1)); fig.tight_layout(); luu(fig, '1_noi_tung_rang_buoc')

# ---- 2: đường học ----
fig, ax = plt.subplots(figsize=(9, 5.4))
for g in S1 + CNN:
    if g in nguon:
        v = list(duong(nguon[g], 'val_acc').values())
        v = [x for x in v if len(x) >= EPOCH] or v  # có seed xong thì bỏ seed đang chạy dở
        n = min(map(len, v)); y = 100 * np.array([x[:n] for x in v])
        ax.plot(range(1, n + 1), y.mean(0), color=MAU[g], ls=KIEU[g], lw=2, label=TEN[g])
        ax.fill_between(range(1, n + 1), y.min(0), y.max(0), color=MAU[g], alpha=.1, lw=0)
ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy trên validation (%)'); sach(ax)
ax.set_ylim(80, None)
ax.set_title('Đường học (dải mờ: thấp nhất đến cao nhất giữa các seed)', fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1)); fig.tight_layout(); luu(fig, '2_duong_hoc')

# ---- 3: thông tin lớp còn lại theo tầng ----
TANG = [f'tree_{256 >> k}' for k in range(6)] + ['root', 'head_input']
TRUC = ['256\n(sau encoder)', '128', '64', '32', '16', '8', 'Khối\n8 qubit', 'Vào head\n(+ tầng 32)']
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for ax, chi_so, tua in zip(axs, ('probe', 'probe_mlp'), ('Đọc bằng bộ phân loại tuyến tính', 'Đọc bằng MLP 256 nút ẩn')):
    for g in S1:
        o = do(g, chi_so)
        x = [i for i, t in enumerate(TANG) if t in o]
        if x:
            ax.plot(x, [100 * np.mean(o[TANG[i]]) for i in x], color=MAU[g], lw=2, marker='o', ms=6, label=TEN[g])
    o = do('s1', 'pca')
    x = [i for i, t in enumerate(TANG) if t in o]
    if x and chi_so == 'probe':
        ax.plot(x, [100 * np.mean(o[TANG[i]]) for i in x], color='#8a8984', lw=2, ls='--', marker='s', ms=5, label='PCA của ảnh, cùng số chiều với S1 gốc')
    ax.set_xticks(range(len(TANG))); ax.set_xticklabels(TRUC, fontsize=8); ax.set_xlabel('Số nút còn lại trong mỗi cây'); ax.set_title(tua, fontsize=10); sach(ax)
axs[0].set_ylabel('Accuracy trên validation (%)')
fig.suptitle('Thông tin về lớp còn đọc được sau mỗi tầng của cây', fontsize=11); fig.tight_layout(rect=(0, .1, 1, 1))
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9); luu(fig, '3_thong_tin_theo_tang')

# ---- 4: học thiếu hay học tủ ----
nh = [g for g in S1 + CNN if g in kq and do(g, 'clean_acc')]
if nh:
    fig, ax = plt.subplots(figsize=(8.5, .5 * len(nh) + 1.8))
    for i, g in enumerate(nh):
        o = do(g, 'clean_acc'); a, b = 100 * np.mean(o['val']), 100 * np.mean(o['train'])
        ax.plot([a, b], [i, i], color='#c9c8c3', lw=3, zorder=1)
        ax.scatter(a, i, s=80, color='#2a78d6', zorder=2, label='Validation' if i == 0 else None)
        ax.scatter(b, i, s=80, color='#eb6834', zorder=2, label='Train (10.000 ảnh, không xoay dịch)' if i == 0 else None)
    ax.set_yticks(range(len(nh))); ax.set_yticklabels([TEN[g] for g in nh]); ax.invert_yaxis(); sach(ax)
    ax.set_xlabel('Accuracy (%)'); ax.set_title('Học thiếu hay học tủ: train và validation của model cuối', fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, -.22 if len(nh) < 6 else -.12), ncol=2); fig.tight_layout(); luu(fig, '4_train_va_validation')
