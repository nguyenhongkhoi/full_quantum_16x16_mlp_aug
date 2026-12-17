"""Đo trên checkpoint MoEQCNN (S1, N1, M1, ...) các đại lượng của phan_tich_bound/chung_minh_bound_qcnn.tex.

Mỗi cây e cho trạng thái đọc ra omega_e(x) = rho_side(x) (x) W rho_root(x) W^dagger. Mọi đặc trưng là Tr[F omega]
với F là chuỗi Pauli 8 qubit gốc hoặc Pauli 1 qubit ở tầng side. Head affine cho z_k = Tr[O_k omega] + c_k.

Đại lượng (cặp lớp a < b, 45 cặp; rho_bar_c = trung bình lớp):
  D_root     = D_tr(rho_bar_a, rho_bar_b) trên 8 qubit gốc (256 x 256, chính xác; W không đổi D)
  D_pre      = như trên, nhưng ở tầng 8 TRƯỚC re-upload (trạng thái tích, dựng bằng kron)
  eta_root   = sup { Tr[O Delta]/2 : O thuộc span Pauli gốc mà head đọc, ||O||_op <= 1 }  (= kappa_root * D_root)
  kappa_root = eta_root / D_root  (<= 1 theo Hölder)
  eta_full   = như eta_root nhưng O gồm cả Pauli tầng side (= kappa * D của Định lý chặn margin; D 40 qubit không
               tính được, nhưng eta_full mới là thứ đi vào định lý). Theo bất đẳng thức mediant,
               eta_full = max(eta gốc chung các cây [tối ưu], eta_side = (1/2) max_j ||Delta n_j|| [dạng đóng])
  mu/M       = margin trung bình cân bằng của head thật chia ||O_ab||_op  (<= eta_full, Định lý chặn margin)
  head_eff   = (mu/M) / eta_full: head thật dùng được bao nhiêu phần của trần đọc ra
  q-bound    = (2/3)(g - mu/M)_+/(g + 1) <= max(q_a, q_b) (Định lý tỉ lệ vi phạm; kiểm, phải 0 vi phạm)
  R_gamma    = tỉ lệ mẫu có margin nhiều lớp < gamma, so với chặn dưới max_ab min(p_a,p_b) q-bound
  Kendall tau giữa eta (kappa D) và số lần nhầm của từng cặp. Ngưỡng chốt trước: tau <= -0,5 coi là có liên hệ.
  accuracy sạch (không aug) trên train và val cho mọi chế độ: soft, uniform, tree<i>.

Chế độ uniform và tree<i> là affine theo omega nên định lý áp dụng được; soft (router) thì không (g phụ thuộc x),
chỉ báo accuracy, nhầm lẫn và margin thô.

eta tính bằng tối ưu gradient (Adam, 2 điểm khởi tạo: Delta và head thật) trên tỉ số Tr[O Delta]/||O||_op; tập ràng
buộc lồi nên cực đại địa phương là toàn cục, nhưng số thu được là chặn DƯỚI của sup (sai số tối ưu). Với gốc, D_root
là chặn trên.

  python measure_bound.py --checkpoint D:\\...\\model_best_val_acc.pt --data-root .\\mnist_data --splits train,val
  python measure_bound.py --self-test        (model ngẫu nhiên, 64 ảnh giả, kiểm các đẳng thức; không cần dữ liệu)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from qcnn import MoEQCNN, build_model  # noqa: E402
from qcnn.layers.density import bloch  # noqa: E402
from qcnn.moe.heads import BRANCH_FEATURES, FINAL_QUBITS  # noqa: E402

CLASSES = 10
PAIRS = list(combinations(range(CLASSES), 2))
DIM = 2 ** FINAL_QUBITS
GAMMA_GRID = [float(g) for g in np.logspace(-3, 0, 13)]
TAU_THRESHOLD = -0.5


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Thu thập: trạng thái trung bình lớp, đặc trưng, logit từng cây
# ----------------------------------------------------------------------------------------------------------------
def kron_product(states: torch.Tensor) -> torch.Tensor:
    """(B, n, 2, 2) -> (B, 2^n, 2^n), qubit 0 là bit cao nhất (giống PauliFeatures)."""
    out = states[:, 0]
    for q in range(1, states.shape[1]):
        k = states[:, q]
        b, d = out.shape[0], out.shape[1]
        out = (out[:, :, None, :, None] * k[:, None, :, None, :]).reshape(b, 2 * d, 2 * d)
    return out


@torch.no_grad()  # không dùng inference_mode: delta còn đi vào autograd khi tính eta
def collect(model: MoEQCNN, loader, device: torch.device) -> dict:
    if model.fusion is not None:
        raise SystemExit("--expert-head fusion: head không cho logit từng cây; script chỉ đo head từng cây")
    experts = len(model.orders)
    side = model.side_level
    width = BRANCH_FEATURES + (3 * side if side else 0)
    sum_root = torch.zeros(experts, CLASSES, DIM, DIM, dtype=torch.complex128, device=device)
    sum_pre = torch.zeros_like(sum_root)
    sum_feat = torch.zeros(experts, CLASSES, width, dtype=torch.float64, device=device)
    counts = torch.zeros(CLASSES, dtype=torch.float64, device=device)
    labels_all, expert_all, gates_all, soft_all = [], [], [], []
    checked = False
    seen = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        values, theta, phi, qubits, rho = model.encode(images)
        gates = model.gates(values, torch.zeros_like(values)) if model.router_source == "pixels" else \
            model.gates(theta, phi)
        onehot = torch.nn.functional.one_hot(labels, CLASSES).to(torch.float64)
        counts += onehot.sum(0)
        logits = []
        for e, (core, projection) in enumerate(zip(model.cores, model.projections)):
            perm = model.site_permutations[e]
            q = qubits.index_select(1, perm)
            r = None if rho is None else rho.index_select(1, perm)
            keep = (FINAL_QUBITS,) + ((side,) if side else ())
            joint, kept = core.forward_levels(q, keep, rho=r)
            feats = model.pauli(joint)
            if side:
                feats = torch.cat((feats, bloch(kept[side])), dim=1)
            logits.append(projection(feats))
            oc = onehot.to(torch.complex128)
            sum_root[e] += torch.einsum("bc,bij->cij", oc, joint.to(torch.complex128))
            sum_pre[e] += torch.einsum("bc,bij->cij", oc, kron_product(kept[FINAL_QUBITS].to(torch.complex128)))
            sum_feat[e] += onehot.T @ feats.to(torch.float64)
        expert_logits = torch.stack(logits, dim=1)
        soft = model.combine(expert_logits, gates, "soft")
        if not checked:  # đường đi lại đúng như forward của model
            reference = model(images, mode="soft")
            diff = (reference - soft).abs().max().item()
            if diff > 1e-4 * (1 + reference.abs().max().item()):
                raise RuntimeError(f"re-implemented forward differs from model.forward: {diff:.3e}")
            checked = True
        labels_all.append(labels.cpu())
        expert_all.append(expert_logits.double().cpu())
        gates_all.append(gates.double().cpu())
        soft_all.append(soft.double().cpu())
        seen += labels.shape[0]
        if seen % 5000 < labels.shape[0]:
            log(f"  collected {seen} images")
    n = counts.clamp_min(1)
    return {"root": (sum_root / n[None, :, None, None]).cpu(), "pre": (sum_pre / n[None, :, None, None]).cpu(),
            "feat": (sum_feat / n[None, :, None]).cpu(), "counts": counts.cpu(),
            "labels": torch.cat(labels_all), "expert_logits": torch.cat(expert_all), "gates": torch.cat(gates_all),
            "soft": torch.cat(soft_all), "width": width, "side": side or 0}


# ----------------------------------------------------------------------------------------------------------------
# Head: phần affine và tập đặc trưng đọc ra
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def affine_head(projection, width: int):
    """(J (10, width), b (10,), affine?) cho head; head không affine (mlp, fusion) -> (None, None, False)."""
    import copy
    head = copy.deepcopy(projection).double().cpu().eval()
    zero = torch.zeros(1, width, dtype=torch.float64)
    try:
        b = head(zero)[0]
        jac = (head(torch.eye(width, dtype=torch.float64)) - b).T.contiguous()
    except Exception:  # noqa: BLE001
        return None, None, False
    x = torch.randn(8, width, dtype=torch.float64)
    err = (head(x) - (x @ jac.T + b)).abs().max().item()
    return (jac, b, True) if err < 1e-8 * (1 + jac.abs().max().item()) else (None, None, False)


class Readout:
    """Tập quan sát đọc ra của một cây: cột đặc trưng dùng (gốc: Pauli 8 qubit; side: Pauli 1 qubit)."""

    def __init__(self, used: torch.Tensor, side: int, pauli):
        used = used.sort().values
        self.used = used
        self.root_cols = used[used < BRANCH_FEATURES]
        side_cols = used[used >= BRANCH_FEATURES] - BRANCH_FEATURES
        self.n_root = int(self.root_cols.numel())
        self.n_side = int(side_cols.numel())
        # bloch() xếp X của mọi qubit, rồi Y, rồi Z -> qubit = cột % side
        self.side_qubit = (side_cols % side) if side else side_cols
        # P_k[row_k(c), c] = phase_k(c): Tr(rho P_k) = sum_c rho[c, row_k(c)] phase_k(c) = đặc trưng thứ k
        rows = pauli.rows.cpu().index_select(0, self.root_cols)
        cols = pauli.columns.cpu()
        self.flat = (rows * DIM + cols[None, :]).reshape(-1)
        self.phases = pauli.phases.cpu().index_select(0, self.root_cols)

    def operator(self, w_root: torch.Tensor) -> torch.Tensor:
        """(P, n_root) thực -> (P, 256, 256) Hermit = sum_k w_k P_k."""
        p = w_root.shape[0]
        dtype = torch.complex128 if w_root.dtype == torch.float64 else torch.complex64
        src = (w_root.to(dtype)[:, :, None] * self.phases.to(w_root.device, dtype)[None]).reshape(p, -1)
        flat = torch.zeros(p, DIM * DIM, dtype=dtype, device=w_root.device).index_add(
            1, self.flat.to(w_root.device), src)
        op = flat.reshape(p, DIM, DIM)
        return (op + op.mH) / 2

    def side_norm(self, w_side: torch.Tensor) -> torch.Tensor:
        """sum_j ||(w_Xj, w_Yj, w_Zj)||_2 = ||sum_j n_j . sigma^(j)||_op (các qubit khác nhau giao hoán)."""
        if self.n_side == 0:
            return w_side.new_zeros(w_side.shape[0])
        q = int(self.side_qubit.max().item()) + 1
        sq = w_side.new_zeros(w_side.shape[0], q).index_add(1, self.side_qubit.to(w_side.device), w_side ** 2)
        return (sq + 1e-30).sqrt().sum(dim=1)


def op_norm(readouts, ws, root_only: bool):
    """||sum_e (O_root,e (x) I + I (x) side_e)||_op cho các cây trên các nhân tử tensor khác nhau.

    Mỗi O_e có phổ [lmin_e - S_e, lmax_e + S_e] (phổ side đối xứng), tổng các nhân tử giao hoán:
    ||.|| = sum_e S_e + max(sum_e lmax_e, -sum_e lmin_e)."""
    lmax, lmin, side = 0.0, 0.0, 0.0
    for r, w in zip(readouts, ws):
        if r.n_root:
            ev = torch.linalg.eigvalsh(r.operator(w[:, :r.n_root]))
            lmax = lmax + ev[:, -1]
            lmin = lmin + ev[:, 0]
        if not root_only:
            side = side + r.side_norm(w[:, r.n_root:])
    return side + torch.maximum(torch.as_tensor(lmax), -torch.as_tensor(lmin))


def split_w(readouts, w_cat, root_only):
    out, start = [], 0
    for r in readouts:
        size = r.n_root if root_only else r.n_root + r.n_side
        part = w_cat[:, start:start + size]
        if root_only and r.n_side:
            part = torch.cat((part, part.new_zeros(part.shape[0], r.n_side)), dim=1)
        out.append(part)
        start += size
    return out


def eta_sup(readouts, deltas, inits, root_only: bool, steps: int, lr: float, device: torch.device):
    """sup_O Tr[O Delta] / (2 ||O||_op) theo cặp; deltas, inits: list theo cây, (P, n_root + n_side).

    Trả về (eta (P,), giá trị theo từng điểm khởi tạo (P, I))."""
    def restrict(x):
        return [t[:, :r.n_root] if root_only else t for r, t in zip(readouts, x)]
    delta_cat = torch.cat(restrict(deltas), dim=1).to(device)
    starts = [torch.cat(restrict(i), dim=1).to(device) for i in inits]
    pairs, n_init = delta_cat.shape[0], len(starts)
    w = torch.cat(starts, dim=0).float()
    w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-30)
    w.requires_grad_(True)
    d32 = delta_cat.float().repeat(n_init, 1)
    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.01)
    for _ in range(steps):
        norm = op_norm(readouts, split_w(readouts, w, root_only), root_only)
        ratio = (w * d32).sum(1) / norm.clamp_min(1e-30)
        opt.zero_grad()
        (-ratio.sum()).backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            w /= w.norm(dim=1, keepdim=True).clamp_min(1e-30)
    with torch.no_grad():  # đánh giá chính xác ở float64, cả điểm khởi tạo (để eta >= head thật)
        cand = torch.cat([w.double()] + [torch.cat(starts, 0).double()], dim=0)
        norm = op_norm(readouts, split_w(readouts, cand, root_only), root_only)
        ratio = (cand * delta_cat.double().repeat(2 * n_init, 1)).sum(1) / norm.clamp_min(1e-300)
        ratio = ratio.reshape(2 * n_init, pairs).T.cpu()
    return ratio.max(dim=1).values / 2, ratio[:, :n_init] / 2


def side_eta(readouts, deltas) -> torch.Tensor:
    """Phần side, dạng đóng: sup Tr[O Delta]/(2||O||) với O = sum_j n_j . sigma^(j) là (1/2) max_j ||Delta n_j||_2
    (chuẩn đối ngẫu của sum_j ||n_j||_2), lấy max trên mọi cây."""
    best = None
    for r, d in zip(readouts, deltas):
        if r.n_side == 0:
            continue
        q = int(r.side_qubit.max().item()) + 1
        sq = d.new_zeros(d.shape[0], q).index_add(1, r.side_qubit, d[:, r.n_root:] ** 2)
        val = 0.5 * sq.sqrt().max(dim=1).values
        best = val if best is None else torch.maximum(best, val)
    return best


def trace_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    delta = a - b
    delta = (delta + delta.mH) / 2
    return 0.5 * torch.linalg.eigvalsh(delta).abs().sum().item()


# ----------------------------------------------------------------------------------------------------------------
# Thống kê
# ----------------------------------------------------------------------------------------------------------------
def kendall_tau_b(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / denom if denom else float("nan")


def confusion(pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return torch.bincount(labels * CLASSES + pred, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def multiclass_margin(z: torch.Tensor, labels: torch.Tensor):
    zy = z.gather(1, labels[:, None])[:, 0]
    other = z.clone()
    other.scatter_(1, labels[:, None], -float("inf"))
    best, comp = other.max(dim=1)
    return zy - best, comp


def quantiles(x: torch.Tensor) -> dict:
    qs = [0.01, 0.05, 0.10, 0.25, 0.50]
    v = torch.quantile(x.double(), torch.tensor(qs, dtype=torch.float64))
    return {f"q{int(q * 100):02d}": round(float(t), 6) for q, t in zip(qs, v)}


# ----------------------------------------------------------------------------------------------------------------
# Phân tích một split
# ----------------------------------------------------------------------------------------------------------------
def analyse(model: MoEQCNN, data: dict, args, device: torch.device) -> tuple[dict, list, dict]:
    experts = len(model.orders)
    side, width = data["side"], data["width"]
    labels = data["labels"]
    counts = data["counts"]
    prior = counts / counts.sum()
    heads = [affine_head(p, width) for p in model.projections]
    affine = all(h[2] for h in heads)
    readouts = []
    for jac, _, ok in heads:
        used = (jac.abs().sum(0) > 0).nonzero()[:, 0] if ok else torch.arange(width)
        readouts.append(Readout(used, side, model.pauli))
    log(f"  readout per tree: root {readouts[0].n_root} Pauli, side {readouts[0].n_side}; affine heads {affine}")

    # --- kiểm Pauli: Tr(rho P_k) từ ma trận dựng lại = đặc trưng của model
    g = torch.randn(4, DIM, DIM, dtype=torch.complex128)
    rho = g @ g.mH
    rho = rho / rho.diagonal(dim1=1, dim2=2).sum(-1).real[:, None, None]
    r0 = readouts[0]
    eye = torch.eye(r0.n_root, dtype=torch.float64)
    mats = r0.operator(eye)
    mine = torch.einsum("bij,kji->bk", rho, mats).real
    ref = model.pauli.cpu()(rho.to(torch.complex64)).double()[:, r0.root_cols]
    model.pauli.to(device)
    pauli_err = (mine - ref).abs().max().item()
    if pauli_err > 1e-4:
        raise RuntimeError(f"Pauli operators do not reproduce PauliFeatures: {pauli_err:.3e}")

    # --- trace distance trên gốc
    pair_rows = {(a, b): {"a": a, "b": b} for a, b in PAIRS}
    for e in range(experts):
        for a, b in PAIRS:
            pair_rows[(a, b)][f"D_root_t{e}"] = trace_distance(data["root"][e, a], data["root"][e, b])
            pair_rows[(a, b)][f"D_pre_t{e}"] = trace_distance(data["pre"][e, a], data["pre"][e, b])

    # --- delta đặc trưng và w của head thật theo cặp
    deltas, head_w = [], []
    for e, r in enumerate(readouts):
        fbar = data["feat"][e][:, r.used]
        deltas.append(torch.stack([fbar[a] - fbar[b] for a, b in PAIRS]))
        jac = heads[e][0]
        head_w.append(torch.stack([jac[a, r.used] - jac[b, r.used] for a, b in PAIRS]) if affine else None)

    configs = [(f"tree{e}", [e]) for e in range(experts)] + ([("uniform", list(range(experts)))] if experts > 1 else [])
    summary = {"pauli_check_max_err": pauli_err, "affine_heads": affine,
               "readout": {"root_pauli": r0.n_root, "side_terms": r0.n_side}, "modes": {}}
    for e in range(experts):  # eta trên gốc, so với D_root
        inits = [[deltas[e]]] + ([[head_w[e]]] if affine else [])
        eta, _ = eta_sup([readouts[e]], [deltas[e]], inits, True, args.steps, args.lr, device)
        for i, (a, b) in enumerate(PAIRS):
            row = pair_rows[(a, b)]
            row[f"eta_root_t{e}"] = float(eta[i])
            row[f"kappa_root_t{e}"] = float(eta[i]) / max(row[f"D_root_t{e}"], 1e-300)
        log(f"  tree{e}: eta_root done")

    for name, trees in configs:
        rs = [readouts[e] for e in trees]
        ds = [deltas[e] for e in trees]
        inits = [ds] + ([[head_w[e] for e in trees]] if affine else [])
        # Mediant: (A + B)/(C + D) <= max(A/C, B/D) với A/C phần gốc, B/D phần side (độc lập, mẫu số cộng), và đạt
        # được khi đặt một phần bằng 0 -> eta_full = max(eta_root chung các cây, eta_side dạng đóng).
        eta_root, per_init = eta_sup(rs, ds, inits, True, args.steps, args.lr, device)
        eta_side = side_eta(rs, ds)
        eta = eta_root if eta_side is None else torch.maximum(eta_root, eta_side)
        mode_info = {"eta_init_gap_max": float((per_init.max(1).values - per_init.min(1).values).max()),
                     "pairs_side_dominates": 0 if eta_side is None else int((eta_side > eta_root).sum())}
        scale = 1.0 / len(trees)
        z = data["expert_logits"][:, trees].mean(dim=1)
        if affine:
            hw = [h * scale for h in (head_w[e] for e in trees)]
            mvals = op_norm(rs, hw, False).double()
            mu_affine = 0.5 * sum((w * d).sum(1) for w, d in zip(hw, ds))
        for i, (a, b) in enumerate(PAIRS):
            row = pair_rows[(a, b)]
            row[f"eta_full_{name}"] = float(eta[i])
            row[f"eta_rootjoint_{name}"] = float(eta_root[i])
            row[f"eta_side_{name}"] = float('nan') if eta_side is None else float(eta_side[i])
            ta = z[labels == a, a] - z[labels == a, b]
            tb = z[labels == b, b] - z[labels == b, a]
            mu = 0.5 * (ta.mean() + tb.mean()).item()
            row[f"mu_{name}"] = mu
            if not affine:
                continue
            m = float(mvals[i])
            row[f"M_{name}"] = m
            row[f"mu_over_M_{name}"] = mu / m
            row[f"head_eff_{name}"] = (mu / m) / max(float(eta[i]), 1e-300)
            row[f"mu_affine_err_{name}"] = abs(mu - float(mu_affine[i]))
            worst, violations = 0.0, 0
            for gt in GAMMA_GRID:
                gamma = gt * m
                q = max((ta < gamma).double().mean().item(), (tb < gamma).double().mean().item())
                bound = 2 / 3 * max(gt - mu / m, 0.0) / (gt + 1)
                worst = max(worst, bound)
                violations += int(q < bound - 1e-12)
            row[f"qbound_max_{name}"] = worst
            row[f"qbound_violations_{name}"] = violations
        if affine:
            mode_info["mu_affine_err_max"] = max(pair_rows[p][f"mu_affine_err_{name}"] for p in PAIRS)
            mode_info["qbound_violations"] = sum(pair_rows[p][f"qbound_violations_{name}"] for p in PAIRS)
            mode_info["mu_over_M_le_eta_violations"] = sum(
                pair_rows[p][f"mu_over_M_{name}"] > pair_rows[p][f"eta_full_{name}"] * (1 + 1e-5) + 1e-9 for p in PAIRS)
        summary["modes"][name] = mode_info
        log(f"  {name}: eta_full done")

    # --- accuracy, nhầm lẫn, margin, Kendall tau, R_gamma
    outputs = {f"tree{e}": data["expert_logits"][:, e] for e in range(experts)}
    if experts > 1:
        outputs["uniform"] = data["expert_logits"].mean(dim=1)
    outputs["soft"] = data["soft"]
    margins = {}
    for name, z in outputs.items():
        pred = z.argmax(dim=1)
        conf = confusion(pred, labels)
        info = summary["modes"].setdefault(name, {})
        info["accuracy_pct"] = round(100.0 * conf.diagonal().sum().item() / labels.numel(), 4)
        info["confusion"] = conf.tolist()
        margin, comp = multiclass_margin(z, labels)
        info["margin_quantiles"] = quantiles(margin)
        info["margin_below_0_pct"] = round(100.0 * (margin < 0).double().mean().item(), 4)
        margins[f"margin_{name}"] = margin.float().numpy()
        errors = [int(conf[a, b] + conf[b, a]) for a, b in PAIRS]
        for i, p in enumerate(PAIRS):
            pair_rows[p][f"errors_{name}"] = errors[i]
        key = f"eta_full_{name}" if name != "soft" else ("eta_full_uniform" if experts > 1 else "eta_full_tree0")
        info["kendall_tau_eta_vs_errors"] = kendall_tau_b([pair_rows[p][key] for p in PAIRS], errors)
        info["tau_uses"] = key
        if name.startswith("tree"):
            e = int(name[4:])
            for q in ("D_root", "kappa_root", "eta_root"):
                info[f"kendall_tau_{q}_vs_errors"] = kendall_tau_b([pair_rows[p][f"{q}_t{e}"] for p in PAIRS], errors)
        if name != "soft" and affine:
            mm = torch.zeros(CLASSES, CLASSES, dtype=torch.float64)
            mus = torch.zeros_like(mm)
            for a, b in PAIRS:
                mm[a, b] = mm[b, a] = pair_rows[(a, b)][f"M_{name}"]
                mus[a, b] = mus[b, a] = pair_rows[(a, b)][f"mu_over_M_{name}"]
            m_comp = mm[labels, comp]
            norm_margin = margin / m_comp
            margins[f"margin_over_M_{name}"] = norm_margin.float().numpy()
            info["margin_over_M_quantiles"] = quantiles(norm_margin)
            ref_m = float(np.median([pair_rows[p][f"M_{name}"] for p in PAIRS]))
            rg = []
            for gt in GAMMA_GRID:
                gamma = gt * ref_m
                emp = (margin < gamma).double().mean().item()
                bound = 0.0
                for a, b in PAIRS:
                    g_ab = gamma / mm[a, b].item()
                    q = 2 / 3 * max(g_ab - mus[a, b].item(), 0.0) / (g_ab + 1)
                    bound = max(bound, min(prior[a].item(), prior[b].item()) * q)
                rg.append({"gamma_over_medianM": gt, "gamma": gamma, "R_gamma": emp, "lower_bound": bound,
                           "violated": emp < bound - 1e-12})
            info["R_gamma"] = rg
            info["R_gamma_violations"] = sum(r["violated"] for r in rg)
    gates = data["gates"]
    summary["gates_mean"] = gates.mean(0).tolist()
    for e in range(experts):
        summary.setdefault("trees", {})[f"tree{e}"] = {
            "D_root_mean": float(np.mean([pair_rows[p][f"D_root_t{e}"] for p in PAIRS])),
            "D_pre_mean": float(np.mean([pair_rows[p][f"D_pre_t{e}"] for p in PAIRS])),
            "kappa_root_mean": float(np.mean([pair_rows[p][f"kappa_root_t{e}"] for p in PAIRS])),
            "kappa_root_le_1_violations": int(sum(pair_rows[p][f"kappa_root_t{e}"] > 1 + 1e-9 for p in PAIRS)),
            "min_pair_D_root": min(PAIRS, key=lambda p: pair_rows[p][f"D_root_t{e}"]),
        }
    summary["tau_threshold"] = TAU_THRESHOLD
    return summary, [pair_rows[p] for p in PAIRS], margins


def write_outputs(out_dir: Path, split: str, summary: dict, rows: list, margins: dict) -> None:
    import csv
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"summary_{split}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    keys = list(rows[0].keys())
    with (out_dir / f"pairs_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()})
    np.savez_compressed(out_dir / f"margins_{split}.npz", **margins)


def print_summary(split: str, summary: dict) -> None:
    log(f"===== {split} =====")
    for name, info in summary["modes"].items():
        parts = [f"acc {info.get('accuracy_pct')}%", f"tau(eta,err) {info.get('kendall_tau_eta_vs_errors', float('nan')):+.3f}"]
        if "qbound_violations" in info:
            parts.append(f"qbound viol {info['qbound_violations']}, R_gamma viol {info.get('R_gamma_violations')}, "
                         f"mu/M>eta {info['mu_over_M_le_eta_violations']}, |mu-affine| {info['mu_affine_err_max']:.2e}")
        log(f"  {name:8s} " + "; ".join(parts))
    for name, info in summary.get("trees", {}).items():
        log(f"  {name}: mean D_root {info['D_root_mean']:.4f}, D_pre {info['D_pre_mean']:.4f}, "
            f"kappa_root {info['kappa_root_mean']:.3f}, min-D pair {info['min_pair_D_root']}")


# ----------------------------------------------------------------------------------------------------------------
def make_loader(dataset: str, root: str, split: str, split_seed: int, limit: int, batch: int, device):
    from qcnn.data import image_transform, load_dataset, split_indices  # torchvision chỉ cần khi có dữ liệu
    validation, train = split_indices(dataset, split_seed)
    indices = train if split == "train" else validation
    if limit > 0:
        indices = indices[:limit]
    base = load_dataset(dataset, root, True, image_transform(dataset))  # không aug
    return DataLoader(Subset(base, indices), batch_size=batch, shuffle=False, num_workers=0,
                      pin_memory=device.type == "cuda")


def closed_form_test(args, device) -> float:
    """eta với tập đọc ra chỉ có Bloch 8 qubit gốc: đúng bằng (1/2) max_q ||Delta n_q|| (dạng đóng)."""
    from qcnn.layers.pauli import PauliFeatures
    r = Readout(torch.arange(3 * FINAL_QUBITS), 0, PauliFeatures(FINAL_QUBITS))
    d = torch.randn(6, 3 * FINAL_QUBITS, dtype=torch.float64)
    exact = 0.5 * d.reshape(6, 3, FINAL_QUBITS).norm(dim=1).max(dim=1).values
    eta, _ = eta_sup([r], [d], [[d]], True, max(args.steps, 150), args.lr, device)
    gap = float(((exact - eta) / exact).abs().max())
    log(f"closed-form eta check (Bloch only): max relative gap {gap:.2e}")
    return gap


def self_test(args) -> None:
    torch.manual_seed(0)
    device = torch.device(args.device)
    if closed_form_test(args, device) > 5e-3:
        log("SELF_TEST closed form: FAIL")
        raise SystemExit(1)
    for head in ("samebasis", "nocorr"):
        model = MoEQCNN(expert_head=head, router="quantum")
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.3 * torch.randn_like(p))
        model.to(device).eval()
        images = torch.rand(64, 1, 28, 28)
        labels = torch.arange(64) % CLASSES
        loader = DataLoader(TensorDataset(images, labels), batch_size=16)
        data = collect(model, loader, device)
        summary, rows, margins = analyse(model, data, args, device)
        print_summary(f"self-test {head}", summary)
        ok = summary["pauli_check_max_err"] < 1e-4
        for name, info in summary["modes"].items():
            if "qbound_violations" in info:
                ok &= info["qbound_violations"] == 0 and info["R_gamma_violations"] == 0
                ok &= info["mu_over_M_le_eta_violations"] == 0 and info["mu_affine_err_max"] < 1e-4
        ok &= all(t["kappa_root_le_1_violations"] == 0 for t in summary["trees"].values())
        log(f"SELF_TEST {head}: {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit(1)
    log("SELF_TEST_DONE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="model_best_val_acc.pt của run MoEQCNN")
    parser.add_argument("--data-root", default="./mnist_data")
    parser.add_argument("--splits", default="train,val", help="train (50k sạch, không aug), val (10k)")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = cả split")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=400, help="bước Adam khi tính eta")
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default=None, help="mặc định runs/bound/<tên run>_<tên checkpoint>")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        args.steps = min(args.steps, 40)
        self_test(args)
        return
    if not args.checkpoint:
        parser.error("--checkpoint is required (or --self-test)")
    path = Path(args.checkpoint).resolve()
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(state["config"]["args"])
    model = build_model(cfg)
    model.load_state_dict(state["model_state_dict"])
    device = torch.device(args.device)
    model.to(device).eval()
    dataset = cfg.get("dataset", "mnist")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / "bound" / f"{path.parent.name}_{path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"checkpoint": str(path), "epoch": state.get("epoch"), "dataset": dataset,
            "expert_head": cfg.get("expert_head"), "router": cfg.get("router"), "mix": model.mix, "orders": list(model.orders),
            "side_level": model.side_level, "split_seed": cfg.get("split_seed", 20260911),
            "free_params": model.count_parameters().get("total_free"), "steps": args.steps, "lr": args.lr,
            "max_samples": args.max_samples, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"Loaded {path} (epoch {meta['epoch']}, head {meta['expert_head']}, router {meta['router']}, "
        f"FREE {meta['free_params']}); device {device}; out {out_dir}")
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        loader = make_loader(dataset, args.data_root, split, meta["split_seed"], args.max_samples,
                             args.batch_size, device)
        log(f"{split}: {len(loader.dataset)} images")
        data = collect(model, loader, device)
        summary, rows, margins = analyse(model, data, args, device)
        summary["meta"] = meta
        write_outputs(out_dir, split, summary, rows, margins)
        print_summary(split, summary)
    (out_dir / "status.txt").write_text("ALL_DONE " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
    log("ALL_DONE")


if __name__ == "__main__":
    main()
