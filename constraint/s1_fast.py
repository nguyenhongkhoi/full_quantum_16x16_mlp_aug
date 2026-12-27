"""S1 (encoder qconv4x3 -> 3 cây row/column/morton -> khối 8 qubit -> head samebasis, router lượng tử) viết lại cho nhanh.

Cùng phép tính với qcnn.moe.model.MoEQCNN (kiểm bằng test_equiv.py), nhưng:
  - chạy M model (M seed) cùng lúc: mọi tham số có chiều đầu M;
  - nút cây: áp thẳng siêu toán tử (gộp conv, pool, vết riêng) thay vì nhân từng cổng;
  - khối 8 qubit: dựng ma trận 256x256 một lần mỗi bước, rồi lấy xác suất đo trong 3 hệ trục X, Y, Z.
Nới từng ràng buộc của S1 (mỗi lần một cái, phần còn lại giữ nguyên, khởi tạo trùng S1 cùng seed):
  kappa   1 = cổng unitary (S1); c > 1 = cổng exp(iH) exp(S), tỉ số giá trị kỳ dị lớn / nhỏ nhất luôn < c;
          0 = không chặn (ma trận khả nghịch bất kỳ). Áp cho cây và khối 8 qubit. S khởi tạo 0.
  wide    mỗi nút cây giữ 2 qubit thay vì 1 (tầng cuối vẫn về 1 qubit để khối 8 qubit như cũ).
  unshare mỗi nút của một tầng có cặp cổng riêng (S1: cả tầng dùng chung).
  front   "quantum" (S1, 492 tham số, cửa sổ 7x7) hoặc "deep<C>": 3 lớp conv 3x3 cổ điển, cùng cửa sổ, cùng đầu ra
          (theta, phi); deep6 = 500 tham số.
"""
from __future__ import annotations

import math
import sys
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcnn.core.scan import spatial_permutation  # noqa: E402
from qcnn.layers.gates import cz_signs, grid_edges, rotation_matrices  # noqa: E402
from qcnn.moe.model import MoEQCNN  # noqa: E402

ORDERS = ("row", "column", "morton")
C64 = torch.complex64


def dag(x):
    return x.conj().transpose(-1, -2)


def kron(a, b):
    """(..., p, p) x (..., q, q) -> (..., pq, pq)."""
    out = a[..., :, None, :, None] * b[..., None, :, None, :]
    return out.reshape(*out.shape[:-4], a.shape[-1] * b.shape[-1], a.shape[-1] * b.shape[-1])


def kron_all(gates):
    """(..., n, d, d) -> (..., d^n, d^n)."""
    out = gates[..., 0, :, :]
    for i in range(1, gates.shape[-3]):
        out = kron(out, gates[..., i, :, :])
    return out


def original(seed: int) -> MoEQCNN:
    """Model S1 gốc với đúng khởi tạo của train.py --seed."""
    torch.manual_seed(seed)
    return MoEQCNN(front="qconv4x3", orders=ORDERS, side_level=32, expert_head="samebasis", router="quantum",
                   router_source="encoder", router_grid=(4, 4), router_qubits=8, router_layers=1, router_ansatz="se",
                   router_init_scale=0.01, mix="logits")


def raw2(gate):
    return torch.stack((gate.raw_real.detach(), gate.raw_imag.detach()))


def pack(model: MoEQCNN) -> dict:
    """Tham số của model gốc -> tensor gộp (cây, tầng, ...)."""
    s = torch.stack
    stages = model.front.stages  # qconv4x3: 3 tầng, mỗi tầng 4 lớp cổng
    return {
        "enc_angles": s([t.angles.detach() for t in stages]), "enc_w": s([t.readout.weight.detach() for t in stages]),
        "enc_b": s([t.readout.bias.detach() for t in stages]),
        "tree": s([s([s([raw2(b.conv), raw2(b.pool)]) for b in c.blocks]) for c in model.cores]),
        "rot": s([s([s([raw2(g) for g in l]) for l in c.merge_stage.rotations]) for c in model.cores]),
        "ent": s([s([s([raw2(g) for g in l]) for l in c.merge_stage.entanglers]) for c in model.cores]),
        "reup": s([c.reupload_scale.detach() for c in model.cores]),
        "head_w": s([p.linear.weight.detach() for p in model.projections]),
        "head_b": s([p.linear.bias.detach() for p in model.projections]),
        "r_rot": s([s([raw2(g) for g in l]) for l in model.router.rotations]),
        "r_ent": s([s([raw2(g) for g in l]) for l in model.router.entanglers]),
        "r_scale": model.router.scale.detach(),
    }


def hermitian(raw):
    """(..., 2, d, d) -> (..., d, d): phần Hermite của raw_real + i raw_imag."""
    a = torch.complex(raw[..., 0, :, :], raw[..., 1, :, :])
    return 0.5 * (a + dag(a))


def apply2(state, gate, i, j, n):
    """state (K, R, 2^n), gate (K, 4, 4) trên qubit (i, j); chỉ số cổng = 2 bit_i + bit_j."""
    K, R = state.shape[:2]
    t = state.reshape(K, R, *([2] * n))
    axes = [a for a in range(2, n + 2) if a not in (i + 2, j + 2)]
    order = [0, 1, *axes, i + 2, j + 2]
    moved = t.permute(order)
    out = torch.bmm(moved.reshape(K, -1, 4), gate.transpose(-1, -2)).reshape(moved.shape)
    inv = [0] * len(order)
    for p, a in enumerate(order):
        inv[a] = p
    return out.permute(inv).reshape(K, R, 2 ** n)


class S1Fast(nn.Module):
    def __init__(self, seeds, kappa: float = 1.0, wide: bool = False, unshare: bool = False, front: str = "quantum"):
        super().__init__()
        if kappa != 0 and kappa < 1:
            raise ValueError("kappa: 0 (free) or >= 1")
        if wide and unshare:
            raise ValueError("one constraint at a time")
        self.M, self.E = len(seeds), len(ORDERS)
        self.kappa, self.wide, self.unshare, self.front = kappa, wide, unshare, front
        packed = [pack(original(s)) for s in seeds]
        for name in packed[0]:
            value = torch.stack([p[name] for p in packed]).clone()
            if name.startswith("enc_") and front != "quantum":
                continue
            if name == "tree":  # (M, E, 5, 2 conv/pool, 2 re/im, 4, 4)
                self._make_tree(value, seeds)
                continue
            setattr(self, name, nn.Parameter(value))
        if front != "quantum":
            C = self.channels = int(front[4:])
            weights, bound = [], lambda fan_in: 1 / math.sqrt(fan_in)  # như khởi tạo mặc định của nn.Conv2d
            for s in seeds:
                g = torch.Generator().manual_seed(1000 + s)
                draw = lambda shape, fan: (torch.rand(*shape, generator=g) * 2 - 1) * bound(fan)  # noqa: E731
                weights.append([draw((C, 1, 3, 3), 9), draw((C,), 9), draw((C, C, 3, 3), 9 * C), draw((C,), 9 * C),
                                torch.zeros(2, C, 3, 3), torch.zeros(2)])
            for name, column in zip(("f1w", "f1b", "f2w", "f2b", "f3w", "f3b"), zip(*weights)):
                setattr(self, name, nn.Parameter(torch.stack(column)))
        if kappa != 1:
            self.rot_s = nn.Parameter(torch.zeros_like(self.rot))
            self.ent_s = nn.Parameter(torch.zeros_like(self.ent))
            for k in range(5):
                setattr(self, f"tree{k}_s", nn.Parameter(torch.zeros_like(getattr(self, f"tree{k}"))))
        # ---- hằng số ----
        self.register_buffer("perm", torch.stack([spatial_permutation(16, 16, o) for o in ORDERS]), persistent=False)
        self.register_buffer("cz", cz_signs(9, grid_edges()), persistent=False)
        r = 1 / math.sqrt(2)
        basis = torch.tensor([[[r, r], [r, -r]], [[r, -1j * r], [r, 1j * r]], [[1, 0], [0, 1]]], dtype=C64)
        pauli = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=C64)
        eye = torch.eye(2, dtype=C64)
        ops = [kron_all(torch.stack([pauli[a] if i == q else eye for i in range(3)])) for q in range(3) for a in range(3)]
        # <O> = sum_ij Re(rho_ij O_ji) = sum Re rho_ij Re O_ji - Im rho_ij Im O_ji
        ops = torch.stack(ops).transpose(1, 2).conj()
        self.register_buffer("pauli3", torch.view_as_real(ops.resolve_conj()).reshape(9, 128), persistent=False)
        self.register_buffer("basis16", kron_all(basis[:, None].expand(3, 4, 2, 2)), persistent=False)
        k = torch.arange(256)
        z = torch.stack([1.0 - 2.0 * ((k >> (7 - q)) & 1) for q in range(8)])
        zz = torch.stack([z[i] * z[j] for i, j in combinations(range(8), 2)])
        self.register_buffer("z1", z, persistent=False)
        self.register_buffer("signs", torch.cat((torch.ones(1, 256), z, zz)), persistent=False)  # (37, 256)
        grid = F.pad(torch.arange(256).reshape(16, 16), (1, 1, 1, 1), value=256)  # 256 = ngoài ảnh (góc 0)
        window = torch.stack([grid[i:i + 16, j:j + 16] for i in range(3) for j in range(3)], -1)
        self.register_buffer("window", window.reshape(-1), persistent=False)
        self.last_gates = None
        self.save_memory = False

    def _make_tree(self, value, seeds):
        """tree<k>: (M, E, nút, 2 (conv, pool), 2, 4, 4) hoặc, với wide và k >= 1, (M, E, 1, 1, 2, 16, 16)."""
        for k in range(5):
            nodes = 128 >> k
            if self.wide and k >= 1:
                raws = []
                for s in seeds:
                    g = torch.Generator().manual_seed(2000 + 10 * s + k)
                    raws.append(0.01 * torch.randn(self.E, 1, 1, 2, 16, 16, generator=g))
                raw = torch.stack(raws)
            else:
                raw = value[:, :, k][:, :, None]  # (M, E, 1, 2, 2, 4, 4)
                if self.unshare:
                    raw = raw.expand(-1, -1, nodes, -1, -1, -1, -1)
            setattr(self, f"tree{k}", nn.Parameter(raw.clone()))

    # ---- cổng ----
    def gate(self, name):
        raw = getattr(self, name)
        u = torch.matrix_exp(1j * hermitian(raw))
        if self.kappa == 1:
            return u
        s = hermitian(getattr(self, name + "_s"))
        d = s.shape[-1]
        s = s - torch.eye(d, device=s.device) * (s.diagonal(dim1=-2, dim2=-1).sum(-1).real / d)[..., None, None]
        if self.kappa > 1:  # s không vết: (trị riêng lớn - nhỏ) <= sqrt(2) ||s||_F < log(kappa)
            norm2 = (s.real ** 2 + s.imag ** 2).sum((-1, -2), keepdim=True)
            s = s / torch.sqrt(1 + 2 * norm2 / math.log(self.kappa) ** 2)
        return u @ torch.matrix_exp(s)

    def tree_gate(self, k):
        g = self.gate(f"tree{k}")  # (M, E, nút, 1 hoặc 2, d, d)
        return g[..., 0, :, :] if g.shape[3] == 1 else g[..., 1, :, :] @ g[..., 0, :, :]

    # ---- encoder ----
    def encode(self, x):
        """x (M, B, 1, 16, 16) -> theta, phi (M, B, 256)."""
        M, B = x.shape[:2]
        theta = x.reshape(M, B, 256)
        if self.front != "quantum":
            C = self.channels
            h = x.transpose(0, 1).reshape(B, M, 16, 16)
            h = F.gelu(F.conv2d(h, self.f1w.reshape(M * C, 1, 3, 3), self.f1b.reshape(-1), padding=1, groups=M))
            h = F.gelu(F.conv2d(h, self.f2w.reshape(M * C, C, 3, 3), self.f2b.reshape(-1), padding=1, groups=M))
            h = F.conv2d(h, self.f3w.reshape(2 * M, C, 3, 3), self.f3b.reshape(-1), padding=1, groups=M)
            h = h.reshape(B, M, 2, 256).transpose(0, 1)
            return theta + h[:, :, 0], h[:, :, 1]
        phi = torch.zeros_like(theta)
        for stage in range(self.enc_angles.shape[1]):
            if self.training and self.save_memory:
                theta, phi = checkpoint(self.stage, theta, phi, stage, use_reentrant=False, preserve_rng_state=False)
            else:
                theta, phi = self.stage(theta, phi, stage)
        return theta, phi

    def stage(self, theta, phi, index):
        """Một tầng quanvolution: mạch 9 qubit trên cửa sổ 3x3 của mỗi pixel, đo X, Y, Z, Linear(27, 2)."""
        M, B = theta.shape[:2]
        N = B * 256
        w, f = [F.pad(v, (0, 1)).index_select(2, self.window).reshape(M, N, 9) for v in (theta, phi)]
        c, s = torch.cos(torch.pi * w / 2), torch.sin(torch.pi * w / 2)
        q = torch.stack((torch.complex(c, torch.zeros_like(c)),
                         torch.complex(s * torch.cos(torch.pi * f), s * torch.sin(torch.pi * f))), -1)  # (M, N, 9, 2)
        g = rotation_matrices(self.enc_angles[:, index])  # (M, L, 9, 2, 2)
        q = torch.matmul(q.transpose(1, 2), g[:, 0].transpose(-1, -2)).transpose(1, 2)
        q = q.reshape(M, N, 3, 3, 2)
        t = (q[:, :, :, 0, :, None] * q[:, :, :, 1, None, :]).reshape(M, N, 3, 4, 1) * q[:, :, :, 2, None, :]
        t = t.reshape(M, N, 3, 8).unbind(2)
        state = ((t[0][:, :, :, None] * t[1][:, :, None, :]).reshape(M, N, 64, 1) * t[2][:, :, None, :]).reshape(M, N, 512)
        # Phần còn lại của mạch là một ma trận 512x512 chung cho mọi cửa sổ.
        k8 = kron_all(g.reshape(M, -1, 3, 3, 2, 2))  # (M, L, 3 nhóm, 8, 8)
        u = torch.diag(self.cz).to(C64).expand(M, 512, 512)
        for layer in range(1, g.shape[1]):
            u = self.cz[:, None] * (kron_all(k8[:, layer]) @ u)
        state = torch.bmm(state, u.transpose(1, 2)).reshape(M * N, 512)
        # ma trận mật độ 8x8 của từng nhóm 3 qubit -> X, Y, Z của từng qubit
        blochs = []
        for v in (state.reshape(M * N, 8, 64), state.reshape(M * N, 8, 8, 8).transpose(1, 2).reshape(M * N, 8, 64),
                  state.reshape(M * N, 64, 8).transpose(1, 2)):
            blochs.append(torch.view_as_real(torch.bmm(v, dag(v))).reshape(M * N, 128) @ self.pauli3.T)
        bloch = torch.cat(blochs, 1)  # (M N, 27): X0 Y0 Z0 X1 ...
        o = torch.bmm(bloch.reshape(M, N, 27), self.enc_w[:, index].transpose(1, 2)) + self.enc_b[:, index, None]
        o = o.reshape(M, B, 256, 2)
        return theta + o[..., 0], phi + o[..., 1]

    # ---- cây ----
    def level(self, rho, k):
        """rho (M, E, B, n, D, D) -> (M, E, B, n/2, D', D')."""
        M, E, B, n, D, _ = rho.shape
        g = self.tree_gate(k)  # (M, E, 1 hoặc n/2, D^2, D^2)
        keep = 2 if (not self.wide or k == 4) else 4
        nodes, dim = g.shape[2], D * D
        g = g.reshape(M, E, nodes, keep, dim // keep, dim)
        # siêu toán tử: ra[o, p] = sum_t G[o t, I] vao[I, J] G*[p t, J]
        sup = torch.einsum("menotI,menptJ->menopIJ", g, g.conj()).reshape(M * E * nodes, keep * keep, dim * dim)
        a, b = rho[:, :, :, 0::2], rho[:, :, :, 1::2]
        pair = (a[..., :, None, :, None] * b[..., None, :, None, :]).reshape(M, E, B, n // 2, dim * dim)
        if nodes == 1:
            out = torch.bmm(pair.reshape(M * E, B * (n // 2), dim * dim), sup.transpose(1, 2))
            out = out.reshape(M, E, B, n // 2, keep, keep)
        else:
            out = torch.bmm(pair.transpose(2, 3).reshape(M * E * nodes, B, dim * dim), sup.transpose(1, 2))
            out = out.reshape(M, E, nodes, B, keep, keep).transpose(2, 3)
        tr = out.diagonal(dim1=-2, dim2=-1).sum(-1).real
        return out / tr[..., None, None]

    @staticmethod
    def first_qubit(rho):
        """(..., D, D) -> (..., 2, 2) của qubit đầu trong nút."""
        D = rho.shape[-1]
        if D == 2:
            return rho
        return torch.einsum("...atbt->...ab", rho.reshape(*rho.shape[:-2], 2, D // 2, 2, D // 2))

    @staticmethod
    def bloch(rho):
        """(..., n, 2, 2) -> (..., 3n): X hết, Y hết, Z hết."""
        return torch.cat((2 * rho[..., 0, 1].real, -2 * rho[..., 0, 1].imag, (rho[..., 0, 0] - rho[..., 1, 1]).real), -1)

    def root_matrix(self):
        """(ME, 256 vào, 3, 256 ra): cột đo trong hệ trục X, Y, Z của khối 8 qubit."""
        K = self.M * self.E
        rot = kron_all(self.gate("rot").reshape(K, 4, 2, 4, 2, 2))  # (K, lớp, 2 nửa, 16, 16)
        ent = self.gate("ent").reshape(K, 4, 8, 4, 4)
        u = torch.eye(256, dtype=C64, device=rot.device).expand(K, 256, 256)
        for layer in range(4):
            u = u.reshape(K, 256 * 16, 16) @ rot[:, layer, 1].transpose(-1, -2)
            u = (u.reshape(K, 256, 16, 16).transpose(2, 3).reshape(K, 256 * 16, 16) @ rot[:, layer, 0].transpose(-1, -2))
            u = u.reshape(K, 256, 16, 16).transpose(2, 3).reshape(K, 256, 256)
            for i in range(8):
                u = apply2(u, ent[:, layer, i], i, (i + layer + 1) % 8, 8)
            if self.kappa != 1:  # chỉ đổi hệ số chung (đã chia vết ở cuối), tránh tràn số
                u = u / torch.linalg.vector_norm(u.detach(), dim=(1, 2), keepdim=True)
        b = self.basis16
        v = torch.einsum("krab,xca,xdb->krxcd", u.reshape(K, 256, 16, 16), b, b)
        return v.reshape(K, 256, 3, 256)

    def root(self, rho):
        """rho (M, E, B, 8, 2, 2) -> (M, E, B, 108): X, Y, Z của 8 qubit rồi XX, YY, ZZ của từng cặp."""
        M, E, B = rho.shape[:3]
        K = M * E
        # Đưa quan sát về đầu vào của khối: O_j' = V D_j V^dag (D_j = dấu +-1 của kết quả đo), rồi <O_j> = Tr(rho O_j').
        v = self.root_matrix().transpose(1, 2).reshape(K * 3, 256, 256)  # (K, hệ trục; vào r, ra k), V[r, k] = U_kr
        J = self.signs.shape[0]
        dv = (self.signs.T[:, :, None] * v.conj().transpose(1, 2)[:, :, None, :]).reshape(K * 3, 256, J * 256)
        ops = torch.bmm(v, dv)  # (3K, r, j r') = sum_k U_kr s_j(k) U*_kr'
        ops = torch.view_as_real(ops).reshape(K, 3, 256, J, 512).transpose(2, 3).reshape(K, 3 * J, 256 * 512)
        ra, rb = kron_all(rho[:, :, :, :4]), kron_all(rho[:, :, :, 4:])
        joint = kron(ra, rb).reshape(K, B, 65536)
        joint = torch.view_as_real(joint.conj().resolve_conj()).reshape(K, B, 256 * 512)
        f = torch.bmm(joint, ops.transpose(1, 2)).reshape(M, E, B, 3, J)
        f = f[..., 1:] / f[..., :1]  # chia vết (bằng 1 khi cổng unitary)
        return torch.cat((f[..., :8].flatten(-2), f[..., 8:].transpose(-1, -2).flatten(-2)), -1)

    def router(self, theta, phi):
        M, B = theta.shape[:2]
        cells = F.adaptive_avg_pool2d(torch.stack((theta, phi), 2).reshape(M * B, 2, 16, 16), (4, 4)).reshape(M, B, 2, 16)
        t, f = cells[:, :, 0], cells[:, :, 1]
        c, s = torch.cos(torch.pi * t / 2), torch.sin(torch.pi * t / 2)
        phase = torch.complex(torch.cos(torch.pi * f), torch.sin(torch.pi * f))
        zero = torch.zeros_like(c)
        enc = torch.stack((torch.stack((torch.complex(c, zero), torch.complex(-s, zero)), -1),
                           torch.stack((phase * s, phase * c), -1)), -2)  # (M, B, 16, 2, 2)
        rot = torch.matrix_exp(1j * hermitian(self.r_rot))
        ent = torch.matrix_exp(1j * hermitian(self.r_ent))
        state = torch.zeros(M, B, 16, 16, dtype=C64, device=theta.device)
        state[:, :, 0, 0] = 1
        for r in range(2):
            g = rot[:, None, r] @ enc[:, :, 8 * r:8 * r + 8]
            state = kron_all(g[:, :, :4]) @ state @ kron_all(g[:, :, 4:]).transpose(-1, -2)
            flat = state.reshape(M, B, 256)
            for i in range(8):
                flat = apply2(flat, ent[:, r, i], i, (i + r + 1) % 8, 8)
            state = flat.reshape(M, B, 16, 16)
        prob = (flat.real ** 2 + flat.imag ** 2)
        z = prob @ self.z1[[0, 2, 5]].T  # (e * 8) // 3
        return (z * self.r_scale[:, None]).softmax(-1)

    def tree_input(self, theta, phi):
        """(M, B, 256) -> rho (M, E, B, 256, 2, 2) và góc re-upload (M, E, B, 8)."""
        th = torch.stack([theta[:, :, p] for p in self.perm], 1)
        ph = torch.stack([phi[:, :, p] for p in self.perm], 1)
        c, s = torch.cos(torch.pi * th / 2), torch.sin(torch.pi * th / 2)
        q = torch.stack((torch.complex(c, torch.zeros_like(c)),
                         torch.complex(s * torch.cos(torch.pi * ph), s * torch.sin(torch.pi * ph))), -1)
        rho = q[..., :, None] * q[..., None, :].conj()
        angle = 2 * torch.atan2(s.abs(), c.abs())
        return rho, angle.reshape(*angle.shape[:3], 8, 32).mean(-1)

    def forward(self, x, keep_levels: bool = False):
        """x (M, B, 1, 16, 16) trong [0, 1] -> logit (M, B, 10)."""
        theta, phi = self.encode(x)
        gates = self.router(theta, phi)
        self.last_gates = gates
        rho, angle = self.tree_input(theta, phi)
        levels = [rho] if keep_levels else None
        for k in range(5):
            rho = self.level(rho, k)
            if keep_levels:
                levels.append(rho)
            if rho.shape[3] == 32:
                side = self.bloch(self.first_qubit(rho))
        a = angle * self.reup[:, :, None]
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        ry = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2).to(C64)
        rho = ry @ rho @ ry.transpose(-1, -2)
        feats = torch.cat((self.root(rho), side), -1)  # (M, E, B, 204)
        logits = feats @ self.head_w.transpose(-1, -2) + self.head_b[:, :, None]
        out = (gates.permute(0, 2, 1)[..., None] * logits).sum(1)
        return (out, levels, feats) if keep_levels else out

    def aux(self):
        """Loss cân bằng tải của router, tổng theo M model."""
        return (self.E * self.last_gates.mean(1).pow(2).sum(-1) - 1).sum()

    @torch.no_grad()
    def kappas(self):
        """(M, số cổng) tỉ số giá trị kỳ dị của mọi cổng cây + khối 8 qubit."""
        out = []
        for name in ["rot", "ent"] + [f"tree{k}" for k in range(5)]:
            s = torch.linalg.svdvals(self.gate(name))
            out.append((s[..., 0] / s[..., -1]).reshape(self.M, -1))
        return torch.cat(out, 1)

    def free_parameters(self) -> int:
        """Số bậc tự do thật mỗi model (ma trận d x d: d^2 cho unitary, thêm d^2 - 1 cho phần nới)."""
        total = 0
        for name, p in self.named_parameters():
            count = p[0].numel()
            if name in ("rot", "ent", "r_rot", "r_ent") or name.startswith("tree") and not name.endswith("_s"):
                count //= 2
            elif name.endswith("_s"):
                d = p.shape[-1]
                count = count // (2 * d * d) * (d * d - 1)
            total += count
        return total


class CNNFast(nn.Module):
    """classical_cnn.models.SmallCNN(widths) cho M seed cùng lúc (conv theo nhóm)."""

    def __init__(self, seeds, widths):
        super().__init__()
        from classical_cnn.models import SmallCNN
        nets = []
        for s in seeds:
            torch.manual_seed(s)
            nets.append(SmallCNN(widths=widths))
        self.M, (a, b) = len(seeds), widths
        self.a, self.b = a, b
        s = torch.stack
        core, head = [n.core for n in nets], [n.head for n in nets]
        self.w1, self.b1 = nn.Parameter(s([c[0].weight.detach() for c in core])), nn.Parameter(s([c[0].bias.detach() for c in core]))
        self.w2, self.b2 = nn.Parameter(s([c[4].weight.detach() for c in core])), nn.Parameter(s([c[4].bias.detach() for c in core]))
        for i, width in ((1, a), (2, b)):
            setattr(self, f"g{i}", nn.Parameter(torch.ones(self.M, width)))
            setattr(self, f"o{i}", nn.Parameter(torch.zeros(self.M, width)))
            self.register_buffer(f"mean{i}", torch.zeros(self.M * width))
            self.register_buffer(f"var{i}", torch.ones(self.M * width))
        self.l1w, self.l1b = nn.Parameter(s([h[1].weight.detach() for h in head])), nn.Parameter(s([h[1].bias.detach() for h in head]))
        self.l2w, self.l2b = nn.Parameter(s([h[3].weight.detach() for h in head])), nn.Parameter(s([h[3].bias.detach() for h in head]))

    def norm(self, h, i):
        return F.batch_norm(h, getattr(self, f"mean{i}"), getattr(self, f"var{i}"), getattr(self, f"g{i}").reshape(-1),
                            getattr(self, f"o{i}").reshape(-1), training=self.training, momentum=0.1)

    def forward(self, x, keep_levels: bool = False):
        M, B, a, b = self.M, x.shape[1], self.a, self.b
        h = x.transpose(0, 1).reshape(B, M, 16, 16)
        h = F.conv2d(h, self.w1.reshape(M * a, 1, 3, 3), self.b1.reshape(-1), padding=1, groups=M)
        h1 = F.max_pool2d(F.relu(self.norm(h, 1)), 2)
        h = F.conv2d(h1, self.w2.reshape(M * b, a, 3, 3), self.b2.reshape(-1), padding=1, groups=M)
        h2 = F.max_pool2d(F.relu(self.norm(h, 2)), 2)
        f = h2.reshape(B, M, -1).transpose(0, 1)
        f3 = F.relu(torch.bmm(f, self.l1w.transpose(1, 2)) + self.l1b[:, None])
        out = torch.bmm(f3, self.l2w.transpose(1, 2)) + self.l2b[:, None]
        return (out, [h1.reshape(B, M, -1).transpose(0, 1), f, f3], f3) if keep_levels else out

    def aux(self):
        return 0.0

    def kappas(self):
        return torch.ones(self.M, 1)

    def free_parameters(self) -> int:
        return sum(p[0].numel() for p in self.parameters())
