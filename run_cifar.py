"""Split CIFAR-100 nhi phan, chuoi dai, theo Chen & Zhang (arXiv 2511.17228, Exp. 2).

Doi chieu voi src/cifar.py cua tac gia (github.com/sxzgroup/quantum-plasticity):
anh xam 32x32 -> vector 1024 chuan hoa L2; moi task 2 lop ngau nhien, 1000 anh train, 200 anh test;
Adam, 5 epoch, batch 128, KHONG reset optimizer giua cac task, khong anh cu, khong weight decay.
Nhom model (cac seed va bien the trong nhom chay chung mot luot tinh, tham so doc lap):
  qnn : 'qnn' (logit [z,-z], z = <Z> qubit cuoi, nhu bai) va 'qnn_head' (cung mach, <Z> 10 qubit -> Linear(10,2))
  free: cung mach va cung khoi tao voi 'qnn' nhung moi cong la ma tran phuc 4x4 tu do (KHONG unitary), 8.640 so thuc.
        'free' logit [z,-z] voi z = <psi|Z|psi>; 'free_norm' chia them cho <psi|psi> nen z van trong [-1,1]
  uni : tach nguyen nhan. Cung mach, cung khoi tao, cung ma tran phuc 4x4 (8.640 so thuc), dau ra chia <psi|psi>:
        'free_norm' khong rang buoc; 'free_proj' sau moi buoc Adam keo ve ma tran unitary gan nhat;
        'free_fro' sau moi buoc dua chuan Frobenius cua moi cong ve 2 (do lon co dinh, van khong unitary).
        'clip_c' sau moi buoc kep gia tri ky di cua moi cong vao [c^-1/2, c^1/2] (khong unitary, do meo toi da c);
        'spec_c' giu nguyen pho gia tri ky di khong phang (do meo dung bang c, kieu COET), khoi tao = cong unitary x ma tran duong;
        'rescue' tu do, tu task --switch tro di keo ve unitary moi buoc; 'rescue1' chi keo mot lan tai --switch;
        'release' keo ve unitary toi --switch roi tha tu do.
        'sep_L' cong tu do + phat L khi cac anh trong batch bi don lai: L * relu(log(S_vao / S_ra)), S = 1 - TB |<psi_i|psi_j>|^2.
        S_vao la do tach cua chinh cac anh dau vao = dung muc ma mach unitary giu duoc, nen phat bang 0 khi khong bi don.
        Ghep them vao rang buoc khac bang dau +: 'spec_2+sep_1' (do meo dung bang 2 nhung cam don),
        'clip_1.1+merge_1' (meo toi da 1,1 nhung ep don toi S_ra = 1e-3 * S_vao).
        Trang thai duoc chuan hoa sau moi lop: ham so khong doi, chi tranh tran/can so (nan)
  mlpo, mlpo4, cnno: mang co dien cung kien truc mlp / mlp4 / cnn, moi bien the cung khoi tao truc giao, cung do lon:
        'free' tu do; 'fro' khoa chuan Frobenius cua tung ma tran than; 'orth' than truc giao cung (keo ve sau moi buoc),
        head tu do; 'orth_all' ca head cung truc giao
--dataset fashion: Fashion-MNIST, 2 lop ngau nhien + hoan vi pixel moi o moi task (500 anh train, 100 test moi lop)
  cnn : CNN 3 lop conv 3x3 stride 2 (8-16-16 kenh) + Linear, 4.082 tham so, dau vao nhan 32
  mlp : MLP 1024-256-256-2 nhu bai
  mlp4: MLP 1024-4-2, 4.110 tham so, ngang QNN 30 lop (4.050)
"""
import argparse, csv, json, math, os, pickle, time
import numpy as np
import torch

N, D = 10, 1024


# ---------- du lieu ----------
def load_cifar(root, dev):
    d = os.path.join(root, 'cifar-100-python')
    if not os.path.isdir(d):
        import torchvision
        torchvision.datasets.CIFAR100(root, train=True, download=True)
    out = []
    for part in ('train', 'test'):
        with open(os.path.join(d, part), 'rb') as f:
            raw = pickle.load(f, encoding='latin1')
        x = raw['data'].reshape(-1, 3, D).astype(np.float32) / 255.0
        g = 0.2989 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        g = np.floor(np.clip(g * 255.5, 0, 255)) / 255.0      # tf.image.rgb_to_grayscale tra ve uint8
        g = (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
        y = np.array(raw['fine_labels'])
        per = np.stack([np.where(y == c)[0] for c in range(100)])
        out.append((torch.tensor(g, device=dev), torch.tensor(per, device=dev)))
    return out


def load_fashion(path, dev):
    f, out = np.load(path), []                                 # x_train (10,500,28,28), x_test (10,100,28,28) uint8
    for k in ('x_train', 'x_test'):
        x = np.pad(f[k], ((0, 0), (0, 0), (2, 2), (2, 2))).reshape(-1, D).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
        out.append((torch.tensor(x, device=dev), torch.arange(len(x), device=dev).view(10, -1)))
    return out


def make_pairs(seed, n, n_class=100):
    r = np.random.RandomState(seed)                            # seed 42: dung day task cua code goc
    return np.stack([r.choice(n_class, 2, replace=False) for _ in range(n)])


# ---------- mach ----------
def su4_generators(dev):
    p = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    g = [np.kron(p[a], p[b]) for a in range(4) for b in range(4) if a + b]
    return torch.tensor(np.stack(g), dtype=torch.complex64, device=dev)


def kron(a, b):
    m, n = a.shape[-1], b.shape[-1]
    return torch.einsum('...ab,...cd->...acbd', a, b).reshape(*a.shape[:-2], m * n, m * n)


class QNN:
    eps = 1e-8
    renorm = False

    def __init__(self, kinds, seeds, depth, dev):
        self.depth, self.gen = depth, su4_generators(dev)
        z = [[1 - 2 * ((i >> (N - 1 - q)) & 1) for q in range(N)] for i in range(D)]
        self.z = torch.tensor(z, dtype=torch.float32, device=dev)
        self.is_head = torch.tensor([k == 'qnn_head' for k in kinds], device=dev)
        th, w = [], []
        for s in seeds:                                        # cung seed -> cung mach ban dau
            g = torch.Generator().manual_seed(s)
            th.append(torch.rand(depth, 9, 15, generator=g) * 2 * math.pi)
            lim = math.sqrt(6 / (N + 2))
            w.append(torch.rand(N, 2, generator=g) * 2 * lim - lim)
        self.params = {'theta': torch.stack(th).to(dev), 'w': torch.stack(w).to(dev),
                       'b': torch.zeros(len(seeds), 2, device=dev)}
        self.body, self.head = ['theta'], ['w']

    def unitary(self, theta):
        h = torch.einsum('mlgi,iab->mlgab', theta.to(torch.complex128), self.gen.to(torch.complex128))
        # exp tinh bang complex128: goc lon dan qua cac task, complex64 lam cong mat unitary
        return torch.matrix_exp(-1j * h).to(torch.complex64)

    def state(self, theta, x):
        return self.run(self.unitary(theta), x)

    def run(self, u, x):
        M, B = x.shape[:2]
        u = u.transpose(-1, -2)                                # dung dang psi @ U^T
        g = u.unbind(2)                                        # 0-4: cap chan; 5-8: cap le
        ua, ub = kron(kron(g[0], g[1]), g[2]).unbind(1), kron(g[3], g[4]).unbind(1)
        uc, ud = kron(g[5], g[6]).unbind(1), kron(g[7], g[8]).unbind(1)
        p = x.to(torch.complex64)
        for l in range(self.depth):
            p = torch.bmm(p.reshape(M, B * 64, 16), ub[l]).view(M, B, 64, 16)
            p = torch.bmm(p.transpose(2, 3).reshape(M, B * 16, 64), ua[l])
            p = p.view(M, B, 8, 2, 2, 16, 2).permute(0, 1, 3, 4, 5, 6, 2)      # q9 q0 q1234 q5 q678
            p = torch.bmm(p.reshape(M, B * 64, 16), ud[l]).view(M, B, 4, 16, 16)
            p = torch.bmm(p.transpose(3, 4).reshape(M, B * 64, 16), uc[l])     # q9 q0 q5678 q1234
            p = p.view(M, B, 2, 2, 16, 16).permute(0, 1, 3, 5, 4, 2)
            if self.renorm:                                    # he so khong anh huong dau ra da chuan hoa -> detach dung
                p = p.reshape(M, B, D)
                p = p / torch.linalg.vector_norm(p.detach(), dim=-1, keepdim=True)
        return p.reshape(M, B, D)

    def forward(self, p, x, sel=None):
        s = self.state(p['theta'], x)
        z = (s.real ** 2 + s.imag ** 2) @ self.z
        head = self.is_head if sel is None else self.is_head[sel]
        plain = torch.stack([z[..., -1], -z[..., -1]], -1)
        lin = torch.bmm(z, p['w']) + p['b'][:, None]
        return torch.where(head[:, None, None], lin, plain)


def base_kind(k):
    return 'free_norm' if k[:4] == 'sep_' else k.split('+')[0]


def spread(s):
    """1 - TB |<psi_i|psi_j>|^2 tren cac cap anh khac nhau; s: (M, B, D) da chuan hoa."""
    f, B = (s @ s.mH).abs() ** 2, s.shape[1]
    return 1 - (f.sum((1, 2)) - f.diagonal(dim1=1, dim2=2).sum(1)) / (B * (B - 1))


class FreeQNN(QNN):
    def __init__(self, kinds, seeds, depth, dev):
        ex = [k if k[:4] == 'sep_' else (k.split('+') + [''])[1] for k in kinds]
        self.pen = torch.tensor([float(e.split('_')[1]) if e else 0. for e in ex], device=dev)
        self.is_merge = torch.tensor([e[:5] == 'merge' for e in ex], device=dev)
        self.pi = [i for i, e in enumerate(ex) if e]
        kinds = [base_kind(k) for k in kinds]
        super().__init__(['qnn'] * len(kinds), seeds, depth, dev)
        self.is_norm = torch.tensor([k != 'free' for k in kinds], device=dev)
        self.renorm = 'free' not in kinds
        self.proj = [i for i, k in enumerate(kinds) if k == 'free_proj']
        self.fro = [i for i, k in enumerate(kinds) if k == 'free_fro']
        self.kinds, u = kinds, self.unitary(self.params['theta'])
        self.sv = [i for i, k in enumerate(kinds) if k[:5] in ('clip_', 'spec_')]
        if self.sv:
            c = torch.tensor([float(kinds[i][5:]) for i in self.sv], dtype=torch.float64, device=dev).log()[:, None, None, None]
            self.logs = c * torch.linspace(-0.5, 0.5, 4, dtype=torch.float64, device=dev)       # tang dan, nhu eigh
            self.is_spec = torch.tensor([kinds[i][:5] == 'spec_' for i in self.sv], device=dev)[:, None, None, None]
            for j, i in enumerate(self.sv):
                if kinds[i][:5] == 'spec_':                    # V ngau nhien theo seed: W0 = U0 V S V^+
                    g = torch.Generator().manual_seed(90000 + seeds[i])
                    v = torch.linalg.qr(torch.randn(depth, 9, 4, 4, dtype=torch.complex128, generator=g))[0].to(dev)
                    u[i] = (u[i].to(torch.complex128) @ (v * self.logs[j].exp()) @ v.mH).to(torch.complex64)
        self.params = {'W': torch.view_as_real(u).contiguous().clone()}
        self.body, self.head = ['W'], []

    def forward(self, p, x, sel=None):
        s = self.run(torch.view_as_complex(p['W']), x)
        self.last = s
        pr = s.real ** 2 + s.imag ** 2
        z = pr @ self.z[:, -1]
        nz = self.is_norm if sel is None else self.is_norm[sel]
        z = z / torch.where(nz[:, None], pr.sum(-1), torch.ones_like(z))
        return torch.stack([z, -z], -1)

    def penalty(self, x):
        """Phat tren trang thai cuoi cua batch vua tinh (self.last); 0 o cac model khong dat phat."""
        i, out = self.pi, torch.zeros(len(self.pen), device=x.device)
        s = self.last[i]
        s = s / torch.linalg.vector_norm(s, dim=-1, keepdim=True)
        a, b = spread(x[i]).clamp_min(1e-6).log(), spread(s).clamp_min(1e-6).log()
        g = torch.where(self.is_merge[i], b - a + math.log(1e3), a - b)
        out[i] = self.pen[i] * torch.relu(g)
        return out

    @torch.no_grad()
    def start_task(self, t, switch):
        self.proj = [i for i, k in enumerate(self.kinds) if k == 'free_proj' or (k == 'rescue' and t >= switch) or (k == 'release' and t < switch)]
        now = [i for i, k in enumerate(self.kinds) if k in ('rescue', 'rescue1') and t == switch]
        if now:                                                # cong da meo nhieu: dung SVD, khong dung Newton-Schulz
            W = self.params['W']
            u, _, vh = torch.linalg.svd(torch.view_as_complex(W[now]).to(torch.complex128))
            W[now] = torch.view_as_real((u @ vh).to(torch.complex64)).contiguous()

    @torch.no_grad()
    def after_step(self):
        W = self.params['W']
        if self.sv:                                            # sua gia tri ky di qua tri rieng cua W^+ W
            w = torch.view_as_complex(W[self.sv]).to(torch.complex128)
            lam, v = torch.linalg.eigh(w.mH @ w)
            ls = 0.5 * lam.clamp_min(1e-24).log()
            new = torch.where(self.is_spec, self.logs, torch.minimum(torch.maximum(ls, self.logs[..., :1]), self.logs[..., -1:]))
            W[self.sv] = torch.view_as_real((w @ (v * (new - ls).exp()[..., None, :]) @ v.mH).to(torch.complex64))
        if self.proj:                                          # Newton-Schulz: hoi tu ve thua so unitary cua phan tich cuc
            w = torch.view_as_complex(W[self.proj]).to(torch.complex128)
            for _ in range(4):
                w = 1.5 * w - 0.5 * w @ (w.mH @ w)
            W[self.proj] = torch.view_as_real(w.to(torch.complex64))
        if self.fro:
            w = W[self.fro]
            W[self.fro] = w * (2 / w.flatten(3).norm(dim=-1))[..., None, None, None]


class CNN:
    eps = 1e-7

    def __init__(self, seeds, dev):
        self.params, gens = {}, [torch.Generator().manual_seed(s) for s in seeds]
        def glorot(shape, fan):
            lim = math.sqrt(6 / fan)
            return torch.stack([torch.rand(shape, generator=g) * 2 * lim - lim for g in gens]).to(dev)
        for i, (a, b) in enumerate([(1, 8), (8, 16), (16, 16)]):
            self.params[f'C{i}'] = glorot((b, a, 3, 3), 9 * (a + b))
            self.params[f'B{i}'] = torch.zeros(len(seeds), b, device=dev)
        self.params['H'], self.params['BH'] = glorot((256, 2), 258), torch.zeros(len(seeds), 2, device=dev)
        self.body, self.head = ['C0', 'C1', 'C2'], ['H']

    def features(self, p, x):
        M, B = x.shape[:2]
        h = 32 * x.transpose(0, 1).reshape(B, M, 32, 32)       # moi model la mot nhom kenh
        for i in range(3):
            h = torch.relu(torch.nn.functional.conv2d(h, p[f'C{i}'].flatten(0, 1), p[f'B{i}'].flatten(), 2, 1, groups=M))
        return h.reshape(B, M, 256).transpose(0, 1)

    def forward(self, p, x, sel=None):
        return torch.baddbmm(p['BH'][:, None], self.features(p, x), p['H'])


class MLP:
    eps = 1e-7                                                 # mac dinh cua Keras

    def __init__(self, sizes, seeds, dev):
        self.L, self.params = len(sizes) - 1, {}
        gens = [torch.Generator().manual_seed(s) for s in seeds]
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            lim = math.sqrt(6 / (a + b))
            self.params[f'W{i}'] = torch.stack([torch.rand(a, b, generator=g) * 2 * lim - lim for g in gens]).to(dev)
            self.params[f'B{i}'] = torch.zeros(len(seeds), b, device=dev)
        self.body, self.head = [f'W{i}' for i in range(self.L - 1)], [f'W{self.L - 1}']

    def features(self, p, x):
        for i in range(self.L - 1):
            x = torch.relu(torch.baddbmm(p[f'B{i}'][:, None], x, p[f'W{i}']))
        return x

    def forward(self, p, x, sel=None):
        i = self.L - 1
        return torch.baddbmm(p[f'B{i}'][:, None], self.features(p, x), p[f'W{i}'])


def as_wide(w):
    """(M, ...) -> (M, r, c) voi r <= c: conv thanh (kenh ra, kenh vao * 9), ma tran cao thi xoay lai."""
    v = w.flatten(2)
    return v if v.shape[1] <= v.shape[2] else v.transpose(1, 2)


def polar(w, it=14):
    """Newton-Schulz cho hang truc giao; chia can tren cua chuan pho truoc nen luon hoi tu."""
    w = w / torch.linalg.matrix_norm(w @ w.mT, float('inf')).sqrt()[:, None, None]
    for _ in range(it):
        w = 1.5 * w - 0.5 * (w @ w.mT) @ w
    return w


class Constrained:
    """Boc MLP / CNN: cung khoi tao truc giao (chuan Frobenius = chuan Glorot ban dau), khac nhau o rang buoc."""
    def __init__(self, net, kinds, dev):
        self.net, self.params, self.body, self.head, self.eps = net, net.params, net.body, net.head, net.eps
        self.forward, self.features = net.forward, net.features
        k = lambda *names: [i for i, q in enumerate(kinds) if q in names]
        self.rule = {n: (k('orth', 'orth_all') if n in net.body else k('orth_all'), k('fro') if n in net.body else [], None)
                     for n in net.body + net.head}
        for n, (o, f, _) in self.rule.items():
            w = self.params[n]
            fro = w.flatten(1).norm(dim=1)
            q = as_wide(w)
            self.rule[n] = (o, f, fro)
            self.set(n, list(range(len(kinds))), polar(q.double(), 40).float() * (fro / math.sqrt(q.shape[1]))[:, None, None])

    @torch.no_grad()
    def set(self, n, idx, q):
        w = self.params[n]
        flat = w[idx].flatten(2)
        w[idx] = (q if flat.shape == q.shape else q.transpose(1, 2)).reshape(w[idx].shape)

    @torch.no_grad()
    def after_step(self):
        for n, (o, f, fro) in self.rule.items():
            w = self.params[n]
            if o:
                q = as_wide(w[o])
                self.set(n, o, polar(q) * (fro[o] / math.sqrt(q.shape[1]))[:, None, None])
            if f:
                w[f] = w[f] * (fro[f] / w[f].flatten(1).norm(dim=1)).view(-1, *[1] * (w.dim() - 1))


# ---------- do ----------
def lech_unitary(model, m):
    """Trung binh qua cac cong cua ||W^+ W - I||_F; mach unitary = 0."""
    if 'W' not in model.params:
        return 0.0
    w = torch.view_as_complex(model.params['W'][m].detach())
    return float(torch.linalg.matrix_norm(w.mH @ w - torch.eye(4, device=w.device)).mean())


@torch.no_grad()
def do_sup(model, m, x):
    """fid_out: TB |<psi_i|psi_j>|^2 giua cac trang thai cuoi cua 64 anh (1 = moi anh thanh mot trang thai).
    log_kappa: TB log10(sigma_max/sigma_min) cua cac cong (unitary = 0)."""
    if not isinstance(model, QNN):                            # co dien: cos^2 giua dac trung truoc head; meo cua ma tran than
        s = model.features({k: v[m:m + 1] for k, v in model.params.items()}, x[None])[0].double()
        s = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        f, K, lk = (s @ s.T) ** 2, len(s), []
        for k in model.body:
            q = as_wide(model.params[k][m:m + 1])[0].double()
            ev = torch.linalg.eigvalsh(q @ q.T).clamp_min(1e-30)
            lk.append(0.5 * float((ev[-1] / ev[0]).log10()))
        return dict(fid_out=float((f.sum() - f.diagonal().sum()) / (K * (K - 1))), log_kappa=sum(lk) / len(lk))
    u = torch.view_as_complex(model.params['W'][m:m + 1]) if 'W' in model.params else model.unitary(model.params['theta'][m:m + 1])
    s = model.run(u.contiguous(), x[None])[0].to(torch.complex128)
    s = s / s.norm(dim=-1, keepdim=True)
    f, K = (s @ s.mH).abs() ** 2, len(s)
    sv = torch.linalg.svdvals(u[0].flatten(0, 1).to(torch.complex128).cpu())
    return dict(fid_out=float((f.sum() - f.diagonal().sum()) / (K * (K - 1))), log_kappa=float((sv[:, 0] / sv[:, -1]).log10().mean()))


def diagnose(model, xp, yp, M):
    """Fisher tren 64 anh co dinh cua task 1; voi 2 lop, grad log p_y = (y - p1) * grad(f1 - f0)."""
    rows, K = [], xp.shape[1]
    norm = lambda keys, m: math.sqrt(sum(float((model.params[k][m].detach() ** 2).sum()) for k in keys))
    for m in range(M):
        rep = {k: v[m:m + 1].detach().expand(K, *v.shape[1:]).clone().requires_grad_() for k, v in model.params.items()}
        f = model.forward(rep, xp[m][:, None], torch.full((K,), m, device=xp.device))[:, 0]
        d = f[:, 1] - f[:, 0]
        gr = torch.autograd.grad(d.sum(), list(rep.values()), allow_unused=True)
        J = torch.cat([g.reshape(K, -1) for g in gr if g is not None], 1)
        p1 = torch.sigmoid(d.detach())
        n2, xi = (J ** 2).sum(1), p1 * (1 - p1)
        if not torch.isfinite(J).all():                        # model da no so: ghi nan, khong lam hong model khac
            rows.append({k: float('nan') for k in ('fim_emp', 'fim_model', 'eff_rank', 'grad_norm', 'norm_body', 'norm_head', 'lech_unitary', 'fid_out', 'log_kappa')})
            continue
        G = (J @ J.T).double() * torch.sqrt(xi[:, None] * xi[None]).double() / K
        ev, tr = torch.linalg.eigvalsh(G), float((xi * n2).mean())
        rows.append(dict(fim_emp=float(((yp[m] - p1) ** 2 * n2).mean()), fim_model=tr,
                         eff_rank=int((ev > 1e-4 * tr).sum()) if tr > 0 else 0,
                         grad_norm=float((((p1 - yp[m])[:, None] * J).mean(0)).norm()),
                         norm_body=norm(model.body, m),
                         norm_head=norm(model.head, m), lech_unitary=lech_unitary(model, m), **do_sup(model, m, xp[m])))
    return rows


@torch.no_grad()
def accuracy(model, x, y, chunk=256):
    out = [model.forward(model.params, x[:, i:i + chunk]).argmax(-1) for i in range(0, x.shape[1], chunk)]
    return (torch.cat(out, 1) == y).float().mean(1).tolist()


def self_check(dev):
    """So mach gop cong voi cach nhan tung cong 1024x1024."""
    q = QNN(['qnn'], [1], 3, dev)
    x = torch.nn.functional.normalize(torch.rand(1, 4, D, device=dev), dim=-1)
    fast, ref = q.state(q.params['theta'], x)[0], x[0].to(torch.complex128)
    I = lambda n: torch.eye(2 ** n, dtype=torch.complex128, device=dev)
    for l in range(3):
        for j in range(9):
            a = 2 * j if j < 5 else 2 * (j - 5) + 1
            h = torch.einsum('i,iab->ab', q.params['theta'][0, l, j].to(torch.complex128), q.gen.to(torch.complex128))
            ref = ref @ torch.kron(torch.kron(I(a), torch.matrix_exp(-1j * h)), I(8 - a)).T
    err = float((fast - ref).abs().max())
    nrm = float((fast.abs() ** 2).sum(-1).sub(1).abs().max())
    print(f'CHECK sai lech {err:.2e}, chuan {nrm:.2e}', flush=True)
    assert err < 1e-5 and nrm < 1e-5


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--group', choices=['qnn', 'free', 'uni', 'cnn', 'mlp', 'mlp4', 'mlpo', 'mlpo4', 'cnno'], required=True)
    a.add_argument('--kinds', default='free_norm,free_proj,free_fro', help='chi dung cho nhom uni, mlpo, cnno')
    a.add_argument('--dataset', choices=['cifar', 'fashion'], default='cifar')
    a.add_argument('--opt', choices=['adam', 'sgd'], default='adam', help='sgd: momentum 0,9')
    a.add_argument('--reset-opt', action='store_true', help='xoa trang thai optimizer o dau moi task')
    a.add_argument('--switch', type=int, default=500, help='task doi che do cua rescue / rescue1 / release')
    a.add_argument('--tasks', type=int, default=500)
    a.add_argument('--lr', type=float, default=0.005)
    a.add_argument('--epochs', type=int, default=5)
    a.add_argument('--batch', type=int, default=128)
    a.add_argument('--depth', type=int, default=30)
    a.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    a.add_argument('--diag-every', type=int, default=5)
    a.add_argument('--ckpt-every', type=int, default=50)
    a.add_argument('--data', required=True)
    a.add_argument('--out', required=True)
    a = a.parse_args()
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    kinds = [k for k in ({'qnn': ['qnn', 'qnn_head'], 'free': ['free', 'free_norm'], 'uni': a.kinds.split(','), 'mlpo': a.kinds.split(','), 'mlpo4': a.kinds.split(','), 'cnno': a.kinds.split(',')}.get(a.group, [a.group])) for _ in a.seeds]
    seeds = a.seeds * (len(kinds) // len(a.seeds))
    M = len(kinds)
    if a.group == 'qnn':
        self_check(dev)
        model = QNN(kinds, seeds, a.depth, dev)
    elif a.group in ('free', 'uni'):
        self_check(dev)
        model = FreeQNN(kinds, seeds, a.depth, dev)
        q, x = QNN(['qnn'] * M, seeds, a.depth, dev), torch.nn.functional.normalize(torch.rand(M, 8, D, device=dev), dim=-1)
        same = [i for i, k in enumerate(kinds) if k[:5] != 'spec_']
        d = float((q.forward(q.params, x) - model.forward(model.params, x)).abs()[same].max()) if same else 0.0
        print(f'CHECK luc khoi tao, cong tu do lech cong unitary {d:.2e}', flush=True)
        assert d < 1e-5
        if a.group == 'uni':                                   # chuan hoa tung lop phai cho cung dau ra va cung gradient
            assert all(k in ('free_norm', 'free_proj', 'free_fro', 'rescue', 'rescue1', 'release') or k[:5] in ('clip_', 'spec_') for k in map(base_kind, kinds))
            w0 = model.params['W'] + 0.05 * torch.randn_like(model.params['W'])
            gr = []
            for flag in (True, False):
                model.renorm, w = flag, w0.clone().requires_grad_()
                f = model.forward({'W': w}, x)
                gr.append((f.detach(), torch.autograd.grad(f[..., 0].sum(), w)[0]))
            model.renorm = True
            e = [float((u - v).abs().max() / v.abs().max()) for u, v in zip(*gr)]
            print(f'CHECK chuan hoa tung lop: lech dau ra {e[0]:.2e}, gradient {e[1]:.2e}', flush=True)
            assert max(e) < 1e-3
        del q, x
    elif a.group in ('mlpo', 'mlpo4', 'cnno'):
        assert set(kinds) <= {'free', 'fro', 'orth', 'orth_all'}
        model = Constrained(CNN(seeds, dev) if a.group == 'cnno' else MLP([D, 256, 256, 2] if a.group == 'mlpo' else [D, 4, 2], seeds, dev), kinds, dev)
    elif a.group == 'cnn':
        model = CNN(seeds, dev)
        print('CNN so tham so', sum(v[0].numel() for v in model.params.values()), flush=True)
    else:
        model = MLP([D, 256, 256, 2] if a.group == 'mlp' else [D, 4, 2], seeds, dev)
    for v in model.params.values():
        v.requires_grad_()
    pl = list(model.params.values())
    opt = torch.optim.Adam(pl, lr=a.lr, eps=model.eps) if a.opt == 'adam' else torch.optim.SGD(pl, lr=a.lr, momentum=0.9)
    json.dump(dict(vars(a), kinds=kinds, model_seeds=seeds), open(os.path.join(a.out, 'config.json'), 'w'), indent=1)

    fashion = a.dataset == 'fashion'
    (Xtr, Ptr), (Xte, Pte) = load_fashion(a.data, dev) if fashion else load_cifar(a.data, dev)
    pairs = {s: make_pairs(s, a.tasks, 10 if fashion else 100) for s in a.seeds}

    def view(x, t):                                            # ham lay anh; fashion: hoan vi pixel rieng cua task t
        if not fashion:
            return x.__getitem__
        q = {s: torch.randperm(D, generator=torch.Generator().manual_seed(s * 70001 + t)) for s in set(seeds)}
        q = torch.stack([q[s] for s in seeds]).to(dev)
        return lambda i: x[i].gather(2, q[:, None].expand(-1, i.shape[1], -1))

    def task(t):
        c = torch.tensor(np.stack([pairs[s][t] for s in seeds]), device=dev)      # (M, 2); lop thu hai = nhan 1
        lab = lambda n: torch.arange(2, device=dev).repeat_interleave(n)[None].expand(M, -1)
        return Ptr[c].reshape(M, -1), lab(500), Pte[c].reshape(M, -1), lab(100)

    i0, y0, _, _ = task(0)
    pr = torch.stack([torch.randperm(1000, generator=torch.Generator().manual_seed(7000 + s))[:64] for s in seeds]).to(dev)
    xp, yp = view(Xtr, 0)(i0.gather(1, pr)), y0.gather(1, pr).float()

    ck, start = os.path.join(a.out, 'last.pt'), 0
    fa, fd = os.path.join(a.out, 'acc.csv'), os.path.join(a.out, 'diag.csv')
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        for k in model.params:
            model.params[k].data.copy_(s['params'][k])
        opt.load_state_dict(s['opt'])
        start = s['task']
        for f in (fa, fd):                                     # bo cac dong sau checkpoint
            r = list(csv.reader(open(f)))
            csv.writer(open(f, 'w', newline='')).writerows([r[0]] + [q for q in r[1:] if int(q[0]) <= start])
        print('RESUME tu task', start, flush=True)
    else:
        csv.writer(open(fa, 'w', newline='')).writerow(['task', 'model', 'seed', 'class0', 'class1', 'test_acc', 'loss_last_epoch'])
        csv.writer(open(fd, 'w', newline='')).writerow(['task', 'model', 'seed', 'train_acc', 'fim_emp', 'fim_model', 'eff_rank', 'grad_norm', 'norm_body', 'norm_head', 'lech_unitary', 'fid_out', 'log_kappa'] + (['sep_in', 'sep_out'] if a.group == 'uni' else []))

    def write_diag(t, tr, x=None):
        sp = [[]] * M
        if a.group == 'uni':                                   # do tach cua 64 anh (32 moi lop) cua task DANG hoc, dau vao va dau ra
            with torch.no_grad():
                x = xp if x is None else x
                model.forward(model.params, x)
                s = model.last.to(torch.complex128)
                sp = torch.stack([spread(torch.nn.functional.normalize(x.double(), dim=-1)), spread(s / torch.linalg.vector_norm(s, dim=-1, keepdim=True))], 1).tolist()
        with open(fd, 'a', newline='') as f:
            for m, r in enumerate(diagnose(model, xp, yp, M)):
                csv.writer(f).writerow([t, kinds[m], seeds[m], tr[m]] + [f'{v:.6g}' for v in list(r.values()) + sp[m]])

    pen = a.group == 'uni' and bool(model.pi)
    if start == 0:
        write_diag(0, [''] * M)                                # task 0 = truoc khi hoc
    t0 = time.time()
    for t in range(start, a.tasks):
        itr, ytr, ite, yte = task(t)
        xtr, xte = view(Xtr, t), view(Xte, t)
        if a.reset_opt:
            opt.state.clear()
        if a.group == 'uni':
            model.start_task(t, a.switch)
        gens = [torch.Generator().manual_seed(s * 100003 + t) for s in seeds]
        n, tot = itr.shape[1], 0
        for ep in range(a.epochs):
            perm = torch.stack([torch.randperm(n, generator=g) for g in gens]).to(dev)
            tot = torch.zeros(M, device=dev)
            for i in range(0, n, a.batch):
                b = perm[:, i:i + a.batch]
                x, y = xtr(itr.gather(1, b)), ytr.gather(1, b)
                f = model.forward(model.params, x)
                ls = (torch.logsumexp(f, -1) - f.gather(2, y[..., None])[..., 0]).mean(1)
                opt.zero_grad(set_to_none=True)
                (ls.sum() + model.penalty(x).sum() if pen else ls.sum()).backward()
                opt.step()
                if a.group in ('uni', 'mlpo', 'mlpo4', 'cnno'):
                    model.after_step()
                tot += ls.detach() * b.shape[1] / n
        tot = tot.tolist()
        if not all(map(math.isfinite, tot)):
            if a.group not in ('free', 'uni') or not any(map(math.isfinite, tot)):
                raise RuntimeError(f'loss khong huu han o task {t + 1}: {tot}')
            print(f'NO_SO task {t + 1}: {tot}', flush=True)
        te = accuracy(model, xte(ite), yte)
        with open(fa, 'a', newline='') as f:
            for m in range(M):
                csv.writer(f).writerow([t + 1, kinds[m], seeds[m], *pairs[seeds[m]][t], f'{te[m]:.4f}', f'{tot[m]:.5f}'])
        if (t + 1) % a.diag_every == 0:
            write_diag(t + 1, [f'{v:.4f}' for v in accuracy(model, xtr(itr), ytr)], xtr(torch.cat([itr[:, :32], itr[:, 500:532]], 1)))
        if (t + 1) % a.ckpt_every == 0 or t + 1 == a.tasks:
            torch.save(dict(task=t + 1, params={k: v.detach() for k, v in model.params.items()}, opt=opt.state_dict()), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
        if (t + 1) % 10 == 0 or t == start:
            sec = (time.time() - t0) / (t + 1 - start)
            print(f'task {t + 1}/{a.tasks} acc ' + ' '.join(f'{v:.3f}' for v in te) +
                  f' | {sec:.2f} s/task, con {sec * (a.tasks - t - 1) / 3600:.2f} h, mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    print('RUN_DONE', a.group, flush=True)


if __name__ == '__main__':
    main()
