"""Read-only CPU diagnostics. Numerical bounds for the ideal S1, not interval arithmetic."""
import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST

from step_probe import average_precision, images, load_model, panel


def arr(t):
    return t.detach().cpu().double().numpy()


def generators(model):
    out = {}
    for key, gate in model.named_modules():
        if hasattr(gate, "raw_real"):
            a = (arr(gate.raw_real) + 1j * arr(gate.raw_imag)) * gate.param_scale
            out[key] = (a + a.conj().T) / 2
    return out


def unitary(h):
    s, u = np.linalg.eigh(h)
    return (u * np.exp(1j * s)) @ u.conj().T


def kappa(v, n=40):
    # Pauli tensor T[k,i,j] maps augmented Bloch vectors to output k.
    p = [np.eye(2), np.array([[0, 1], [1, 0]]),
         np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    basis = np.array([[np.kron(i, j) for j in p] for i in p])
    obs = v.conj().T @ basis[1:, 0] @ v
    t = np.einsum('kab,ijba->kij', obs, basis).real / 4
    # Nearest latitude then longitude costs at most pi/n in chord distance.
    # Each Jacobian is 1-Lipschitz in the other Bloch vector by trace contraction.
    a, b = np.meshgrid(np.arange(n+1)*np.pi/n, np.arange(2*n)*np.pi/n)
    r = np.stack([np.ones_like(a), np.sin(a)*np.cos(b),
                  np.sin(a)*np.sin(b), np.cos(a)], -1).reshape(-1, 4)
    eta = [np.linalg.norm(np.einsum('kij,nj->nki', x[:, 1:], r),
                          ord=2, axis=(1, 2)).max() for x in (t, t.transpose(0, 2, 1))]
    return sum(eta), sum(min(1, x+np.pi/n) for x in eta)


def pair(x):
    return x[:, None] - x[None, :]


def bound(old, new):
    h, g = generators(old), generators(new)
    drift = {k: np.linalg.norm(g[k]-h[k], 2) for k in h}
    assert len(drift) >= 222 and old.mix == "logits"
    # Encoder. Pure product trace difference <= sum of the individual angle changes.
    angles = np.zeros(2)
    for a, b in zip(old.front.stages, new.front.stages):
        f = min(2., 9*np.pi*angles.sum()+np.abs(arr(b.angles)-arr(a.angles)).sum())
        w = arr(b.readout.weight)
        angles += (np.abs(w-arr(a.readout.weight)).sum(1) + np.abs(w).sum(1)*f
                   + np.abs(arr(b.readout.bias)-arr(a.readout.bias)))
    leaf = min(2., np.pi*angles.sum())
    print("GATE_MAX", max(drift.values()), "MEDIAN", np.median(list(drift.values())),
          "N", len(drift), "ENCODER", angles, "LEAF", leaf)
    limits, sizes = [], []
    for e, (core, before, after) in enumerate(zip(new.cores, old.projections, new.projections)):
        prefix = f"cores.{e}."
        changes, ks = [leaf], []
        for l in range(len(core.blocks)):
            key = prefix+f"blocks.{l}."
            v = unitary(g[key+"pool"]) @ unitary(g[key+"conv"])
            k = kappa(v)
            ks.append(k)
            eps = 2*(drift[key+"pool"]+drift[key+"conv"])
            changes.append(min(2., changes[-1]*k[1]+eps))
        print("TREE", e, "KAPPA_LO_HI", np.round(ks, 4).tolist(), "D", changes)
        re = arr(core.reupload_scale)
        root = min(2., 8*changes[5] + np.pi*(np.abs(re-arr(old.cores[e].reupload_scale)).sum()
                   + np.abs(re).sum()*angles[0])
                   + 2*sum(x for key, x in drift.items() if key.startswith(prefix+"merge_stage.")))
        w, w0 = pair(arr(after.linear.weight)), pair(arr(before.linear.weight))
        b, b0 = pair(arr(after.linear.bias)), pair(arr(before.linear.bias))
        assert w.shape[-1] == 204
        # Each Pauli expectation has magnitude <=1 and drift <= trace distance.
        limits.append(np.abs(w[..., :108]).sum(-1)*root+np.abs(w[..., 108:]).sum(-1)*changes[3]
                      + np.abs(w-w0).sum(-1)+np.abs(b-b0))
        sizes.append(np.abs(w0).sum(-1)+np.abs(b0))
    # Any two convex combinations differ by at most the old expert range plus expert drift.
    scale = arr(new.router.scale)
    da = (np.abs(scale-arr(old.router.scale))+2*np.abs(scale)).max()
    gamma = np.max(limits, 0)+2*min(1., da)*np.max(sizes, 0)
    return gamma, drift


def gaps(z, y):
    return z[np.arange(len(y)), y, None]-z


def certify(gamma, z, y, after):
    m = gaps(z, y)
    delta = np.abs(gaps(after, y)-m)
    ok = z.argmax(1) == y
    rival = np.arange(10) != y[:, None]
    safe = ok & ((m > gamma[y]) | ~rival).all(1)
    print("C0", safe.sum(), "/", ok.sum(), "LOST", (ok & (after.argmax(1)!=y)).sum(),
          "FALSE_SAFE", (safe & (after.argmax(1)!=y)).sum(),
          "MAX_RATIO", (delta / np.maximum(gamma[y], 1e-12))[rival].max(),
          "MIN_GAMMA", gamma[y][rival].min())
    assert (delta <= gamma[y]+1e-4).all()


def probe(args):
    root = args.probe
    base = np.load(root/"base.npz")
    z, y = base["logits"], base["labels"]
    ok = z.argmax(1) == y
    mask = np.arange(10) == y[:, None]
    def gap(a):
        return np.where(mask, np.inf, gaps(a, y)).min(1)[ok]
    g = gap(z)
    with (root/"scores.csv").open() as f:
        n = len(list(csv.DictReader(f)))
    assert n >= 1
    steps = [np.load(root/f"step_{i}.npz") for i in range(1, n+1)]
    a = np.stack([gap(s["after"]) for s in steps])
    p = np.stack([s["forecast"][ok] for s in steps])
    lost = np.stack([s["after"].argmax(1)[ok] != y[ok] for s in steps])
    def ap(score):
        return average_precision(-np.broadcast_to(score, a.shape).ravel(), lost.ravel())
    print("TRIALS", n, "LOST", lost.sum(), "UNIQUE", lost.any(0).sum(), "AP", ap(g), ap(p),
          "SHUFFLED", [ap(np.roll(p, i, 0)) for i in range(1, n)], "MAE", abs(a-p).mean())
    dataset = FashionMNIST(args.data, train=True, download=False)
    assert np.array_equal(base["ids"], panel(dataset, 0, len(y)//10).numpy())
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    old = load_model(args.checkpoint, "s1")
    angles = np.random.RandomState(0).uniform(0, 180, 20)
    for i, s in enumerate(steps):
        net = copy.deepcopy(old).train()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        opt.load_state_dict(copy.deepcopy(state["optimizer"]))
        buf = state["buffer"]
        ix, j = s["train"], s["replay"]
        x = torch.cat([images(dataset, ix, angles[1]), buf["examples"][j]])
        target = torch.cat([dataset.targets[ix], buf["labels"][j]]).long()
        pred = net(x)
        (F.cross_entropy(pred, target)+net.aux_loss(balance_weight=.01)).backward()
        opt.step()
        net.eval()
        print("CPU_RECONSTRUCTION", i+1)
        gamma, drift = bound(old, net)
        np.savez(args.out/f"step_{i+1}.npz", gamma=gamma, **drift)
        # GPU logits are a consistency check, not a certificate for a CPU reconstruction.
        certify(gamma, z, y, s["after"])
        if i == 0:
            # Verify a small near-boundary panel directly on the reconstructed models.
            ids = np.flatnonzero(ok)[np.argsort(g)[:32]]
            x = images(dataset, base["ids"][ids], angles[0])
            with torch.no_grad():
                zb, za = arr(old(x)), arr(net(x))
                print("REPLAY_MAX_LOGIT_ERROR", abs(za-s["after"][ids]).max())
                certify(gamma, zb, y[ids], za)
                # Sign-randomized parameter displacement on the same 32 preselected images.
                rng = torch.Generator().manual_seed(813)
                noise = [((b-a)*(2*torch.randint(2, a.shape, generator=rng)-1))
                         for a, b in zip(old.parameters(), net.parameters())]
                def local(h):
                    for param, start, direction in zip(net.parameters(), old.parameters(), noise):
                        param.copy_(start+h*direction)
                    pred = arr(net(x))
                    return np.where(mask[ids], np.inf, gaps(pred, y[ids])).min(1)
                change = (local(.05)-local(-.05))/.1
                b0 = np.where(mask[ids], np.inf, gaps(zb, y[ids])).min(1)
                truth = np.where(mask[ids], np.inf, gaps(za, y[ids])).min(1)-b0
                print("NEAR32_MAE_STATIC_RANDOM_TRUE", abs(truth).mean(), abs(truth-change).mean(),
                      abs(truth-(p[0]-g)[np.argsort(g)[:32]]).mean())


def cnn_model(path):
    # Same evaluation graph and state keys as QuantumCL.SmallCNN((14, 20), 10).
    from torch import nn
    model = nn.Module()
    model.core = nn.Sequential(nn.Conv2d(1, 14, 3, padding=1), nn.BatchNorm2d(14),
                               nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(14, 20, 3, padding=1),
                               nn.BatchNorm2d(20), nn.ReLU(), nn.MaxPool2d(2))
    model.head = nn.Sequential(nn.Flatten(), nn.Linear(320, 20), nn.ReLU(), nn.Linear(20, 10))
    data = torch.load(path, weights_only=True, map_location="cpu")["model"]
    model.load_state_dict({k.removeprefix("net.model."): v for k, v in data.items()
                           if k.startswith("net.model.")}, strict=True)
    return model.eval()


def cnn_bound(old, new):
    # Sup-norm propagation, fold inference BatchNorm into each convolution.
    def layers(net):
        for j in (0, 4):
            conv, bn = net.core[j:j+2]
            s = arr(bn.weight)/np.sqrt(arr(bn.running_var)+bn.eps)
            yield arr(conv.weight)*s[:, None, None, None], s*(arr(conv.bias)-arr(bn.running_mean))+arr(bn.bias)
        yield arr(net.head[1].weight), arr(net.head[1].bias)
        yield pair(arr(net.head[3].weight)), pair(arr(net.head[3].bias))
    size, err = 1., 0.
    for (w, b), (v, c) in zip(layers(old), layers(new)):
        def norm(a):
            return abs(a).sum(tuple(range(b.ndim, a.ndim)))
        err = norm(v)*err+norm(v-w)*size+abs(c-b)
        if b.ndim == 2:
            return err
        size = (norm(w)*size+abs(b)).max()
        err = err.max()


def drift_probe(models, x, z, a, y, kind, path):
    """Retrospective directional check, with all nine rivals and CNN BN buffers."""
    start, end = [m.state_dict() for m in models]
    net = models[0]
    h = .002
    def at(t):
        state = {k: torch.lerp(w, end[k], t) if w.is_floating_point() else w
                 for k, w in start.items()}
        net.load_state_dict(state)
        if kind == "cnn":
            return arr(net.head(net.core(x)))
        chunks = []
        for i, batch in enumerate(x.split(10)):
            chunks.append(arr(net(batch)))
            if i % 10 == 0:
                print("FORWARD", kind, t, i*10)
        return np.concatenate(chunks)
    # Clone state tensors since load_state_dict updates module storage in place.
    start = {k: w.clone() for k, w in start.items()}
    plus, minus = at(h), at(-h)
    est = z+(plus-minus)/(2*h)
    assert np.isfinite(est).all()
    ok = z.argmax(1) == y
    lost = (a.argmax(1) != y)[ok]
    def margin(b):
        return np.where(y[:, None] == np.arange(10), np.inf, gaps(b, y)).min(1)[ok]
    base, forecast = margin(z), margin(est)
    print("DRIFT", kind, "N", len(base), "LOST", lost.sum(), "AP_BASE_EST",
          average_precision(-base, lost), average_precision(-forecast, lost),
          "MAE", abs(forecast-margin(a)).mean())
    for j, idx in enumerate(np.array_split(base.argsort(), 5)):
        print("BIN", kind, j, len(idx), lost[idx].sum(), average_precision(-base[idx], lost[idx]),
              average_precision(-forecast[idx], lost[idx]))
    np.savez(path, forecast=est, plus=plus, minus=minus, h=h)


@torch.no_grad()
def endpoints(args):
    root = args.checkpoint
    dataset = FashionMNIST(args.data, train=True, download=False)
    angles = np.random.RandomState(0).uniform(0, 180, 20)
    def ck(prefix, t):
        return root/f"{prefix}_{t-1}.pt"
    count = 0
    for t in args.tasks:
        key = [args.panels/f"s1_er_after{k}"/f"task_{t}.npz" for k in (t, t+1)]
        deadline = time.monotonic()+args.wait_seconds
        while not key[1].parent.joinpath("complete").exists() and time.monotonic() < deadline:
            print("WAIT_PANEL", t+1)
            time.sleep(120)
        if not all(k.exists() for k in key):
            print("MISSING_PANEL", t)
            continue
        old, new = [np.load(k) for k in key]
        ids, y = old["indices"], old["labels"]
        assert np.array_equal(ids, new["indices"]) and np.array_equal(y, new["labels"])
        assert np.array_equal(ids, panel(dataset, 0, len(y)//10).numpy())
        assert np.array_equal(dataset.targets[ids].numpy(), y)
        z, a = old["logits"], new["logits"]
        print("TRANSITION", t, t+1)
        s1 = [load_model(ck(args.s1, k), "s1") for k in (t, t+1)]
        gamma, drift = bound(*s1)
        certify(gamma, z, y, a)
        cnn = [cnn_model(ck(args.cnn, k)) for k in (t, t+1)]
        x = F.interpolate(images(dataset, ids, angles[t-1]), size=(16, 16),
                          mode="bilinear", align_corners=False)
        u, v = [arr(model.head(model.core(x))) for model in cnn]
        cg = cnn_bound(*cnn)
        print("CNN")
        certify(cg, u, y, v)
        both = (z.argmax(1)==y) & (u.argmax(1)==y)
        q, c = a.argmax(1)!=y, v.argmax(1)!=y
        print("COMMON", both.sum(), "ONLY_S1_LOST", (both&q&~c).sum(),
              "ONLY_CNN_LOST", (both&c&~q).sum(), "BOTH_LOST", (both&q&c).sum())
        np.savez(args.out/f"pair_{t}.npz", ids=ids, labels=y, s1=z, s1_next=a, cnn=u,
                 cnn_next=v, gamma=gamma, cnn_gamma=cg, **drift)
        if args.drift:
            drift_probe(cnn, x, u, v, y, "cnn", args.out/f"cnn_{t}.npz")
            drift_probe(s1, images(dataset, ids, angles[t-1]), z, a, y, "s1",
                        args.out/f"s1_{t}.npz")
        count += 1
    print("PAIRS", count, "REQUESTED", len(args.tasks))
    if count != len(args.tasks):
        raise ValueError("Missing aligned panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("checkpoint", "data", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", type=Path)
    mode.add_argument("--panels", type=Path)
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 4, 9])
    parser.add_argument("--cnn")
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--s1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.probe:
        probe(args)
    else:
        endpoints(args)
    print("ALL_DONE")
