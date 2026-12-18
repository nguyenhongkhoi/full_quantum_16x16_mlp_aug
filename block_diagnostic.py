"""CPU, post-hoc one-step block bounds. Requires s1-margin-audit at 29e01a2."""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import FashionMNIST

parser = argparse.ArgumentParser()
for key in ("audit", "probe", "checkpoint", "data", "out"):
    parser.add_argument("--"+key, type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.audit.resolve()))
from margin_audit import generators, kappa, unitary, load_model, images, arr, pair, gaps

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
args.out.mkdir(exist_ok=False)
dataset = FashionMNIST(args.data, train=True, download=False)
angles = np.random.RandomState(0).uniform(0, 180, 20)
base = np.load(args.probe/"base.npz")
step = np.load(args.probe/"step_1.npz")
state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
old = load_model(args.checkpoint, "s1")
new = copy.deepcopy(old).train()
opt = torch.optim.Adam(new.parameters(), lr=.001)
opt.load_state_dict(state["optimizer"])
i, j = step["train"], step["replay"]
x = torch.cat([images(dataset, i, angles[1]), state["buffer"]["examples"][j]])
y = torch.cat([dataset.targets[i], state["buffer"]["labels"][j]]).long()
(torch.nn.functional.cross_entropy(new(x), y)+new.aux_loss(balance_weight=.01)).backward()
opt.step()
new.eval()
h, g = generators(old), generators(new)
drift = {k: np.linalg.norm(g[k]-h[k], 2) for k in h}


def observable_norm(head):
    select = head.index[:108]
    rows = old.pauli.rows[select].numpy()
    phases = old.pauli.phases[select].numpy()
    w = pair(arr(head.linear.weight)[:, :108])
    bounds = np.zeros((10, 10))
    for a, b in zip(*np.triu_indices(10, 1)):
        op = np.zeros((256, 256), complex)
        np.add.at(op, (rows, np.arange(256)), phases*w[a, b, :, None])
        assert np.allclose(op, op.conj().T)
        bounds[a, b] = bounds[b, a] = np.abs(np.linalg.eigvalsh(op)).max()
    return bounds


@torch.no_grad()
def measure():
    # 500 fixed validation images plus any remaining members of the 32 nearest positive margins.
    y0 = base["labels"]
    m = gaps(base["logits"], y0)
    m[np.arange(len(y0)), y0] = np.inf
    small = np.where(m.min(1)>0, m.min(1), np.inf).argsort()[:32]
    keep = np.union1d(np.arange(500), small)
    ids, labels = base["ids"][keep], y0[keep]
    data = images(dataset, ids, angles[0])
    dt, dp, leaves, re, router, features, initial = [], [], [], [], [], [], []
    for start in range(0, len(ids), 8):
        batch = data[start:start+8]
        a, b = [model.encode(batch) for model in (old, new)]
        dt.append(arr(b[1]-a[1]))
        dp.append(arr(b[2]-a[2]))
        # Trace distance for pure qubits via the determinant, avoiding cancellation.
        r, s = a[3], b[3]
        leaves.append(arr(2*(r[..., 0]*s[..., 1]-r[..., 1]*s[..., 0]).abs()))
        gg, gn = old.gates(a[1], a[2]), new.gates(b[1], b[2])
        fs, shifts, logits = [], [], []
        for e, core in enumerate(old.cores):
            perm = old.site_permutations[e]
            u, v = r[:, perm], s[:, perm]
            def angle(q):
                return (2*torch.atan2(q[..., 1].abs(), q[..., 0].abs())).reshape(len(q), 8, -1).mean(2)
            shifts.append(arr((angle(v)*new.cores[e].reupload_scale-angle(u)*core.reupload_scale).abs().sum(1)))
            head = old.projections[e]
            f = old._features(core, u, None)[:, head.index]
            fs.append(arr(f))
            logits.append(head.linear(f))
        logits = torch.stack(logits, 1)
        initial.append(arr((logits*gg[:, :, None]).sum(1)))
        router.append(arr((logits*(gn-gg)[:, :, None]).sum(1)))
        features.append(np.stack(fs, 1))
        re.append(np.stack(shifts, 1))
        if start % 80 == 0:
            print("ENCODED", start+len(batch), len(ids))
    dt, dp, leaves, re, router, features, initial = map(np.concatenate,
        (dt, dp, leaves, re, router, features, initial))
    assert np.allclose(initial, base["logits"][keep], atol=.001)
    blocks = []
    for e, head in enumerate(new.projections):
        prefix = f"cores.{e}."
        enc = leaves.max(1)
        tree = 0.
        for l in range(5):
            key = prefix+f"blocks.{l}."
            v = unitary(g[key+"pool"]) @ unitary(g[key+"conv"])
            k = kappa(v)[1]
            enc = k*enc
            tree = k*tree+2*(drift[key+"pool"]+drift[key+"conv"])
            if l == 2:
                se, st = enc, tree
        merge = 2*sum(d for key, d in drift.items() if key.startswith(prefix+"merge_stage."))
        root = observable_norm(head)[labels]
        side = np.linalg.norm(pair(arr(head.linear.weight)[:, 108:]).reshape(10, 10, 3, 32), axis=2).sum(-1)[labels]
        prev = old.projections[e].linear
        head_delta = features[:, e] @ arr(head.linear.weight-prev.weight).T+arr(head.linear.bias-prev.bias)
        blocks.append(np.stack([8*enc[:, None]*root+se[:, None]*side,
                                8*tree*root+st*side, merge*root, re[:, e, None]*root,
                                abs(gaps(head_delta, labels))], -1))
    parts = np.stack(blocks, 1)
    route = abs(gaps(router, labels))
    gamma = parts.sum(-1).max(1)+route
    margin = gaps(initial, labels)
    rival = labels[:, None] != np.arange(10)
    ok = initial.argmax(1)==labels
    safe = ((margin > gamma) | ~rival).all(1)
    true_delta = abs(gaps(step["after"][keep], labels)-margin)
    print("MEAN_ABS_THETA_PHI", abs(dt).mean(), abs(dp).mean())
    print("ENC_TREE_W_RE_HEAD", np.median(parts.max(1)[rival], 0), "ROUTER", np.median(route[rival]))
    print("EMPIRICAL_VIOLATIONS", (true_delta > gamma+.001).sum())
    for group, subset in (("fixed500",keep < 500), ("near32",np.isin(keep, small))):
        print(group, "SAFE", (subset & ok & safe).sum(), "OF", (subset & ok).sum())
    np.savez(args.out/"blocks.npz", indices=ids, labels=labels, theta_delta=dt, phi_delta=dp,
             leaf=leaves, reupload=re, blocks=parts, router=route, gamma=gamma, margin=margin,
             original_row=keep, near=np.isin(keep, small), safe=safe)
    print("ALL_DONE")


measure()
