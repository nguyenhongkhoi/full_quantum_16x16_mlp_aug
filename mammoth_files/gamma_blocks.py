"""Block-wise split of the S1 zero-order certificate (C0) on reconstructed Adam steps. Read-only diagnostic.

Gamma levels. Each level replaces one more uniform bound by the exact per-image quantity:
  L0     Codex uniform bound (margin_audit.bound), for reference.
  L2     exact encoder output per image (leaf states and re-upload angles); tree, re-upload scale and W enter
         through uniform operator bounds (eta_a, eta_b per node, 2||V'-V||); exact operator norm of the head
         observable; router mixing term exact (oracle, it also carries the encoder effect on the router).
  L3     exact one-qubit states after the tree (side level 32 and level 8) per image; W by its uniform bound.
  L4     exact root trace distance per image: ||O'|| ||omega'-omega||_1 + side, the Hoelder ceiling of any
         trace-distance certificate.
  EXACT  the true margin change.
Telescoping: parameter groups are swapped old -> new in the order encoder, tree, reupload, W, head, router.
The six contributions add up to the exact margin change. The L2 terms are grouped the same way, so
term / |contribution| is the looseness of each block.

Usage on a run machine (GPU optional, everything in float64 except the router, which is float32 by design):
  python -u mammoth_files/gamma_blocks.py --checkpoint s1_t1.pt --data <fashion root> \
      --probe results_fullval --steps 1 2 --out gamma_blocks --device cuda
  python mammoth_files/gamma_blocks.py --self-test
"""
import argparse
import copy
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from qcnn.core.tn_core import _pure_to_density
from qcnn.layers.density import bloch
from qcnn.moe.model import MoEQCNN, mix_logits

GROUPS = [("encoder", r"front\."), ("tree", r"cores\.\d+\.blocks\."), ("reupload", r"cores\.\d+\.reupload_scale$"),
          ("W", r"cores\.\d+\.merge_stage\."), ("head", r"projections\."), ("router", r"router\.")]
TERMS = ["encoder", "tree", "reupload", "W", "head", "router"]


def build_s1():
    return MoEQCNN(num_classes=10, front="qconv4x3", side_level=32, dropout=0.0,
                   orders=("row", "column", "morton"), expert_head="samebasis", router="quantum")


def load_s1(path):
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    weights = {k[len("net.model."):]: v for k, v in state.items() if k.startswith("net.model.")}
    model = build_s1()
    model.load_state_dict(weights, strict=True)
    return model.eval()


def prepare(model, device):
    model.last = {}  # a training forward leaves non-leaf tensors here, which deepcopy refuses
    model.zero_grad(set_to_none=True)
    model = copy.deepcopy(model).double().to(device).eval()
    if model.router is not None:
        model.router.float()  # the quantum router builds complex64 states internally
    return model


def group_of(key):
    hits = [name for name, pattern in GROUPS if re.match(pattern, key)]
    return hits[0] if len(hits) == 1 else None


def check_groups(old, new):
    a, b = old.state_dict(), new.state_dict()
    changed = [k for k in a if a[k].is_floating_point() and not torch.equal(a[k], b[k])]
    missing = [k for k in changed if group_of(k) is None]
    if missing:
        raise ValueError(f"Changed keys outside every group: {missing[:5]}")
    return {name: sum(group_of(k) == name for k in changed) for name, _ in GROUPS}


def hybrid(old, new, upto):
    """Old model with the first `upto` groups taken from new."""
    old.last = {}
    model = copy.deepcopy(old)
    names = {name for name, _ in GROUPS[:upto]}
    src = new.state_dict()
    state = {k: (src[k] if group_of(k) in names else v) for k, v in old.state_dict().items()}
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def run(model, x):
    """Same computation as MoEQCNN.forward (soft, logits mix), keeping every intermediate state."""
    values, theta, phi, qubits, rho = model.encode(x)
    assert rho is None and model.mix == "logits" and model.side_level == 32
    gates = model.gates(theta, phi)
    trees = []
    for e, (core, proj) in enumerate(zip(model.cores, model.projections)):
        assert core.param_scale == 1.0
        q = qubits.index_select(1, model.site_permutations[e])
        r = _pure_to_density(q)
        levels = [r]
        for block in core.blocks:
            r = block(r)
            levels.append(r)
        abar = (2 * torch.atan2(q[..., 1].abs(), q[..., 0].abs())).reshape(len(x), core.final_qubits, -1).mean(2)
        a = abar * core.reupload_scale[None, :]
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        gate = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2).to(r.dtype)
        omega = core.merge_stage(gate @ levels[-1] @ gate.conj().transpose(-1, -2))
        assert levels[3].shape[1] == model.side_level
        feats = torch.cat((model.pauli(omega), bloch(levels[3])), dim=1)
        trees.append(dict(levels=levels, abar=abar, omega=omega, f=feats.index_select(1, proj.index),
                          z=proj(feats)))
    ze = torch.stack([t["z"] for t in trees], 1)
    return gates.double(), ze, mix_logits(ze, gates.to(ze.dtype), model.mix), trees


def qubit_dist(a, b):
    """Trace norm of the difference of two one-qubit states (traceless Hermitian 2x2)."""
    return torch.sqrt(2 * ((a - b).abs() ** 2).sum((-1, -2)))


def trace_norm(a, b):
    d = a - b
    d = 0.5 * (d + d.conj().transpose(-1, -2))
    return torch.linalg.eigvalsh(d).abs().sum(-1)


def opnorm(m):
    return float(torch.linalg.matrix_norm(m, ord=2))


def eta_pair(v, n=40):
    """Upper bounds of the Jacobian norms of the kept qubit's Bloch vector w.r.t. each input qubit (same grid
    argument as margin_audit.kappa, but the two inputs are kept apart)."""
    p = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    basis = np.array([[np.kron(i, j) for j in p] for i in p])
    obs = v.conj().T @ basis[1:, 0] @ v
    t = np.einsum('kab,ijba->kij', obs, basis).real / 4
    a, b = np.meshgrid(np.arange(n + 1) * np.pi / n, np.arange(2 * n) * np.pi / n)
    r = np.stack([np.ones_like(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 4)
    eta = [np.linalg.norm(np.einsum('kij,nj->nki', x[:, 1:], r), ord=2, axis=(1, 2)).max()
           for x in (t, t.transpose(0, 2, 1))]
    return [min(1., x + np.pi / n) for x in eta]


def gate_modules(module):
    return [m for m in module.modules() if hasattr(m, "raw_real")]


@torch.no_grad()
def uniform_parts(old, new):
    """Per tree: (eta_a, eta_b) and eps = 2||V'-V|| per tree level, W term 2 sum ||U'-U||."""
    out = []
    for co, cn in zip(old.cores, new.cores):
        etas, eps = [], []
        for bo, bn in zip(co.blocks, cn.blocks):
            vo, vn = bo.pool() @ bo.conv(), bn.pool() @ bn.conv()
            etas.append(eta_pair(vn.detach().cpu().numpy().astype(np.complex128)))
            eps.append(2 * opnorm(vn - vo))
        w = 2 * sum(opnorm(gn() - go()) for go, gn in zip(gate_modules(co.merge_stage), gate_modules(cn.merge_stage)))
        out.append(dict(etas=etas, eps=eps, W=w))
    return out


@torch.no_grad()
def head_tables(model):
    """Per tree: ||O_yj|| (exact operator norm), sum |coef| (as in margin_audit), side norms ||n_yj,q||."""
    pauli = model.pauli
    dim = 2 ** 8
    tables = []
    for proj in model.projections:
        w = proj.linear.weight.detach().cpu().double()
        idx = proj.index.cpu()
        terms = idx[:108]
        assert int(terms.max()) < pauli.rows.shape[0] and int(idx[108]) == pauli.rows.shape[0]
        mats = torch.zeros(108, dim, dim, dtype=torch.complex128)
        cols = pauli.columns.cpu()
        for k, t in enumerate(terms.tolist()):
            mats[k, pauli.rows[t].cpu(), cols] = pauli.phases[t].cpu().to(torch.complex128)
        op = torch.zeros(10, 10, dtype=torch.float64)
        for y in range(10):
            for j in range(y + 1, 10):
                o = torch.einsum('k,kab->ab', (w[y, :108] - w[j, :108]).to(torch.complex128), mats)
                op[y, j] = op[j, y] = torch.linalg.eigvalsh(0.5 * (o + o.conj().T)).abs().max()
        pw = w[:, None, :] - w[None, :, :]
        side = pw[..., 108:].reshape(10, 10, 3, 32).norm(dim=2)  # bloch order: all X, all Y, all Z
        tables.append(dict(op=op, sumabs=pw[..., :108].abs().sum(-1), side=side))
    return tables


def pairs_at(table, y):
    """table (10, 10, ...) -> (N, 10, ...) rows y."""
    return table[y]


def propagate(leaf, etas, eps):
    """Per-node bound down the tree. Returns clipped bounds per level and the unclipped leaf-only and eps-only parts."""
    b, bl, be = leaf, leaf, torch.zeros_like(leaf)
    out, outl, oute = [b], [bl], [be]
    for (ea, eb), e in zip(etas, eps):
        b = (ea * b[:, 0::2] + eb * b[:, 1::2] + e).clamp(max=2.)
        bl = ea * bl[:, 0::2] + eb * bl[:, 1::2]
        be = ea * be[:, 0::2] + eb * be[:, 1::2] + e
        out.append(b)
        outl.append(bl)
        oute.append(be)
    return out, outl, oute


@torch.no_grad()
def analyse(old, new, x, y, uni, tables, hybrids):
    """All per-image quantities for one batch. Returns dict of (N, 10) arrays (rival columns; column y is 0)."""
    go, zeo, zo, to = run(old, x)
    gn, zen, zn, tn = run(new, x)
    with torch.no_grad():
        ref_o, ref_n = old(x), new(x)
    check = max(float((zo - ref_o).abs().max()), float((zn - ref_n).abs().max()))
    yy = y.to(x.device)
    def margin(z):
        return z.gather(1, yy[:, None]) - z
    m_old, m_new = margin(zo), margin(zn)
    exact = (m_new - m_old).abs()
    # telescoping split over parameter groups
    hz = [zo] + [h(x) for h in hybrids] + [zn]
    tele = torch.stack([margin(hz[k + 1]) - margin(hz[k]) for k in range(len(GROUPS))])
    tele_err = float((tele.sum(0) - (m_new - m_old)).abs().max())
    ycpu = y.cpu()
    n = len(x)
    zero = torch.zeros(n, 10, dtype=torch.float64, device=x.device)
    L2, L3, L4 = zero.clone(), zero.clone(), zero.clone()
    terms = {name: zero.clone() for name in TERMS}
    stats = dict(leaf_max=[], leaf_mean=[], root_true=[], root_L2=[], root_L3=[], dabar=[])
    for e, (a, b, u, tab) in enumerate(zip(to, tn, uni, tables)):
        dev = x.device
        op = pairs_at(tab["op"], ycpu).to(dev)                  # (N, 10)
        side = pairs_at(tab["side"], ycpu).to(dev)              # (N, 10, 32)
        leaf = qubit_dist(b["levels"][0], a["levels"][0])       # (N, 256)
        bounds, bl, be = propagate(leaf, u["etas"], u["eps"])
        s_old = old.cores[e].reupload_scale.double()
        s_new = new.cores[e].reupload_scale.double()
        da = (b["abar"] * s_new - a["abar"] * s_old).abs()
        da_enc = (b["abar"] - a["abar"]).abs() * s_new.abs()
        da_par = a["abar"] * (s_new - s_old).abs()
        root2 = (bounds[5].sum(1) + da.sum(1) + u["W"]).clamp(max=2.)
        d5 = qubit_dist(b["levels"][5], a["levels"][5])
        d3 = qubit_dist(b["levels"][3], a["levels"][3])
        root3 = (d5.sum(1) + da.sum(1) + u["W"]).clamp(max=2.)
        root4 = trace_norm(b["omega"], a["omega"])
        # head term: |dA_yj f(x; old) + dc_yj|
        po, pn = old.projections[e].linear, new.projections[e].linear
        dz = a["f"] @ (pn.weight - po.weight).T + (pn.bias - po.bias)
        head = (dz.gather(1, yy[:, None]) - dz).abs()
        side2 = torch.einsum('nyq,nq->ny', side, bounds[3])
        side3 = torch.einsum('nyq,nq->ny', side, d3)
        w = gn[:, e, None]
        L2 += w * (op * root2[:, None] + side2 + head)
        L3 += w * (op * root3[:, None] + side3 + head)
        L4 += w * (op * root4[:, None] + side3 + head)
        terms["encoder"] += w * (op * (bl[5].sum(1) + da_enc.sum(1))[:, None]
                                 + torch.einsum('nyq,nq->ny', side, bl[3]))
        terms["tree"] += w * (op * be[5].sum(1)[:, None] + torch.einsum('nyq,nq->ny', side, be[3]))
        terms["reupload"] += w * op * da_par.sum(1)[:, None]
        terms["W"] += w * op * u["W"]
        terms["head"] += w * head
        stats["leaf_max"].append(leaf.max(1).values)
        stats["leaf_mean"].append(leaf.mean(1))
        stats["root_true"].append(root4)
        stats["root_L2"].append(root2)
        stats["root_L3"].append(root3)
        stats["dabar"].append((b["abar"] - a["abar"]).abs().max(1).values)
    me_old = zeo.gather(2, yy[:, None, None].expand(-1, zeo.shape[1], 1)) - zeo   # (N, E, 10)
    router = ((gn - go)[:, :, None] * me_old).sum(1).abs()
    for level in (L2, L3, L4):
        level += router
    terms["router"] = router
    stats = {k: torch.stack(v, 1) for k, v in stats.items()}   # (N, E)
    out = dict(m_old=m_old, m_new=m_new, exact=exact, L2=L2, L3=L3, L4=L4,
               pred_old=zo.argmax(1), pred_new=zn.argmax(1), gate_shift=(gn - go).abs().sum(1))
    out.update({"term_" + k: v for k, v in terms.items()})
    out["tele"] = tele.permute(1, 0, 2)                         # (N, 6, 10)
    out.update({"stat_" + k: v for k, v in stats.items()})
    return out, dict(forward_check=check, tele_check=tele_err)


def evaluate(old_raw, new_raw, x_all, y_all, batch, device, log=print):
    old, new = prepare(old_raw, device), prepare(new_raw, device)
    hybrids = [prepare(hybrid(old_raw, new_raw, k), device) for k in range(1, len(GROUPS))]
    uni = uniform_parts(old, new)
    tables = head_tables(new)
    chunks, checks = [], []
    started = time.monotonic()
    for i in range(0, len(x_all), batch):
        x = x_all[i:i + batch].to(device).double()
        y = y_all[i:i + batch]
        out, chk = analyse(old, new, x, y, uni, tables, hybrids)
        chunks.append({k: v.detach().cpu() for k, v in out.items()})
        checks.append(chk)
        if (i // batch) % 10 == 0:
            log(f"BATCH {i} {len(x_all)} {time.monotonic() - started:.0f}s")
    res = {k: torch.cat([c[k] for c in chunks]).numpy() for k in chunks[0]}
    res["y"] = y_all.numpy()
    meta = dict(forward_check=max(c["forward_check"] for c in checks),
                tele_check=max(c["tele_check"] for c in checks),
                eps=[u["eps"] for u in uni], W=[u["W"] for u in uni],
                etas=[[list(map(float, p)) for p in u["etas"]] for u in uni],
                op_over_sumabs=[float(np.median((t["op"] / t["sumabs"].clamp_min(1e-12))
                                                [~torch.eye(10, dtype=torch.bool)].numpy())) for t in tables],
                op_median=[float(np.median(t["op"][~torch.eye(10, dtype=torch.bool)].numpy())) for t in tables])
    return res, meta


def summarize(res, gamma0=None):
    y = res["y"]
    n = len(y)
    rival = np.arange(10)[None, :] != y[:, None]
    ok = res["pred_old"] == y
    lost = ok & (res["pred_new"] != y)
    m = np.where(rival, res["m_old"], np.inf)
    jstar = m.argmin(1)
    rows = np.arange(n)
    def at(a):
        return a[rows, jstar][ok]
    s = dict(correct=int(ok.sum()), lost=int(lost.sum()))
    levels = {"EXACT": res["exact"], "L2": res["L2"], "L3": res["L3"], "L4": res["L4"]}
    if gamma0 is not None:
        levels = {"L0": gamma0[y], **levels}
    viol = {}
    for name, g in levels.items():
        cert = ok & ((res["m_old"] > g) | ~rival).all(1)
        s[f"cert_{name}"] = int(cert.sum())
        s[f"false_safe_{name}"] = int((cert & lost).sum())
        s[f"median_{name}_tight"] = float(np.median(at(g)))
        if name != "EXACT":
            ratio = (res["exact"] / np.maximum(g, 1e-300))[rival & ok[:, None]]
            s[f"ratio_med_{name}"] = float(np.median(ratio))
            s[f"ratio_max_{name}"] = float(ratio.max())
            viol[name] = float((res["exact"] - g)[rival].max())
    s["max_violation"] = viol
    s["median_margin_tight"] = float(np.median(at(res["m_old"])))
    s["median_exact_tight"] = float(np.median(at(res["exact"])))
    # Gamma L2 / margin: how much the L2 bound must shrink to certify the median image
    s["L2_over_margin_median"] = float(np.median(at(res["L2"]) / np.maximum(at(res["m_old"]), 1e-12)))
    tele = np.abs(res["tele"][rows, :, jstar][ok])           # (n_ok, 6)
    blocks = {}
    for k, name in enumerate(TERMS):
        term = at(res["term_" + name])
        blocks[name] = dict(term_median=float(np.median(term)), actual_median=float(np.median(tele[:, k])),
                            share_of_L2_unclipped=float(np.median(term / np.maximum(
                                sum(at(res["term_" + t]) for t in TERMS), 1e-300))))
        blocks[name]["looseness"] = blocks[name]["term_median"] / max(blocks[name]["actual_median"], 1e-300)
    s["blocks"] = blocks
    q = np.quantile(at(res["m_old"]), [0, .2, .4, .6, .8, 1])
    bins = []
    for lo, hi in zip(q[:-1], q[1:]):
        sel = (at(res["m_old"]) >= lo) & (at(res["m_old"]) <= hi)
        okn = np.flatnonzero(ok)[sel]
        row = dict(margin_lo=float(lo), margin_hi=float(hi), n=int(sel.sum()), lost=int(lost[okn].sum()))
        for name, g in levels.items():
            row[name] = int((((res["m_old"] > g) | ~rival).all(1))[okn].sum())
        bins.append(row)
    s["margin_bins"] = bins
    for k in ("leaf_max", "leaf_mean", "root_true", "root_L2", "root_L3", "dabar"):
        s["stat_" + k + "_median"] = float(np.median(res["stat_" + k][ok]))
        s["stat_" + k + "_max"] = float(res["stat_" + k][ok].max())
    s["gate_shift_median"] = float(np.median(res["gate_shift"][ok]))
    return s


def print_summary(tag, s, meta):
    print(f"SUMMARY {tag} correct={s['correct']} lost={s['lost']} forward_check={meta['forward_check']:.2e} "
          f"tele_check={meta['tele_check']:.2e}")
    names = [k[5:] for k in s if k.startswith("cert_")]
    for name in names:
        extra = "" if name == "EXACT" else (f" ratio_med={s['ratio_med_' + name]:.3g} "
                                            f"ratio_max={s['ratio_max_' + name]:.3g} "
                                            f"viol={s['max_violation'][name]:.2e}")
        print(f"LEVEL {tag} {name} cert={s['cert_' + name]}/{s['correct']} false_safe={s['false_safe_' + name]} "
              f"median_gamma_tight={s['median_' + name + '_tight']:.4g}{extra}")
    print(f"MARGIN {tag} median_margin_tight={s['median_margin_tight']:.4g} "
          f"median_exact_tight={s['median_exact_tight']:.3g} L2_over_margin={s['L2_over_margin_median']:.3g}")
    for name, b in s["blocks"].items():
        print(f"BLOCK {tag} {name} term_med={b['term_median']:.3g} actual_med={b['actual_median']:.3g} "
              f"looseness={b['looseness']:.3g} share={b['share_of_L2_unclipped']:.3f}")
    for row in s["margin_bins"]:
        print("BIN", tag, json.dumps(row))
    print(f"STATS {tag} " + " ".join(f"{k[5:]}={v:.3g}" for k, v in s.items() if k.startswith("stat_"))
          + f" gate_shift_med={s['gate_shift_median']:.3g}")
    print(f"UNIFORM {tag} eps={np.round(meta['eps'], 6).tolist()} W={np.round(meta['W'], 5).tolist()} "
          f"op_med={np.round(meta['op_median'], 3).tolist()} op/sumabs={np.round(meta['op_over_sumabs'], 3).tolist()}")


def self_test():
    torch.manual_seed(0)
    old = build_s1().eval()
    with torch.no_grad():
        for c in old.cores:
            c.reupload_scale.uniform_(-1, 1)
    new = copy.deepcopy(old)
    with torch.no_grad():
        for p in new.parameters():
            p.add_(3e-3 * torch.randn_like(p))
    print("GROUPS", check_groups(old, new))
    x = torch.rand(6, 1, 28, 28)
    with torch.no_grad():
        y = old(x).argmax(1)  # every image counts as correct, so all statistics are defined
    res, meta = evaluate(old, new, x, y, batch=3, device="cpu")
    s = summarize(res)
    print_summary("selftest", s, meta)
    assert meta["forward_check"] < 1e-8, meta["forward_check"]
    assert meta["tele_check"] < 1e-8, meta["tele_check"]
    for name, v in s["max_violation"].items():
        assert v < 1e-6, (name, v)
    # ordering of the levels: L4 <= L3 <= L2 up to rounding
    assert (res["L4"] <= res["L3"] + 1e-9).all() and (res["L3"] <= res["L2"] + 1e-9).all()
    # eta bound against finite differences on a random node
    h = torch.randn(4, 4, dtype=torch.complex128)
    v = torch.linalg.matrix_exp(1j * 0.5 * (h + h.conj().T))
    ea, eb = eta_pair(v.numpy())
    worst = 0.
    for _ in range(200):
        ra, rb, d = [torch.randn(3, dtype=torch.float64) for _ in range(3)]
        ra, rb, d = ra / ra.norm(), rb / rb.norm(), d / d.norm()
        def out(r1, r2):
            s1, s2 = [0.5 * (torch.eye(2, dtype=torch.complex128) + sum(r[i] * P for i, P in enumerate(pauli3())))
                      for r in (r1, r2)]
            rho = v @ torch.kron(s1, s2) @ v.conj().T
            red = torch.einsum('ijkj->ik', rho.reshape(2, 2, 2, 2))
            return torch.stack([torch.trace(red @ P).real for P in pauli3()])
        jac = (out(ra + 1e-6 * d, rb) - out(ra - 1e-6 * d, rb)).norm() / 2e-6
        worst = max(worst, float(jac) / ea)
    print("ETA_CHECK max(jac/eta_a)", round(worst, 4), "eta", round(ea, 4), round(eb, 4))
    assert worst <= 1 + 1e-6
    print("SELF_TEST_PASS")


def pauli3():
    return [torch.tensor(m, dtype=torch.complex128) for m in
            ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def reconstruct(old, state, dataset, step, images, angles):
    net = copy.deepcopy(old).train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    opt.load_state_dict(copy.deepcopy(state["optimizer"]))
    buf = state["buffer"]
    ix, j = step["train"], step["replay"]
    x = torch.cat([images(dataset, ix, angles[1]), buf["examples"][j]])
    target = torch.cat([dataset.targets[ix], buf["labels"][j]]).long()
    pred = net(x)
    (F.cross_entropy(pred, target) + net.aux_loss(balance_weight=.01)).backward()
    opt.step()
    net.last = {}
    net.zero_grad(set_to_none=True)
    return net.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, nargs="+", default=[1])
    parser.add_argument("--limit", type=int, default=0, help="first N panel images only (0 = all)")
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.self_test:
        self_test()
        return
    from torchvision.datasets import FashionMNIST
    from step_probe import images, panel
    from margin_audit import bound
    args.out.mkdir(parents=True, exist_ok=False)
    base = np.load(args.probe / "base.npz")
    dataset = FashionMNIST(str(args.data), train=True, download=False)
    ids, y = base["ids"], base["labels"]
    assert np.array_equal(ids, panel(dataset, 0, len(y) // 10).numpy())
    if args.limit:
        ids, y = ids[:args.limit], y[:args.limit]
    angles = np.random.RandomState(0).uniform(0, 180, 20)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    old = load_s1(args.checkpoint)
    x_all = images(dataset, ids, angles[0])
    y_all = torch.as_tensor(y).long()
    print("PANEL", len(ids), "DEVICE", args.device, flush=True)
    for i in args.steps:
        step = np.load(args.probe / f"step_{i}.npz")
        new = reconstruct(old, state, dataset, step, images, angles)
        print("STEP", i, "GROUPS", check_groups(old, new), flush=True)
        gamma0, _ = bound(old, new)
        res, meta = evaluate(old, new, x_all, y_all, args.batch, args.device,
                             log=lambda s: print(s, flush=True))
        gpu = step["after"][:len(ids)]
        meta["gpu_after_check"] = float(np.abs(res["m_new"] - (gpu[np.arange(len(y)), y][:, None] - gpu)).max())
        s = summarize(res, gamma0)
        print_summary(f"step{i}", s, meta)
        print("GPU_AFTER_CHECK", meta["gpu_after_check"], flush=True)
        np.savez_compressed(args.out / f"step_{i}.npz", gamma0=gamma0, **res)
        (args.out / f"summary_step_{i}.json").write_text(json.dumps(dict(summary=s, meta=meta), indent=1))
    (args.out / "status.txt").write_text("ALL_DONE\n")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
