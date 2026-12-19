"""S1 validation-only finite-step diagnostics. Midpoint uses both endpoints."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import FashionMNIST
from gamma_blocks import build_s1, load_s1, prepare, reconstruct, pauli3, _pure_to_density
from step_probe import images, panel
from margin_audit import kappa

P = np.stack([np.eye(2)] + [p.numpy() for p in pauli3()])
B = np.array([[np.kron(i,j) for j in P] for i in P])


@torch.no_grad()
def extract(model, x, batch):
    m = prepare(model, "cpu")
    coeff = {}
    layers = {}
    for e, core in enumerate(m.cores):
        for l, block in enumerate(core.blocks):
            v = (block.pool() @ block.conv()).numpy()
            t = np.einsum("kab,ijba->kij", v.conj().T @ B[1:,0] @ v, B).real / 4
            coeff[e,l] = t, kappa(v)
    for part in x.split(batch):
        q = m.encode(part.double())[3]
        for e, core in enumerate(m.cores):
            r = _pure_to_density(q.index_select(1, m.site_permutations[e]))
            for l in range(len(core.blocks)+1):
                vec = np.einsum("...ij,kji->...k", r.numpy(), P).real.copy()
                vec[...,0] = 1.
                layers.setdefault((e,l), []).append(vec)
                if l < len(core.blocks):
                    r = core.blocks[l](r)
    return coeff, {k:np.concatenate(v) for k,v in layers.items()}


def jac(t, a, b):
    ja = np.einsum("kij,...j->...ki", t[:,1:,:], b)
    jb = np.einsum("kij,...i->...kj", t[:,:,1:], a)
    return ja, jb, np.linalg.norm(ja,2,axis=(-2,-1)) + np.linalg.norm(jb,2,axis=(-2,-1))


def compare(old, new, out, tag):
    report, arrays = {}, {}
    for (e,l),(t,bounds) in new[0].items():
        a,b = [old[1][e,l][:,i::2] for i in (0,1)]
        c,d = [new[1][e,l][:,i::2] for i in (0,1)]
        local = jac(t,a,b)[2]
        ja,jb,mid = jac(t,(a+c)/2,(b+d)/2)
        gate = np.einsum("kij,...i,...j->...k",t-old[0][e,l][0],a,b)
        child = (ja @ (c-a)[...,1:,None] + jb @ (d-b)[...,1:,None])[...,0]
        actual = (new[1][e,l+1]-old[1][e,l+1])[...,1:]
        err = float(np.abs(actual-gate-child).max())
        scale = np.maximum(np.linalg.norm(c-a,axis=-1),np.linalg.norm(d-b,axis=-1))
        norm = np.linalg.norm(child,axis=-1)
        assert err < 1e-6 and np.max(norm-mid*scale) < 1e-8, (e,l,err)
        assert max(mid.max(),local.max()) <= bounds[1]+1e-6
        key = f"tree{e}_level{l+1}"
        report[key] = dict(sup_grid_interval=bounds, identity_error=err,
                           local_median=float(np.median(local)), mid_median=float(np.median(mid)),
                           mid_le_one=float((mid<=1).mean()), child_expands=float((norm>scale+1e-10).mean()))
        for name,val in [('mid',mid),('local',local),('child',norm),('scale',scale)]:
            arrays[f"{name}_{key}"] = val
    for name in ('local','mid'):
        all_values = np.concatenate([v for k,v in arrays.items() if k.startswith(name+'_')],axis=1)
        report[name] = dict(all_nodes_le_one=float((all_values<=1).all(1).mean()),
                            fraction_nodes_median_lt_one=float((np.median(all_values,axis=0)<1).mean()),
                            groups_median_lt_one=sum(row[name+'_median']<1 for row in report.values()
                                                    if name+'_median' in row))
    np.savez_compressed(out/f"{tag}.npz", **arrays)
    (out/f"{tag}.json").write_text(json.dumps(report,indent=1))
    print("DONE", tag, report["local"], report["mid"], "max_err",
          max(v.get('identity_error',0) for v in report.values()), flush=True)


@torch.no_grad()
def profile(m,x,out):
    durations = {}
    handles = []
    def watch(module, name):
        def start(*_):
            module._begin = time.perf_counter()
        def end(*_):
            durations[name] = durations.get(name,0.) + time.perf_counter()-module._begin
        handles.extend([module.register_forward_pre_hook(start),module.register_forward_hook(end)])
    watch(m.front,'front')
    watch(m.router,'router')
    watch(m.pauli,'pauli')
    for core,proj in zip(m.cores,m.projections):
        for block in core.blocks:
            watch(block,'pooling_tree')
        watch(core.merge_stage,'W')
        watch(proj,'head')
    rows = []
    for i in range(7):
        durations.clear()
        start = time.perf_counter()
        m(x)
        elapsed = time.perf_counter()-start
        if i>=2:
            rows.append(dict(durations,total=elapsed,other=elapsed-sum(durations.values())))
    for handle in handles:
        handle.remove()
    m.last = {}
    (out/'cpu_profile.json').write_text(json.dumps(dict(batch=len(x),seconds=rows),indent=1))
    print("PROFILE",rows[-1],flush=True)


def main():
    p = argparse.ArgumentParser()
    for key in ("data","out","checkpoint","probe"):
        p.add_argument("--"+key,type=Path,required=key in ("data","out"))
    p.add_argument("--prefix")
    p.add_argument("--steps",nargs="+",type=int,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--per-class",type=int,default=100)
    p.add_argument("--seed",type=int,default=0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=False)
    ds = FashionMNIST(str(args.data),train=True,download=False)
    ids = panel(ds,args.seed,args.per_class)
    angles = np.random.RandomState(args.seed).uniform(0,180,20)
    x = images(ds,ids,angles[0])
    np.save(args.out/"ids.npy",ids.numpy())
    print(args,flush=True)
    if args.probe:
        state = torch.load(args.checkpoint,weights_only=True,map_location="cpu")
        ref = np.load(args.probe/"base.npz")
        np.testing.assert_array_equal(ids.numpy(),ref['ids'][:len(ids)])
        model = load_s1(args.checkpoint)
        old = extract(model,x,args.batch)
        for s in args.steps:
            with np.load(args.probe/f"step_{s}.npz") as step:
                net = reconstruct(model,state,ds,step,images,angles)
            compare(old,extract(net,x,args.batch),args.out,f"adam_{s}")
        profile(model,x[:args.batch],args.out)
    elif args.prefix:
        prev = None
        for s in args.steps:
            model = load_s1(args.checkpoint/f"{args.prefix}_{s-1}.pt")
            now = extract(model,x,args.batch)
            if prev is not None:
                compare(prev,now,args.out,f"task_{last}_{s}")
            else:
                compare(now,now,args.out,f"task_{s}_static")
            prev,last = now,s
        compare(now,now,args.out,f"task_{last}_static")
    else:
        for s in args.steps:
            torch.manual_seed(s)
            model = build_s1().eval()
            now = extract(model,x,args.batch)
            compare(now,now,args.out,f"init_ref_{s}")
    (args.out/"status.txt").write_text("ALL_DONE")
    print("ALL_DONE",flush=True)


if __name__ == "__main__":
    main()
