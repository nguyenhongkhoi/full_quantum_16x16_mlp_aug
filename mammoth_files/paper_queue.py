"""Run CPU diagnostics as each validation checkpoint becomes available."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import os


def main():
    p = argparse.ArgumentParser()
    for name in ('run','data','out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--prefix')
    p.add_argument('--kind',choices=['s1','cnn'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--tasks',type=int,nargs='+',required=True)
    p.add_argument('--trials',type=int,default=8)
    p.add_argument('--per-class',type=int,default=200)
    p.add_argument('--tree',action='store_true')
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    ck = a.run/'mammoth'/'checkpoints'
    prefix = a.prefix or '*'
    deadline = time.monotonic()+7*86400
    jobs = [('probe',t) for t in a.tasks]
    if a.tree:
        jobs += [('tree',t) for t in a.tasks]
    errors = []
    waiting = None
    while jobs:
        for mode,t in jobs:
            end = t + int(mode=='tree')
            ready = list(ck.glob(f'{prefix}_{end-1}_rng.pt'))
            if not ready:
                continue
            assert len(ready)==1,ready
            name = ready[0].name.removesuffix(f'_{end-1}_rng.pt')
            base = ck/f'{name}_{t-1}.pt'
            assert base.exists(),base
            dest = a.out/f'{mode}_{t}'
            if mode=='probe':
                cmd = ['step_probe.py','--checkpoint',base,'--backbone',a.kind,'--device','cpu',
                       '--task',t,'--trials',a.trials,'--epsilon',0.05]
            else:
                cmd = ['midpoint.py','--checkpoint',ck,'--prefix',name,'--steps',t,end]
            cmd += ['--batch',32,'--seed',a.seed,'--data',a.data,'--threads',a.threads,
                    '--per-class',a.per_class,'--out',dest]
            cmd = [sys.executable,'-u',Path(__file__).with_name(cmd[0]),*cmd[1:]]
            print('RUN',*cmd[2:],flush=True)
            result = subprocess.run(list(map(str,cmd)))
            if result.returncode:
                errors.append((mode,t))
                print('FAILED',mode,t,result.returncode,flush=True)
            else:
                print('FINISHED',mode,t,flush=True)
            jobs.remove((mode,t))
            break
        else:
            if time.monotonic()>deadline or (a.run/'train.exit').exists() or a.prefix:
                raise RuntimeError(f'Missing checkpoints for {jobs}')
            if waiting!=jobs:
                waiting = jobs.copy()
                print('WAIT',waiting,flush=True)
            time.sleep(120)
    if errors:
        raise RuntimeError(errors)
    print('ALL_DONE',flush=True)


if __name__=='__main__':
    main()
