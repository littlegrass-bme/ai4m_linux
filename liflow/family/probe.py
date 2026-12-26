from pathlib import Path
import sys, csv, numpy as np
out=Path(__file__).resolve().parent
previous=out.parent/'liflow_1224'
sys.path.insert(0,str(previous))
import core
from core import torch, ten
P,C=core.getmodel(),core.getmodel('C')
original=core.headvec(P)
P.load_state_dict(torch.load(previous/'run/full.pt',map_location='cpu',weights_only=True))
tuned=core.headvec(P)
core.ROOT=out
np.save(out/'data/elements.npy',np.load(previous/'data/elements.npy'))
@torch.no_grad()
def advance(model,s,x,noise):
    graph=s.graph(x)
    pos=graph['positions_1']+ten(noise.reshape(-1,3))
    for i in range(10):
        graph.update(positions_2=pos,time=torch.full_like(graph['temp'],i/10))
        pos=pos+model(graph)/10
    return pos.cpu().numpy().reshape(x.shape)
def score(x):
    d=s.centered(x[-1]-x[0])
    return [np.square(d[:,mask]).sum(-1).mean(1) for mask in (s.li,~s.li)]
rows=[]
for temp in [648,498,598,548,573]:
    raw=np.load(out.parents[1]/f'project/Liflow/scan/gate/r{temp}.npz')
    key=f'beta{temp}'
    np.savez(out/f'data/{key}',x=raw['x'],cell=raw['L'],z=raw['Z'],T=temp,dt=1.)
    s=core.Set(key)
    assert s.n==128 and sum(s.li)==48
    starts=np.arange(4)*25
    data={'MACE':s.x[starts[None,:]+np.arange(26)[:,None]]}
    for label,head in [('base',original),('LGPS_ft',tuned)]:
        core.applyhead(P,head)
        rng=np.random.default_rng(20261225)
        frames=[s.x[starts]]
        for step in range(25):
            x=frames[-1]
            p=advance(P,s,x,rng.normal(size=x.shape)*s.std[None,:,None])
            y=advance(C,s,p,np.zeros_like(x))
            assert np.isfinite(y).all() and max(abs(p-x).max(),abs(y-x).max())<20
            frames.append(x+s.centered(y-x,False))
        data[label]=np.stack(frames)
    np.savez(out/f'roll_{temp}',**data)
    for label,x in data.items():
        li,host=score(x)
        print(temp,label,li.mean(),host.mean(),flush=True)
        rows.extend([temp,label,k,li[k],host[k]] for k in range(4))
    with (out/'msd.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['K','model','window','Li_MSD25_A2','host_MSD25_A2'])
        writer.writerows(rows)
