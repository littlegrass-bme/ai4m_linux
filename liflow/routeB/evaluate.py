from pathlib import Path
import sys, csv, numpy as np
out=Path(__file__).resolve().parent
previous=out.parent/'liflow_1224'
sys.path.insert(0,str(previous))
import core
from core import torch, ten
P,C=core.getmodel(),core.getmodel('C')
@torch.no_grad()
def advance(model,s,x,noise):
    graph=s.graph(x)
    pos=graph['positions_1']+ten(noise.reshape(-1,3))
    for i in range(10):
        graph.update(positions_2=pos,time=torch.full_like(graph['temp'],i/10))
        pos=pos+model(graph)/10
    return pos.cpu().numpy().reshape(x.shape)
tag='base_gpu' if torch.cuda.is_available() else 'base'
if len(sys.argv)>1:
    P.load_state_dict(torch.load(sys.argv[1],map_location='cpu',weights_only=True))
    tag='tuned'
s=core.Set('LGPS900')
starts=np.array([500,3500,6500])
rng=np.random.default_rng(20261226)
frames=[s.x[starts].astype(float)]
for step in range(40):
    x=frames[-1]
    p=advance(P,s,x,rng.normal(size=x.shape)*s.std[None,:,None])
    y=advance(C,s,p,np.zeros_like(x))
    assert np.isfinite(y).all() and max(abs(p-x).max(),abs(y-x).max())<20
    frames.append(x+s.centered(y-x,False))
ref=s.x[starts[None,:]+np.arange(41)[:,None]*67]
np.savez(out/f'{tag}.npz',pred=frames,ref=ref,starts=starts)
with open(out/f'{tag}.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['model','start','D_cm2_s','Li_MSD10_A2','host_MSD10_A2'])
    for label,traj in [('AIMD',ref),(tag,np.stack(frames))]:
        a=traj[5:]
        lags=np.arange(6,16)
        d2=np.stack([np.square(s.centered(a[k:]-a[:-k])).sum(-1).mean(0) for k in lags])
        li=d2[:,:,s.li].mean(2)
        D=np.polyfit(lags*67*s.dt,li,1)[0]*1e-4/6
        print(label,D,np.median(D))
        for row in zip(starts,D,li[4],d2[4,:,~s.li].mean(0)):
            w.writerow([label,*row])
