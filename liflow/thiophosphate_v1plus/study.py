from pathlib import Path
import sys, gzip, json
import numpy as np
from ase.data import atomic_numbers, atomic_masses
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'liflow_1224'))
import core
from core import ten,torch
from scipy.constants import elementary_charge,Boltzmann

class Target(core.Set):
    def __init__(self,r):
        a=r['structure']
        self.cell=np.array(a['lattice']['matrix'])
        self.inv=np.linalg.inv(self.cell)
        self.z=np.array([atomic_numbers[v['species'][0]['element']] for v in a['sites']])
        self.x=np.array([[v['xyz'] for v in a['sites']]])
        self.mass=atomic_masses[self.z]
        self.n=len(self.z)
        self.li=self.z==3
        self.temp=r['temperature']
        self.dt=1/67
        self.elements=np.load(core.ROOT/'data/elements.npy')[self.z]
        assert self.elements.min()>=0
        self.std=np.sqrt(8.617333262145e-5*self.temp/self.mass)*np.where(self.li,10.,.316)
        self.nl=core.NeighborList(5.,True)
        self.factor=self.li.sum()*elementary_charge**2/(abs(np.linalg.det(self.cell))*1e-30*Boltzmann*self.temp)*1e-3
        self.ref=r['ionic_conductivity']/self.factor
        self.formula=r['formula']

def system(key):
    if key.startswith('Si'):
        from ase.io import read
        from ase.data import chemical_symbols
        a=read(out.parent/'recheck_1224/lisips_val_150.extxyz',index=0)
        sites=[dict(xyz=x,species=[dict(element=chemical_symbols[z])]) for z,x in zip(a.numbers,a.positions)]
        return Target(dict(structure=dict(lattice=dict(matrix=a.cell.array),sites=sites),
                           temperature=int(key[2:]),ionic_conductivity=np.nan,formula='Li10SiP2S12'))
    if key.startswith('M'):
        mid,temp=key[1:].split('_')
        with gzip.open(out.parent/'routeB/mat.gz') as f:
            row,=[r for r in json.load(f) if r['simulation_id'].startswith(mid+'-1-') and r['temperature']==int(temp)]
        return Target(row)
    return core.Set(key)

cache={}
@torch.no_grad()
def advance(model,s,x,noise):
    g=s.graph(x)
    g['noise']=ten(noise.reshape(-1,3))
    def integrate(a):
        z=a['positions_1']+a['noise']
        for i in range(10):
            z=z+model(dict(a,positions_2=z,time=torch.full_like(a['temp'],i/10)))/10
        return z
    if len(x)!=6:return integrate(g).cpu().numpy().reshape(x.shape)
    m=len(g['shifts'])
    cap=max(15100,((m+999)//1000)*1000)
    key=(model,len(g['temp']),cap)
    # Padding self edges at 100 A have zero cutoff for both positions.
    g['edge_index']=torch.nn.functional.pad(g['edge_index'],(0,cap-m))
    g['shifts']=torch.nn.functional.pad(g['shifts'],(0,0,0,cap-m),value=100.)
    if key not in cache:
        if len(cache)>=4:cache.clear()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):z=integrate(g)
        torch.cuda.current_stream().wait_stream(stream)
        capture=torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):z=integrate(g)
        cache[key]=(capture,g,z)
    capture,buf,z=cache[key]
    for k,v in g.items():buf[k].copy_(v)
    capture.replay()
    return z.cpu().numpy().reshape(x.shape)

class Hybrid:
    def __init__(self,model):
        self.tuned=model
        self.original=core.getmodel()
        self.li=int(np.load(core.ROOT/'data/elements.npy')[3])
    def __call__(self,g):
        return torch.where((g['elements']==self.li)[:,None],self.tuned(g),self.original(g))


def distance(s,x):
    i,j=np.triu_indices(s.n,1)
    v=(x[:,i]-x[:,j])@s.inv
    return np.linalg.norm((v-v.round())@s.cell,axis=-1).min(1)

def roll(key,tag,P,C,s=None,seed=None):
    path=out/'runs'/f'{key}-{tag}.npz'
    if path.exists():return
    if s is None:s=system(key)
    external=isinstance(s,Target)
    steps=110 if external else 40
    start=np.zeros(6,int) if external else np.repeat([500,3500,6500],2)
    frames=[s.x[start].astype(float)]
    assert distance(s,frames[0]).min()>1.7
    repeats=np.zeros((steps,6),int)
    diagnostics=np.full((steps,6,4,2),np.nan)
    corrections=0
    for step in range(steps):
        x=frames[-1]
        y=x.copy()
        idx=np.arange(6)
        for attempt in range(4):
            rng=np.random.default_rng([20261231,step,attempt,sum(map(ord,key)) if seed is None else seed])
            noise=rng.normal(size=x.shape)*s.std[None,:,None]
            prop=advance(P,s,x[idx],noise[idx])
            corr=advance(C,s,prop,np.zeros_like(prop))
            if tag.endswith('extra'):
                bad=distance(s,corr)<1.7
                corrections+=int(bad.sum())
                if bad.any():
                    corr[bad]=advance(C,s,corr[bad],np.zeros_like(corr[bad]))
            if not (np.isfinite(corr).all() and max(abs(prop-x[idx]).max(),abs(corr-x[idx]).max())<20):
                if key!='LGPS1400':raise AssertionError(key)
                raise FloatingPointError(dict(step=step+1,attempt=attempt,streams=idx.tolist(),max_prop=np.abs(prop-x[idx]).max(axis=(1,2)).tolist(),max_corr=np.abs(corr-x[idx]).max(axis=(1,2)).tolist()))
            dist=distance(s,corr)
            diagnostics[step,idx,attempt]=np.stack([distance(s,prop),dist],axis=1)
            y[idx]=x[idx]+s.centered(corr-x[idx],False)
            if tag.endswith('raw'):break
            idx=idx[dist<1.7]
            if not len(idx):break
            repeats[step,idx]+=1
        frames.append(y)
    np.savez(path,x=frames,start=start,repeats=repeats,dist=diagnostics,corrections=corrections)
    print(key,tag,repeats.sum(),repeats.max(),flush=True)
