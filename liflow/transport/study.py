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

class Hybrid:
    def __init__(self,model):
        self.tuned=model
        self.original=core.getmodel()
        self.li=int(np.load(core.ROOT/'data/elements.npy')[3])
    def __call__(self,g):
        return torch.where((g['elements']==self.li)[:,None],self.tuned(g),self.original(g))

@torch.no_grad()
def advance(model,s,x,noise):
    g=s.graph(x)
    pos=g['positions_1']+ten(noise.reshape(-1,3))
    for i in range(10):
        g.update(positions_2=pos,time=torch.full_like(g['temp'],i/10))
        pos=pos+model(g)/10
    return pos.cpu().numpy().reshape(x.shape)

def distance(s,x):
    i,j=np.triu_indices(s.n,1)
    v=(x[:,i]-x[:,j])@s.inv
    return np.linalg.norm((v-v.round())@s.cell,axis=-1).min(1)

def roll(key,tag,P,C):
    path=out/'runs'/f'{key}-{tag}.npz'
    if path.exists():return
    s=system(key)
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
            rng=np.random.default_rng([20261227,step,attempt,sum(map(ord,key))])
            noise=rng.normal(size=x.shape)*s.std[None,:,None]
            prop=advance(P,s,x[idx],noise[idx])
            corr=advance(C,s,prop,np.zeros_like(prop))
            if tag.endswith('extra'):
                bad=distance(s,corr)<1.7
                corrections+=int(bad.sum())
                if bad.any():
                    corr[bad]=advance(C,s,corr[bad],np.zeros_like(corr[bad]))
            assert np.isfinite(corr).all() and max(abs(prop-x[idx]).max(),abs(corr-x[idx]).max())<20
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

if __name__=='__main__':
    assert torch.cuda.is_available()
    P,C=core.getmodel(),core.getmodel('C')
    base=P.state_dict()
    base={k:v.cpu().clone() for k,v in base.items()}
    full=torch.load(out.parent/'routeB/propagator.pt',weights_only=True,map_location='cpu')
    clean=torch.load(out/'clean.pt',weights_only=True,map_location='cpu')
    half={k:torch.lerp(v,full[k],.5) if v.is_floating_point() else v for k,v in base.items()}
    weights=dict(base=base,full=full,half=half,clean=clean)
    if sys.argv[1]=='dev':
        keys=['LGPS900']
        tags=['baseraw','fullraw','base','full','half','clean']
    elif sys.argv[1]=='extra':
        keys=['LGPS900','LGPS1150']
        tags=['baseextra','fullextra']
    elif sys.argv[1] in ('hybrid','probe'):
        keys=['LGPS900','LGPS1150'] if sys.argv[1]=='hybrid' else ['M13_700','M504_700']
        tags=['hybridextra']
        weights['hybrid']=full
    elif sys.argv[1]=='confirm':
        keys=[f'M{i}_800' for i in (13,504,51,52,53,66)]
        tags=['baseextra','fullextra']
    elif sys.argv[1]=='silicon':
        keys=['Si700','Si900']
        tags=['base','full']
    else:
        keys=['LGPS650','LGPS1150','CrySF650']+[f'M{i}_{t}' for i in (13,504,51,52,53,66) for t in (700,900)]
        tags=['base',(out/'selection.txt').read_text().strip()]
        torch.save(weights[tags[1]],out/'selected.pt')
    for key in keys:
        for tag in tags:
            P.load_state_dict(weights[tag.removesuffix('raw').removesuffix('extra')])
            roll(key,tag,Hybrid(P) if tag.startswith("hybrid") else P,C)
