from pathlib import Path
import numpy as np
import sys,json
from ase.data import atomic_masses
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'liflow_1224'))
import core
from core import torch,ten
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(),flush=True)
names=['Li6PS5Cl','Li6PS5I','Li6PS5Br']
rng=np.random.default_rng(20261231)
model=core.getmodel().train().requires_grad_(True)
teacher=core.getmodel()
initial={k:v.detach().clone() for k,v in model.named_parameters()}
opt=torch.optim.Adam(model.parameters(),lr=1e-5)
class TrainingSet(core.Set):
    def __init__(self,name):
        a=np.load((out.parent/'routeB/pairs' if name.startswith('Li6') else out/'pairs')/(name+'.npz'))
        self.z=a['z']
        assert (32 in self.z)==name.startswith("LGPS")
        self.cell=a['cell']
        self.temp=float(a['T'])
        self.n=len(self.z)
        self.li=self.z==3
        self.mass=atomic_masses[self.z]
        self.elements=np.load(core.ROOT/'data/elements.npy')[self.z]
        assert self.elements.min()>=0
        self.nl=core.NeighborList(5.,True)
        self.std=np.sqrt(8.617333262145e-5*self.temp/self.mass)*np.where(self.li,10.,3.16 if self.temp>1200 else .316)
        self.x=a['x']
        self.i,self.j=a['i'],a['j']
        # Exclude pairs crossing a VASP restart.
        if self.temp==500 and name.startswith('Li6'):
            run=140 if name.endswith('Cl') else 100
            keep=self.i//run==self.j//run
            self.i,self.j=self.i[keep],self.j[keep]
    def loss(self):
        ids=rng.choice(len(self.i),4,replace=False)
        x=self.x[self.i[ids]]
        d=self.centered(self.x[self.j[ids]]-x,False)
        noise=rng.normal(size=x.shape)*self.std[None,:,None]
        t=rng.random((len(x),1,1))
        graph=self.graph(x)
        graph.update(positions_2=ten((x+noise*(1-t)+d*t).reshape(-1,3)),time=ten(np.repeat(t.ravel(),self.n)))
        target=ten((d-noise).reshape(-1,3))
        v=model(graph)
        mask=ten(np.tile(self.li,len(x)),torch.bool)
        anchor=(v[~mask]-teacher(graph)[~mask]).square().mean()
        return (v-target).square().mean()/target.square().mean().detach()+2*anchor
groups=[[names[0],'Cl0','Cl100'],[names[1],'I0','I100'],[names[2]],['LGPS650','LGPS900','LGPS1150']]
groups+=json.loads((out/"groups.json").read_text())
assert len(groups)==15
names=sum(groups,[])
sets={n:TrainingSet(n) for n in names}
log=[]
for cycle in range(24):
    losses={}
    for k in rng.permutation(len(groups)):
        name=groups[k][cycle%len(groups[k])]
        opt.zero_grad(set_to_none=True)
        loss=sets[name].loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[name]=loss.item()
    log.append(losses)
    if cycle+1 in (8,16,24):torch.save(model.state_dict(),out/f"p{15*(cycle+1)}.pt")
    if cycle%8==7:print(cycle+1,np.mean([v for row in log[-8:] for v in row.values()]),flush=True)
changed=sum((p.detach()!=initial[k]).sum().item() for k,p in model.named_parameters())
print('changed',changed,flush=True)
(out/'training.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),changed=changed,pairs=dict(zip(names,[len(s.i) for s in sets.values()])),loss=log),indent=2))
