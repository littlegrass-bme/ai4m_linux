from common import *
from ase.data import atomic_masses
i,j=map(int,sys.argv[1:])
out=B
assert i in (1,2,3,4) and not (j==0 and i<3)
names=['Li6PS5Cl','Li6PS5I','Li6PS5Br']
rng=np.random.default_rng(20261231+j)
model=core.getmodel().train().requires_grad_(True)
teacher=core.getmodel()
initial={k:v.detach().clone() for k,v in model.named_parameters()}
opt=torch.optim.Adam(model.parameters(),lr=1e-5)
class TrainingSet(core.Set):
    def __init__(self,name):
        a=np.load((out.parent/'routeB/pairs' if name.startswith('Li6') else out/'pairs')/(name+'.npz'))
        self.z=a['z']
        assert 32 not in self.z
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
        return (v-target).square().mean()/target.square().mean().detach()+(0 if i==3 else 2)*anchor
groups=[[names[0],'Cl0','Cl100'],[names[1],'I0','I100'],[names[2]]]
if i==1:groups=[[k] for k in names]
names=sum(groups,[])
sets={n:TrainingSet(n) for n in names}
if i==4:
 for group,total in zip(groups,[580,450]):
    for h,k in enumerate(group):
        a=sets[k];n=total//3+int(h<total%3)
        ids=np.linspace(0,len(a.i)-1,n,dtype=int)
        a.i,a.j=a.i[ids],a.j[ids]
log=[]
for cycle in range(40):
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
    if cycle+1 in (40,80,120):torch.save(model.state_dict(),weight(i,j))
    if cycle%10==9:print(cycle+1,np.mean([v for row in log[-10:] for v in row.values()]),flush=True)
changed=sum((p.detach()!=initial[k]).sum().item() for k,p in model.named_parameters())
print('changed',changed,flush=True)
(E/f'A{i}_{j}.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),changed=changed,pairs=dict(zip(names,[len(s.i) for s in sets.values()])),loss=log),indent=2))
