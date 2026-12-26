import sys,time,json,gzip
from pathlib import Path
import numpy as np
import torch
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
from ase.calculators.calculator import Calculator,all_changes
from matscipy.neighbours import neighbour_list
from mace.calculators import MACECalculator

root=Path(__file__).resolve().parent
structures=json.load(open('structures.json'))
torch.set_num_threads(1)
model=Path.home()/'project/Liflow/scan/small.model'
ref=MACECalculator(model_paths=str(model),device='cuda',default_dtype='float32',compute_stress=False)
class GraphForce(Calculator):
    implemented_properties=['forces']
    def __init__(self,a):
        super().__init__()
        self.n=len(a)
        extended=a+Atoms('Li2',positions=[[0,0,0],[5.99,0,0]])
        self.data=ref._atoms_to_batch(extended).to_dict()
        self.edges=np.full((2,65*self.n),self.n,np.int64)
        self.edges[1]+=1
        self.shifts=np.zeros((65*self.n,3),np.float32)
        self.data['edge_index']=torch.tensor(self.edges,device='cuda')
        self.data['shifts']=torch.tensor(self.shifts,device='cuda')
        self.update_inputs(a)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(6):
                ref.models[0](self.data,compute_stress=False)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.force=ref.models[0](self.data,compute_stress=False)['forces'][:self.n]
    def update_inputs(self,a):
        i,j,S=neighbour_list('ijS',a,6.)
        count=len(i)
        assert count<=self.edges.shape[1]
        # Padding edges only connect the two isolated dummy nodes.
        self.edges[0,:count]=i
        self.edges[1,:count]=j
        self.edges[0,count:]=self.n
        self.edges[1,count:]=self.n+1
        self.shifts[:count]=S@a.cell.array
        self.shifts[count:]=0
        with torch.no_grad():
            self.data['positions'][:self.n].copy_(torch.from_numpy(a.positions))
            self.data['edge_index'].copy_(torch.from_numpy(self.edges))
            self.data['shifts'].copy_(torch.from_numpy(self.shifts))
    def calculate(self,atoms,properties=('forces',),system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        self.update_inputs(atoms)
        self.graph.replay()
        self.results={'forces':self.force.cpu().numpy().astype(float)}

from ase.optimize import FIRE
from ase.io import write
import warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
start=time.monotonic()
ids=list(map(int,sys.argv[1:])) or [485,13,341,261,164,1071,129,1040]
for mid in ids:
 f,row=next((f,r) for f,r in structures.items() if r['id'].split('-')[0]==str(mid))
 init=Atoms(numbers=row['z'],positions=row['x'],cell=row['cell'],pbc=True)
 init.calc=ref
 FIRE(init,logfile=None).run(fmax=.05,steps=150)
 init.calc=GraphForce(init)
 for temp in (500,650,800,950):
    dest=Path(f'md/{mid}_{temp}.npz')
    if dest.exists():continue
    atoms=init.copy()
    atoms.calc=init.calc
    rng=np.random.default_rng(mid*10000+temp)
    MaxwellBoltzmannDistribution(atoms,temperature_K=temp,rng=rng)
    Stationary(atoms)
    dyn=Langevin(atoms,2*units.fs,temperature_K=temp,friction=.01/units.fs,rng=rng)
    xyz=[]; temps=[];errors=[]
    def record():
        i=dyn.nsteps
        if i in (0,100,6000):
            e=abs(atoms.get_forces()-ref.get_forces(atoms)).max()
            assert e<.002,e
            errors.append(e)
        xyz.append(atoms.positions.copy())
        temps.append(atoms.get_temperature())
        if i in (100,1000,6000):
            print(mid,f,temp,i,round(time.monotonic()-start,1),round(np.mean(temps[-500:]),1),flush=True)
            assert np.isfinite(xyz[-1]).all()
    dyn.attach(record,interval=10)
    dyn.run(6000)
    np.savez(dest,x=xyz,temps=temps,T=temp,z=atoms.numbers,cell=atoms.cell.array,errors=errors,formula=f,source=row['id'])
