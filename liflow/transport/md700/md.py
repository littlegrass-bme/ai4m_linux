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
mid=sys.argv[1]
dest=root/mid
dest.mkdir(exist_ok=True)
with gzip.open(root.parents[1]/'routeB/mat.gz') as file:
    row,=[r for r in json.load(file) if r['simulation_id'].startswith(mid+'-1-') and r['temperature']==700]
s=row['structure']
atoms=Atoms([v['species'][0]['element'] for v in s['sites']],positions=[v['xyz'] for v in s['sites']],cell=s['lattice']['matrix'],pbc=True)
torch.set_num_threads(1)
model=root.parents[2]/'project/Liflow/scan/small.model'
ref=MACECalculator(model_paths=str(model),device='cuda',default_dtype='float32',compute_stress=False)
assert len(atoms)==50
class GraphForce(Calculator):
    implemented_properties=['forces']
    def __init__(self,a):
        super().__init__()
        self.n=len(a)
        extended=a+Atoms('Li2',positions=[[0,0,0],[5.99,0,0]])
        self.data=ref._atoms_to_batch(extended).to_dict()
        self.edges=np.full((2,3000),self.n,np.int64)
        self.edges[1]+=1
        self.shifts=np.zeros((3000,3),np.float32)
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
try:
    atoms.calc=GraphForce(atoms)
except RuntimeError as e:
    print(str(e)[:350],flush=True)
    atoms.calc=ref
rng=np.random.default_rng(1729)
MaxwellBoltzmannDistribution(atoms,temperature_K=700,rng=rng)
Stationary(atoms)
dyn=Langevin(atoms,2*units.fs,temperature_K=700,friction=.01/units.fs,rng=rng)
start=time.monotonic()
xyz=[]
temps=[]
def record():
    i=dyn.nsteps
    if i in [0,100,5000,55000]:
        discrepancy=abs(atoms.get_forces()-ref.get_forces(atoms)).max()
        print('max force error',i,discrepancy,flush=True)
        assert discrepancy<.002
    xyz.append(atoms.positions.copy())
    temps.append(atoms.get_temperature())
    if i in [100,1000] or i%5000==0:
        elapsed=time.monotonic()-start
        print(mid,i,round(elapsed,1),np.mean(temps[-500:]),flush=True)
        assert np.isfinite(xyz[-1]).all()
        np.savez(dest/'new.npz',x=xyz,T=temps,z=atoms.numbers,cell=atoms.cell.array,elapsed=elapsed)
        (dest/'new.npz').replace(dest/'md.npz')
dyn.attach(record,interval=10)
dyn.run(55000)
