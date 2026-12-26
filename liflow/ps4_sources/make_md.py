from pathlib import Path
s=Path('../transport/md700/md.py').read_text()
s=s[:s.index('mid=sys')] + '''structures=json.load(open('structures.json'))
torch.set_num_threads(1)
model=Path.home()/'project/Liflow/scan/small.model'
''' +s[s.index('ref=MACE'):s.index('assert len(atoms)')] +s[s.index('class GraphForce'):s.index('try:')].replace('(2,3000)','(2,65*self.n)').replace('(3000,3)','(65*self.n,3)')
s+="""
from ase.optimize import FIRE
from ase.io import write
import warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
start=time.monotonic()
ids=[485,13,341,261,164,1071,129,1040]
for mid in ids:
 f,row=next((f,r) for f,r in structures.items() if r['id'].split('-')[0]==str(mid))
 init=Atoms(numbers=row['z'],positions=row['x'],cell=row['cell'],pbc=True)
 init.calc=GraphForce(init)
 FIRE(init,logfile=None).run(fmax=.05,steps=150)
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
"""
Path('md_run.py').write_text(s)
