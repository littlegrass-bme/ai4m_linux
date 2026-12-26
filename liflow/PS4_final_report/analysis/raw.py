import numpy as np, json,hashlib,pandas as pd
from pathlib import Path
from ase.io.trajectory import Trajectory
from ase.io import read
p=Path.home()/'project'
cif=Path('experiments/qi_zig2_relaxed.cif')
sha=hashlib.sha256(cif.read_bytes()).hexdigest()
a=read(cif)
li=a.numbers==3
mass=a.get_masses()
def calc(x):
 x=x-np.average(x[:,~li],weights=mass[~li],axis=1)[:,None]
 d=np.array([np.mean(np.sum((x[i:,li]-x[:-i,li])**2,axis=-1)) for i in range(1,36)])
 def slope(i,j):return np.polyfit(np.arange(i,j+1),d[i-1:j],1)[0]*1e-4/6
 return slope(10,30),slope(5,20),slope(15,35),np.polyfit(np.log(np.arange(10,31)),np.log(d[9:30]),1)[0],np.mean(np.sum((x[10:,~li]-x[:-10,~li])**2,axis=-1))
def raw(folder):
 meta=json.load(open(folder/'run.json'))
 assert meta['structure_sha256']==sha and meta['coordinate_mode']=='continuous' and meta['step_fs']*meta['stride']==10
 xs=[]
 for end in range(10000,110001,1000):
    with Trajectory(folder/f'chunk-{end:09d}/trajectory.traj') as tr:
        assert len(tr)==50+(end==500)
        b=tr[-1]
        assert np.array_equal(b.numbers,a.numbers) and np.allclose(b.cell,a.cell)
        xs.append(b.positions)
 return np.array(xs)
if __name__=='__main__':
 rows=[]
 for base in [p/'results/production',p/'results/pilot',p/'round2/runs',p/'ensemble/local/control/runs']:
    for folder in sorted(base.glob('qi_zig2_*')):
        if not (folder/'chunk-000110000/trajectory.traj').exists():continue
        print(folder,flush=True)
        m=json.load(open(folder/'run.json'))
        x=raw(folder)
        rows.append([folder.name,m['model'],m['temperature_K'],m['seed'],m['checkpoint_sha256'],*calc(x)])
 assert rows, "missing historical ASE trajectories"
 pd.DataFrame(rows,columns=['id','model','K','seed','sha','D','early','late','alpha','host10']).to_csv('tables/raw_md.csv',index=False)
