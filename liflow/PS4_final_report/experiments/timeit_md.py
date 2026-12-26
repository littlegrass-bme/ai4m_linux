from zig import *
import time
from ase import units
from ase.md.nose_hoover_chain import NoseHooverChainNVT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution,Stationary
from mace.calculators import MACECalculator
torch.set_num_threads(1)
def now():
 torch.cuda.synchronize()
 return time.perf_counter()
rows=[]
def record(label,n,r,ps,seconds,load_s,warm,correct=0,retry=0):
 rows.append(dict(model=label,n=n,rep=r,ps=ps,seconds=seconds,ps_h=ps*3600/seconds,load=load_s,warm=warm,peak_MiB=torch.cuda.max_memory_allocated()/1048576,corrections=correct,retries=retry))
 print(rows[-1],flush=True)
t=now()
P,C=core.getmodel(),core.getmodel('C')
load(P,2);s=target(700);load_s=now()-t
for n in [1,6]:
 def run(k,seed):
    x=np.repeat(s.x,n,axis=0);rng=np.random.default_rng(seed);c=r=0
    for step in range(k):
        for tries in range(4):
            prop=advance(P,s,x,rng.normal(size=x.shape)*s.std[None,:,None])
            y=advance(C,s,prop,np.zeros_like(prop))
            bad=distance(s,y)<1.7
            if bad.any():
                c+=bad.sum();y[bad]=advance(C,s,y[bad],np.zeros_like(y[bad]))
            if (distance(s,y)>=1.7).all():break
            r+=1
        else:raise ValueError()
        x=x+s.centered(y-x,False)
    return int(c),r
 t=now();run(5,123);warm=now()-t
 for j in range(3):
    torch.cuda.reset_peak_memory_stats();t=now();c,r=run(20,830+j)
    record('V1+',n,j,20*n,now()-t,load_s,warm,c,r)
import gc
del P,C
study.cache.clear();gc.collect();torch.cuda.empty_cache()
t=now()
a.calc=MACECalculator(model_paths=str(Path.home()/'project/migration/weights/2023-12-03-mace-128-L1_epoch-199.model'),device='cuda',default_dtype='float32',compute_stress=False)
load_s=now()-t
MaxwellBoltzmannDistribution(a,temperature_K=700,rng=np.random.default_rng(921))
Stationary(a)
dyn=NoseHooverChainNVT(a,timestep=units.fs,temperature_K=700,tdamp=100*units.fs)
t=now();dyn.run(50);warm=now()-t
for j in range(3):
 torch.cuda.reset_peak_memory_stats();t=now();dyn.run(100)
 record('MACE',1,j,.1,now()-t,load_s,warm)
import pandas as pd
pd.DataFrame(rows).to_csv(E.parent/'tables/timing.csv',index=False)
