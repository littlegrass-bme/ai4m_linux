import numpy as np
import pandas as pd
from pathlib import Path
R=Path("tables")
df=pd.read_csv(R/"all_streams.csv").query("seed==0")
rows=[]
for system,flag in [('LGPS',True),('Mg',False)]:
    ds=df[df.LGPS==flag]
    m={}
    for k in ['A0','A1','A2','A5']:
        a=ds[ds.model==k].sort_values(['key','rep','stream'])
        m[k]=(a.D/a.ref).values.reshape(-1,12)
    for mode in (['stream','start'] if flag else ['stream']):
        if mode=='stream':
            idx=np.random.default_rng(879).integers(0,6,(10000,2,6))+np.array([0,6])[None,:,None]
        else:
            idx=np.random.default_rng(879).integers(0,3,(10000,3,1))*2+np.array([0,1,6,7])
        def error(z):
            return (np.abs(np.log10(z)) if flag else np.abs(np.log10(np.median(z,axis=-1)))).mean(axis=0)
        for k in ['A0','A1','A5']:
            def delta(idx):
                x,y=[v[:,idx.reshape(len(idx),-1)] for v in (m[k],m['A2'])]
                d=error(x)-error(y)
                return d.mean(axis=1) if flag else d
            rows.append([system,mode,k,float(delta(np.arange(12)[None])[0]),*np.quantile(delta(idx),[.025,.975])])
z=pd.DataFrame(rows,columns='system unit base gain low high'.split())
z.to_csv(R/'paired.csv',index=False)
print(z)
