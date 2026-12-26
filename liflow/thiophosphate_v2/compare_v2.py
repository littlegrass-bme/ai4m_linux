from pathlib import Path
import json,numpy as np,pandas as pd,hashlib
from collections import Counter
old=Path('../thiophosphate')
def load(d):
 tag=json.load(open(d/'selection.json'))['selected']
 assert (d/(tag[:-5]+'.pt')).read_bytes()==(d/'P_thiophosphate.pt').read_bytes()
 a=pd.read_csv(d/'heldout.csv').query('tag==@tag').sort_values('key').set_index('key')
 b=pd.read_csv(d/'streams.csv').query('tag==@tag').pivot(index='key',columns='stream',values='D').loc[a.index].values
 assert b.shape==(8,6) and np.allclose(np.median(b,1),a.D,atol=1e-13)
 assert np.allclose(abs(np.log10(a.D/a.ref_D)),a.err_D)
 return a,b,tag
a,x,t=load(old)
b,y,u=load(Path('.'))
assert a.index.equals(b.index) and np.allclose(a.ref_D,b.ref_D)
for k in ['bench','study','metrics','analyze','structure']:
 assert Path(k+'.py').read_bytes()==(old/(k+'.py')).read_bytes()
c=a[['formula','T','ref_D']].copy()
for label,d in [('V1',a),('V2',b)]:
 c[label]=d.D
 c[label+'_err']=d.err_D
 print(label,d[['err_D','err_early','err_late','fourfold']].mean().to_dict(),abs(d.D/d.ref_D-1).mean(),d.groupby('T').err_D.mean().to_dict(),d.failed.sum(),d.extra.sum(),d.minimum.min())
c['gain_dex']=a.err_D-b.err_D
c.to_csv('comparison.csv')
print(t,u,c.to_string())
idx=np.random.default_rng(879).integers(0,6,(10000,1,6))
def err(z):
 return abs(np.log10(np.median(z[np.arange(8)[None,:,None],idx],axis=2)/a.ref_D.values)).mean(1)
print('paired gain',np.quantile(err(x)-err(y),[.025,.5,.975]))
for d in (a,b):print('no66',d[d.i!=66].err_D.mean())
print(Counter(k for r in json.load(open('training.json'))['loss'][:int(u[1:-5])//4] for k in r))
