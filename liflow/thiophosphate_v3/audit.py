from pathlib import Path
import json,hashlib,collections
import numpy as np,pandas as pd
from ase.formula import Formula
a=json.load(open('training.json'))
tag=json.load(open('selection.json'))['selected']
n=int(tag[1:-5])
used=collections.Counter(k for r in a['loss'][:n//15] for k in r)
assert sum(used.values())==n and len(used)==54 and len(a['loss'])==24
qc=pd.read_csv('qc.csv').set_index('name')
assert len(qc)==44 and qc.accepted.all()
rows=[]
for k,count in used.items():
 p=Path('../routeB/pairs' if k.startswith('Li6') else 'pairs')/(k+'.npz')
 data=np.load(p); T=int(data['T'])
 if k.startswith('MACE'):
    f=qc.loc[k,'formula']; duration=10.; src='MACE-MD'
    assert count==n//60
 elif k.startswith('LGPS'):
    f='Li10GeP2S12';duration=(len(data['x'])-1)*.015;src='AIMD'
 else:
    f=k if k.startswith('Li6') else 'Li6PS5'+('Cl' if k.startswith('Cl') else 'I')
    duration=(len(data['x'])-5)*.1 if T==500 else (len(data['x'])-1)*.002;src='AIMD'
 assert not any(Formula(f).reduce()[0]==Formula(g).reduce()[0] for g in ['Li7P3S11','Li29SiP11S44','Li12MgP6S22','Li15SiP5S22','Li16BP5S22','Li29SnP11S44'])
 rows.append(dict(source=src,formula=f,T=T,key=k,steps=count,pairs=a['pairs'][k],ps=duration,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
df=pd.DataFrame(rows).sort_values(['source','formula','T'])
assert df.formula.nunique()==15 and len(df.groupby(['formula','T']))==50 and (df.groupby('formula').steps.sum()==n//15).all()
df.to_csv('inventory.csv',index=False)
print(df.groupby('source')[['pairs','steps','ps']].sum())
