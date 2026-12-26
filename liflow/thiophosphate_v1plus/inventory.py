import hashlib, json, numpy as np, pandas as pd
from collections import Counter
from pathlib import Path
inv=pd.read_csv('../thiophosphate_v3/inventory.csv')
inv=inv[inv.formula.isin(['Li6PS5Cl','Li6PS5I','Li6PS5Br'])].copy()
data=json.load(open('training.json'))
assert len(inv)==7 and sum(data['pairs'].values())==7793 and dict(zip(inv.key,inv.pairs))==data['pairs']
for k in inv.key:
 p=Path('../routeB/pairs' if k.startswith('Li6') else 'pairs')/(k+'.npz')
 a=np.load(p)
 assert set(a['z'])=={3,15,16,17 if 'Cl' in k else 35 if 'Br' in k else 53}
 assert hashlib.sha256(p.read_bytes()).hexdigest()==inv.loc[inv.key==k,'sha256'].item()
for n in [120,360]:
 c=Counter(k for row in data['loss'][:n//3] for k in row)
 inv['steps'+str(n)]=inv.key.map(c)
 assert all(inv.groupby('formula')['steps'+str(n)].sum()==n//3)
inv=inv.drop(columns='steps')
print(inv.groupby('formula')[['steps120','steps360','pairs','ps']].sum())
inv.to_csv('training_data.csv',index=False)
