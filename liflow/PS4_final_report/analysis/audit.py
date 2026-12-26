from common import *
from ase.formula import Formula
import pandas as pd,hashlib
R=E.parent/'tables'
def reduced(f):return tuple(sorted(Formula(f).reduce()[0].count().items()))
forms='Li10GeP2S12 Li6PS5Cl Li6PS5I Li6PS5Br Li7P3S11 Li29SiP11S44 Li12MgP6S22 Li15SiP5S22 Li16BP5S22 Li29SnP11S44'.split()
rows=[]
for p in E.glob('index_data_universal*csv'):
 d=pd.read_csv(p)
 d['id']=d.comp.apply(reduced)
 for f in forms:
    m=d[d.id.map(lambda x:x==reduced(f))]
    rows.append([p.name.split('_')[-2],int(d.temp.iloc[0]),f,len(d),len(m),'/'.join(m.name)])
z=pd.DataFrame(rows,columns=['split','T','formula','all','n','ids'])
print(z.query('n>0').to_string(index=False));assert len(z)==80
z.to_csv(R/'pretraining.csv',index=False)
for p in [B,V]:
 assert (p/'P_thiophosphate.pt').read_bytes()==(p/'p120.pt').read_bytes()
for _,r in pd.read_csv(B/'training_data.csv').iterrows():
 p=(D/'routeB/pairs' if r.key.startswith('Li6') else B/'pairs')/(r.key+'.npz')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r.sha256
print('PASS')
