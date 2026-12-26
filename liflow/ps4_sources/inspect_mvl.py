import gzip,json,numpy as np
from ase.data import atomic_numbers
a=json.load(gzip.open('../routeB/mat.gz'))
ok={}
for r in a:
 f=r['formula']
 if f in ok or f in ['Li7P3S11','Li29Si(PS4)11','Li16BP5S22','Li29Sn(PS4)11','Li12Mg(P3S11)2','Li15SiP5S22']:continue
 s=r['structure']; zs=[v['species'][0]['element'] for v in s['sites']]
 if not {'Li','P','S'}<=set(zs) or 'O' in zs: continue
 if any(len(v['species'])!=1 or v['species'][0]['occu']!=1 for v in s['sites']): continue
 z=np.array([atomic_numbers[k] for k in zs])
 if min(np.load('../liflow_1224/data/elements.npy')[z])<0:continue
 c=np.array(s['lattice']['matrix']); x=np.array([v['xyz'] for v in s['sites']])
 if np.linalg.norm(np.linalg.inv(c),axis=0).max()>=.2:continue
 d=(x[:,None]-x)@np.linalg.inv(c);dist=np.linalg.norm((d-d.round())@c,axis=-1)+np.eye(len(x))*100
 if dist.min()<1.7 or not np.all((dist[z==15][:,z==16]<2.55).sum(1)==4):continue
 ok[f]=dict(id=r['simulation_id'],z=z.tolist(),cell=c.tolist(),x=x.tolist())
 print(f,r['simulation_id'],len(x),round(dist.min(),2))
json.dump(ok,open('structures.json','w'))
