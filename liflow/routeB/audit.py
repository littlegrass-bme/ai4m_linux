from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import csv,json
root=Path(__file__).resolve().parent
p=np.load(root.parent/'liflow_1224/data/LGPS900.npz')
L=p['cell'].diagonal()
assert np.allclose(np.diag(L),p['cell'])
run=json.loads((root/'training.json').read_text())
for k,v in run['pairs'].items():
    z=np.load(root/'pairs'/(k+'.npz'))['z']
    assert 32 not in z and v>0
    print(k,np.unique(z,return_counts=True))
assert len(run['pairs'])==6 and all(set(row)==set(run['pairs']) for row in run['loss'])
a,b=[np.load(root/(tag+'.npz')) for tag in ['base_gpu','tuned']]
assert np.array_equal(a['ref'],b['ref']) and np.array_equal(a['pred'][0],b['pred'][0])
with (root/'contacts.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['model','start','step','min_A','atom_index_0','atom_index_1','Z0','Z1'])
    for model,x in [('AIMD',a['ref']),('base_gpu',a['pred']),('tuned',b['pred'])]:
        for j,start in enumerate(a['starts']):
            for i,r in enumerate(x[:,j]):
                d,k=cKDTree(r%L,boxsize=L).query(r,k=2)
                u=d[:,1].argmin()
                v=k[u,1]
                writer.writerow([model,start,i,d[u,1],u,v,p['z'][u],p['z'][v]])
for tag in ['base_gpu','tuned']:
    data=list(csv.DictReader((root/(tag+'.csv')).open()))
    ref,pred=np.array([float(r['D_cm2_s']) for r in data]).reshape(2,3)
    print(tag,np.median(pred),abs(np.median(pred)/np.median(ref)-1),np.mean(abs(pred/ref-1)))
