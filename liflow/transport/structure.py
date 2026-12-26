from metrics import system,out,np,write
from scipy.spatial import cKDTree
from itertools import product
def inspect(s,x):
    # Check P and group-IV tetrahedra against the initial four S neighbours.
    center=np.isin(s.z,[14,15,32,50])
    sulfur=s.z==16
    cut=np.where(s.z[center]==15,2.55,2.95)
    counts=[]
    retention=[]
    for step,r in enumerate(x):
        frac=r@s.inv
        d=frac[:,center,None]-frac[:,None,sulfur]
        d2=np.square((d-d.round())@s.cell).sum(-1)
        if step==0:
            original=np.argsort(d2,axis=-1)[:,:,:4]
        counts.append(np.mean(((d2<cut[None,:,None]**2).sum(-1)==4),axis=1))
        retention.append(np.mean(np.take_along_axis(d2,original,axis=2)<cut[None,:,None]**2,axis=(1,2)))
    # Exact nearest image check for nonorthogonal cells.
    shifts=np.array(list(product([-1,0,1],repeat=3)))@s.cell
    closest=100
    for r in x.reshape(-1,s.n,3):
        pos=((r@s.inv)%1)@s.cell
        tree=cKDTree((pos[None]+shifts[:,None]).reshape(-1,3))
        closest=min(closest,tree.query(pos,k=2)[0][:,1].min())
    return dict(fourfold=np.mean(counts),retained=np.mean(retention),worst_end=np.min(retention[-1]),minimum=closest)
import sys
rows=[]
for file in sorted((out/'runs').glob('*.npz')):
    key,tag=file.stem.split('-')
    if 'hybrid' in sys.argv and tag!='hybridextra':continue
    s=system(key)
    data=np.load(file)
    x=data['x']
    assert np.isfinite(x).all() and np.array_equal(x[0],s.x[data['start']])
    rows.append(dict(key=key,tag=tag,**inspect(s,x)))
    if tag=='base' and key.startswith(('LGPS','CrySF')):
        ref=s.x[data['start'][None,:]+np.arange(41)[:,None]*67]
        rows.append(dict(key=key,tag='AIMD',**inspect(s,ref)))
write('hybrid_structure.csv' if 'hybrid' in sys.argv else 'structure.csv',rows)
