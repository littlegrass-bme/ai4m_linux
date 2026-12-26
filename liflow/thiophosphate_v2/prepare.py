from pathlib import Path
import numpy as np,gzip,json,hashlib
from ase.data import atomic_numbers
for h in ('Cl','I'):
 for o in (0,100):
    xs=[];ii=[]
    for r in range(1,6):
        f=f'raw/{h}-{o}-{r}-'
        t=np.loadtxt(f+'frame_numbers.dat.gz')
        assert (np.diff(t)==50).all()
        with gzip.open(f+'actual_XDATCAR.gz','rt') as g: l=g.readlines()
        c=np.loadtxt(l[2:5])*float(l[1])
        a=np.repeat([atomic_numbers[k] for k in l[5].split()],list(map(int,l[6].split())))
        if r==1:cell=c;z=a
        assert np.allclose(c,cell) and np.array_equal(z,a)
        x=np.loadtxt([s for s in l[7:] if 'configuration' not in s]).reshape(len(t),len(z),3)
        dx=np.diff(x,axis=0)
        x=np.concatenate([x[:1],x[:1]+np.cumsum(dx-dx.round(),0)])@cell
        assert np.isfinite(x).all()
        ii.extend(sum(map(len,xs))+np.arange(len(t)-10))
        xs.append(x)
    i=np.array(ii)
    np.savez(f'pairs/{h}{o}',x=np.concatenate(xs),z=z,cell=cell,T=500,i=i,j=i+10)
    print(h,o,len(i))
root=Path('../liflow_1224/data')
for t in (650,900,1150):
    name=f'LGPS{t}'
    p=root/(name+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.load(open(root/'manifest.json'))['sets'][name]['sha256']
    a=np.load(p)
    assert a['dt']==.015 and a['T']==t and abs(np.diff(a['x'],axis=0)).max()<1
    i=np.arange(len(a['x'])-67)
    np.savez('pairs/'+name,**a,i=i,j=i+67)
    print(name,len(i))
