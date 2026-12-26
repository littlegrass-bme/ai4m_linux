from gaps import gaps,root,np
import gzip,tarfile,xml.etree.ElementTree as ET
from ase.data import atomic_numbers
out=root/'pairs'
out.mkdir(exist_ok=True)
def save(name,z,cell,x,T,t):
    z=np.asarray(z)
    b=np.linalg.inv(cell)
    dx=np.diff(x,axis=0)
    x=np.concatenate([x[:1],x[:1]+np.cumsum(dx-np.round(dx),axis=0)])@cell
    delta=(x[:,z==15,None,:]-x[:,None,z==16,:])@b
    bonds=(np.linalg.norm((delta-delta.round())@cell,axis=-1)<2.55).sum(-1)
    j=np.abs(t[None,:]-t[:,None]-1000).argmin(1)
    i=np.where(abs(t[j]-t-1000)<=6)[0]
    j=j[i]
    print(name,T,len(t),t[-1],len(i),np.mean(bonds==4),np.mean(bonds[0]==4),np.max(abs(np.diff(x,axis=0))),flush=True)
    assert len(i)>0 and np.isfinite(x).all()
    np.savez(out/name,x=x,z=z,cell=cell,T=T,t_fs=t,i=i,j=j)
for hal in ['Cl','I']:
    rows=[]
    for run in range(1,6):
        with gzip.open(root/f'data/{hal}-{run}.gz','rt') as f:
            lines=f.readlines()
        cell=np.loadtxt(lines[2:5])
        z=np.repeat([atomic_numbers[s] for s in lines[5].split()],list(map(int,lines[6].split())))
        arr=np.loadtxt([v for v in lines[7:] if 'configuration' not in v]).reshape(-1,len(z),3)
        rows.extend(arr)
    save('Li6PS5'+hal,z,cell,np.array(rows),500,np.arange(len(rows))*100.)
for f in sorted(root.glob('lps/*/*/*/*/set*/coord.npy')):
    steps,r=gaps(f)
    assert r>.98
    cell=np.load(f.parent/'box.npy').reshape(-1,3,3)
    assert np.allclose(cell,cell[0])
    z=np.array([3,15,16])[np.loadtxt(f.parents[1]/'type.raw',int)]
    x=np.load(f).reshape(-1,len(z),3)@np.linalg.inv(cell[0])
    save(f.parents[4].name,z,cell[0],x,3000,np.r_[0,steps.cumsum()]*.5)
with tarfile.open(root/'gem.bz2') as tar:
    xml=ET.parse(tar.extractfile('vasprun.xml'))
def vectors(node):
    return np.array([list(map(float,v.text.split())) for v in node.findall('v')])
z=[atomic_numbers[e.text.strip()] for e in xml.findall(".//array[@name='atoms']/set/rc/c[1]")]
frames=xml.findall('./calculation/structure')
cell=vectors(frames[0].find("crystal/varray[@name='basis']"))
x=np.stack([vectors(fr.find("varray[@name='positions']")) for fr in frames])
save('Li6PS5Br',z,cell,x,650,np.arange(len(x))*2.)
