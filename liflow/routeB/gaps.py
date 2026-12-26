import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
def gaps(f):
    x=np.load(f).reshape(1000,-1,3)
    z=np.loadtxt(f.parents[1]/'type.raw',int)
    cell=np.load(f.parent/'box.npy')[0].reshape(3,3)
    dx=np.diff(x,axis=0)@np.linalg.inv(cell)
    dx=((dx-dx.round())@cell).reshape(999,-1)
    force=np.load(f.parent/'force.npy').reshape(x.shape)
    acc=(force*.00964853/np.array([6.94,30.97,32.06])[z,None]).reshape(1000,-1)
    # Velocity Verlet with unequal elapsed times. Test integer multiples of 0.5 fs.
    h=np.arange(1,51)*.5
    cost=np.zeros(len(h))
    prev=[]
    for j,a in enumerate(acc[1:-1]):
        left=dx[j]/h[:,None]+h[:,None]*a/2
        right=dx[j+1]/h[:,None]-h[:,None]*a/2
        distances=(left**2).sum(1)[:,None]+(right**2).sum(1)-2*left@right.T
        total=distances+cost[:,None]
        prev.append(total.argmin(0))
        cost=total.min(0)
    ids=[cost.argmin()]
    for p in prev[::-1]:ids.append(p[ids[-1]])
    steps=np.array(ids[::-1])+1
    v=dx/(steps*.5)[:,None]
    delta=np.diff(v,axis=0)
    pred=acc[1:-1]*(steps[:-1]+steps[1:])[:,None]*.25
    return steps,np.corrcoef(delta.ravel(),pred.ravel())[0,1]
if __name__=='__main__':
    for f in sorted(root.glob('lps/*/*/*/*/set*/coord.npy')):
        steps,r=gaps(f)
        print(f.parents[4].name,steps.sum(),steps.max(),r,steps[:25])
