"""Ridge fine-tuning on sufficient statistics of the propagator, solved in float64."""
from pathlib import Path
import numpy as np,os,platform
R=Path(__file__).resolve().parent/'run'
w0=np.load(R/'initial.npy')
def G(key,one=False):
    return np.mean([np.load(R/f'{key}_{i}.npy').sum(axis=0) for i in range(1 if one else 2)],axis=0)
def loss(g,w):
    z=np.r_[w,1.]
    return z@g@z
print('FIT_GUEST',platform.system(),platform.release(),platform.machine(),'PID='+str(os.getpid()))
print('VALID baseline',loss(G('validation'),w0))
for tag in ('short','single','full'):
    g=G('5ps' if tag=='short' else '25ps',tag=='single')
    gv=G('validation',tag=='single')
    A=g[:-1,:-1]
    best=np.inf
    for rho in 10.**np.arange(-5,2):
        lam=rho*np.trace(A)/len(A)
        w=np.linalg.solve(A+lam*np.eye(len(A)),lam*w0-g[:-1,-1])
        val=loss(gv,w)
        print('VALID',tag,float(rho),float(loss(g,w)),float(val))
        if val<best:best,reg,params=val,rho,w
    print('FIT_FINAL',tag,float(reg),float(best),float(loss(G('validation'),params)))
    for i,v in enumerate(params):print('PARAM',tag,i,float(v))
print('FIT_DONE')
