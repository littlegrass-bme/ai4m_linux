"""Matched-noise rollouts. Six noise streams per condition. The ordered cells share a starting structure."""
from core import *
from verify import readheads
import time,sys
root=ROOT/'repeat'/'roll';root.mkdir(exist_ok=True)
heads=readheads();P=getmodel();C=getmodel('C')
ns=6;nsteps=70;nf=10
@torch.no_grad()
def integrate(model,s,x,noise):
    g=s.graph(x);base=g['positions_1'];u=base+ten(noise.reshape(-1,3))
    t=torch.zeros_like(g['temp'])
    for i in range(nf):
        g['positions_2']=u;g['time']=t.fill_(i/nf)
        u=u+model(g)/nf
    return u.cpu().numpy().reshape(x.shape)
def run(name,tags):
    s=Set(name)
    # Paired random streams for all models. No restarts or replacement of failed seeds.
    ids=np.linspace(4400,4700,ns,dtype=int) if len(s.x)>1 else np.zeros(ns,int)
    xstart=s.x[ids].astype('f8')
    for tag in tags:
        path=root/f'{name}_{tag}.npz'
        if path.exists():
            h=np.load(path);assert h['nf']==nf and len(h['x'])==nsteps+1 and np.array_equal(h['w'],heads[tag]);continue
        applyhead(P,heads[tag]);x=xstart.copy();xs=[x.copy()]
        rng=np.random.default_rng(20261225)
        failed=np.zeros(ns,bool);t=time.time()
        for i in range(nsteps):
            prop=integrate(P,s,x,rng.normal(size=x.shape)*s.std[None,:,None])
            bad=~np.isfinite(prop).all((1,2))|(np.abs(prop-x).max((1,2))>20)
            prop[bad]=x[bad]
            corrected=integrate(C,s,prop,np.zeros_like(x))
            delta=s.centered(corrected-x,framework=False)
            bad|=(np.abs(delta).max((1,2))>20)|~np.isfinite(delta).all((1,2))
            if (bad&~failed).any():print('divergence',name,tag,i+1,bad&~failed,flush=True)
            failed|=bad
            delta[failed]=0
            x=x+delta;frame=x.copy();frame[failed]=np.nan;xs.append(frame)
        np.savez(path,x=np.stack(xs).astype('f4'),w=heads[tag],nf=nf,start=ids,seed=20261225,failed=failed)
        print(name,tag,round(time.time()-t,1),'s',flush=True)
if __name__=='__main__':
    keys=sys.argv[1:] or ['LGPS900','LGPS1400','CrySF650','Zig650','Zig700','Zig800','Sn650','Si650','Zig900','Si700','Si800','Si900','Sn700','Sn800','Sn900','LGPS650','LGPS1150']
    for k in keys:run(k,['base','full','short','single'] if k in ['LGPS900','LGPS1400','CrySF650','LGPS650','LGPS1150'] else ['base','full'])
