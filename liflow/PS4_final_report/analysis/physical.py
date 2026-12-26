from common import *
import pandas as pd
from scipy.stats import wasserstein_distance as wd
from itertools import combinations
R=E.parent/'tables'
def path(key,i,j=0,rep=0):
 if i in (1,2) and j==0:return B/'runs'/f"{key}-{'V1' if i==1 else 'V1plus'}_{rep}extra.npz"
 return E/'runs'/f"{key}-A{i}_{'rep_' if rep else j}extra.npz"
def data(s,key):
 a=np.load(path(key,2))
 ref=s.x[a['start'][None,:]+np.arange(41)[:,None]*67]
 yield 'AIMD',ref[:,::2].astype(float)
 for i in range(3):
    v=np.concatenate([np.load(path(key,i,rep=r))['x'] for r in range(2)],1)
    assert np.allclose(v[0,:6],ref[0])
    yield 'A'+str(i),v
def mic(x,L):return x-L*np.rint(x/L)
def go():
 mot=[]; sta=[];pdf=[];rdf=[]; shp=[];coords=[]
 for t in [650,900,1150]:
    key=f'LGPS{t}';s=system(key);L=s.cell.diagonal()
    for m,x in data(s,key):
        x=x[5:];x=s.centered(x-x[:1])+x[:1]
        li=x[:,:,s.li];host=x[:,:,~s.li];h=10
        bins=np.arange(0,6.01,.05)
        for b,c,r in [(3,16,'Li-S'),(3,3,'Li-Li'),(15,16,'P-S'),(32,16,'Ge-S')]:
            count=np.zeros(len(bins)-1)
            for u in x:
                dv=mic(u[:,s.z==b,None,:]-u[:,None,s.z==c,:],L)
                d=np.linalg.norm(dv,axis=-1)
                count+=np.histogram(d[d>0],bins)[0]
            g=count*L.prod()/(4*np.pi/3*np.diff(bins**3)*len(x)*x.shape[1]*(s.z==b).sum()*((s.z==c).sum()-int(b==c)))
            rdf.extend((t,m,r,v+.025,w) for v,w in zip(bins[:-1],g))
        v=mic(x[:,:,None,s.z==16,:]-x[:,:,s.z==15,None,:],L)
        d=np.linalg.norm(v,axis=-1)
        ids=np.argsort(d,axis=-1)[...,:4]
        def unit(ii):
            y=np.take_along_axis(v,ii[...,None],axis=-2)
            return y/np.linalg.norm(y,axis=-1,keepdims=True)
        u=unit(ids)
        ang=np.concatenate([np.degrees(np.arccos(np.clip((u[...,i,:]*u[...,j,:]).sum(-1),-1,1))).ravel() for i,j in combinations(range(4),2)])
        u=unit(np.broadcast_to(ids[0:1],ids.shape))
        a=np.diff(li,axis=0)
        corr=np.sum(a[1:]*a[:-1])/np.sqrt(np.sum(a[1:]**2)*np.sum(a[:-1]**2))
        sta.append([t,m,((d<2.55).sum(-1)==4).mean(),np.sqrt(np.mean((ang-109.4712)**2)),corr])
        for k in range(1,26):
            y=li[k:]-li[:-k];z2=(y*y);r2=z2.sum(-1);ms=r2.mean()
            co=np.mean((u[k:]*u[:-k]).sum(-1))
            mot.append([t,m,k,k*1.005,ms,z2[...,2].mean(),z2[...,:2].sum(-1).mean(),((host[k:]-host[:-k])**2).sum(-1).mean(),.6*np.mean(r2**2)/ms**2-1,np.mean(np.sum(y.sum(-2)**2,-1))/s.li.sum()/ms,co])
            if k in (1,5,10,20):
                radii=np.sqrt(r2).ravel()
                if m=='AIMD':coords.append(radii)
                rr=coords[[1,5,10,20].index(k)-4] if m!='AIMD' else radii
                shp.append([t,m,k,wd(rr,radii),wd(rr/np.sqrt(np.mean(rr**2)),radii/np.sqrt(ms))])
                for norm in (0,1):
                    step=.05 if norm else .1
                    hist,edges=np.histogram(radii/np.sqrt(ms) if norm else radii,bins=np.arange(0,151)*step)
                    pdf.extend((t,m,k,norm,v+step/2,w/len(radii)/step) for v,w in zip(edges[:-1],hist))
 for name,rows,cols in [('motion',mot,'K model lag ps msd c ab host alpha2 ratio orientation'),('structure',sta,'K model tetra rmsangle corr'),('pdf',pdf,'K model lag norm r prob'),('rdf',rdf,'K model pair r g'),('shape',shp,'K model lag W Wnorm')]:
    pd.DataFrame(rows,columns=cols.split()).to_csv(R/(name+'.csv'),index=False)
if __name__=='__main__':go()
