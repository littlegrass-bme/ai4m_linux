"""Matched-length, multi-origin Li tracer diffusion. Failed runs retained in the audit."""
from pathlib import Path
import csv, numpy as np
R=Path(__file__).resolve().parent
O=R/'run'
def write(f,rows):
    with (O/f).open('w',encoding='utf-8-sig',newline='') as s:
        c=csv.DictWriter(s,fieldnames=list(rows[0]))
        c.writeheader();c.writerows(rows)
with (R/'qi.csv').open(encoding='utf-8-sig') as f:
    qi={int(r['temperature_K']):10**(-4-2*(float(r['marker_y_px'])-785)/183) for r in csv.DictReader(f)}
def metrics(x,z,dt):
    x=x.astype(float)
    li=z==3
    mw=np.array([{14:28.085,15:30.973761998,16:32.06,32:72.63,50:118.71}[i] for i in z[~li]])
    x=x-np.average(x[:,~li],axis=1,weights=mw)[:,None,:]
    x=x[5:]
    def msd(a):
        return np.array([np.mean(np.sum((a[k:]-a[:-k])**2,axis=-1)) for k in range(1,21)])
    m=msd(x[:,li]);f=msd(x[:,~li])
    t=np.arange(1,21)*dt
    def D(a,b):
        sl=slice(a-1,b)
        return np.polyfit(t[sl],m[sl],1)[0]*1e-4/6
    alpha=np.polyfit(np.log(t[5:15]),np.log(m[5:15]),1)[0]
    return dict(D=D(6,15),D_4_12=D(4,12),D_9_19=D(9,19),alpha=alpha,Li10=m[9],host10=f[9]),m,f
def main():
    rows=[];summary=[];curves=[];rg={}
    for path in sorted((O/'roll').glob('*.npz')):
        k,tag=path.stem.split('_')
        p=np.load(path);q=np.load(R/'data'/(k+'.npz'))
        x=p['x'];z=q['z'];T=int(q['T']);dt=67*float(q['dt'])
        assert x.shape==(71,6,len(z),3)
        assert (x[0]==q['x'][p['start']]).all()
        assert np.array_equal(p['failed'],~np.isfinite(x).all((0,2,3)))
        if k not in rg:
            rg[k]=p['start']
            if len(q['x'])>1:
                ref=q['x'][np.arange(71)[:,None]*67+p['start'][None]]
            else:ref=None
        else:
            assert np.array_equal(rg[k],p['start'])
            ref=None
        for name,xx in [('trajectory',ref),(tag,x)]:
            if xx is None:continue
            vals=[];ms=[];fs=[]
            for j,a in enumerate(xx.transpose(1,0,2,3)):
                ok=np.isfinite(a).all(axis=(1,2))
                d={key:np.nan for key in ['D','D_4_12','D_9_19','alpha','Li10','host10']}
                if ok.all():
                    d,m,f=metrics(a,z,dt)
                    vals.append(d);ms.append(m);fs.append(f)
                rows.append(dict(system=k,T=T,model=name,stream=j,start=int(p['start'][j]),complete=int(ok.all()),last_step=int(ok.sum()-1),**d))
            pick=lambda key:np.array([v[key] for v in vals])
            med=lambda key:np.median(pick(key)) if vals else np.nan
            ds=pick('D')
            summary.append(dict(system=k,T=T,model=name,n=len(vals),D=med('D'),lo=min(ds,default=np.nan),hi=max(ds,default=np.nan),
                early=med('D_4_12'),late=med('D_9_19'),alpha=med('alpha'),alpha_in=sum(.8<=v['alpha']<=1.2 for v in vals),Li10=med('Li10'),host10=med('host10')))
            if vals:
                for i in range(20):
                    curves.append(dict(system=k,model=name,lag_ps=(i+1)*dt,Li_A2=np.median(ms,axis=0)[i],host_A2=np.median(fs,axis=0)[i]))
    ref={r['system']:r['D'] for r in summary if r['model']=='trajectory'}
    for r in summary:
        k=r['system'];T=r['T']
        r['ref_type']='trajectory' if k in ref else 'Qi_digitized' if k.startswith('Zig') else 'none'
        d=ref[k] if k in ref else qi[T] if k.startswith('Zig') else np.nan
        r.update(reference=d,ratio=r['D']/d,abs_rel_error=abs(r['D']/d-1))
        print(k,r['model'],r['n'],*[round(float(v),3) for v in [1e5*r['D'],r['ratio'],r['alpha'],r['host10']]])
    write('streams.csv',rows);write('summary.csv',summary);write('curves.csv',curves)
if __name__=='__main__':main()
