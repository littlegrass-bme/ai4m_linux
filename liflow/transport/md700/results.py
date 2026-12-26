from pathlib import Path
import numpy as np
import pandas as pd
from ase.data import atomic_masses
from scipy.stats import linregress
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
report=[]
summary=pd.read_csv(root.parent/'test.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4.25),layout='constrained',sharey=True)
def fit(t,v,left,right):
    keep=(t>=left)&(t<=right)
    line=linregress(t[keep],v[keep])
    return line.slope/6*1e-4,line.rvalue**2,linregress(np.log(t[keep]),np.log(v[keep])).slope
def msd(x,li,stride,n):
    return np.stack([np.square(x[k:]-x[:-k]).sum(-1)[...,li].mean(axis=(0,-1)) for k in range(stride,stride*n+1,stride)])
for ax,mid,formula in zip(axes,['504','13'],['Li₁₀GeP₂S₁₂','Li₁₀SnP₂S₁₂']):
    data=np.load(root/mid/'md.npz')
    z=data['z']
    assert data['x'].shape==(5501,50,3)
    li=z==3
    mass=atomic_masses[z[~li]]
    cell=data['cell']
    dx=np.diff(data['x'],axis=0)@np.linalg.inv(cell)
    x=np.concatenate([data['x'][:1],data['x'][:1]+np.cumsum((dx-dx.round())@cell,axis=0)])
    x=x[500:]
    def center(x):
        return x-np.average(x[...,~li,:],axis=-2,weights=mass)[...,None,:]
    x=center(x)
    t=np.arange(1,401)/10
    v=msd(x,li,5,400)
    D,r2,alpha=fit(t,v,10,30)
    early=fit(t,v,5,20)[0]
    late=fit(t,v,15,35)[0]
    matched=fit(t[9::10],msd(x[::50],li,1,40),10,30)[0]
    halves=[fit(t[:200],msd(chunk,li,5,200),5,15)[0] for chunk in [x[:2501],x[2500:]]]
    host=np.square(x[500:,~li]-x[:-500,~li]).sum(-1).mean()
    sulfur=z==16
    centers=np.isin(z,[15,32,50])
    cutoff=np.where(z[centers]==15,2.55,2.95)
    delta=(x[:,centers,None,:]-x[:,None,sulfur,:])@np.linalg.inv(cell)
    bonds=(np.linalg.norm((delta-delta.round())@cell,axis=-1)<cutoff[None,:,None]).sum(-1)
    key='M'+mid+'_700'
    refs=summary[summary.key==key].set_index('tag')
    ref=refs.ref_D.iloc[0]
    row=dict(material=mid,T=data['T'][500:].mean(),D=D,early=early,late=late,D_1ps=matched,alpha=alpha,R2=r2,half1=halves[0],half2=halves[1],host10=host,fourfold=(bonds==4).mean(),reference=ref,base=refs.loc['base','D'],tuned=refs.loc['full','D'],seconds=float(data['elapsed']))
    report.append(row)
    ax.axvspan(10,30,color='#f1f2f6')
    ax.plot(t,v,color='#10635d',label='MACE-MP-0 MD',lw=2.3)
    curves={'ps':t,'MD':v}
    for tag,color,label in [('base','#6f80b8','LiFlow universal'),('full','#ca6429','LiFlow fine-tuned')]:
        a=np.load(root.parent/'runs'/f'{key}-{tag}.npz')['x']
        assert np.allclose(a[0],data['x'][0],atol=1e-6)
        y=msd(center(a[10:]),li,1,40)
        assert np.isclose(np.median([fit(t[9::10],col,10,30)[0] for col in y.T]),row['base' if tag=='base' else 'tuned'],rtol=1e-6,atol=1e-12)
        ax.plot(t[9::10],np.median(y,axis=1),color=color,label=label,lw=1.8)
        curves[tag]=np.interp(t,t[9::10],np.median(y,axis=1),left=np.nan)
    pd.DataFrame(curves).to_csv(root/f'{mid}_msd.csv',index=False)
    ax.set(title=formula+'   ·   700 K',xlabel='Lag time (ps)',xlim=(0,40),ylim=(0,None))
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Li MSD (Å²)')
axes[0].legend(frameon=False)
fig.savefig(root/'msd.png',dpi=180)
df=pd.DataFrame(report)
df.to_csv(root/'comparison.csv',index=False)
print(df.T.to_string())
