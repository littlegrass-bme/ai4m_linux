from physical import *
from scipy.stats import linregress
import metrics as met
dev=pd.read_csv(B/'development.csv').query('tag=="baseextra"')
bias=np.log10(dev.ref_D/dev.D).groupby(dev.formula).mean().mean()
factor=10**bias
assert abs(factor-2.226321)<1e-6
L=keys[:3]
rows=[]
for i in range(5):
 for j in range(3 if i else 1):
    for rep in range(1+int(not j and i<3)):
        for key in keys:
            f=path(key,i,j,rep)
            met.out=f.parents[1]
            s=system(key)
            r,v=score(key,f.stem.split('-')[1],s)
            assert not r['failed'] and min(q['D'] for q in v)>0
            p=np.load(f); x=p['x'];assert np.isfinite(x).all()
            n=0;cnt=0
            for h in x:
                t=h@s.inv
                dv=t[:,s.z==15,None]-t[:,None,s.z==16]
                n+=np.sum((np.linalg.norm((dv-dv.round())@s.cell,axis=-1)<2.55).sum(-1)==4)
                cnt+=len(h)*(s.z==15).sum()
            for q in v:rows.append(dict(model='A'+str(i),seed=j,rep=rep,p4=n/cnt,extra=int(p['corrections']),**q))
a=pd.DataFrame(rows)
b=a[a.model=='A0'].copy();b.model='A5'
for col in ['D','early','late']:b[col]*=factor
a=pd.concat([a,b],ignore_index=True)
a['LGPS']=a.key.isin(L)
a['err']=abs(np.log10(a.D/a.ref))
a.to_csv(R/'all_streams.csv',index=False)
def summary(a):
 u=[]
 for (m,j,k),d in a.groupby(['model','seed','key']):
    row=dict(model=m,seed=j,key=k,system='LGPS' if k in L else 'Mg',D=d.D.median()*1e5,ref=d.ref.median()*1e5,p4=d.p4.mean(),host=d.host.median(),alpha=d.alpha.median(),retry=d.retries.sum(),extra=d.groupby('rep').extra.first().sum(),min_A=d.min_A.min())
    for c in ['D','early','late']:
        row['err_'+c]=abs(np.log10(d[c]/d.ref)).mean() if k in L else abs(np.log10(d[c].median()/d.ref.iloc[0]))
    u.append(row)
 return pd.DataFrame(u)
z=summary(a[a.seed==0]); z.to_csv(R/'main.csv',index=False)
print(z[['model','key','D','ref','err_D']].round(4).to_string(index=False))
orig=pd.read_csv(B/'comparison.csv').query('batch=="合并"').set_index('key')
for m,col in [('A1','V1_dex'),('A2','V1plus_dex')]:
 assert np.allclose(z[z.model==m].set_index('key').loc[keys].err_D,orig.loc[keys,col],atol=1e-9)
s=summary(a[(a.rep==0)&a.model.isin(['A1','A2','A3','A4'])])
s.to_csv(R/'ablation_detail.csv',index=False)
g=s.groupby(['model','system','seed'])[['err_D','p4','host','extra','retry']].mean()
print(g.round(5));g.to_csv(R/'ablation.csv')
print(z.groupby(['model','system'])[['err_D','err_early','err_late']].mean())
rng=np.random.default_rng(814)
seeds=rng.integers(0,3,(10000,3));streams=rng.integers(0,6,(10000,3,6))
vals={}
for system_name,ks in [('LGPS',L),('Mg',keys[3:])]:
 for m in ['A1','A2','A3','A4']:
    d=a[(a.rep==0)&(a.model==m)&a.key.isin(ks)].sort_values(['seed','stream','key'])
    y=(d.D/d.ref).values.reshape(3,6,len(ks))[seeds[:,:,None],streams]
    vals[m]=abs(np.log10(y if ks==L else np.median(y,axis=2,keepdims=True))).mean(axis=(1,2,3))
 for m,n in [('A1','A2'),('A3','A2'),('A1','A4'),('A4','A2')]:
    print(system_name,m,n,np.quantile(vals[m]-vals[n],[.025,.5,.975]))
def ea(d):
 x=1/np.array([650.,900.,1150.]);y=np.log(d)
 return -np.polyfit(x,y,1)[0]*8.617333262e-5
idx=rng.integers(0,3,(10000,3))
slopes=[]
for m in ['AIMD','A0','A1','A2','A5']:
 sub=a[a.LGPS&(a.model==('A0' if m=='AIMD' else m))&(a.seed==0)]
 ds=np.stack([sub[sub.key==k].sort_values(['rep','stream'])['ref' if m=='AIMD' else 'D'].values.reshape(2,3,2).transpose(1,0,2).reshape(3,4) for k in L])
 centre=np.median(ds,axis=(1,2))
 bs=np.median(ds[:,idx],axis=(2,3));interval=np.quantile(ea(bs),[.025,.975])
 line=linregress(1/np.array([650.,900.,1150.]),np.log(centre))
 slopes.append([m,*list(centre*1e5),ea(centre),line.rvalue**2,*interval])
t=pd.DataFrame(slopes,columns='model D650 D900 D1150 Ea R2 low high'.split());print(t);t.to_csv(R/'ea.csv',index=False)
