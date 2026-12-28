"""在解压目录运行 python verify.py。只依赖 numpy 和 pandas。"""
import numpy as np
import pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent/'tables'
def read(k):
    return pd.read_csv(p/(k+'.csv'))
a=read('all_streams')
assert len(a[a.model!='A5'])==480
dev=read('original_development')
print('开发集按组成等权',dev.groupby(['tag','formula']).err_D.mean().groupby(level=0).mean())
u=dev.query("tag=='baseextra'")
factor=10**np.log10(u.ref_D/u.D).groupby(u.formula).mean().mean()
assert abs(factor-2.2263210041)<1e-8
assert np.allclose(a[a.model=='A5'].D.values,a[a.model=='A0'].D.values*factor,rtol=1e-8,atol=1e-14)
fixed=a.query("seed==0 and model in ['A0','A1','A2','A5']").copy()
def error(d,value='D',ref='ref'):
    assert min(d[value])>0
    return abs(np.log10(d[value]/d[ref])).mean() if d.LGPS.all() else abs(np.log10(d[value].median()/d[ref].iloc[0]))
def scores(df):
    return pd.DataFrame([[m,j,k,'LGPS' if d.LGPS.all() else 'Mg',error(d),d.D.median()*1e5] for (m,j,k),d in df.groupby(['model','seed','key'])],columns='model seed key system err_D D'.split())
for group,source in [(fixed,'main'),(a.query("rep==0 and model in ['A1','A2','A3','A4']"),'ablation_detail')]:
    scores1=scores(group)
    z=scores1.merge(read(source),on=['model','seed','key','system'],validate='1:1')
    assert len(z)==len(scores1)
    for c in ['D','err_D']:
        assert np.allclose(z[c+'_x'],z[c+'_y'],atol=1e-9,rtol=1e-8)
    print(source,scores1.groupby(['model','system']).err_D.mean().unstack().round(6))
# 以相同窗口分别拟合 AIMD 和生成轨迹。参考 MSD 是按起始帧独立计算的。
msd=read('aimd_start_msd')
f=fixed[fixed.LGPS].copy()
f['start']=f.stream//2
window=[]
for value,l,h in [('early',4,12),('D',6,15),('late',9,19)]:
    refs={}
    for key,g in msd[msd.lag.between(l,h)].groupby(['key','start']):
        refs[key]=np.polyfit(g.ps,g.msd,1)[0]*1e-4/6
    f['same_window']=[refs[k] for k in zip(f.key,f.start)]
    if value=='D': assert np.allclose(f.same_window,f.ref,atol=1e-11,rtol=1e-6)
    for (model,key),d in f.groupby(['model','key']):
        window.append([model,key,value,error(d,value),error(d,value,'same_window')])
w=pd.DataFrame(window,columns='model key window fixed_ref matched_ref'.split())
print('LGPS 同窗',w.groupby(['model','window']).matched_ref.mean().unstack())
start=f.groupby(['key','start','model']).err.mean().unstack()
print('起点误差',start.round(4))
for name,df in [('windows',w),('by_start',start.reset_index())]:
    target=p/(name+'.csv')
    if target.exists():pd.testing.assert_frame_equal(pd.read_csv(target),df,check_names=False)
    else:df.to_csv(target,index=False)
r=read('directions')
assert np.allclose(3*r.D,r.Dc+2*r.Dab)
for row in r.itertuples():
    d=read('motion').query('K==@row.K and model==@row.model and 6<=lag<=15')
    for c,n,expected in [('msd',6,row.D),('c',2,row.Dc),('ab',4,row.Dab)]:
        assert abs(np.polyfit(d.ps,d[c],1)[0]*10/n-expected)<1e-7
print('主表、消融、配对参考、方向分解核对通过')
# 复算固定模型配对区间，区分同一起点内的生成重复。
for system,unit,base,gain,lo,hi in read('paired').itertuples(index=False,name=None):
    group=fixed[fixed.LGPS==(system=='LGPS')]
    rng=np.random.default_rng(879)
    if unit=='start':
        idx=rng.integers(0,3,(10000,3,1))*2+np.array([0,1,6,7])
    else:
        idx=rng.integers(0,6,(10000,2,6))+np.array([0,6])[None,:,None]
    def resampled(model,idx):
        g=group[group.model==model].sort_values(['key','rep','stream'])
        r=(g.D/g.ref).to_numpy().reshape(-1,12)[:,idx.reshape(len(idx),-1)]
        if system=='Mg':r=np.median(r,axis=-1,keepdims=True)
        return np.abs(np.log10(r)).mean(axis=(0,2))
    def delta(idx):
        return resampled(base,idx)-resampled('A2',idx)
    assert np.allclose(delta(np.arange(12)[None]),gain,atol=1e-9)
    assert np.allclose(np.quantile(delta(idx),[.025,.975]),[lo,hi],atol=1e-9)
print('固定模型配对区间核对通过')
for row in read('ea_fit').itertuples():
    slope=np.polyfit(1/np.array([650.,900.,1150.]),np.log([row.D650,row.D900,row.D1150]),1)[0]
    assert abs(-slope*8.617333262e-5-row.Ea)<1e-8
print('表观活化能核对通过')
