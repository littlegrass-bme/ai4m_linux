from bench import *
from structure import inspect
import pandas as pd
from functools import lru_cache
system=lru_cache(None)(system)
def frame(ids,tags):
    rows=[];samples=[]
    for i in ids:
        for t in (600,800):
            key=f'M{i}_{t}'
            for tag in tags:
                r,a=score(key,tag,system(key))
                rows.append(dict(i=i,T=t,**r))
                samples+=a
    return pd.DataFrame(rows),pd.DataFrame(samples)
def mean(d,metric):
    return d.groupby(['tag','formula'])[metric].mean().groupby('tag').mean()
def select():
    df,a=frame(dev,['baseraw','baseextra','p120extra','p360extra'])
    df.to_csv('development.csv',index=False)
    a.to_csv('dev_streams.csv',index=False)
    stats=mean(df,['err_D','err_early','err_late','retry','failed'])
    print(stats)
    chosen=stats[(stats.failed==0)&(stats.retry<.1)&stats.index.str.startswith('p')].err_D.idxmin()
    b=df[df.tag=='baseextra'].copy()
    b['ratio']=np.log10(b.ref_D/b.D)
    bias=b.groupby(['T','formula']).ratio.mean().groupby('T').mean()
    config=dict(selected=chosen,constant=10**bias.mean(),by_temp=(10**bias).to_dict())
    print(config)
    (out/'selection.json').write_text(json.dumps(config,indent=2))
    return chosen
def validate():
    cfg=json.loads((out/'selection.json').read_text())
    tag=cfg['selected']
    df,a=frame(test,['baseraw','baseextra',tag])
    a.to_csv('streams.csv',index=False)
    rows=[]
    for k,r in df.iterrows():
        s=system(r.key)
        data=np.load(out/'runs'/f'{r.key}-{r.tag}.npz')
        rows.append(dict(**inspect(s,data['x']),extra=int(data['corrections'])))
    df=pd.concat([df,pd.DataFrame(rows)],axis=1)
    df.to_csv('heldout.csv',index=False)
    controls=[]
    for label,factor in [('constant',cfg['constant']),('temp',None)]:
        c=df[df.tag=='baseextra'].copy()
        c['tag']=label
        for m in ['D','early','late']:
            c[m]*=factor if factor else c['T'].astype(str).map(cfg['by_temp'])
            c['err_'+m]=abs(np.log10(c[m]/c.ref_D))
        controls.append(c)
    allrows=pd.concat([df,*controls],ignore_index=True)
    allrows['ape']=abs(allrows.D/allrows.ref_D-1)*100
    allrows['abs']=abs(allrows.D-allrows.ref_D)
    allrows['sq']=allrows.err_D**2
    allrows['win']=allrows.err_D<allrows.key.map(df[df.tag=='baseextra'].set_index('key').err_D)
    allrows.to_csv('controls.csv',index=False)
    stats=[]
    for label,g in [('all',allrows),('fresh',allrows[allrows.i!=66]),('600',allrows[allrows['T']==600]),('800',allrows[allrows['T']==800])]:
        z=mean(g,['err_D','err_early','err_late','ape','abs','sq','win','fourfold','retained','alpha','retry'])
        z['rmse_log']=z.pop('sq')**.5
        print(label,z.to_string())
        stats.append(z.assign(group=label))
    pd.concat(stats).to_csv('summary.csv')
    print(df.pivot(index=['formula','T','ref_D'],columns='tag',values='D').to_string())
if __name__=='__main__':
    if sys.argv[1]=='select':select()
    else:validate()
