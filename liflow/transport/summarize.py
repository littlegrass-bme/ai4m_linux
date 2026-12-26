from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
rng=np.random.default_rng(20261227)
names={'Li10Ge(PS6)2':'Li₁₀GeP₂S₁₂','Li10Sn(PS6)2':'Li₁₀SnP₂S₁₂','Li29Si(PS4)11':'Li₂₉SiP₁₁S₄₄','Li29Sn(PS4)11':'Li₂₉SnP₁₁S₄₄'}
def compare(phase):
    rows=pd.read_csv(out/(phase+'.csv'))
    streams=pd.read_csv(out/(phase+'_streams.csv'))
    assert len(rows)==(30 if phase=='test' else 12)
    data=rows[rows.key.str.startswith('M')].copy()
    data['method']=data.tag.str.replace('extra','')
    errors=['err_D','err_early','err_late']
    stats=data.groupby(['formula','method'])[errors].mean()
    print(phase,stats.round(4),stats.groupby('method').mean())
    stats.to_csv(out/(phase+'_composition.csv'))
    paired=[]
    for key,g in data.groupby('key'):
        tags=sorted(g.tag)
        ref=g.ref_D.iloc[0]
        x=np.stack([streams[(streams.key==key)&(streams.tag==tag)].sort_values('stream').D.values for tag in tags])
        assert x.shape==(2,6)
        ids=rng.integers(6,size=(3000,6))
        error=abs(np.log10(np.median(x[:,ids],axis=2)/ref))
        paired.append([g.formula.iloc[0],error[0]-error[1]])
    change=np.mean([np.mean([v for k,v in paired if k==formula],axis=0) for formula in names],axis=0)
    print('noise spread',np.percentile(change,[2.5,50,97.5]))
    return data
fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for ax,phase,title in zip(axes,['test','confirm'],['700 & 900 K   /   resampling','800 K   /   extra correction']):
    data=compare(phase)
    dev=pd.read_csv(out/'dev.csv').set_index('tag')
    scaled=data[data.method=='base'].copy()
    scaled['method']='scaled'
    scaled['err_D']=abs(np.log10(scaled.D*dev.loc['base','ref_D']/dev.loc['base','D']/scaled.ref_D))
    data=pd.concat([data,scaled])
    for i,(method,label,color) in enumerate([('base','Universal','#788498'),('full','Fine-tuned','#007c72'),('scaled','Scaled universal','#d08732')]):
        sub=data[data.method==method]
        positions=np.arange(4)+(i-1)*.255
        ax.barh(positions,sub.groupby('formula').err_D.mean().reindex(names),height=.225,label=label,color=color)
        for y,f in zip(positions,names):
            v=sub[sub.formula==f].err_D.values
            ax.scatter(v,np.linspace(y-.07,y+.07,len(v)) if len(v)>1 else [y],s=20,color=color,edgecolors='white',lw=.7)
    ax.set_yticks(range(4),list(names.values()))
    ax.set_title(title,loc='left')
    ax.set_xlabel('Mean absolute log₁₀ error in D (dex)')
    ax.spines[['top','right']].set_visible(False)
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3,fontsize=8)
limit=max(a.get_xlim()[1] for a in axes)
for a in axes:a.set_xlim(0,limit)
fig.savefig(out/'transfer.png',dpi=190)
