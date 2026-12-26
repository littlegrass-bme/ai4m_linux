import numpy as np
import pandas as pd
from scipy.stats import spearmanr
dev=pd.read_csv('dev.csv').set_index('tag')
factor=dev.loc['base','ref_D']/dev.loc['base','D']
print('factor',factor)
rows=[]
for phase in ['test','confirm']:
    df=pd.read_csv(phase+'.csv')
    df=df[df.key.str.startswith('M')].copy()
    df['T']=df.key.str[-3:].astype(int)
    b=df[df.tag.str.startswith('base')].set_index('key')
    f=df[df.tag.str.startswith('full')].set_index('key')
    b['full']=f.D
    b['scaled']=b.D*factor
    b['gain']=b.full/b.D
    b['ratio_error']=abs(np.log10(b.scaled/b.ref_D))
    print(phase,b.groupby('formula').ratio_error.mean().mean(),b.gain.min(),b.gain.max())
    for t,g in b.groupby('T'):
        for model in ['D','scaled','full']:
            rows.append(dict(temperature=t,method=model,rank=spearmanr(g[model],g.ref_D).statistic,
                macro=abs(np.log10(g[model]/g.ref_D)).groupby(g.formula).mean().mean()))
pd.DataFrame(rows).to_csv('control.csv',index=False)
print(pd.DataFrame(rows))
