import numpy as np,pandas as pd,json
d=pd.read_csv('streams.csv')
tag=json.load(open('selection.json'))['selected']
def mat(k):
    return d[d.tag==k].pivot(index='key',columns='stream',values='D').sort_index().values
y=d.groupby('key').ref.first().sort_index().values
x=mat('baseextra');z=mat(tag)
def stat(a,idx):return abs(np.log10(np.median(a[np.arange(8)[None,:,None],idx],axis=2)/y)).mean(axis=1)
rng=np.random.default_rng(879)
# Shared indices across cases preserve possible common random streams.
idx=rng.integers(0,6,size=(10000,1,6))
base=stat(x,idx)
tuned=stat(z,idx)
print(np.quantile(base-tuned,[.025,.5,.975]))
print('single',np.mean(abs(np.log10(x/y[:,None])),0),np.mean(abs(np.log10(z/y[:,None])),0))
pd.DataFrame(dict(base=base,tuned=tuned,improvement=base-tuned)).quantile([.025,.5,.975]).to_csv('resampling.csv')
