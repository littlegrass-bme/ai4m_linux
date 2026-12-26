from physical import *
from scipy.stats import linregress
import shutil
for f in ['training_data.csv','split.json','supplement.csv','selection.json','comparison.csv','V1_1400_failure.json','selection.log','training.json','transfer_p120extra.csv','development.csv','heldout.csv','raw.sha256']:
 shutil.copyfile(B/f,R/('original_'+f))
q=pd.read_csv(R/'md_release.csv').query("reference=='qi_zig2'")
res=[]
for k,d in q.groupby('model'):
 assert len(d)>=3
 for label,y in [(k,d.D),('Qi_'+k,d.aimd)]:
    r=linregress(1/d.K,np.log(y))
    res.append([label,len(y),-r.slope*8.617333262e-5,r.rvalue**2])
q=pd.read_csv(R/'zig_summary.csv')
for k,d in q[q.model.str.startswith('A')].groupby('model'):
 r=linregress(1/d.K,np.log(d.D))
 res.append([k,len(d),-r.slope*8.617333262e-5,r.rvalue**2])
e=pd.DataFrame(res,columns='model count Ea R2'.split());e.to_csv(R/'zig_Ea.csv',index=False);print(e)
m=pd.read_csv(R/'ea.csv')
for t in (650,900,1150):
 m[f'residual{t}']=[np.log(v)-np.polyval(np.polyfit(1/np.array([650,900,1150]),np.log(y),1),1/t) for y,v in zip(m[['D650','D900','D1150']].values,m['D'+str(t)])]
m.to_csv(R/'ea_fit.csv',index=False)
a=pd.read_csv(R/'all_streams.csv')
print(a.groupby('model').size())
print(pd.read_csv(R/'original_transfer_p120extra.csv')[['key','host','refhost']])
