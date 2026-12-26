"""Summaries. A cross-paper comparison of scale, not ground truth for substituted cells."""
import numpy as np,csv
from metrics import O,write
with (O/'summary.csv').open(encoding='utf-8-sig') as f:
    rows={(r['system'],r['model']):r for r in csv.DictReader(f)}
ts=(650,700,800,900)
# Ong 2013 Fig. 3a, approximate marker centres at 330 dpi, PDF page 6
# crop (67,372,267,532) points top-left. 10 px used as readout sensitivity.
py={'Si':[305,329,207],'Sn':[338,341,205]}
approx=[]
for name in py:
    for T,y in zip((650,700,900),py[name]):
        d=10**(-4-(y-15)/303)
        for src in ([name,'SnVol'] if name=='Sn' else [name]):
            for model in ['base','full']:
                pred=float(rows[src+str(T),model]['D'])
                approx.append(dict(system=src,T=T,model=model,D=pred,Fig3a_y=y,approx_ong=d,low_readout=d*10**(-10/303),high_readout=d*10**(10/303),pred_over_approx=pred/d))
write('ong_context.csv',approx)
res=[]
for model in ['base','short','single','full']:
    for group,keys in [('Zig_2',['Zig'+str(t) for t in ts]),('LGPS_train_T',['LGPS650','LGPS1150']),('LGPS_interpolation',['LGPS900']),('LGPS_extrapolation',['LGPS1400']),('CrySF',['CrySF650'])]:
        pick=[rows[k,model] for k in keys]
        r=dict(model=model,group=group,complete=sum(int(v['n']) for v in pick),attempts=6*len(pick))
        for field in ['D','early','late']:
            r['MAPE_'+field]=np.mean([abs(float(v[field])/float(rows[v['system'],'trajectory'][field] if v['ref_type']=='trajectory' else v['reference'])-1) for v in pick])
        res.append(r)
write('ablation.csv',res)
eas=[]
for model in ['base','full']:
    for k in ['Zig','Si','Sn','SnVol']:
        ds=[float(rows[k+str(t),model]['D']) for t in ts]
        x=1/np.array(ts)
        slope,intercept=np.polyfit(x,np.log(ds),1)
        eas.append(dict(system=k,model=model,Ea_eV=-slope*8.617333262e-5,R2=np.corrcoef(x,np.log(ds))[0,1]**2,**{'D'+str(t):d for t,d in zip(ts,ds)}))
write('arrhenius.csv',eas)
assert len(rows)==65
with (O/'streams.csv').open(encoding='utf-8-sig') as f:
    runs=[r for r in csv.DictReader(f) if r['model']!='trajectory']
assert len(runs)==360
print('Finished',sum(int(r['complete']) for r in runs),'of',len(runs))
