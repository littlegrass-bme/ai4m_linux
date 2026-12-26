from study import *
import csv
def metrics(s,x,external):
    a=x[10 if external else 5:]
    lag=np.arange(1,36 if external else 20)
    d2=np.stack([np.square(s.centered(a[k:]-a[:-k])).sum(-1).mean(0) for k in lag])
    li=d2[:,:,s.li].mean(2)
    windows=[(10,30),(5,20),(15,35)] if external else [(6,15),(4,12),(9,19)]
    result={}
    for label,(lo,hi) in zip(['D','early','late'],windows):
        pick=(lag>=lo)&(lag<=hi)
        result[label]=np.polyfit(lag[pick]*67*s.dt,li[pick],1)[0]*1e-4/6
        if label=='D':
            result['alpha']=np.polyfit(np.log(lag[pick]),np.log(li[pick]),1)[0]
    result['host']=d2[9][:,~s.li].mean(1)
    return result

def score(key,tag,s):
    data=np.load(out/'runs'/f'{key}-{tag}.npz')
    external=isinstance(s,Target)
    pred=metrics(s,data['x'],external)
    ref={} if external else metrics(s,s.x[data['start'][None,:]+np.arange(41)[:,None]*67],False)
    tries=data['repeats']
    dist=data['dist']
    minimum=np.take_along_axis(dist[:,:,:,1],np.minimum(tries,3)[:,:,None],axis=2).min(0)[:,0]
    row=dict(key=key,tag=tag,formula=getattr(s,'formula','Li10Ge(PS6)2'),retry=tries.mean(),failed=(tries>=4).sum(),min_A=minimum.min(),before=(dist[:,:,0,0]<1.7).sum(),after=(dist[:,:,0,1]<1.7).sum())
    samples=[]
    for i in range(6):
        samples.append(dict(key=key,tag=tag,stream=i,min_A=minimum[i],retries=tries[:,i].sum(),ref=s.ref if external else ref['D'][i],**{k:v[i] for k,v in pred.items()}))
    for k,v in pred.items():
        row[k]=np.median(v)
        if k in ['D','early','late']:
            r=s.ref if external else ref[k]
            row['ref_'+k]=np.median(r)
            row['err_'+k]=abs(np.log10(row[k]/np.median(r))) if row[k]>0 else np.inf
    row['paired']=np.mean(abs(np.log10(pred['D']/ref['D']))) if not external and min(pred['D'])>0 else np.nan
    row['refhost']=np.nan if external else np.median(ref['host'])
    row['sigma']=row['D']*s.factor if external else np.nan
    row['ref_sigma']=s.ref*s.factor if external else np.nan
    return row,samples

def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    phase=sys.argv[1]
    rows=[]
    samples=[]
    for path in sorted((out/'runs').glob('*.npz')):
        key,tag=path.stem.split('-')
        group='hybrid' if tag.startswith('hybrid') else 'confirm' if key.endswith('_800') else 'extra' if tag.endswith('extra') else 'silicon' if key.startswith('Si') else 'dev' if key=='LGPS900' else 'test'
        if group!=phase:continue
        row,details=score(key,tag,system(key))
        rows.append(row)
        samples.extend(details)
        print(key,tag,*[round(row[k],4) for k in ['paired','err_D','min_A','retry','host','alpha']],flush=True)
    write(phase+'.csv',rows)
    write(phase+'_streams.csv',samples)
    if phase=='dev':
        assert len(rows)==6
        pool=[r for r in rows if r['tag'] in ['full','half','clean'] and not r['failed'] and r['retry']<=.1 and np.isfinite(r['paired'])]
        best=min(pool,key=lambda r:r['paired'])
        (out/'selection.txt').write_text(best['tag'])
        print(best)
