from bench import *
import shutil,pandas as pd
old=out.parent/'thiophosphate'
chosen=json.load(open('selection.json'))['selected']
keys=['LGPS650','LGPS900','LGPS1150','M24_600','M24_800','LGPS1400','CrySF650']
P,C=core.getmodel(),core.getmodel('C')
rows=[];details=[]
for version,folder,tag in [('V1',old,'p120extra'),('V1plus',out,chosen)]:
 P.load_state_dict(torch.load(folder/'P_thiophosphate.pt',map_location='cpu',weights_only=True))
 for idx,key in enumerate(keys):
    s=system(key)
    for rep in range(2 if idx<5 else 1):
        label=f'{version}_{rep}extra'
        dest=out/'runs'/f'{key}-{label}.npz'
        if rep==0 and key!='LGPS1400':
            shutil.copyfile(folder/'runs'/f'{key}-{tag}.npz',dest)
        else:
            try:roll(key,label,P,C,s,seed=(91000+idx if rep else None))
            except FloatingPointError as err:
                if key!='LGPS1400':raise
                (out/(version+'_1400_failure.json')).write_text(json.dumps(err.args[0]).replace("NaN","null"))
                print(version,key,err,flush=True)
                continue
        r,ss=score(key,label,s)
        rows.append(dict(model=version,rep=rep,**r))
        details.extend(dict(model=version,rep=rep,**v) for v in ss)
        print(key,version,rep,r['failed'],r['paired'],r['err_D'],flush=True)
pd.DataFrame(rows).to_csv('evaluations.csv',index=False)
pd.DataFrame(details).to_csv('paired.csv',index=False)
