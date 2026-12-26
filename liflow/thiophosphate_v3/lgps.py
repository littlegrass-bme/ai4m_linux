from bench import *
from structure import inspect
P,C=core.getmodel(),core.getmodel('C')
tag=sys.argv[1]
if tag!='baseextra':P.load_state_dict(torch.load(tag.removesuffix('extra')+'.pt',weights_only=True))
rows=[]
for key in ['LGPS650','LGPS900','LGPS1150','CrySF650']:
    s=system(key)
    roll(key,tag,P,C)
    r,a=score(key,tag,s)
    r.update(inspect(s,np.load(out/'runs'/f'{key}-{tag}.npz')['x']))
    print(key,r['paired'],r['D'],r['ref_D'],r['fourfold'],flush=True)
    rows.append(r)
write('transfer_'+tag+'.csv',rows)
