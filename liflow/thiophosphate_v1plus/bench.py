from metrics import *
dev=[11,493,51,52,53]
primary=[24]
supplement=[38,57,66]
test=primary+supplement
if __name__=='__main__':
 P,C=core.getmodel(),core.getmodel('C')
 for tag in sys.argv[2:]:
    if not tag.startswith('base'):P.load_state_dict(torch.load(tag.removesuffix('raw').removesuffix('extra')+'.pt',weights_only=True))
    else:P=core.getmodel()
    for i in (dev if sys.argv[1]=='dev' else test):
        for t in (600,800):
            key=f'M{i}_{t}'
            roll(key,tag,P,C)
            r,_=score(key,tag,system(key))
            print(key,tag,*[round(r[k],4) for k in ['err_D','min_A','retry','host','alpha']],r['D']/r['ref_D'],flush=True)
