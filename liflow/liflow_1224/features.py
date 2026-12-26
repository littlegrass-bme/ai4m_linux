"""Cache frozen LiFlow conditional flow features. Neither solve nor update trainable weights here."""
from core import *
import json,struct,time
OUT=ROOT/'run';OUT.mkdir(exist_ok=True)
sets=[Set('LGPS650'),Set('LGPS1150')]
P=getmodel()
print('device',device,'pretrained weights',sum(p.numel()for p in P.parameters()),flush=True)
w=headvec(P).astype('f8')
frozen=P.output_block.mlp_s[-1]
assert len(w)==66 and frozen.weight.numel()+frozen.bias.numel()==66
np.save(OUT/'initial.npy',w)
# L = mean_i ||v_i * (phi_i @ w) - y_i||^2. Return sums, counts, not fitted values.
def stats(s,starts,seed,reps):
    rng=np.random.default_rng(seed)
    agg=np.zeros((2,67,67),dtype='f8')
    for rep in range(reps):
        for i in range(0,len(starts),4):
            st=starts[i:i+4];h={}
            pred,y=flow_batch(P,s,st,rng,h)
            phi=torch.cat([h['phi'],torch.ones((len(y),1),device=device)],dim=1)
            v=h['v']
            torch.testing.assert_close(pred,v*(phi@ten(w))[:,None],atol=2e-5,rtol=1e-4)
            pv=torch.cat([v[:,:,None]*phi[:,None,:],-y[:,:,None]],dim=-1).cpu().numpy().astype('f8')
            assert np.isfinite(pv).all()
            label=np.tile(s.li,len(st))
            for j,mask in enumerate((label,~label)):
                vec=pv[mask].reshape(-1,67)
                agg[j]+=vec.T@vec
    return agg/(len(starts)*reps*s.n)
pieces={}
start=time.time()
for stage,a,b,n,rep in [('5ps',334,667,96,2),('25ps',334,2000,480,2),('validation',2667,4000,128,2)]:
    ids=np.linspace(a,b-68,n,dtype=int)
    if stage=='25ps':ids=np.r_[pieces['5ps']['idx'],np.linspace(667,1932,384,dtype=int)]
    assert ids.min()>=a and ids.max()+67<b and len(set(ids))==len(ids)
    pieces[stage]=dict(idx=ids.tolist(),repeat=rep,first=int(min(ids)),last=int(max(ids)+67))
    for j,s in enumerate(sets):
        if stage=='25ps':
            agg=np.load(OUT/f'5ps_{j}.npy')*.2+.8*stats(s,ids[96:],381+j,rep)
        else:agg=stats(s,ids,8123+j+(stage=='validation')*75,rep)
        np.save(OUT/f'{stage}_{j}.npy',agg)
        print(stage,s.name,len(ids),round(time.time()-start,1),flush=True)
(OUT/'split.json').write_text(json.dumps(pieces,indent=1))
