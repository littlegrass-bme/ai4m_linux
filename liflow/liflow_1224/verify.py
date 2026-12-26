from core import *
import csv,json,sys
run=ROOT/'run'
def readheads():
    log=(run/'fit.log').read_text()
    assert 'FIT_DONE' in log and 'FIT_GUEST Linux' in log and 'PID=' in log
    heads={'base':np.load(run/'initial.npy')}
    for line in log.splitlines():
        fields=line.split()
        if fields and fields[0]=='FIT_FINAL':
            _,tag,rho,valid,overall=fields
            params=[p.split()for p in log.splitlines()if p.startswith('PARAM '+tag+' ')]
            assert [int(row[2])for row in params]==list(range(66))
            w=np.array([float(row[-1]) for row in params]);assert np.isfinite(w).all()
            heads[tag]=w
            def G(st,j):return np.load(run/f'{st}_{j}.npy').sum(0)
            def avg(st):
                return G(st,0) if tag=='single' else (G(st,0)+G(st,1))/2
            z=np.r_[w,1.]
            assert abs(z@avg('validation')@z-float(valid))<1e-8
            g=avg('5ps' if tag=='short' else '25ps')
            grad=(g@z)[:-1]+float(rho)*np.trace(g[:-1,:-1])/66*(w-heads['base'])
            assert abs(grad).max()<1e-7
            print(tag,'validation',valid,'gradient',abs(grad).max())
    assert set(heads)=={'base','short','single','full'}
    return heads
def dump(p,rows):
    with (run/p).open('w',encoding='utf-8-sig',newline='')as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
if __name__=='__main__':
    heads=readheads();model=getmodel()
    for tag,w in heads.items():
        applyhead(model,w)
        if tag!='base':
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},run/f'{tag}.pt')
    hrows=[]
    for k in ['LGPS650','LGPS1150','LGPS900','LGPS1400','CrySF650']:
        s=Set(k)
        ids=np.linspace(4400,len(s.x)-69,200,dtype=int)
        assert len(set(ids))==len(ids)
        rng=np.random.default_rng(41534)
        applyhead(model,heads['base'])
        vals={m:[] for m in heads}
        for i in range(0,len(ids),4):
            st=ids[i:i+4];h={}
            _,y=flow_batch(model,s,st,rng,h)
            for tag,w in heads.items():
                pred=h['v']*(h['phi']@ten(w[:-1])+float(w[-1]))[:,None]
                er=(pred-y).square().sum(1).reshape(len(st),-1).cpu().numpy()
                vals[tag].append(er)
        for tag,arr in vals.items():
            errors=np.vstack(arr)
            hrows.append(dict(set=k,model=tag,frames=len(ids),loss=errors.mean(),Li=errors[:,s.li].mean(),frame=errors[:,~s.li].mean()))
        print(k,[round(float(d['loss']),5) for d in hrows[-4:]])
    dump('test_flow.csv',hrows)
