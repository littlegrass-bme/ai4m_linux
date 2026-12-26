from pathlib import Path
import numpy as np,json,csv,sys
ids=[485,13,341,261,164,1071,129,1040,174,229,236]
groups=[];rows=[]
for mid in ids:
 g=[]
 for T in [500,650,800,950]:
    name=f'MACE{mid}_{T}'
    f=Path(f'../ps4_sources/md/{mid}_{T}.npz')
    if not f.exists():continue
    a=np.load(f)
    assert int(a['T'])==T and a['x'].shape==(601,len(a['z']),3)
    x=a['x'][100:];z=a['z'];c=a['cell'];inv=np.linalg.inv(c)
    temp=a['temps'][100:].mean()
    dmin=1e3;ps=[]
    for block in np.array_split(x,25):
        frac=block@inv
        d=frac[:,:,None]-frac[:,None]
        d=np.linalg.norm((d-d.round())@c,axis=-1)
        dmin=min(dmin,float((d+np.eye(len(z))*100).min()))
        ps.extend(((d[:,z==15][:,:,z==16]<2.55).sum(-1)==4).ravel())
    p4=np.mean(ps)
    step=np.linalg.norm(np.diff(x,axis=0),axis=-1).max()
    valid=bool(np.isfinite(x).all() and abs(temp/T-1)<.15 and dmin>1.4 and p4>=.95 and step<2 and a['errors'].max()<.002)
    rows.append(dict(name=name,formula=str(a['formula']),source=str(a['source']),target=T,temperature=temp,p4=p4,min_A=dmin,max_step_A=step,max_force_difference=a['errors'].max(),accepted=valid))
    if valid:
        i=np.arange(len(x)-50)
        np.savez('pairs/'+name,x=x,z=z,cell=c,T=T,i=i,j=i+50)
        g.append(name)
    else: print(rows[-1])
 groups.append(g)
if rows:
 with open('qc.csv','w') as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('available',len(rows),'accepted',sum(map(len,groups)))
if '--final' in sys.argv:
 assert len(rows)==44 and all(len(g)==4 for g in groups)
 assert len(set(r['formula'] for r in rows))==11
 Path('groups.json').write_text(json.dumps(groups))
