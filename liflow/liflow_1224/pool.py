"""Two independent batches of noise, same initial structures and references."""
from pathlib import Path
import csv,numpy as np
R=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
batch=[read(R/d/'streams.csv') for d in ('run','repeat')]
refs={r['system']:float(r['reference']) for r in read(R/'run/summary.csv') if r['model']=='base'}
out=[];detail=[]
for name,rs in zip(['first','second','pooled'],batch+[batch[0]+batch[1]]):
    for model in ('base','short','single','full'):
        row={'batch':name,'model':model}
        for system in ['Zig650','Zig700','Zig800','Zig900','LGPS900']:
            vals=[r for r in rs if r['model']==model and r['system']==system]
            assert len(vals)==(12 if name=='pooled' else 6)
            complete=[float(r['D']) for r in vals if int(r['complete'])]
            d=np.median(complete)
            row[system]=abs(d/refs[system]-1)
            detail.append(dict(batch=name,model=model,system=system,n=len(complete),D=d,reference=refs[system],abs_rel_error=row[system]))
        row['Zig_MAPE']=np.mean([v for k,v in row.items() if k.startswith('Zig')])
        print(name,model,round(row['Zig_MAPE']*100,2),round(row['LGPS900']*100,2))
        out.append(row)
save(R/'pooled.csv',out);save(R/'pooled_detail.csv',detail)
