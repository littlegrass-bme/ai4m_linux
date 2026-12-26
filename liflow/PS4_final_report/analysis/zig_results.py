from raw import *
import shutil
import sys
r=Path("tables")
if "--refresh" in sys.argv:
    r=Path('tables');g=p/'github-latest/results'
    for f,n in [('post_physics/index','md_qc'),('post_physics/accuracy','md_release'),('stage90/published_diffusion','published'),('stage90/runtime','historical_timing'),('stage90/activation_energy','legacy_Ea')]:
     shutil.copyfile(g/(f+'.csv'),r/(n+'.csv'))
    shutil.copyfile(p/'round2/results/post_physics/six_models.csv',r/'six_models.csv')
ref=pd.read_csv(r/'published.csv').query("reference=='qi_zig2'").set_index('temperature_K').D_cm2_s
qc=pd.read_csv(r/'md_qc.csv').set_index('id')
more=pd.read_csv(r/'six_models.csv').set_index('id')
md=pd.read_csv(r/'raw_md.csv')
md['legacy']=[qc.loc[k,'status'] if k in qc.index else more.loc[k,'status'] if k in more.index else 'supplement' for k in md.id]
rows=[]
for t in ref.index.astype(int):
 for i in range(3):
    data=np.load(f'experiments/runs/Z{t}-A{i}extra.npz')
    assert data['repeats'].max()<4
    for j,x in enumerate(data['x'].transpose(1,0,2,3)):
        assert np.allclose(x[0],a.positions)
        rows.append(['A'+str(i),t,j,*calc(x[10:]),int(data['repeats'][:,j].sum())])
z=pd.DataFrame(rows,columns='model K seed D early late alpha host10 retries'.split())
allr=pd.concat([z,md],ignore_index=True)
allr['ref']=allr.K.map(ref)
allr['window_OK']=allr.alpha.between(.8,1.2)&((allr.early/allr.D-1).abs()<=.3)&((allr.late/allr.D-1).abs()<=.3)&(allr.D>0)
allr.to_csv(r/'zig.csv',index=False)
m=allr.groupby(['model','K']).agg(D=('D','median'),ref=('ref','first'),n=('D','size'),ok=('window_OK','sum'),host=('host10','median'),alpha=('alpha','median')).reset_index()
m['error']=abs(np.log10(m.D/m.ref))
m.to_csv(r/'zig_summary.csv',index=False)
print(m.round({'host':2,'alpha':2,'error':3}).to_string(index=False))
print(m.groupby('model').error.mean())
print(qc.query("reference=='qi_zig2'").groupby(['model','risk']).size())
