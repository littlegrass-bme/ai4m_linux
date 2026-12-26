from physical import *
from ase.io import read
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import gaussian_filter1d
import hashlib
assert np.isclose(6/6*1e-4,.0001)
L=np.array([10.,10.,10.])
assert np.allclose(mic(np.array([[-9.8,9.8,0.]]),L),[.2,-.2,0])
s=system('LGPS900')
rng=np.random.default_rng(44)
y=np.cumsum(rng.normal(0,.3,(41,6,s.n,3)),axis=0)
assert np.allclose(s.centered(y),s.centered(y+rng.normal(size=(41,6,1,3))))
x=rng.normal(size=(6000,100,3)).cumsum(1)
assert abs(np.polyfit(np.arange(1,101),np.mean((x*x).sum(-1),0),1)[0]/6-.5)<.025
P=pd.read_csv(R/'rdf.csv');out=[]
for (K,m,p),g in P.groupby(['K','model','pair']):
 y=gaussian_filter1d(g.g.values,1.2);r=g.r.values
 pk=find_peaks(y,prominence=.15)[0][0]
 cut={'Li-Li':3.5,'Li-S':3.,'Ge-S':2.8,'P-S':2.55}[p]
 s=system('LGPS'+str(K))
 n={'Li-Li':79,'Li-S':96,'P-S':96,'Ge-S':96}[p]
 cn=sum(g.g.values[r<cut]*4*np.pi/3*np.diff(np.arange(0,6.01,.05)**3)[r<cut])*n/np.linalg.det(s.cell)
 out.append([K,m,p,r[pk],peak_widths(y,[pk])[0][0]*.05,cut,cn])
pd.DataFrame(out,columns='K model pair peak width cut cn'.split()).to_csv(R/'peaks.csv',index=False)
out=[]
for t in [650,900,1150]:
 s=system(f'LGPS{t}')
 for start in [500,3500,6500]:
    freq=s.x[start+335:start+40*67+1]
    for step in (1,67):
        cnt=[]
        for x in np.array_split(freq[::step],max(1,len(freq[::step])//50)):
            d=mic(x[:,s.z==15,None,:]-x[:,None,s.z==16,:],s.cell.diagonal())
            cnt.extend(((np.linalg.norm(d,axis=-1)<2.55).sum(-1)==4).ravel())
        out.append([t,start,step,np.mean(cnt)])
pd.DataFrame(out,columns='K start stride p4'.split()).to_csv(R/'frequency.csv',index=False)
mov=pd.read_csv(R/'motion.csv')
assert np.allclose(mov.msd,mov.ab+mov.c)
d=[]
for (t,m),g in mov.query('6<=lag<=15').groupby(['K','model']):
 co=[np.polyfit(g.ps,g[col],1)[0]*10/n for col,n in [('msd',6),('c',2),('ab',4)]]
 assert abs(3*co[0]-co[1]-2*co[2])<1e-6
 d.append([t,m,*co,co[1]/co[2]])
d=pd.DataFrame(d,columns='K model D Dc Dab ratio'.split())
print(d.round(3));d.to_csv(R/'directions.csv',index=False)
for i in [1,2,3,4]:
 for j in range(3):
    if j==0 and i<3:continue
    log=json.load(open(E/f'A{i}_{j}.json'))
    assert len(log['loss'])==40 and sum(log['pairs'].values())==(5533 if i in (1,4) else 7793)
    assert all(len(row)==3 for row in log['loss'])
print('verification passed')
