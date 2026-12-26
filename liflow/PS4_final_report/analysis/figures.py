import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from pathlib import Path
import pandas as pd,numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d
mpl.rcParams.update({'font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c3cdd5','axes.titleweight':'bold','axes.titlepad':12,'axes.labelcolor':'#39495b','axes.axisbelow':True,'axes.unicode_minus':False,'text.color':'#162d43','xtick.color':'#39495b','ytick.color':'#39495b','xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'path','mathtext.fontset':'dejavusans'})
dark='#142f48'; red='#d75e39';blue='#597bcb';green='#008676';gold='#d1982b'
colors=dict(AIMD=dark,A0=red,A1=blue,A2=green,A5=gold)
labs=dict(AIMD='AIMD',A0='通用',A1='V1',A2='V1+',A5='标量校准')
def fig(n=2,h=3.85):
 f,ax=plt.subplots(1,n,figsize=(11.6,h),layout='constrained')
 for a in np.atleast_1d(ax):a.grid(axis='y',color='#e5eaf0')
 return f,ax
def save(name):
 for ext in ['png','svg']:plt.savefig('figures/'+name+'.'+ext,dpi=190,bbox_inches='tight',pad_inches=.15)
 plt.close()
def read(k):return pd.read_csv('tables/'+k+'.csv')
def lines(ax,g,x,y):
 for k,h in g.groupby('model'):
    ax.plot(h[x],h[y],color=colors[k],label=labs[k],lw=2.4 if k in ['AIMD','A2'] else 1.8,ls='--' if k=='A1' else '-')
def flow(name,steps):
 f,ax=fig(1,2.0);ax.axis('off');ax.set(xlim=(0,4),ylim=(0,1))
 for j,(a,b) in enumerate(steps):
    c=[dark,blue,green,dark][j]
    ax.add_patch(FancyBboxPatch((j+.04,.10),.84,.79,boxstyle='round,pad=0.015,rounding_size=.05',ec=c,fc=c+'0d'))
    ax.text(j+.46,.65,a,color=c,ha='center',weight='bold',size=13)
    ax.text(j+.46,.34,b,va='center',ha='center',linespacing=1.6)
    if j<3:ax.annotate('',(j+1.03,.49),(j+.90,.49),arrowprops=dict(arrowstyle='->',lw=1.6,color=dark))
 save(name)
flow('01',[('源域 AIMD','Cl、I 三种占位 + Br\n500 / 650 K'),('通用 LiFlow','冻结校正器\n约束骨架运动'),('锁定 V1+','120 次参数更新\n每种组成 40 次'),('跨组成测试','LGPS 同起点 AIMD\nMg 电导率换算')])
flow('02',[('起始结构','温度、质量和坐标\n周期邻域'),('传播器','随机位移 → 预测位移\n10 次欧拉子步'),('校正器','10 次欧拉子步\n近接检查与重抽'),('推进约 1 ps','重复生成轨迹\n去漂移后计算 MSD')])
f,ax=fig(3,4)
for a,file,title in zip(ax,['../thiophosphate_v1plus/pairs/Cl0.npz','../thiophosphate_v1plus/pairs/Cl100.npz','../liflow_1224/data/LGPS900.npz'],['Li$_6$PS$_5$Cl · 0%','Li$_6$PS$_5$Cl · 100%','LGPS · 900 K']):
 d=np.load(file);z,x,C=d['z'],d['x'][0],d['cell'];p=x[z==15][0]
 v=(x-p)@np.linalg.inv(C);v=(v-v.round())@C
 R=np.array([[1,-1,0],[1,1,-2]],float);R/=np.linalg.norm(R,axis=1)[:,None];xy=v@R.T
 h=xy[(z==16)&(np.linalg.norm(v,axis=1)<2.55)]
 assert len(h)==4
 a.fill(*h[ConvexHull(h).vertices].T,fc='#ffd981',alpha=.55)
 for q in h:a.plot([0,q[0]],[0,q[1]],color=gold,lw=2)
 for elem,c,lab,size in [(3,green,'Li',39),(17,blue,'Cl',89),(32,dark,'Ge',87),(16,gold,'S',68),(15,red,'P',100)]:
    points=xy[(z==elem)&(np.linalg.norm(v,axis=1)<4.7)]
    if len(points):a.scatter(*points.T,s=size,c=c,edgecolor='white',lw=.6,zorder=3,label=lab)
 a.set(xlim=(-5,5),ylim=(-5,5),aspect='equal',title=title);a.axis('off');a.legend(loc='lower center',ncol=4,fontsize=9,frameon=False,handletextpad=.1,columnspacing=.4)
save('03')
z=read('zig_summary')
f,ax=fig()
for m,c in [('A0',red),('A1',blue),('A2',green)]:
 g=z[z.model==m];ax[0].plot(g.K,g.D*1e5,'o-',label=labs[m],color=c)
ax[0].plot(g.K,g.ref*1e5,'s--',label='Qi 图 S3c',color=dark)
ax[0].set(title='Zig_2  ·  相同 50 原子初始结构',xlabel='温度 / K',ylabel='D / $10^{-5}$ cm² s$^{-1}$');ax[0].legend(ncol=2,frameon=False)
g=z.query('K==700').set_index('model').loc[['m3gnet','chgnet','mace','A0','A1','A2']]
ax[1].barh(['M3GNet*','CHGNet','MACE','通用','V1','V1+'],g.D/g.ref,color=['#b9c3cb',dark,dark,red,blue,green])
ax[1].axvline(1,color=gold,ls='--');ax[1].set(title='700 K  ·  同窗诊断值',xlabel='D / 文献参考值     * 骨架风险')
save('04')
mot=read('motion');f,axs=fig(3)
for a,t in zip(axs,[650,900,1150]):
 lines(a,mot[mot.K==t],'ps','msd');a.set(title=str(t)+' K',xlabel='滞后时间 / ps',xlim=(0,25.2),ylim=(0,None))
axs[0].set_ylabel('Li MSD / Å²');axs[0].legend(frameon=False)
save('05')
ma=read('main')
f,axs=fig()
for a,ks,title in zip(axs,[['LGPS650','LGPS900','LGPS1150'],['M24_600','M24_800']],['LGPS  ·  AIMD 参考','Mg 体系  ·  等效参考']):
 for j,m in enumerate(['A0','A5','A1','A2']):
    g=ma[ma.model==m].set_index('key').loc[ks]
    a.bar(np.arange(len(g))+(j-1.5)*.19,g.D/g.ref,width=.17,color=colors[m],label=labs[m])
 a.set(xticks=range(len(g)),xticklabels=[k.replace('M24_','').replace('LGPS','')+' K' for k in ks],ylim=(0,1.65),title=title)
 a.axhline(1,color=dark,ls='--')
axs[0].set_ylabel('D 中位数 / 参考中位数');axs[0].legend(ncol=2,frameon=False,fontsize=9)
save('06')
f,axs=fig()
for a,sys in zip(axs,['LGPS','Mg']):
 u=read('ablation');g=u[u.system==sys].pivot(index='seed',columns='model',values='err_D')
 for j,v in enumerate(g.values):a.plot(range(4),v,'o-',color=[blue,gold,red][j],alpha=.7,label=f'训练种子 {j}')
 a.plot(range(4),g.mean(),'D-',color=dark,lw=2.7,label='均值')
 a.set(xticks=range(4),xticklabels=['V1','V1+','无约束','等量多构型'],title=sys,ylabel='绝对对数误差 / dex');a.margins(y=.22)
axs[0].legend(ncol=2,frameon=False,fontsize=8)
save('07')
f,axs=fig();pdf=read('pdf')
for j,a in enumerate(axs):
 g=pdf.query('K==900 and lag==10 and norm==@j')
 lines(a,g,'r','prob');a.set(xlim=(0,3 if j else 13),xlabel='r / RMS' if j else 'r / Å',ylabel='概率密度' if j else '概率密度 / Å$^{-1}$',title=['900 K  ·  10.05 ps 径向位移','除以各自均方根位移后'][j])
axs[0].legend(frameon=False);save('08')
f,axs=fig(3)
for a,y,l in zip(axs,['c','ab','alpha2'],['c 轴 MSD / Å²','ab 平面 MSD / Å²','非高斯参数']):
 lines(a,mot[mot.K==900],'ps',y);a.set(title=l,xlabel='滞后时间 / ps')
axs[0].legend(frameon=False);save('09')
f,axs=fig(3)
for a,pair in zip(axs,['Li-S','P-S']):
 g=read('rdf');lines(a,g[(g.K==900)&(g.pair==pair)],'r','g');a.set(xlim=(1.5,5.5 if pair=='Li-S' else 3),xlabel='距离 / Å',title=pair+'   g(r) · 900 K')
axs[0].legend(frameon=False)
lines(axs[2],mot[mot.K==1150],'ps','orientation');axs[2].set(title='P–S 取向关联 · 1150 K',xlabel='滞后时间 / ps');save('10')
f,axs=fig()
for r in read('ea').itertuples():
 if r.model=='A5':continue
 xx=1000/np.array([650,900,1150]);yy=np.log([r.D650,r.D900,r.D1150])
 axs[0].plot(xx,yy,'o',color=colors[r.model],label=labs[r.model]);axs[0].plot(xx,np.polyval(np.polyfit(xx,yy,1),xx),color=colors[r.model])
axs[0].set(title='LGPS  ·  三温拟合',xlabel='1000 K / T',ylabel='ln [ D / ($10^{-5}$ cm² s$^{-1}$) ]');axs[0].legend(frameon=False)
g=read('ea').iloc[:4]
for i,r in enumerate(g.itertuples()):
 axs[1].plot([r.low,r.high],[i,i],lw=3,color=colors[r.model]);axs[1].scatter(r.Ea,i,color=colors[r.model],s=60)
axs[1].set(yticks=range(4),yticklabels=[labs[m] for m in g.model],xlabel='表观活化能 / eV',title='三个起点的重采样范围');axs[1].margins(y=.25);save('11')
f,axs=fig()
for j,(title,la,v) in enumerate([('历史单核  ·  2 fs',['VASP','MACE','CHGNet','M3GNet'],read('historical_timing').iloc[:4].ps_per_hour),('本次共享 GPU  ·  短测',['MACE','V1+ 单条','V1+ 六条合计'],read('timing').groupby(['model','n']).ps_h.median().values)]):
 a=axs[j];a.set_xscale('log');a.barh(la,v,color=dark if not j else [dark,green,green]);a.set(title=title,xlabel='模拟吞吐 / ps h$^{-1}$',xlim=(.1 if not j else 10,max(v)*8))
 for k,w in enumerate(v):a.text(w*1.15,k,f'{w:,.2f}' if w<100 else f'{w:,.0f}',va='center',fontsize=9)
save('12')
f,axs=fig(3)
for a,t in zip(axs,[650,900,1150]):
 g=read('shape')
 lines(a,g[(g.K==t)&(g.model!='AIMD')],'lag','Wnorm')
 a.set(title=f'{t} K',xlabel='滞后步数',ylim=(0,.14))
axs[0].legend(frameon=False);axs[0].set_ylabel('归一化径向分布距离');save('13')
f,axs=fig(3)
for a,col,tt in zip(axs,['host','ratio','orientation'],['骨架 MSD / Å²','集体 / 示踪 MSD','P–S 键取向关联']):
 lines(a,mot[mot.K==900],'ps',col);a.set(title=tt,xlabel='滞后时间 / ps')
axs[0].legend(frameon=False);save('14')
