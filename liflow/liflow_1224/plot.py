from pathlib import Path
import numpy as np,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
R=Path(__file__).resolve().parent
fonts={k.name for k in fontManager.ttflist}
font=next((x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','SimSun') if x in fonts),'DejaVu Sans')
mpl.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#525862','axes.labelcolor':'#252933','xtick.color':'#252933','ytick.color':'#252933','legend.frameon':False,'pdf.fonttype':42})
with (R/'run/summary.csv').open(encoding='utf-8-sig') as f:
    tab={(r['system'],r['model']):r for r in csv.DictReader(f)}
original={k:v.copy() for k,v in tab.items()}
streams=[]
for sub in ('run','repeat'):
    with (R/sub/'streams.csv').open(encoding='utf-8-sig') as f:streams.extend(csv.DictReader(f))
with (R/'pooled_detail.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['batch']!='pooled':continue
        k,m=r['system'],r['model']
        ds=[float(s['D']) for s in streams if s['system']==k and s['model']==m and int(s['complete'])]
        assert len(ds)==12 and np.isclose(np.median(ds),float(r['D']),rtol=1e-8,atol=1e-15)
        tab[k,m].update(D=np.median(ds),lo=min(ds),hi=max(ds))
def vec(ks,m,field='D'):return np.array([float(tab[k,m][field]) for k in ks])
navy='#175789';gray='#707680';ink='#1B2025';rust='#AC5030'
def tidy(ax):
    ax.grid(axis='y',lw=.55,color='#e4e7e9');ax.set_axisbelow(True)
def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(R/(name+'.'+ext),bbox_inches='tight',dpi=210,pad_inches=.1)
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.6,3.72),gridspec_kw={'width_ratios':[1.2,1]},layout='constrained')
for ax,ks,title,labs in [(axes[0],['LGPS650','LGPS900','LGPS1150','LGPS1400','CrySF650'],'(a)  公开轨迹对照',['650','900','1150','1400*','CrySF\n650']), (axes[1],['Zig650','Zig700','Zig800','Zig900'],'(b)  Zig_2 不同有序构型',['650','700','800','900'])]:
    x=np.arange(len(ks))
    ax.axhline(1,ls='--',color=ink,lw=1)
    for m,c,mk,dx,label in [('base',gray,'s',-.10,'原始权重'),('full',navy,'o',.10,'双温各 25 ps')]:
        d=vec(ks,m);ref=vec(ks,m,'reference')
        ax.errorbar(x+dx,d/ref,yerr=[(d-vec(ks,m,'lo'))/ref,(vec(ks,m,'hi')-d)/ref],ls='none',color=c,marker=mk,label=label,capsize=3,lw=1.3,ms=6)
    ax.set_xticks(x,labs);ax.set_xlim(-.5,len(ks)-.5);ax.set_xlabel('温度 / K')
    ax.set_title(title,loc='left',fontsize=11);tidy(ax)
    ax.set_ylim(0,max(1.3,max(vec(ks,m,'hi')[i]/vec(ks,m,'reference')[i] for m in ['base','full'] for i in x)*1.12))
axes[0].set_ylabel('预测扩散系数 / 参考值')
axes[0].legend(loc='lower left',ncol=2,fontsize=9,handletextpad=.2,columnspacing=.9)
save(fig,'generalization')
fig,axes=plt.subplots(1,2,figsize=(10.6,3.65),layout='constrained')
ts=[650,700,800,900]
for ax,title,groups in [(axes[0],'(a)  Zig_2 构型上的训练数据对照',[('Zig','base','原始权重',gray,'s'),('Zig','short','双温各 5 ps',rust,'^'),('Zig','single','单温 25 ps','#468675','D'),('Zig','full','双温各 25 ps',navy,'o'),('Zig','ref','Qi 文献读图值',ink,'x')]),(axes[1],'(b)  双温各 25 ps 模型的替换预测',[('Zig','full','Ge',navy,'o'),('Si','full','Si','#468675','D'),('Sn','full','Sn',rust,'^'),('SnVol','full','Sn 扩胞',gray,'s')])]:
    if ax is axes[1]:tab=original
    for key,m,label,c,mk in groups:
        ks=[key+str(t) for t in ts]
        d=vec(ks,'full','reference') if m=='ref' else vec(ks,m)
        ax.plot(ts,d*1e5,marker=mk,color=c,label=label,ls='--' if m=='ref' or key=='SnVol' else '-',lw=1.45,ms=5)
    ax.set_title(title,loc='left',fontsize=11);ax.set_xticks(ts);ax.set_xlabel('温度 / K');tidy(ax)
    ax.set_ylim(0,ax.get_ylim()[1]*1.23);ax.legend(ncol=2,fontsize=8.5,loc='upper left',columnspacing=.8)
axes[0].set_ylabel(r'$D$ / ($10^{-5}$ cm$^2$ s$^{-1}$)')
axes[1].set_ylabel(r'$D$ / ($10^{-5}$ cm$^2$ s$^{-1}$)')
save(fig,'transfer')
