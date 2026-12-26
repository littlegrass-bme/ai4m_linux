import pandas as pd,numpy as np,json
from pathlib import Path
tag=json.load(open('selection.json'))['selected']
assert Path(tag[:-5]+'.pt').read_bytes()==Path('P_thiophosphate.pt').read_bytes()
d=pd.read_csv('development.csv')
assert set(d.i)=={11,493,51,52,53}
dev=d.groupby(['tag','formula']).err_D.mean().groupby('tag').mean()
e=pd.read_csv('evaluations.csv')
a=pd.read_csv('paired.csv')
assert len(a)==138 and not e.failed.sum() and a.D.min()>0
a=a[a.key!="LGPS1400"]
a['ae']=abs(np.log10(a.D/a.ref))
f=lambda s:s.ae.mean() if s.key.iloc[0].startswith(('LGPS','Cry')) else abs(np.log10(s.D.median()/s.ref.iloc[0]))
rows=[]
for key,sub in a.groupby('key',sort=False):
 for batch,g in [('首轮',sub[sub.rep==0]),('复核',sub[sub.rep==1]),('合并',sub)]:
    if g.empty or (batch=='合并' and len(sub)==12):continue
    row=dict(key=key,batch=batch,ref=g.ref.median())
    for name,h in g.groupby('model'):
        row[name]=h.D.median()
        row[name+'_dex']=f(h)
    row['gain']=row['V1_dex']-row['V1plus_dex']
    rows.append(row)
z=pd.DataFrame(rows);z.to_csv('comparison.csv',index=False)
print(z.to_string(index=False))
old=pd.read_csv('../thiophosphate/heldout.csv').query('tag=="p120extra"')
new=pd.read_csv('heldout.csv').query('tag==@tag')
m=old.merge(new,on='key',suffixes=('_old','_new'))
assert len(m)==8 and new.failed.sum()==0
m=m[m.i_old!=24][['formula_old','T_old','ref_D_old','D_old','D_new','err_D_old','err_D_new']]
m.to_csv('supplement.csv',index=False)
print(m[['err_D_old','err_D_new']].mean())
L=['LGPS650','LGPS900','LGPS1150'];M=['M24_600','M24_800']
rng=np.random.default_rng(879)
idx=rng.integers(0,6,(10000,2,6))+np.array([0,6])[None,:,None]
def boot(model,keys):
 v=a[(a.model==model)&a.key.isin(keys)].pivot(index='key',columns=['rep','stream'],values='ae' if keys==L else 'D').sort_index()
 assert v.shape==(len(keys),12)
 r=v.values[:,idx.reshape(-1,12)]
 if keys==L:return r.mean((0,2))
 ref=a.groupby('key').ref.first().loc[v.index].values[:,None]
 return abs(np.log10(np.median(r,axis=2)/ref)).mean(0)
lines=['# LiFlow V1+　阴离子无序度扩充实验','',f'从 P_universal 独立训练，未载入 LGPS 或混合续训权重。开发集 120 步误差 {dev["p120extra"]:.4f} dex，360 步 {dev["p360extra"]:.4f} dex，按 V1 规则选中 {tag[1:-5]} 步。仅续训阶段使用纯 AIMD。','',
'## 两个重点测试体系','',
'|体系|批次|V1 误差 dex|V1+ 误差 dex|','|---|---|---:|---:|']
notes=[]
for name,keys in [('LGPS',L),('Mg',M)]:
 for batch in ['首轮','复核','合并']:
    r=z[(z.batch==batch)&z.key.isin(keys)]
    lines.append(f'|{name}|{batch}|{r.V1_dex.mean():.4f}|{r.V1plus_dex.mean():.4f}|')
 ci=np.quantile(boot('V1',keys)-boot('V1plus',keys),[.025,.975])
 notes.append(f'{name} 的误差降低量区间为 [{ci[0]:.4f}, {ci[1]:.4f}] dex。')
lines+=['',''.join(notes)+'按轮次和配对流编号有放回重采样 10000 次，取 2.5% 和 97.5% 分位，正值代表改善。只反映固定模型和结构下的抽样波动。','',
'主测试每条件两轮共 12 条轨迹，CrySF 检查 6 条。D 为中位数，单位 10⁻⁵ cm²/s。','',
'|条件|参考 D|V1|V1+|V1 误差 dex|V1+ 误差 dex|','|---|---:|---:|---:|---:|---:|']
for r in z[(z.batch=='合并')|z.key.isin(['LGPS1400','CrySF650'])].itertuples():
 lines.append(f'|{r.key}|{r.ref*1e5:.3f}|{r.V1*1e5:.3f}|{r.V1plus*1e5:.3f}|{r.V1_dex:.4f}|{r.V1plus_dex:.4f}|')
lines+=['','LGPS 逐条与同起点 AIMD 比较绝对对数误差后再平均，不能用表内中位数直接复算。650、900、1150 K 等权，40 步、舍去 5 步、拟合 6–15 步。1400 K 外推和 CrySF 小晶胞单列。Mg 体系 Li₁₂Mg(P₃S₁₁)₂ 用 MVL 电导率换算参考值，110 步、舍去 10 步、拟合 10–30 ps，先取 D 中位数，再算误差，600 与 800 K 等权。两体系不合并成单一指标。','',
'## 划分与复现','',
'训练采用 Li₆PS₅Cl、Li₆PS₅I 在 500 K 的 0%、50%、100% 卤素与硫位点交换构型，及 Li₆PS₅Br 650 K，共 366 ps，7793 个重叠帧对。原 V1 的 Cl 和 I 仅使用 50% 构型。保持组成均衡、Adam 学习率 1e-5、批量 4、骨架教师约束 2、梯度裁剪 1、冻结校正器。轮换构型意味着同样步数下原 50% 构型的曝光减少。','',
'开发集为 11、493、51、52、53。测试材料在以前项目中已多次查看，留出仅针对本轮续训和选型，不能声称全新盲测或通用预训练未见。Mg 为 24。38、57、66 单独见 supplement.csv。首轮 V1 使用存档，复核轮两模型使用相同的新随机数。','',
'在 CUDA 环境下进入 thiophosphate_v1plus，运行 python predict.py example.extxyz 600 --seed 42 可作 MVL 类结构推理。重训与对照依赖原工作区 routeB、liflow_1224、thiophosphate、thiophosphate_v2 和 thiophosphate_v3。另建空副本，复制脚本、raw.sha256 和 V2 的 raw，创建 pairs、runs，复制 V1 的 runs/M*base*.npz。依次运行 bash run.sh、python inventory.py、python paired.py、python report.py。已有轨迹会被跳过。']
Path('report.md').write_text('\n'.join(lines))
hot=e.query('key=="LGPS1400"').iloc[0]
lines+=['','## 1400 K 外推检查','',f'V1 第 6 步有一条校正后位移为非有限值，整个六条批次终止，不报告其 D。V1+ 完成六条，重抽 18 次，D 中位数 {hot.D*1e5:.3f}，参考 {hot.ref_D*1e5:.3f}，配对误差 {hot.paired:.4f} dex。该温度未进入主指标，单次完成不能保证高温可靠。']
Path('report.md').write_text('\n'.join(lines))
lines.insert(2,'V1+ 在 LGPS 900 K、1150 K 的配对误差两轮均下降，650 K 未改善。Mg 的两轮结果方向不同。建议将 V1+ 用于下一阶段 LGPS 研究，并保留 V1 作为对照。三个补充组成的首轮平均误差从 0.0882 降至 0.0717 dex。\n')
Path('report.md').write_text('\n'.join(lines))
