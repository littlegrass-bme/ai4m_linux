from pathlib import Path
import pandas as pd, numpy as np,json
tag=json.load(open('selection.json'))['selected']
df=pd.read_csv('heldout.csv')
s=pd.read_csv('summary.csv')
a=s[s.group=='all'].set_index('tag')
d=df[df.tag==tag]
b=df[df.tag=='baseextra']
assert not d.failed.sum() and min(d.minimum)>=1.7
tuned=a.loc[tag,'err_D']
base=a.loc['baseextra','err_D']
r=pd.read_csv('resampling.csv')
msg=f"""
## 留出结果

推荐 P_thiophosphate.pt。120 步时 174788 个参数中 170244 个实际变化，开发集主误差为 0.0805 dex，低于 360 步的 0.0997 和相同筛查下通用模型的 0.3476。开发集固定后，四个留出组成平均误差下降 {1-tuned/base:.1%}，八个条件中 {int(a.loc[tag,'win']*8)} 个改善。按噪声编号配对有放回重采样 10000 次，误差减少量的 2.5% 至 97.5% 分位为 {r.improvement.iloc[0]:.3f} 至 {r.improvement.iloc[-1]:.3f} dex。剔除历史看过的 66 后，三个新组成的误差从 {s[(s.group=='fresh')&(s.tag=='baseextra')].err_D.item():.3f} 降至 {s[(s.group=='fresh')&(s.tag==tag)].err_D.item():.3f} dex。

|方案|10–30 ps 误差 dex|5–20 ps|15–35 ps|平均绝对百分比误差|
|---|---:|---:|---:|---:|
"""
for k,l in [('baseraw','通用原始采样'),('baseextra','通用同筛查'),('constant','通用同筛查 × 2.226'),('temp','通用同筛查分温校准'),(tag,'续训同筛查')]:
 v=a.loc[k]
 msg+=f'|{l}|{v.err_D:.4f}|{v.err_early:.4f}|{v.err_late:.4f}|{v.ape:.1f}%|\n'
msg+=f"""
续训后 5280 个生成步中追加校正 {d.extra.sum()} 次，重抽 {round(d.retry.sum()*660)} 次，失败 0 步。逐帧周期最近原子距离最小为 {d.minimum.min():.4f} Å。P 四配位比例由 {b.fourfold.mean():.3%} 变为 {d.fourfold.mean():.3%}。这些检查无法替代能量、力或长期稳定性验证。

下表的 D 单位为 10⁻⁵ cm²/s。标有通用的列均使用相同的距离筛查。

|组成|K|MVL 换算|通用|续训|续训误差 dex|
|---|---:|---:|---:|---:|---:|
"""
for _,v in d.iterrows():
 msg+=f'|{v.formula}|{v["T"]}|{v.ref_D*1e5:.3f}|{b[b.key==v.key].D.item()*1e5:.3f}|{v.D*1e5:.3f}|{v.err_D:.3f}|\n'
msg+="""
### LGPS 附加迁移检查

[LiFlow 公开数据](https://zenodo.org/records/14889658)的 LGPS 同轨迹参考及本机 CrySF 小晶胞参考。每个条件 3 个起点各 2 条噪声，40 步，舍去 5 步，拟合 6–15 步。按每条轨迹与同起点参考配对计算绝对对数误差后平均，D 列为中位数，因此不能用表中中位数直接复算配对误差。前序项目已多次查看这些条件，单独列示。

|条件|参考 D|通用 D|续训 D|通用配对误差|续训配对误差|续训 P 四配位|
|---|---:|---:|---:|---:|---:|---:|
"""
m=pd.read_csv('transfer_baseextra.csv').set_index('key')
n=pd.read_csv('transfer_'+tag+'.csv').set_index('key')
for key,v in n.iterrows():
 msg+=f'|{key}|{v.ref_D*1e5:.3f}|{m.loc[key,"D"]*1e5:.3f}|{v.D*1e5:.3f}|{m.loc[key,"paired"]:.3f}|{v.paired:.3f}|{v.fourfold:.2%}|\n'
print(msg)
p=Path('intro.md').read_text().split('\n',1)
Path('report.md').write_text(p[0]+'\n'+msg+'\n'+p[1])
