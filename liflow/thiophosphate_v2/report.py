from compare_v2 import *
dev=pd.read_csv('development.csv').groupby(['tag','formula']).err_D.mean().groupby('tag').mean()
lines=['# LiFlow 含 PS₄ 硫化物扩数对照结果','',f'开发集 120 步 {dev["p120extra"]:.4f} dex，360 步 {dev["p360extra"]:.4f} dex。按原规则选择 {u[1:-5]} 步。V1 使用原归档的 120 步模型。','',
'|模型|10–30 ps 误差 dex|5–20 ps|15–35 ps|MAPE|600 K 误差 dex|800 K 误差 dex|','|---|---:|---:|---:|---:|---:|---:|']
for name,d in [('V1',a),('V2',b)]:
 lines.append(f'|{name}|{d.err_D.mean():.4f}|{d.err_early.mean():.4f}|{d.err_late.mean():.4f}|{100*abs(d.D/d.ref_D-1).mean():.2f}%|{d[d["T"]==600].err_D.mean():.4f}|{d[d["T"]==800].err_D.mean():.4f}|')
lo,hi=np.quantile(err(x)-err(y),[.025,.975])
lines+=['',f'相对 V1，V2 在 {sum(c.gain_dex>0)}/8 个条件降低绝对对数误差。配对重采样得到平均误差减少量的 2.5% 和 97.5% 分位为 {lo:.4f} 和 {hi:.4f} dex。只反映固定组成和已训练权重下的噪声变化。','',
'扩散系数单位为 10⁻⁵ cm²/s。正的误差减少量表示 V2 更好。','','|组成|K|MVL 换算|V1|V2|误差减少量 dex|','|---|---:|---:|---:|---:|---:|']
for _,r in c.iterrows():lines.append(f'|{r.formula}|{r["T"]}|{r.ref_D*1e5:.3f}|{r.V1*1e5:.3f}|{r.V2*1e5:.3f}|{r.gain_dex:+.4f}|')
lines+=['',f'V2 共 5280 步，追加校正 {b.extra.sum()} 次，重抽 {round(b.retry.sum()*660)} 次，重抽耗尽 {b.failed.sum()} 步。最短距离 {b.minimum.min():.4f} Å，P 四配位比例 {100*b.fourfold.mean():.3f}%。几何检查无法验证能量和受力。','',Path('notes.md').read_text().replace('# LiFlow 含 PS₄ 硫化物扩数对照','## 设计'),'','压缩包包含推理所需文件，可在 CUDA 环境进入 thiophosphate_v2 后运行 `python predict.py example.extxyz 600 --seed 42`。重训和复核还需原工作区的 V1 文件、轨迹和 MVL 数据。']
Path('report.md').write_text('\n'.join(lines))
