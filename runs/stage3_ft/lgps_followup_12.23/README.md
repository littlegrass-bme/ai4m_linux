# LGPS 900 K 和 1100 K 同协议扩散对照

六条正式轨迹均采用种子 42。每条轨迹 100 ps，前 10 ps 用于平衡。三组共用同一 100 原子起始结构、ASE Langevin 恒温协议、2 fs 步长和 0.01 fs⁻¹ 摩擦系数。5–15 ps 为主 MSD 拟合窗口。

| 温度 | 指标 | ORB-v3 | ORB-v3 + MACE | ORB-v3 + MACE + SevenNet |
|---|---|---:|---:|---:|
| 900 K | 总扩散系数 | 2.59 | 2.69 | 2.89 |
| 1100 K | 总扩散系数 | 3.94 | 3.87 | 3.18 |
| 1100 K | ab 平面扩散系数 | 3.22 | 2.87 | 2.38 |
| 1100 K | c 轴扩散系数 | 5.38 | 5.87 | 4.78 |
| 1100 K | 运行耗时 (秒/ps) | 20.0 | 36.4 | 71.0 |

扩散系数单位为 10⁻⁵ cm²/s。1100 K 下，三模型相对 ORB-v3 的总扩散降低约 19%，ab 平面降低约 26%。两模型的总扩散与 ORB-v3 相差约 2%。报告覆盖单个种子，已检查拟合窗口敏感性。AIMD 参考构型尚未与本实验逐原子确认匹配。

- [正式结果汇总](analysis/summary.md)及[完整对照表](analysis/comparison.csv)，覆盖不同时间截取、分块和方向扩散。
- [构型级交叉验证](analysis/stacking_audit.json)及[折分配](analysis/fold_assignments.csv)，覆盖 150 帧 LGPS 数据。
- [AIMD 参考核对](analysis/aimd_reference.md)，区分直接 AIMD 点和 Arrhenius 拟合图读值。
- [运行元数据](manifest.json)与[队列记录](queue.json)。各组目录包含诊断 CSV、起止结构和运行状态。

MD 和分析入口为 `scripts/stage3_ft/s3_07_followup_md.py` 与 `scripts/stage3_ft/s3_08_followup_analysis.py`。运行依赖项目数据和模型权重。仓库发布包含 MSD、RDF 和诊断数据，原始 ASE 轨迹保留在工作区的原运行目录。
