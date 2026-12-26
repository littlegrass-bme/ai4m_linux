# 含 PS₄ 硫化物的 LiFlow 扩散预测

## 模型用途和运行

解压后保留两个目录的相对位置。在有 CUDA 的 Linux 上进入 thiophosphate，使用 Python 3.11 或 3.12 和匹配 CUDA 的 PyTorch。requirements.txt 记录本机包版本。执行以下命令，第二行同时给出通用模型轨迹及分温校准的 D，仅适合上述 MVL 家族。

```bash
python predict.py example.extxyz 600 --seed 42
python predict.py example.extxyz 600 --seed 42 --base
```

可替换成有序、完全占位、三维周期的 CIF 或 POSCAR，要求三个晶面间距均大于 5 Å，初始最近原子距离大于 1.7 Å。示例为 MVL 11 开发结构。输出六条轨迹各自的 Li 扩散系数、中位数、近接和 MSD 诊断，轨迹保存在 runs，x 的维度为时间、样本、原子、笛卡尔坐标，单位 Å。仅在 600 和 800 K 验证。请勿将这些数值直接当作室温实验电导率或电池可用性的结论。

## 训练与数据隔离

从 [LiFlow](https://github.com/learningmatter-mit/liflow) 的 P_universal 重新开始，传播器所有参数开放，C_universal 固定。500 K 的 [Li₆PS₅Cl、Li₆PS₅I](https://github.com/bjmorgan/data_argyrodite_disorder/tree/HEAD/data) 和 650 K 的 [Li₆PS₅Br](https://github.com/GEMDAT-repos/test_data/tree/HEAD/short_simulation) 使用时间轴明确的 AIMD，排除跨重启帧对，约 1 ps 的可选样本对依次为 580、450 和 4503，相邻对有重叠。按组成均衡取样。Adam 学习率 10⁻⁵，批大小 4，梯度范数上限 1。归一化流匹配损失加两倍非锂原子速度相对冻结基座的均方偏差。这样约束骨架漂移，同时允许传播器学习不同的 Li 运动。独立推理包包含权重、网络源码和分析脚本，重训和重做基准需本机 dmy 下的 routeB/pairs、routeB/mat.gz、liflow_1224/data 及中间检查点。

从 [MVL-batt PBE 数据](https://huggingface.co/datasets/materialyze/matcalc-bench) 选择在 600 和 800 K 均有数据、含 Li、P 和 44 个 S 的全部晶胞。按 2.55 Å 截断，九个 600 K 初始结构的 P 全部四配位，每晶胞有 2 至 4 个桥连两个 P 的 S。按局部环境归类，未要求严格同构。开发集为 Li₇P₃S₁₁ 的 11、493 和 Li₂₉SiP₁₁S₄₄ 的 51、52、53。24、38、57、66 四个完整组成仅用于评测，其中 66 在历史研究中已看过。LGPS 全部排除在此次训练与选型之外。无法确认原始预训练是否见过上述材料。MVL 数据引用 A. D. Kaplan 等 arXiv:2503.04070 和 R. Liu 等 arXiv:2611.40407。

## 评测口径

每条件 6 条配对噪声、每条 110 个 1 ps 生成步，舍去前 10 步，用非锂骨架质心去漂移，三维 Li MSD 在 10–30 ps 的斜率除以 6，取 6 条中位数。各组成等权平均 |log₁₀(D预测/D参考)|。参考取 MVL 电导率按单价、无关联 Nernst–Einstein 关系 D = σVkBT/(Nₗᵢe²) 换算，为等效值。额外对照在开发集按组成等权拟合原版权重的平均对数偏差，也测试了分别按温度拟合。续训结果直接来自轨迹，没有乘校准系数。

基准和新权重均使用相同的 Li/骨架先验 10/0.316、10 个传播和 10 个校正欧拉子步。baseextra 和续训模型遇到校正后最短距离小于 1.7 Å 时追加一次校正，仍过近再重抽本步噪声，最多三次。该筛查会改变采样分布。baseraw 为未加筛查的通用权重。所有基线均用本地相同网络实现和固定先验，未复现官方分类器选先验的全流程。微小 CUDA 数值差别会随生成步数放大。不同结构可能共享噪声流，按流编号成组重采样。重采样区间只衡量固定材料上的随机波动。
