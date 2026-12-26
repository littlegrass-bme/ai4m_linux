## 固定方法与数据来源

V1 是原三组成 AIMD。V2 是本轮四组成纯 AIMD 对照。V3 在 V2 上加入 11 种 MACE-MD 组成。三轮从同一通用权重开始，均衡轮流抽化学组成，按批次轮换该组成的构型或温度。冻结校正器，全传播器 Adam、学习率 1e-5、每步 4 对、梯度裁剪 1、非锂骨架教师约束权重 2。开发集只比较 120、360 步；240 步仅存档。相同的采样筛查、开发集、测试集和评价程序。总训练步数固定，增加组成会减少每种旧材料抽到的次数。V3 每 120 步每种组成 8 次，每个 MACE 温点 2 次。新增数据改变了组成和轨迹来源，无法单独归因于其中某个因素。

### AIMD

- 沿用 ../routeB/pairs 中 Li6PS5Cl、Li6PS5I、Li6PS5Br。原可选帧对 580、450、4503。
- 新下载 [Morgan 轨迹](https://github.com/bjmorgan/data_argyrodite_disorder/tree/HEAD/data)，Cl、I 各取 0p、100p 的 run1–5。只用 actual_XDATCAR 和 frame_numbers，详见 urls、raw.sha256。按[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8029578/) 500 K、2 fs，存帧间隔 50 步，每隔 10 帧配对，分段展开周期坐标，不跨段配对。新增 2260 对。
- [LiFlow 公开 LGPS](https://zenodo.org/records/14889658) 使用 ../liflow_1224/data 的缓存，核对 manifest.json 中的 SHA256，200 原子，每 67 帧为 1.005 ps。共 29342 对，全部作为训练候选。LGPS 不再是留出组成。未用 1400 K 或时间不确定的 LiPS20 数据。帧对重叠，不能折算为独立轨迹总时长。
- [Ca 掺杂 Li3PS4 候选](https://zenodo.org/records/18374399) 下载 INCAR 返回 403，未核实连续 AIMD 时间轴，未纳入。
- MVL 开发集 11、493、51、52、53 和测试集 24、38、57、66 保持原样。复用 V1 通用权重的基线轨迹。参考 D 由 MVL 电导率换算。各条件 6 条 110 步轨迹，取 D 中位数。温度和组成等权。前后两次共用测试集，并非新盲测。

### 机器学习势补充轨迹

[MVL-batt PBE](https://huggingface.co/datasets/materialyze/matcalc-bench) 提供初始结构，未将电导率作为训练目标。筛选 Li、P、S 共存，无氧，完全占位，P 周围 2.55 Å 内有四个 S，最短间距超过 1.7 Å，晶面间距大于 5 Å。排除所有开发和测试组成。表中 source 保留原结构 ID，其中温度后缀来自原始记录，实际新模拟温度见 target。

本地 MACE 势 small.model，固定晶胞 FIRE 预松弛最多 150 步。ASE Langevin 积分，步长 2 fs，每 10 步保存。500、650、800、950 K 分别独立初始化，各 12 ps，去掉最初 2 ps。后 10 ps 每隔 50 帧配对，每条 451 对。QC 要求平均温度相对偏差小于 15%，保存帧最短间距大于 1.4 Å，P 四配位率至少 95%，相邻存帧最大位移小于 2 Å。抽检 0、100、6000 步的加速实现与常规 MACE 受力差小于 0.002 eV/Å。只验证数值一致性，不验证势相对 DFT 的精度。训练集短轨迹与留出集 110 步生成轨迹用途不同。

## 复核

使用原工作区 dmy/thiophosphate_v3 和 mlip_ens 环境。inventory.csv 列出所选检查点实际覆盖的组成与优化步数。qc.csv 是补充轨迹质量检查。comparison.csv 按温度和组成列出结果。D 由 6 条轨迹的中位数估算，参考为 MVL 电导率按无关联 Nernst–Einstein 关系换算。按噪声编号成组重采样 10000 次，只反映固定材料、固定权重的随机波动。独立材料数量仍只有 4 种。

压缩包提供权重和推理所需代码，在 CUDA 环境下进入 thiophosphate_v3 执行 python predict.py example.extxyz 600 --seed 42。重训还需相邻的 routeB、liflow_1224、thiophosphate 和 thiophosphate_v2 原工作区资料。在空副本中创建 pairs、runs，复制 V2 的 pairs 和原始 runs/M*base*.npz。另将补充轨迹放入 ../ps4_sources/md，依次运行 python qc.py --final、bash run_v3.sh、python audit.py、python report.py。复跑不要复用已有续训轨迹。
