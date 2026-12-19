# 项目架构、模型台账与基准总览（`PROJECT_STRUCTURE.md`）

本文档统一规范本地 Windows（`F:\大学\大三上\人工智能与材料科学\project`）与远程 Linux 虚拟机（`~/mlip_project`）的三环境分工、两代 10 个有效模型（`#1–#5` 与 `#7–#11`）编号台账、SOTA 与项目目标基准，以及全流程脚本契约与实测台账。

### 三环境分工与预训练模型速查（#1–#5 与 #7–#11，共 10 个有效模型）

#### 三套隔离 Conda 环境分工
- **`mlip_ens`**（Python 3.11 + `PYTHONNOUSERSITE=1`）：V1 基线离线推理、ASE 动力学对照与 Li-QBC 小样本微调环境（`torch=2.6.0+cu124`、`mace=0.3.17`、`chgnet=0.4.2`、`sevenn=0.13.0`、`orb_models=v0.5.5`、`ase=3.30.0`）。
- **`mlip_ts`**（Python 3.12 + PyTorch 2.6 + CUDA 12.4）：V2 高速主力环境，集成 `torch-sim-atomistic`、`cuequivariance` 算子融合与四大 OMat24 范式模型（`orb-models`、`mace-torch`、`sevenn`、`upet`），执行 4 温度同步 Batch 与动力学模拟。
- **`mattersim2`**（独立保留环境）：`mattersim=1.2.0`，运行 MatterSim-1M / 5M 外部非平衡态对照模型。

#### 模型代号与实际名称速查
- **#1 `mace_mp0`** → **MACE-MP-0 (medium)**（初代等变高阶多体网络，MPtrj，`mlip_ens`）
- **#2 `mace_mpa0`** → **MACE-MPA-0 (medium-mpa-0)**（二代等变基座，MPtrj + sAlexandria，`mlip_ens`）
- **#3 `sevenn_0`** → **SevenNet-0 (`7net-0`)**（NequIP 路线 E(3) 等变图网络，MPtrj，`mlip_ens`）
- **#4 `chgnet`** → **CHGNet v0.3.0**（轻量三体特征 + 价态感知图网络，MPtrj，`mlip_ens`）
- **#5 `mattersim_1m`** → **MatterSim-v1.0.0-1M**（宽温压非平衡态图网络，`mattersim2`）
- **#7 `orb_v3`** → **ORB-v3-conservative (`orb_v3_conservative_inf_omat`)**（非等变扩散去噪图网络保守力版，OMat24，`mlip_ens` / `mlip_ts`）
- **#8 `mace_omat0`** → **MACE-OMAT-0 (`medium-omat-0`)**（高阶多体 ACE 球谐等变 MPNN，OMat24，`mlip_ts`）
- **#9 `sevenn_omat`** → **SevenNet-MF-ompa (`7net-mf-ompa`, `modal="omat24"`)**（多保真度 E(3) 张量积等变图网络，OMat24，`mlip_ts`；阶段三另含微调变体 **SevenNet-l3i5**）
- **#10 `pet_omat_s`** → **PET-OMat-S (`upet` `pet-omat-s`)**（无约束点边局部自注意力 Transformer，OMat24，`mlip_ts`，*底层接口报错未纳入正式榜单*）
- **#11 `mattersim_5m`** → **MatterSim-v1-5M (`mattersim-v1.0.0-5M.pth`)**（宽温压非平衡态 5M 对照模型，`mattersim2`）

> **已排雷剔除路线**：`EquiformerV2-OMAT24`（非保守直出受力）、`GRACE-2L-OMAT`（TensorFlow 框架冲突）、`PET-MAD / PET-OAM-XL`（泛函错配或 730 M 显存超限）。

---

## 一、SOTA 基准与本项目目标对照

| 评价维度 | 文献 SOTA / 参考基准 | V1 基线与 V2 核心目标 | 阶段三（Li-QBC 微调）目标 |
|---|---|---|---|
| **参考真值** | LGPS PBE-AIMD：$E_a \approx 0.19\text{–}0.22\text{ eV}$；<br>c-LLZO：$0.24\text{–}0.25\text{ eV}$；$\text{Li}_6\text{PS}_5\text{Cl}$：$0.24\text{–}0.35\text{ eV}$ | 统一对齐至 `LiGePS-SSE-PBE`、`FIRE_LLZO`、`FIRE_LPSCl` 与 PBE-AIMD | 同左 |
| **微观力误差 (`RMSE_Li` / `RMSE_Li_top10`)** | DeePMD 专用势（LGPS）：全原子力 RMSE **10–30 meV/Å** | V2 OMat24 均衡委员会 `RMSE_Li` 压至 **≤ 20 meV/Å**，且高力迁移区 `RMSE_Li_top10` 优于或持平最优单模型 | 120–150 帧微调后进一步压低高分歧区力误差 |
| **势能面软化 (`slope_Li`)** | 零样本软化评测 (2025)：初代通用势系统性低估迁移区斜率 | 消除跨代软化偏差，全集与 Top 10% 迁移区 `slope_Li` 稳定在 **0.98–1.02** | 保持 `slope_Li ≈ 1.00` |
| **激活能误差 ($\vert\Delta E_a\vert$)** | **LiFlow (2025)**：0.007 eV；**DeePMD (2019)**：≤ 0.02 eV；<br>**CHGNet 微调 (2025)**：0.01–0.03 eV | V1 `best1_orb3` 已达 0.0062 eV；V2 同域均衡委员会 100 ps MD 在 LGPS 与 c-LLZO 上均实现 $\vert\Delta E_a\vert \le 0.03\text{ eV}$，$R^2 \ge 0.95$ | 建立单模型/V2 委员会/微调委员会完整精度阶梯（+可选 EKD） |
| **扩散系数 $D(T)$** | **DeePMD (2019)**：≤ 20%；**7net-Omni (2026)**：15.4% MAPE | 在 700 / 900 / 1100 / 1300 K 消除 50 ps 低温采样方差与跨代低温软化抬升 | 缩窄与文献参考区间偏差 |
| **硬件与显存红线** | NVIDIA L20-8Q（8192 MiB，可用约 **6800 MiB**） | 全流程 `float32`；TorchSim 4 温度 Batch 峰值控在 **3.2–4.8 GiB**（余量 $\ge 2.0\text{ GiB}$） | 微调 `batch_size=1–2` + 梯度累积，余量 $\ge 1\text{ GiB}$ |

---

## 二、两代 10 个有效模型统一编号台账（#1–#5 与 #7–#11）

> 说明：两代有效候选池共 10 个模型（一代对照池 `#1–#5` 与二代 OMat24 及外部对照 `#7–#11`）。零样本阶段已完成 9 个正式模型实测（`#1–#5`、`#7–#9`、`#11`），`#10` 因底层版本接口报错未能运行。阶段三已完成 4 个模型定向微调与 `#7` 零样本锚点的均衡融合评估。

| 编号 | 脚本标识 (`--model`) | 模型名称 | 参数量 | 架构范式与预训练域 | 环境 | 当前状态与实测结果（LGPS 150 帧零样本） |
|---|---|---|---|---|---|---|
| **SOTA** | *(文献基准)* | **DFT-PBE AIMD / DeePMD / LiFlow** | — | 第一性原理 / 专用势 / 生成式流匹配 | — | DeePMD 力 RMSE **10–30 meV/Å**；LGPS $E_a \approx \mathbf{0.19\text{–}0.22\text{ eV}}$；LiFlow $E_a = \mathbf{0.185\text{ eV}}$ |
| **#1** | `mace_mp0` | MACE-MP-0 (medium) | 4.69 M | 等变高阶多体网络（MPtrj） | `mlip_ens` | **已完成**：`RMSE_Li=111.00 meV/Å`, `slope_Li=0.9349`, `60.8 ms/fr`, `1433.8 MiB` |
| **#2** | `mace_mpa0` | MACE-MPA-0 | 9.06 M | 二代等变基座（MPtrj + sAlexandria） | `mlip_ens` | **已完成**：`RMSE_Li=72.53 meV/Å`, `slope_Li=1.0258`, `61.6 ms/fr`, `1526.0 MiB` |
| **#3** | `sevenn_0` | SevenNet (`7net-0`) | 0.84 M | E(3) 等变图网络（MPtrj） | `mlip_ens` | **已完成**：`RMSE_Li=100.61 meV/Å`, `slope_Li=0.8697`, `63.4 ms/fr`, `1224.0 MiB` |
| **#4** | `chgnet` | CHGNet v0.3.0 | 0.41 M | 轻量三体特征 + 价态感知（MPtrj） | `mlip_ens` | **已完成**：`RMSE_Li=183.79 meV/Å`, `slope_Li=0.6590`, `76.1 ms/fr`, `2125.8 MiB` |
| **#5** | `mattersim_1m` | MatterSim-v1-1M | 1.00 M | 宽温压非平衡态三体不变图网络 | `mattersim2` | **已完成**：`RMSE_Li=96.27 meV/Å`, `slope_Li=1.0060`, `44.8 ms/fr`, `740.5 MiB` |
| **#7** | `orb_v3` | ORB-v3-conservative | 25.5 M | 扩散去噪图网络保守力版（OMat24） | `mlip_ens` / `mlip_ts` | **已完成**：`RMSE_Li=18.47 meV/Å`, `slope_Li=0.9977`, `96.1 ms/fr`, `1250.4 MiB`（V2 权重 `0.980`） |
| **#8** | `mace_omat0` | MACE-OMAT-0 (`medium-omat-0`) | 9.06 M | 高阶多体 ACE 球谐等变 MPNN（OMat24） | `mlip_ts` | **已完成**：`RMSE_Li=42.00 meV/Å`, `RMSE_Li_top10=43.87 meV/Å`, `slope_Li=0.9945`（V2 权重 `0.020`） |
| **#9** | `sevenn_omat` | SevenNet-MF-ompa (`modal="omat24"`) | 25.7 M | 多保真度 E(3) 张量积等变图网络（OMat24） | `mlip_ts` | **已完成**：`RMSE_Li=64.70 meV/Å`, `slope_Li=0.9570`（当前 Convex Stacking 权重置 `0`） |
| **#10** | `pet_omat_s` | PET-OMat-S (`upet`) | 25.9 M | 无约束点边自注意力 Transformer（OMat24） | `mlip_ts` | **未纳入正式榜单**：底层版本接口报错 |
| **#11** | `mattersim_5m` | MatterSim-v1-5M | 4.55 M | 宽温压非平衡态三体不变图网络（5M 对照） | `mattersim2` | **已完成**：零样本 `RMSE_Li=78.28 meV/Å`；阶段三微调后 `55.47 meV/Å`（降 `29.1%`） |

---

## 三、双端目录层级规范

本地 Windows（`F:\大学\大三上\人工智能与材料科学\project\`）与远程虚拟机（`~/mlip_project/`）保持一一对齐：

```text
project/  (远程: ~/mlip_project/)
├── doc/                         # 任务书（V1 / V2）、项目情况说明、项目结构台账
│   ├── 多模型平均任务书.md
│   ├── 多模型平均任务书_v2.md
│   ├── 项目情况说明.md
│   └── PROJECT_STRUCTURE.md
├── scripts/                     # 全流程可复现脚本（按 01..13 顺序编号）
├── data/
│   ├── raw/                     # 原始未清洗数据（LGPS / FIRE_LLZO / FIRE_LPSCl）
│   ├── processed/               # lgps_val_150.extxyz, lgps_md_100.cif, c-LLZO/LPSCl 测试集, qbc 训练集
│   └── repos/                   # (远程) mace-ft-tutorial, liflow
├── runs/
│   ├── offline_eval/            # V1 与 V2 的 pred_<model>.npz、ensemble_summary.json、convex_weights.json
│   ├── md/                      # 按 <tag>/ 存放 md_<T>K.traj, diag_<T>K.csv, md_meta.json, diffusion_summary.json
│   └── finetune/                # (阶段三) Li-QBC 选帧与小样本微调评估结果
├── logs/                        # (远程) 各脚本与 tmux 后台日志
├── models/                      # (远程) 微调权重 checkpoint 与可选 EKD 学生模型
└── figures/                     # (阶段四) 论文/报告图表输出
```

---

## 四、全流程脚本契约（`01..13`）

| 脚本编号 | 职责 | 关键输入 | 关键输出与自动判定 | 状态 |
|---|---|---|---|---|
| `01_prepare_lgps.py` | 扫描去重、能量分层抽样、2×1×1 扩胞 | `LiGePS-SSE-PBE/*.extxyz` | `lgps_val_150.extxyz`、`lgps_md_100.cif` | 已完成（6550 帧去重） |
| `02_eval_offline.py` | V1 单模型逐一 `float32` 离线前向推理 | `lgps_val_150.extxyz`、跨材料测试集 | `pred_<model>.npz` | V1 已完成（6 个有效模型 + 跨材料） |
| `03_analyze_ensemble.py` | V1 排行榜、Li 误差相关性、反方差融合 | `pred_*.npz` | `ensemble_summary.json` | 已完成 |
| `04_run_md_committee.py` | V1 保守力委员会压测 (`bench`) 与 ASE 4T NVT (`md`) | `lgps_md_100.cif`、`ensemble_summary.json` | `[BENCH-VERDICT]` / `[MD-VERDICT]`、`md_<T>K.traj` | V1 50 ps 对照全部完成 |
| `05_analyze_diffusion.py` | PBC 解缠绕 MSD、$D(T)$ 与 Arrhenius $E_a$ 拟合 | `md_<T>K.traj`、`diag_<T>K.csv` | `[DIFF-SUM]` / `[DIFF-DT]`、`diffusion_summary.json` | 已完成 V1；兼容 V2 轨迹 |
| `06_select_liqbc.py` | 阶段三：Li-QBC 局部分歧度选帧与三组采样消融导出 | ~6,400 帧候选池 + 委员会预测 | 随机 / 全原子 / Li-QBC 150 帧集 | 阶段三运行 |
| `07_finetune_committee.py` | 阶段三：小样本微调通用接口与权重更新 | `lgps_qbc_train.extxyz` | `models/` 微调权重 | 阶段三按需调用 |
| `08_plot_diagnostics.py` | 阶段四：误差相关性热图、Arrhenius、$\sigma_{\mathbf{F},\text{Li}}(t)$ 跳跃对齐与 Pareto 图 | `runs/` 汇总 JSON 与 CSV | `figures/*.png` | 阶段四统一出图 |
| `09_finetune_mace.py` | 阶段三：Fine-Tune-Then-Ensemble 定向微调 `MACE` 基座与消融评测 | 120 训练 + 30 验证 `.extxyz` | 微调 checkpoint 与消融评测 JSON | 阶段三编写运行 |
| `10_eval_v2_omat.py` | 阶段二：`mlip_ts` 中 OMat24 四范式模型（#7–#10，+ #11）三材料离线评估与 `RMSE_Li_top10` | LGPS / c-LLZO / $\text{Li}_6\text{PS}_5\text{Cl}$ 测试集 | `runs/offline_eval/v2_pred_*.npz` | **进行中**（`#7–#9` 已完成，`#10/#11` 正在补测） |
| `11_convex_stacking.py` | 阶段二：单纯形约束非负岭回归（Convex Ridge Stacking + Grouped K-Fold）定权与零调参迁移验证 | `v2_pred_*.npz` | `convex_stacking_summary.json`、常权重 $\mathbf{w}^*$ | **已完成初版**（`#7–#9`：$\lambda^*=0.0001$，`0.980 #7 + 0.020 #8`；`#10` 补测后复跑） |
| `12_run_md_torchsim.py` | 阶段二：1300 K NVE 守恒门禁 + TorchSim 4 温度同步 Batch 跑 LGPS 与 c-LLZO 100–200 ps MD | 初始超胞 + `convex_stacking_summary.json` | NVE 校验报告、V2 四温区轨迹与 `diag_<T>K.csv` | **阶段二运行中** |
| `13_bench_torchsim.py` | 阶段二：TorchSim 剔除冷启动的短时吞吐与多副本显存压测 | 初始超胞与候选委员会配置 | 稳态吞吐（steps/s）与多副本峰值显存实测 | **阶段二压测脚本** |

---

## 五、MD 压测与动力学实验进度台账（100 原子超胞，`float32`）

| 实验标签 (`--tag`) | 模型组合与常权重 | 步长 / 时长 | 核心动力学实测指标（700 / 900 / 1100 / 1300 K） | 峰值显存与可用余量 | 状态与结论 |
|---|---|---|---|---|---|
| `best1_orb3` | **#7 `orb_v3`** [OMat24] (`1.000`) | 2.0 fs / 50 ps (ASE) | $E_a = \mathbf{0.2112\text{ eV}}$（偏中值 $0.0062\text{ eV}$），$R^2 = 0.9157$；<br>$D(T) = 1.268 / 1.737 / 4.233 / 6.023 \times 10^{-5}\text{ cm}^2/\text{s}$ | **394.2 MiB**（余量 6405.8 MiB） | **PASS（已完成）**：精准落入 PBE-AIMD $0.19\text{–}0.22\text{ eV}$ 区间 |
| `comm_orb3_mpa0` | **#7 `orb_v3`** [OMat24] + **#2 `mace_mpa0`** [MPtrj/sAlex] (`0.939 : 0.061`) | 2.0 fs / 50 ps (ASE) | $E_a = \mathbf{0.1545\text{ eV}}$（偏中值 $0.0505\text{ eV}$），$R^2 = 0.9291$；<br>$D(T) = 1.950 / 3.437 / 3.954 / 7.128 \times 10^{-5}\text{ cm}^2/\text{s}$；<br>MSD $R^2$：`0.9961–0.9995`；$\sigma_{\text{Li}}$：`22.5→25.8→29.0→33.7 meV/Å`（均值 `27.8`） | **523.6 MiB**（余量 6276.4 MiB） | **CHECK（已完成）**：$\sigma_{\text{Li}}$ 单调上升验证诊断价值，但 6.1% MPtrj 跨代软化抬升低温 $D$，直接驱动 V2 同域升级 |
| `v2_lgps_omat_ens` *(运行中)* | **V2 OMat24 同域委员会**（`0.980 #7 + 0.020 #8`） | 2.0 fs（NVE 回退） / 100 ps (TorchSim 4T Batch) | 前 2,500 步耗时 4.5 min（耗时降低 57%，提速 2.33×），预计约 90 min 完成；1300 K NVE 3.0 fs 检出 Li-骨架温差 140.7 K 后守恒回退至 2.0 fs | 安全运行中 | **阶段二实机运行中** |
| `v2_llzo_omat_ens` *(计划)* | **V2 OMat24 同域委员会**（沿用 LGPS 常权重零调参迁移） | 2.0 fs / 100 ps (TorchSim 4T Batch) | 紧接 LGPS 完成后运行 `12_run_md_torchsim.py`（对照 c-LLZO $0.24\text{–}0.25\text{ eV}$） | 预计 **3.2–4.8 GiB**（余量 $\ge 2.0\text{ GiB}$） | **阶段二队列待运行** |


---

## 六、阶段三：防泄露切分、分架构微调与均衡融合实测台账

### 6.1 数据切分与零泄露审计
- **候选池与主动采样**：仅从 LGPS 的 **3,185 帧 50 原子单胞**候选池中，基于委员会分歧度挑出 **120 帧训练 + 30 帧微调验证**（严格排除 150 帧最终独立测试集）。
- **自动防泄露审计**：训练集与 150 帧最终测试集重叠帧数为 **0**；训练集与 30 帧微调验证集重叠帧数为 **0**。
- **8 倍尺寸外推检验**：微调全程从未见过任何 400 原子超胞。最终 150 帧独立测试集由 **75 帧 50 原子单胞 + 75 帧 400 原子超胞**组成，天然包含 8 倍尺寸外推检验。
- **择优与交叉验证口径**：单模型“微调 vs 零样本”择优与同架构去重仅在 30 帧独立验证集上完成；最终融合权重通过 150 帧测试集上的能量分层 **5 折交叉验证**报告折外（OOF）指标。

### 6.2 各模型微调策略（按架构与显存约束差异化配置）
| 模型 | 微调策略 | 关键配置与约束 |
|---|---|---|
| `#7` ORB-v3-conservative | **不微调（零样本锚点）** | 避免二阶求导破坏已达 `18.47 meV/Å` 的高精度先验 |
| `#8` MACE-OMAT-0 | **官方链路全量微调** | 保留预训练原子参考能（防单组分秩亏），力/能损失权重比 $100:1$，低学习率 + EMA |
| `#2` MACE-MPA-0 | **官方链路全量微调** | 与 `#8` 一致：保留原子参考能，力/能权重比 $100:1$，低学习率 + EMA |
| `#9` SevenNet-l3i5 | **局部微调（冻结底层）** | 冻结底层交互层，仅微调高层力读出头，兼顾防遗忘与显存安全 |
| `#11` MatterSim-v1-5M | **单卡 Huber 损失微调** | 受力损失权重 $10\times$，早停耐心 15 轮 |

### 6.3 150 帧 LGPS 独立测试集微调前后对比（单位：meV/Å）
| 模型 | `RMSE_Li`（前 → 后） | 降幅 | `RMSE_Li_top10`（前 → 后） | P99（前 → 后） | 关键指标 / 补充 |
|---|---|---:|---|---|---|
| `#7` ORB-v3-conservative | `18.47`（零样本锚点） | — | `20.48` | `70.0` | 最大力尖峰 `241.6`，`slope_Li=0.9977` |
| `#8` MACE-OMAT-0 | `41.89 → 24.25` | **42.1%** | `43.44 → 25.76`（降 40.7%） | `160.2 → 97.1`（降 39.4%） | 30 帧 50 原子验证集 `17.28`（优于 `#7` 的 `18.28`）；随机抽样对照 `25.41`（主动选帧再降 **4.6%**） |
| `#2` MACE-MPA-0 | `72.53 → 28.63` | **60.5%** | `93.76 → 32.29`（降 65.6%） | `285.2 → 112.8`（降 60.4%） | — |
| `#9` SevenNet-l3i5 | `64.68 → 40.02` | **38.1%** | `87.98 → 54.46`（降 38.1%） | `262.8 → 163.2`（降 37.9%） | `slope_Li`: `0.9567 → 0.9949`（基本消除受力低估） |
| `#11` MatterSim-v1-5M | `78.28 → 55.47` | **29.1%** | `87.67 → 65.53`（降 25.3%） | `305.2 → 218.6`（降 28.4%） | — |

- **跨材料遗忘诊断（c-LLZO 未参与训练）**：`#9` SevenNet 微调前后 `61.35 → 102.43 meV/Å`；`#11` MatterSim 微调前后 `40.67 → 652.56 meV/Å`。表明小样本定向微调会带来单体系专精与跨材料遗忘，保留 `#7` ORB-v3 零样本锚点参与融合具备明确必要性。

### 6.4 均衡委员会融合（单成员权重下限 $\ge 15\%$，150 帧 OOF）
| 方案 | 成员与权重占比 | 有效模型数 $N_{\text{eff}}$ | `RMSE_Li` (meV/Å) | 相对 `#7` 锚点 | `top10` / 最大力尖峰 |
|---|---|---:|---:|---:|---|
| `#7` 零样本锚点 | `100.0% #7` | `1.00` | `18.47` | 基准 | `20.48` / `241.6` |
| 未微调 3 模型方案 | 零样本融合 | — | `20.74` | 恶化 `12.3%` | — |
| **2 模型均衡委员会** | `70.6% #7 + 29.4% #8 微调` | `1.71` | **`17.12`** | **降 `7.4%`**（比 `#8` 微调降 `29.4%`，比 `#8` 微调前降 `59.1%`） | `top10` 降 **`9.4%`**，尖峰降 **`22.0%`** |
| **3 模型异构委员会（正式上机方案）** | `65.1% #7 + 19.9% #8 微调 + 15.0% #9 微调` | **`2.06`** | **`18.17`** | **降 `1.7%`**（比 `#8` 微调降 `25.1%`，比 `#9` 微调降 `54.6%`，比未微调 3 模型降 **`12.4%`**） | `top10` 降 **`1.7%`**，尖峰降 **`22.4%`（全部组合最优）** |

### 6.5 阶段三实机运行状态
- **已完成**：数据防泄露切分、4 个模型定向微调、离线全量评估、跨材料遗忘诊断、3 模型均衡融合定权、1300 K 下 **10 ps NVE** 能量守恒测试。
- **进行中**：24 GiB 显卡机器上正在执行 3 模型异构委员会四温度 **100 ps 防抖 MD** 模拟，完成后将自动生成阶段三对比图并汇总宏观防抖指标。
