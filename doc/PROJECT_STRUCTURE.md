# 项目架构、模型台账与基准总览（`PROJECT_STRUCTURE.md`）

本文档统一规范本地 Windows（`F:\大学\大三上\人工智能与材料科学\project`）与远程 Linux 虚拟机（`~/mlip_project`）的三环境分工、#1–#11 模型编号台账、SOTA 与项目目标基准，以及全流程脚本契约与实测台账。

### 三环境分工与预训练模型速查（#1–#11）

#### 三套隔离 Conda 环境分工
- **`mlip_ens`**（Python 3.11 + `PYTHONNOUSERSITE=1`）：V1 基线离线推理、ASE 动力学对照与 Li-QBC 小样本微调环境（`torch=2.6.0+cu124`、`mace=0.3.17`、`chgnet=0.4.2`、`sevenn=0.13.0`、`matgl=4.1.4`、`orb_models=v0.5.5`、`ase=3.30.0`）。
- **`mlip_ts`**（Python 3.12 + PyTorch 2.6 + CUDA 12.4）：V2 高速主力环境，集成 `torch-sim-atomistic`、`cuequivariance` 算子融合与四大 OMat24 范式模型（`orb-models`、`mace-torch`、`sevenn`、`upet`），执行 4 温度同步 Batch 与 3.0 fs 动力学。
- **`mattersim2`**（独立保留环境）：`mattersim=1.2.0`，运行 MatterSim-1M / 5M 外部非平衡态对照模型。

#### 模型代号与实际名称速查
- **#1 `mace_mp0`** → **MACE-MP-0 (medium)**（初代等变高阶多体网络，MPtrj，`mlip_ens`）
- **#2 `mace_mpa0`** → **MACE-MPA-0 (medium-mpa-0)**（二代等变基座，MPtrj + sAlexandria，`mlip_ens`）
- **#3 `sevenn_0`** → **SevenNet-0 (`7net-0`)**（NequIP 路线 E(3) 等变图网络，MPtrj，`mlip_ens`）
- **#4 `chgnet`** → **CHGNet v0.3.0**（轻量三体特征 + 价态感知图网络，MPtrj，`mlip_ens`）
- **#5 `mattersim_1m`** → **MatterSim-v1.0.0-1M**（宽温压非平衡态图网络，`mattersim2`）
- **#6 `matgl_m3gnet`** → **M3GNet (`M3GNet-MP-2021.2.8-PES`, `matgl`)**（经典轻量三体图网络对照，`mlip_ens`）
- **#7 `orb_v3`** → **ORB-v3-conservative (`orb_v3_conservative_inf_omat`)**（非等变扩散去噪图网络保守力版，OMat24，`mlip_ens` / `mlip_ts`）
- **#8 `mace_omat0`** → **MACE-OMAT-0 (`medium-omat-0`)**（高阶多体 ACE 球谐等变 MPNN，OMat24，`mlip_ts`）
- **#9 `sevenn_omat`** → **SevenNet-MF-ompa (`7net-mf-ompa`, `modal="omat24"`)**（多保真度 E(3) 张量积等变图网络，OMat24，`mlip_ts`）
- **#10 `pet_omat_s`** → **PET-OMat-S (`upet` `pet-omat-s`)**（无约束点边局部自注意力 Transformer，OMat24，`mlip_ts`）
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

## 二、两代 11 模型统一编号台账（#1–#11）

> 说明：Gen-1（#1–#6）已完成 LGPS 150 帧零样本基线评估；Gen-2（#7–#11）为 V2 同域四范式主线及外部对照。

| 编号 | 脚本标识 (`--model`) | 模型名称 | 参数量 | 架构范式与预训练域 | 环境 | 当前状态与实测结果（LGPS 150 帧零样本） |
|---|---|---|---|---|---|---|
| **SOTA** | *(文献基准)* | **DFT-PBE AIMD / DeePMD / LiFlow** | — | 第一性原理 / 专用势 / 生成式流匹配 | — | DeePMD 力 RMSE **10–30 meV/Å**；LGPS $E_a \approx \mathbf{0.19\text{–}0.22\text{ eV}}$；LiFlow $E_a = \mathbf{0.185\text{ eV}}$ |
| **#1** | `mace_mp0` | MACE-MP-0 (medium) | 4.69 M | 等变高阶多体网络（MPtrj） | `mlip_ens` | **已完成**：`RMSE_Li=111.00 meV/Å`, `slope_Li=0.9349`, `60.8 ms/fr`, `1433.8 MiB` |
| **#2** | `mace_mpa0` | MACE-MPA-0 | 9.06 M | 二代等变基座（MPtrj + sAlexandria） | `mlip_ens` | **已完成**：`RMSE_Li=72.53 meV/Å`, `slope_Li=1.0258`, `61.6 ms/fr`, `1526.0 MiB` |
| **#3** | `sevenn_0` | SevenNet (`7net-0`) | 0.84 M | E(3) 等变图网络（MPtrj） | `mlip_ens` | **已完成**：`RMSE_Li=100.61 meV/Å`, `slope_Li=0.8697`, `63.4 ms/fr`, `1224.0 MiB` |
| **#4** | `chgnet` | CHGNet v0.3.0 | 0.41 M | 轻量三体特征 + 价态感知（MPtrj） | `mlip_ens` | **已完成**：`RMSE_Li=183.79 meV/Å`, `slope_Li=0.6590`, `76.1 ms/fr`, `2125.8 MiB` |
| **#5** | `mattersim_1m` | MatterSim-v1-1M | 1.00 M | 宽温压非平衡态三体不变图网络 | `mattersim2` | **已完成**：`RMSE_Li=96.27 meV/Å`, `slope_Li=1.0060`, `44.8 ms/fr`, `740.5 MiB` |
| **#6** | `matgl_m3gnet` | M3GNet (`matgl`) | 0.23 M | 经典轻量三体图网络对照（MPF） | `mlip_ens` | 可选补跑（上游接口改动，前 6/7 已满足 V1 基线） |
| **#7** | `orb_v3` | ORB-v3-conservative | 25.5 M | 扩散去噪图网络保守力版（OMat24） | `mlip_ens` / `mlip_ts` | **V1 已完成**：`RMSE_Li=18.47 meV/Å`, `slope_Li=0.9977`, `96.1 ms/fr`, `1250.4 MiB`（V2 复测 Top10） |
| **#8** | `mace_omat0` | MACE-OMAT-0 (`medium-omat-0`) | 9.06 M | 高阶多体 ACE 球谐等变 MPNN（OMat24） | `mlip_ts` | **V2 待测**：阶段二由 `10_eval_v2_omat.py` 评估 |
| **#9** | `sevenn_omat` | SevenNet-MF-ompa (`modal="omat24"`) | 25.7 M | 多保真度 E(3) 张量积等变图网络（OMat24） | `mlip_ts` | **V2 待测**：阶段二由 `10_eval_v2_omat.py` 评估 |
| **#10** | `pet_omat_s` | PET-OMat-S (`upet`) | 25.9 M | 无约束点边自注意力 Transformer（OMat24） | `mlip_ts` | **V2 待测**：阶段二由 `10_eval_v2_omat.py` 评估 |
| **#11** | `mattersim_5m` | MatterSim-v1-5M | 4.55 M | 宽温压非平衡态三体不变图网络（5M 对照） | `mattersim2` | **V2 对照待测**：阶段二跨梯队对照评估 |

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
├── scripts/                     # 全流程可复现脚本（按 01..12 顺序编号）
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

## 四、全流程脚本契约（`01..12`）

| 脚本编号 | 职责 | 关键输入 | 关键输出与自动判定 | 状态 |
|---|---|---|---|---|
| `01_prepare_lgps.py` | 扫描去重、能量分层抽样、2×1×1 扩胞 | `LiGePS-SSE-PBE/*.extxyz` | `lgps_val_150.extxyz`、`lgps_md_100.cif` | 已完成（6550 帧去重） |
| `02_eval_offline.py` | V1 单模型逐一 `float32` 离线前向推理 | `lgps_val_150.extxyz`、跨材料测试集 | `pred_<model>.npz` | V1 已完成（6/7 模型 + 跨材料） |
| `03_analyze_ensemble.py` | V1 排行榜、Li 误差相关性、反方差融合 | `pred_*.npz` | `ensemble_summary.json` | 已完成 |
| `04_run_md_committee.py` | V1 保守力委员会压测 (`bench`) 与 ASE 4T NVT (`md`) | `lgps_md_100.cif`、`ensemble_summary.json` | `[BENCH-VERDICT]` / `[MD-VERDICT]`、`md_<T>K.traj` | V1 50 ps 对照全部完成 |
| `05_analyze_diffusion.py` | PBC 解缠绕 MSD、$D(T)$ 与 Arrhenius $E_a$ 拟合 | `md_<T>K.traj`、`diag_<T>K.csv` | `[DIFF-SUM]` / `[DIFF-DT]`、`diffusion_summary.json` | 已完成 V1；兼容 V2 轨迹 |
| `06_select_liqbc.py` | 阶段三：Li-QBC 局部分歧度选帧与三组采样消融导出 | ~6,400 帧候选池 + 委员会预测 | 随机 / 全原子 / Li-QBC 150 帧集 | 阶段三运行 |
| `07_finetune_committee.py` | 阶段三：小样本微调通用接口与权重更新 | `lgps_qbc_train.extxyz` | `models/` 微调权重 | 阶段三按需调用 |
| `08_plot_diagnostics.py` | 阶段四：误差相关性热图、Arrhenius、$\sigma_{\mathbf{F},\text{Li}}(t)$ 跳跃对齐与 Pareto 图 | `runs/` 汇总 JSON 与 CSV | `figures/*.png` | 阶段四统一出图 |
| `09_finetune_mace.py` | 阶段三：Fine-Tune-Then-Ensemble 定向微调 `MACE` 基座与消融评测 | 120 训练 + 30 验证 `.extxyz` | 微调 checkpoint 与消融评测 JSON | 阶段三编写运行 |
| `10_eval_v2_omat.py` | 阶段二：`mlip_ts` 中 OMat24 四范式模型（#7–#10，+ #11）三材料离线评估与 `RMSE_Li_top10` | LGPS / c-LLZO / $\text{Li}_6\text{PS}_5\text{Cl}$ 测试集 | `runs/offline_eval/v2_pred_*.npz` | **阶段二优先编写运行** |
| `11_convex_stacking.py` | 阶段二：单纯形约束非负岭回归（Convex Ridge Stacking + Grouped K-Fold）定权与零调参迁移验证 | `v2_pred_*.npz` | `convex_stacking_summary.json`、常权重 $\mathbf{w}^*$ | **阶段二紧接运行** |
| `12_run_md_torchsim.py` | 阶段二：1300 K NVE 3.0 fs 守恒门禁 + TorchSim 4 温度同步 Batch 跑 LGPS 与 c-LLZO 100–200 ps MD | 初始超胞 + `convex_stacking_summary.json` | NVE 校验报告、V2 四温区轨迹与 `diag_<T>K.csv` | **阶段二通宵执行** |

---

## 五、MD 压测与动力学实验进度台账（100 原子超胞，`float32`）

| 实验标签 (`--tag`) | 模型组合与常权重 | 步长 / 时长 | 核心动力学实测指标（700 / 900 / 1100 / 1300 K） | 峰值显存与可用余量 | 状态与结论 |
|---|---|---|---|---|---|
| `best1_orb3` | **#7 `orb_v3`** [OMat24] (`1.000`) | 2.0 fs / 50 ps (ASE) | $E_a = \mathbf{0.2112\text{ eV}}$（偏中值 $0.0062\text{ eV}$），$R^2 = 0.9157$；<br>$D(T) = 1.268 / 1.737 / 4.233 / 6.023 \times 10^{-5}\text{ cm}^2/\text{s}$ | **394.2 MiB**（余量 6405.8 MiB） | **PASS（已完成）**：精准落入 PBE-AIMD $0.19\text{–}0.22\text{ eV}$ 区间 |
| `comm_orb3_mpa0` | **#7 `orb_v3`** [OMat24] + **#2 `mace_mpa0`** [MPtrj/sAlex] (`0.939 : 0.061`) | 2.0 fs / 50 ps (ASE) | $E_a = \mathbf{0.1545\text{ eV}}$（偏中值 $0.0505\text{ eV}$），$R^2 = 0.9291$；<br>$D(T) = 1.950 / 3.437 / 3.954 / 7.128 \times 10^{-5}\text{ cm}^2/\text{s}$；<br>MSD $R^2$：`0.9961–0.9995`；$\sigma_{\text{Li}}$：`22.5→25.8→29.0→33.7 meV/Å`（均值 `27.8`） | **523.6 MiB**（余量 6276.4 MiB） | **CHECK（已完成）**：$\sigma_{\text{Li}}$ 单调上升验证诊断价值，但 6.1% MPtrj 跨代软化抬升低温 $D$，直接驱动 V2 同域升级 |
| `v2_lgps_omat_ens` *(计划)* | **V2 全 OMat24 四范式委员会**（Convex Ridge Stacking 常权重） | 3.0 fs / 100–200 ps (TorchSim 4T Batch) | 待阶段二 `12_run_md_torchsim.py` 运行（先过 1300 K NVE 3.0 fs 守恒门禁） | 预计 **3.2–4.8 GiB**（余量 $\ge 2.0\text{ GiB}$） | **阶段二待运行** |
| `v2_llzo_omat_ens` *(计划)* | **V2 全 OMat24 四范式委员会**（沿用 LGPS 常权重零调参迁移） | 3.0 fs / 100 ps (TorchSim 4T Batch) | 待阶段二 `12_run_md_torchsim.py` 运行（对照 c-LLZO $0.24\text{–}0.25\text{ eV}$） | 预计 **3.2–4.8 GiB**（余量 $\ge 2.0\text{ GiB}$） | **阶段二待运行** |
