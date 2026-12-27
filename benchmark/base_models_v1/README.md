# wh_project 基座模型五级证据链 benchmark（v1，证据审计版）

**状态：v1，未完成全部“每一级都有独立误差棒”的验收。** 本目录只报告能从 `wh_project` 公开快照严格复算的量；无法估计的项在[覆盖矩阵](#覆盖矩阵)中标为 missing / pilot-only，没有用代理指标或跨批次插补。

- 基座模型：**MACE-MP-0**、**CHGNet**、**M3GNet**
- 主材料：**LGPS**（静态力：LiGePS_SSE_PBE；650 K RDF：CrySF；扩散：Qi Zig_2）；第二材料：β-Li3PS4（只用于 MD 稳定性复核）
- 数据快照：`shuimoniang/wh_project`
  - `experiment/round2` @ `3155da5fff378df86e782c58ab50f2b0d3e80d12`：生产表、650 K 补充、RDF、方向和非静力量
  - `experiment/ensemble-audit` @ `cbae3af66ab81459dd23573c41aaf4320d4386bc`：静态力 Gram 统计
- 本报告不训练、不微调、不新增 MD。原始轨迹、`local/` 逐原子静态预测和部分轨迹块留在原计算环境，因此本快照不能补齐 Top-10% 原子级力误差和 RDF 独立重复误差。

## 结论摘要

1. **基座三模型的静态力排序为 MACE-MP-0 < CHGNet < M3GNet（误差从小到大）。** 在 400 原子集上，all/Li/host 的 force-component RMSE 分别为：MACE-MP-0 **245.2/112.4/302.9**、CHGNet **316.6/186.7/379.2**、M3GNet **418.3/192.1/516.7 meV/Å**。host 误差是 Li 误差的约 **2.0–2.8 倍**；只看 Li 或只看 all 会掩盖 P/Ge/S 骨架的误差。
2. **M3GNet 在扩散稳定性上是硬失败。** 90 条主生产轨迹中 M3GNet **0/30** 通过逐种子 QC；加上 650 K 补充后 **0/33**。LGPS 上 0/18、β-Li3PS4 上 0/15。MACE 和 CHGNet 在 700 K LGPS 上均为 3/3 通过，800 K 为 3/3 和 2/3。
3. **静态力与扩散排序在本基座集上没有出现“力很好但扩散错”的反转。** 但这不是对假阳性问题的完整否证：静态力、650 K RDF、Qi 扩散来自不同的 LGPS 结构/轨迹批次，且本快照缺少 RDF 与 Li/host 动力学的独立重复误差；不能把五级数字当作同一轨迹链上的强因果结论。
4. **M3GNet 的 900 K/650 K 结构风险有独立的第 IV 级证据。** 在 650 K、1.32 ps 窗口，M3GNet 的 Li MSD 是 AIMD 的 5.70 倍，骨架 MSD 是 AIMD 的 5.58 倍；骨架和 Li 一起漂移，不能把位移解释为有效 Li 通道输运。
5. **CHGNet 有可报告的 Ea，但为描述性结果。** Qi 五温（500–900 K）CHGNet `Ea = 0.1110 ± 0.0166 eV`，AIMD `0.1698 ± 0.0096 eV`；MACE 仅 700/800 K 两个共同温点，按原预设无 Ea；M3GNet 无 accepted D。
6. **本快照未满足“逐级独立误差棒”。** Top-10% 高力原子、RDF 独立重复误差、生产级 NVE、MACE Ea、M3GNet 的 D/Ea 仍缺失；具体清单见覆盖矩阵与末尾的补数建议。

## 覆盖矩阵

| 级别 | 指标 | 本次覆盖 | 误差处理 | 状态 |
|---|---|---|---|---|
| I | 静态 all/Li/host RMSE | MACE/CHGNet/M3GNet；46 帧/9 组（50 原子）与 54 帧/10 组（400 原子） | 9/10 组 cluster bootstrap，95% CI | 可用 |
| I | Top-10% 高力原子 | 无逐原子预测 | 未估计 | **missing**；仓库只存每帧 all/Li Gram，不能还原原子 Top-10% |
| II | MD 稳定性/结构 QC | 3 seed/条件；90 条 main + 9 条 650 K 补充 | Wilson 95% CI；按 seed 计 | 可用；M3GNet 0 accepted |
| II | NVE 稳定性 | 3 个 dt，每个 1 条 50 fs pilot | OLS 斜率 SE；无独立 seed | **pilot-only**；不能作为生产 NVE gate |
| III | 650 K CrySF RDF（Li–S/P–S/Ge–S） | 每模型 1 条曲线；134 帧窗口 | 点估计；无 seed/block CI | 部分；**无独立重复误差** |
| IV | 方向动力学（D_c、D_⊥、各向异性） | MACE/CHGNet；650/700/800 K，2–3 seed/点 | seed 范围；列出 n | 可用；M3GNet 无 accepted |
| IV | Li vs host MSD | 650 K CrySF，1.32 ps，90 time origins | 点估计；time origins 不是独立 seed | 部分；无 block/bootstrap 误差 |
| V | D(T) vs Qi AIMD | MACE/CHGNet；主生产 1–3 seed/温；650 K 补充单独列出 | seed 范围；AIMD ±2 px 区间 | 可用但覆盖不齐；M3GNet 无 D |
| V | Ea vs Qi AIMD | CHGNet 5 温；MACE 2 个 ≥2-seed 共同温点；M3GNet 0/18 | 斜率 SE；MACE/M3GNet 缺 | 部分 |
| 跨级 | 同一结构/轨迹的五级链 | 静态 LiGePS；RDF CrySF；输运 Qi；部分 MD β | — | **not a single-cohort ladder** |

完整机器可读版本：[results/coverage.csv](results/coverage.csv)。

## 数据与分组

### 模型

- **MACE-MP-0**：源文档记录的 medium checkpoint `2023-12-03-mace-128-L1_epoch-199.model`（MACE-torch 路线）。
- **CHGNet**：`chgnet==0.3.8`，权重 `0.3.0`。
- **M3GNet**：`m3gnet==0.2.4`，TensorFlow 2.20，权重 `MP-2021.2.8-EFS`。

静态力任务使用 LiGePS_SSE_PBE 前 100 个 DFT-PBE 构型（GeLi10P2S12），按 50/400 原子分层，不是 Qi Zig_2 的轨迹配套力标签；仓库本身也注明这些构型是否在预训练集中未知，因此不能据此宣称严格零样本泛化。动态证据的参考批次分别是 Qi Zig_2 数值参照、CrySF 650 K 原始 AIMD 和 β-Li3PS4 文献/参考。

### 统计约定

- **静态力**：力为每原子 3 分量；报告 RMSE 为 force-component RMSE（meV/Å）。all 为全部原子，Li 为 Li 原子；host 由 all/Li 的 MSE 分解得到，不是 RMSE 直接相减。由 40% Li 化学计量可严格分解：
  * \(N_{\text{all}}\mathrm{MSE}_{\text{all}}=N_{\text{Li}}\mathrm{MSE}_{\text{Li}}+N_{\text{host}}\mathrm{MSE}_{\text{host}}\)。
  50/400 帧按来源组做 cluster bootstrap（3000 次，2.5–97.5%），不是把原子当独立样本。
- **MD**：通过判定使用 `stage90/diffusion_results.csv` 的 `status == released_per_seed`；650 K 补充的 accepted 计数取自 `directions.csv`（9 条补充中 5 条 accepted）。置信区间为 Wilson 95%。
- **NVE**：对 0.5/1.0/2.0 fs 三组各一条 50 fs pilot 做总能量-时间线性回归；漂移 SE 是 OLS 斜率 SE，不代表独立 seed 间误差，且 NVE 中的温度本来就不守恒。
- **RDF**：使用 `post_physics/rdf.csv` 的 80 个径向箱；L1 = 平均 |g_model − g_AIMD|，L2 = 均方根差。650 K 源窗口 3.99 ps、134 帧（30 fs 采样），每模型 1 条归档曲线；模型/参考曲线有共同归一化，不将普通距离直方图当 RDF。
- **方向与 MSD**：`directions.csv` 中 D、D_c、D_⊥、α_c、α_⊥ 为逐 seed；按组报告几何平均 D/D_c/D_⊥ 与 seed 范围，各向异性比报告 seed 均值及范围。`elements.csv` 在 1.32 ps 的最大共同延迟给出 Li 与 framework MSD；90 个 time origins 之间有重叠，不独立。
- **输运**：D(T) 用 accepted seed 的几何平均，误差用 seed 范围；AIMD 参照为 Qi 数值读图，区间为 ±2 px。Ea 用仓库预先设定的单模型共同温区拟合；650 K 补充与 main 的轨迹长度不同，未纳入预先设定的 Ea 比较。

## Level I：静态力精度

![静态力 all/Li/host](figures/fig1_static_force.png)

| 原子数 | 模型 | all | Li | host | 样本 |
|---:|---|---:|---:|---:|---|
| 50 | MACE-MP-0 | 210.8 [166.9, 245.5] | 92.2 [72.7, 106.5] | 261.5 [205.5, 304.5] | 46 帧 / 9 组 |
| 50 | CHGNet | 261.5 [212.9, 299.4] | 141.4 [108.3, 163.9] | 317.3 [260.3, 363.4] | 46 帧 / 9 组 |
| 50 | M3GNet | 358.0 [278.3, 420.4] | 158.1 [123.9, 182.9] | 443.8 [345.1, 522.3] | 46 帧 / 9 组 |
| 400 | MACE-MP-0 | 245.2 [241.6, 249.0] | 112.4 [110.4, 114.3] | 302.9 [298.5, 307.9] | 54 帧 / 10 组 |
| 400 | CHGNet | 316.6 [307.8, 325.5] | 186.7 [178.7, 195.4] | 379.2 [369.4, 388.8] | 54 帧 / 10 组 |
| 400 | M3GNet | 418.3 [416.0, 420.7] | 192.1 [187.8, 196.4] | 516.7 [513.8, 520.4] | 54 帧 / 10 组 |

数值单位 meV/Å，方括号为 95% cluster-bootstrap CI；完整列见 [results/static_force.csv](results/static_force.csv)。

实现校验：同一 Gram 分解复现了归档 `force_scores50/400.csv` 中的最佳单模型（MPA）与最佳 Li 单模型（DPA）数值（例如 50 原子 MPA all/Li 为 89.01/63.14，400 原子 MPA 为 103.21/74.06 meV/Å），说明下面的基座模型数字使用同一约定。

**隐藏维度：**

- **Li 之外的骨架误差更大。** 在 400 原子集上，host/Li RMSE 比为 MACE **2.70**、CHGNet **2.03**、M3GNet **2.69**。基座模型的 Li 指标看起来明显好于 all/host，但这是对 host 误差的掩盖，不是骨架准确。
- **力幅值系统性偏小。** 400 原子集上 all/Li 的力-参考斜率分别为 MACE 0.796/0.934、CHGNet 0.722/0.659、M3GNet 0.609/0.714；Li 斜率并不总等于 all 斜率，说明“Li 专用拟合”会改变骨架力尺度。
- **Top-10% 高力原子不可估计。** `wh_project` 只提交了每帧 all/Li 的 7×7 Gram 统计，逐原子的 `local/*.npz` 预测不在仓库；本报告没有用“每帧高误差”或“高力帧”冒充原子 Top-10%。补充这一项需要恢复 `local` 逐原子力缓存，或用同一 checkpoint 重新做静态推理。

## Level II：NVE / MD 稳定性

### MD 生产 QC

| 模型 | 650 K 补充（LGPS） | 700 K（LGPS） | 800 K（LGPS） | 90 条 main | 99 条全部 |
|---|---:|---:|---:|---:|---:|
| MACE-MP-0 | 3/3 | 3/3 | 3/3 | 13/30 | 16/33 |
| CHGNet | 2/3 | 3/3 | 2/3 | 14/30 | 16/33 |
| M3GNet | 0/3 | 0/3 | 0/3 | 0/30 | 0/33 |

- 700/800 K 为 3 seed/条件；650 K 为原项目额外 9 条补充（MACE 3、CHGNet 2、M3GNet 0 通过）。90 main = LGPS 45 + β-Li3PS4 45；99 = 90 + 9。
- **M3GNet 0/33** 的失败原因是结构诊断，不是“没有启动”。LGPS 0/18；β-Li3PS4 0/15。即使只看 700 K 或 800 K，也是 0/3。
- 99 条总通过 **32/99**（MACE 16、CHGNet 16、M3GNet 0）；其中 LGPS 27/54、β-Li3PS4 5/45。
- Wilson 区间见 [results/md_stability.csv](results/md_stability.csv)。0/33 的 95% 上界约 10.4%；3/3 在 n=3 时区间很宽，不能把小样本当作高精度通过率。

![MD 稳定性](figures/fig2_md_stability.png)

### NVE pilot

| 模型 | 0.5 fs 漂移（meV/atom/ps） | 0.5 fs 起始→结束 T | 2.0 fs 漂移 | 独立轨迹 |
|---|---:|---|---:|---:|
| MACE-MP-0 | −0.134 ± 0.009 | 702 → 1099 K | −2.04 ± 0.29 | 1 条 × 3 dt |
| CHGNet | −0.079 ± 0.010 | 702 → 923 K | −1.85 ± 0.27 | 1 条 × 3 dt |
| M3GNet | −0.032 ± 0.010 | 702 → 697 K | −0.513 ± 0.328 | 1 条 × 3 dt |

这些是 50 fs 方法学 pilot，初始温度约 702 K；NVE 不控温，温度大幅变化本身不等于能量不守恒，但也说明它们不能替代生产级 NVE 稳定性检查。三个 dt 不是三个独立 seed。完整 9 行见 [results/nve_pilot.csv](results/nve_pilot.csv)。

## Level III：650 K RDF

![RDF](figures/fig3_rdf.png)

**同构型窗口：** CrySF LGPS 650 K 原始 AIMD，模型 1729 seed，取各轨迹跳过 2 ps 后的 3.99 ps（30 fs 采样、134 帧）；Li–S、P–S、Ge–S 均按精确球壳体积和 Li/S 数密度归一化。此表是**点估计**；归档中每个模型只有一条 RDF 曲线，没有独立 seed/block RDF。

| 模型 | Li–S L1 / L2 | P–S L1 / L2 | Ge–S L1 / L2 |
|---|---:|---:|---:|
| MACE-MP-0 | 0.057 / 0.121 | 0.106 / 0.330 | 0.121 / 0.331 |
| CHGNet | 0.132 / 0.268 | 0.088 / 0.283 | 0.102 / 0.285 |
| M3GNet | 0.159 / 0.289 | 0.183 / 0.600 | 0.216 / 0.576 |

- **MACE 的 Li–S 最接近 AIMD，但 P–S/Ge–S 的 L2 高于 CHGNet。** 只报告 Li–S 会把“局部 Li 配位较好”误读为综合结构保真。
- Li 第一峰（bin 0.05 Å）CN：AIMD 4.49；MACE 4.39、CHGNet 4.24、M3GNet 4.09。M3GNet 的 P–S L2 0.600、Ge–S L2 0.576 最大。
- 这些结果与 M3GNet 的 0/18 LGPS QC、650 K 骨架 MSD 偏大方向一致；但 RDF 只有单条曲线，不能给出统计显著性。
- 该 RDF 来自 CrySF，不是 Qi Zig_2 生产轨迹；因此不能直接充当 Qi 扩散的“同轨迹结构闸门”。

## Level IV：MSD 与方向动力学

![方向与输运](figures/fig4_direction_transport.png)

### D_c / D_⊥

| 模型 | T (K) | n seed | D (10⁻⁵ cm²/s, 几何均值) | D_c / D_⊥ seed 均值 [范围] |
|---|---:|---:|---:|---:|
| MACE-MP-0 | 650* | 3 | 3.05 | 2.21 [1.93, 2.53] |
| MACE-MP-0 | 700 | 3 | 3.25 | 1.78 [1.62, 2.05] |
| MACE-MP-0 | 800 | 3 | 4.61 | 2.43 [2.03, 2.74] |
| CHGNet | 650* | 2 | 5.92 | 1.84 [1.71, 1.97] |
| CHGNet | 700 | 3 | 7.06 | 1.18 [0.90, 1.44] |
| CHGNet | 800 | 2 | 7.42 | 1.20 [0.97, 1.44] |

`*` 650 K 为 100 ps 补充；700/800 K 为 200 ps 主生产。M3GNet 没有 accepted D，因此没有方向统计。逐 seed 的 α_c/α_⊥ 在 650/700 K 接近 1，800 K 的 CHGNet 有偏离；完整列见 [results/direction_dynamics.csv](results/direction_dynamics.csv)。

- **MACE 在各温度都表现为 c 方向快于垂直方向**（比值约 1.8–2.4）；CHGNet 在 700/800 K 更接近各向同性。差异有 seed 范围，但 n 只有 2–3；不能把它当作稳定普适的通道机制。
- 只看各向同性 D 会掩盖 c 轴偏好；只看 D_c 又会掩盖垂直方向。因此这里把 D_c、D_⊥ 和比值一起列出。

### Li 与 host 的 MSD

CrySF 650 K、1.32 ps 共同窗口（90 个 time origins）：

| 体系 | Li MSD (Å²) | framework MSD (Å²) | Li / AIMD | framework / AIMD |
|---|---:|---:|---:|---:|
| AIMD | 1.599 | 0.206 | 1.00 | 1.00 |
| MACE-MP-0 | 3.096 | 0.264 | 1.94 | 1.28 |
| CHGNet | 3.866 | 0.494 | 2.42 | 2.39 |
| M3GNet | 9.117 | 1.151 | 5.70 | 5.58 |

**M3GNet 的问题不是单纯的 Li 扩散高估：其骨架 MSD 同时达到 AIMD 的 5.58 倍。** 这与 `structural_review_required` 的失败模式一致；Li 位移不能全部解释为有效 Li 通道输运。90 个 time origins 相互重叠，不是独立 seed，故此处只给点估计而不伪造误差棒。完整数值见 [results/li_host_msd.csv](results/li_host_msd.csv)。

## Level V：D(T) 与 Ea

| 模型 | T (K) | n seed | D (10⁻⁵ cm²/s) [seed range] | AIMD (10⁻⁵ cm²/s) | log10 误差 |
|---|---:|---:|---:|---:|---:|
| CHGNet | 500 | 3 | 3.50 [3.14, 3.99] | 0.488 | +0.855 |
| CHGNet | 600 | 3 | 5.06 [4.35, 5.51] | 0.828 | +0.786 |
| CHGNet | 700 | 3 | 7.06 [6.12, 8.65] | 1.593 | +0.646 |
| CHGNet | 800 | 2 | 7.42 [6.90, 7.98] | 2.049 | +0.559 |
| CHGNet | 900 | 3 | 12.30 [11.56, 13.71] | 2.702 | +0.658 |
| MACE-MP-0 | 700 | 3 | 3.25 [3.03, 3.59] | 1.593 | +0.310 |
| MACE-MP-0 | 800 | 3 | 4.61 [4.28, 5.33] | 2.049 | +0.352 |

- 主生产 n=1 的 MACE 600 K（D=2.196×10⁻⁵）和 900 K（5.025×10⁻⁵）保留在 [results/transport_DT.csv](results/transport_DT.csv)，但不进入 ≥2-seed 的比较/拟合。M3GNet 没有 accepted D。
- 650 K 补充（100 ps）单独列出：MACE n=3、D=3.047×10⁻⁵；CHGNet n=2、D=5.919×10⁻⁵；均未纳入预先设定的 Ea。
- **Ea（Qi 五温，CHGNet）**：`0.1110 ± 0.0166 eV`（描述性拟合；n=5 个温度、该五温内 14 个 accepted seed；650 K 补充的 2 个 CHGNet seed 不在预设拟合内），AIMD `0.1698 ± 0.0096 eV`，低估约 0.059 eV。MACE 只有 700/800 两个 ≥2-seed 共同温点，按预设无 Ea；M3GNet 无 accepted D。详见 [results/activation_energy.csv](results/activation_energy.csv)。
- D(T) 的 2–3 个 seed 的离散度只给出范围；该基准并没有形成“三个模型 × 多温 × 多种子”的完整 Arrhenius 矩阵。

## 五级链的解释边界

本快照的静态力、650 K RDF、Qi 扩散来自不同 LGPS 结构批次：LiGePS_SSE_PBE（静态）→ CrySF（650 K AIMD/RDF）→ Qi Zig_2（500–900 K 生产输运）。β-Li3PS4 又作为第二材料参与 MD。模型集合固定，但**结构、轨迹长度、参考和筛选条件不固定**。因此：

- 可以在“同一模型集、同一能量模型”层面比较各维度的排序；
- 不能据此声称某个静态力误差必然导致同一轨迹的扩散误差；
- 不能在未补齐 Top-10%、RDF seed/block 误差、生产级 NVE、MACE Ea 的情况下宣称“五级每一级都有误差棒”；
- 本基座集也没有展示“低静态 RMSE + 错误扩散”的反转：静态误差排序与扩散/结构失败方向总体一致。若目标正是检验这种假阳性，下一步应把静态力较低的融合成员（如 MACE-MPA-0 / DPA-SSE 权重）纳入同一 MD/QC/RDF 管线，而不是只审计三个基座模型。

## 复现

源数据不在本仓库内；先克隆两个公开分支，然后运行：

```bash
git clone --branch experiment/round2 https://github.com/shuimoniang/wh_project.git wh-round2
git clone --branch experiment/ensemble-audit https://github.com/shuimoniang/wh_project.git wh-ensemble
python -m pip install -r requirements.txt
python scripts/analyze.py --round2-root wh-round2 --ensemble-root wh-ensemble/ensemble --out results
python scripts/plot.py --results results --round2-root wh-round2 --out figures
```

脚本默认使用当前分支的 `results/`、`figures/` 相对路径；数据源文件及其 SHA-256 见 [SOURCE.md](SOURCE.md) 和 `source_manifest.csv`。本报告的数值表、图、覆盖矩阵都由这两个脚本产生。

## 补数优先级（按对“五级严谨性”的影响排序）

1. **Top-10% 高力原子**：恢复 `ensemble/local/{model}{50|400}.npz` 原始逐原子预测，或用同一 MACE-MP-0/CHGNet/M3GNet checkpoint 重算静态力。否则 Level I 只能有 all/Li/host，不能报高力尾。
2. **生产级 NVE**：至少 3 个独立初速 seed × 至少 4–5 ps，同一 50/128 原子结构；报告能量漂移、Li–host 温度差、r_min；当前 50 fs pilot 不足以做闸门。
3. **RDF 误差**：至少每模型 3 个独立 seed，或从 650 K 原始轨迹按块计算 RDF；当前单条 134 帧曲线只能做偏差点估计。
4. **MACE Ea**：补充 600/650/900 K 的独立 seed，使至少 3 个相同轨迹长度、相同相/机制的 ≥2-seed 温点进入拟合；M3GNet 需先解决结构失败。
5. **同轨迹五级链**：为同一 LGPS 结构同时提供静态力标签、AIMD RDF、多温生产轨迹和 D/Ea 参照；否则报告的五个级别只能作为“跨批次证据审计”。

## 文件

- [results/static_force.csv](results/static_force.csv)：静态力 all/Li/host、cluster-bootstrap CI、力斜率
- [results/nve_pilot.csv](results/nve_pilot.csv)：50 fs NVE pilot
- [results/md_stability.csv](results/md_stability.csv)：MD 逐条件及汇总 Wilson 区间
- [results/rdf_metrics.csv](results/rdf_metrics.csv)、[results/rdf_peaks_bin0.05.csv](results/rdf_peaks_bin0.05.csv)
- [results/direction_dynamics.csv](results/direction_dynamics.csv)
- [results/li_host_msd.csv](results/li_host_msd.csv)
- [results/transport_DT.csv](results/transport_DT.csv)
- [results/activation_energy.csv](results/activation_energy.csv)
- [results/coverage.csv](results/coverage.csv)
- [source_manifest.csv](source_manifest.csv)、[SOURCE.md](SOURCE.md)
