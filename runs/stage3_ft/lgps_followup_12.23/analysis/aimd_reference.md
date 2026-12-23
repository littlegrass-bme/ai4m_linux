# LGPS 的 AIMD 参考核对

本实验起始结构为 100 原子的 Li40Ge4P8S48，正交晶胞边长为 17.575292、8.787646、12.657546 Å。还原为 (2\times1\times1) 扩胞前的 50 原子结构后，与原始数据中 `data.init/LiGePS-init.system/output.extxyz` 和同目录的 `output_1.extxyz` 第 401 帧一致。匹配使用原子种类、晶胞和周期性坐标，源帧 DFT 能量为 −215.7196981 eV。CIF 采用显式的有序 Ge/P、Li 排布。

| 来源 | 温度和性质 | 构型可比性 |
|---|---|---|
| Mo、Ong、Ceder（2012） | VASP PAW/PBE，600–1500 K，40 ps，2 fs。整体激活能 0.21 eV，c 轴 0.17 eV，ab 平面 0.28 eV。图 4a 的 900 K AIMD 点约为 3.1e−5 cm²/s。1100 K 没有独立 AIMD 点，直线插值约为 5.2e−5 cm²/s。 | 论文用静电能筛选 Ge/P/Li 有序排布，再选 DFT 能量最低构型。本实验的具体位点占据和晶胞仍未与该 AIMD 构型逐原子匹配。 |
| Qiu 等（2024） | 对不同 Ge/P 排布、Li 占位的 Zig、Pa、Pc 构型开展 500–900 K AIMD。表 1 按构型给出整体和方向激活能。该研究没有覆盖 1100 K。 | 当前 CIF 未与该文的具体构型逐原子匹配。 |
| He 等（2018） | 系统评估 LGPS 等材料 AIMD 扩散估计的有限采样误差。 | 用于解释窗口和重复轨迹的不确定性。 |

Mo 图中数据为近似图读值，单位为 cm²/s。900 K 取圆点中心，1100 K 按横轴 1000/T 在拟合直线上读取。两者可作为量级参考。在构型匹配前，比较表仅报告模型相互之间的差异。

- [Mo 等原文，图 4](https://ceder.berkeley.edu/publications/YiFei_Lithium_Conductor.pdf#page=3)
- [Qiu 等原文](https://doi.org/10.3390/ma17081810)
- [He 等原文](https://doi.org/10.1038/s41524-018-0074-y)
