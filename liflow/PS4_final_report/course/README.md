# LiFlow V1+ 课程项目阅读包

直接阅读 [PDF](LiFlow_V1plus_course.pdf)，或在支持 LaTeX 数学公式的编辑器中打开 [课程报告.md](课程报告.md)。图片保留在 figures 文件夹。正文和附录合为一份报告。提交前可在源文件中补上实际姓名和学号。

## 复算

运行以下命令可以核查文件完整性，并从逐轨迹表、各起点的参考 MSD 和方向曲线复算主要统计量。使用普通 Python 运行，需 NumPy 和 pandas。无需 GPU。

~~~bash
sha256sum -c SHA256SUMS
python verify.py
~~~

- [主实验](tables/main.csv) 中 A0、A1、A2、A5 为双轮锁定权重结果。A3、A4 只有首轮，不能直接作同预算比较。四配方三种子比较应使用 [消融明细](tables/ablation_detail.csv)。
- [逐条统计](tables/all_streams.csv) 中 seed 为训练权重编号，rep 为生成轮次，stream 为各轮内噪声编号。A0 无续训，A5 是 A0 的标量校准。LGPS 按 stream 整除 2 映射到三个起始帧。extra 与 p4 属批次统计。
- 逐条表与 archive 文件夹中的 D 使用 cm²/s。main、ablation_detail、directions、ea_fit 和正文 D 表展示 10⁻⁵ cm²/s。alpha 表示对数 MSD 斜率，alpha2 表示非高斯参数。host 为骨架 MSD，单位 Å²。
- [同窗复算](tables/windows.csv) 中 fixed_ref 固定 AIMD 为主窗，matched_ref 同步改变参考与预测拟合窗。[按起点汇总](tables/by_start.csv) 中每组含四次生成。
- [结构快照](tables/motif.csv) 中 P4 为 2.55 Å 内有四个 S 近邻的 P 数，S_bridge 是被多个 P 共用的 S 数。P4_unshared 是其四个 S 均未与其他 P 共享的 P 数。Li6PS5Cl、Li6PS5I 对应 50% 交换。max_d4、min_d5 以 Å 计。
- [复核日志](tables/stats.txt) 含配方重采样结果，列顺序为 2.5%、50%、97.5% 分位数。A1、A2、A3、A4 顺序与报告第 8 节一致。
- archive 内为选型、补充测试与旧划分汇总。archive/paired.csv 是 V1 与 V1+ 的逐条记录，tables/paired.csv 是固定权重配对区间。
- [权重摘要](tables/weights.sha256) 与 original_raw.sha256 仅用于在原项目核对源文件。本包省略原始轨迹、模型权重和训练环境。verify.py 从归档统计量复算，不执行训练或生成。
- PDF 排版源文件为 layout.typ，可用 Typst 0.15.2 和 Noto CJK SC 字体重新排版。编辑 Markdown 不会自动更改 Typst 文件。

## 原项目中的入口

从 dmy 目录进入 thiophosphate_v1plus，可查 train.py、study.py、metrics.py、analyze.py、paired.py。锁定传播器为 P_thiophosphate.pt。PS4_final_report/experiments/train.py 定义四组消融，PS4_final_report/analysis/physical.py、compare.py、paired.py 分别负责结构运动、统计与固定权重配对比较。
