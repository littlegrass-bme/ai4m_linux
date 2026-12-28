# PS₄ 硫化物跨组成迁移研究

## V1+ 课程报告与 10 分钟汇报

[课程报告 PDF](course/LiFlow_V1plus_course.pdf) · [在线阅读](course/课程报告.md) · [结果与复核脚本](course/)

[汇报 PPTX](slides/LiFlow_V1plus_10min_v3.pptx) · [幻灯片 PDF](slides/LiFlow_V1plus_10min_v3.pdf)

课程版以 V1+ 跨组成迁移为主线，附录收录分温消融、拟合窗口复核与未采用的训练方案。幻灯片文件名中的 v3 表示排版版本，汇报模型为 V1+。

## 原始研究报告与复现包说明


> GitHub 版包含报告、图表、结果表、权重与代码。下文的轨迹复算命令针对完整复现包。仓库按既有规则省略 NPZ 数组，另未收录 mat.gz、完整日志及复现包根目录校验清单。
从[报告](报告.md)开始阅读，统计细节与失败记录见[补充材料](补充材料.md)。建议在支持数学公式的 Markdown 编辑器中打开。解压后保留相对目录以显示插图。

## 文件

- 阅读包内含正文、补充材料、14 张 PNG 图、SVG 源图及结果表。复现包另含训练和评估代码、输入数组、归档模型、新增对照权重、日志和生成轨迹。复现包从 PS4_final_report 子目录进入。
- 最终传播器为上一级 thiophosphate_v1plus 目录中的 P_thiophosphate.pt，与 p120.pt 一致。校正器为 liflow_1224/liflow-src/ckpt/C_universal.ckpt。experiments 下的十份新增权重只用于消融。
- 结果从 [main.csv](tables/main.csv)、[paired.csv](tables/paired.csv)、[ablation.csv](tables/ablation.csv)、[zig_summary.csv](tables/zig_summary.csv) 开始查阅。main、ablation_detail、directions 和 ea_fit 的 D 使用 10⁻⁵ cm²/s。all_streams、zig、zig_summary 和原始逐轨迹文件使用 cm²/s。原始字段 alpha 为 MSD 对数斜率，motion 中的 alpha2 为非高斯参数。
- A0 为通用模型，A1 为 V1，A2 为 V1+，A3 移除骨架教师项，A4 控制候选帧对数，A5 只校准通用模型输出的 D。main 只用编号 0 的训练权重，A3、A4 各一轮，A0、A1、A2 各两轮。三种子比较请使用 ablation_detail。
- 归档实验使用的 LiFlow 源文件及许可证位于 liflow_1224/liflow-src。各数据来源见报告，原始压缩分卷、完整历史 ASE 轨迹及独立测速用的 MACE 权重未重复打包。

## 复算

在复现包解压目录下操作，保持五个同级目录。当前环境为 Linux、Python 3.11.18、PyTorch 2.6.0+cu124、NumPy 2.1.3、SciPy 1.17.1、pandas 3.1.2、ASE 3.30.0、Matplotlib 3.11.2，中文字体 Noto Sans CJK SC。GPU 计时另用 mace-torch 0.3.17。

```bash
sha256sum -c SHA256SUMS
cd PS4_final_report
bash analysis/rebuild.sh
```

校验应在复算之前执行，重绘 SVG 会改变文件摘要。脚本读取现有轨迹，不更新权重，按顺序核对数据与权重、计算结构与运动指标、重采样、汇总同窗结果、验证并重绘。训练文件摘要见 [原始清单](tables/original_training_data.csv)。双份 mat.gz 服务于两种脚本相对路径。

## 重新运行对照

需要 CUDA。为避免影响原始证据，建议使用解压副本。下面在新副本中将归档输出移到单独目录，脚本会重算新增的十份权重和新增轨迹，初始 V1、V1+ 和既有基线仍按实验设计从归档读取。

```bash
mkdir saved
mv experiments/A[1-4]_*.json experiments/A[1-4]_*.pt experiments/A[1-4]_*.log experiments/runs saved/
mkdir experiments/runs
bash experiments/run.sh
python experiments/zig.py
bash analysis/rebuild.sh
```

若保留现有 JSON 或 NPZ，训练与生成脚本会跳过已完成的项目。不同设备和浮点实现可能产生不同的长程轨迹。

## 依赖原工作区的步骤

- 历史基准默认从归档的 44 条逐轨迹统计与质控表重建。仅在具备原始 ~/project 档案时运行 `python analysis/raw.py` 和 `python analysis/zig_results.py --refresh`。
- 运行 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python experiments/timeit_md.py` 需要原工作区已核验的 MACE 权重及共享 GPU。仅对可信的原始模型使用该加载方式。默认复算读取存档计时。
- 公开通用数据的八张索引已提供。analysis/scan.py 从解压后的原始 tar 流读取索引，正常复算无需扫描大文件。
