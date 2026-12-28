# LiFlow 硫化物电解质实验

## V1+ 课程报告与 10 分钟汇报

[课程报告 PDF](PS4_final_report/course/LiFlow_V1plus_course.pdf) · [在线阅读](PS4_final_report/course/课程报告.md) · [结果与复核脚本](PS4_final_report/course/)

[汇报 PPTX](PS4_final_report/slides/LiFlow_V1plus_10min_v3.pptx) · [幻灯片 PDF](PS4_final_report/slides/LiFlow_V1plus_10min_v3.pdf)

课程版以 V1+ 跨组成迁移为主线，附录收录分温消融、拟合窗口复核与未采用的训练方案。幻灯片文件名中的 v3 表示排版版本，汇报模型为 V1+。

从 [LiFlow 通用模型](https://github.com/learningmatter-mit/liflow/tree/e6fc475361d046865f12cae1aee11c4f56c48d87) 出发，研究在含 PS₄ 的硫化物上续训能否改善其他组成的锂扩散预测。上游源码、权重及 [MIT 许可证](liflow_1224/liflow-src/LICENSE) 保留在 liflow_1224 下。

## 最终模型 V1+

[完整报告](PS4_final_report/报告.md) · [补充材料](PS4_final_report/补充材料.md) · [模型与推理代码](thiophosphate_v1plus/) · [复现说明](PS4_final_report/README.md)

仅用三种硫银锗矿的 AIMD 续训。LGPS 三温配对误差由通用模型的 0.4612 降至 0.1046 dex。900 K 的总扩散量接近参考值，但方向偏好仍偏弱。下方早期版本采用不同测试集，指标分开解读。

## 模型与评测

|版本|训练数据|四个测试组成的平均绝对对数误差（dex）|
|---|---|---:|
|通用模型，同样的几何筛查|原始权重|0.3302|
|[V1](thiophosphate/report.md)|Li₆PS₅Cl、Li₆PS₅I、Li₆PS₅Br 的 AIMD，留出 LGPS|0.1041|
|[V2](thiophosphate_v2/report.md)|扩充 Cl、I 数据并加入 LGPS 的 AIMD|0.1085|

以上指标使用 600、800 K 的 MVL 电导率换算参考值，拟合窗口为 10–30 ps。两个版本复用同一测试集。只比较扩散系数时，通用模型在开发集按温度校准后达到 0.0865 dex，详见[对照表](thiophosphate/summary.csv)。最新 LGPS 迁移评测请用 V1+。

## 运行 V1

在仓库根目录使用装有 CUDA 版 PyTorch 的环境。保留目录结构，推理会读取相邻的 liflow_1224。

```bash
cd liflow/thiophosphate
python -m pip install -r requirements.txt
python predict.py example.extxyz 600 --seed 42
```

可换用 800 K 或加上 `--base` 跑通用模型。V2 在 thiophosphate_v2 下使用同样的命令。

## 实验记录

- [LGPS 末层微调](liflow_1224/实验报告.md)、[候选材料筛选](family)、[跨材料 AIMD 续训](routeB/实验报告.md) 和 [扩散评测与 MD 对照](transport/研究报告.md) 保留了早期实验。
- [V3](thiophosphate_v3/notes.md) 和 [ps4_sources](ps4_sources) 收录补充 MACE-MD 数据的脚本与阶段性质检记录，尚无最终权重或评测。
- 此快照包含推理所需文件、训练与评测脚本、结果表和模型。原始轨迹、训练帧对、运行缓存和外部 MACE 模型未提交。重新训练或运行完整基准时需按各版报告准备数据，包括 routeB/pairs、routeB/mat.gz 和 liflow_1224/data 下的轨迹。部分采集与打包脚本使用原实验机的绝对路径。
