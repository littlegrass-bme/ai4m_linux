# LiFlow 含 PS₄ 硫化物扩数对照

V1 存于 ../thiophosphate。V2 从通用传播器重新训练，保留 C_universal、骨架约束、噪声先验、Adam、梯度裁剪和批大小。训练 360 步，保存 120、240、360 步，仅在开发集比较 120 和 360 步，沿用原选型规则。每个循环随机排列四种组成，各更新一次。同组成内按 50%、0%、100% 交换率或 650、900、1150 K 轮换。每 120 步抽 480 对，因此比较的是固定预算下改变训练数据分布的结果。不能单独归因于某种材料或温度。

## 数据

- 沿用 ../routeB/pairs 中 Li6PS5Cl、Li6PS5I、Li6PS5Br。原可选帧对 580、450、4503。
- 新下载 [Morgan 轨迹](https://github.com/bjmorgan/data_argyrodite_disorder/tree/HEAD/data)，Cl、I 各取 0p、100p 的 run1–5。只用 actual_XDATCAR 和 frame_numbers，详见 urls、raw.sha256。按[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8029578/) 500 K、2 fs，存帧间隔 50 步，每隔 10 帧配对，分段展开周期坐标，不跨段配对。新增 2260 对。
- [LiFlow 公开 LGPS](https://zenodo.org/records/14889658) 使用 ../liflow_1224/data 的缓存，核对 manifest.json 中的 SHA256，200 原子，每 67 帧为 1.005 ps。共 29342 对，全部作为训练候选。LGPS 不再是留出组成。未用 1400 K 或时间不确定的 LiPS20 数据。帧对重叠，不能折算为独立轨迹总时长。
- [Ca 掺杂 Li3PS4 候选](https://zenodo.org/records/18374399) 下载 INCAR 返回 403，未核实连续 AIMD 时间轴，未纳入。
- MVL 开发集 11、493、51、52、53 和测试集 24、38、57、66 保持原样。复用 V1 通用权重的基线轨迹。参考 D 由 MVL 电导率换算。各条件 6 条 110 步轨迹，取 D 中位数。温度和组成等权。前后两次共用测试集，并非新盲测。

## 复现

在 dmy 下另建空目录，复制本目录脚本和 raw，创建 pairs、runs，复制 ../thiophosphate/runs/M*base*.npz 到 runs。使用 mlip_ens，依次执行 sha256sum -c raw.sha256、python prepare.py、bash run_v2.sh、python compare_v2.py。不要复用已经存在的续训轨迹，生成程序会跳过既有文件。CUDA 归约可能使复跑结果波动。compare_v2.py 以噪声编号配对重抽一万次，正值表示 V2 误差降低，仅反映六个噪声流的不确定性。
