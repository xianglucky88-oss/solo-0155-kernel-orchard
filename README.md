# Kernel Orchard

试验操作者用带观测噪声的多维实验数据拟合高斯过程。计算候选点置信区间和协方差，在总成本与最小距离约束下逐个提案或组合提案，并在收到测量后更新后验。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q kernelorchard example.py
python3 -B example.py
python3 -B example.py one_point
```

应用可以从 `kernelorchard` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 可运行工作流

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
| `one_point` | 单点后验 | 后验均值与带噪观测的解析参考一致 |
| `duplicate_noise` | 重复点与异方差 | 同一位置的有噪重复观测可分解并预测 |
| `multidimension` | 各向异性空间核 | 各维尺度使不同方向产生不同影响 |
| `joint` | 联合后验协方差 | 联合协方差对角等于单点方差 |
| `calibration` | 核参数校准 | 按候选边际似然排序并交付最佳可用模型 |
| `leave_out` | 留一诊断 | 留一均值与直接去掉对应观测重训一致 |
| `interval` | 预测区间与对比 | 预测区间随方差变化且能比较不同查询 |
| `proposed_batch` | 成本与候选间距 | 批量提案不超预算且排除过近点 |
| `acquisition_modes` | 采集函数对照 | 不同采集规则能让探索和改进选择不同点 |
| `campaign_receipt` | 提案状态与测量回填 | 回填改变后验且取消提案不能再回填 |
| `station_alignment` | 多站候选摆位概率与混合地图预测 | 全部读数更新候选摆位后验，联合协方差包含摆位不确定性 |

使用小型密集协方差矩阵和直接 Cholesky 分解。精度以双精度浮点语义为准。候选批次使用贪心选择，适合小型实验。

## 多站候选摆位与统一地图

旧站可以只保存站内读数；每个站提供若干全局地图候选摆位 `Placement(key, location, prior)`，同一站的全部读数共享一个离散摆位。`align_stations(stations, gp, query_locations)` 枚举联合摆位假设，用全部读数计算每个联合假设的边际似然，再归一化得到：

- `AlignmentResult.probabilities`：每站各候选摆位的后验概率；
- `AlignmentResult.weights` / `assignments`：各联合摆位配置的后验权重；
- `AlignmentResult.joint_prediction(query_locations)` 或 `aligned_joint_prediction(result, locations)`：多个地图查询点的混合均值与联合协方差。

混合协方差同时包含固定摆位下的 GP 后验协方差，以及不同摆位条件均值之间的离散不确定性（全协方差定律），因此查询点之间的相关性不会丢失。

支持两种 GP 后端：

1. 直接传入现有 `Kernel`：每个联合摆位配置用 `fit`/`log_likelihood` 精确拟合，适合小规模密集实验。
2. 传入 `FiniteGP`（显式特征 `phi(x)` 与权重先验精度）：站内通过 `build_station_packets` 生成 `StationPacket`。每个候选只交换特征向量和三个可加充分统计量（精度权重、加权值和、加权平方和）及噪声对数行列式；原始读数不离开站点。交换规模为 `O(Σ_s K_s m)` 个特征标量，其中 `m` 是特征维数、`K_s` 是该站候选摆位数；`ExchangeReport` 会给出实际标量计数。协调端可直接调用 `align_packets(packets, gp, queries)`。

`finite_gp_from_kernel(kernel, anchors)` 可用核在锚点上的交叉协方差特征构造有限秩 GP；`LinearFeatures` 提供线性空间特征。

可运行完整示例：

```sh
python3 -B example.py station_alignment
python3 -B alignment_example.py
python3 -B -m unittest discover -s tests -v
```

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
