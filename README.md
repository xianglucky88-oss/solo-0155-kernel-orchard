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

使用小型密集协方差矩阵和直接 Cholesky 分解。精度以双精度浮点语义为准。候选批次使用贪心选择，适合小型实验。

## 联邦时序校准（fedorchard）

`fedorchard/` 面向分段保存在不同采集端的一维时间轴监测数据，基于 Matérn 3/2 的精确二维状态空间表示实现联邦校准：端与协调端之间只交换二维向量与 2×2 矩阵边界消息，交换量不随单段笔数增长；全期边际似然排名、后验查询与逐笔留一报告均与集中式密集 GP 数值一致，重新划分时段不改变结果。设计细节见 [FEDORCHARD_DESIGN.md](FEDORCHARD_DESIGN.md)。

```sh
python3 -B tests/test_fedorchard.py
python3 -B example_fedorchard.py
```

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
