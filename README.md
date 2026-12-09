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
| `multifidelity_joint` | 粗测/精测联合建模 | 精测均值与跨位置协方差由联合边际模型给出 |
| `federated_stations` | 分站联邦校准 | 重分站得到同一集中结果，交换量不随读数条数增长 |
| `multifidelity_ranking` | 双精度候选核排名 | 按全部读数的联合边际似然选出耦合强度最佳的核 |

使用小型密集协方差矩阵和直接 Cholesky 分解。精度以双精度浮点语义为准。候选批次使用贪心选择，适合小型实验。

## 双精度（粗测/精测）联邦高斯过程

粗测覆盖大片区域、精测只覆盖少数地点。有限维空间核 `FiniteKernel` 用固定锚点的
Nyström 特征映射表示，`MultiFidelityKernel` 令精测潜响应为

```
f(x) = rho * g(x) + delta(x)
```

其中 `g` 是粗测潜过程、`delta` 是与它独立的空间偏差。各笔测量噪声独立、方差已知且为正。

- `Station` 在本地保留读数与噪声方差，只通过 `local_statistics` 交换固定秩充分统计量
  （`ΦᵀR⁻¹Φ`、`ΦᵀR⁻¹y`、二次型、噪声对数行列式、计数）。
- 中心用 Woodbury 恒等式对**全部读数**求联合边际似然并排名候选核，见
  `federated_calibrate` / `calibrate_multifidelity`。
- 获选模型经 `fine_predict` 提供精测预测均值与方差，经 `fine_joint` 提供跨位置协方差。
- 统计量可加，任意重分站聚合同一批读数都得到相同的集中校准结果。
- 特征规模（锚点数）固定时，跨站交换量只取决于特征秩，与读数条数无关。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
