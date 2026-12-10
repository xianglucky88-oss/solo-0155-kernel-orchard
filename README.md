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
| `line_receipt` | 测线回执与加权组合 | 回执作为一笔带噪声线性观测参与整批选核，并输出单点/组合联合后验 |

使用小型密集协方差矩阵和直接 Cholesky 分解。精度以双精度浮点语义为准。候选批次使用贪心选择，适合小型实验。

## 测线回执与加权组合

测线回执是同一潜在场的一个带符号线性泛函：

\[
z_r=\sum_k w_{rk}f(x_{rk})+\varepsilon_r,\qquad \operatorname{Var}(\varepsilon_r)=\sigma_r^2.
\]

每个回执在全批似然中只占一行；不能把它的各个 `(位置, 权重)` 项拆成多笔独立点测。普通 `Observation` 是权重为 `1` 的单项回执。

```python
from kernelorchard import (
    Kernel, Observation, Receipt, SurveyBatch, WeightedCombination,
    calibrate, fit, joint_prediction, predict,
)

point = Observation((0.0,), 2.0, 0.25)
receipt = Receipt(
    locations=((0.0,), (1.0,)),
    weights=(1.0, -1.0),
    value=0.4,
    noise=0.1,
    key="line-1",
)
batch = SurveyBatch(1, [point, receipt])

selection = calibrate(
    batch,
    [Kernel((0.5,)), Kernel((1.0,)), Kernel((2.0,))],
)
model = selection.model

queries = [
    (0.2,),
    WeightedCombination(locations=((0.0,), (1.0,)), weights=(1.0, -1.0)),
]
means, covariance = joint_prediction(model, queries)
point_mean = predict(model, (0.2,))
combination = predict(model, queries[1])
```

`means` 与 `covariance` 是所有新单点和加权组合的联合潜在响应后验；协方差对角等于分别调用 `predict` 得到的方差。`SurveyBatch.from_stations` 只改变输入档案的分组方式，所有记录仍在同一个矩阵和同一次边际似然中集中处理。等价的领域别名包括 `LineReceipt`、`JointDataset`、`calibrate_receipts`、`fit_receipts` 和 `kernelorchard.line_receipt`。

## 模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
