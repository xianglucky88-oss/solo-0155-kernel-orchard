# Kernel Orchard · 项目规格

试验操作者用带观测噪声的多维实验数据拟合高斯过程。计算候选点置信区间和协方差，在总成本与最小距离约束下逐个提案或组合提案，并在收到测量后更新后验。

## API 与数据

使用小型密集协方差矩阵和直接 Cholesky 分解。精度以双精度浮点语义为准。候选批次使用贪心选择，适合小型实验。

公开入口为 `Acquisition`、`calibrate`、`Campaign`、`Candidate`、`confidence_interval`、`Dataset`、`fit`、`joint_prediction`、`Kernel`、`log_likelihood`、`leave_one_out`、`Observation`、`predict`、`select_batch`、`contrast`。

双精度联邦建模的公开入口为 `FiniteKernel`、`MultiFidelityKernel`、`MultiFidelityObservation`、`MultiFidelityDataset`、`Station`、`StationSummary`、`Aggregate`、`local_statistics`、`aggregate`、`pooled_summary`、`federated_calibrate`、`calibrate_multifidelity`、`FederatedCalibration`、`fit_multifidelity`、`MultiFidelityFit`、`fine_predict`、`coarse_predict`、`fine_joint`、`COARSE`、`FINE`。

## 生产工作流

### 单点后验

可通过 `python3 -B example.py one_point` 执行。后验均值与带噪观测的解析参考一致。
边界与不变量。非法核与数据尺寸应拒绝。观测噪声和潜函数方差含义不同。

### 重复点与异方差

可通过 `python3 -B example.py duplicate_noise` 执行。同一位置的有噪重复观测可分解并预测。
边界与不变量。非法噪声或分解失败应报告。高噪声重复测量对后验影响较弱。

### 各向异性空间核

可通过 `python3 -B example.py multidimension` 执行。各维尺度使不同方向产生不同影响。
边界与不变量。查询维数不一致时拒绝。距离度量与逐轴尺度同时决定相关性。

### 联合后验协方差

可通过 `python3 -B example.py joint` 执行。联合协方差对角等于单点方差。
边界与不变量。相关查询不可独立估计组合不确定性。组合风险由协方差非对角项决定。

### 核参数校准

可通过 `python3 -B example.py calibration` 执行。按候选边际似然排序并交付最佳可用模型。
边界与不变量。不适定候选需要可定位。高似然与超额稳定扰动可能冲突。

### 留一诊断

可通过 `python3 -B example.py leave_out` 执行。留一均值与直接去掉对应观测重训一致。
边界与不变量。过小数据集不能执行留一评价。观测尺度和噪声影响标准化残差。

### 预测区间与对比

可通过 `python3 -B example.py interval` 执行。预测区间随方差变化且能比较不同查询。
边界与不变量。固定均值不能替代不确定性对比。区间可能重叠而差值可判断。

### 成本与候选间距

可通过 `python3 -B example.py proposed_batch` 执行。批量提案不超预算且排除过近点。
边界与不变量。只看单点评分可能重复覆盖同一空间。有成本与最小间距时局部最优可损害整批收益。

### 采集函数对照

可通过 `python3 -B example.py acquisition_modes` 执行。不同采集规则能让探索和改进选择不同点。
边界与不变量。非法配置与不可行候选需区分。期望改进评分随当前基准和方差变化。

### 提案状态与测量回填

可通过 `python3 -B example.py campaign_receipt` 执行。回填改变后验且取消提案不能再回填。
边界与不变量。无效回填不得影响当前拟合。提案身份和提交时模型版本共同约束更新。

### 粗测/精测联合建模

可通过 `python3 -B example.py multifidelity_joint` 执行。精测潜响应 `f = rho*g + delta`，联合协方差对角等于单点方差。
边界与不变量。测量噪声方差必须为正。精测同时借用共享粗测趋势与独立空间偏差。

### 分站联邦校准

可通过 `python3 -B example.py federated_stations` 执行。读数与噪声方差留在各站，重分站仍得到同一集中校准。
边界与不变量。空站与秩不匹配的汇总应拒绝。特征规模固定时跨站交换量不随读数条数增长。

### 双精度候选核排名

可通过 `python3 -B example.py multifidelity_ranking` 执行。候选以全部读数的联合边际似然排名。
边界与不变量。不适定候选记为不可用并可定位；全部失败时拒绝。获选模型交付精测均值与跨位置协方差。

## 源码职责

- `kernelorchard/__init__.py`。公开 API 导出。
- `kernelorchard/acquisition.py`。实现 Acquisition。
- `kernelorchard/calibration.py`。实现 Calibration、calibrate。
- `kernelorchard/campaign.py`。实现 Campaign。
- `kernelorchard/candidate.py`。实现 Candidate。
- `kernelorchard/cholesky.py`。实现 NotPositiveDefinite、cholesky。
- `kernelorchard/conditioning.py`。实现 condition。
- `kernelorchard/confidence.py`。实现 confidence_interval。
- `kernelorchard/covariance.py`。实现 training_covariance、cross_covariance。
- `kernelorchard/dataset.py`。实现 Dataset。
- `kernelorchard/distance_rule.py`。实现 validate_distance、separated。
- `kernelorchard/finite_basis.py`。实现 FiniteKernel（固定锚点 Nyström 有限维特征映射）。
- `kernelorchard/mf_calibration.py`。实现 FederatedCalibration、federated_calibrate、calibrate_multifidelity。
- `kernelorchard/mf_dataset.py`。实现 MultiFidelityDataset。
- `kernelorchard/mf_kernels.py`。实现 MultiFidelityKernel（f = rho*g + delta 的有限维双精度核）。
- `kernelorchard/mf_likelihood.py`。实现 WeightPosterior、marginal_likelihood、weight_posterior（Woodbury）。
- `kernelorchard/mf_local.py`。实现 StationSummary、local_statistics（固定秩本地充分统计量）。
- `kernelorchard/mf_matrices.py`。实现 design_matrix、noise_diagonal、values、counts。
- `kernelorchard/mf_observation.py`。实现 COARSE、FINE、MultiFidelityObservation。
- `kernelorchard/mf_predict.py`。实现 MultiFidelityFit、fit_multifidelity、fine_predict、coarse_predict、fine_joint。
- `kernelorchard/mf_station.py`。实现 Station、Aggregate、aggregate、pooled_summary。
- `kernelorchard/eligibility.py`。实现 checked_pool、eligible。
- `kernelorchard/fit.py`。实现 Posterior、fit。
- `kernelorchard/gaussian.py`。实现 normal_cdf、normal_pdf。
- `kernelorchard/influence.py`。实现 precision_diagonal。
- `kernelorchard/jitter.py`。实现 stabilized_factor。
- `kernelorchard/joint.py`。实现 joint_prediction。
- `kernelorchard/kernels.py`。实现 Kernel。
- `kernelorchard/likelihood.py`。实现 log_likelihood。
- `kernelorchard/loo.py`。实现 leave_one_out。
- `kernelorchard/observation.py`。实现 Observation。
- `kernelorchard/point.py`。实现 point、scaled_distance。
- `kernelorchard/prediction.py`。实现 Prediction、predict。
- `kernelorchard/projection.py`。实现 projection。
- `kernelorchard/proposals.py`。实现 Proposal。
- `kernelorchard/ranking.py`。实现 Score、rank。
- `kernelorchard/receipts.py`。实现 checked_measurements。
- `kernelorchard/scaling.py`。实现 Scaling。
- `kernelorchard/selection.py`。实现 select_batch。
- `kernelorchard/sensitivity.py`。实现 Contrast、contrast。
- `kernelorchard/triangular.py`。实现 lower_solve、transpose_solve。
- `kernelorchard/variance.py`。实现 variance_of。

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。
