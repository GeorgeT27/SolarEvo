# 光伏校准、组合预测与训练方法

下列英文概括和中文机制依据所列的原始来源。年份以 arXiv 首发年或会议、期刊年份为准。试验建议单独撰写，均待项目验证。

- `pv_post` [Post-processing of ensemble photovoltaic power forecasts with distributional and quantile regression methods](https://arxiv.org/abs/2508.15508)（2025）摘要，匈牙利七站及后处理对照。
- `solar_emos` [Post-processing numerical weather prediction ensembles for probabilistic solar irradiance forecasting](https://arxiv.org/abs/2101.06717)（2021）摘要，分布形式、两组案例和时效范围。
- `quantile_super` [Quantile Super Learning for independent and online settings with application to solar power forecasting](https://arxiv.org/abs/2310.19343)（2023）摘要，交叉验证风险和在线辐照度应用。
- `pv_combo` [Multi-Resolution, Multi-Horizon Distributed Solar PV Power Forecasting with Forecast Combinations](https://arxiv.org/abs/2206.10795)（2022）摘要，组合权重、时间分辨率和住宅光伏数据。
- `autopv` [AutoPV: Automated photovoltaic forecasts with limited information using an ensemble of pre-trained models](https://arxiv.org/abs/2212.06797)（2022）摘要，装机差异、冷启动与等权初始化。
- `solar_ramps` [Characterization and forecasting of national-scale solar power ramp events](https://arxiv.org/abs/2603.26596)（2026）摘要，事件统计与气象解释。差分损失仅是迁移设想。
- `revin` [Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift](https://openreview.net/pdf?id=cGDAkQo1C0p)（2022）ICLR 2022 原文摘要及方法，仿射变换与可逆处理。
- `nonstationary` [Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting](https://arxiv.org/abs/2205.14415)（2022）摘要，平稳化和恢复非平稳信息的两模块。
- `dropout` [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://www.jmlr.org/papers/v15/srivastava14a.html)（2014）JMLR 2014 摘要，训练和推理的差别。
- `sparse_moe` [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)（2017）摘要，稀疏门控。光伏软门控是缩小规模的验证方案。
- `dilate` [Shape and Time Distortion Loss for Training Deep Time Series Forecasting Models](https://arxiv.org/abs/1909.09020)（2019）摘要，两种误差项与动态时间规整。
- `fredf` [FreDF: Learning to Forecast in the Frequency Domain](https://arxiv.org/abs/2402.02399)（2024）摘要及方法，直接多步预测与频域学习。
- `fforma` [FFORMA: Feature-based forecast model averaging](https://www.sciencedirect.com/science/article/pii/S0169207019300895)（2020）期刊摘要，按序列特征组合预测。期刊卷期为 2020 年。
- `fraug` [FrAug: Frequency Domain Augmentation for Time Series Forecasting](https://arxiv.org/abs/2302.09292)（2023）摘要，协调样本与标签的时序关系。
- `cora` [CoRA: Covariate-Aware Adaptation of Time Series Foundation Models](https://arxiv.org/abs/2510.12681)（2025）摘要，条件注入及冻结特征。仅访问提示值的残差头是迁移试验。
- `exo_dropout` [Exogenous Dropout: A Simple, Strong Baseline for Corruption-Robust Time Series Forecasting with Covariates](https://arxiv.org/abs/2607.05452)（2026）摘要，整通道遮蔽及三类可靠性测试。

## 选录的引用关系

下列链接定位到引用方的参考文献，页码按 PDF 物理页计，版本变化可能使页码移动。仅记录已核对的库内引用，未连边不表示原文没有其它引用。

- [pv_post，第 29 页](https://arxiv.org/pdf/2508.15508#page=29) 列出 Schulz 等（2021），对应 `solar_emos`。
- [nonstationary，第 11–12 页](https://arxiv.org/pdf/2205.14415#page=11) 的 [17]、[37]、[39]、[40] 对应 `revin`、`autoformer`、`informer`、`fedformer`。
- [fredf，第 11–12 页](https://arxiv.org/pdf/2402.02399#page=11) 列出 `informer`、`itransformer`、`autoformer`、`timesnet`、`dlinear`、`dilate`。
- [quantile_super，第 24 页](https://arxiv.org/pdf/2310.19343#page=24) 列出 Schulz 等（2021），对应 `solar_emos`。
- [fraug，第 8–9 页](https://arxiv.org/pdf/2302.09292#page=8) 列出 `autoformer`、`dlinear`、`informer`、`fedformer`。
- [cora，第 11–12 页](https://arxiv.org/pdf/2510.12681#page=11) 列出 `itransformer`、`patchtst`、`timexer`、`autoformer`、`dlinear`。
- [exo_dropout，第 20–21 页](https://arxiv.org/pdf/2607.05452#page=20) 列出 `tft`、`itransformer`、`patchtst`、`timexer`。
