# 12 篇原文复核清单

[返回筛选报告](README.md) · [来源与 PDF 指纹](../../data/tuning12/metadata/sources.jsonl) · [待审记录](../../data/tuning12/metadata/reviews.jsonl)

以下为机器对照指定版本 PDF 后编写的复核材料。页码按 PDF 文件顺序。文中的试验和检查是建议在 SolarEvo 验证的迁移方案。正式审批前，评审人需核实每项证据的出处、原文与出版版差异、适用输入、成本、时间划分及授权，按[复核流程](../../docs/provenance.md#approval)记录结论。请特别留意第 3 篇的数值冲突和第 6 篇的基准查询假设。

### 1. 短程晋级与联合调参

[Towards Automated Deep Learning: Efficient Joint Neural Architecture and Hyperparameter Search](https://arxiv.org/pdf/1807.06906v1#page=4) · [发表记录](https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/18-AUTOML-EfficientNAS.pdf) · [OpenAlex](https://openalex.org/W2883188678) · `arxiv_1807.06906`

PDF pp.4–6 `3.3–4.3，p.6 表1及脚注3，p.10 表3。工作坊论文，适合设计预算校准，不提供电站增益证据。

CIFAR-10 上相邻档次的秩相关为 0.87、0.88、0.86，但 400 秒与 3 小时之间只有 0.05。训练时长对应特定硬件，不能作为光伏任务默认阈值。

- 机制｜BOHB 联合搜索结构和训练参数。短期训练表现最好的配置在充分训练后可能落后。
- 试验｜固定候选与种子，在允许的预算内比较短、长训练的验证排名，随机保留一部分早期落后者。
- 检查｜报告秩相关和总耗时。若排序不稳，降低提前淘汰比例，正式评测预算保持不变。

### 2. 精度与资源的多目标调参

[Bag of Baselines for Multi-objective Joint Neural Architecture Search and Hyperparameter Optimization](https://arxiv.org/pdf/2105.01015v1#page=4) · [发表记录](https://lmb.informatik.uni-freiburg.de/Publications/2021/Sch21/) · [OpenAlex](https://openalex.org/W3157123286) · `arxiv_2105.01015`

PDF pp.4–9 `3，p.10 表2，pp.12–13 图2–3、表3。工作坊版本和 arXiv 署名次序不同，按 arXiv v1 核对表格。

Flowers 和 Fashion-MNIST 上各运行 10 次。表3中两者的最高平均超体积分属 BULK & CUT 和 MS-EHVI。参考点和目标单位会影响超体积，不跨任务比较原始值。

- 机制｜联合选择结构和超参数时，同时保留误差与计算成本互不占优的候选。
- 试验｜固定搜索时长，对照随机搜索。按验证误差和实测推理延迟画出候选前沿。
- 检查｜先筛掉违反硬约束的配置。统一硬件、参考点和验证时段，保留原定评分口径。

### 3. 正交表筛选超参数

[Deep Neural Network Hyperparameter Optimization with Orthogonal Array Tuning](https://arxiv.org/pdf/1907.13359v2#page=8) · [发表记录](https://doi.org/10.1007/978-3-030-36808-1_31) · [OpenAlex](https://openalex.org/W2996585552) · `arxiv_1907.13359`

PDF pp.8–11 表2–5，尤其 p.10 表4与 Step 5。仅采用可核验的正交设计原理，参数数值冲突须人工复核。

EEG 的 RNN 实验列出 9 组正交试验与 81 组网格。表外重组另有确认运行。第10页表4与步骤5的学习率和正则系数互换，且数据划分描述不足，不沿用其最优数值或加速比。

- 机制｜四个三水平因素可用九组正交试验初筛主效应，最优水平的重组仍需另测。
- 试验｜在允许的范围内选学习率、权重衰减、宽度和丢弃率，以同次数随机搜索为对照。
- 检查｜另计重组确认成本。用时间验证集选参，核查交互，不照搬论文中有冲突的取值。

### 4. 搜索轨迹和参数交互

[HyperTendril: Visual Analytics for User-Driven Hyperparameter Optimization of Deep Neural Networks](https://arxiv.org/pdf/2009.02078v2#page=7) · [发表记录](https://doi.org/10.1109/tvcg.2020.3030380) · [OpenAlex](https://openalex.org/W3083082685) · `arxiv_2009.02078`

PDF pp.7–9 ``7–9、图7–8，用户日志和个案。只借鉴交互诊断及失效条件。

LSTM 情感分类案例在先期贝叶斯搜索后收缩参数范围，报告的最佳成绩由 89.90% 变为 90.38%。案例并非等预算因果比较。动态继承配置会削弱静态重要度解释。

- 机制｜超参数单独看似不重要，和另一参数共同调整时可能改变验证误差。
- 试验｜在历史训练配置中比较学习率与权重衰减的交互，等预算对照原范围和缩小后的搜索范围。
- 检查｜按训练阶段和种子分组，排除测试数据。动态换参的轨迹不能当成固定配置。

### 5. 子集筛选与全量确认

[AUTOMATA: Gradient Based Data Subset Selection for Compute-Efficient Hyper-parameter Tuning](https://arxiv.org/pdf/2203.08212v1#page=4) · [发表记录](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b8ab7288e7d5aefc695175f22bbddead-Abstract-Conference.html) · [OpenAlex](https://openalex.org/W7133196412) · `arxiv_2203.08212`

PDF pp.4–5 `2.3–2.4，pp.6–8 图3、`3.3，p.13 算法1–3。以 v1 为证据，正式会议另有收录。

论文测试文本、图像和表格任务。CIFAR-10 的随机搜索加 Hyperband 在部分子集上减少了耗时，同时损失少量准确率。没有验证带时间依赖的光伏滚动窗口。

- 机制｜选取可近似全训练集梯度的带权子集，可降低超参数初筛的单次成本。
- 试验｜仅在离线预研中比较梯度子集、随机子集和完整训练，优胜配置再走完整评测。
- 检查｜按时间块隔离窗口，检查爬坡与少见天气覆盖。累计子集选择成本，不能替代正式评测。

### 6. 结构搜索与代理模型

[Neural Architecture Search using Deep Neural Networks and Monte Carlo Tree Search](https://arxiv.org/pdf/1805.07440v5#page=3) · [发表记录](https://doi.org/10.1609/aaai.v34i06.6554) · [OpenAlex](https://openalex.org/W2997699039) · `arxiv_1805.07440`

PDF pp.3–5 ``3.1–3.5，p.6 `4.1 图7。该基准能查到预存结果，迁移时只能用训练与验证证据。

限制为至多六节点的 NASBench-101 子空间包含 64,521 个有效网络。作者重复搜索 200 次，以找到已知最优的效率比较随机搜索和正则化进化。查表次数不能换算成实站训练速度。

- 机制｜树搜索用少量真实测量校正代理模型，减少对低潜力结构的重复探索。
- 试验｜只在许可的结构空间试验，按相同真实训练次数与随机变异对照。
- 检查｜记录代理训练和初始化成本。禁止从测试榜学习候选价值，最终配置独立复测。

### 7. 预算内的模型组合

[AutoGluon-TimeSeries: AutoML for Probabilistic Time Series Forecasting](https://arxiv.org/pdf/2308.05566v1#page=2) · [发表记录](https://proceedings.mlr.press/v224/shchur23a.html) · [OpenAlex](https://openalex.org/W4385775067) · `arxiv_2308.05566`

PDF pp.2–5 `3，pp.6–7 表3–4，p.9 `5.4 表5。以时间验证和集成消融为依据。

29 组基准，4 小时预算下，按 MASE 和加权分位数损失各有 19 组第一。消融中按 MASE 选择单模型仅有 7 组第一。多数预设不做大规模超参搜索，不能据此推断增加试验次数总会受益。

- 机制｜不同预测器误差可互补，时间验证上的折外预测能用来确定非负组合权重。
- 试验｜冻结已有提示和主干，用滚动验证集估计权重，与直接提示、最佳单模型和均权比较。
- 检查｜训练和验证窗口不能跨越预测起点。计入全部模型成本，分预报时效报告误差。

### 8. 按历史形态调整组合权重

[Forecasting with time series imaging](https://arxiv.org/pdf/1904.08064v3#page=11) · [发表记录](https://doi.org/10.1016/j.eswa.2020.113680) · [OpenAlex](https://openalex.org/W3037110414) · `arxiv_1904.08064`

PDF pp.11–14 图5–6，p.16 总结，pp.17–20 表3–6。迁移重点是分时留出和条件组合。

在 M4 上以 OWA 对照，作者报告该方案综合第六。另在 Tourism 数据上检验。短历史可能不足以刻画重复结构，不能将结果直接外推到光伏场站。

- 机制｜历史形态可以作为分配不同预测器权重的条件。
- 试验｜用发报前的历史曲线特征调整提示与主干的权重，比较固定权重和均权。
- 检查｜权重模型只读时间留出的误差。分历史长度与天气检查，防止把待预测时段编码进特征。

### 9. 长时效预测策略

[A Systematic Review for Transformer-based Long-term Series Forecasting](https://arxiv.org/pdf/2310.20218v1#page=13) · [发表记录](https://doi.org/10.1007/s10462-024-11044-2) · [OpenAlex](https://openalex.org/W4406080987) · `arxiv_2310.20218`

PDF p.13 `4 表2，pp.21–22 `6.1–6.2。综述证据，无新增光伏对照。

文中表2汇总电力数据上的不同预测长度结果。各研究的训练与调参条件未必完全一致，因此只作为设计对照的依据。预印本和期刊年份分别记录。

- 机制｜跨日递推会传递上一步误差，直接多步输出可分别拟合不同预测时效。
- 试验｜保持输入和容量接近，比较直接输出与递推基线，分开统计第一天和第二天误差。
- 检查｜核对时间编码、日界线和未来输入是否可得。已有直接输出时先做编码消融。

### 10. 小时趋势与短时波动融合

[A TCN-based Hybrid Forecasting Framework for Hours-ahead Utility-scale PV Forecasting](https://arxiv.org/pdf/2111.08809v2#page=6) · [发表记录](https://doi.org/10.1109/tsg.2023.3236992) · [OpenAlex](https://openalex.org/W4316661065) · `arxiv_2111.08809`

PDF p.6 `II.D，p.8 表VII–VIII。收益强烈依赖时效，须确认具备相应观测，不能外推到两天。

北卡 95 站，调和模块用 5–9 月训练，10 月测试。表 VIII 的平均 RMSE 从 45.00 降至 33.22，但 5 分钟从 27.60 升至 28.30，30 分钟从 30.55 升至 30.68。

- 机制｜小时气象趋势与高频功率波动各有优势，统一融合可能损害最短时效。
- 试验｜分别屏蔽趋势和波动输入，对照固定融合与分时效权重，查看爬坡时刻和幅度。
- 检查｜仅用发报前已到达的历史功率与当时版本的天气预报。缺邻站时不假设能获得空间增益。

### 11. 邻站图与晴空特征

[Spatio-temporal graph neural networks for multi-site PV power forecasting](https://arxiv.org/pdf/2107.13875v2#page=4) · [发表记录](https://doi.org/10.1109/tste.2021.3125200) · [OpenAlex](https://openalex.org/W3183572711) · `arxiv_2107.13875`

PDF pp.4–5 `III.A 图1，pp.6–9 `IV 表I、图6。区分真实站与另设的模拟站。

瑞士 304 个真实站点的 6 小时 NRMSE 为 GCLSTM 15.53%、STAR 17.33%。两处单站案例中含天气预报的基线在 5–6 小时更有优势，效果不能无条件外推。

- 机制｜邻站功率变化可帮助识别传播中的云层，确定性晴空特征提供功率水平参照。
- 试验｜有同步多站历史时比较本地模型、地理邻站和随机邻站。单站只做晴空特征消融。
- 检查｜按数据到达时间截断，逐站检查延迟与预报时效。禁止用未来邻站实测值。

### 12. 晴阴分组与爬坡诊断

[SKIPP'D: a SKy Images and Photovoltaic Power Generation Dataset for Short-term Solar Forecasting](https://arxiv.org/pdf/2207.00913v1#page=6) · [发表记录](https://doi.org/10.1016/j.solener.2023.03.043) · [OpenAlex](https://openalex.org/W4361297243) · `arxiv_2207.00913`

PDF pp.6–9 ``3–5，p.9 表5.1及讨论。明确区分当前时刻估计与未来十五分钟预测。

斯坦福单站手选 10 个晴天和 10 个多云日。相对持续性基线的技巧评分总体 16.44%，多云 17.03%，晴天 −45.80%。样本有限，无天空相机时只迁移评估方法。

- 机制｜总体误差改善可能掩盖晴天退化，也可能遗漏多云日的峰谷幅度和相位误差。
- 试验｜在相同时效与持续性基线对照，分别报告晴阴误差、峰值偏差与爬坡滞后。
- 检查｜分组不作为未来已知输入。晴天基线误差很小时并列绝对误差，缺天图时仅借鉴诊断。
