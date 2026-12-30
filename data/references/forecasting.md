# 时序预测方法的原文依据

[forecasting.jsonl](../papers/forecasting.jsonl) 收录 9 篇论文，年份取 arXiv 首次提交年份。英文摘要和方法是对原文的概括。中文“试验”和“检查”提出面向光伏预测的待验证假设，症状与模型区域由编库时标注。原论文实验不能证明这些修改能改善 M6。

下列 28 条引用均从引文所在论文指向被引论文。只保留这组文献中核实过的关系。页码按所链接 PDF 的文件页顺序计，编号按所链接版本计。

## TimeXer · `timexer`

[TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2402.19072)（2024）

[NeurIPS 正文第 3 节、式 4–6](https://papers.nips.cc/paper_files/paper/2024/file/0113ef4642264adc2e6924a3cbbdf532-Paper-Conference.pdf#page=4) 说明目标片段、全局向量和外生变量之间的信息交换。表 2–3 评估电价与多变量预测，表 4 比较不同融合方式。

该会议版参考文献中的 [20]、[23]、[28]、[36]、[37]、[41]、[44]、[45] 分别对应 `tft`、`itransformer`、`patchtst`、`timesnet`、`autoformer`、`dlinear`、`informer`、`fedformer`。

## Temporal Fusion Transformer · `tft`

[Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363)（2019）

[第 4.1–4.5 节](https://arxiv.org/pdf/1912.09363#page=7) 说明门控、逐时变量选择、静态上下文和时序处理。[第 6.6 节和第 7.1 节](https://arxiv.org/pdf/1912.09363#page=16) 对比组件消融并分析变量重要性。用两个气象预报通道作门控是简化验证，仅沿用变量选择思路。

## TimesNet · `timesnet`

[TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186)（2022）

[第 3 节、式 5 附近](https://arxiv.org/pdf/2210.02186#page=3) 给出傅里叶选周期、二维重排与多分支卷积，随后按振幅聚合。[第 4.2 节表 2–3](https://arxiv.org/pdf/2210.02186#page=7) 评估长、短期预测。固定日周期只用于检验二维重排的作用。

[参考文献第 12 页](https://arxiv.org/pdf/2210.02186#page=12) 中 Wu 等的 Autoformer、Zeng 等的线性预测论文、Haoyi Zhou 等的 Informer、Tian Zhou 等的 FEDformer 对应 `autoformer`、`dlinear`、`informer`、`fedformer`。

## DLinear · `dlinear`

[Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504)（2022）

[第 4 页 DLinear 段](https://arxiv.org/pdf/2205.13504#page=4) 说明滑动平均分解、双路线性映射和求和。[第 5 页](https://arxiv.org/pdf/2205.13504#page=5) 对比回看窗口长度，[第 9 页](https://arxiv.org/pdf/2205.13504#page=9) 给出数据集和实现细节。

[参考文献第 14–15 页](https://arxiv.org/pdf/2205.13504#page=14) 中 [28]、[30]、[31] 分别对应 `autoformer`、`informer`、`fedformer`。

## Autoformer · `autoformer`

[Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008)（2021）

[NeurIPS 正文第 3.1–3.2 节、图 2](https://papers.neurips.cc/paper/2021/file/bcc0d400288793e8bdcd7c19a8ac0c2b-Paper.pdf#page=3) 说明逐层分解、估计时延与聚合历史片段。表 2–3 给出单变量预测和分解消融。会议版参考文献 [41] 对应 `informer`。

## iTransformer · `itransformer`

[iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625)（2023）

[第 3.1–3.2 节](https://arxiv.org/pdf/2310.06625#page=4) 说明整段历史按变量编码、跨变量注意力与逐变量前馈层。[图 5–6](https://arxiv.org/pdf/2310.06625#page=7) 分别考察未见变量和历史窗口长度。

[参考文献第 11–12 页](https://arxiv.org/pdf/2310.06625#page=11) 列有 Informer、Nie 等的分片模型、Wu 等的 Autoformer 和 TimesNet、Zeng 等的线性预测论文以及 FEDformer，对应 `informer`、`patchtst`、`autoformer`、`timesnet`、`dlinear`、`fedformer`。

## PatchTST · `patchtst`

[A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730)（2022）

[第 3 节](https://arxiv.org/pdf/2211.14730#page=3) 说明分片和通道独立的共享编码器。[第 4.3 节表 7](https://arxiv.org/pdf/2211.14730#page=9) 单独考察两项设计。[附录 A.1.4](https://arxiv.org/pdf/2211.14730#page=14) 记载小数据集使用更少参数以控制过拟合。这里用共享投影作容量对照，需同时检查信息损失。

[参考文献第 12 页](https://arxiv.org/pdf/2211.14730#page=12) 中 Wu 等、Zeng 等、Haoyi Zhou 等、Tian Zhou 等的四条文献分别对应 `autoformer`、`dlinear`、`informer`、`fedformer`。

## FEDformer · `fedformer`

[FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting](https://arxiv.org/abs/2201.12740)（2022）

[第 3.2–3.3 节](https://arxiv.org/pdf/2201.12740#page=4) 介绍傅里叶与小波分支，表 2 给出多变量预测结果。[第 4.3 节](https://arxiv.org/pdf/2201.12740#page=8) 比较随机选频和固定低频。固定日频与二次谐波是针对光伏残差提出的对照设计。

[参考文献第 11 页](https://arxiv.org/pdf/2201.12740#page=11) 中 Wu 等的 Autoformer、Zhou 等的 Informer 对应 `autoformer`、`informer`。

## Informer · `informer`

[Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436)（2020）

[第 4 页解码器与生成式推理段落](https://arxiv.org/pdf/2012.07436#page=4) 描述已知历史片段、带时间信息的未来占位输入及单次前向预测。[表 6](https://arxiv.org/pdf/2012.07436#page=8) 比较解码方式。将时间信息简化为预测日序号，可以在不增加输入字段的前提下测试两天共享特征的局限。
