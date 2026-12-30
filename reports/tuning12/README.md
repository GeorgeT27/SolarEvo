# 深度学习调参与光伏预测候选库 · 2026-12-29

**从原有 83 篇中选出 12 篇。** 深度学习调参与架构搜索 6 篇，时序 3 篇，光伏 3 篇。此次交付为独立的 `v0.2.0-tuning12-rc1`，可做离线检索和模拟接入。12 篇人工复核状态均为 `pending`。

[离线重建](#使用与复现) · [83 篇筛选明细](screening.csv) · [逐篇证据与试验建议](REVIEW.md) · [重建结果](summary.json)

## 筛选依据

1. 从[原有清单](../arxiv-20261228/new.jsonl)按原顺序出发，原检索方向分别有调参 30、时序 27、光伏 26 篇。按 arXiv DOI 逐条查询 OpenAlex，另对其中 17 条按出版 DOI 交叉核对。共得到 83 个不同 Work ID，未把同一工作不同版本的次数相加。[引用快照](impact.jsonl)保存了匹配题名、作者、DOI、统计日期和取数时间。全部记录的 `is_retracted` 均为假，这个字段不能证明实验质量。
2. **本批的高引用标准**为被引次数位于原检索方向候选的前 1/3，即调参前 10、时序前 9、光伏前 8。27 篇进入复筛。此口径受候选集合和论文年份影响。入选论文中 9 篇的 OpenAlex 归一化引用百分位达到 90，AUTOMATA 为 88.87，两篇工作坊论文缺失该项。12 篇引用中位数为 152，范围为 40 至 357。时间较短的论文会在绝对引用量筛选中吃亏，本批落选不表示质量不合格。
3. 优先选择能定位出版记录、有具体方法、对照或失效条件的工作。10 篇有期刊或会议论文集记录，另 2 篇为 ICML AutoML 工作坊稿，后者按 arXiv 记录计数。表中出处链接和 OpenAlex 统计记录分列。初筛第 54 行的通用模型概览有 743 次引用，缺乏本批需要的调参协议。第 57 行的[原文第 6 页](https://arxiv.org/pdf/1905.06159v1#page=6)正文与表 2 的最优归属存在冲突，未采用。第 64 行只采用正交试验设计原理，表格和步骤中的参数顺序冲突已写入限制。

| 方向 | 工作与迁移主题 | 出处 | OpenAlex 被引 | 组内排名 | 归一化百分位 |
|---|---|---|---:|---:|---:|
| 调参 | [短程晋级与联合调参](https://arxiv.org/abs/1807.06906v1) | [ICML AutoML Workshop 2018](https://ml.informatik.uni-freiburg.de/wp-content/uploads/papers/18-AUTOML-EfficientNAS.pdf) | [237](https://openalex.org/W2883188678) | 2/30 | 缺失 |
| 调参 | [精度与资源的多目标调参](https://arxiv.org/abs/2105.01015v1) | [ICML AutoML Workshop 2021](https://lmb.informatik.uni-freiburg.de/Publications/2021/Sch21/) | [51](https://openalex.org/W3157123286) | 8/30 | 缺失 |
| 调参 | [正交表筛选超参数](https://arxiv.org/abs/1907.13359v2) | [ICONIP 2019](https://doi.org/10.1007/978-3-030-36808-1_31) | [116](https://openalex.org/W2996585552) | 5/30 | 94.33 |
| 调参 | [搜索轨迹和参数交互](https://arxiv.org/abs/2009.02078v2) | [IEEE TVCG 2021（在线 2020）](https://doi.org/10.1109/tvcg.2020.3030380) | [43](https://openalex.org/W3083082685) | 9/30 | 92.81 |
| 调参 | [子集筛选与全量确认](https://arxiv.org/abs/2203.08212v1) | [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b8ab7288e7d5aefc695175f22bbddead-Abstract-Conference.html) | [40](https://openalex.org/W7133196412) | 10/30 | 88.87 |
| 调参 | [结构搜索与代理模型](https://arxiv.org/abs/1805.07440v5) | [AAAI 2020](https://doi.org/10.1609/aaai.v34i06.6554) | [163](https://openalex.org/W2997699039) | 3/30 | 96.77 |
| 时序 | [预算内的模型组合](https://arxiv.org/abs/2308.05566v1) | [AutoML 2023 · PMLR 224](https://proceedings.mlr.press/v224/shchur23a.html) | [145](https://openalex.org/W4385775067) | 4/27 | 99.30 |
| 时序 | [按历史形态调整组合权重](https://arxiv.org/abs/1904.08064v3) | [Expert Systems with Applications 2020](https://doi.org/10.1016/j.eswa.2020.113680) | [118](https://openalex.org/W3037110414) | 5/27 | 98.35 |
| 时序 | [长时效预测策略](https://arxiv.org/abs/2310.20218v1) | [Artificial Intelligence Review 2025](https://doi.org/10.1007/s10462-024-11044-2) | [342](https://openalex.org/W4406080987) | 1/27 | 100.00 |
| 光伏 | [小时趋势与短时波动融合](https://arxiv.org/abs/2111.08809v2) | [IEEE Transactions on Smart Grid 2023](https://doi.org/10.1109/tsg.2023.3236992) | [236](https://openalex.org/W4316661065) | 2/26 | 99.45 |
| 光伏 | [邻站图与晴空特征](https://arxiv.org/abs/2107.13875v2) | [IEEE Transactions on Sustainable Energy 2022（在线 2021）](https://doi.org/10.1109/tste.2021.3125200) | [357](https://openalex.org/W3183572711) | 1/26 | 98.45 |
| 光伏 | [晴阴分组与爬坡诊断](https://arxiv.org/abs/2207.00913v1) | [Solar Energy 2023](https://doi.org/10.1016/j.solener.2023.03.043) | [159](https://openalex.org/W4361297243) | 3/26 | 98.71 |

## 从原文到知识条目

原始 PDF 不随仓库或 ZIP 分发。回放全文解析时，使用带版本号的 arXiv PDF，按[原文锁定清单](../../data/tuning12/pdf-lock.json)核对 SHA-256 后执行 `collect → parse → enrich`。

[解析统计](extraction.json)显示 4 篇没有抽出方法段，5 篇没有抽出实验段，二者有重叠。部分 PDF 的字体和图形对象也产生了解码警告。逐篇按全文、表格和图注整理 [12 份编写记录](../../data/tuning12/curation.json)，覆盖草稿的正文、标签和建议，按 [Paper](../../data/tuning12/papers/papers.jsonl) 写入。保留同批可核实的两条引用，分别为光伏 TCN 指向多站图网络、多目标联合调参指向 Zela 等的工作坊论文。8 篇无库内连边。库内引用与外部被引次数分开统计。

`review --prepare-approvals`、`check-metadata`、建库、用例检查、候选打包、ZIP 校验、模拟接入和从包重建均已执行。新库有 12 条主记录、12 个 FTS 索引和 12 条预写摘要，0 条悬空引用。提示长度估算 98–131 token。未加入外部代码、向量或原始轨迹。第二次建库 12 条均未变化，单独从冻结语料重建得到相同 ZIP。

## 检索结果与边界

| 检查 | 首位命中 | 前二命中 | 口径 |
|---|---:|---:|---|
| [独立 12 篇库](verification.json) | 7/7 | 7/7 | 模型先按题名和摘要标出 7 类有相关依据的症状，未读取候选排名。非真人盲评 |
| 去掉症状及区域标签 | 4/7 | 6/7 | `regime_conflict` 无命中，排序依赖标签 |
| [调参主题词组](queries.json) | 6/6 | 6/6 | 直接调用 `PaperKB.search`，测试固定的中英文方法词组，未测试自然语言理解 |
| [临时合并旧 10 篇，固定原答案](combined-original_answers.json) | 9/11 | 11/11 | 与原库首位 11/11 相比，第二天退化和过拟合两类首位变为新论文 |
| [临时合并，允许新旧答案](combined-verification.json) | 11/11 | 11/11 | [合并用例](combined-cases.json) 额外认可新库中预先选出的相关论文 |

独立库未对 `mean_bias`、`steady_sky_level`、`peak_bias`、`daily_residual` 预设正确答案。它们不进入 7 类命中率的分母。[首轮](queries-before.json)的“选择偏差”触发了无关的均值误差提示。将表述改为晋级样本不代表全体配置后，[复测](queries.json)该项为空，其余三项仍有返回，相关性需另行判断。完整 11 类 `--strict` 回归在临时合并库完成，交付包只有新增的 12 篇。两套历史库均未改动。

SolarEvo 默认按症状检索。固定症状的前二结果中，6 篇调参工作只有正交调参与 HyperTendril 出现。查看另外几种方法请用下面的全文检索命令。[模拟接入](integration.json)验证了提示注入、SFT 导出时移除提示与显式引用过滤。未运行实站 L1、L2 或 L3，不据此认定预测改善。

## 使用与复现

在 SolarEvo-KB 项目根目录运行，先按 [README](../../README.md) 准备环境。首次运行用下列命令生成候选包。`build/tuning12` 必须是全新路径。若已按接入指南构建，可以跳过重建命令。

```bash
source .venv/bin/activate
python scripts/reproduce_tuning12.py --out build/tuning12
PKG=build/tuning12/release/SolarEvo-KB-v0.2.0-tuning12-rc1
python scripts/kb.py verify-package "$PKG" --zip "$PKG.zip"
python scripts/kb.py query --kb "$PKG/kb" --symptom overfitting
python scripts/search_papers.py --kb "$PKG/kb" "梯度匹配" "训练子集"
python scripts/search_papers.py --kb "$PKG/kb" "蒙特卡洛树搜索"
```

上述命令只需冻结的结构化材料。合并旧库的对照结果位于 `build/tuning12/combined/`。如需从原文复核采集、解析与草稿检查，另备版本匹配的 PDF 后执行以下命令。

```bash
RUN="$(mktemp -d)"
python scripts/reproduce_tuning12.py --pdf-dir data/raw/tuning12 --out "$RUN/replay"
```

没有本地 PDF 且网络能直达 arXiv 时，可将 `--pdf-dir data/raw/tuning12` 改为 `--online`。脚本要求全新的输出目录，不会自动把旧的人工决定移植到新记录。

需要更新引用时，按以下命令另存快照。新计数可能改变排序，应重新评审入选范围。

```bash
RUN="$(mktemp -d)"
python scripts/fetch_candidate_impact.py --online \
  --manifest reports/arxiv-20261228/new.jsonl --report reports/arxiv-20261228/report.json \
  --published reports/tuning12/publication-dois.json \
  --out "$RUN/openalex" --snapshot "$RUN/impact.jsonl"
```

**正式发布前**，维护者须按[逐篇复核步骤](../../docs/provenance.md#approval)核对原文、证据、许可与适用条件。审批应在单独的工作副本填写，保留此次候选版本原状。`check-metadata --require-approval` 当前按预期拒绝未签核记录。

Thank you to arXiv for use of its open access interoperability.
