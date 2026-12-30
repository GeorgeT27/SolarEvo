# SolarEvo-KB

SolarEvo-KB 把论文中的方法、实验条件和局限整理为可检索的知识条目，按 SolarEvo 的模型诊断症状和可修改区域标注。离线工具调用 `solarevo.paper_rag` 建立 SQLite 全文索引。实验时，PaSa 根据诊断结果检索论文，Agent 读取方法摘要，再提出可验证的模型改动。

[技术方案](docs/SolarEvo-KB-技术方案.md) · [知识提取与症状映射](docs/architecture.md) · [数据库设计](docs/SolarEvo-Appendix-A-KB-Design.md) · [构建与接入](docs/build-and-integration.md) · [回归与复现](docs/reproduction.md)

## 快速开始

`solarevo-kb` 是独立的源码分支。运行时需要 SolarEvo 的建库器和检索器，集成测试还会用到其测试夹具。首次使用可在空目录中分别取出两份源码。已有 SolarEvo 工作区时，跳过第一条命令，把 `SOLAREVO_ROOT` 指向该工作区即可。

```bash
git clone --single-branch --branch dev https://github.com/GeorgeT27/SolarEvo.git SolarEvo
git clone --single-branch --branch solarevo-kb https://github.com/GeorgeT27/SolarEvo.git SolarEvo-KB
cd SolarEvo-KB
export SOLAREVO_ROOT="$(cd ../SolarEvo && pwd)"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/kb.py doctor
```

使用 Python 3.11 及以上版本，SQLite 需支持 FTS5。本分支已用 SolarEvo [50e98d1](https://github.com/GeorgeT27/SolarEvo/commit/50e98d19792cae287efc25c6c41527ddc3b83537) 验证。

从本地的 10 篇样例建库，按爬坡时序错位症状查询。整个过程不需要 API 密钥、原始论文或电站数据。

```bash
RUN="$(mktemp -d)"
python scripts/kb.py build data/seed10 --out "$RUN/kb"
python scripts/kb.py query --kb "$RUN/kb" --symptom ramp_late
python scripts/kb.py check --kb "$RUN/kb" --papers data/seed10 \
  --cases evaluation/seed10.json --strict --report "$RUN/check.json"
```

预期查询首先返回 `timexer, dilate`。构建命令使用全新的输出目录，避免覆盖已有版本。

## 样例和复现

仓库保留项目编写的结构化论文概括、来源与复核记录、检索用例和回归基线。原始 PDF、批量下载的摘要、生成的 SQLite 数据库、ZIP、向量文件及实验轨迹不随源码发布。

| 样例 | 输入与用途 | 检索评测 |
|---|---|---|
| 调参专题 12 篇 | [编写记录](data/tuning12/curation.json) · [筛选过程](reports/tuning12/README.md) · [原文证据](reports/tuning12/REVIEW.md) | [用例](evaluation/tuning12.json) · [结果](reports/tuning12/verification.json) |
| 首批 10 篇 | [结构化语料](data/seed10/) · [来源及审核记录](data/metadata/) · [原创代码示例](src/solarevo_kb/example_snippets.py) | [用例](evaluation/seed10.json) · [结果](reports/v0.1.0/verification.json) |
| 候选 30 篇 | [语料](data/papers/) · [笔记](data/references/) · [来源记录](data/catalog30-metadata/) | [用例](evaluation/catalog30.json) · [结果](reports/catalog30.json) |

10 篇库是 30 篇候选库的子集，需分别建库。调参专题从 83 篇候选中筛出 12 篇，仍待逐篇人工复核。以下命令从整理好的记录离线重建候选包，检查检索结果、打包完整性和模拟接入。

```bash
python scripts/reproduce_tuning12.py --out build/tuning12
PKG="$PWD/build/tuning12/release/SolarEvo-KB-v0.2.0-tuning12-rc1"
python scripts/kb.py verify-package "$PKG" --zip "$PKG.zip"
python scripts/kb.py query --kb "$PKG/kb" --symptom overfitting
```

完整开发环境和历史回归可按以下方式运行。仅做普通建库时无需额外安装 PyTorch 和 Transformers。

```bash
python -m pip install -e '.[dev,examples,semantic]'
python -m unittest discover -v
ruff check src scripts tests
python scripts/reproduce.py --out build/replay --with-vectors
```

[环境快照](requirements-repro.txt) 来自 Python 3.12、macOS arm64。历史基线的上游提交记录在 [seed10.json](configs/seed10.json) 中。仅在核对该上游版本时使用 `--require-upstream`。复现时可用 `--skip-torch` 跳过代码片段运行，或用 `--skip-smoke` 跳过模拟接入。常规回归比较语料、来源、检索结果和预览文件。SQLite 页布局可能随构建过程变化。

## 开发入口

| 任务 | 命令和说明 |
|---|---|
| 文献发现 | [discover](#按领域检索文献) 按时序、光伏预测和深度学习模型调参三个方向筛选，结果供人工复核 |
| 采集与解析 | [collect、parse](docs/ingestion.md) 可读本地 PDF、HTML、文本、Markdown、JSON 和 JSONL。公开 HTTPS 或 arXiv 下载需要显式指定 `--online` |
| 语料整理 | [enrich](docs/enrichment.md) 去重、筛选、补标签、生成待核摘要和筛选报告 |
| 录入代码 | [extract-code、audit-code、test-examples](docs/snippets.md) 从本地文件或固定 Git 提交提取函数和类，保留署名、许可、行号和哈希。动态复测限于内置示例 |
| 来源和审核 | [review、check-metadata](docs/provenance.md) 对照论文、来源、引用证据和代码，生成独立的自动检查记录 |
| 向量 | [embed、check-vectors](docs/vectors.md) 支持 TF-IDF 基线或本地 Transformers 模型，校验论文矩阵、症状矩阵及其 ID |
| 建库与发布 | [build、check、query、package、verify-package](docs/reproduction.md) 调用 SolarEvo 的建库器和检索器，对照用例生成报告和 ZIP |

使用 `python scripts/kb.py --help` 查看全部子命令。代码在 [src/solarevo_kb](src/solarevo_kb/)，配置在 [configs](configs/)，自动化测试在 [tests](tests/)。临时采集缓存放 [data/raw](data/raw/README.md)，新构建产物放 `build/`。两者默认不提交。

## 按领域检索文献

[discovery.yaml](configs/discovery.yaml) 控制 `discover` 的检索范围。默认取三个领域的并集，一篇论文可以命中多个领域，清单仅保留一条。每个领域下的每一组都要在标题或摘要中有证据，组内任一词组均可。可在 `domains` 下直接增加新领域。已有的症状标签、方法正文、人工摘要和代码不参与领域匹配。

| 领域参数 | 入选条件 |
|---|---|
| `time_series` | 时间序列分析、建模或预测等词组 |
| `photovoltaic` | 光伏、太阳能功率或辐照度等词组，并涉及预测、预报或爬坡事件 |
| `deep_learning_tuning` | 深度学习或神经网络模型词，加上超参数搜索、学习率调度等调参词。仅出现 Dropout 或一般优化不足以入选 |

```bash
RUN="$(mktemp -d)"
python scripts/kb.py discover --local data/papers --out "$RUN/all"
python scripts/kb.py discover --local data/papers --domains deep_learning_tuning --out "$RUN/tuning"
```

当前 30 篇样本共保留 28 篇，时序命中 17 篇，光伏命中 11 篇，调参命中 1 篇。`peak_attention` 同时命中光伏和调参。`dropout` 和 `sparse_moe` 仍在原库中。查看 `report.json` 中的命中词、字段和落选原因，确认后将 `manifest.jsonl` 交给 `collect --manifest`。如需去掉指向未入选文献的引用，在后续 `enrich` 时加 `--prune-cites`。历史复现保持原有的固定清单。

### 切换在线检索源

`--online --provider arxiv` 使用 arXiv，无需密钥。`--online --provider openalex` 和原来的 `--online` 都使用 OpenAlex。`--local` 模式不接受 `--provider`。两个在线源共用上面的配置以及本地领域筛选逻辑。每个方向只取一页，`--per-domain` 默认为 25，可设 1 到 100。省略 `--domains` 时搜索所有方向。

```bash
RUN="$(mktemp -d)"
python scripts/kb.py discover --online --provider arxiv --per-domain 30 --out "$RUN/arxiv"
python scripts/kb.py discover --online --provider openalex --domains photovoltaic deep_learning_tuning \
  --per-domain 25 --out "$RUN/openalex"
```

**arXiv** 使用 [官方 Atom API](https://info.arxiv.org/help/api/user-manual.html) 的 `ti` 与 `abs` 字段，按相关性排序。按不含版本号的 arXiv ID 去重，保留首次返回的具体版本、来源链接及初次提交年份。命中撤回提示的记录保留在报告中，状态为 `withdrawal_notice`，不进入采集清单。作者、学科分类、DOI 和刊物信息（若有）仅保存在报告中。arXiv 不提供被引次数，故 `cited_by_count` 为 `null`。依照 [arXiv 使用限制](https://info.arxiv.org/help/api/tou.html)，单次运行顺序发请求，两个方向之间至少等 3 秒。请避免多个进程同时查询。

**OpenAlex** 使用 [标题与摘要检索](https://help.openalex.org/api/searching/)，默认查询有 DOI 的研究文章和综述，按被引次数降序排列。程序跳过返回中标记撤稿或撤回的记录，按 DOI 或作品 ID 去重，再执行本地领域匹配。

遇到 HTTP 429 时按服务端提示稍后重试，或自行配置 [OpenAlex 密钥](https://help.openalex.org/api/authentication/) 到环境变量 `OPENALEX_API_KEY`。请求失败不发布部分结果。自动化测试以模拟响应验证联网分支，不需要账号或联网。

两个来源的结果均为元数据，不下载全文。缺少标题或摘要的记录在报告中标注，两个来源均无固定引用门槛。报告中的 `fetched` 按请求方向统计，`counts` 按本地匹配统计，可能有交叉。查看 `papers` 下的 `retrieved_by` 可以确认论文由哪组检索词返回及其原始排名。

### 离线复核与采集

[历史检索清单](reports/arxiv-20261228/README.md)仅保留元数据，可复核筛选和论文来源。需要摘要时，使用上一步新生成的 arXiv 结果。以下命令沿用其中的 `$RUN`。

```bash
python scripts/review_arxiv.py "$RUN/arxiv" --catalog data/papers --out "$RUN/review"
python scripts/kb.py collect --manifest "$RUN/review/new.jsonl" --cache "$RUN/cache"
python scripts/kb.py parse --cache "$RUN/cache" --out "$RUN/normalized.jsonl"
```

选定少量论文后，可按[全文采集说明](docs/ingestion.md#arxiv-pdf)使用 `collect --arxiv-pdf --online`。入库前需核对方法、实验条件、引用来源和迁移限制。正式发布须完成[逐篇人工复核](docs/provenance.md#approval)。

Thank you to arXiv for use of its open access interoperability.

## 接入 SolarEvo

在 SolarEvo 的原启动命令中增加以下参数。示例沿用上面重建调参专题时设置的绝对路径 `$PKG`。

```bash
--paper-kb "$PKG/kb" --paper-outcomes off
```

`paper_kb` 指向直接包含 `papers.sqlite` 的目录。初次验收关闭实验反馈。若要记录反馈，先复制一份运行库到实验目录，按实验隔离 `paper_outcomes.jsonl`。离线检索和模拟接入的结果不能代表实站预测收益。
