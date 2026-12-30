# SolarEvo-KB 构建与接入指南

SolarEvo-KB（Knowledge Base，知识库）把论文整理为可以按模型问题检索的记录。维护者在离线侧核对原文、编写试验建议并发布版本。SolarEvo 运行时只需指定发布包里的 `kb/` 目录，Agent 就能按预测症状获得方法摘要。

**第一次接入建议先用 12 篇调参候选库，关闭实验反馈。** 先检查能否检索、提示是否进入轨迹、导出训练样本时能否剥离提示。完成这三项后，再用相同电站和预算比较有无知识库的效果。

![离线构建图。论文记录进入索引，来源与复核档案进入发布审核。](assets/kb-construction.png)

| 目标 | 阅读顺序 | 预期产物 |
| --- | --- | --- |
| 使用随附语料建库 | 第 1、7、8、9 节 | 运行配置、方法提示及可检查的轨迹 |
| 新增或修改论文 | 第 2 至 5 节 | 结构化语料、审核档案、独立版本包 |
| 复现并评估效果 | 第 6、10 节 | 重建报告、检索指标与实站对照方案 |

**版本范围**　本指南依据 SolarEvo-KB 0.2.0 和 SolarEvo `dev` 的 `50e98d1` 编写。[调参试点报告](../reports/tuning12/README.md)中的 `v0.2.0-tuning12-rc1` 可供试用，12 篇均待人工复核。历史 10 篇库 `v0.1.0` 和 30 篇候选库单独保存。

离线指运行时在本地查论文。在线发现、下载全文以及真实实验中的模型服务各自有独立的网络和计算需求。

## 1　重建并验证调参候选库

第 1 至 6 节请在 `SolarEvo-KB` 根目录用 Bash 或 Zsh 执行。同级的 `../SolarEvo` 提供建库器、检索器和测试夹具。实站训练另用 SolarEvo 环境。

### 准备环境

分支保留建库所需的结构化语料，数据库和 ZIP 由以下命令离线生成。`build/tuning12` 必须是尚不存在的目录。重复运行时可直接使用已生成的包，或将下文中的 `build/tuning12` 统一换成新路径。

已有可用的 `.venv` 可跳过安装，直接激活。新机器需 Python 3.11 及以上和支持 FTS5 的 SQLite。下面是用 uv 安装本项目复现依赖的命令。其他平台的依赖差异见[环境说明](../README.md)。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-repro.txt
```

```bash
source .venv/bin/activate
export SOLAREVO_ROOT="$(cd ../SolarEvo && pwd)"
python scripts/kb.py doctor
python scripts/reproduce_tuning12.py --out build/tuning12
PKG="$PWD/build/tuning12/release/SolarEvo-KB-v0.2.0-tuning12-rc1"
KB="$PKG/kb"
WORK="$(mktemp -d)"
```

确认 `fts5` 为 `true`，并记下实际的 `solarevo_commit`。如果两个仓库不在同一目录，把 `SOLAREVO_ROOT` 设为包含 `solarevo/` 和 `tests/` 的源码根目录。

### 从包校验到模拟接入

```bash
python scripts/kb.py verify-package "$PKG" --zip "$PKG.zip"
python scripts/kb.py query --kb "$KB" --symptom overfitting
python scripts/kb.py check --kb "$KB" --papers "$PKG/data/papers" \
  --cases "$PKG/evaluation/cases.json" --report "$WORK/check.json"
python scripts/smoke_episode.py --kb "$KB" --out "$WORK/smoke.json"
```

| 观察点 | 本批预期结果 |
| --- | --- |
| 包与数据库 | 12 条论文、12 条预写摘要、2 条库内引用，悬空引用为 0。若只有解压目录，可省略 `--zip` 和对应路径。 |
| 按症状查询 | 依次返回 `arxiv_1907.13359` 和 `arxiv_2009.02078`。第 8 节说明 Agent 如何使用这两篇论文。 |
| 模拟接入 | `integrity_check` 为 `ok`，两组模拟均导出 2 条剥离提示的样本，`training` 为 `not_run`。 |

模拟测试使用本地替身和真实的提示、轨迹、导出代码，无需电站数据或模型服务。它固定检查 `unused_input` 与 `ramp_late` 两种症状，范围较窄的新库应另设适用用例。

## 2　发现候选论文并核实证据

[检索配置](../configs/discovery.yaml)只看标题和摘要。三个方向取并集，同一方向的每组关键词都要命中，组内任意一个词组即可。先保存候选清单，再决定哪些值得下载全文。

| 方向 | 判断依据 |
| --- | --- |
| 时间序列 | 匹配时序建模、预测或多步预测等表述。 |
| 光伏预测 | 同时匹配光伏、太阳辐照度等对象和预测或爬坡事件。 |
| 深度学习调参 | 同时出现神经网络等模型词和超参数优化、架构搜索或学习率调度等方法词。 |

### 在线发现与已有语料比对

以下命令会联网。`R` 是本次扩库工作目录，第 3 至 5 节沿用它。保存终端打印的路径。若改用其他终端，请重新激活环境并恢复变量。

```bash
mkdir -p build
R="$(mktemp -d "$PWD/build/curate.XXXXXX")"
printf '%s\n' "$R"
python scripts/kb.py discover --online --provider arxiv \
  --per-domain 30 --out "$R/discovery"
python scripts/review_arxiv.py "$R/discovery" \
  --catalog data/papers --out "$R/review"
python scripts/fetch_candidate_impact.py --online \
  --manifest "$R/review/new.jsonl" --report "$R/discovery/report.json" \
  --out "$R/openalex" --snapshot "$R/impact.jsonl"
```

这里按原试点与 `data/papers` 的 30 篇比对。扩展调参库时将 `--catalog` 换成 `data/tuning12/papers`。后两条脚本针对 arXiv 清单。若直接从 OpenAlex 发现，另用新目录运行 `discover --online --provider openalex`，需要密钥时设置环境变量 `OPENALEX_API_KEY`，从该源的 `manifest.jsonl` 开始复筛。上面的引用快照脚本单独按 DOI 查询，不会读取该密钥。

### 本批如何从 83 篇选出 12 篇

[原始检索报告](../reports/arxiv-20261228/README.md)记录了 90 条返回、89 篇通过领域初筛、与旧库比对后新增 83 篇。仓库中的两份 arXiv 清单只保留元数据，带摘要的候选清单由上面的在线检索生成。按 DOI 或题名核对 OpenAlex 记录和撤稿标记，同一工作的不同版本不累加引用。

本批按方向内被引次数取前 1/3，共 27 篇。再核对发表来源、对照试验、适用条件及对光伏预测的可迁移性，选出调参与架构搜索 6 篇、时序 3 篇、光伏 3 篇。该比例是本批的选择，通用检索器没有固定引用门槛。逐篇取舍见[筛选明细](../reports/tuning12/screening.csv)。

## 3　固定原文版本并提取方法

### 从入选清单采集全文

从 `$R/review/new.jsonl` 中把入选记录原样复制到 `$R/selected.jsonl`，每篇一行。保留 `paper_id`、带版本的 `arxiv_id`、题名、年份和来源。筛选报告另存入选理由、被引量的查询日期和领域内排名。保留版本号可以避免后续 PDF 修订改变证据。

```bash
python scripts/kb.py collect --manifest "$R/selected.jsonl" \
  --arxiv-pdf --online --cache "$R/cache"
python scripts/kb.py parse --cache "$R/cache" --out "$R/parsed.jsonl"
python scripts/kb.py enrich "$R/parsed.jsonl" --config configs/enrich.json \
  --out "$R/drafts.jsonl" --report "$R/enrichment.json"
```

**检查全文是否到位。** 单独给 `collect` 加 `--online` 可能仍然使用候选记录里的摘要。arXiv 全文需要同时加 `--arxiv-pdf`。本地 PDF 则在清单里提供相对清单文件的 `path`，去掉两个联网选项。可用 `sha256` 锁定原件。其他格式见[采集与解析说明](ingestion.md)。

OpenAlex 候选要先核对发布版本。清单中填写本地 `path`，或填写可下载全文的 HTTPS `url` 并启用 `--online`。注意区分介绍页和全文。

### 自动处理与原文回查

| 环节 | 工具完成的工作 | 编写者要核对的内容 |
| --- | --- | --- |
| 采集 | 缓存原始材料和校验值 | 题名、版本、来源和原件是否对应 |
| 解析 | pypdf 提取文本，按章节标题定位方法与实验 | 双栏顺序、公式、表格和图注是否缺失或错位 |
| 整理 | 去重，按规则生成标签与摘要草稿 | 补齐方法、实验、适用范围，改写试验和检查项 |
| 引文 | 记录指向其他论文的 ID | 回查参考文献页码，只保留本次最终库内可核实的关系 |

本批 12 篇中有 4 篇未自动抽出方法段，5 篇未抽出实验段，两组有重叠。因此保留[逐篇编写记录](../data/tuning12/curation.json)，用原文、表格与图注补足内容。重复建库可直接使用这份记录，不依赖再次解析得到相同段落。

[标签规则](enrichment.md)默认按标题、方法或摘要加权匹配，最低 2 分，最多 2 个症状标签。分数表示词项匹配程度。涉及不同版本或相同 ID 下正文冲突时，先核查来源再合并。

## 4　把一篇论文整理为可检索的知识

以整篇论文或一条独立方法记录为检索单位。用稳定的 `paper_id` 关联下面三个文件。只有第一项交给建库器，其他两项供追溯和发布校验。三份文件必须覆盖同一批 ID。

| 文件 | 主要内容与约束 |
| --- | --- |
| [papers.jsonl](../data/tuning12/papers/papers.jsonl) | 每行一个 Paper。必填唯一 ID、标题和至少一项摘要或方法正文。另存实验、症状、模型区域、库内引文、方法摘要和可选代码。 |
| [sources.jsonl](../data/tuning12/metadata/sources.jsonl) | 原文链接、版本、页码、校验值和应用边界。ID、标题、年份、引文须与标准化 Paper 一致。有引文时给出其来源与定位证据。 |
| [reviews.jsonl](../data/tuning12/metadata/reviews.jsonl) | 自动检查结果、内容指纹和人工审核意见。论文记载或来源发生变化后，须重新生成并核对。 |

从 `drafts.jsonl` 改写出 `papers.jsonl`，同时按来源样例编写 `sources.jsonl`。每篇至少提供 `paper_id`、`title`、`year`、`cites`、`source_url` 和 `evidence`。不要把这些文件与草稿、用例一起作为语料目录传给建库器。

### 如何将正交试验转成光伏调参建议

记录 `arxiv_1907.13359` 的症状为 `overfitting`，对应区域为 `regularization_capacity`。原研究使用脑电信号数据，表 4 和步骤 5 对参数取值的说明有出入。只提取可以核查的试验原理，保留限制。依据见[原文第 8 至 11 页](https://arxiv.org/pdf/1907.13359v2#page=8)和[逐篇复核说明](../reports/tuning12/REVIEW.md)。

| 摘要中的三行 | 编写示例 |
| --- | --- |
| 机制 | 4 个超参数各取 3 个值，用 9 组正交试验初筛主效应。重新组合出的候选仍需单独验证。 |
| 试验 | 在允许的范围内调整学习率、权重衰减、网络宽度和丢弃率，与相同试验次数的随机搜索对比。 |
| 检查 | 按时间划分验证集，检查参数交互，单独记录重组复测的成本。避免直接套用原论文中有冲突的数值。 |

把这三行改写进 `digest`，每行使用对应的前缀 `机制｜`、`试验｜`、`检查｜`。JSONL 字符串内用 `\n` 换行。预写摘要要在渲染预算内，模板和占位内容会阻止打包。

### 如何加入开源代码

按[代码片段规范](snippets.md)固定仓库提交、文件和函数，记录来源、许可、行号与哈希，再用 `extract-code` 和 `audit-code` 提取并静态检查。运行库保存所选片段，署名与授权信息留在来源档案。动态测试只覆盖内置示例。当前 12 篇库没有附加代码。

## 5　校验、建库和发布

### 先准备三个输入

在第 2 节的 `$R` 内保存整理好的 `papers.jsonl`、`sources.jsonl` 和 `cases.json`。演练时可用以下命令复制第 1 节的样例。已有新语料时跳过此段。

```bash
R="$(mktemp -d)"
cp "$PKG/data/papers/papers.jsonl" "$R/papers.jsonl"
cp "$PKG/data/metadata/sources.jsonl" "$R/sources.jsonl"
cp "$PKG/evaluation/cases.json" "$R/cases.json"
```

用例文件的键是症状，`accept` 列出至少一个库内可接受的论文 ID。应先根据证据确定答案，再看检索结果。最小示例如下。

```json
{"overfitting":{"accept":["arxiv_1907.13359","arxiv_2009.02078"]}}
```

### 生成审核档案和候选包

```bash
python scripts/kb.py review --papers "$R/papers.jsonl" \
  --sources "$R/sources.jsonl" --prepare-approvals --out "$R/metadata"
python scripts/kb.py check-metadata --papers "$R/papers.jsonl" \
  --metadata "$R/metadata"
python scripts/kb.py build "$R/papers.jsonl" --out "$R/kb"
python scripts/kb.py check --kb "$R/kb" --papers "$R/papers.jsonl" \
  --cases "$R/cases.json" --report "$R/check.json"
python scripts/kb.py package --papers "$R/papers.jsonl" \
  --metadata "$R/metadata" --cases "$R/cases.json" \
  --version v0.3.0-rc1 --out "$R/release"
CAND="$R/release/SolarEvo-KB-v0.3.0-rc1"
python scripts/kb.py verify-package "$CAND" --zip "$CAND.zip"
```

`v0.3.0-rc1` 仅为本地演练版本号。普通验收要求每个给定症状的前两篇至少有一篇在 `accept` 中，所有引文能在本库找到目标，每篇都有完整摘要。每次使用新的输出目录。`package` 从语料重新构建运行库，核对来源与摘要、库内引用和检索结果，生成清单和 ZIP。`verify-package` 验证文件一致性。需要模拟接入时可为 `package` 加 `--smoke`，先确认新库覆盖第 1 节的固定场景。

### 正式发布前的人工判断

根据[审核规则](provenance.md)逐篇核实原文、引用、授权和适用边界。通过后在 `metadata/reviews.jsonl` 的 `human_review` 中填入 `status=approved`、`reviewer`、`reviewed_at`（年-月-日）和 `notes`，保留 `sha256`。用上述 `check-metadata` 命令追加 `--require-approval` 验证。全部通过后再将版本改为 `v0.3.0`，用新的输出目录重新打包和校验。

## 6　复现本批试点并判断覆盖范围

### 两种重建路径

继续使用第 1 节的环境和 `WORK`。第一条读取冻结的候选清单、引用快照、原件指纹和编写记录。第二条还需要 12 份匹配版本的本地 PDF，额外回放采集、解析与草稿检查。选其中一条即可。

```bash
python scripts/reproduce_tuning12.py --out "$WORK/replay"
python scripts/reproduce_tuning12.py --pdf-dir data/raw/tuning12 \
  --out "$WORK/from-pdf"
```

两条路径都使用冻结的编写记录生成最终语料。读取输出根目录的 `summary.json`，检查 `pdf_replay`、`roundtrip_unchanged`、`pending` 和 `training`。原始 PDF 默认不随 Git 保存。缺原件时仍可走第一条路径。

[试点脚本](../scripts/reproduce_tuning12.py)固定检查 83 篇候选、12 篇入选和待审状态。新增第 13 篇时，合并标准语料、来源、引文及用例，重新去重，再走第 5 节通用流程。

### 如何解读实测结果

| 检查 | 结果 | 能说明什么 |
| --- | --- | --- |
| 默认症状检索 | 首位 7/7，前二 7/7 | 每个已标注症状前两篇至少有一篇可接受，14 个位置中共 11 个符合预设。 |
| 暂时去掉标签 | 首位 4/7，前二 6/7 | 去掉标签后，结构冲突用例未命中。 |
| 调参主题词 | 前两名 6/6 | 固定词组可以检索到论文。默认症状查询的前两名只出现了 6 篇调参论文中的 2 篇。 |
| 从包重建 | 12/12 保持不变 | 再次建库未增删或改写记录。跨代码版本应分别比较数据库、清单与检索排名。 |

[验收报告](../reports/tuning12/summary.json)只对 7 类按题名和摘要预标的症状计分，未包含均值偏差、晴空水平、峰值偏差和日内残差。当前 `mean_bias` 没有匹配论文。11 类回归另用了旧库数据。

上游版本和运行环境会影响包内的 `manifest.json` 及 ZIP 校验值。上述检索结果无法衡量真实电站的预测增益。

## 7　在 SolarEvo 中启用知识库

### 先检查路径与训练环境

下面切换到与 `SolarEvo-KB` 同级的 `SolarEvo` 根目录，使用已配置的 SolarEvo 训练环境。需要 NextGenPVForecast 源码、目标模型、电站训练集与验证集、兼容的 PyTorch 和模型服务。新环境先安装匹配设备的 PyTorch，再执行 `python -m pip install -e '.[train]'`。

```bash
KB="$(cd ../SolarEvo-KB/build/tuning12/release/SolarEvo-KB-v0.2.0-tuning12-rc1/kb && pwd)"
test -f "$KB/papers.sqlite" && python -m solarevo.cli check-paper-kb "$KB"
```

如果只传输发布包，解压后把 `KB` 改成解压目录下 `kb/` 的绝对路径。若只部署检索功能，可复制完整的 `kb/`，不需要把原始 PDF 与审核档案部署到工作节点。看到 12 篇论文、2 条引文和 12 条摘要即可确认本批库可读。该命令显示覆盖缺口时仍可能返回成功，需查看每种症状的匹配数。

### 把配置合并进已有实验

从已有可运行配置开始，或复制[单站模板](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/configs/episode_m6_deepseek.yaml)为 `configs/episode.local.yaml`。填写 `target_repo`、`train_dir`、`valid_dir`、`station_id`、`split_group`、`model` 和 `base_url`。把密钥放在 `api_key_env` 指定的环境变量中。

```yaml
paper_kb: ../SolarEvo-KB/build/tuning12/release/SolarEvo-KB-v0.2.0-tuning12-rc1/kb
paper_outcomes: "off"
```

路径相对命令执行目录解析，YAML 中的 `$KB` 不会自动展开。给 `"off"` 加引号，避免 YAML 将其解析成布尔值。模板中已有 `paper_outcomes: write`，直接替换该行。命令行参数可覆盖文件配置。

### 启动一次真实实验

```bash
CFG=configs/episode.local.yaml
python -m solarevo.cli check-env --config "$CFG" --skip-llm
mkdir -p runs
RUN="$(mktemp -d "$PWD/runs/kb-pilot.XXXXXX")"
python -m solarevo.cli run --config "$CFG" \
  --paper-kb "$KB" --paper-outcomes off \
  --runs-root "$RUN" --trace-out "$RUN/trace.jsonl"
```

`check-env --skip-llm` 会检查环境并运行原模型的 L1 检查，跳过模型服务连接。确认配置与资源可用，再执行 `run`。后者会调用模型服务和训练流程，产生实际计算开销。保留 `RUN` 供第 9 节使用。

## 8　诊断症状怎样变成实验建议

SolarEvo 用 `ResearchContext` 汇总模型诊断、实验谱系和预算。初次、结构冲突、某个改动区域收益饱和或实验受挫时，系统按症状请求论文。没有新候选时可沿用上次提示。单独的超参数搜索不会触发新检索。

![运行时交互图。左侧为模型诊断和实验循环，右侧为 PaSa 离线检索，下方虚线表示可选的训练反馈。](assets/agent-pasa.png)

### 以过拟合查询为例

**从症状生成查询。** `overfitting` 对应正则化、权重衰减、数据增强等多组词。PaSa 在 FTS5 上用 BM25 做关键词排序，再用倒数排名融合（RRF）合并不同查询的名次。从前 5 篇沿引用和被引关系扩展，每篇最多再取 4 篇，最后按症状轮流选取并过滤已展示的论文。

**把证据送入提示词。** 检索器先查预写摘要，缺失时可从正文摘取。默认每次最多返回两篇，每篇约 250 token，单次任务最多有效返回三次。[过拟合检索结果](../reports/tuning12/verification.json)中，正交表调参和 HyperTendril 均在第一跳命中。前者建议用正交试验初筛，后者提示检查学习率与权重衰减的交互。

**用实验检验建议。** Agent 结合历史和预算选择假设，读取代码并创建补丁。先用 L1 检查语法、张量形状与数值异常，再用 L2 短训比较四项榜单。根据结果继续、回退或提交。只读论文检索不会自动运行论文里的代码。

## 9　从轨迹核对提示、反馈和训练样本

### 检查一次检索实际返回了什么

在 SolarEvo 根目录继续执行。以下脚本适用于普通 `run` 或 `batch` 生成的 JSONL，逐段列出触发原因、症状、论文 ID、检索跳数和摘要来源，避免输出完整消息。

```bash
python - "$RUN/trace.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    for line_no, line in enumerate(stream, 1):
        if not line.strip():
            continue
        for i, seg in enumerate(json.loads(line).get("segments", [])):
            m = seg.get("external_hints_meta") or {}
            if m.get("source") != "pasa":
                continue
            ids = [(v["id"], v.get("hop"), v.get("digest"))
                   for v in m.get("items", [])]
            print(line_no, i, m.get("trigger"), m.get("symptoms"), ids)
PY
```

原始提示见对应段 `messages` 中的 `<external_hints>` 区块。`digest` 表示摘要来源，`stored` 表示预写内容。本次爬坡滞后模拟的两段都显示同一组论文。带提示的段数不能直接当作检索次数。树搜索轨迹应改查 `nodes[].segment`。

### 单独导出监督微调样本

```bash
python -m solarevo.cli export-sft "$RUN/trace.jsonl" "$RUN/sft.jsonl" \
  --strip-external-hints --hint-leaks drop --drop-idle
```

导出器剥离外部提示并过滤仍显式指向已展示论文的样本。保留原始轨迹以便审计，使用新的导出文件名避免覆盖旧结果。抽查导出文本中是否还含提示标签、题名和 arXiv 编号，另行检查失败工具调用和训练质量。

### 训练反馈与论文库分开管理

| paper_outcomes | 检索及日志行为 |
| --- | --- |
| `off` | 正常检索，不读写历史收益。首次试验和固定对照用此项。 |
| `read` | 默认模式。读取已有的 `paper_outcomes.jsonl`，按历史表现调整论文排序。 |
| `write` | 读取并追加反馈。先复制 `kb/` 到实验专用目录，避免污染发布包。 |

只有 `held_in` 和 `train` 分组可读写反馈。普通已评分试验按显示的论文分摊边际收益，噪声内按零处理。无得分或单独调参的试验不分摊。反馈写入独立日志，SQLite 保持只读。

## 10　推广到更多电站和后续版本

### 用同一实验预算比较有无知识库

先选有代表性的电站固定数据切分、基线、随机种子、模型服务、噪声标准和试验预算。每组独立保存运行目录、配置、轨迹与包清单，并记录代码提交号。

| 组别 | 配置 | 要回答的问题 |
| --- | --- | --- |
| 无库基线 | `paper_kb: null`，省略 `--paper-kb` | Agent 独立探索时的成绩和成本是多少？ |
| 固定知识库 | 指定同一版本，反馈设为 `"off"` | 检索能否提高经多种子确认的收益，减少失败或重复试验？ |
| 历史反馈试验 | 训练分组使用隔离副本与固定日志，设为 `"read"` | 在相同语料下，历史收益是否改善排序？ |

逐站比较 L2 增益、单榜退化、有效试验数、耗时与提示开销。对有希望的版本执行多种子确认，条件允许时再用 L3 完整验证。若检索命中提高而实验收益未改善，先检查症状归因、摘要建议能否实施和试验预算。

### 批量执行与版本切换

用[批量模板](https://github.com/GeorgeT27/SolarEvo/blob/50e98d19792cae287efc25c6c41527ddc3b83537/configs/batch_example.yaml)填写真实站点和全新的输出路径。命令行覆盖单站配置，单站配置覆盖 `defaults`。先以一个工作进程验证，再增加并发。

```bash
python -m solarevo.cli batch --manifest configs/batch.local.yaml \
  --workers 1 --paper-kb "$KB" --paper-outcomes off
```

更新时在新目录构建并跑旧用例，新增用例单独记录。审核通过后更换 `paper_kb`。需要回退时指回旧版本，关闭反馈或恢复对应日志，保留问题版本和轨迹供排查。

| 现象 | 优先检查 |
| --- | --- |
| 提示找不到 Markdown 卡片 | 参数可能指向了发布包根目录或数据库文件。应直接指向包含 `papers.sqlite` 的目录。 |
| 命令通过但没有提示 | 核对症状、触发时机、候选是否用尽及本任务返回次数。`mean_bias` 在本库无匹配。 |
| 新批次验收失败 | 按症状逐项查 `accept` 与库内 ID。不要把专题 `evaluation/tuning12.json` 直接传给 `--cases`。首版专用 `--strict` 还要求全部 11 类症状。 |
| 新知识未体现到训练样本 | 先检查原始轨迹。SFT 导出会剥离论文提示，不能据此判定知识库未启用。 |

## 附录　按任务定位代码和扩展入口

### 两个项目如何分工

SolarEvo-KB 管理原始材料、编写记录、审核和发布。它调用 SolarEvo 提供的 `Paper` 结构与 `build_kb` 函数。SolarEvo 执行任务时只读取运行库，无需安装建库项目。改进采集、筛选和证据整理可以保留现有的运行接口。

| 需要修改的功能 | 从哪里入手 |
| --- | --- |
| 检索与解析 | SolarEvo-KB 的 `src/solarevo_kb/` 下，`discovery.py` 和 `arxiv.py` 负责发现，`ingest.py` 和 `parser.py` 负责采集与解析。 |
| 知识与质量控制 | 同一目录下的 `enrich.py`、`provenance.py`、`builder.py`、`verification.py` 和 `release.py`。 |
| 数据结构与检索 | SolarEvo 的 `solarevo/paper_rag/` 下，`schema.py` 和 `store.py` 定义记录和表，`queries.py`、`crawler.py`、`pasa.py` 和 `digest.py` 完成检索与摘要。 |
| 触发、注入和训练导出 | SolarEvo 的 `solarevo/autoresearch/research_context.py`、`solarevo/runtime/prompts.py` 和 `solarevo/runtime/sft_export.py`。 |

`papers.sqlite` 中，`papers` 保存记录与内容哈希，`papers_fts` 提供全文索引，`citation_edges` 保存有向引文，`digests` 保存预写摘要，`meta` 记录表结构版本。可按[设计附录](SolarEvo-Appendix-A-KB-Design.md)检查数据。不要直接手改数据库来更新语料。

### 想查论文中的某个方法

在 SolarEvo-KB 根目录，用第 1 节的 `KB` 路径运行以下命令。它直接搜索全文索引，可查到不常被症状查询选中的方法，且不会向 Agent 注入提示。

```bash
python scripts/search_papers.py --kb "$KB" "梯度匹配" "训练子集"
```

若关键词检索遗漏了表达方式不同的论文，可以另建[向量对照库](vectors.md)。项目支持 TF-IDF 或本地模型，论文与症状向量要用同一编码器，验收时保留无向量版本作对照。

### 在树搜索中复用同一个运行库

在 SolarEvo 根目录沿用第 7 节的 `CFG` 和 `KB`。以下命令会执行真实实验。树搜索用自己的深度、分支和 L2 总预算控制成本。

```bash
TREE="$(mktemp -d "$PWD/runs/kb-tree.XXXXXX")"
python -m solarevo.cli run-tree --config "$CFG" --tree-mode rollout_tree \
  --max-depth 1 --branch-factor 2 --max-total-l2 2 --workers 1 \
  --paper-kb "$KB" --paper-outcomes off --runs-root "$TREE" \
  --tree-out "$TREE/tree_trace.jsonl"
```
