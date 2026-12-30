# 附录 A　SolarEvo 离线知识库数据库设计与交付规范

> 本附录用 30 篇候选库和 10 篇试点库说明设计。[项目入口](../README.md) 提供构建命令，[复现说明](reproduction.md) 列出历史流程与当前版本的差别。

**设计决策**　每个发布版本只交付一套运行库。知识生产工具负责整理、校验和导出论文与代码片段，SolarEvo 的 `build_kb()` 负责生成 `papers.sqlite`。来源、授权和审核记录随语料管理，保存在普通文件中。无需另建管理数据库，也无需修改现有建表 SQL。

**适用范围**　以 SolarEvo `dev` 提交 `96b2c2e`、SQLite 结构版本 `1` 为基线，补充项目 `doc/03_AUTORESEARCH_POLICY_SPEC.md` 第 6 节。适用于有网准备材料、断网检索的光伏预测研究。检索离线运行，模型推理和 L1、L2、L3 实验仍依赖各自环境。

| 阅读目的 | 对应章节 |
|---|---|
| 接入现有样库，查看一次真实返回 | [A.1 快速接入](#a1) · [A.6 操作与检查](#a6) |
| 开发论文和开源代码采集工具 | [A.2 文件组织](#a2) · [A.3 数据契约](#a3) |
| 维护数据库、向量及索引 | [A.4 表结构](#a4) · [A.5 检索与反馈](#a5) |
| 评审版本、发布和回滚 | [A.7 验收与发布](#a7) · [A.8 维护入口](#a8) |

文中 **现有实现** 指上述 SolarEvo 提交已提供的行为，**生产端已实现** 指本项目的工具，**建议规范** 指需要维护者执行的约定。两套样库的历史结果单独标明。

<a id="a1"></a>

## A.1　先验证一条检索路径

从 SolarEvo 根目录执行，假定同级目录为 `SolarEvo-KB`，环境中已安装两个项目的依赖。使用 Python 3.11+，SQLite 需支持 FTS5。以下命令从分支内的 30 篇结构化语料生成临时样库。

```bash
SRC="$PWD/../SolarEvo-KB"
RAG="$(mktemp -d)"
python "$SRC/scripts/kb.py" build "$SRC/data/papers" --out "$RAG/kb"
python -m solarevo.cli check-paper-kb "$RAG/kb"
python "$SRC/scripts/kb.py" query --kb "$RAG/kb" --symptom ramp_late
```

**样库实测**　输入 `ramp_late` 后依次返回 `tft`、`timexer`。第一条建议对照两路天气预报的融合权重，第二条建议通过交叉注意力读取外生变量。运行以上检查无需启动训练或访问大模型。

**接入位置**　将以下两项合入已有的 episode 配置。把路径替换为机器上的实际目录，已有同名字段直接修改。也可在原有 `run` 命令后追加 `--paper-kb "$RAG/kb" --paper-outcomes off`。

```yaml
paper_kb: /path/to/generated/kb
paper_outcomes: "off"
```

`paper_kb` 指向**直接包含 `papers.sqlite` 的目录**。相对路径按程序启动目录解析。未配置时不加载论文提示，指定目录缺少该文件时会尝试读取旧版静态 Markdown 卡片。若出现 `No cards (*.md)`，先检查目录层级。`"off"` 加引号以保留字符串类型，它只关闭历史实验反馈的读写。

<a id="a2"></a>

## A.2　单库边界与文件组织

### A.2.1　谁维护哪部分数据

| 环节 | 输入与输出 | 责任边界 |
|---|---|---|
| 采集与整理 | 原论文、固定版本的代码 → 结构化记录、来源档案 | 生产端负责真实性、提取范围、去重和可用性复核 |
| 建库 | 审核后的 JSONL 或 Markdown → SQLite 与可选向量文件 | SolarEvo 建库器负责字段校验、建表、内容更新、全文索引和引用关系 |
| 检索 | 诊断症状 → 候选论文 → 方法摘要 | Agent 通过 `PaSaHints` 读取，运行中 SQLite 以只读方式打开 |
| 反馈 | 已评分实验 → `paper_outcomes.jsonl` | 按数据划分和配置单独追加，保留可独立复现的原始发布包 |

### A.2.2　从发现论文到正式入库

**生产端已实现**　每批只维护一份候选清单和一组工作文件。每个阶段有明确的输出，只有整理后的 `Paper` 交给 SolarEvo。工作目录与语料目录分开，避免把检索清单、未核实的正文或审核文件一起索引。

| 阶段 | 文件或命令 | 下一步的依据 |
|---|---|---|
| 发现 | `discover` → `manifest.jsonl` 和 `report.json` | [三领域配置](../configs/discovery.yaml) 只做初筛。先去重，再看实际研究问题和可用证据 |
| 采集与解析 | `collect` → `parse` → 暂存的 `papers.jsonl` 和缓存中的 `parsed.jsonl` | 有摘要的候选默认只导入摘要。对入围的 arXiv 清单显式选用 `--arxiv-pdf`。检查版本、原件哈希、缺失章节和版面误切 |
| 整理 | `enrich` → 可编辑的论文记录 | 逐篇核实标签和三行摘要。机制引自原文，试验写可做的改动与对照，检查写输入时点、适用范围和失败条件 |
| 复核 | `sources.jsonl` → `review --prepare-approvals` → `reviews.jsonl` | 自动检查与人工意见分开。人工决定绑定当前论文和来源。见 A.3.4 |
| 验收与交付 | `build`、`check`、`package` | 候选包先做回归。正式版逐篇通过人工复核，再切换 `paper_kb`。见 A.7 |

**建议规范**　扩库时先看下面三项。把判断依据写进 `sources.jsonl` 和复核意见，保持运行库字段不变。

| 目标 | 判定方法 | 信息不足时 |
|---|---|---|
| 可靠 | 追溯原论文版本、方法章节或结果表，核对撤稿信息、实验划分和输入时点。代码另审版本与许可 | DOI、刊物字段或有 PDF 都不能单独证明同行评议。仅看过摘要时保留为候选，先核实可复述的结论 |
| 高引用 | OpenAlex 用于优先发现高被引成果。arXiv 入围后优先按 DOI 对照 OpenAlex，缺 DOI 时核对标题、作者和年份。保存作品链接、查询日期、被引数和比较范围，优先比较同领域、相近发表年份的论文 | 未查到记 `null`，不以库内 `cites` 数代替。新方法可附直接实验或可复现依据单独审议，不能标为已证实高引 |
| 相关 | 时序看可迁移的预测机制，光伏看预测目标和可用气象输入，调参看模型、搜索空间、预算与基线。至少说明能针对哪个 SolarEvo 症状做什么对照 | 仅在背景提到预测、只做同期反演、只提到调参工具时，不据此生成模型改动建议 |

当前工具不会自动跨源补齐引用、判定同行评议或验证论文结论。初筛保留较宽的时序词表，避免遗漏可迁移方法。正式入库只保留能给出具体依据的记录。优先补调参方向中能在相同算力预算下做对照的工作。

### A.2.3　建议目录

```text
SolarEvo-KB/
├── build/<run>/                    每批临时清单、缓存、草稿及候选构建
├── data/
│   ├── raw/                        原始材料，按来源管理
│   ├── papers/                     唯一传给建库器的语料目录
│   │   ├── forecasting.jsonl
│   │   └── solar.jsonl
│   └── metadata/
│       ├── sources.jsonl           论文和代码的来源、版本、授权
│       └── reviews.jsonl           自动检查及可选的逐篇人工复核
├── evaluation/
│   └── cases.json                  检索用例、可接受结果和判定理由
├── reports/                        各版本构建报告与评测结果
└── releases/
    └── v0.1.0/                     示例发布号
        ├── manifest.json           版本、输入指纹、文件校验值
        └── kb/                     paper_kb 指向此处
            ├── papers.sqlite
            ├── embeddings.npy                 可选
            ├── embedding_ids.json             可选
            ├── symptom_query_embeddings.npy   可选
            └── symptom_query_ids.json         可选
```

**建议规范**　版本控制优先保存结构化语料、来源、评测用例和构建脚本。SQLite 和向量可从这些输入重新生成。发布包包含运行文件、重建语料、来源与复核记录、清单、验收脚本和报告，分发前核对全部文件的授权与署名。原始 PDF、整个代码仓库、模型权重、站点数据、API 密钥及原始 `trace.jsonl` 不进入论文库。

**现有实现**　输入为目录时，建库器只扫描顶层 `.jsonl` 和 `.md`，忽略文件主名为 `README` 的条目。多级目录应分别传入。元数据与评测用例放在输入目录外，可避免被当作论文解析。建库命令不负责从网页、PDF 或 Git 仓库采集材料。

<a id="a3"></a>

## A.3　数据契约与代码片段

### A.3.1　标准记录

**现有实现**　每条 JSONL 对象或每个带 YAML 头的 Markdown 文件生成一个 `Paper`。入库和检索的基本单位是一篇论文或一条方法记录。Markdown 的同类章节合并到对应字段。字段定义及校验见 `solarevo/paper_rag/schema.py` 的 `Paper.from_mapping()` 与 `load_papers()`。

| 标准字段 | 使用方式 | 校验或处理 |
|---|---|---|
| `paper_id` | 稳定的字符串 ID | 非空，不含空白、正斜杠或反斜杠。同批不可重复。Markdown 缺省时使用文件主名 |
| `title` | 标题 | 必须是非空文本 |
| `abstract`、`method_text` | 摘要与方法正文 | 至少一项非空。单独提供代码或 `digest` 不足以入库 |
| `experiments_text` | 实验条件、对照、限制 | 可选文本。建议注明数据范围、预测时长和指标口径 |
| `arxiv_id`、`year` | 预印本编号、年份 | 可选。编号建议用字符串，非空年份应能按数字转换为整数 |
| `cites` | 引用目标的 `paper_id` 列表 | 自引用和重复目标会被清理。目标暂未入库时保留该边并统计 |
| `symptoms`、`regions` | 症状与模型区域 | 可选。提供时须符合枚举，建议统一使用数组 |
| `code_snippets` | 代码片段列表 | 接受字符串或包含 `code` 的对象，代码文本非空，名称可自动推断 |
| `digest` | 提供给 Agent 的预写摘要 | 可选文本。展示时受长度预算限制 |

还支持 `id`、`arxiv`、`method` 和 `experiments` 四个别名。生产端统一导出标准名。未知顶层字段会触发错误，不能直接附加 `repo_url`、`license` 或 `quality_score`。在片段对象中自行增加的键也不会随 `CodeSnippet` 保存。

### A.3.2　标签选择

症状取自 `solarevo/autoresearch/regions.py`，区域取自 `solarevo/tools/protocol.py`。下表列出项目预设的关联方向。**这些关联是排查建议，程序仅分别校验两个枚举，不强制按表配对。**

| 诊断表现 | `symptoms` | 首先检查的 `regions` |
|---|---|---|
| 整体偏差 | `mean_bias` | `loss_head`、`norm_embed` |
| 平稳天气下功率水平不准 | `steady_sky_level` | `covariate_fusion`、`norm_embed` |
| 爬坡幅度失真 | `ramp_amplitude` | `loss_head`、`macro_topology` |
| 爬坡滞后 | `ramp_late` | `covariate_fusion` |
| 高出力时段偏差 | `peak_bias` | `loss_head` |
| 次日退化 | `day_two_decay` | `covariate_fusion`、`backbone_block` |
| 日周期残差 | `daily_residual` | `backbone_block`、`norm_embed` |
| 模型弱于输入提示 | `worse_than_hint` | `covariate_fusion` |
| 有效输入未被利用 | `unused_input` | `covariate_fusion` |
| 过拟合 | `overfitting` | `regularization_capacity` |
| 不同工况下的收益冲突 | `regime_conflict` | `macro_topology` |

### A.3.3　带代码的方法记录

以下是原创示例。把每条 JSON 对象压为一行后即可作为 JSONL 输入。这里用一个简单函数说明如何保存实现、描述接口和限定使用条件。该函数假设调用方已经检查权重范围及两路预测的单位。

```json
{
  "paper_id": "method_blend_v1",
  "title": "双路功率预测的凸组合",
  "method_text": "将同一时刻可获得、量纲一致的主干预测和外部提示按权重融合。先与直接使用提示和固定等权融合比较。",
  "symptoms": ["worse_than_hint"],
  "regions": ["covariate_fusion"],
  "code_snippets": [
    {
      "name": "blend_forecasts",
      "code": "def blend_forecasts(base, hint, weight):\n    correction_term = hint - base\n    return base + weight * correction_term"
    }
  ],
  "digest": "机制｜在主干与外部提示间做凸组合。\n试验｜两路形状均为 [B,P]，权重取 0 到 1，在模型内调用 blend_forecasts。先试固定等权。\n检查｜对齐预报时刻和单位。提示缺失时回退主干，按原指标比较两路单独预测。"
}
```

**代码能否被 Agent 使用，取决于三个环节。**

| 环节 | 实际行为 | 编库时的处理 |
|---|---|---|
| 保存 | `papers.data` 保留所有片段的名称和完整代码。建库不会执行代码 | 每段只保留理解算法所需的最小实现。记录依赖、张量形状与适用条件 |
| 搜索 | 全文索引收录片段名称，不收录代码正文和 `digest` | 把机制、常用检索词及限制写入 `method_text`。只出现在函数体内的 `correction_term` 无法通过该字段命中 |
| 展示 | 有可用的自定义摘要器时先用其输出，再用预写摘要，最后回退到抽取式摘要。仅回退路径会尝试附加首个片段的签名 | 需要 Agent 了解的函数名、输入输出、边界和对照实验要主动写进摘要。当前默认流程不会自动展示整段源码 |

**建议规范**　一篇论文的多个实现作为同一条记录的多个片段。当前生产端的来源校验仅支持 `kind=paper`。没有对应论文的独立算法先保留在工作目录中，记录真实来源和许可。后续如需支持独立方法记录或按代码正文召回，再单独评审来源类型、检索接口和索引扩展。

### A.3.4　来源与审核文件

使用 `paper_id` 连接论文来源，使用 `(paper_id, snippet_name)` 连接代码来源。同一记录内的片段名应唯一。对同一 arXiv 工作，生成的 `paper_id` 忽略末尾版本号，`arxiv_id` 与出处保留具体版本。已有显式 ID 优先。合并预印本和正式版时，核实作者、方法及版本差异，保留一个稳定 ID。更新原文或代码时同时更新版本、范围和校验值。

| 文件 | 建议字段 | 用途 |
|---|---|---|
| `sources.jsonl` 的论文条目 | `paper_id`、`title`、`year`、`source_url`、`revision`、`evidence`、`cites` | 定位原文版本、章节、页码或表格。存在库内引用时另填 `citation_source`、`citation_evidence`，追溯至引用方 |
| 同一来源行的 `snippet` 或 `snippets` | `snippet_name`、`sha256`、`source_url`、`commit`、`path`、`lines`、`license`、`attribution`、`changes` | 固定代码提交，区分原样摘录、改写和自研。保存分发条件和变更说明 |
| `reviews.jsonl` 的自动检查 | `paper_id`、`content_hash`、`status`、`checks`、`review_scope` | 新记录顶层状态始终为 `automated_checks_only`。未跑的测试记录为 `not_run`。历史 `pilot_checked` 仅保留原范围 |
| 同一检查行的 `human_review` | `sha256`、`status`、`reviewer`、`reviewed_at`、`notes` | 工具只生成 `pending`。复核者写明依据、限制和结论。正式版要求每篇 `approved`，且论文与完整来源的联合指纹匹配 |

**生产端已实现**　[来源与复核操作](provenance.md)说明如何生成待审记录。证据字段拒绝常见纯占位值。论文、标签、引用、来源证据或代码授权发生变化时，旧的人工决定失效。指纹用于检出变更，无法证明签署人身份或代替专家判断。未通过的记录留在工作目录，移出发布语料时同步维护引用和评测用例。

建议分开记录语法、依赖、输入输出、前向传播、梯度、L1 和未来信息泄漏检查，每项使用 `pass`、`fail`、`not_run` 或 `not_applicable`。若来源或分发条件未核清，暂不随包交付对应代码。对外部实现先做静态复核，在隔离环境中按需测试。可导入或可运行都不足以证明适用某个模型或能提高预测分数。

<a id="a4"></a>

## A.4　SQLite 表结构与写入规则

### A.4.1　数据字典

**现有实现**　建表语句集中在 `solarevo/paper_rag/store.py` 的 `_TABLES`。下表列出应用维护的四张普通表和一张 FTS5 虚拟表，省略 SQLite 自动生成的内部表。`PK` 表示主键，`NN` 表示建表语句显式声明了 `NOT NULL`。

| 表 | 列和约束 | 用途与关系 |
|---|---|---|
| `meta` | `key TEXT PK`，`value TEXT NN` | `schema_version` 当前值为字符串 `"1"`，用于判定读写兼容性 |
| `papers` | `paper_id TEXT PK`，`title TEXT NN`，`year INTEGER`，`content_hash TEXT NN`，`data TEXT NN` | 每个 ID 一行。`data` 保存完整的标准化 Paper JSON，`get()` 从此列重建对象 |
| `papers_fts` | `paper_id UNINDEXED`，`title`，`abstract`，`method`，`extra`，`tags` | FTS5 虚拟表。建库器按一篇一行维护，`paper_id` 用于回查，无独立唯一约束 |
| `citation_edges` | `src TEXT NN`，`dst TEXT NN`，联合主键 `(src, dst)`，`WITHOUT ROWID` | 每条边表示 `src` 引用了 `dst`。索引 `citation_edges_dst(dst, src)` 支持反向查询 |
| `digests` | `paper_id TEXT PK`，`text TEXT NN` | 每篇零或一条预写摘要。仅在 `digest` 非空时写入 |

以样库中的 `timexer` 为例，同一个 ID 关联以下数据。引用的两个方向通过同一张表查询。

```text
papers.paper_id = timexer
├── papers.data             一份完整 JSON，可还原 Paper
├── papers_fts.paper_id     一条全文索引，负责关键词召回
├── digests.paper_id        一条预写摘要，供选中后展示
├── citation_edges.src      八条出边，其中一条为 timexer → patchtst
└── citation_edges.dst      两条入边，分别为 cora → timexer、exo_dropout → timexer
```

**一致性边界**　表之间没有声明外键、级联删除或同步触发器。`data` 使用普通文本列，JSON 结构和枚举由 Python 校验。直接修改一张表可能造成正文、全文索引、摘要和引用关系相互矛盾。即使 `PRAGMA integrity_check` 返回 `ok`，也仍需做跨表核对。修订内容时修改源记录，再调用建库器。

### A.4.2　增量更新与删除

`build_kb()` 先加载、校验整批来源，再打开目标数据库。对标准化后的 `Paper.to_mapping()` 按键排序并序列化，取 SHA-256 十六进制结果的前 16 位作为 `content_hash`。该值用于识别内容变化。发布文件另记完整校验值。

| 情况 | 建库器行为 | 维护注意事项 |
|---|---|---|
| ID 首次出现 | 新增主记录、全文索引、出边和可选摘要 | 保持 ID 跨版本稳定，避免同一论文因改名重复入库 |
| 同 ID、同指纹 | 计入 `unchanged`，跳过写入 | 若只改了分词器或索引生成逻辑，建议全新建库 |
| 同 ID、不同指纹 | 在数据库事务中删除旧记录及其派生数据，再写入新内容 | 其他论文指向该 ID 的入边继续保留 |
| 同一批输入出现相同 ID | 加载阶段报错 | 即使两条内容一致，也应在生产端去重 |
| 旧 ID 未出现在本次输入 | 默认保留，传入 `--prune` 时移除 | 仅在传入完整语料快照时使用 `--prune`。增量补丁不能代表全部存量 |

例如，A 引用 B，后续只传 A 并启用 `--prune`。B 会被删除，A 的出边仍在。构建报告中的 `edges` 统计全部边，此时为 1。运行库 `stats()` 的 `edges` 只统计目标存在的边，此时为 0，`dangling_edges` 为 1。`cites("A")` 只返回可在库内查到的目标。补齐 B 后无需重写 A。

### A.4.3　可选向量

基础版本只依赖 SQLite FTS5。启用语义检索时，由生产端预先计算向量，`build-paper-kb` 负责导入。`--embeddings` 接收论文矩阵和 ID 列表，`--symptom-embeddings` 接收症状矩阵和 ID 列表。每个参数都先传 `.npy`，再传 `.json`。

| 数据 | 现有校验 | 建议发布前追加的校验 |
|---|---|---|
| 论文矩阵 `[N,D]` | 二维、行数与 ID 数一致、ID 不重复、数值有限。建库只要求至少一个 ID 与论文库相交 | 全量向量版本应逐行核对 ID 与编码输入的一致性，ID 集合与发布论文集合相等，排除零向量和已过期向量 |
| 症状矩阵 `[S,D]` | 症状名符合枚举，需要论文向量且维度相同 | 与论文使用同一模型、版本及兼容编码方式。记录查询模板、归一化方式与缺失症状 |
| 文件组 | 当前实现会在打开运行库时尝试加载向量，加载异常时可能退回关键词检索 | 在目标机器上确认 `paper_vectors`、`symptom_vectors` 与清单一致，不能仅检查文件存在 |

**发布风险**　SQLite 事务先提交，向量文件随后复制和校验。向量校验失败时，数据库可能已经更新。在旧输出目录中省略向量参数，也可能继续加载旧文件。正式发版在新的空目录中构建，任何步骤失败都保留上一版服务，修复输入后重新生成整个候选版本。

<a id="a5"></a>

## A.5　检索、提示与反馈

### A.5.1　从症状到提示

1. `ResearchContext` 根据开局诊断、结构冲突、区域饱和或试验受挫请求知识。没有症状时，`PaSaHints.request()` 不返回新内容。
2. `queries.py` 将每个症状映射到多组检索词，并把症状名加入各组。`textnorm.py` 拆分英文标识符，对中文生成相邻双字词。FTS5 只检索经过处理的索引列。
3. `OfflineCrawler` 默认按症状融合各组 BM25 排名与可用的向量排名，第一轮保留至多 15 篇。再从排名靠前的候选出发，沿引用及被引关系扩展，必要时补入向量近邻。
4. `PaSaHints` 按症状轮流选择论文，同一 episode 去重。默认每次最多 2 篇，每个 episode 最多 3 次成功返回新内容。每篇展示预算约 250 token，包含标题和模型区域，按字符估算。入库正文无此长度限制。
5. 结果以 `<external_hints>` 注入提示。原始轨迹的 `segments[].external_hints_meta` 记录触发原因、症状、论文 ID、检索方式、跳数与摘要来源。默认导出 SFT 时剥离提示块，并检查生成内容中的引用泄漏。

| FTS5 列 | `title` | `abstract` | `method` | `extra` | `tags` |
|---|---:|---:|---:|---:|---:|
| BM25 列权重 | 5.0 | 2.0 | 1.0 | 0.5 | 3.0 |
| 输入 | 标题 | 摘要 | 方法正文 | 实验文字、片段名称 | 症状、模型区域 |

列权重用于单次全文搜索。最终排名还受多组查询、引用扩展、可选向量及历史反馈影响。`PaperKB.search()` 的单次结果和 `PaSaHints.request()` 的最终返回可能不同。

### A.5.2　反馈隔离与解释

运行时 `PaperKB` 使用 `mode=ro` 打开 SQLite。`paper_outcomes` 控制同目录下独立的 `paper_outcomes.jsonl`。`EpisodeConfig` 的缺省值为 `read`，仓库示例 `configs/episode_m6_deepseek.yaml` 设为 `write`。首次验收建议显式使用 `"off"`。

| 模式 | 读取既有结果参与排序 | 追加本次结果 | 适合场景 |
|---|---|---|---|
| `off` | 否 | 否 | 首次接入、固定版本对照、独立复现 |
| `read` | 是 | 否 | 用冻结的训练域反馈重放排序 |
| `write` | 是 | 是 | 训练域内积累实验记录，目录需可写 |

只有 `held_in` 和 `train` 可启用读写，其他划分强制关闭。建议给每个知识库版本和实验组分配独立工作副本，发布包不混入后续运行产生的反馈。若使用冻结反馈，另记其版本和完整校验值。

对有分数的非 HPO 试验，系统将超出噪声范围的边际收益平均分给当时展示的条目，保留负值。噪声范围内按 0 计算，未评分的失败不分配。正收益记录的 `patch_summary` 来自截断的试验假设。**记录能说明某次试验展示了什么，不能单独证明 Agent 采纳了某个片段或该论文带来了收益。**

<a id="a6"></a>

## A.6　重建、查询与一致性检查

### A.6.1　从样库语料重建

沿用 A.1 的环境变量，仍在 SolarEvo 根目录执行。下面的命令生成临时候选目录，不覆盖正在使用的样库。`check` 会核对语料和检索用例。若更换语料，需同步维护对应的验收用例和来源文件。

```bash
CANDIDATE="$(mktemp -d)"
export KB="$CANDIDATE/kb"
python -m solarevo.cli build-paper-kb "$SRC/data/papers" --out "$KB"
python -m solarevo.cli check-paper-kb "$KB"
python "$SRC/scripts/kb.py" check --kb "$KB" --papers "$SRC/data/papers" \
  --cases "$SRC/evaluation/catalog30.json" --strict --report "$CANDIDATE/verification.json"
```

首次从空目录构建这批样本，预期 `added=30`。对同一目录和未改动的来源再次建库，预期 `unchanged=30`。若正式语料引入新的方法记录，报告数值应与该版清单核对，不能沿用样库数量。

### A.6.2　通过项目接口读取

在 SolarEvo 根目录执行。以下代码同时查看论文对象、双向引用、直接关键词检索和最终提示，便于定位结果差异。

```bash
python - <<'PY'
import os
from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import load_hint_source

source = load_hint_source(os.environ["KB"], outcomes="off")
try:
    kb = source.kb
    print(kb.stats())
    paper = kb.get("timexer")
    if paper is None:
        raise ValueError("样库中缺少 timexer")
    print(paper.title, [s.name for s in paper.code_snippets])
    print(kb.cites(paper.paper_id), kb.cited_by(paper.paper_id))
    print(kb.search(["cross attention"], limit=2))
    source.reset()
    result = source.request("start", [Symptom.RAMP_LATE])
    if result is None:
        raise ValueError("爬坡滞后未召回候选")
    print([item["id"] for item in result.meta["items"]])
    print(result.text)
finally:
    source.close()
PY
```

### A.6.3　只读 SQL 核对

如已安装 SQLite 命令行，执行以下检查。所有查询均为只读。首项应为 `ok`，版本应为 `1`。其余行返回异常计数，样库全为 0。库外引用的依据可保留在来源档案中，打包前须从 `Paper.cites` 移除相应目标或补入已审核的论文。

```bash
sqlite3 -readonly "$KB/papers.sqlite" <<'SQL'
PRAGMA integrity_check;
SELECT 'schema_version', value FROM meta WHERE key = 'schema_version';
SELECT 'missing_or_duplicate_fts', COUNT(*) FROM (
  SELECT p.paper_id FROM papers p
  LEFT JOIN papers_fts f ON p.paper_id = f.paper_id
  GROUP BY p.paper_id HAVING COUNT(f.rowid) <> 1
);
SELECT 'orphan_fts', COUNT(*) FROM papers_fts f
  LEFT JOIN papers p ON p.paper_id = f.paper_id WHERE p.paper_id IS NULL;
SELECT 'orphan_digest', COUNT(*) FROM digests d
  LEFT JOIN papers p ON p.paper_id = d.paper_id WHERE p.paper_id IS NULL;
SELECT 'missing_source', COUNT(*) FROM citation_edges e
  LEFT JOIN papers p ON p.paper_id = e.src WHERE p.paper_id IS NULL;
SELECT 'dangling_target', COUNT(*) FROM citation_edges e
  LEFT JOIN papers p ON p.paper_id = e.dst WHERE p.paper_id IS NULL;
SQL
```

这些查询核对物理完整性和记录关联。还应使用 `load_papers()` 与 `kb.get()` 逐条对比规范化对象，并核对 `kb.stored_digest()`、实际提示文本及预期检索结果。命令行 `check-paper-kb` 的 `matching` 是各词组并集的命中数，每个症状上限 100。即使某症状无命中，命令也可能返回成功。

<a id="a7"></a>

## A.7　验收、发布与回滚

### A.7.1　建议验收清单

| 检查项 | 建议放行条件 | 失败时优先定位 |
|---|---|---|
| 语料与来源 | 标准记录全部可解析，ID 唯一，来源和片段授权可追溯，审核版本与当前内容一致 | 对照文件名、行号、来源版本和内容指纹 |
| 数据完整性 | 结构版本兼容，每条主记录有且仅有一条全文索引和可完整展示的摘要，发布包零悬空引用 | 查重复 ID、删除范围、全量输入是否齐全 |
| 代码片段 | 回读内容与审核版本一致。声明已通过的测试有记录，关键接口和限制在提示预算内可见 | 区分代码未保存、名称未被检索、预写摘要遗漏三种情况 |
| 可选向量 | 矩阵、ID 顺序、编码版本和目标机加载数量一致 | 查过期文件、缺失 ID、向量维度和加载警告 |
| 检索与提示 | 每个目标症状有独立用例。分别记录首项命中、前两项至少一次命中及前两项相关结果占比 | 分别看标签、全文、向量、二跳候选和摘要截断 |
| 反馈与轨迹 | `off` 不追加反馈，评测划分隔离，默认 SFT 导出不保留提示块 | 查配置覆盖、工作副本、原始轨迹元数据和导出选项 |

**样库实测**　[30 篇](../reports/catalog30.json)有 55 条库内引用、9 篇无库内连接。默认前两项均来自第一跳。[10 篇](../reports/v0.1.0/verification.json)有 9 条库内引用和 3 段项目原创代码。两套库均无悬空引用，以下为无向量结果。

| 语料 | 默认首位命中 | 默认前二至少一篇命中 | 去标签首位命中 | 去标签前二至少一篇命中 | 默认符合预设的位置数 / 现有标注上限 |
|---|---:|---:|---:|---:|---:|
| 30 篇 | 11/11 | 11/11 | 11/11 | 11/11 | 22/22 |
| 10 篇 | 11/11 | 11/11 | 9/11 | 10/11 | 16/16 |

**如何读这些数字**　现有 `top_two` 直接输入症状枚举，用例的 `example` 文本没有参与检索。10 篇库有 6 类症状各只接受 1 篇，因此报告的 `accepted_slots=16`、`total_slots=22` 已达到当前标注上限 `Σ min(2, |accept|) = 16`。上表最后一列只说明覆盖了多少已标答案。检索命中无法验证摘要正确性。当前去标签对照固定向量，只移除症状和区域标签。历史 30 篇包中的验收脚本只适合原无向量样库。

**建议规范**　分开报告以下三种检验，后两项仍待开展。

1. **回归。** 保留两套历史用例，逐症状检查前两位、提示截断、引用与多轮去重。新加入的调参论文需说明服务的现有症状，并补充相应对照。
2. **独立相关性。** 在调整标签前冻结一批未参与编库的诊断，记录运行时实际给出的症状集合。独立评审者查看脱敏诊断和候选依据，隐藏检索排名与标签，逐项判断是否可行动。包含同期反演、输入在预测时不可得等反例，允许无合适论文。分开报告有答案时的首位与前二命中、无答案时的误提示率，并保留去标签对照。现有 `check` 只覆盖第一项。
3. **实验收益。** 固定站点、划分、模型、种子和预算，关闭反馈，对照无库与有库两组。记录首个有效 L2 所需步数、预算内无有效 L2 的比例、确认后收益、退化率及新增提示 token。涉及交付的结论再按项目协议做 L3 复核。

### A.7.2　版本切换

**生产端已实现**　`package` 对所有新包拦截已知草稿模板、占位证据和悬空引用，要求用例前两位至少一次命中。`vX.Y.Z-rc1`、`vX.Y.Z-rebuilt` 等带后缀的包用于候选验证和历史复现。无后缀的 `vX.Y.Z` 逐篇要求 A.3.4 的人工复核。`--strict` 是首版格式和检索回归的附加检查，不能代替人工复核。历史包仍可原样验证。

1. **冻结输入。** 记录 SolarEvo 提交、语料版本、来源及审核文件。为本次交付分配独立的 `release_id`。它与 `meta.schema_version` 分别标识数据发布版本和数据库结构版本。
2. **全量构建。** 在新目录生成 SQLite 和本版需要的向量。保存构建报告，执行 A.6，复核与上一版相比新增、移除及排序变化的原因。
3. **生成清单。** 建议 `manifest.json` 保存 `release_id`、`solarevo_commit`、`schema_version`、`source_sha256`、`counts`、`embedding_model`、`embedding_revision`、`files` 和 `verification_report`。`files` 逐项记录相对路径、字节数和 SHA-256。无向量时模型信息填 `null`，清单与报告放在 `kb/` 外。
4. **离线交付。** 在目标环境核对校验值，复跑已知症状，确认实际加载的检索模式。正在运行的 episode 继续使用原目录。新 episode 将 `paper_kb` 切换到新版本目录，并记录所用发布号。
5. **回滚。** 若出现版本不兼容、向量意外缺失或核心用例退化，恢复上一版目录和对应的反馈策略。保留失败版本及报告用于排查。不要把新版本的反馈直接追加到旧版本。

### A.7.3　后续扩展顺序

先从新增候选中逐领域选少量有证据的论文，优先补足调参对照，再做独立标注与有库、无库实验。代码片段另看能否帮助 Agent 生成可通过 L1 的补丁。关键词检索持续漏掉同义表达时再比较向量检索的收益。等到多团队并行审核、原始材料独立查询或跨项目发布成为实际需求，再评估独立管理库。保持 `Paper` 与 `paper_kb` 接口稳定。

<a id="a8"></a>

## A.8　维护入口

以下路径相对于 SolarEvo 仓库根目录，行号以 `96b2c2e` 为准。

| 维护问题 | 文件及入口 |
|---|---|
| 可接收哪些字段，如何解析代码 | `solarevo/paper_rag/schema.py` 第 32、68、115、165、216 行 |
| 表、更新、只读查询与版本号 | `solarevo/paper_rag/store.py` 第 28、64、136、176、205 行 |
| 分词、症状映射、排名和向量 | `solarevo/paper_rag/textnorm.py`、`queries.py`、`crawler.py`、`dense.py` |
| 摘要优先级与长度 | `solarevo/paper_rag/digest.py` 第 53、79、124 行，`hints.py` 第 39 行 |
| 目录识别、召回和实验记录 | `solarevo/paper_rag/pasa.py` 第 37、78、104、131 行，`outcomes.py` 第 27 行 |
| 命令行与 episode 接入 | `solarevo/cli.py` 第 62、212、237 行，`solarevo/episode.py` 第 162、332 行 |
| 展示、收益归因和训练样本处理 | `solarevo/autoresearch/research_context.py` 第 97、147 行，`solarevo/runtime/sft_export.py` 第 80 行 |
| 仓库回归测试 | `tests/test_paper_kb.py`、`tests/test_pasa_hints.py`、`tests/test_paper_rag.py` |

30 篇样库对应的[标准语料](../data/papers/)、[参考笔记](../data/references/)和[检索结果](../reports/catalog30.json)随分支提供。按[复现说明](reproduction.md)重建后，可在输出目录打开 `catalog30/preview.html` 离线查看。
