# 论文来源和自动检查记录

一篇论文有三个关联对象。SolarEvo 从 Paper 读取语料，维护者在 `sources.jsonl` 填写可核查的出处和依据，`review` 根据本次语料和实际执行的检查生成 `reviews.jsonl`。每个文件以 `paper_id` 关联，元数据单独放在论文输入目录之外。

## 复核首批 10 篇

在项目根目录执行。历史 [sources.jsonl](../data/metadata/sources.jsonl) 和 [reviews.jsonl](../data/metadata/reviews.jsonl) 对应 [seed10.jsonl](../data/seed10/seed10.jsonl)。`data/papers/` 的 30 篇语料范围不同，不能复用这份 10 篇的来源清单作为完整证据。

30 篇候选库请使用 [独立的来源及检查记录](../data/catalog30-metadata/)。运行 `python scripts/catalog_sources.py --out build/catalog-notes` 可从三份历史 Markdown 手记重新提取，随后用 `python scripts/kb.py check-metadata --papers data/papers --metadata build/catalog-notes` 验证。这个迁移脚本只识别三份手记的既有版式。

```bash
python scripts/kb.py check-metadata --papers data/seed10 --metadata data/metadata

RUN_DIR="$(mktemp -d)"
python scripts/kb.py review --papers data/seed10 \
  --sources data/metadata/sources.jsonl --out "$RUN_DIR/metadata"
python scripts/kb.py check-metadata --papers data/seed10 --metadata "$RUN_DIR/metadata"
```

第一条命令只核对历史记录，报告中 `tested_snippets=3` 表示原记录记载了三次示例检查。第二条命令默认不执行动态检查，因此这次生成的记录显示 `tested_snippets=0`。可重复运行第三条命令检查产物。生成过程先写入临时目录，回读通过后发布到新路径，遇到已存在的路径会停止。

## 填写来源清单

每行一个 UTF-8 JSON 对象。下表列出人工维护项，可直接参照首批来源文件。

| 字段 | 内容及检查 |
|---|---|
| `paper_id`、`title`、`year`、`cites` | 与加载后的 Paper 完全一致，年份未知填 `null`，无引用填 `[]`。引用顺序与 Paper 一致，所有被引 ID 必须在本批中出现 |
| `source_url` | 无凭据的 HTTPS 链接。使用 arXiv 链接时核对已有的 `arxiv_id` |
| `evidence` | 注明页码或章节、原文支持的要点和应用边界。此字段和 `citation_evidence` 拒绝“待补充”“待核实”“TODO”等纯占位值 |
| `citation_source`、`citation_evidence` | 有引用时必填。给出参考文献所在页的 HTTPS 链接，并标明页码、编号或被引工作，方便逐项核查 |
| `kind`、`topic`、`domain`、`revision`、`year_basis` | 可保留主题、版本、年份依据等信息。如填 `kind`，取值为 `paper` |
| `snippet` 或 `snippets` | 无代码时省略。单段可用对象，多段用对象数组。可由下方的 `--snippets` 关联生成 |

来源清单、检查记录和 Paper 必须覆盖相同 ID 集合，重复、遗漏或多余记录均会报错。离线检查可以验证字段、关联和哈希，无法判定文献论述是否真实、链接是否仍可访问或许可是否适合分发。正式发布前需由维护者核对原文、引用与授权。

<a id="approval"></a>

## 正式版的人工复核

`package --version vX.Y.Z` 要求每篇都有通过的人工复核记录。带后缀的候选包如 `v0.1.1-rc1` 可先用自动检查做回归。历史包及其原始记录保持不变，`verify-package` 仍可核对文件完整性。

1. 先改写三行草稿，核实来源和引用。在 `sources.jsonl` 里保留原文版本、页码或表号。若使用高引作为入选理由，同时记下被引数、来源链接、查询日期和同领域比较口径。可加 `impact` 对象保存这些信息，计数未知时写 `null`。此对象是维护建议，现有程序不自动查证。
2. 在新的输出目录生成待审记录。下面沿用 10 篇语料说明命令，不改写历史文件。

```bash
RUN="$(mktemp -d)"
python scripts/kb.py review --papers data/seed10 --sources data/metadata/sources.jsonl \
  --out "$RUN/metadata" --prepare-approvals
```

3. 逐篇打开 `$RUN/metadata/reviews.jsonl`，只编辑对应行的 `human_review`。初始 `status` 为 `pending`。核对原文与适用边界后，填写 `reviewer`（可追溯的评审人标识）、`reviewed_at`（`YYYY-MM-DD`，不得晚于复核当天）和 `notes`（证据位置、适用条件及限制）。通过时将嵌套的 `status` 改为 `approved`。保留原 `sha256` 和顶层的 `automated_checks_only`。未通过的论文留在暂存区，修订后复核。
4. 运行以下命令。刚生成的待审记录将按预期失败。全部通过后才能打正式包。

```bash
python scripts/kb.py check-metadata --papers data/seed10 --metadata "$RUN/metadata" --require-approval
```

`human_review.sha256` 由标准化的 `Paper` 和合并代码来源后的整条 `sources.jsonl` 记录共同计算。任一发生变化，都要重新生成待审记录并核对变更。指纹用于识别过期意见，无法认证评审人身份。请通过版本记录追踪实际复核过程。`review` 不会自动把任何论文标成已通过。

## 关联提取的代码并复测

示例使用 [三个项目内置函数](snippets.md)。项目环境安装 PyTorch 后可执行以下命令。只做关联时，去掉 `--test-examples`。

```bash
RUN_DIR="$(mktemp -d)"
python scripts/kb.py extract-code --manifest configs/snippets.example.json \
  --papers data/seed10 --out "$RUN_DIR/extracted"
python scripts/kb.py review --papers "$RUN_DIR/extracted/papers" \
  --sources data/metadata/sources.jsonl \
  --snippets "$RUN_DIR/extracted/metadata/snippets.jsonl" \
  --test-examples --out "$RUN_DIR/metadata"
python scripts/kb.py check-metadata --papers "$RUN_DIR/extracted/papers" \
  --metadata "$RUN_DIR/metadata"
```

`--snippets` 以 `paper_id` 和 `snippet_name` 合并来源，保留原来的备注，拒绝重复行或与现有字段冲突的记录。每条片段的 `sha256` 对应 Paper 中代码字符串的 UTF-8 字节。`file_sha256` 对应提取时的源文件，检查元数据时仅校验其格式。若代码已修改，应使用新版本的来源清单。

只有论文 ID、函数名和代码均与三个内置示例之一相符时，才允许使用 `external_code=false`、`kind=original_example` 或 `license=LOCAL-ORIGINAL`。其他代码必须提供 `source_url` 和明确的 `license`。来源可用无凭据的 HTTPS 链接，也可用 `local:目录/文件.py` 表示本地相对路径。提取阶段的 `UNREVIEWED` 等占位值需核对授权后才能进入这一环节。

`--test-examples` 要求三段内置示例全部在场，先逐字匹配，再运行本项目中的函数。语料中的代码不会被导入或执行。未运行的示例不会获得测试通过标记。多段代码的论文用 `snippet_names` 记录完整名称清单，动态检查只对应 `snippet_name` 指定的内置示例。

## 读取结果

- `status=automated_checks_only` 表示仅做自动检查。历史的 `pilot_checked` 可回读，新生成记录不会继承既有的人工复核声明。
- `content_hash` 按 SolarEvo 的 `Paper.content_hash()` 计算。修改标题、摘要、正文、标签、引用或片段后，需要重新生成记录。
- `estimated_tokens` 使用上游 `DigestWriter` 渲染后估算。`digest_complete=truncated` 表示默认预算下的文本有截断，应检查摘要长度。该字段不评价摘要质量。
- `checks` 包含结构、库内引用和摘要长度检查。可选 CPU 检查覆盖语法、前向、梯度和非法输入，并记录 PyTorch 版本。`PV_model_L1` 和 `PV_training` 均为 `not_run`，这些命令不执行光伏模型训练。
