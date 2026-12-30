# 复现、验收与版本维护

## 构建入口

本分支提供结构化语料、配置和回归基线。运行 [复现脚本](../scripts/reproduce.py) 可重建 30 篇候选库和 10 篇试点库，12 篇调参候选库使用[单独的重建流程](../reports/tuning12/README.md#使用与复现)。数据格式与发布规范见[设计附录](SolarEvo-Appendix-A-KB-Design.md)。

| 操作 | 实现 |
|---|---|
| 首批筛选、示例和来源 | [筛选配置](../configs/seed10.json) 固定选取顺序和片段说明。[示例代码](../src/solarevo_kb/example_snippets.py) 经 [提取清单](../configs/snippets.example.json) 校验，运行 `review` 记录本次检查 |
| 建库和核验 | [builder.py](../src/solarevo_kb/builder.py) 调用 SolarEvo 建库。[verification.py](../src/solarevo_kb/verification.py) 核对主表、FTS5、摘要和引文，执行默认与去标签检索 |
| 模拟 episode | [smoke_episode.py](../scripts/smoke_episode.py) 调用 [隔离测试](../src/solarevo_kb/smoke.py)，核对提示注入、SFT 导出、显式引用过滤及反馈隔离 |
| 生成发布清单和压缩包 | [release.py](../src/solarevo_kb/release.py) 统一生成、打包并核验。输出文件排序固定，ZIP 时间固定，清单不依赖运行时钟 |
| 30 篇预览 | [render_catalog.py](../scripts/render_catalog.py) 重现这批论文的 HTML 页面。[catalog_sources.py](../scripts/catalog_sources.py) 从三份历史笔记提取证据和原始行号 |

原始输入包括手工整理的英文论文概括、中文方法摘要、标注、证据和候选答案。项目未保存完整论文 PDF、原作者仓库、模型权重或站点轨迹。历史复现以这些输入为起点。新材料由 `collect`、`parse` 和 `enrich` 生成草稿，需另行核验事实、许可和适用条件。内置示例为项目原创，不能据此声称复现了论文模型。

## 重建并判断结果

在项目根目录激活环境后执行。`RUN` 是本次创建的临时父目录。

```bash
RUN="$(mktemp -d)"
python scripts/reproduce.py --out "$RUN/replay" --with-vectors
cat "$RUN/replay/summary.json"
```

[复现脚本](../scripts/reproduce.py) 先用[冻结指纹](../configs/baseline.json)核对 15 个源文件。默认无需下载原版 ZIP。如在 `releases/` 放入任一历史 ZIP 或对应目录，须同时备齐两个原版 ZIP 及其解压目录，脚本将逐项核验。仅在需要锁定历史 SolarEvo 提交并确认其工作区干净时加 `--require-upstream`。随后从 [3 个输入文件](../configs/catalog.jsonl) 重建候选库，按 10 篇清单保留子集内引用，提取代码并重建摘要说明。历史审核结论保留在原处，本次测试只生成 `automated_checks_only` 记录。最后从新包中的语料再建一次库，复查同批输入二次写入是否全部为 `unchanged`。

| 输出 | 核对方式 |
|---|---|
| `catalog30/` | 30 条记录、55 条引用、无悬空。逐字段核对源记录，重建来源、审核文件和检索报告，校验 `preview.html` 的历史指纹 |
| `seed10.jsonl` 和 `metadata/` | 10 条记录、9 条引用、3 段原创代码。检查语料 SHA-256、来源和片段名，复测 CPU 前向、反向和非法输入 |
| `release/SolarEvo-KB-v0.1.0-rebuilt/` | 新库、语料、元数据、用例、报告、独立验收脚本和清单。相邻 ZIP 已逐文件比对 |
| `roundtrip/` | 仅用新包语料从零重建。再次写入时应有 10 条未变更，检索结果与原报告相同 |
| `vectors/`、`hybrid/` 和 `hybrid.json` | 可选 TF-IDF 实验。10 篇论文和 11 类症状共享 490 维词表，结果与无向量库分开记录 |

**如何解释文件差异**　脚本将重建的两个 SQLite 文件与历史哈希比较，并将结果写入 `summary.json`。行号顺序、FTS5 数据段和空闲页布局都可能影响文件哈希。跨 SQLite、压缩库或 Python 版本比较时，应同时检查数据库内容、测试和检索排名。

新包使用版本号 `v0.1.0-rebuilt`，增加了代码审计报告、来源字段、更新后的审核范围及验收脚本，因此 ZIP 的哈希会与首批原版不同。

## 单独构建、查询和发布

以下示例用历史 10 篇语料演示新一轮本地候选包。`review` 会实际运行示例测试。普通建库无需 PyTorch。实际新增论文时应同时修改本版的来源、审核和检索用例，独立保存新数据目录与版本号。保持历史基线不变。

```bash
RUN="$(mktemp -d)"
python scripts/kb.py build data/seed10 --out "$RUN/kb"
python scripts/kb.py check --kb "$RUN/kb" --papers data/seed10 \
  --cases evaluation/seed10.json --strict --report "$RUN/check.json"
python scripts/kb.py query --kb "$RUN/kb" --symptom ramp_late
python scripts/kb.py review --papers data/seed10 \
  --sources data/metadata/sources.jsonl --out "$RUN/metadata" --test-examples
python scripts/kb.py package --papers data/seed10 --metadata "$RUN/metadata" \
  --cases evaluation/seed10.json --version v0.1.1-rc1 --out "$RUN/release" --smoke --strict
PKG="$RUN/release/SolarEvo-KB-v0.1.1-rc1"
python scripts/kb.py verify-package "$PKG" --zip "$PKG.zip"
PYTHONPATH="${SOLAREVO_ROOT:-../SolarEvo}" python "$PKG/verify.py"
```

- `build` 在临时目录建库并验证，成功后切换到新的输出目录。`check` 默认检查存储和源数据，指定 `--cases` 后再检查回归，允许症状子集。`--strict` 必须给全套用例，额外检查三行摘要、已知草稿模板、零悬空和首版多轮行为。
- `package` 校验元数据、代码语法及来源、摘要、引用和检索结果。所有包都拦截已知草稿模板和占位证据，每个受测症状前两位至少有一项命中才可打包。无后缀版本 `vX.Y.Z` 还要求通过[逐篇人工复核](provenance.md#approval)。`--smoke` 使用当前上游测试夹具验证两类固定场景，适用于能够返回两条提示的库。它不启动真实 L1、L2 或模型训练。
- 要添加向量，先运行 `python scripts/kb.py embed data/seed10 --out "$RUN/vectors"`，然后在 `build` 或 `package` 后面加 `--vectors "$RUN/vectors"`。去标签对照保持向量不变。语料变动后重新生成两张矩阵。
- `verify-package` 比较清单的文件集合、大小和 SHA-256，可同时核对 ZIP 内容，不解压不执行其中的文件。校验值用于检测内容变化。来自其他人的包仍需通过可信渠道确认来源。随包 `verify.py` 依赖 SolarEvo，验证实际加载数量及检索结果。
- 切换版本只需要改下一次实验的 `paper_kb` 路径。若结果退化，恢复旧路径，按版本隔离 `paper_outcomes.jsonl`。不要向旧版本追加新版本产生的反馈。

## 读懂检索报告

`default` 是默认检索，`without_tags` 同时去掉症状和区域标签。`hit_at_1` 统计第一名被接受的症状数，`hit_at_2` 统计前两位至少有一项被接受的症状数。`accepted_slots` 的分母是症状数乘二，空位视为未命中。

在固定的 11 个症状上，两套库默认首项均命中 11 次。10 篇库实际返回 21 项，其中 16 项被接受，按总位置计为 16/22。去标签后为 12/22。30 篇库分别为 22/22 和 19/22。用例与编库过程有关，适合排查回归。衡量真实预测收益时，另设独立问题和同预算、同站点、同种子的有库与无库实验。
