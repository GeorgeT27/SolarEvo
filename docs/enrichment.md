# 从候选语料筛选可复核的知识记录

`enrich` 接收结构化 JSONL、带 YAML 头的 Markdown，或顶层包含这些文件的目录。它用本地规则补充缺失的标签与摘要，保留人工整理的字段，输出独立的筛选报告。此过程无需联网或大模型。请先把 PDF、网页和纯文本交给 [采集与解析工具](ingestion.md)。

## 复现首批 10 篇的筛选

从项目根目录运行，使用已配置的 Python 3.11+ 环境，SolarEvo 源码放在相邻目录。

```bash
PYTHONPATH=src:../SolarEvo python -m solarevo_kb enrich data/papers \
  --config configs/enrich.json \
  --ids pv_post solar_emos autopv issued_profile_residual weather_ensemble \
        timexer autoformer patchtst dlinear dilate \
  --prune-cites \
  --out build/sample/papers.jsonl \
  --report build/sample/report.json
```

用仓库中的 30 篇候选记录执行后，输出应有 10 条记录和 9 条库内引文，报告中列出 20 个落选 ID。这一步只选择论文和整理引文，最终种子库另有三个自编代码示例及其摘要补充。程序接口 `select_papers(papers, ids)` 严格按给定次序输出 `Paper` 列表，删除指向选集外的边，遇到重复或缺失 ID 时抛出 `ValueError`。

## 常用筛选条件

| 参数 | 处理逻辑 |
|---|---|
| `--ids ID ...` | 按指定顺序选取。未指定时按输入顺序保留，目录按文件名排序 |
| `--min-year 2021 --max-year 2024` | 区间包含两个端点。指定任一界限后，缺少年份的记录会被排除 |
| `--symptoms ramp_late unused_input` | 使用保留或推断的最终标签，命中任意一项即可。不同类型筛选条件共同生效 |
| `--prune-cites` | 所有筛选完成后，仅保留选中记录之间的边。默认保留库外引文并在报告中列出 |
| `--replace-tags` | 按规则重新推断症状和模型区域，可能清空无证据的原标签。默认只补空字段 |
| `--replace-digest` | 用待审摘录替换原摘要。默认保留非空摘要，并检查是否会被 SolarEvo 裁剪 |

`--out` 应为新的 `.jsonl` 文件。语料和报告不能指向输入，也不能相互覆盖。重复执行会按文件替换原有输出。请将输出放在输入目录外，避免下次把上次的结果当成新来源。选集为空或输入冲突会报错，原有输出文件仍可能存在，自动化任务应检查退出码。

## 去重与版本冲突

判重依据是 `paper_id`、规范化标题、忽略版本尾缀的 arXiv 编号。标题会做 Unicode 规范化、驼峰拆分、转小写与标点归一化。若仅 ID 或标题表现形式有差别，其他字段完全相同，仅保留首次出现的 ID，同步更新引文目标并去掉自引用和重复边。`--ids` 中的别名也会按此规则映射，映射后的 ID 需唯一。

若 ID 相同而正文不同、同名论文来自不同来源，或同一个 arXiv 号出现多个版本，程序拒绝擅自选取最新版。错误指出双方位置，需要人工核对后再运行。此处未使用语义相似度合并论文。

## 分类与摘要

分类词表直接复用 SolarEvo 的 `SYMPTOM_QUERIES`。[配置文件](../configs/enrich.json) 允许用 `extra_terms` 补充中英文词组。相同词组在同一症状下只计一次，标题权重 3，方法或摘要权重 2。按总分降序、症状名称升序打破同分。默认 `min_score=2`、`max_tags=2`，可以在配置文件中修改。没有命中则保持空标签。模型区域按 `SYMPTOM_REGIONS` 取并集。这些分数表示词项证据，不能解释为预测准确率。

生成摘要时优先从方法正文中截取一句与症状词组最相关的原文，方法为空时取摘要。配套的“试验”和“检查”仅标注待办。生成内容连同标题和区域按 SolarEvo 的 250 token 估算预算裁剪。正式发布前请复核原始来源与适用条件，避免把方法摘录当成在光伏站点上验证过的结果。

`check --strict` 和所有 `package` 命令都会拦截该模板，改写其中一行仍会被拦截。逐项写清原文支持的机制、建议做的对照试验和需要排查的风险，再按[正式版复核说明](provenance.md#approval)记录依据。工具只识别常见占位写法，不能判断改写是否忠实。

审计报告按 ID 存放在 `papers` 下。`evidence` 可查看命中字段、词组及分值，`symptoms_source`、`regions_source` 和 `digest_source` 说明字段来源，`digest_clipped` 标记展示截断，`out_of_subset_cites` 记录选集外目标。`input_hash` 与 `output_hash` 可用于识别发生变化的记录。报告中的源文件名与行号用于本机复核，在外发前应检查路径是否包含私有信息。
