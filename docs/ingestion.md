# 采集原始材料并离线解析

`collect` 按本地清单保存原始字节和来源索引，`parse` 读取缓存、核对 SHA-256 并导出 SolarEvo 的 `Paper` 记录。初次使用先按项目 README 准备 Python 环境及 SolarEvo，再从 SolarEvo-KB 根目录执行。下面的操作把产物放在新目录，不修改已发布的样库。

## 复现随项目保存的 30 篇语料

```bash
RUN_DIR="$(mktemp -d)"
python scripts/kb.py collect --manifest configs/catalog.jsonl --cache "$RUN_DIR/cache"
python scripts/kb.py parse --cache "$RUN_DIR/cache" --out "$RUN_DIR/staging/papers.jsonl"
python scripts/kb.py enrich "$RUN_DIR/staging/papers.jsonl" \
  --out "$RUN_DIR/curated/papers.jsonl" --report "$RUN_DIR/reports/enrichment.json"
```

`configs/catalog.jsonl` 固定了三个已整理源文件的路径和校验值。采集得到三份原始 JSONL，解析可逐篇还原 30 条记录的全部字段。此步骤从已保存的论文概括出发，不需要访问原文网站。再次执行第二条命令只需保留缓存。可运行 `PYTHONPATH=src python -m unittest discover -s tests -p 'test_ingest.py'` 检查整个过程。

## 增加一批材料

下面生成一份自编示例并在离线环境中导入。

```bash
RUN_DIR="$(mktemp -d)"
printf '%s\n' '摘要：试验不同天气条件下的组合预报。' '方法' '用已发布的辐照度预报给不同输出头分配权重。' '实验' '待检验。' > "$RUN_DIR/demo.txt"
echo '{"paper_id":"demo_gate","title":"天气门控示例","path":"demo.txt","regions":["macro_topology"]}' > "$RUN_DIR/sources.jsonl"
python scripts/kb.py collect --manifest "$RUN_DIR/sources.jsonl" --cache "$RUN_DIR/cache"
python scripts/kb.py parse --cache "$RUN_DIR/cache" --out "$RUN_DIR/staging/papers.jsonl"
```

来源清单为 UTF-8 JSONL，每行一个 JSON 对象。以下几种写法可以混用。

| 写法 | 行为 |
| --- | --- |
| `{"path":"../raw/single.pdf","paper_id":"study1","title":"标题"}` | 从清单文件所在目录解析相对路径。也支持绝对路径 |
| `{"path":"../raw/batch.jsonl"}` | 导入多篇标准记录。多篇文件不允许另附单篇覆盖字段 |
| `{"paper_id":"demo","title":"标题","abstract":"摘要内容"}` | 直接把标准记录作为输入。已含摘要或方法的记录不会因带有 arXiv ID 自动下载 |
| `{"paper_id":"sample","url":"https://example.org/article","format":"html"}` | 按明确指定的 HTTPS 地址取资料，需替换示意地址 |
| `{"paper_id":"timexer","arxiv_id":"2402.19072v1","title":"TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables"}` | 未指定路径、URL 或正文时按 arXiv ID 构造 PDF 地址。建议指定版本并提供论文标题 |

- `sha256` 可选，填入原始文件的 64 位十六进制校验值。建议把首次核实后的值写回清单。
- `source_url` 仅记录网页出处，适合已下载的本地文件。下载地址用 `url`。只使用没有凭据、临时签名或私有参数的公开链接。检查清单中的路径和网址后再运行。
- `format` 可明确指定为 `pdf`、`html`、`md`、`txt`、`json` 或 `jsonl`。文本使用 UTF-8。其他字段依照 SolarEvo 标准记录处理。单篇输入优先采用清单中的标题等元数据，已有论文 ID 不能冲突。
- 同一份清单中重复出现的相同输入会合并。不同来源或元数据指向完全相同的字节时会提示合并。若不同文件含有重复的 `paper_id`，解析会报错。更细的标题、arXiv ID 等去重见 `enrich`。

<a id="arxiv-pdf"></a>

## 从 arXiv 摘要候选获取原文

在线运行 `discover` 可得到含摘要的候选清单。这类记录没有 `path` 和 `url` 时，默认按内联记录导入。仓库内的 `manifest.jsonl` 和 `new.jsonl` 仅保留元数据，不含原始摘要。`--online` 只是允许联网。需要全文时，从含版本号的清单选取目标行，另开缓存目录。下面只取[这次检索](../reports/arxiv-20261228/README.md)的一篇用于试跑。

```bash
RUN="$(mktemp -d)"
head -n 1 reports/arxiv-20261228/new.jsonl > "$RUN/selected.jsonl"
python scripts/kb.py collect --manifest "$RUN/selected.jsonl" \
  --arxiv-pdf --online --cache "$RUN/pdf"
python scripts/kb.py parse --cache "$RUN/pdf" --out "$RUN/staging/papers.jsonl"
```

`--arxiv-pdf` 要求每行有合法的 `arxiv_id`。建议固定版本，例如 `2308.05566v1`。自动生成的 `paper_id` 为 `arxiv_2308.05566`，原始编号、PDF 地址和出处保留版本。已显式提供的 ID 沿用原值。若旧语料曾使用带版本的自动 ID，更新时请显式提供原 `paper_id` 或同步迁移引用和用例。

清单中的标题、摘要优先，方法与实验从 PDF 抽取。请用发现阶段的清单，避免同时提供 `path`、`url`、非 PDF 格式或已有方法、实验字段。失败时不会退回摘要。缓存命中后可省略 `--online`，也可直接离线 `parse`。若网络把域名解析到非公网网段，保留地址检查，改用已核对的本地 PDF，填写 `path`、`source_url` 和 `sha256`，省略 `--arxiv-pdf`。

## 联网选项和离线重放

采集默认不访问网络。需要首次下载时只在有网机上向 `collect` 追加 `--online`。HTTPS 仅支持标准端口，连接前检查地址及重定向。每个来源最多 32 MiB，下载请求超时参数为 30 秒。程序不遍历链接或下载网页依赖。

同一 URL 再次采集时优先复用当前索引中的缓存。主动刷新需要同时指定 `--online --refresh`。如果填写了 SHA-256，即使刷新也会校验。采集失败不会替换已有索引，可能留下未被当前索引引用的缓存文件。每批使用独立目录，避免不同清单互相覆盖。离线重放只需复制该批的 `index.jsonl` 与 `objects/` 再调用 `parse`。

| 文件 | 作用 |
| --- | --- |
| `cache/objects/<sha256>` | 按原始内容指纹保存的文件，无需原文件扩展名 |
| `cache/index.jsonl` | 每份来源的路径、网址、格式、校验值与单篇覆盖字段 |
| `cache/parsed.jsonl` | 最近一次成功解析的来源对应表，含论文 ID、原始校验值与标准记录的内容指纹 |
| `staging/papers.jsonl` | 标准记录草稿。输出路径必须在缓存目录外，成功重跑会替换同名文件 |

## 解析边界

HTML、纯文本、无 YAML 头的 Markdown 和 PDF 文字层用中英文节标题识别摘要、方法和实验。无法识别章节时可能把无标题的正文整体归入方法。PDF 使用 `pypdf`，不做 OCR、公式还原或多栏重排。遇到扫描件、加密 PDF、缺少标题或正文的记录会提示处理。PDF 元数据标题可能为空，建议在清单里填写核实后的标题。

带编号或 Markdown、HTML 二至六级标记的短标题，如 `2. PatchTST Model Architecture`，也可开启方法段。`Related Work` 和 `Future Work` 等标题结束当前段。PDF 或 HTML 生成的记录没有方法正文时，`parse` 会提示数量并在 `cache/parsed.jsonl` 写入 `"warning":"missing_method_text"`。有方法文本也可能漏段，仍需对照原文核实关键结论、基线与适用条件。

带 YAML 头的 Markdown 使用 SolarEvo 自带解析器，按其规则写标题、二级章节和 Python 代码块。代码仅作为文本存档。采集后应复核章节误切、摘要内容、方法适用性、来源和分发许可，另存审核信息，避免直接发布未经整理的全文、缓存或任何外部代码。自动抽取与人工概括可能不同，复现已有版本以该版的已审核语料和指纹为准。
