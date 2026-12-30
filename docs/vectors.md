# 离线向量生成与验收

SolarEvo 可以根据预测症状检索论文。每篇论文和每个症状各有一个向量。两张矩阵必须使用相同的编码方式、词表或模型，才能比较余弦相似度。向量在建库时生成，检索端只需 NumPy 即可加载这四个文件。

## 复现 30 篇候选论文的基线

在项目根目录激活环境后运行。输入接受 SolarEvo 的论文 JSONL、Markdown 或顶层包含它们的目录。先通过 [筛选工具](enrichment.md) 处理重复或冲突的记录。

```bash
export PYTHONPATH=src:../SolarEvo
python -m solarevo_kb embed data/papers --out build/vectors-30
python -m solarevo_kb check-vectors data/papers --vectors build/vectors-30
```

两条命令均输出 JSON 清单。若输入为当前版本的 30 篇论文，预期得到 30 行论文向量、11 行症状向量，两个矩阵各有 818 列。词表或语料变化后列数可能改变。生成时使用新目录或空目录，在临时目录生成并自检通过后才会发布。重新运行时换用新的输出路径。

| 文件 | 保证 |
|---|---|
| `embeddings.npy` 与 `embedding_ids.json` | 论文矩阵和逐行 ID，按 `paper_id` 升序 |
| `symptom_query_embeddings.npy` 与 `symptom_query_ids.json` | 查询矩阵和逐行 ID，按 SolarEvo 的 `Symptom` 枚举顺序 |
| `vector_manifest.json` | 输入、编码器、矩阵规模及四个文件的 SHA-256 校验值 |

## 如何编码

论文特征只取标题、摘要、方法和实验四段。症状标签、模型区域、人工摘要 `digest`、引用和代码片段均不参与计算。查询文本按症状合并 SolarEvo 的 `SYMPTOM_QUERIES` 中的各组词。两张矩阵都转换为 float32，并对每一行做 L2 归一化。

默认的 `tfidf` 使用 SolarEvo 的 `tokens` 和 `stem`，对英文单词取词干、中文取相邻双字词。列按语料与查询的联合词表排序。文档频数仅从论文计算。设论文数为 N，词项在当前文本中出现 tf 次，包含它的论文数为 df，非零权重为 `(1 + ln(tf)) × (1 + ln((N + 1) / (df + 1)))`。

此基线衡量词项重叠。查询独有的词也会占据一列，所以某个症状向量即使不为零，仍可能与所有论文的相似度都为零。评估时要检查实际召回，尤其是跨语言查询。基线以稠密矩阵存储，小样本容易复现。扩展到大语料时，单份矩阵需要约 `4 × 行数 × 词表大小` 字节，构建时还需要额外内存。

## 可选的本地语义编码器

使用已具备 `semantic` 依赖的环境，在本机预先备好由 Transformers 支持的完整编码器快照，根目录下包含 `config.json`、分词器文件与 safetensors 权重。将下列路径替换为该目录。

```bash
export PYTHONPATH=src:../SolarEvo
export HF_HUB_OFFLINE=1
python -m solarevo_kb embed data/papers --model-dir /path/to/local-encoder --out build/semantic-30
python -m solarevo_kb check-vectors data/papers --vectors build/semantic-30
```

只有显式提供 `--model-dir` 才会加载 torch 和 Transformers。加载器设置 `local_files_only=True`、`trust_remote_code=False` 和 `use_safetensors=True`（模型权重）。缺少文件时直接报错。请使用可信的本地快照。

`transformers-mean` 在 CPU 上按每批 8 段文本执行推理，截断至 512、分词器上限、模型位置上限三者中的最小值。对 `last_hidden_state` 中注意力掩码有效的位置求均值，包含有效特殊符号。长论文后段可能被截断。这里没有应用专属查询前缀、额外投影层或其他池化策略。选型时需核对模型用法并用真实查询评估效果。单元测试中的随机小型 BERT 仅用于验证离线读取、池化和输出格式。

## 接入 SolarEvo

基线验收通过后，使用同一份输入建立数据库并检查整库。程序将四个向量文件和清单复制进新的知识库目录。

```bash
python -m solarevo_kb build data/papers --vectors build/vectors-30 --out build/kb-30
python -m solarevo_kb check --papers data/papers --kb build/kb-30
```

Python 接口适合在构建脚本里先生成向量，再用同一批语料在该目录建立 SQLite 库。下面使用一个新的构建目录。

```python
from pathlib import Path

from solarevo.paper_rag import build_kb, load_papers
from solarevo_kb.vectors import generate, validate_vectors

sources = [Path("data/papers")]
directory = Path("build/pv_paper_kb")
papers = load_papers(sources)
manifest = generate(papers, directory)  # 可传入 model_dir=Path(...)
report = build_kb(sources, directory)
assert report.paper_vectors == manifest["paper_count"]
assert report.symptom_vectors == manifest["symptom_count"]
validate_vectors(papers, directory)
```

`build_kb` 会读取该目录已有的向量。重复传入 `embeddings` 与 `symptom_embeddings` 会重新保存数组或 ID，可能导致原清单的字节校验失败。若需独立交付，请把四个运行文件、清单和同一版的 `papers.sqlite` 一并保存。

## 如何判断向量过期

`check-vectors` 重新计算规范化论文记录的 `corpus_sha256`、特征文本的 `paper_text_sha256` 和查询的 `query_sha256`，逐个校验运行文件的 SHA-256、ID 顺序、行数、维度、类型、有限值与单位范数。即使只改了标签，也需要同步更新整批产物，确保清单能对应同一版语料。从 30 篇挑选 10 篇时也要基于最后的 10 篇重新生成。

清单记录默认词表的指纹，或本地模型目录顶层文件名与文件摘要组合计算的 `model_sha256`。验收命令无需再次加载模型，不会与另一份本地权重逐项比对，也不验证 SQLite 记录或实际召回质量。建议随版本保存模型快照、依赖版本和清单，并独立验证检索结果。
