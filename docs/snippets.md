# 代码片段提取、审核与示例复测

在项目根目录执行。配置示例使用自编的三个函数，完整源码在 [example_snippets.py](../src/solarevo_kb/example_snippets.py)。离线提取和静态检查无需安装 PyTorch。

## 1. 用现有论文演示

```bash
RUN_DIR="$(mktemp -d)"
python scripts/kb.py extract-code --manifest configs/snippets.example.json \
  --papers data/papers --out "$RUN_DIR/extracted"
python scripts/kb.py audit-code --papers "$RUN_DIR/extracted/papers" \
  --report "$RUN_DIR/static.json"
```

原版 30 篇没有代码，运行后应得到 30 篇记录、3 段新增代码和 3 条来源记录。代码片段被嵌入对应的论文，示例脚本没有生成额外的论文 ID。

| 输出 | 用途 |
|---|---|
| `extracted/papers/records.jsonl` | 合并后的完整语料，可供建库器读取 |
| `extracted/metadata/snippets.jsonl` | 仅本次提取的片段来源、文件哈希、代码哈希、行号及静态检查 |
| `static.json` | 全部输入片段的语法及依赖提示 |

输出目录和报告均应指定新路径。清单批次中遇到缺失定义、歧义、哈希不符或重名冲突会停止，无部分语料写入输出目录。将 `--papers` 改为 `data/seed10/seed10.jsonl` 并更换输出目录，可核对已发布的 3 段代码。若同一论文中同名代码逐字相同，则复用旧记录并显示 `added=0`。

## 2. 提取自有或已获授权的实现

使用 [snippets.example.json](../configs/snippets.example.json) 的 `snippets` 数组。一项对应一个定义。以下是 Git 模式的模板，需替换为本地实际路径与版本。

```json
{
  "snippets": [
    {
      "paper_id": "dlinear",
      "root": "../../local-source",
      "path": "models/components.py",
      "commit": "0000000000000000000000000000000000000000",
      "symbol": "MovingAverage.forward",
      "name": "MovingAverage.forward",
      "source_url": "local:local-source/models/components.py",
      "license": "UNREVIEWED",
      "attribution": "需核实作者、许可文本和署名条件"
    }
  ]
}
```

- `root` 相对于清单文件，亦可填绝对路径。`path` 必须是其下的相对 Python 文件名。清单应由维护者检查后在本机使用。
- 提供 `commit` 时，`root` 应指向已有本地 Git 工作树根目录。用 `git -C /本地源码路径 rev-parse HEAD` 取得完整小写提交 ID。读取该提交的普通文件，不切换分支、不依赖工作树中的改动、不访问远程。省略 `commit` 时直接读取磁盘文件。
- `paper_id` 应已存在。`symbol` 支持顶层函数、类及点分隔的限定名。省略 `name` 时用 `symbol` 作片段名。只截取匹配定义和装饰器，不自动带入文件级导入、依赖函数或整个类的其余方法。
- `source_url` 与 `license` 为追溯字段，可使用 `local:` 标识本地材料。不要写入带凭据的 URL。示例中的 `LOCAL-ORIGINAL` 仅标识项目原创来源，`UNREVIEWED` 表示来源许可尚未复核。
- 可选的 `sha256` 锁定提取文本。其值按 UTF-8、LF 换行、去外层缩进及首尾空白后的代码计算。输出另有 `file_sha256` 记录原始文件字节的摘要。行号区间两端均含在内。
- 所有新来源均标为 `pending_review`。人工核对来源提交、许可范围、署名要求和适用性，再将记录纳入发布语料。工具不自动判定授权，也不会执行从文件、Git 或论文 JSON 中读取的源码。

静态检查使用 AST、符号表和编译阶段校验。报告列出 `imports`、可能依赖外部环境的 `external_names`、顶层定义及哈希。语法错误与同一论文内片段重名使 `audit-code` 返回非零状态。没有报告语法错误也不能推断代码运行安全、依赖可满足或实验有效。片段正文不会自动加入当前 SolarEvo 全文索引，方法说明及预写摘要要独立维护。

## 3. 复测首批三段 PyTorch 示例

在装有 PyTorch 2.x 的可用 Python 环境中执行，首批记录使用 PyTorch 2.9.1。输入语料必须包含三个固定样例。

```bash
RUN_DIR="$(mktemp -d)"
python scripts/kb.py test-examples --papers data/seed10/seed10.jsonl \
  --report "$RUN_DIR/cpu.json"
```

`validate_examples(papers)` 先逐字比对三个 ID 和函数源码，再调用当前工程内受信任的函数。缺失、篡改或重复都会报错。其他外部片段只可通过静态审核流程检查。

| 论文 ID | 本地函数 | 前向与边界条件 |
|---|---|---|
| `issued_profile_residual` | `issued_profile_features` | 将同次起报的提示从 [2,192] 扩展到 [2,192,3]，验证均值、标准差、单步有限输出和异常维度 |
| `patchtst` | `patchify_history` | 把 [2,2,672] 分成 [2,2,56,12]，展平还原原序列，拒绝不能整除的片长 |
| `dlinear` | `split_history` | 趋势加余项还原 [2,672] 历史，常量序列余项为零，拒绝偶数窗口 |

每项都检查 CPU 反向梯度存在、有限且整体非零。报告只覆盖局部实现。若要判断能否用于实际模型，仍需验证接入契约、未来信息隔离和后续的训练收益。
