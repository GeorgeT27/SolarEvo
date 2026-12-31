# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 009（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r009-modular-pluggable-tools-harness`
- Commit: `c7f8f748503661ab1aa8dcec0b187c12c672c982`
- 代码分三个 commit：`c3ac2ce` 纯拆分；`e12554d` 两处 `ast.parse` 修复；最后一个是新功能及全部新测试（含两处修复的测试）。

## Changed Files

全部在 Allowed Paths 内。

- 工具：`solarevo/tools/` 下除 `code_outline.py`、`protocol.py`、`schemas.py`、`telemetry.py` 外的全部文件
- 上下文与策略：`solarevo/autoresearch/{attribution,policy_prompts,reflection,regions,research_context}.py`、`solarevo/runtime/{env,prompts,sft_export}.py`
- 入口：`solarevo/{episode,cli}.py`、`solarevo/tree/runner.py`
- 诊断、论文与 L1：`solarevo/diagnose/pv_diagnose.py`、`solarevo/paper_rag/{digest,pasa}.py`、`solarevo/verifiers/{_l1_worker,l1_contract}.py`
- 新测试：`tests/test_{pluggable_tools,open_policy,arch_and_training_log}.py`。既有测试文件一个都没有改。

## Acceptance Output

`python -m unittest discover -s tests -v`，单进程，使用装有依赖的虚拟环境（Python 3.12.3，Linux）：

```text
Ran 818 tests in 211.631s

OK (skipped=4)
```

原有 750 个加新增 68 个。跳过的 4 个需要 `SOLAREVO_SMOKE=1` 和真实模型环境，本轮没有运行。

## 1. 行数与模块变化

`solarevo/tools/`：1615 → 2798 行，增加的是 8 个新工具。最大的单文件从 703 行降到 534 行（`context.py`）。

| 文件 | 前 | 后 | 职责 |
|---|---:|---:|---|
| `atomic_tools.py` | 703 | 19 | 只保留旧导入路径 |
| `run_tools.py` | – | 384 | `verify_and_run`、`rollback_or_finish` |
| `inspect_tools.py` | – | 368 | `get_diagnosis`、日志、架构、diff |
| `train_log.py` | – | 244 | 日志与 trainer state 的读取和提炼 |
| `code_tools.py` | – | 223 | `read_code`、`apply_patch`、`search_code` |
| `experience.py` | – | 157 | 分层经验库与光伏先验种子 |
| `common.py` | – | 128 | `ToolSpec`、路径脱敏等共享辅助 |
| `knowledge_tools.py` | – | 114 | 论文、经验、洞察 |
| `registry.py` | – | 107 | 工具目录与 `ToolRegistry` |
| `text_search.py` | – | 76 | 限时正则、BM25 |
| `context.py` | 466 | 534 | 日志、洞察、快照文件清单 |
| `__init__.py` | 33 | 31 | 多导出 `ToolSpec` |

| 其他文件 | 前 | 后 |
|---|---:|---:|
| `episode.py` | 549 | 613 |
| `cli.py` | 531 | 542 |
| `runtime/env.py` | 569 | 576 |
| `runtime/prompts.py` | 118 | 125 |
| `runtime/sft_export.py` | 369 | 373 |
| `autoresearch/research_context.py` | 197 | 228 |
| `autoresearch/policy_prompts.py` | 31 | 54 |
| `autoresearch/attribution.py` | 143 | 144 |
| `diagnose/pv_diagnose.py` | 755 | 748 |
| `paper_rag/pasa.py` | 144 | 205 |
| `paper_rag/digest.py` | 168 | 171 |
| `tree/runner.py` | 635 | 641 |
| `verifiers/_l1_worker.py` | 512 | 584 |
| `verifiers/l1_contract.py` | 313 | 332 |

`regions.py`、`reflection.py` 行数不变。

## 2. 新工具与 `open` 策略

### 用法

- 配置项或 CLI：`enabled_tools`（逗号分隔）、`experience_kb`、`experience_domain`，以及六个上下文开关（`--[no-]include-roi-ledger` 等）。默认全部为空，按策略预设。
- `--policy open`：保留误差上限、兄弟对比、HPO 记录；关闭区域先验、`roi_ledger` 和被动论文提示，每个都可单独打开。
- 论文工具需要 `paper_kb`，缺少时在开跑前报配置错误。

### 兼容性

- 默认 5 工具的 `tools_schema_version` 不变（`sha256:af3f959d1899904a`）。
- 用同一套脚本化单局对比改动前后的代码：`base`、`dual_track` 在有无论文库和敏感度探针的 4 种组合下，每段的系统提示词与用户提示词逐字节相同。
- trace 总是记录 `active_tools`；只有挂了可选工具才额外保存 `tools`。导出前核对其哈希与 `tools_schema_version` 是否一致。`dpo_export.py` 复用同一函数，无需修改。

### 离线测试覆盖（68 个，全部通过）

| 对象 | 覆盖内容 |
|---|---|
| 注册表、env、导出 | 默认 5 工具、挂载与卸下、schema 顺序固定、提示只提已挂载工具、fork 后工具一致、带扩展工具的导出 |
| `get_diagnosis` | `training_log_summary`、`available_drilldowns`、基线有无缓存两种情况 |
| `inspect_train_log` | 五种 mode、限长、去进度条与重复、路径脱敏、无日志、伪造的链接与管道、fork 后父分支已删除 |
| `inspect_model_arch` | 真实 L1 子进程采集、按需采集并恢复现场、静态降级、伪造记录、采集出错不影响 L1 结论 |
| `get_exp_diff` | 任意两版本、按文件截断、快照被改或缺失 |
| `search_code` | 默认目录、读取边界、命中上限、无法终止的正则会被停止 |
| 论文工具 | SQLite 库与 Markdown 卡片、无库、库损坏 |
| 经验与洞察 | 三层检索、坏条目一次报全、分支隔离、折叠后仍在、限长限数去重 |
| `open` 与开关 | 提示词无架构点名和处方、每个开关只影响自己的块、完整单局、树搜索兄弟的提示词与工具表一致 |

另在仓库外副本中逐一撤销 16 处保护逻辑：首轮 10 处被测试抓到，6 处漏检。补测试后又抓到 5 处。剩下 1 处是打开日志时的 `O_NOFOLLOW`，它与前面的真实路径检查重复，单独去掉不改变测试结果，保留作第二道防线。

### 安全不变量

- 模型架构只在 L1 子进程中采集，主进程不导入也不实例化模型代码。L1 结论先写入，之后采集最多再等 5 秒，失败时退回静态 AST + YAML。
- `get_exp_diff` 和 `inspect_model_arch` 读取快照前都做完整性校验，不一致时沿用 `SnapshotIntegrityError`。
- 可选工具的结果和错误在注册表统一脱敏；日志中其他绝对路径只保留文件名。
- 模型给出的正则在独立子进程中运行，5 秒超时。

### 第三节的两处修复

`regions.py::_enclosing_names` 与 `digest.py::code_signature` 已捕获 `RecursionError`、`MemoryError`，并有单测。`digest.py` 把签名输出也纳入捕获，因为解析成功的超长表达式仍可能在 `ast.unparse` 时递归溢出。

## 3. 《可删除/可进一步精简清单》

| 位置 | 行数 | 说明 | 受影响测试 |
|---|---:|---|---|
| `solarevo/tools/atomic_tools.py` | 19 | 仓库内已无任何引用，只为外部旧导入保留 | 无 |
| `research_context.py` 的 `notes` 参数 | 约 5 | 可由 `modules` 代替；仍有 `tree/runner.py:492` 一处使用 | `test_open_policy.py` 1 个断言 |
| 被动提示的静态卡片路径 `paper_rag/hints.py::PaperHints` | 约 25 | 若确定只用主动检索可删；同文件的 `estimate_tokens` 仍被使用 | `test_paper_rag.py`、`test_pasa_hints.py`、`test_cli.py` |
| `protocol.py::diagnosis_sections` 的扁平诊断兼容 | 约 5 | 只服务旧 trace 和手写诊断，建议先确认没有旧缓存 | 使用扁平诊断的旧测试，删除前需逐个确认 |
| `sft_export.py::_COMPATIBLE_SCHEMA_VERSIONS` | 约 8 | 历史 trace 全部重导后可删 | 导出相关测试 |

## 剩余风险与待决策

- **提示词中不含基线日志摘要**：为保证 `base`、`dual_track` 不变，用户提示词里省略 exp_0 的 `training_log_summary`，模型调用 `get_diagnosis` 才能看到。若希望 `open` 直接展示，需要另行决定。
- **`get_diagnosis` 的返回变了**：按契约对所有策略增加了两个字段，因此 `base`、`dual_track` 的工具返回内容会比以前多。
- **旧基线缓存**：本轮之前生成的缓存没有训练日志，exp_0 会返回 `NO_TRAIN_LOG`；重新生成缓存后可用。
- **训练数据**：主动检索到的论文内容属于工具返回，会留在 SFT 数据中；`--strip-external-hints` 只去掉被动提示。
- **极端日志较慢**：清理约 3.6 MB 的刻意构造日志实测 8 秒。读取量有上限，不会无限增长。
- **文档未更新**：README 和 `configs/` 不在 Allowed Paths，新选项目前只写在 CLI 帮助和代码注释中。
- **未验证部分**：没有用真实 LLM 和真实 GPU 训练跑过 `open`。代码只经过作者自查，没有独立评审者。
