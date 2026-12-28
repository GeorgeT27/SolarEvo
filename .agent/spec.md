# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 001

## Base Branch / SHA

- Branch: `dev`
- SHA: `f04a1c497c2daccfc643e31ec2a305403c840543`

## Target Branch

`agent/r001-context-compression`

## Goal

实现 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 2 节（模块 A：小模型确定性上下文压缩），包含三项零破坏增强：
1. 纯 Python AST 符号大纲（`solarevo/tools/code_outline.py`）：对 `model_dir` 下最多 4 个 `.py` 文件提取顶层类/函数精确 1-based 行号区间（硬上限 900 字符，语法/读取错误静默跳过），接入 `render_user_prompt`（确保不破坏 `tests/test_file_discovery.py` 的文件列表正则匹配且经过 `neutralize_markers`）以及 `apply_patch` 的 `TARGET_NOT_FOUND` 错误提示。
2. 精简 `solarevo/tools/schemas.py` 中 `OPENAI_TOOL_SCHEMAS` 的冗长描述（总 JSON 长度压至 `<= 3800` 字符；严禁改动工具名、参数名、类型、enum、required 及任何校验约束；严禁硬编码 `exp_m\d` 或 `exp_*`），并将压缩前的现行 `tools_schema_version` 哈希加入 `solarevo/runtime/sft_export.py::_COMPATIBLE_SCHEMA_VERSIONS` 以保证历史 trace 100% 兼容导出。
3. 在 `solarevo/runtime/runner.py` 提供推理期可选视图函数 `compact_messages_for_request(messages, *, keep_recent_reads=2)`，并在 `EpisodeConfig` 新增可选字段 `include_code_outline: bool = True` 与 `compact_tool_history: bool = False`（默认关闭；开启时仅压缩发给 LLM 的临时拷贝，**绝不改写 `SolarEvoEnv._messages`** 与落盘 `trace.jsonl`，严守 veRL 无重分词漂移红线；开启时在 episode `metadata` 写入 `"compact_tool_history": true`）。
4. 新增离线单元测试 `tests/test_code_outline.py` 覆盖以上全部场景（零 GPU / 零外网依赖）。

## Allowed Paths

- `solarevo/tools/code_outline.py`（新建）
- `solarevo/tools/__init__.py`
- `solarevo/tools/atomic_tools.py`
- `solarevo/tools/schemas.py`
- `solarevo/runtime/prompts.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/runner.py`
- `solarevo/runtime/sft_export.py`
- `solarevo/episode.py`
- `tests/test_code_outline.py`（新建）
- `.agent/report.md`

## Forbidden Paths

- `solarevo/verifiers/`
- `solarevo/diagnose/`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/`
- `solarevo/cli.py`
- `solarevo/tools/context.py`
- `solarevo/tools/protocol.py`
- `doc/`
- `.agent/spec.md`
- 既有 `tests/` 下全部测试文件（原有测试必须原封不动全部通过）

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 遇到阻塞（缺依赖、缺权限，或 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 2 节与现有代码存在歧义/冲突）
- 需要修改 5 个原子工具的名称/参数契约、读写白名单，或需要修改 `Allowed Paths` 之外的文件（包括既有单测）
- 同一验收测试连续 3 次修复后仍失败
