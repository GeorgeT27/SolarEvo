# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 001（与 `.agent/spec.md` 一致）

## Status

DONE（执行机的系统 `python3` 缺 numpy，`Acceptance Cmd` 在该解释器下有 2 个与改动无关的导入错误，见 Acceptance Output）

## Branch & Commit SHA

- Branch: `agent/r001-context-compression`
- Commit: `2462dc8516e0ff8c93f67c9b8c1141060d90c68d`

## Changed Files

- `solarevo/tools/code_outline.py`：新建 `build_code_outline`，输出顶层类（含方法）与函数的行号区间；最多 4 个 `.py`、900 字符；读取或语法错误的文件静默跳过。
- `solarevo/tools/__init__.py`：导出 `build_code_outline`。
- `solarevo/tools/atomic_tools.py`：`TARGET_NOT_FOUND` 附带 `total_lines`、`hint`，以及可解析 `.py` 文件的 `outline`。
- `solarevo/tools/schemas.py`：只改 `description`，`json.dumps` 长度 5878 → 3786。
- `solarevo/runtime/prompts.py`：`render_user_prompt` 新增 `code_outline` 参数，紧跟文件清单，经过 `neutralize_markers`。
- `solarevo/runtime/env.py`：`SolarEvoEnv` 新增 `include_code_outline=True`；`_summarize_error` 改名为 `summarize_error` 供 runner 复用。
- `solarevo/runtime/runner.py`：新增 `compact_messages_for_request`；`OpenAIRunner` 新增 `compact_tool_history=False`，开启时写入 `metadata`。
- `solarevo/runtime/sft_export.py`：兼容哈希加入 `sha256:946425cbf4c20f30`；带 `compact_tool_history` 的 episode 导出时告警，并在样本 `metadata` 中保留标记。
- `solarevo/episode.py`：`EpisodeConfig` 新增 `include_code_outline=True` 与 `compact_tool_history=False`。
- `tests/test_code_outline.py`：新建 27 个离线测试。

## Acceptance Output

1. 原样执行，系统 `python3`（无 numpy）：

```text
$ python3 -m unittest discover -s tests -v
ERROR: test_paper_kb   (ModuleNotFoundError: No module named 'numpy')
ERROR: test_pasa_hints (ModuleNotFoundError: No module named 'numpy')
Ran 497 tests in 275.157s
FAILED (errors=2, skipped=89)
```

改动前的基线：`Ran 470 tests`，`errors=2, skipped=89`，是同样的 2 个错误。

2. 临时虚拟环境（numpy、pandas、pyarrow、optuna、torch CPU），逐模块运行 `python -m unittest <module>`，3 个进程并行；没有在该环境里跑过单条 discover 命令：

```text
22 个测试模块，20 个 OK（含 test_paper_kb 32 个、test_pasa_hints 13 个、test_code_outline 27 个）
test_sensitivity_probe: errors=1 (test_timeout_kills_the_whole_group)；单独重跑 OK
test_verifiers_l2:      errors=1 (test_timeout_kills_grandchildren)；单独重跑 OK
仍跳过 31 个，其中 test_verifiers_l1 26 个
```

这 2 个用例都是在超时前子进程没来得及写出 pid 文件。前者在改动前的并行基线中同样失败过；后者在当时（2 个进程并行）通过，本次与验收命令同时运行、负载更高。

## Risks / Blockers

- 评审端重跑 `Acceptance Cmd` 前请先安装 `pyproject.toml` 的依赖，否则会看到上述 2 个导入错误。
- 为压到 3800 字符以内，9 个含义较明显的参数（`exp_id`、`start_line`、`end_line`、各 `mode`、`target_exp_id`、`summary`）不再有 `description`；`hpo_space` 的范围写法只剩 schema 结构说明。对弱模型工具调用成功率的影响未用真实 LLM 验证。
- 只统计和折叠成功的 `read_code`；被拒绝的读取保持原文，因为规范给出的替换文本是 `ok:true`，会掩盖错误。
- L1 折叠只缩短 `error.message`，`error.details` 保持原样（规范只提到 `message`）。
- 行号取 `def` / `class` 所在行，不含上方的装饰器。
- `include_code_outline` 默认开启，新 trace 的用户提示与旧 trace 不同，而 `prompt_version` 只对 system prompt 取哈希，不会反映这一变化。是否需要记录，请 Gemini 决定。
- 两个新配置项只能在 YAML/JSON 中设置：`cli.py` 在 Forbidden Paths 内，未加命令行参数。
