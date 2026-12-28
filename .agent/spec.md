# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 002

## Base Branch / SHA

- Branch: `dev`
- SHA: `a358dfca26086f63f6d38bd775b5a43caba7ef47`

## Target Branch

`agent/r002-env-fork`

## Goal

实现 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 3.1 节（模块 B.1：三层零破坏并发分叉原语），为 Round 003 树搜索调度器与 Phase 4 Tree-GRPO 打牢隔离底座：

1. **`WorkspaceManager.fork_workspace(source_workspace, episode_id=None, *, snapshot_dir=None) -> Path`**（`solarevo/verifiers/workspace.py`）：
   - 分叉前必须校验 `source_workspace` 归属本 `WorkspaceManager` 并先执行 `self.verify_frozen(source_workspace)`；
   - 沿用 `.workspace.partial` + `rename` 与线程锁 `_records` 原子创建全新独立工作区 `<runs_root>/<new_episode_id>/workspace`（冻结区真实拷贝、相对 symlink `forecast_backbones/<base_model> -> exp_<base_model>`，绝不跨工作区 symlink）；
   - 若指定 `snapshot_dir`，校验 `Path(snapshot_dir) / self.mutable_rel` 存在且无越界链接后拷贝为新工作区可变目录；否则拷贝 `source_workspace / self.mutable_rel`；
   - 每个子工作区拥有独立 `verify_frozen` 与 `cleanup`（删除或修改子工作区绝不影响父工作区或兄弟工作区）。

2. **`ToolContext.fork_to(new_workspace, *, target_exp_id=None, max_trials=None, l1_verifier=..., l2_verifier=..., hpo_tuner=..., snapshots_root=None) -> ToolContext`**（`solarevo/tools/context.py`）：
   - `target_exp_id` 默认 `self.current_exp_id`（不存在则抛 `ValueError`）；
   - 深拷贝 `lineage` 与 `diagnoses`；将父上下文中全部有效历史节点的 `snapshot_dir` 拷贝到子上下文独立的 `snapshots_root/<exp_id>` 并重写各节点 `snapshot_dir`，随后确保 `new_workspace` 可变区与 `target_exp_id` 一致（保证子分支任意 `rollback` 均只操作子工作区，即使父工作区已清理也不受影响）；
   - 继承 `_exp_counter`、`significance_delta`、`max_l1_retries`、`allow_hpo`、`hpo_trial_cost`、白名单配置；重置子分支局部计数：`used_trials=0`（`max_trials` 未传时继承 `self.max_trials`）、`l1_retries_used=0`、`n_l2_runs=0`、`n_hpo_runs=0`、`hpo_trials_total=0`、`finished=False`、`final_exp_id=None`、`final_summary=None`；
   - `l1_verifier` / `l2_verifier` / `hpo_tuner` 支持区分“未传（继承父值）”与“显式覆盖（含传 `None`）”（使用哨兵默认值，便于调用方为子分支绑定独立的 `make_l2_diagnosis_callback(child_ctx, ...)`，避免并发写父 `ctx.diagnoses`）。

3. **`SolarEvoEnv.fork(child_ctx, *, metadata=None, context_provider=None, prompt_context=None, max_steps=None) -> SolarEvoEnv`**（`solarevo/runtime/env.py`）与 **`prompt_sha256(messages) -> str`**（`solarevo/runtime/messages.py`）：
   - **干净边界门控**：若父环境未运行（`self._done` 为 `True`）或当前分段已有未折叠轮次（`len(self._token_ids) > 0`），必须抛 `RuntimeError` 拒绝分叉；
   - 继承父环境的 `_lineage_parents`、`_visible_exp_ids`、`system_prompt`、`_include_code_outline`、`max_no_tool_turns` 以及已折叠 `segments` 的独立拷贝（供 `ResearchContext` 渲染完整历史账本与谱系），同时维护 `_fork_segment_offset` 并暴露只读属性 **`new_segments`**（仅返回分叉后本子环境新折叠的分段，避免树轨迹重复写入祖先消息）；
   - **同起点逐字节一致不变量（含 `PaSaHints` 并发安全）**：父环境在 `_open_segment()` 时保存当段渲染使用的 `_current_prompt_context`（并暴露只读属性 `current_prompt_context`）；`fork(...)` 开启子环境首段时，优先使用传入的 `prompt_context`，未传且未显式传入新 `context_provider` 时直接复用父环境冻结的 `_current_prompt_context`（后续若子环境再开第 2 段则照常调 `context_provider`）。由此保证同父并发分叉的 $B$ 个兄弟环境绝不并发竞态修改同一 `PaSaHints` 实例，且首段 `[system, user]` 的 `prompt_sha256` 逐字节完全一致；
   - `prompt_sha256(messages)` 对前两条 `[system, user]` 的 `[{"role": ..., "content": ...}]` 用 `compact_json` 计算 `"sha256:<hex>"`（完整 64 位或与 `tools_schema_version` 风格一致，需在 `messages.py` 与 `tests/test_env_fork.py` 中明确锁定）；
   - 保持 `SolarEvoEnv` 零 HTTP / OpenAI SDK 依赖不变量。

4. **新增离线单元测试 `tests/test_env_fork.py`**（纯离线、零 GPU 依赖）：
   - 覆盖 `WorkspaceManager.fork_workspace`（冻结完整性拦截、指定 `snapshot_dir` 与默认当前代码分叉、父子/兄弟修改与清理完全隔离、多线程并发分叉安全）；
   - 覆盖 `ToolContext.fork_to`（快照独立拷贝、父工作区删除后子分支仍可 `rollback` 到 `exp_0`、子分支诊断回填与计数不污染父上下文、verifier 继承与显式覆盖、`unknown target_exp_id` 报错）；
   - 覆盖 `SolarEvoEnv.fork`（未 `reset` / 已 `done` / 分段中途调用均抛 `RuntimeError`、`new_segments` 不含祖先分段、同父并发分叉多兄弟含挂载 `PaSaHints` 场景下 `prompt_sha256` 逐字节相等且不重复触发 `PaSaHints` 计数、子分支独立推进 `step` 不污染父环境状态）。

## Allowed Paths

- `solarevo/verifiers/workspace.py`
- `solarevo/tools/context.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/messages.py`
- `solarevo/runtime/__init__.py`
- `tests/test_env_fork.py`（新建）
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tree/`（留待 Round 003）
- `solarevo/cli.py`
- `solarevo/episode.py`
- `solarevo/tools/atomic_tools.py`
- `solarevo/tools/schemas.py`
- `solarevo/runtime/prompts.py`
- `solarevo/runtime/runner.py`
- `solarevo/runtime/sft_export.py`
- `solarevo/diagnose/`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/`
- `doc/`
- `.agent/spec.md`
- 既有 `tests/` 下全部测试文件（原有测试必须原封不动全部通过）

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中同样运行完整 `python -m unittest discover -s tests -v` 并在 `.agent/report.md` 如实汇报。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 遇到阻塞（缺依赖、缺权限，或 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 3.1 节与现有代码存在歧义/冲突）
- 需要破坏既有单链 `WorkspaceManager` / `ToolContext` / `SolarEvoEnv` 公共接口，或需要修改 `Allowed Paths` 之外的文件（包括既有单测）
- 同一验收测试连续 3 次修复后仍失败
