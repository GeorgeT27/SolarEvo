# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 003

## Base Branch / SHA

- Branch: `dev`
- SHA: `4ccae35aacab9e044aaf3b0273705d01d653e46c`

## Target Branch

`agent/r003-tree-runner`

## Goal

实现 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 3.2–3.4 节、第 4.1 节与第 5 节的 `run-tree` 部分（模块 B.2：纯 Python 并发树搜索引擎与 CLI 入口），并顺手把 Round 001 的两个可选开关暴露到 CLI：

1. **配置与校验（`solarevo/tree/config.py`）**：
   - 定义 `TreeSearchConfig`（组合 `episode: EpisodeConfig`，不污染单链配置类），包含字段：`mode: Literal["rollout_tree", "inference_funnel"] = "rollout_tree"`、`max_depth: int = 2`、`branch_factor: int = 4`、`beam_width: int = 1`、`max_total_l2_runs: int = 10`、`branch_workers: int = 4`、`gpus: Tuple[str, ...] = ()`、`candidate_patches: int = 3`、`eval_top_k: int = 1`、`branch_temperature: Optional[float] = None`、`expand_on_no_gain: bool = False`、`tree_id: Optional[str] = None`、`tree_out: Optional[str] = None`（默认 `<episode.runs_root>/tree_trace.jsonl`）。
   - `TreeSearchConfig.from_mapping(values)` 支持两种 YAML/JSON 写法：① 顶层扁平混写（拆出树字段，其余交给 `EpisodeConfig.from_mapping`）；② 含 `episode: {...}` 嵌套字典 + 顶层树字段。未知键或明文 `api_key` 必须抛 `ConfigError`。
   - `validate()` 校验全部下界与关系约束：`mode` 合法、`max_depth >= 1`、`max_total_l2_runs >= 1`、`branch_workers >= 1`、`candidate_patches >= 1`、`1 <= eval_top_k <= candidate_patches`、`beam_width >= 1`；在 `rollout_tree` 模式下强制 `branch_factor >= 2` 且 `beam_width <= branch_factor`；调用 `episode.validate()`。

2. **树状轨迹数据结构（`solarevo/tree/schema.py`）**：
   - `TREE_SCHEMA_VERSION = "solarevo-tree/1"`；
   - 定义 `TreeNode` 与 `TreeRecord`，全部经 `drop_nulls` 序列化，**严禁输出任何 `null` 键**；
   - `TreeNode` 包含：`node_id`（如 `n_1_0`）、`parent_node_id`（`root` 或父 `node_id`）、`depth`（1-based）、`sibling_group_id`（如 `f"{parent_node_id}:d{depth}"`）、`prompt_sha256`、`parent_exp_id`、`exp_id`、`l1_passed`、`delta_gain`、`marginal_gain`（相对 `parent_exp_id` 边际增益，未跑 L2 省略）、`target_region`、`slice_effect`、`regression_guard_triggered`（仅 True 时输出）、`selected_for_expand`（可选）、`error`（异常时输出）、`segment`（`FoldedSegment.to_dict()` + 区域/切片标签）；
   - `TreeRecord` 顶层包含：`trace_schema_version`、`tools_schema_version`、`tree_id`、`mode`、`base_model`、`station_id`、`split_group`、`model`、`policy`、`prompt_version`、`significance_delta`、`max_depth`、`branch_factor`（或 funnel 参数）、`beam_width`、`root_node_id`（`"root"`）、`best_node_id`、`best_exp_id`、`best_delta_gain`、`total_l2_runs`、`total_hpo_runs`、`nodes`。

3. **并发树搜索调度器（`solarevo/tree/runner.py`）**：
   - 提供 `run_tree(config: TreeSearchConfig, components: Components = Components(), *, api_key=None, stop=None) -> Dict[str, Any]`（与 `run_episode` 同构，可完整通过 `Components` 注入 fake LLM / fake L1 / fake L2 离线测试）；
   - **充分利用 Round 002 结论与分叉原语**：
     - **直接驱动单分段循环**（不调 `OpenAIRunner.run()`）：在子环境上循环 `child_env.messages` →（若 `compact_tool_history=True` 则经 `compact_messages_for_request`）→ `client.complete` → `child_env.step`，直到 `folded is not None or done`；当 `branch_temperature` 非空时覆盖子分支客户端的 `temperature`；
     - **同父 `PromptContext` 冻结与 `PaSaHints` 隔离**：展开每个父节点前，仅在主调度线程为该父节点生成一次冻结的 `PromptContext`，`parent_env.fork(child_ctx, prompt_context=frozen, context_provider=lambda _c, _s: PromptContext())` 时给子分支传只读无状态 provider，确保同组兄弟 `prompt_sha256` 逐字节一致、且兄弟折叠后绝不竞态污染共享 `PaSaHints`；
     - **子分支回调重绑定 + L2 预算/GPU 门控**：每个 `child_ctx` 经 `fork_to(..., max_trials=1, l1_verifier=l1_verifier, l2_verifier=None, hpo_tuner=None)` 创建后，立即绑定专属的 `make_l2_diagnosis_callback(child_ctx, ...)`，并用**线程安全树级 `max_total_l2_runs` 原子配额 + 共享 `GpuPool.lease()`** 包装 `l2_verifier` 与 `hpo_tuner`（配额耗尽时直接返回失败 `failure_tag=BUDGET_EXHAUSTED` 且不占 GPU，保证实际 L2 执行次数严格 `<= max_total_l2_runs`；`hpo` 同样受此预算约束）；
   - **两种隔离模式**：
     - **`mode="rollout_tree"`**：逐层在 `frontier` 上并发分叉 `branch_factor` 个子分支；L1 失败分支以 `fold_reason="l1_exhausted"` 0 GPU 开销结束并保留在 `nodes` 中作为负样本；本层结束后按有效增益挑选 Top-`beam_width` 节点（优先不同 `target_region`，且未触发单榜退化护栏 / 非 `UNCONFIRMED_NOISE`；若全无显著正增益且 `expand_on_no_gain=False` 则提前结束），立即清理落选子工作区；结束后若 `paper_outcomes == "write"` 且 `split_group` 合法，按根→最优路径安全结算 `PaSaHints` 战绩；
     - **`mode="inference_funnel"`**：每层先在 CPU 并发跑 `candidate_patches` 个子分支，在主循环中拦截即将发往 `child_env.step` 的 `verify_and_run(mode='l2' | 'l2_hpo')` 调用并暂停（保留该 `pending_action`）；淘汰 L1 未通过或提前结束的候选，按补丁去重 + `target_region`/`action_type` 多样性选出最多 `eval_top_k` 个候选，立即清理未选中候选的工作区，再仅对选中 Top-`eval_top_k` 恢复执行 `child_env.step(pending_action)`（走 `GpuPool` + `max_total_l2_runs`）；取胜出者推进至下一层；落盘显式标记 `"mode": "inference_funnel"`；
   - **异常隔离与清理**：单分支抛出异常仅记入该节点 `error`，不拖垮兄弟分支；`finally` 中必清全部临时工作区，若 `episode.keep_mutable=True`，将全局最优有效节点（`best_node_id`，若无有效节点则为 `root`/`exp_0`）的模型代码保留到 `<runs_root>/<tree_id>/artifacts/exp_<base_model>`；通过 `TraceLogger(tree_out, secrets=...)` 原子落盘并脱敏 API Key。

4. **CLI 扩展（`solarevo/cli.py`）**：
   - 在 `_add_episode_options` 补充 Round 001 的 `--include-code-outline / --no-include-code-outline` 与 `--compact-tool-history / --no-compact-tool-history`；
   - 新增 `solarevo run-tree` 子命令（`--config`、复用 `_add_episode_options`、以及 `--tree-mode`、`--max-depth`、`--branch-factor`、`--beam-width`、`--max-total-l2`、`--candidate-patches`、`--eval-top-k`、`--branch-temperature`、`--workers`、`--gpus`、`--tree-out`），沿用既有 API Key 脱敏、环境变量移除与退出码规范。

5. **新增离线单元测试（`tests/test_tree_runner.py`）**：
   - 配置校验（扁平/嵌套加载、非法参数与 `api_key` 拒绝）；
   - `rollout_tree` 模式：2 层 × 4 路并发分叉、同父兄弟 `prompt_sha256` 逐字节一致（含挂载 `PaSaHints` 场景）、L1 失败分支 0 GPU 消耗且保留为节点、`max_total_l2_runs` 硬上限拦截、`beam_width` 展开与落选工作区即时回收、单分支异常不拖垮兄弟、`keep_mutable=True` 仅保留全局最优代码、多卡/单卡 `GpuPool` 租借；
   - `inference_funnel` 模式：CPU L1 过滤掉坏补丁 + 补丁去重多样性筛选后只对 Top-K 调 GPU L2；
   - `tree_trace.jsonl` 零 `null` 键、API Key 零明文泄漏、`solarevo run-tree` CLI 端到端离线测试。

## Allowed Paths

- `solarevo/tree/__init__.py`（新建）
- `solarevo/tree/config.py`（新建）
- `solarevo/tree/schema.py`（新建）
- `solarevo/tree/runner.py`（新建）
- `solarevo/episode.py`（仅允许导出/复用 `_GpuPool` / `_baseline` / `_diagnosis_module` / `_CancellableClient` 等既有内部辅助，严禁破坏现有 `EpisodeConfig` / `run_episode` / `run_batch` 签名与行为）
- `solarevo/cli.py`
- `tests/test_tree_runner.py`（新建）
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tree/advantage.py`（留待 Round 004）
- `solarevo/tree/dpo_export.py`（留待 Round 004）
- `solarevo/runtime/sft_export.py`（留待 Round 004）
- `solarevo/runtime/env.py`
- `solarevo/runtime/runner.py`
- `solarevo/runtime/prompts.py`
- `solarevo/tools/`
- `solarevo/verifiers/`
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

- 遇到阻塞（缺依赖、缺权限，或本 spec 与现有代码存在歧义/冲突）
- 需要破坏既有 8 个 CLI 子命令或 `run_episode` / `run_batch` 公共接口，或需要修改 `Allowed Paths` 之外的文件（包括既有单测）
- 同一验收测试连续 3 次修复后仍失败
