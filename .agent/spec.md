# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 004

## Base Branch / SHA

- Branch: `dev`
- SHA: `e29408060b910ef39ba1b6f5e1f267c5e87ea9b5`

## Target Branch

`agent/r004-tree-dpo-advantage`

## Goal

实现 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 4.2–4.3 节与第 5 节的 `export-dpo` 部分（模块 C：Tree-GRPO/GiGPO 双层优势计算核、同父偏好对导出、`export-sft` 树轨迹兼容），并完成 Round 003 遗留的 3 项轻量收尾：

1. **Tree-GRPO / GiGPO 双层分组优势核（`solarevo/tree/advantage.py`）**：
   - 纯 Python + 标准库 `math` 实现，**零 PyTorch / veRL 依赖**；导出核心函数与数据类至 `solarevo/tree/__init__.py`；
   - **严格门控与唯一键**：
     - 拒绝任何 `trace_schema_version != "solarevo-tree/1"` 或 `mode != "rollout_tree"`（含 `inference_funnel`）的树（抛 `ValueError`）；对 `compact_tool_history: true` 默认拒绝（提供 `allow_compacted: bool = False` 可选放开）；
     - 全链路以 `(tree_id, node_id)` 为唯一标识，**绝不以 `exp_id` 做键**（兄弟节点 `exp_id` 会重复）；
     - **排除截断/异常节点**：无 `segment`、带 `error`、`segment.failure_tag == "BUDGET_EXHAUSTED"` 或 `segment.fold_reason == "not_selected"` 的节点绝不当作负样本，排除出优势计算并计入 `excluded_nodes`；若父节点全部子节点均被排除且父节点自身有效，则父节点按叶节点结算；
   - **默认叶节点复合奖励 `default_leaf_reward(node, path_nodes, tree) -> float`**（支持外部 `leaf_reward_fn` 覆盖）：
     - 沿 `root -> ... -> node`（按 `parent_node_id` 回溯）累加各节点 `marginal_gain`，按 `segment.get("trial_kind", "arch")` 拆分为 `delta_arch` 与 `delta_hpo`，落实 `doc/02_PHASE2_TO_4_ROADMAP.md` 第 3.2 节的机理-调参解耦与凸 HPO 成本项（触发 `regression_guard_triggered` 或 `UNCONFIRMED_NOISE` 的节点净增益计 0；L1 未通过或未成功执行的叶节点给执行失败惩罚 `-\lambda_fail`）；
   - **底向上子树价值回传 + 双层优势 + 去重**：
     - 有效叶节点 $V(u) = R_{\text{leaf}}(u)$；有有效子节点集合 $C(u)$ 的非叶节点 $V(u) = \frac{1}{|C(u)|} \sum_{v \in C(u)} V(v)$；
     - 每个有效节点仅输出 **1 条** `NodeAdvantage`（`weight = 1.0`，禁止按叶子数重复加权共享前缀）；
     - 全局优势 $\hat{A}_{\text{global}}(u)$：支持 `global_scope: Literal["all", "depth"] = "all"` 与 Dr. GRPO 开关 `normalize_std: bool = False`（默认仅减均值，不除标准差；设为 `True` 时除 `std + eps`，方差 $\le \epsilon$ 时为 0）；
     - 局部优势 $\hat{A}_{\text{local}}(u)$：按 `(tree_id, sibling_group_id)` 分组，强制校验同组有效兄弟 `prompt_sha256` 一致（不一致抛 `ValueError`）；对 `local_signal: Literal["value", "marginal_gain"] = "value"` 做组内归一化（遵守 `normalize_std`；兄弟数 `< 2` 或方差 $\le \epsilon$ 时为 0）；
     - 融合输出 `advantage = global_advantage + local_weight * local_advantage`（默认 `local_weight = 0.5`）；
     - 返回 `AdvantageBatch` 包含 `items`、`is_zero_variance_group`（整组所有有效节点 $V(u)$ 方差 $\le \epsilon$ 时为 `True`，供 DAPO Dynamic Sampling 跳过）、`excluded_nodes`。

2. **同父兄弟偏好对导出（`solarevo/tree/dpo_export.py`）与 CLI `solarevo export-dpo`（`solarevo/cli.py`）**：
   - 消费 `tree_trace.jsonl`（`solarevo-tree/1`）：跳过 `mode != "rollout_tree"` 并告警计数；默认跳过 `compact_tool_history: true`（`allow_compacted=True` 可放开）；
   - 仅在同 `sibling_group_id` 内配对，强制校验 `prompt_sha256` 严格一致；排除无 `segment`、带 `error`、`failure_tag == "BUDGET_EXHAUSTED"` 或 `fold_reason == "not_selected"` 的截断节点；
   - `pair_score(node)`：有效 L2 节点取 `marginal_gain`（触发 `regression_guard_triggered` 或 `failure_tag in {"UNCONFIRMED_NOISE", "BOARD_REGRESSION"}` 降权为 `min(marginal_gain, 0.0) - 0.01`）；L1 失败节点取 `-1.0`；L2 崩溃/超时节点取 `-0.5`；
   - 配对规则：`chosen` 须 `l1_passed is True`、未触发护栏且非 `UNCONFIRMED_NOISE`/`BOARD_REGRESSION`，且 `pair_score(chosen) - pair_score(rejected) >= min_margin`（默认 `max(significance_delta, 0.002)`，可覆盖）；每组最多 `max_pairs_per_group`（默认 2，优先 1 对“最优有效 vs 最差已跑 L2”+ 1 对“最优有效 vs L1 失败”）；
   - 复用 `sft_export` 的 Experience Stripping（共享 `prompt = messages[:2]` 剥离 `<external_hints>`，`chosen` / `rejected` 任一侧触发 `hint_leaks` 时按 `hint_leaks=drop|keep` 处理）、`_drop_format_error_turns`、`reasoning_mode`（`think|field|drop`）与 `tool_calls[].function.arguments` 转对象渲染；输出零 `null` 键 JSONL：`{"prompt": [...], "chosen": [...], "rejected": [...], "tools": [...], "metadata": {...}}`；
   - 在 `solarevo/cli.py` 新增 `solarevo export-dpo <tree_trace.jsonl> <dpo.jsonl>`（支持 `--min-margin`、`--max-pairs-per-group`、`--reasoning-mode`、`--strip-external-hints / --no-strip-external-hints`、`--hint-leaks`、`--allow-compacted`），校验输入输出不能为同一文件。

3. **`solarevo/runtime/sft_export.py` 兼容 `solarevo-tree/1` 树轨迹**：
   - `convert_trace_file` 自动识别 `trace_schema_version == "solarevo-tree/1"`：默认提取 `root -> best_node_id` 路径上各节点的 `segment`（按 `depth` 升序）走既有 `episode_to_sft_samples`（含 Experience Stripping、`_mask_refused_calls`、`compact_tool_history` 告警与 `drop_idle` 门控）；
   - 新增可选 CLI/函数开关 `--all-winning-branches`（默认 `False`）：开启时导出树中所有有效正增益节点（`l1_passed`、`delta_gain > significance_delta`、未触发护栏且非 `UNCONFIRMED_NOISE`）的 segment；
   - 原有 `solarevo-trace/1` 行为 100% 不变。

4. **三项轻量收尾**：
   - `solarevo/autoresearch/research_context.py` 新增公开 `ResearchContext.clone()` 方法，并在 `solarevo/tree/runner.py` 改用 `provider.clone()` 替代读取私有属性 `_source`；
   - 修复 `tests/test_tree_runner.py` 中 `test_only_the_best_code_is_kept` 的 macOS 软链路径断言（用 `kept.resolve()`）；
   - 回填 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 8 节“实现约定”，简明总结 Round 001–004 最终实现口径与已批准的 `[偏离]` 项，并将文档顶部状态更新为 `已实现`。

5. **新增离线单元测试 `tests/test_tree_advantage_and_dpo.py`**：
   - 覆盖上述 `advantage.py`、`dpo_export.py`、`cli.py::export-dpo`、`sft_export.py` 树轨迹兼容与 `ResearchContext.clone()` 全部关键路径与边界条件（纯离线、零 GPU 依赖）。

## Allowed Paths

- `solarevo/tree/__init__.py`
- `solarevo/tree/advantage.py`（新建）
- `solarevo/tree/dpo_export.py`（新建）
- `solarevo/tree/runner.py`（仅允许将 `_with_own_state` 改为调用 `ResearchContext.clone()`）
- `solarevo/autoresearch/research_context.py`（仅允许新增公开 `clone()` 方法，严禁破坏现有行为）
- `solarevo/runtime/sft_export.py`
- `solarevo/cli.py`
- `tests/test_tree_runner.py`（仅允许修复 `test_only_the_best_code_is_kept` 的 `resolve()` 路径断言）
- `tests/test_tree_advantage_and_dpo.py`（新建）
- `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md`（仅允许更新顶部状态与回填第 8 节“实现约定”）
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tree/config.py`
- `solarevo/tree/schema.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/runner.py`
- `solarevo/runtime/prompts.py`
- `solarevo/episode.py`
- `solarevo/tools/`
- `solarevo/verifiers/`
- `solarevo/diagnose/`
- `solarevo/paper_rag/`
- `.agent/spec.md`
- 除 `tests/test_tree_runner.py` 上述 1 处断言外，既有 `tests/` 下全部测试文件

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中同样运行完整单进程 `python -m unittest discover -s tests -v` 并在 `.agent/report.md` 如实汇报。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 遇到阻塞（缺依赖、缺权限，或本 spec 与现有代码存在歧义/冲突）
- 需要破坏既有 CLI 子命令、既有 `export-sft` 行为，或需要修改 `Allowed Paths` 之外的文件
- 同一验收测试连续 3 次修复后仍失败
