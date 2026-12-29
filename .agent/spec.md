# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 006

## Base Branch / SHA

- Branch: `agent/r005-tree-e2e-fixes`
- SHA: `6001b140a1a949b749c34ec8e5650a05161b8623`

## Target Branch

`agent/r006-tree-e2e-fixes`

## Goal

承接 Round 005 的 `NEEDS_DECISION` 裁定：**采用方案 A（全局拒绝重复 L2）**，并采纳 Round 005 回执中的两条优化建议（`inference_funnel._would_train` 同步判断、`ALREADY_SCORED` 仅在 HPO 可用时推荐 `l2_hpo`），一次性完成全部 6 项 E2E 实测缺陷修复：

1. **[P0-1] 修复 Tree-GRPO 非对称树展开与重测子节点导致的优势信号反转（`solarevo/tree/schema.py`、`solarevo/tree/runner.py`、`solarevo/tree/advantage.py`）**：
   - **标记重测节点**：`TreeNode` 新增可选字段 `is_retest: bool = False`（仅 `True` 时序列化，零 `null` 键）；`runner.py::_close` 在 `node.exp_id` 属于父上下文已有谱系（未创建新实验）时置 `node.is_retest = True`；
   - **重测节点不拖垮父节点**：`advantage.py` 识别重测节点（`node.get("is_retest")` 或兼容旧轨迹：`node.get("exp_id") and node.get("exp_id") == node.get("parent_exp_id") and node.get("marginal_gain") is None`），**绝不将其纳入父节点的子树均值回传**（其自身作为叶节点照常受惩罚或计分，不影响父节点价值）；
   - **非对称树父节点价值保底回传**：`compute_tree_advantages` 新增参数 `parent_backup: Literal["floored_blend", "child_mean"] = "floored_blend"` 与 `child_weight: float = 0.5`（须校验 `0.0 <= child_weight <= 1.0`）：
     - 默认 `parent_backup="floored_blend"`：每个有效节点先算自身直接回报 $R_{\text{self}}(u) = \text{leaf\_reward\_fn}(u, \text{path}(u), \text{tree})$；叶节点 $V(u) = R_{\text{self}}(u)$；有非重测有效子节点集合 $C(u)$ 的父节点，设 $\bar{V}_{\text{child}}(u) = \frac{1}{|C(u)|} \sum_{v \in C(u)} V(v)$，取：
       $$V(u) = (1 - \alpha)\, R_{\text{self}}(u) + \alpha\, \max\!\big(R_{\text{self}}(u),\; \bar{V}_{\text{child}}(u)\big), \quad \alpha = \text{child\_weight}$$
       确保子树继续涨分时父节点得长期潜力加成，而子树探索失败时父节点保底保留自身真实赚到的 $R_{\text{self}}(u)$，绝不再出现“赢家拿负优势、输家拿正优势”的反转；
     - `parent_backup="child_mean"` 保留原纯子树均值回传模式（供满展开对称树对照使用）。

2. **[P0-2] 全局禁止 `verify_and_run(mode='l2')` 重复训练已评分版本（方案 A：`solarevo/tools/atomic_tools.py`、`solarevo/tree/runner.py`）**：
   - 在 `verify_and_run` 的 `mode == "l2"` 分支中，在 `TRIAL_BUDGET_EXHAUSTED` 检查之后、扣除 `ctx.used_trials` / `ctx.n_l2_runs` **之前**校验 `if node.delta_gain is not None:`，直接返回 `FORMAT_ERR`（`code="ALREADY_SCORED"`），不扣预算、不调 `l2_verifier`；
   - **动态引导文案**：仅当 `ctx.allow_hpo and ctx.hpo_tuner is not None and not node.hpo_done` 时在提示中追加 `"or verify_and_run(mode='l2_hpo', ...) to tune it"`，否则只提示先用 `apply_patch` 创建新版本，避免引导模型撞上二次拒绝；
   - **`inference_funnel` 同步**：`solarevo/tree/runner.py::_would_train` 在 `arguments["mode"] == "l2"` 且 `node.delta_gain is not None` 时返回 `False`，使该调用不被静默挂起，而是立即执行并返回 `ALREADY_SCORED` 供模型自我纠正；
   - **放行既有测试调整**：允许且仅允许调整 Round 005 回执列出的 5 个依赖重复 L2 的既有测试用例（分布于 `tests/test_multi_seed_hpo.py` 2 处、`tests/test_env_fork.py` 2 处、`tests/test_verifiers_l2.py` 1 处），保持它们原有测试意图不变且不削弱断言覆盖度；`delta_gain is None` 的 `exp_0` 仍不拦截。

3. **[P0-3] 消除树分支 `Trials remaining: 1/1` 与 `NO_TRIAL_YET` 死锁，解放 Depth 1 探索（`solarevo/tree/runner.py`）**：
   - 在 `TreeRunner._open()` 中，给子分支 `fork_to(..., max_trials=self.config.max_depth - branch.depth + 1)`（例如 `max_depth=2` 时 Depth 1 显示 `Trials remaining: 2/2`，Depth 2 显示 `1/1`；分支实际仍由 `_over()` 在完成恰好 1 个折叠分段后结束），不再把 Depth 1 误报成最后 1 轮压死 `Composition` 探索；
   - 在 `TreeRunner._frozen_context(parent)` 生成发给子节点的 `PromptContext` 时：
     - 过滤掉 `ResearchContext` 可能产生的 `"This is the last trial..."`（特别是含 `"or finish with it"` 的引导语），消除与 `NO_TRIAL_YET` 的冲突；
     - 在 `PromptContext.notes` 末尾追加 1 行树分支明确约束：告知当前树深度 `(depth {next_depth}/{max_depth})`、必须基于 `{parent.exp_id}` 提出并验证一个新的改动（`apply_patch` + `l1` + `l2`，或 `verify_and_run(mode='l2_hpo', ...)`），不要直接调用 `finish` 或重测 `{parent.exp_id}`。

4. **[P1-1] 降低弱模型调用 `l2_hpo` 的门槛（`solarevo/tools/schemas.py`、`solarevo/runtime/sft_export.py`）**：
   - 在 `schemas.py` 的 `hpo_space` 描述中补一个极短示例（如 `e.g. {"train.lr":[1e-4,3e-4,1e-3]}`），同时微调其他冗余措辞确保 `len(json.dumps(OPENAI_TOOL_SCHEMAS))` **仍严格 `<= 3800`**、仅改动 `description` 字段（结构哈希 `sha256:cb5be0a3f0a33660` 保持不变）、严禁出现 `exp_m\d` / `exp_*`；
   - 将当前旧哈希 `"sha256:80faae4789aef2d3"` 加入 `solarevo/runtime/sft_export.py::_COMPATIBLE_SCHEMA_VERSIONS` 保持历史轨迹 100% 兼容导出。

5. **[P1-2] 修复多文件模型（如 M8）下 `code_outline.py` 的文件排序盲区（`solarevo/tools/code_outline.py`）**：
   - `build_code_outline` 仍以 `files` 中的入口文件（首个 `.py`，如 `transformer_models.py`）排第一；
   - 其余 `.py` 文件优先排入**被入口文件通过相对 `import`（如 `from .axial_response import ...`）直接引用的同目录模块**，其余文件按行数降序排列（同长按原序），确保如 M8 的 `axial_response.py`、`features.py` 排在 `_arrays.py` / `_parquet.py` 之前；无入口文件或解析失败时优雅回退原顺序。

6. **[P2-1] 文档修正与单测补强**：
   - 修正 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 8.2 节关于 HPO `artifacts` 的笔误（说明 `configs.yaml` 已在 `artifacts/exp_<base>/` 中保留全部调优参数），并在第 8 节补记 Round 006 口径；
   - 更新/补充离线单测覆盖全部 5 项修复（含复现真实 E2E D1 赢家 +0.055 vs D1 输家 0.0 + D2 重测/失败的零反转测试、`ALREADY_SCORED` 与动态 HPO 引导、`inference_funnel` 不挂起 `ALREADY_SCORED`、Depth 1 显示 `2/2` 与 Depth 2 去除 `"or finish with it"`、M8 薄壳相对 import 排序、新旧 `tools_schema_version` 兼容导出）。

## Allowed Paths

- `solarevo/tree/schema.py`
- `solarevo/tree/runner.py`
- `solarevo/tree/advantage.py`
- `solarevo/tools/atomic_tools.py`
- `solarevo/tools/schemas.py`
- `solarevo/tools/code_outline.py`
- `solarevo/runtime/sft_export.py`
- `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md`（仅第 8 节）
- `tests/test_tree_advantage_and_dpo.py`
- `tests/test_tree_runner.py`
- `tests/test_code_outline.py`
- `tests/test_atomic_tools.py`
- `tests/test_multi_seed_hpo.py`（仅允许调整 Round 005 回执列出的 2 个依赖重复 L2 的用例）
- `tests/test_env_fork.py`（仅允许调整 Round 005 回执列出的 2 个依赖重复 L2 的用例）
- `tests/test_verifiers_l2.py`（仅允许调整 Round 005 回执列出的 1 个依赖重复 L2 的用例）
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tree/config.py`
- `solarevo/tree/dpo_export.py`
- `solarevo/cli.py`
- `solarevo/episode.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/runner.py`
- `solarevo/runtime/prompts.py`
- `solarevo/tools/context.py`
- `solarevo/verifiers/`
- `solarevo/diagnose/`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/`
- `.agent/spec.md`
- 除 `Allowed Paths` 所列 7 个测试文件外的其余既有测试文件

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中运行完整单进程 `python -m unittest discover -s tests -v` 并在 `.agent/report.md` 如实汇报。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 遇到阻塞（缺依赖、缺权限，或本 spec 与现有代码存在歧义/冲突）
- 需要修改 `Allowed Paths` 之外的文件（含上述 3 个既有测试文件中的其他用例）
- 同一验收测试连续 3 次修复后仍失败
