# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 005

## Base Branch / SHA

- Branch: `dev`
- SHA: `2dd8d9cff4880c348d7564d50ee33b882b8c9c5c`

## Target Branch

`agent/r005-tree-e2e-fixes`

## Goal

一次性修复 Gemini (`flash_lite`) 与 Claude (`Haiku`) 双模型零先验真实 E2E 树搜索实验交叉复现的全部 P0 / P1 / P2 工程缺陷：

1. **[P0-1] 修复 Tree-GRPO 非对称树展开与重测子节点导致的优势信号反转（`solarevo/tree/schema.py`、`solarevo/tree/runner.py`、`solarevo/tree/advantage.py`）**：
   - **标记重测节点**：`TreeNode` 新增可选字段 `is_retest: bool = False`（仅 `True` 时序列化，零 `null` 键）；`runner.py::_close` 在 `node.exp_id` 属于父上下文已有谱系（未创建新实验）时置 `node.is_retest = True`；
   - **重测节点不拖垮父节点**：`advantage.py` 识别重测节点（`node.get("is_retest")` 或兼容旧轨迹：`node.get("exp_id") and node.get("exp_id") == node.get("parent_exp_id") and node.get("marginal_gain") is None`），**绝不将其纳入父节点的子树均值回传**（其自身作为叶节点照常受惩罚或计分，不影响父节点价值）；
   - **非对称树父节点价值保底回传**：`compute_tree_advantages` 新增参数 `parent_backup: Literal["floored_blend", "child_mean"] = "floored_blend"` 与 `child_weight: float = 0.5`（须校验 `0.0 <= child_weight <= 1.0`）：
     - 默认 `parent_backup="floored_blend"`：每个有效节点先算自身直接回报 $R_{\text{self}}(u) = \text{leaf\_reward\_fn}(u, \text{path}(u), \text{tree})$；叶节点 $V(u) = R_{\text{self}}(u)$；有非重测有效子节点集合 $C(u)$ 的父节点，设 $\bar{V}_{\text{child}}(u) = \frac{1}{|C(u)|} \sum_{v \in C(u)} V(v)$，取：
       $$V(u) = (1 - \alpha)\, R_{\text{self}}(u) + \alpha\, \max\!\big(R_{\text{self}}(u),\; \bar{V}_{\text{child}}(u)\big), \quad \alpha = \text{child\_weight}$$
       确保子树继续涨分时父节点得长期潜力加成，而子树探索失败时父节点保底保留自身真实赚到的 $R_{\text{self}}(u)$，绝不再出现“赢家拿负优势、输家拿正优势”的反转；
     - `parent_backup="child_mean"` 保留原纯子树均值回传模式（供满展开对称树对照使用）。

2. **[P0-2] 禁止 `verify_and_run(mode='l2')` 重复训练已评分版本（`solarevo/tools/atomic_tools.py`）**：
   - 在 `verify_and_run` 的 `mode == "l2"` 分支、扣除 `ctx.used_trials` 与 `ctx.n_l2_runs` **之前**校验：`if node.delta_gain is not None:` 直接返回 `FORMAT_ERR`（`code="ALREADY_SCORED"`），不扣预算、不调 `l2_verifier`，提示模型先用 `apply_patch` 创建新版本，或改用 `verify_and_run(mode='l2_hpo', ...)` 调参；
   - **重要兼容性红线**：严禁拦截 `delta_gain is None` 的 `exp_0`（既有单测 `runtime_fixtures.score_baseline()` 与 `test_atomic_tools.py` 会显式验证 `exp_0`）；但在 `TreeRunner._plant()` 可不改 `exp_0.delta_gain` 保持 `test_tree_runner.py` 兼容，Depth 2+ 所有已评分父节点（`exp_1`、`exp_2`…）均有 `delta_gain is not None`，将被 100% 拦截。

3. **[P0-3] 消除树分支 `Trials remaining: 1/1` 与 `NO_TRIAL_YET` 死锁，解放 Depth 1 探索（`solarevo/tree/runner.py`）**：
   - 在 `TreeRunner._open()` 中，给子分支 `fork_to(..., max_trials=self.config.max_depth - branch.depth + 1)`（例如 `max_depth=2` 时，Depth 1 看到 `Trials remaining: 2/2`，Depth 2 看到 `Trials remaining: 1/1`；分支实际仍由 `_over()` 在完成恰好 1 个折叠分段后结束），不再把 Depth 1 误报成最后 1 轮压死 `Composition` 宏观探索；
   - 在 `TreeRunner._frozen_context(parent)` 生成发给子节点的 `PromptContext` 时：
     - 过滤掉 `ResearchContext` 可能产生的 `"This is the last trial..."`（特别是含 `"or finish with it"` 的引导语），避免与子分支 `NO_TRIAL_YET` 冲突；
     - 在 `PromptContext.notes` 末尾追加 1 行树分支明确约束：告知当前树深度 `(depth {next_depth}/{max_depth})`、必须基于 `{parent.exp_id}` 提出并验证**一个新的改动**（`apply_patch` + `l1` + `l2`，或 `verify_and_run(mode='l2_hpo', ...)`），**不要直接调用 `finish` 或重测 `{parent.exp_id}`**。

4. **[P1-1] 降低弱模型调用 `l2_hpo` 的门槛（`solarevo/tools/schemas.py`、`solarevo/runtime/sft_export.py`）**：
   - 在 `schemas.py` 的 `hpo_space` 描述中补一个极短示例（如 `e.g. {"train.lr":[1e-4,3e-4,1e-3]}`），同时微调其他冗余措辞确保 `len(json.dumps(OPENAI_TOOL_SCHEMAS))` **仍严格 `<= 3800`**、仅改动 `description` 字段（结构哈希 `sha256:cb5be0a3f0a33660` 保持不变）、严禁出现 `exp_m\d` / `exp_*`；
   - 将当前旧哈希 `"sha256:80faae4789aef2d3"` 加入 `solarevo/runtime/sft_export.py::_COMPATIBLE_SCHEMA_VERSIONS` 保持历史轨迹 100% 兼容导出。

5. **[P1-2] 修复多文件模型（如 M8）下 `code_outline.py` 的文件排序盲区（`solarevo/tools/code_outline.py`）**：
   - `build_code_outline` 仍以 `files` 中的入口文件（首个 `.py`，如 `transformer_models.py`）排第一；
   - 其余 `.py` 文件不再纯按字母序截取前 `max_files` 个，而是优先排入**被入口文件通过相对 `import`（如 `from .axial_response import ...`）直接引用的同目录模块**，其余文件按行数降序排列（确保如 M8 的 `axial_response.py`、`features.py` 排在 `_arrays.py` / `_parquet.py` 之前）；无入口文件或解析失败时优雅回退原顺序。

6. **[P2-1] 文档修正与单测补强**：
   - 修正 `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 8.2 节关于 HPO `artifacts` 的笔误（说明 `configs.yaml` 已在 `artifacts/exp_<base>/` 中保留全部调优参数），并在第 8 节补记 Round 005 的口径变更；
   - 更新/补充离线单测覆盖以上 5 项修复：
     - 复现本次真实 E2E 的“D1 赢家 +0.055 vs D1 输家 0.0，D2 重测或双双失败”场景，验证默认 `floored_blend` 下 `n_1_0` 优势严格为正且远大于 `n_1_1`（零反转！），同时验证 `child_mean` 模式与 `is_retest` 标记；
     - 验证 `verify_and_run(mode='l2')` 拒绝已评分版本返回 `ALREADY_SCORED` 且不扣预算；
     - 验证树搜索 Depth 1 看到 `Trials remaining: 2/2`、Depth 2 无 `"or finish with it"` 误导、且树分支约束语同父兄弟一致（`prompt_sha256` 仍逐字节相等）；
     - 验证 `code_outline` 在类似 M8 的薄壳入口文件（`from .axial_response import ...` + 多个 `_*.py` 小文件）下优先大纲化 `axial_response.py` 与大文件；
     - 验证新旧 `tools_schema_version` 均兼容 `export-sft` 且 schema 长度 `<= 3800`。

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
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tree/config.py`
- `solarevo/tree/dpo_export.py`
- `solarevo/cli.py`
- `solarevo/episode.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/runner.py`
- `solarevo/runtime/prompts.py`
- `solarevo/verifiers/`
- `solarevo/diagnose/`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/`
- `.agent/spec.md`
- 除 `Allowed Paths` 所列 4 个测试文件外的其余既有测试文件

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中运行完整单进程 `python -m unittest discover -s tests -v` 并在 `.agent/report.md` 如实汇报。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 遇到阻塞（缺依赖、缺权限，或本 spec 与现有代码存在歧义/冲突）
- 需要破坏既有单链测试或 `Allowed Paths` 之外的文件
- 同一验收测试连续 3 次修复后仍失败
