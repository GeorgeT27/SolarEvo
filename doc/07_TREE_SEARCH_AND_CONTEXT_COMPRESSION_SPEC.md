# 树状并发 Auto-Research、小模型上下文压缩与 Tree-GRPO 接口设计规范

> **状态**：已实现（2026-12-28，见第 8 节）；尚未在真实 GPU、真实模型与真实数据上验证。
> **致实施 Coding AI Agent（Claude）——协作 SOP 必读**：
> 1. 动手前请先通读 [00_PROJECT_OVERVIEW.md](00_PROJECT_OVERVIEW.md)、[01_PHASE1_DESIGN_SPEC.md](01_PHASE1_DESIGN_SPEC.md)、[03_AUTORESEARCH_POLICY_SPEC.md](03_AUTORESEARCH_POLICY_SPEC.md) 及本文档，并核对 `solarevo/runtime/env.py`、`solarevo/tools/context.py`、`solarevo/verifiers/workspace.py`、`solarevo/episode.py` 现状。
> 2. **先审后写**：若发现本文某项接口与现有代码存在冲突，或有更简洁的工程取舍，请先输出简短《设计评审》并把差异项显式标注 **`[偏离]`** 报审，获批后再编码。
> 3. **自主边界**：本文锁定外部契约、安全不变量、数据结构、防 RL 偏差红线与验收用例；内部辅助类划分、私有方法组织由实施者按项目现有极简风格自主设计。
> 4. **交付闭环**：完成实现并通过全量 `python3 -m unittest discover -s tests -v` 后，在本文件末尾补充“实现约定”章节记录最终口径与实测细节。

---

## 1. 背景动机、设计目标与明确“不做”边界

### 1.1 核心动机
SolarEvo 终局需将专精轻量模型（`Qwen 7B / 8B / 27B` 乃至更小参数模型）迁至南网受限单卡现场高速运行，同时在 Phase 4 通过 `veRL` 完成 `Offline DPO + GRPO` 后训练。当前单链设计在两处存在瓶颈：
1. **单 Trial 内上下文噪音**：虽然 `SolarEvoEnv` 已通过 Trial 级 State Folding 解决了跨轮上下文爆炸，但单轮内盲读多段代码（`read_code` 每次 120 行）与工具 Schema 体积（当前 ~1,680 Token）仍会推高单段长度，易诱发中小模型 Context Rot 与 `target_block` 幻觉。
2. **独立链式采样在 DPO/GRPO 下效率与信用分配受限**：SolarEvo 的 L2 训练以分钟计，传统 $G=8$ 条全独立长链既无法复用前缀训练状态，又存在多轮终局优势广播导致的信用分配模糊问题。

### 1.2 三大解耦目标（按优先级与依赖顺序）
- **模块 A（零 Agent 成本上下文压缩）**：纯 Python AST 符号大纲注入 + 5 工具 Schema 描述瘦身 + 推理期可选过期观测折叠。
- **模块 B（同构并发分叉原语 + 树搜索调度器 `solarevo/tree/`）**：在 `WorkspaceManager` / `ToolContext` / `SolarEvoEnv` 上提供无侵入 `fork` 能力，由纯 Python `TreeRunner` 驱动两种严格隔离的模式：
  1. `rollout_tree`（产轨 / Stage 1 DPO / Phase 4 Tree-GRPO）：同父节点无偏并发分叉，保留全量兄弟分支（含 CPU L1 失败负样本）；
  2. `inference_funnel`（推理期提分）：并行生成候选补丁 → CPU 秒级 L1 漏斗过滤 → Top-K 进 GPU L2。
- **模块 C（树状轨迹落盘、同父 DPO 导出与 Tree-GRPO 双层优势核）**：定义 `solarevo-tree/1` 轨迹格式；提供 `solarevo export-dpo` 导出严格同起点偏好对；提供零 PyTorch/veRL 依赖的 `solarevo.tree.advantage` 计算 GiGPO/Tree-GRPO 双层分组优势与共享前缀去重权重。

### 1.3 明确“不做”（硬性红线）
- **不做角色分工型 Multi-Agent（Planner / Coder / Debugger 串联对话）**：强顺序耦合改码任务中多角色交接会显著掉点并破坏 Phase 4 单模型 RL 信用分配。
- **不改动 5 个原子工具的名称、参数语义与读写白名单**，不暴露裸 `bash`，不破坏现有单链 `solarevo run / batch / export-sft` 行为与全量单测。
- **严禁在单链 `SolarEvoEnv` 内部黑盒塞入 Best-of-N 选优**：避免破坏 GRPO 的 On-policy 无偏性与 DAPO 组内方差。
- **不引入重型外部 Agent 编排框架**（如 LangGraph / AutoGen）或 LLM-as-a-Judge 裁判；**不直接修改或强耦合 `veRL` 训练器代码**。

---

## 2. 模块 A：确定性上下文压缩（`solarevo/tools/` 与 `solarevo/runtime/`）

### 2.1 纯 Python AST 符号大纲（替代 Code Explorer Sub-Agent）
- **新增纯函数模块**（建议 `solarevo/tools/code_outline.py`）：
  - 输入：`workspace_root: Path` 与 `files: Sequence[Tuple[str, int]]`（来自 `ToolContext.list_files`）。
  - 行为：仅扫描 `model_dir` 下最多 `max_files=4` 个 `.py` 文件（按 `list_files` 既有优先级，确保入口文件 `transformer_models.py` 始终排第一），使用标准库 `ast.parse` 提取顶层 `class` 与 `def`（含类内方法）的精确 1-based 行号区间 `L<start>-L<end>`。
  - **紧凑输出示例**：
    ```text
    Code outline (line ranges for read_code):
    - forecast_backbones/exp_m6/transformer_models.py: class TransformersAdaptedM6Model (L24-L480: __init__ L28-L112, forward L310-L445, compute_loss L447-L478)
    - forecast_backbones/exp_m6/nw_pv_loss.py: class NWPVLoss (L10-L95: forward L32-L95)
    ```
  - **健壮性与硬预算**：
    - 总字符硬上限 `max_chars=900`（约 ≤250 Token），超限时按文件顺序截断并加 `...`；
    - 遇到 `SyntaxError`（例如模型刚写入了损坏的补丁）或 `OSError` / 解码异常时**静默跳过该文件**，绝不抛异常中断 Prompt 渲染。
- **注入点**：
  1. `solarevo/runtime/prompts.py::render_user_prompt`：当 `code_outline` 非空时，紧跟 `Model directory` 文件清单渲染（可通过 `EpisodeConfig.include_code_outline: bool = True` 开关控制，确保旧单测或对照实验可关闭）。
  2. `solarevo/tools/atomic_tools.py::apply_patch`：当 `mode="replace_block"` 报 `TARGET_NOT_FOUND` 时，在 `error.extra` 中附带该文件的 `total_lines` 与紧凑 `outline`（若为 `.py` 文件）及一句提示 `Use read_code on the relevant line range first.`，抑制弱模型凭空捏造 `target_block`。

### 2.2 `OPENAI_TOOL_SCHEMAS` 瘦身与版本兼容
- **目标**：精简 `solarevo/tools/schemas.py` 中冗长的 `description` 文本（当前 ~5,878 chars / ~1,680 Token，压缩至 **≤ 3,800 chars / ~1,100 Token**）。
- **硬性不变量**：
  - 5 个工具的 `name`、所有 `properties` 键名、`type`、`enum`、`required`、`additionalProperties: False`、`minLength` / `minProperties` / `maxProperties` **一字不改**；
  - 压缩后的 `tools_schema_version` 会产生新 sha256，必须把压缩前的现行哈希加入 `solarevo/runtime/sft_export.py::_COMPATIBLE_SCHEMA_VERSIONS`，确保历史 `trace.jsonl` 100% 可导出。

### 2.3 推理期可选“过期观测折叠”（严守 veRL 无重分词漂移红线）
- **红线说明**：Phase 4 `veRL` 在线 RL 要求同一分段内已采样 token 前缀**严禁事后改写**。因此**绝不允许修改 `SolarEvoEnv._messages` 中的历史消息**。
- **正确分层**：在 `solarevo/runtime/runner.py`（仅 HTTP 推理发送层）提供可选视图函数 `compact_messages_for_request(messages, *, keep_recent_reads=2)`，由 `EpisodeConfig.compact_tool_history: bool = False` 控制（**默认关闭**，仅在受限小上下文纯推理现场按需开启）：
  - 仅作用于发给 `client.complete(...)` 的临时浅拷贝，落盘的 `trace.jsonl` 始终保持完整原文；
  - 规则：在同一分段内，保留最近 `keep_recent_reads` 次 `read_code` 的完整返回；更早的 `read_code` 返回替换为 `{"ok":true,"compacted":true,"note":"earlier read_code(<path>:<start>-<end>) omitted; call read_code again if needed"}`；若后续已出现成功的 `verify_and_run(mode='l1')`，更早的失败 `l1` 报错 `message` 截断为单行摘要。
  - 若某 Episode 开启了 `compact_tool_history=True`，在 `metadata` 中写入 `"compact_tool_history": true`，`sft_export` 默认保留警告（产轨采集期应保持 `False`，保证训推上下文分布一致）。

---

## 3. 模块 B：并发分叉原语与纯 Python 树搜索引擎

### 3.1 三层零破坏分叉原语（不破坏现有单链接口）

#### (1) `WorkspaceManager.fork_workspace(...)`（`solarevo/verifiers/workspace.py`）
```python
def fork_workspace(
    self,
    source_workspace: PathLike,
    episode_id: Optional[str] = None,
    *,
    snapshot_dir: Optional[PathLike] = None,
) -> Path:
```
- **安全与隔离不变量**：
  1. 分叉前先对 `source_workspace` 执行 `self.verify_frozen(source_workspace)`，防止把被污染的冻结区传播给子分支；
  2. 在 `<runs_root>/<new_episode_id>/workspace` 原子创建全新独立工作区（沿用 `.workspace.partial` + `rename` 与线程锁 `_records` 注册，冻结区真实拷贝，绝不跨工作区 symlink）；
  3. 若提供 `snapshot_dir`（父节点 `exp_k` 的 `.solarevo_snapshots/<exp_k>` 目录），将其中的 `forecast_backbones/exp_<base_model>/` 覆盖写入新工作区可变目录（校验无越界/软链）；否则拷贝 `source_workspace` 当前可变目录；
  4. 每个子工作区拥有独立 `cleanup` 生命周期与 `verify_frozen` 校验；删除子工作区绝不影响父工作区或其他兄弟工作区。

#### (2) `ToolContext.fork_to(...)`（`solarevo/tools/context.py`）
```python
def fork_to(
    self,
    new_workspace: Path | str,
    *,
    target_exp_id: Optional[str] = None,
    max_trials: Optional[int] = None,
    l1_verifier: Optional[L1VerifierFn] = None,
    l2_verifier: Optional[L2VerifierFn] = None,
    hpo_tuner: Optional[HpoTuner] = None,
) -> "ToolContext":
```
- **语义与不变量**：
  1. `target_exp_id` 默认为 `self.current_exp_id`；校验其存在于 `self.lineage`；
  2. 新 `ToolContext` 绑定 `new_workspace` 与全新 `.solarevo_snapshots` 目录，深拷贝 `lineage`（所有 `ExperimentNode` 深拷贝）与 `diagnoses`，并将所有历史节点的 `snapshot_dir` 拷贝/重映射到新工作区快照目录（或对 `target_exp_id` 立刻打一份独立快照并确保 `restore_snapshot` 仅操作新工作区，**严禁子分支回滚时读写父工作区的磁盘目录**）；
  3. `current_exp_id = target_exp_id`，`_exp_counter` 继承自父上下文（保证子分支新建 `exp_k` ID 不与祖先冲突），`used_trials` 按 `max_trials` 独立计数（单步树节点分叉时通常设为 `max_trials = 1`，即每子分支恰好消耗 1 次 Trial）；
  4. 回调 `l1_verifier` / `l2_verifier` / `hpo_tuner` 默认继承或允许调用方为子分支重新绑定专属 `on_l2_complete`（注意：**必须重新绑定指向子 `ToolContext` 的 `make_l2_diagnosis_callback(child_ctx, ...)`**，绝不能误把子分支的诊断写回父 `ctx.diagnoses` 造成并发写竞态！）。

#### (3) `SolarEvoEnv.fork(...)`（`solarevo/runtime/env.py`）
```python
def fork(
    self,
    child_ctx: ToolContext,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    context_provider: Optional[ContextProvider] = None,
    max_steps: Optional[int] = None,
) -> "SolarEvoEnv":
```
- **边界与同起点不变量（Tree-GRPO / GiGPO 生命线）**：
  1. **仅允许在干净分段边界分叉**：若当前分段已有未折叠的 assistant 轮次（即 `len(self._token_ids) > 0`），直接抛 `RuntimeError("Can only fork SolarEvoEnv at a clean segment boundary")`；
  2. 子环境继承父环境的 `_lineage_parents`、`_visible_exp_ids`、已折叠 `segments` 的只读历史拷贝（用于 `ResearchContext` 渲染一致的 `Lineage Table` / `ROI Ledger` / 归因），但 `child_env.segments` 导出本节点自身新折叠的分段时须能区分“历史上下文分段”与“本分叉新产生的分段”（可通过 `fork_segment_offset` 标记，避免把祖先消息重复写入子节点 `trace`！）；
  3. **Prompt 逐字节一致不变量**：从同一父状态并发分叉出的 $B$ 个子环境，若挂载相同确定性 `context_provider`（或静态冻结的父 `PromptContext` 快照），它们新开启分段生成的 `[system, user]` 消息及其 `sha256` 必须**逐字节完全一致**。
     - *重要细节*：若开启了 `PaSaHints`（含状态计数 `_shown`），在并发分叉前须**在父节点先一次性生成本层共享的 `PromptContext`**（或冻结 `external_hints`），再只读分发给全部兄弟分支，防止并发线程同时修改同一 `PaSaHints` 实例导致兄弟看到不同论文、破坏同父对照组公平性！

### 3.2 新增包结构：`solarevo/tree/`

```text
solarevo/tree/
├── __init__.py       # 公共导出
├── config.py         # TreeSearchConfig（校验参数与防组合爆炸硬上限）
├── schema.py         # TreeNode / TreeRecord / prompt_sha256（solarevo-tree/1，零 null 键）
├── runner.py         # TreeRunner（rollout_tree & inference_funnel 两种隔离模式）
├── advantage.py      # 纯 Python Tree-GRPO / GiGPO 双层优势 + 共享前缀去重权重
└── dpo_export.py     # 同父兄弟节点 → Offline DPO 偏好对导出（含 Experience Stripping）
```

### 3.3 `TreeSearchConfig`（`solarevo/tree/config.py`）

组合既有 `EpisodeConfig`，不污染单链配置类：
- `episode: EpisodeConfig`（复用全部数据、模型、L2、HPO、噪声、文献库配置）
- `mode: Literal["rollout_tree", "inference_funnel"] = "rollout_tree"`
- `max_depth: int = 2`（树的最大 Trial 深度，建议 2–3，浅而宽）
- `branch_factor: int = 4`（`rollout_tree` 模式每个父节点并发分叉数 $B \ge 2$）
- `beam_width: int = 1`（每层结束后选出多少个有效节点进入下一层继续分叉，$1 \le \text{beam\_width} \le \text{branch\_factor}$）
- `max_total_l2_runs: int = 10`（整棵树的 L2 GPU 训练硬上限，防算力爆炸）
- `branch_workers: int = 4`（LLM 采样与 CPU L1 并发线程数）
- `gpus: Tuple[str, ...] = ()`（经共享 `_GpuPool` 分配 L2 训练设备；空则复用 `episode.cuda_visible_devices`）
- `candidate_patches: int = 3` / `eval_top_k: int = 1`（仅 `inference_funnel` 模式有效：每轮先并行生成 $M$ 个补丁过 CPU L1，再挑 Top-$K$ 进 GPU L2）
- `branch_temperature: Optional[float] = None`（并发采样时可覆盖 LLM 温度以保证兄弟分支多样性，如 `0.8`）
- `tree_out: Optional[str] = None`（默认 `<runs_root>/tree_trace.jsonl`）

### 3.4 `TreeRunner` 两种隔离运行模式（`solarevo/tree/runner.py`）

#### 模式 1：`mode="rollout_tree"`（产轨 / Offline DPO / Tree-GRPO 采集）
1. **根节点预热**：复用现有 `episode._baseline(...)` 预热或命中 `BaselineCache`，创建根工作区 `root_ws` 与根 `SolarEvoEnv`（位于 `exp_0`）。
2. **逐层并发分叉（`depth = 1 .. max_depth`）**：
   - 对当前活跃父节点集合 `frontier`（第 1 层仅 `[root]`）中的每个父节点 `parent`：
     - 先在父节点计算一次冻结的 `PromptContext`（含诊断、归因、账本、可选 PaSa 提示），保证同组兄弟输入严格一致；
     - 并发 `fork` 出 `branch_factor` 个子工作区 + 子 `ToolContext` + 子 `SolarEvoEnv`（每子分支预算为**恰好 1 次 Trial**：完成一次 `l2_result`、`l2_hpo`、`l1_exhausted`、`rollback`、`finish` 或 `max_turns` 即折叠结束该子节点）；
     - **L1 廉价负样本**：子分支若在 `max_l1_retries` 内 L1 均失败，直接在 CPU 上以 `fold_reason="l1_exhausted"` 结束，**0 GPU L2 消耗**，但**完整保留为树中兄弟节点**（供 DPO/Tree-GRPO 充当高质量负样本）；
     - **GPU L2 租借与预算门控**：子分支调用 `l2` / `l2_hpo` 前先通过线程安全计数器申请 `max_total_l2_runs` 配额并从 `GpuPool` 租借 GPU；若配额耗尽，立即拒绝并返回 `TRIAL_BUDGET_EXHAUSTED` 折叠，保证绝不超支；
     - 为每个子节点计算 `marginal_gain`（相对 `parent.exp_id` 的边际增益，未跑 L2 则省略）与 `prompt_sha256`（对初始 `[system, user]` 规范 JSON 求 sha256）。
3. **本层剪枝与下一层 Beam 选择（PATR 思路）**：
   - 收集本层所有子节点，过滤掉 L1 失败、L2 失败、无代码变更或触发单榜退化护栏的节点；
   - 仅保留相对父节点或 `exp_0` 有效（优先 `delta_gain > significance_delta` 且未触发护栏；若均无显著正增益但仍有 L2 完赛节点，可配置 `expand_on_no_gain: bool = False` 默认停止展开避免浪费 GPU）；
   - 按 `delta_gain` 降序（同分优先不同 `target_region` 保证多样性）选出 Top-`beam_width` 个节点作为下一层 `frontier`，保留其工作区，**立即 `cleanup` 其余落选分支的工作区**以防磁盘膨胀！
4. **收尾与产物留存**：
   - 整棵树结束后，定位全局最优有效节点 `best_node_id`（全部无效则为 `root`）；若 `keep_mutable=True`，将其 `exp_<base_model>` 保留至 `<runs_root>/<tree_id>/artifacts/`；
   - 清理全部残留临时工作区；原子追加写入 `tree_trace.jsonl`（复用 `TraceLogger` 的 `flock` 与 API Key 脱敏）。

#### 模式 2：`mode="inference_funnel"`（南网单卡 / 线上推理提分，严格禁用于在线 GRPO）
1. 每轮从当前最优节点出发，在 CPU 并发 `fork` 出 `candidate_patches` 个轻量分支，**暂停在 L1 通过之后**（拦截器/单步状态控制：子分支完成 `apply_patch` + `verify_and_run(mode='l1')` 后暂停，**不立即触发 L2**）；
2. 淘汰所有 L1 未通过的候选；从通过 L1 的候选中按规则挑选最多 `eval_top_k` 个（优先补丁 diff 互不相同、覆盖不同 `target_region` / `action_type`，且不重复历史失败假设）；
3. 仅对选中的 Top-`eval_top_k` 个分支经 `GpuPool` 串行/并行执行 `verify_and_run(mode='l2')`，更新诊断与账本；
4. 取 L2 胜出者推进到下一层，重复至 `max_depth` 或提前 `finish`。
5. 落盘记录显式标注 `"mode": "inference_funnel"`，下游 `dpo_export` 与 `advantage` 模块强制校验并拒绝消费该模式数据。

---

## 4. 模块 C：树状轨迹 Schema、DPO 导出与 Tree-GRPO 双层优势核

### 4.1 `tree_trace.jsonl` 落盘规范（`solarevo-tree/1`）
每行一棵完整探索树，严格沿用 `drop_nulls` 零 `null` 键约定：
```json
{
  "trace_schema_version": "solarevo-tree/1",
  "tools_schema_version": "sha256:...",
  "tree_id": "tree_20261228_001",
  "mode": "rollout_tree",
  "base_model": "m6",
  "station_id": "station_01",
  "split_group": "held_in",
  "model": "deepseek-v4.1-flash",
  "policy": "dual_track",
  "prompt_version": "sha256:...",
  "significance_delta": 0.002,
  "max_depth": 2,
  "branch_factor": 4,
  "beam_width": 1,
  "root_node_id": "root",
  "best_node_id": "n_2_1",
  "best_exp_id": "exp_5",
  "best_delta_gain": 0.0142,
  "total_l2_runs": 6,
  "total_hpo_runs": 1,
  "nodes": [
    {
      "node_id": "n_1_0",
      "parent_node_id": "root",
      "depth": 1,
      "sibling_group_id": "root:d1",
      "prompt_sha256": "sha256:...",
      "parent_exp_id": "exp_0",
      "exp_id": "exp_1",
      "l1_passed": true,
      "delta_gain": 0.0085,
      "marginal_gain": 0.0085,
      "target_region": "covariate_fusion",
      "slice_effect": "clear:+0.05,ramp:-1.30",
      "segment": { "...": "与 solarevo-trace/1 的单段 FoldedSegment 结构完全一致" }
    }
  ]
}
```
- **与 `export-sft` 互通**：`sft_export.py` 新增轻量识别逻辑——若输入行的 `trace_schema_version == "solarevo-tree/1"`，默认提取 `root → best_node_id` 路径上的 `segment` 序列（或经 `--all-winning-branches` 提取所有有效正增益节点）转为标准 SFT 样本，同样走 Experience Stripping 与 `FORMAT_ERR` mask。

### 4.2 同父兄弟偏好对导出（`solarevo/tree/dpo_export.py`）
- **输入约束**：仅接受 `mode == "rollout_tree"`；遇 `inference_funnel` 跳过并计数警告。
- **配对不变量**：
  1. 仅在同一个 `sibling_group_id` 内配对，且强制校验两节点 `prompt_sha256` 严格一致；
  2. 节点排序分 `pair_score(node)` 定义（确定性、无黑盒）：
     - 有效 L2 节点：`marginal_gain`（触发单榜退化护栏或 `UNCONFIRMED_NOISE` 视作无效/降权至 `min(marginal_gain, 0.0) - 0.01`）；
     - L1 失败节点（`l1_passed == False`）：固定惩罚分 `-1.0`（充当高质量语法/契约负例）；
     - L2 运行崩溃/超时节点：固定惩罚分 `-0.5`。
  3. 仅当 `chosen.l1_passed is True`、`chosen` 未触发退化护栏且 `pair_score(chosen) - pair_score(rejected) >= min_margin`（默认 `max(significance_delta, 0.002)`）时生成偏好对；
  4. 每个 `sibling_group_id` 最多导出 `max_pairs_per_group`（默认 2，优先选“最优有效 vs 次优/跌分 L2”和“最优有效 vs L1 失败”各 1 对，兼顾策略优化与代码可执行性）；
  5. **Experience Stripping 一致性**：对 `prompt_messages` 剥离 `<external_hints>`，分别对 `chosen` 与 `rejected` 检测 `hint_leaks`（默认 `drop`），同步剥离无工具调用的格式错误轮次，输出标准 DPO JSONL：
     `{"prompt": [...], "chosen": [...], "rejected": [...], "tools": [...], "metadata": {...}}`（零 `null` 键）。

### 4.3 Tree-GRPO / GiGPO 双层分组优势计算核（`solarevo/tree/advantage.py`）
纯 Python + 标准库 `math` 实现，零 PyTorch/veRL 依赖，供 Phase 4 `veRL` Rollout 结束后直接调用：
- **输入**：一个 Batch 内同一任务/场站的若干 `TreeRecord`（要求全为 `mode == "rollout_tree"`），以及可插拔叶节点奖励函数 `leaf_reward_fn(node, tree) -> float`（默认实现直接复用 [02_PHASE2_TO_4_ROADMAP.md](02_PHASE2_TO_4_ROADMAP.md) 第 3.2 节的机理/调参解耦与凸成本复合公式）。
- **核心算法不变量（严格防 3 大 RL 坑）**：
  1. **树节点去重（防共享前缀过拟合）**：输出的每条 `NodeAdvantage` 对应树中**唯一一个 `node_id`**，每个节点在梯度更新中权重为 `1.0`，绝不按其下游叶子数重复复制父节点 token；
  2. **底向上子树价值回传（零 Critic）**：
     $$V(u) = \begin{cases} R_{\text{leaf}}(u), & u \text{ 为叶节点} \\ \frac{1}{|C(u)|} \sum_{v \in C(u)} V(v), & u \text{ 有子节点集合 } C(u) \end{cases}$$
  3. **双层分组优势（GiGPO + Tree-GRPO + Dr. GRPO 开关）**：
     - **全局优势 $\hat{A}_{\text{global}}(u)$**：在 Batch 内同深度或同组全树节点上，对 $V(u)$ 减去组均值；`normalize_std: bool = False` 时（遵循 Dr. GRPO 避免 Difficulty Bias）不除以标准差，设为 `True` 时除以 `std + eps`；
     - **同父局部优势 $\hat{A}_{\text{local}}(u)$**：在 `sibling_group_id` 内部（仅当兄弟数 $\ge 2$ 且有非零方差时），对同父兄弟的 $V(u)$（或可配 `local_signal="value" | "marginal_gain"`）做组内归一化；兄弟数 `< 2` 或全相等时 $\hat{A}_{\text{local}}(u) = 0$；
     - **融合输出**：$\hat{A}(u) = \hat{A}_{\text{global}}(u) + \omega \cdot \hat{A}_{\text{local}}(u)$（默认 `local_weight = 0.5`）；
  4. **DAPO 零方差组标记**：若整组节点所有 $V(u)$ 方差 $\le \epsilon$，返回 `is_zero_variance_group = True` 供 `veRL` Dynamic Sampling 直接跳过。

---

## 5. CLI 入口扩展（`solarevo/cli.py`）

新增 2 个子命令，保持原有 8 个子命令参数与退出码 100% 不变：
1. **`solarevo run-tree`**：
   - `--config <tree.yaml>`（顶层包含 `episode` 字段与 `TreeSearchConfig` 字段，或扁平合并配置）
   - 常用覆盖项：`--tree-mode rollout_tree|inference_funnel`、`--max-depth`、`--branch-factor`、`--beam-width`、`--max-total-l2`、`--workers`、`--gpus`、`--tree-out`、`--keep-mutable`
   - 退出码与日志/脱敏策略完全对齐 `solarevo run / batch`（stdout 输出单行 JSON 摘要，进度与错误走 stderr，执行期间剥离环境变量中的 API Key）。
2. **`solarevo export-dpo <tree_trace.jsonl> <dpo.jsonl>`**：
   - `--min-margin`、`--max-pairs-per-group`、`--reasoning-mode think|field|drop`、`--strip-external-hints / --no-strip-external-hints`、`--hint-leaks drop|keep`。

---

## 6. 强制离线单元测试与验收标准

全部单测必须使用 fake LLM / fake L1 / fake L2 **纯离线跑通（零 GPU、零外网依赖）**：

1. **`tests/test_code_outline.py`**：
   - 正确提取多类/嵌套方法行号区间、严格遵守 `max_chars` 上限、对含语法错误文件静默容错；
   - `apply_patch` 报 `TARGET_NOT_FOUND` 时返回行数与大纲提示；
   - `OPENAI_TOOL_SCHEMAS` 体积压缩达标且字段结构与旧版等价；旧 `tools_schema_version` 的历史 trace 仍可被 `export-sft` 无报错导出；
   - `compact_tool_history=True` 仅压缩请求副本，落盘 `trace.jsonl` 保持原始完整消息。
2. **`tests/test_env_fork.py`**：
   - `WorkspaceManager.fork_workspace` 校验父冻结完整性、子工作区修改/删除绝不影响父工作区及其他兄弟；
   - `ToolContext.fork_to` 隔离快照与 `diagnoses`，子分支 `rollback` 与 `on_l2_complete` 不污染父上下文；
   - `SolarEvoEnv.fork` 拒绝在未折叠分段中途分叉；同父并发分叉 $B$ 个子环境产生的初始 `[system, user]` 的 `prompt_sha256` 逐字节一致（含挂载 `PaSaHints` 场景）。
3. **`tests/test_tree_runner.py`**：
   - `rollout_tree` 模式：2 层 × 4 路分叉全流程；L1 失败分支不扣 L2 配额但保留为树节点；`max_total_l2_runs` 达到后正确拒绝后续 L2；单分支异常不拖垮兄弟；全部临时工作区被回收且 `keep_mutable=True` 仅保留全局最优代码；
   - `inference_funnel` 模式：CPU L1 过滤掉坏补丁后只对 Top-K 调 L2；
   - `tree_trace.jsonl` 零 `null` 键、API Key 零明文泄漏、`export-sft` 可提取最优路径导出。
4. **`tests/test_tree_advantage_and_dpo.py`**：
   - `advantage.py`：共享父节点严格只输出 1 条记录且 $V(u)$ 等于子树均值；双层优势数值与手算解析解一致；单兄弟/零方差组防除零且正确标记 `is_zero_variance_group`；对 `mode="inference_funnel"` 抛 `ValueError` 拒绝；
   - `dpo_export.py`：同父 `prompt_sha256` 校验、有效 vs 跌分 / L1 失败配对、`min_margin` 与 `max_pairs_per_group` 过滤、Experience Stripping 与 `hint_leaks` 丢弃、拒绝 `inference_funnel`。
5. **全量回归**：
   - 执行 `python3 -m unittest discover -s tests -v`，原有全部单测 + 新增单测 **100% PASS**。

---

## 7. 推荐实施顺序

1. **Step 1**：模块 A（`code_outline.py` + `prompts.py` / `atomic_tools.py` + `schemas.py` 瘦身 + `runner.py` 可选请求压缩 + `test_code_outline.py`）
2. **Step 2**：模块 B.1（`WorkspaceManager.fork_workspace` + `ToolContext.fork_to` + `SolarEvoEnv.fork` + `test_env_fork.py`）
3. **Step 3**：模块 B.2（`solarevo/tree/{config,schema,runner}.py` + `cli.py::run-tree` + `test_tree_runner.py`）
4. **Step 4**：模块 C（`solarevo/tree/{advantage,dpo_export}.py` + `sft_export.py` 树轨迹兼容 + `cli.py::export-dpo` + `test_tree_advantage_and_dpo.py`）

---

## 8. 实现约定

Round 001–006 的最终口径，与前文不一致时以本节为准。标 **[偏离]** 的条目与前文写法不同，已在各轮回执中说明。Round 006 根据真实 E2E 测试修正的条目标 **[R006]**。

### 8.1 模块 A：上下文压缩（Round 001）
- **代码大纲**：`build_code_outline` 最多处理 4 个 `.py`、共 900 字符；读取或语法错误的文件静默跳过。默认开启，可用 `--no-include-code-outline` 关闭。`prompt_version` 只对 system prompt 取哈希，不反映大纲开关。
- **[R006] 大纲排序**：入口文件（首个 `.py`）最先，其次是它用 `from .x import ...` 直接引用的模块（按引用顺序），其余按行数从多到少。入口文件无法解析时保持原顺序。M8 的入口只是薄壳，此前名额会被 `_arrays.py`、`_parquet.py` 占去。
- **工具 schema**：只缩短 `description`，旧版哈希列入 `sft_export` 的兼容表，历史轨迹仍可导出。Round 006 在 `hpo_space` 的描述中加了一个示例，总长仍不超过 3800 字符。
- **`compact_tool_history`**：只压缩请求副本，轨迹保留完整消息，并记录 `compact_tool_history: true`。被拒绝的 `read_code` 不折叠。模型当时看到的不是轨迹中的原文，因此优势计算与 DPO 默认拒收，SFT 导出告警。

### 8.2 模块 B：分叉与树搜索（Round 002–003、006）
- **驱动方式**：`fork` 返回的环境已开启首段，不能再 `reset`，所以树搜索自行循环 `messages` / `step`，不经过 `OpenAIRunner.run()`。每个分支在完成一个 trial 后结束，`episode.max_trials`、`episode.hpo_trial_cost` 不生效，`max_turns` 按分支计。
- **提示一致**：父节点的 `PromptContext` 在调度线程中只生成一次并冻结，兄弟节点的 `prompt_sha256` 相同。各路径的论文提示状态由 `ResearchContext.clone()` 隔离，知识库本身共享。
- **[R006] 剩余次数**：提示中的 `Trials remaining` 按剩余层数显示，即 `max_depth - depth + 1`（`max_depth=2` 时第 1 层为 `2/2`，第 2 层为 `1/1`），避免模型把第 1 层当成最后一次机会而不敢改结构。
- **[R006] 分支约束**：发给子节点的 `notes` 去掉 “This is the last trial...”，末尾加一行，写明当前深度，并要求在父版本上提出并验证一个新改动，不要直接 `finish` 或重测父版本。只有父版本还能调参时，这一行才提到 `l2_hpo`。
- **[R006] 禁止重复 L2**：`verify_and_run(mode='l2')` 对已有分数的版本返回 `ALREADY_SCORED`，不扣预算，也不训练；单链与树搜索都适用。没有分数的 `exp_0` 不受影响。`inference_funnel` 中这类调用立即执行，不挂起等待择优。
- **[R006] `is_retest`**：节点的 `exp_id` 若继承自父上下文（没有产生新实验），记 `is_retest: true`；否则不写此键。
- **配额与 GPU**：一次 L2（含确认种子）与一次 HPO 搜索各计 1，合计不超过 `max_total_l2_runs`。每张卡同时只有一个训练；`gpus` 为空时全树串行训练。
- **择优**：无代码改动的节点不参与，HPO 节点例外，因为它可能只调训练参数。只调了训练参数的最优节点，参数写在模型目录的 `config/configs.yaml` 中，随 `artifacts/exp_<base>/` 一并保留。
- **[偏离] 漏斗择优**：只做代码去重与 `target_region` / `action_type` 多样性，没有使用“避免重复历史失败假设”。未入选者的 `fold_reason` 为 `not_selected`。
- **[偏离] 漏斗轨迹**：同一轮中的 L1 与 L2 调用会在 L2 前拆成两轮，不是模型的原样输出，不可用于 RL 或 DPO。
- **节点标识**：兄弟节点的 `exp_id` 会重复，跨节点一律使用 `(tree_id, node_id)`。

### 8.3 模块 C：优势、偏好对与 SFT（Round 004、006）
- **截断节点**：无 `segment`、带 `error`、`failure_tag == BUDGET_EXHAUSTED`（配额或轮数用尽）或 `fold_reason == not_selected` 的节点，不进入优势计算与偏好对。
- **默认奖励**：`default_leaf_reward(node, path_nodes, tree)` 按 [02_PHASE2_TO_4_ROADMAP.md](02_PHASE2_TO_4_ROADMAP.md) 第 3.2 节计算，常数集中在 `RewardWeights`：`gain_cap=5`、`hpo_cap=2`、`γ=0.65/0.20`、`c_L2=0.05`、`c_hpo=0.1`、`ρ=1.5`、`λ_fail=2`。这些数值是起点，未经训练验证。`λ_fail` 取 2 是因为增益下限为 -1，取 1 会使崩溃优于“跑通但跌分”。
- **[偏离] 奖励缺项**：不含 `R_align` 与参数量成本，因为树轨迹没有记录相应字段。
- **[R006] 父节点价值**：默认 `parent_backup="floored_blend"`，`V = (1-α)·R_self + α·max(R_self, 子节点均值)`，`α = child_weight = 0.5`。只有择优节点会被展开，原来的纯子树均值会让赢家因子节点失败而低于未展开的输家。`parent_backup="child_mean"` 保留原算法，供满展开的对称树对照。
- **[R006] 重测节点**：不计入父节点的子节点均值，自身照常计分。旧轨迹没有 `is_retest`，按“`exp_id` 等于 `parent_exp_id` 且没有 `marginal_gain`”识别。
- **优势**：`eps` 默认 `1e-8`，方差不超过它时优势为 0。`local_signal="marginal_gain"` 时，没有分数的兄弟不参与组内比较，局部优势为 0，仍由全局优势惩罚。
- **偏好对**：先取“最优可信 vs 最差已跑 L2”和“最优可信 vs L1 失败”，名额有余再依次补其余节点。`prompt_sha256` 或提示原文不一致的兄弟组跳过并告警。引用论文提示的节点（含祖先提示）在配对前剔除，由次优节点顶替。
- **`l1_passed == False`** 也包括从未做过 L1 检查就回滚的补丁，按 L1 失败计分。
- **DPO 无 `loss_mask`**：`chosen` / `rejected` 含工具返回消息，以及被拒绝（`FORMAT_ERR`）的调用；训练端须自行屏蔽 `role == "tool"` 的 token。
- **`export-sft`**：树轨迹默认导出 root 到最优节点的路径；`--all-winning-branches` 导出全部可信正增益节点。样本 `metadata` 中 `episode_id` 为 `tree_id`，另有 `node_id`；`n_l2_runs`、`n_hpo_runs` 为全树总数。

### 8.4 测试
`tests/test_code_outline.py`、`tests/test_env_fork.py`、`tests/test_tree_runner.py`、`tests/test_tree_advantage_and_dpo.py`，全部离线，使用假的 LLM / L1 / L2。
