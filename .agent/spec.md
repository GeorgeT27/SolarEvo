# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 009

## Base Branch / SHA

- Branch: `dev`
- SHA: `ac8c6e1d167a8203bd6e902ef25a31fcf432ca9a`

## Target Branch

`agent/r009-modular-pluggable-tools-harness`

## Goal

将 SolarEvo 当前偏过程化、耦合在 workflow 里的工具与上下文拼装逻辑**彻底模块化、精简化、可插拔化**：
1. 以 `solarevo/tools/` 为唯一工具模块目录，建立 **“常驻核心工具 + 按需/可插拔扩展工具”** 的轻量化插件架构（支持任意开关、动态生成工具 Schema 与 1 句级 Prompt 说明）；
2. 实现第一批高自由度 Auto-Research 可插拔工具（`inspect_train_log`、`inspect_model_arch`、`get_exp_diff`、`search_code`、`search_papers` + `read_paper_detail`、`search_experience` + `write_insight`），并在核心工具 `get_diagnosis` 中补齐客观训练日志摘要与可钻取面包屑；
3. 解耦 `ResearchContext` / `prompts.py` / `episode.py` 的过程式胶水代码，新增去处方化的 **`open` 策略**（拿掉 `-> Region` 箭头与 6 宫格 `roi_ledger` 强引导，改用分层经验库与主动检索工具）；
4. **主动精简与清理代码**：拆分臃肿单文件（如 703 行的 `atomic_tools.py`）、删除冗余胶水与死代码，提高整体 compact 度与模块清晰度，同时保持既有 750 个单测与 Round 008 安全不变量 100% 通过。

---

### 一、架构重构与精简要求（先拆耦、再增量，严禁在旧文件上继续堆砌）

1. **模块化重构 `solarevo/tools/` 与动态 `ToolRegistry`**：
   - **现状问题**：`solarevo/tools/atomic_tools.py`（703 行）把 5 个核心工具、路径辅助、参数校验和写死的 `ToolRegistry` 全部混在一起；`solarevo/tools/schemas.py` 写死了静态全局 `OPENAI_TOOL_SCHEMAS`，导致无法按配置插拔工具。
   - **硬性目标**：
     - 在 `solarevo/tools/` 内定义极简 `ToolSpec`（至少包含 `name`、`schema`、`handler`、`tier: "core" | "optional"`、`read_only: bool`、`prompt_hint: str`）及可插拔 `ToolRegistry`：
       - 默认无参构造 `ToolRegistry(ctx)` 仍注册且仅注册原有的 5 个核心工具（`get_diagnosis`、`read_code`、`apply_patch`、`verify_and_run`、`rollback_or_finish`），保证 **100% 向后兼容**既有调用、旧 `OPENAI_TOOL_SCHEMAS` 导入及历史 `tools_schema_version`；
       - 支持通过 `enabled_tools` / `register(spec)` 动态挂载或卸下任意可选工具，并对外提供 `schemas` 与 `prompt_hints()`（仅输出当前已启用可选工具的精简说明，避免拔掉工具后 Prompt 仍提及它）。
     - **拆分与精简**：按清晰职责将 `solarevo/tools/` 拆成紧凑子模块（例如核心文件读写/补丁/运行工具、诊断与审视工具、检索与经验工具、工具注册与共享辅助），删除重复的参数校验和冗余封装；保留 `solarevo/tools/__init__.py` 与 `atomic_tools.py` 的既有公共导出兼容。
     - **禁止过度设计**：不要引入复杂依赖注入容器或重型插件框架，保持 SolarEvo 现有的极简 Python 风格。

2. **解耦过程式 Workflow（`research_context.py` / `prompts.py` / `episode.py` / `env.py`）**：
   - 将 `solarevo/autoresearch/research_context.py` 中写死在一起的上下文块拆成**独立可开关的模块选项**（如 `include_error_ceiling`、`include_region_prior`、`include_roi_ledger`、`include_sibling_contrast`、`include_hpo_ledger`、`passive_hints`）：
     - `error_ceiling` 输出纯客观可消除误差上限，**不含 `-> Region` 箭头**；`region_prior` 仅在显式开启时附加旧箭头，方便消融对比；
     - 既有 `policy="base"` 与 `policy="dual_track"` 行为 100% 保持不变；
     - 新增 **`policy="open"`**（高自由度开放探索模式）：使用极简不可变底座 System Prompt（只说明目标、可写目录、I/O 契约、客观诊断与工具使用原则，**严禁出现 `gated experts` 等具体架构点名、严禁 `-> Region` 处方箭头、严禁 6 宫格 `roi_ledger` 打卡、默认不被动硬塞 `<external_hints>`**），并自动拼接当前挂载可选工具的 1–2 句使用说明。
   - **配置化插拔**：在 `EpisodeConfig`（及 CLI 覆盖项）中支持显式配置要挂载的可选工具列表/模块开关（例如 `enabled_tools`、`experience_kb`、`experience_domain` 等，默认值为空/关闭以保证既有配置和单测零回归）。
   - **动态工具表与导出兼容**：
     - `SolarEvoEnv.episode_record()` 与 `TreeRunner` 记录实际启用的 `active_tools` 与对应的 `tools_schema_version`（当使用非默认工具集时，在 trace 记录中保存当前生效的 `tools` 或确定性清单，使 `sft_export.py` 与 `dpo_export.py` 能正确导出带扩展工具的轨迹，同时完全兼容全部历史 5-tool trace）；
     - 保持 `rollout_tree` 同父兄弟 `prompt_sha256` 与工具表逐字节一致的不变量不被破坏。

---

### 二、核心诊断升级 + 第一批可插拔工具（全部放在 `solarevo/tools/`）

核心常驻工具 `get_diagnosis` 留在外层；以下扩展工具均为 **Optional 可插拔工具**（模型按需渐进调用，未挂载时不暴露 Schema，不占上下文）：

1. **核心 `get_diagnosis` 升级（`solarevo/diagnose/pv_diagnose.py` + `solarevo/tools/`）**：
   - 在诊断摘要中增加纯 Python 确定性提取的 **`training_log_summary`**（整合 `trainer_state.json` 与 `train.log`：自动剔除 tqdm 进度条与重复启动噪音，将 `train_loss` / `eval_loss` / `grad_norm` / `lr` 降采样为 6–8 个等距里程碑点，统计去重后的 `warnings_count` / `errors_count` / 梯度尖峰事件）；
   - 增加客观 **`available_drilldowns`** 面包屑字段（例如提示 `train_log` 的 warning/spike 数量、`arch_trace` 是否可用等纯事实，**不写命令式指示**），帮助模型判断是否需要调用 optional 工具。
   - 在 `ExperimentNode`（或 `ToolContext`）上干净记录每次 L2 的 `train_log_path` / `trainer_state_path` 与每次 L1 采集的 `arch_summary`（注意：路径绝不能直接暴露给模型，工具输出仍须经 `_hide_roots` 脱敏）。

2. **Optional 工具 1：`inspect_train_log(exp_id, mode, pattern?, limit?)`**：
   - 读取指定实验的 `train.log` / `trainer_state.json`，严格控制返回长度防上下文爆炸：
     - `mode="metrics_curve"`：提取关键指标步级序列（默认限点/采样）；
     - `mode="warnings_errors"`：去重提取警告/异常行及前后上下文；
     - `mode="grep"`：按关键词/正则（如模型自行打印的自定义 loss/路由统计）检索匹配行，硬限制最多返回约 40 行；
     - `mode="head"` / `mode="tail"`：返回首尾精简日志（自动去 tqdm 噪音，硬限制最多约 50 行）。
   - 无日志时返回清晰结构化错误，不崩环境。

3. **Optional 工具 2：`inspect_model_arch(exp_id)`**：
   - 返回模型“架构 X 光片”（紧凑可读文本或 JSON，约 ≤ 500 Token）：
     1. 实际生效的合并配置摘要（`config/configs.yaml` 关键 `model` / `train` 字段）；
     2. 模块层级树与参数量分布（1–2 级子模块类名、参数量及占比）；
     3. 真实 `forward` 张量流（挂轻量 forward hook 记录执行顺序与 `input_shape -> output_shape`）；
     4. 主要类/子模块的源码 `file:Lstart-Lend` 行号锚点。
   - **安全红线**：**严禁在主进程 `import` 或实例化任何模型代码！** 必须复用 CPU 子进程安全采集（例如在 `_l1_worker.py` 顺手产出并缓存到 `ExperimentNode` / 运行目录，或通过短时子进程按当前/历史快照隔离采集）；若环境缺少 PyTorch 或尚未跑动态采样，优雅降级为纯静态 AST + YAML 架构摘要。

4. **Optional 工具 3：`get_exp_diff(base_exp_id, target_exp_id)`**：
   - 对比同一局中任意两个已存在快照的实验版本（如 `exp_0` vs `exp_2`，或两兄弟分支），返回精简 `unified_diff`（带总字符/行数安全上限，支持按文件截断，支持对比前复用 Round 008 的快照完整性校验，严禁泄漏快照目录真实路径）。

5. **Optional 工具 4：`search_code(pattern, path?)`**：
   - 在允许读取目录内（严格复用 `ToolContext.resolve_safe_path(..., for_write=False)` 权限边界）按关键词或正则搜索匹配行号与精简上下文，限制最大命中条数（如 30 条），防止返回膨胀或目录越界。

6. **Optional 工具 5：`search_papers(query, top_k?)` + `read_paper_detail(paper_id)`**：
   - 将既有离线 `solarevo/paper_rag/`（同时兼容 `papers.sqlite` PaSa 库与静态 `.md` 卡片目录）封装为两段式主动检索工具：
     - `search_papers` 接受模型自拟自由文本 `query`，返回精简候选列表（`paper_id`、标题、一句话核心、匹配来源）；
     - `read_paper_detail` 按 `paper_id` 返回该论文的 `MethodDigest` 与参考代码签名/片段（限 token）。
   - 不删除旧版被动 `<external_hints>` 路径，确保既有测试与消融对照可用。

7. **Optional 工具 6：`search_experience(query, scope?, top_k?)` + `write_insight(note, tags?)`**：
   - 构建极简、零外部依赖的分层文件型经验与洞察库：
     - 长期目录（只读或显式沉淀）：`<experience_kb>/priors/<domain>/` 与 `<experience_kb>/empiricals/<domain>/`（JSONL 或轻量 Markdown 条目，字段含 `id`、`lesson`、`applicability`、`limitations`、`tags`）；将原 `regions.py` 中的光伏诊断建模先验整理为可按需读取的默认 `priors` 种子（供参考而非强指令）；
     - 当前运行/分支隔离目录：`insights/`（在 `ToolContext` / 分支维度独立隔离，**`fork_to` 时只继承父分支历史洞察副本，子分支写入绝不污染父分支或兄弟分支！**）；
     - `search_experience` 支持按 `scope="all" | "priors" | "empiricals" | "insights"` 检索，每条返回清晰标明来源标签与 `applicability / limitations`；
     - `write_insight` 允许模型记录 1 条精炼洞察（限长度防灌水）到当前分支 `insights`，跨轮折叠后仍可被本分支后续 Trial 检索到（并在每轮折叠上下文中可选展示最近 1–2 条本分支洞察摘要）。

---

### 三、代码清理与遗留隐患顺修

1. **必须顺修 Round 008 报告中遗留的 2 处同类 `ast.parse` 崩溃隐患**：
   - `solarevo/autoresearch/regions.py`（`_enclosing_names`）与 `solarevo/paper_rag/digest.py`（`code_signature`）补充捕获 `(RecursionError, MemoryError)` 并配单测。
2. **主动精简与清理（Make Codebase Compact）**：
   - 删除拆分重构后产生的重复函数、未使用的私有辅助逻辑与多余过程胶水；
   - **禁止破坏既有公开 API 或删坏既有测试**；如果在审计过程中发现仍被旧测试绑定、但已明显过时可整体移除的较大代码块，请保留其兼容状态，并在 `.agent/report.md` 中专门列出一节 **《可删除/可进一步精简清单》**（写明文件路径、行数与受影响测试），供下一轮人工/Gemini 确认后统一清理。

---

### 四、自由设计区

- `solarevo/tools/` 内部各子模块的命名与划分（例如 `registry.py`、`code_tools.py`、`inspect_tools.py`、`knowledge_tools.py` 等）、`ToolSpec` 具体 dataclass 字段设计由 Claude 决定，以**清晰、紧凑、低耦合**为第一原则；
- `inspect_model_arch` 在 CPU L1 子进程顺手缓存 vs 按需独立子进程采集的具体实现与降级格式由 Claude 结合现有 `_l1_worker.py` 做最简洁设计（严守“不在主进程执行模型代码”红线）；
- `search_experience` 的本地检索打分（如复用 `paper_rag/textnorm.py` 词干/BM25 或轻量 TF-IDF/关键词匹配）由 Claude 选用零外部依赖的最干净实现；
- 若新增可选工具后发现 `read_only` 工具同轮并行调用能自然兼容 `env.py`（不破坏单工具默认约束与既有单测），可作为可选干净能力预留，但不强制本轮修改既有单步规则。

---

## Allowed Paths

- `solarevo/tools/`
- `solarevo/diagnose/pv_diagnose.py`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/digest.py`
- `solarevo/paper_rag/pasa.py`
- `solarevo/paper_rag/hints.py`
- `solarevo/runtime/prompts.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/sft_export.py`
- `solarevo/episode.py`
- `solarevo/cli.py`
- `solarevo/tree/runner.py`
- `solarevo/tree/dpo_export.py`
- `solarevo/verifiers/_l1_worker.py`
- `solarevo/verifiers/l1_contract.py`
- `solarevo/verifiers/l2_proxy_runner.py`
- `tests/`
- `.agent/report.md`

## Forbidden Paths

- `solarevo/verifiers/workspace.py`
- `solarevo/verifiers/l2_calibration.py`
- `solarevo/verifiers/l2_hpo_runner.py`
- `solarevo/verifiers/l3_filter.py`
- `solarevo/tree/advantage.py`
- `solarevo/tree/config.py`
- `solarevo/tree/schema.py`
- `doc/`
- `.agent/spec.md`

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中运行完整单进程 `python -m unittest discover -s tests -v`。请在 `.agent/report.md` 汇报：1. 重构前后 `solarevo/tools/` 及相关文件的行数/模块变化；2. 全部新增可插拔工具与 `open` 策略的离线单元测试覆盖与结果；3. 《可删除/可进一步精简清单》。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 任何新工具（尤其是 `inspect_model_arch`、`inspect_train_log`、`get_exp_diff`、`search_code`）无法在不破坏 Round 008 安全不变量（子进程隔离、快照完整性校验、路径脱敏、防 API Key 泄漏）的前提下实现
- 需要修改 `Forbidden Paths` 中的文件，或必须破坏既有 750 个单测的语义/既有 `base`、`dual_track` 公共契约
- 同一验收测试连续 3 次修复后仍失败
