# SolarEvo 项目全景与架构背景（Agent 协作总纲）

> **致阅读本文档的 Coding AI Agent**：本文档为 `SolarEvo` 项目的最高层级背景与设计约束。所有代码实现必须严格遵循本文档定义的隔离边界、接口契约与协议规范。

---

## 1. 项目定位与核心目标

**SolarEvo** 是一个面向光伏时序预测的**极简白盒 Auto-Research 与两级自进化框架（`tsa_lite`）**。

- **业务锚点**：依托团队现有光伏预测底座 `NextGenPVForecast`，针对光伏强物理机理场景（昼夜周期、晴天平稳态 vs 多云/辐照度骤降突变态），自动化完成“机理诊断 → 假设提出 → 超参/模块/MoE 架构改写 → 沙盒验证”闭环。
- **核心迁移目标**：
  - **现状痛点**：当前研发环境（“家内”）依赖 `8×V100 + H100` 部署 `DeepSeek-V4.1-flash` 等大算力条件，且重装 `claude-agent-sdk` 框架提示词厚重、外部依赖深，直接迁移至**南方电网（南网）离线受限生产现场**存在严重算力瓶颈与卡死风险。
  - **终极产物**：在家内大算力环境通过自建沙盒（配合离线 PaSa 文献检索外挂）批量产出高质量多轮黄金轨迹，经外层自进化（SGPO）与内层后训练（SFT/DPO + GRPO，含 Experience Stripping 经验剥离），最终将 **专精 `Qwen 7B / 8B / 27B` + 极简纯 Python 内核 `SolarEvo`** 整体迁移至南网单卡/轻量节点高速运转。

---

## 2. 与周边仓库的解耦边界（严禁越界）

| 关联系统 | 路径 / 角色 | 与 SolarEvo 的交互边界 |
| :--- | :--- | :--- |
| **`NextGenPVForecast`** | 光伏数据、训练与评测底座 | **物理冻结区（只读，严禁 Agent 修改）**：`pipelines/`（`execute_training` / `HFBackend` / TPE HPO）与 `eval_shell/eval_unified.py`（一 parquet 一站、南网 20:00–06:00 夜间置零、ODS/南网四榜指标）。<br>**唯一可变区（写白名单）**：`forecast_backbones/exp_*/`（遵循 M6 契约）。 |
| **`claude_tsa` (Pulsar)** | 在线 Web 业务面 + 现成 SGPO 引擎 | **双容器完全独立**：`SolarEvo` 绝不依赖 `claude-agent-sdk`、FastAPI/MySQL/Redis/Vue。`SolarEvo` 产出的标准 `trace.jsonl` 可直接喂给 `pulsar/harness_optimization` 执行 Phase 3 外层 SGPO 自进化。 |
| **`ts-diagnose`** | 时序机理分析模块 | 仅抽离纯 Python 统计与物理机理计算核（`numpy/scipy/pandas`），输出紧凑 JSON（禁止依赖图片/视觉推理，因目标小模型为纯文本 `Qwen3-8B`）。 |
| **旧交接 `veRL` 管线** | `prepare_verl_data.py` / `verl_tool_dataset.py` | 复用其 OpenAI Chat Completions 协议与 `veRL` parquet 对接思路；**必须开启 `loss_policy` 屏蔽报错前错误轮次、剥离冗余 `null` 参数键、剔除死链图像块**。 |

---

## 3. 四阶段总体路线图与当前进度

| 阶段 | 核心任务 | 当前状态 |
| :--- | :--- | :--- |
| **Phase 1：极简沙盒与单 Agent 内核** | 受控 5 原子工具 + 通用 L1/L2 校验器 + 两层渐进式机理核 + 单 Agent State Folding 主循环 + `trace.jsonl` 落盘 + CLI | **已完成**（`tools/`、`verifiers/`、`diagnose/`、`runtime/`、`cli.py` 均已实现并通过测试） |
| **Phase 1.5：Auto-Research 策略与离线 PaSa** | 双轨自由度探索 + 零重训数字化靶点（误差归因 / 推理敏感度探针 / `Target ROI Ledger`）+ 离线本地 PaSa 文献矿机 + Experience Stripping 导出 | **设计已定稿**（见 `doc/03_AUTORESEARCH_POLICY_SPEC.md`，待实施） |
| **Phase 2：轨迹沉淀与物理 OOD 基准** | 依托 `eval_unified.py` 切分 Held-in (60%) / Dev (20%) / 冻结 OOD (20%) 场站 + 6 类步骤级失败自动归因 | 设计已定稿（见 `02_PHASE2_TO_4_ROADMAP.md`） |
| **Phase 3：外层 SGPO 自进化** | 冻结 `DeepSeek V4.1`，复用 `pulsar/harness_optimization` 迭代 Skill 与光伏“机理→MoE”经验库 + Experience Stripping | 设计已定稿 |
| **Phase 4：小模型 SFT/DPO + GRPO** | `Qwen3-8B` 混比冷启动 LoRA SFT/DPO + `veRL` 异步沙盒 Fold/ReSum-GRPO + OOD 终评验收 | 设计已定稿 |

---

## 4. 关键工程硬约束（Coding Agent 必读）

1. **纯 Python、零重型 Agent 框架**：只使用标准 OpenAI Chat Completions `tools` 协议（`assistant.tool_calls` + `role=tool`），便于 Phase 1–3 接 DeepSeek API、Phase 4 无缝切本地 vLLM (`Qwen3-8B`)。
2. **严防 Reward Hacking**：任何代码不得绕过 `ToolContext.resolve_safe_path`，绝不暴露裸 `bash` 工具给模型。
3. **为 GRPO 原生设计数据结构**：每条轨迹必须在 `assistant.reasoning` 结构化字段中保留推理链（模型无关，不含 `<think>` 等标签或模型原生特殊标记）、Trial 级折叠分段边界、以及精确的 token/message 级 `loss_mask`（`assistant=1`, `tool/system/user=0`）。
4. **零冗余 `null` 键**：工具调用参数与返回 JSON 严禁填充无意义 `null` 字段。
