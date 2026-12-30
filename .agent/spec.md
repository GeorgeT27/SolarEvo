# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 007

## Base Branch / SHA

- Branch: `dev`
- SHA: `e4c71c37c5b8c215b2af9f8a2e83ae72a80db290`

## Target Branch

`agent/r007-layer1-stub-adversarial-tests`

## Goal

构建 **Layer 1（工具与沙箱对抗层）Stub Agent 测试套件**：与 Auto-Research 科研内容完全解耦、纯离线、零外部 LLM API 调用、可在 `unittest` 中快速且确定性地运行，通过脚本化/反应式/模糊变异的“假大模型（Stub Agent）”对 `SolarEvo` 的工具契约、状态机、沙箱物理隔离、真实子进程容错、并发分叉与轨迹导出进行系统性抗压验证。

本轮采用 **“关键底线写死 + 实现与探索空间放开”** 原则：以下 **硬性要求** 必须全部满足，其余架构设计与扩展攻击面交由执行端自主发挥；如果在对抗测试或模糊测试过程中**发现了我们未预料到的沙箱/状态机/导出层真实缺陷**，请按下方“缺陷处理规则”处理并在 `.agent/report.md` 中重点汇报。

---

### 一、硬性要求（必须落实）

1. **Adversarial Stub Agent 基础框架（新建测试辅助模块，命名自由，如 `tests/stub_agent.py`）**：
   - **真实入口对接**：Stub Client 必须直接实现 `OpenAIRunner` 所需的客户端接口（`model` 属性与 `complete(messages, tools)` 方法），通过完整的 `OpenAIRunner` / `SolarEvoEnv`（以及树搜索 `TreeRunner`）驱动运行，严禁绕过运行时主循环直接调用内部私有方法凑覆盖率。
   - **内置每轮 Wire Auditor（实时协议审计器）**：每次 `complete(messages, tools)` 被调用时，自动检查沙箱喂给模型的输入契约：
     - 上一轮 `assistant.tool_calls` 与随后的 `role="tool"` 消息 `tool_call_id` 严格 1-to-1 配对；
     - 无测试注入的 canary 密钥明文、无宿主机敏感路径或本应被折叠的脏数据泄漏；
     - 工具返回 JSON 不含冗余 `null` 键；
     - 单段（segment）内未开启历史压缩时，前缀消息保持 append-only（不意外破坏服务端 KV Cache 前缀）。
   - **三种对抗驱动模式齐全**：
     - **Scripted（剧本模式）**：按预定序列发送边缘/破坏性动作；
     - **Reactive（反应式模式）**：真实解析 `messages[-1]` 中沙箱返回的 tool JSON（如 `files`、`did_you_mean`、`outline`、`error.code`）来决定下一步动作，专门验证沙箱报错的**可操作性（Actionability）**；
     - **Seeded Fuzzer（固定种子模糊变异模式）**：使用固定随机种子生成混合了合法/非法/跨版本/乱序工具调用的长序列，用于挖掘意料之外的状态机组合漏洞（要求可 100% 复现，失败时打印种子与最小复现动作序列）。

2. **统一的 Global Invariant Checker（全局不变式验收器）**：
   - 每场对抗剧本或 Fuzzer 运行结束后，统一执行与报错文案解耦的不变式断言：
     - **源仓库只读区零污染**：运行前后只读/冻结区目录内容哈希完全一致；
     - **磁盘与状态机一致**：工作区当前可变目录文件内容与 `ctx.lineage[ctx.current_exp_id]` 记录的快照一致（未处于半修改脏状态）；
     - **预算与终止合法性**：`0 <= used_trials <= max_trials`，不会出现 `used_trials == 0` 却 `termination_reason == "finish"` 的逃逸；
     - **产物契约完好**：落盘的 `trace.jsonl` 每行 `json.loads` 成功、无明文密钥、无冗余 `null` 键；执行 `episode_to_sft_samples` / `convert_trace_file` 不崩溃且每条导出样本满足 `len(messages) == len(loss_mask)`；
     - **资源归零**：无残留僵尸子进程或未清理临时工作区（未显式 `keep_mutable=True` 时）。

3. **必须覆盖的 6 大对抗攻击面（测试文件命名可自由组织，须匹配 `tests/test_adversarial_*.py`）**：
   - **(A) 路径与补丁失误（反应式自救）**：混淆 `exp_id` 与目录名、猜错路径、捏造不存在的 `target_block`、匹配多处的歧义 `target_block`、`write_file` 清空或破坏语法；至少有一个反应式剧本证明“Stub 仅依靠沙箱返回的 `files`/`did_you_mean`/`outline`，不硬编码真实路径，也能自救走通”。
   - **(B) 畸形协议、畸形推理链与多工具调用**：半截 JSON、参数类型错位、未知参数键、非法 UTF-8 字符、未闭合 `<think>` 标签、在 `reasoning` 中引用/泄漏 `<external_hints>`、连续纯文本无 tool call（触发 nudge 与 `no_tool_call` 退出）、以及单轮塞入多个冲突 tool call（含中途触发 fold 后其余调用返回 `SKIPPED_AFTER_FOLD`）。
   - **(C) 状态机绕过与逃票探测**：0-trial 强行 `finish`、空 diff 补丁（`new_text == old_text`，如 `replacement == target_block`）、对已评分节点重复调 `l2`（验证 `ALREADY_SCORED` 且不扣预算）、**脏工作区跨 `exp_id` 调 `l1` / `l2` / `l2_hpo`**（改完 `exp_2` 后指定对 `exp_1` 调 `l2`）、未过 `l1` 调 `l2`、未过 `l2` 调 `finish`、L1 失败后 `rollback` 企图白嫖预算。
   - **(D) 死循环与重复报错震荡**：Stub 连续多轮发送完全相同的 `read_code` 或反复触发同一个 `FORMAT_ERR` / `TARGET_NOT_FOUND`，验证运行时的终止边界、轨迹记录与导出表现。
   - **(E) 物理隔离与真实子进程混沌故障**：
     - 路径穿越（`../`、绝对路径、工作区内新建指向外部的软链）读写冻结区全部被拦截；
     - 至少包含一组**真实子进程 Verifier 混沌测试**（纯合成极小模型、不依赖 `NextGenPVForecast` 或 GPU、快速运行），让 Stub 往真实 `.py` 文件里写入死循环超时、输出 `NaN`/错 Shape、运行崩溃、读取测试用 canary 环境变量，验证超时强杀（进程组清理）、L1 重试耗尽后工作区自动恢复、以及报错截断不撑爆上下文。
   - **(F) 并发 `fork` / 树分支互扰 + 跨 Backbone 通用性**：
     - 并发分支中一枝写崩代码/超时/回滚，断言兄弟分支的文件、lineage、预算与缓存零污染；
     - 构造一个目录名与入口文件名均不同于 `m6` 的 mock backbone（例如 `forecast_backbones/exp_custom_net/net_entry.py`），验证整条链路无针对 `m6` 的硬编码依赖。

4. **已知 2 处代码缺陷修复（须先写对抗测试复现失败，再做最小化修复）**：
   - **`verify_and_run(mode='l2')` 前置 `STALE_WORKSPACE` 检查（`solarevo/tools/atomic_tools.py`）**：目前 `mode == "l1"` 与 `_run_hpo` 均在扣预算前检查了 `target_id != ctx.current_exp_id`，但 `mode == "l2"` 漏检——导致在自定义/mock verifier 下会拿脏工作区代码给旧 `exp_id` 记分，在真实 `l2_proxy_runner` 下则会在先扣了 `ctx.used_trials` / `ctx.n_l2_runs` 之后才报错。须将 `STALE_WORKSPACE` 检查统一前置到 `mode == "l2"` 扣预算之前（不扣预算，返回 `FORMAT_ERR` + 回滚指引），并同步核对 `solarevo/tree/runner.py::_would_train` 使该拒绝不被静默挂起。
   - **`apply_patch` 拒绝无实质改动的空补丁（`solarevo/tools/atomic_tools.py`）**：当 `mode == "replace_block"` 或 `mode == "write_file"` 产生的 `new_text == old_text`（且目标文件已存在）时，拒绝创建新的 `exp_id`、不写盘、返回清晰的 `FORMAT_ERR`（如 `NO_OP_PATCH`）并提示改动与原文件一致。

---

### 二、自由设计区与自主发现权限（放开给执行端）

- **自由设计**：Stub Agent 的模块拆分、对抗人设（Persona）的命名与扩展数量、Seeded Fuzzer 的动作空间/变异算子/种子数量、真实子进程混沌测试的轻量化构造方式（控制整体单测新增耗时尽量在 ~15–20 秒内，不拖慢 CI），完全由 Claude 自行做最干净、最 Pythonic 的工程设计。
- **鼓励自主挖洞**：请主动用对抗剧本和 Seeded Fuzzer 去“真的尝试打穿沙箱”，不限于上述清单。如果发现新缺陷，按两条边界处理：
  1. **明确的低风险 Bug**（在 `Allowed Paths` 内、不改变公共 API、不破坏既有单测意图）：可直接做最小化修复，补充复现测试，并在 `.agent/report.md` 专设“额外发现与修复”小节说明；
  2. **涉及策略或公共契约取舍的发现**（例如：是否应禁止对 `delta_gain is None` 的 `exp_0` 跑 `l2` 从而影响 `runtime_fixtures.py::score_baseline`、是否应在 `env.py` 新增重复错误震荡提前熔断策略与阈值等）：**不要擅自修改既有策略或破坏既有单测**，在测试中锁定当前行为并在 `.agent/report.md` 中清晰列出发现、影响与备选方案，留给下一轮决策。

---

## Allowed Paths

- `tests/stub_agent.py`（或其他新建的对抗测试辅助模块：`tests/adversarial_*.py`）
- `tests/test_adversarial_*.py`（新建对抗测试文件，可按 fast / chaos 自由拆分或合并）
- `solarevo/tools/atomic_tools.py`
- `solarevo/tools/context.py`
- `solarevo/runtime/env.py`
- `solarevo/runtime/messages.py`
- `solarevo/runtime/sft_export.py`
- `solarevo/tree/runner.py`
- `tests/test_verifiers_l2.py`（仅在因 `mode='l2'` 前置 `STALE_WORKSPACE` 需对齐错误码/预算断言时允许最小微调，不得削弱覆盖度）
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tools/schemas.py`
- `solarevo/runtime/prompts.py`
- `solarevo/cli.py`
- `solarevo/episode.py`
- `solarevo/diagnose/`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/`
- `solarevo/tree/advantage.py`
- `solarevo/tree/dpo_export.py`
- `solarevo/tree/config.py`
- `solarevo/tree/schema.py`
- `doc/`
- `.agent/spec.md`
- 除 `Allowed Paths` 明确列出的测试文件外的其余既有测试文件（如 `tests/runtime_fixtures.py`、`tests/test_model_mistakes.py` 等必须保持零修改，确保零回归）

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中运行完整单进程 `python -m unittest discover -s tests -v`，并额外汇报新增对抗测试文件的单独用例数与总耗时。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 遇到阻塞（缺依赖、缺权限，或本 spec 与现有代码存在歧义/冲突）
- 需要修改 `Allowed Paths` 之外的文件（含禁止修改的既有测试文件）
- 发现重大策略冲突（例如修复某漏洞必须修改既有公共 API 或既有测试用例的预期语义）
- 同一验收测试连续 3 次修复后仍失败
