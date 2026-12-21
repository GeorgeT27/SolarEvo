# Phase 1 详细工程设计规范（Coding Agent 实施指南）

本文档精确描述 Phase 1（`SolarEvo` / `tsa_lite` 极简白盒内核）的模块划分、已完成组件以及下一步待实现模块的接口契约。

---

## 1. 目标目录结构

```text
SolarEvo/
├── doc/                         # 架构与实施规范文档
├── solarevo/
│   ├── tools/                   # [已完成] 受控 5 原子工具 + 白名单沙盒 + 协议
│   │   ├── protocol.py          # ActionType / FailureTag / TrajectoryBudget / ToolResponse
│   │   ├── context.py           # ToolContext (路径白名单、谱系 ExperimentNode、快照回滚)
│   │   ├── schemas.py           # 5 工具 OpenAI function-calling JSON Schema
│   │   └── atomic_tools.py      # 5 原子工具实现 + ToolRegistry 分发器
│   ├── verifiers/               # [待实现] 通用 L1 / L2 校验器与并发隔离基础设施
│   │   ├── workspace.py         # 并发工作区隔离 (WorkspaceManager 只读 symlink) + exp_0 基线缓存 (BaselineCache)
│   │   ├── l1_contract.py       # 1-2s CPU 子进程：通用模型契约校验 (可插拔 ContractSpec / forward/backward/inference/NaN/预算)
│   │   └── l2_proxy_runner.py   # 分钟级子进程：调用冻结 execute_training 短 Epoch 代理 + 4 榜打分与增益计算
│   ├── diagnose/                # [待实现] 从 ts-diagnose 抽离的纯 Python 机理计算核
│   │   └── pv_diagnose.py       # 逐站预测 vs 真值 → 紧凑机理 JSON (<500 Token)
│   ├── runtime/                 # [待实现] 环境状态机与 OpenAI 客户端解耦 + State Folding + 轨迹记录
│   │   ├── prompts.py           # ~400 Token 极薄 System Prompt + Lineage Table 渲染
│   │   ├── runner.py            # 纯 Python 环境状态机 (供 veRL 复用) + 薄 OpenAI /v1/chat/completions 驱动
│   │   ├── trace_logger.py      # 模型无关结构化 trace.jsonl（reasoning/content/tool_calls/loss_mask）
│   │   └── sft_export.py        # 导出至 Qwen (7B/8B/27B) 原生 apply_chat_template 的轻量适配器
│   └── cli.py                   # [待实现] 终端入口 (solarevo run / chat，支持 --target-repo)
└── tests/
    └── test_atomic_tools.py     # [已完成] 6/6 通过
```

---

## 2. 已完成模块：`solarevo/tools/`（请勿破坏现有契约）

5 个受控原子工具已实现并全部通过单元测试：
1. `get_diagnosis(exp_id)`：读取 `ToolContext.diagnoses[exp_id]` 的紧凑机理 JSON。
2. `read_code(path, start_line, end_line)`：读白名单（`forecast_backbones/`, `interfaces/`, `docs/`），单次 $\le 120$ 行。
3. `apply_patch(file_path, mode, action_type, hypothesis, replacement, target_block=None)`：写白名单（仅 `forecast_backbones/exp_*/`），强绑 `action_type ∈ {Follow-up, Composition}` 与 `hypothesis`（$\ge 10$ 字符），自动打快照与记录 `parent_exp_id`。
4. `verify_and_run(mode, exp_id=None)`：`l1` 先跑 `ast.parse` 再调可注入的 `ctx.l1_verifier`；`l2` 强制要求 L1 先通过并消耗 1 次 Trial 预算，自动按 `ctx.significance_delta` 判定 `NO_SIGNIFICANT_GAIN`；报错自动截断尾 30 行。
5. `rollback_or_finish(mode, target_exp_id, summary)`：一键还原历史快照分支，或锁定最优 `target_exp_id` 结束 episode。

---

## 3. 待实现模块详细接口规范

### 3.1 `solarevo/verifiers/l1_contract.py`（通用 L1 秒级模型契约校验器）
- **签名**：匹配 `L1VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]`，直接注入 `ToolContext(l1_verifier=...)`。
- **核心设计：通用校验引擎与可插拔 `ContractSpec` 解耦**（不绑死 M6，天然兼容 M1–M8 及未来任意外部光伏预测模型）：
  1. **子进程强隔离**：在独立子进程中执行（`start_new_session=True`，`timeout=30s`，强制 `CUDA_VISIBLE_DEVICES=""` 纯 CPU 快检）；超时必须按进程组 `os.killpg` 强杀以防死循环或泄漏。结果通过临时 JSON 文件回传（不依赖 stdout，防止用户代码中的 `print()` 破坏解析）。
  2. **可插拔输入契约（`ContractSpec` / `dummy_batch_factory`）**：
     - 通过配置对象 `ContractSpec` 描述目标模型的输入/输出契约（如 `prediction_length`、`context_length`、输入列 Schema、是否支持自定义 `dummy_batch_factory` 或从模型自身 YAML / `input_report` 动态推导）。
     - 内置一套面向 `NextGenPVForecast` 统一 HPO 契约的默认预设（如 `PV_UNIFIED_PRESET`：`prediction_length=192`、`context_length=672`，标准 `batch_dict` 含 `general_ghi [2,C]`、`general_temp [2,C]`、`observe_power [2,C]`、`general_ghi_predict [2,P]`、`general_temp_predict [2,P]`、`tsfm_cov_predict [2,P]`、`cap_power_on [2]`，`labels={"observe_power_future": [2,P]}`）；接入 M1–M4/M7/M8 或外部模型时只需替换 `ContractSpec` 或覆盖预设，无需改校验引擎。
  3. **模型发现与通用构造校验**（兼容 `NextGenPVForecast/docs/HPO_MODEL_CONTRACT.md`）：
     - 由 `node.changed_files` 定位被修改的模型文件（如 `forecast_backbones/<exp_dir>/transformer_models.py`；若仅改了 YAML 配置则回溯同目录模型文件，亦支持通过 `ContractSpec` 指定入口文件名）。
     - 默认按上游注册约定定位模块内**第一个本地定义**（`cls.__module__ == mod.__name__`）的 `torch.nn.Module` 子类（亦支持配置显式指定类名），核验构造器接受单个 `config` dict。
     - 实例化 `model = ModelClass(config)` 后校验：
       - `.prediction_length` 与 `.context_length`（若模型声明）和 `ContractSpec` / 配置一致；
       - 具备可 YAML 序列化的 `.config` 或 `.cfg` 属性；
       - `forward` 签名包含明确关键字参数 `batch_dict` 与 `labels`（兼容 HF Trainer 关键字调用）；
       - 静态/动态检查 `forward` 中不含分布式 collective（如 `SyncBatchNorm` / `dist.all_reduce`）以免多卡按站分片推理死锁。
  4. **参数量与耗时预算上限**（防堆叠 Expert / 慢算子作弊）：
     - 总参数量不得超过可配上限（默认 `max_params_m = 30.0`，可按模型族调整），超限返回 `failure_tag: "L1_NAN_BUDGET"`。
     - CPU 单次 `B=2` 前向+反向耗时不得超过可配上限（默认 `max_step_seconds = 10.0`），超限返回 `failure_tag: "L1_NAN_BUDGET"`。
  5. **训练态与推理态双路 Dummy 校验**（`B=2`，固定 seed，由 `ContractSpec` 生成 dummy batch）：
     - **训练态**：执行 `out = model(batch_dict=batch_dict, labels=labels)` 与 `out.loss.backward()`：
       - 校验返回值为 dict-like `ModelOutput`（含 `.loss`、`.logits` 且支持 `out["loss"]`，拒绝裸 tuple/Tensor）；
       - 校验 `out.logits.shape == (2, prediction_length)` 且全部有限（`torch.isfinite`）；
       - 校验 `out.loss` 为有限标量，所有可训练参数梯度无 NaN/Inf（否则 `L1_NAN_BUDGET`），且至少存在非零梯度（防断梯度空壳模型，否则 `L1_SYNTAX_SHAPE`）。
     - **推理态**：`torch.no_grad()` 下执行 `pred_out = model(batch_dict=batch_dict)`（**不传 `labels`**），校验 `pred_out.logits.shape == (2, prediction_length)` 且全部有限，确保共享推理路径不会因缺失标签报错。
  6. **返回载荷**：`(passed: bool, details: dict)`，包含 `failure_tag`（失败时）、截断后的 `message`、`total_params_m`、`forward_ms`、`model_class` 等诊断信息。

### 3.2 `solarevo/verifiers/l2_proxy_runner.py`（L2 分钟级短 Epoch 代理）
- **签名**：匹配 `L2VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]`。
- **目标与硬性不变量**（严格对齐 `NextGenPVForecast/pipelines/training.py` 与 `pipelines/evaluation_metrics.py`）：
  1. **只读调用冻结流水线**：绝不修改 `NextGenPVForecast` 冻结区代码。在独立子进程中执行（`start_new_session=True`、透传可配 `CUDA_VISIBLE_DEVICES`、硬超时默认 `timeout_s=300`），超时按进程组 `os.killpg` 强杀，确保僵尸进程不残留 GPU 显存。
  2. **短 Epoch 代理与独立输出目录**：
     - 构造本次实验专属的覆盖配置（如短 `epochs=3~5` 或 `max_steps` 截断、固定 `seed=42`、限定当前 Episode 的 `train_dir`/`valid_dir` 场站子集），并为每次 L2 分配**全新 `output.root`**（`execute_training` 遇已有 `identity.json` 会报错）。
     - 校验数据覆盖度兼容 `NextGenPVForecast` 评分规则（南网指标需每月 $\ge 3$ 个有效日、ODS 短期需 09:00 起报等）。
  3. **4 榜权威指标口径与 `delta_gain` 计算**：
     - 四榜键名严格对齐 `evaluation_metrics.py::METRICS`：`ods_ultra_short`、`ods_short`、`nanwang_ultra_short`、`nanwang_short`。
     - **方向确认**：四榜均为百分制准确率 `accuracy_pct = (1 - RMSE / cap) * 100`（**越高越好**）；缺失或有效数据不足时上游可能返回 `None`，必须妥善处理（不把 `None` 静默当 `0`）。
     - **加权相对增益**（权重可配，默认 4 榜等权各 `0.25`，仅在非 `None` 有效榜上归一化求加权均值）：
       $$\Delta_{\text{gain}} = \sum_{k} \tilde{w}_k \cdot \frac{s_k(\text{exp}) - s_k(\text{exp\_0})}{\max(|s_k(\text{exp\_0})|, \epsilon)}$$
     - **单榜防退化护栏**（可配阈值，默认 `-0.01` 即单榜相对退化超 1%）：检测是否存在牺牲某榜换总分的作弊行为，触发时在返回结果中显式标记（或按策略压低有效增益）。
  4. **诊断闭环联动**：L2 成功后返回 `{"metrics": {...}, "delta_gain": float, "pred_parquet_path": ..., "regression_guard_triggered": bool}`，并支持可插拔回调 `on_l2_complete` 将预测 parquet 交由 `pv_diagnose.py` 自动回填 `ctx.diagnoses[exp_id]`。

### 3.3 `solarevo/verifiers/workspace.py`（并发工作区隔离 & 基线 `exp_0` 缓存）
为支撑 Phase 2 多站批跑与 Phase 4 `veRL` 并发 `G=8` GRPO 采样，环境层必须提供以下两项基础设施：
- **`WorkspaceManager`（轻量只读 symlink 沙盒）**：
  - 接收外部只读源仓库路径（如 `--target-repo ../NextGenPVForecast`）与运行根目录。
  - 为每个 Episode 创建独立隔离目录（如 `.solarevo_runs/<episode_id>/workspace/`）：
    - 冻结只读目录（`pipelines/`、`eval_shell/`、`interfaces/`、`docs/` 等）通过 **symlink 挂载**至源仓库（零磁盘拷贝，且物理路径检查禁止写入源仓库）；
    - 可变目录 `forecast_backbones/` 下仅将允许改写的 `exp_*` 目标目录做独立拷贝，避免并发 Episode 互相踩文件。
  - 支持上下文管理器（`with WorkspaceManager(...) as ws_root:`）及安全的清理策略（可选保留最优补丁产物，清理临时目录；清理时严禁沿 symlink 删除源仓库文件！）。
- **`BaselineCache`（`exp_0` 基线预热与磁盘缓存）**：
  - 按确定性指纹（至少包含 `station_id`/数据切分指纹、L2 代理配置摘要、基线模型代码哈希）在本地磁盘做原子 JSON 缓存（写临时文件再 `os.replace`，防并发写冲突）。
  - 缓存 `exp_0` 的 4 榜基线分数 `metrics` 与初始诊断 JSON，新 Episode 启动时直接注入 `ToolContext`，避免重复训练基线。

*(注：3.1–3.3 锁定了外部契约、安全隔离边界、失败归因与并发不变量；内部辅助类划分、配置数据类组织方式与日志细节由实现者按工程最佳实践自主设计。)*

### 3.4 `solarevo/diagnose/pv_diagnose.py`（纯 Python 光伏机理核）
- **输入**：验证集逐站预测结果与真值（parquet / DataFrame）。
- **输出**：`<500 Token` 紧凑结构化 JSON，写入 `ctx.diagnoses[exp_id]`，包含：
  - `metrics`：四榜当前得分；
  - `regime_breakdown`：晴天平稳段 vs 多云/辐照度骤降突变段（按 `general_ghi` 波动率分桶）MAE/RMSE 对比；
  - `horizon_decay`：超短期（1–16 步）vs 短期（17–192 步）误差衰减特征；
  - `spectral_and_stationarity`：主周期、ADF 非平稳检验 p 值、残差高滞后自相关（ACF）。

### 3.5 `solarevo/runtime/runner.py`（环境状态机与 OpenAI 客户端解耦 + Trial 级 State Folding）
- **核心机制**（借鉴 FoldGRPO `arXiv:2510.11967`、ReSum-GRPO `arXiv:2509.13313`、AIDE `arXiv:2502.13138`）：
  1. **常驻干净上下文**：`~400 Token System Prompt` + 初始 `exp_0` 机理 JSON + `Lineage Table`（每轮 Trial 仅占 1 行：`exp_id | parent | action_type | hypothesis_brief | L1 | delta_gain | tag`）。
  2. **Trial 临时分支（Ephemeral Debug Sub-loop）**：单轮内模型输出思考链 + 单个 OpenAI `tool_call`；若 L1 报错，原地最多自修 `max_l1_retries` 次。
  3. **触发 State Folding**：当本轮拿到 L2 结果、触发 `rollback` 或 L1 耗尽时，将本轮交互打包为一个独立分段 `segment_k` 写入 `trace.jsonl`（每条消息带精确 `loss_mask: 1 | 0`），更新 1 行到 `Lineage Table`，**清空本轮几千字 Traceback** 后开启 `segment_(k+1)`！
  4. **跨模型协议与 veRL GRPO 三项硬性解耦原则**（DeepSeek 老师 → Qwen 7B/8B/27B 学生）：
     - **思考链归一化**：同时兼容 DeepSeek `message.reasoning_content` 与 Qwen `<think>/<thought>` 正文标签，落盘统一存为模型无关的独立 `"reasoning"` 字段（不输出冗余 `null` 键）。
     - **模型无关结构化落盘 + SFT 导出适配**：`trace.jsonl` 不硬编码任何单一模型的 Chat Template 特殊 token；通过轻量 `sft_export.py` 调用目标学生模型自身的 `tokenizer.apply_chat_template(messages, tools=OPENAI_TOOL_SCHEMAS)` 渲染。
     - **纯 Python 环境状态机与 OpenAI HTTP 客户端解耦**：对外推理统一走无状态 OpenAI `/v1/chat/completions`（不采用 `/v1/responses`）；环境状态机（`ToolContext` + `ToolRegistry` + State Folding）不依赖 HTTP SDK，供 Phase 4 `veRL` 直接嵌入 Multi-turn Rollout Loop，全程保留精确 `token_ids` 与 `loss_mask`，杜绝重分词漂移（Retokenization Drift）。

### 3.6 `trace.jsonl` 落盘规范（同时兼容 `veRL` 与 `pulsar/harness_optimization`）
每行一条完整 Episode JSON：
```json
{
  "episode_id": "ep_20261221_001",
  "station_id": "station_01",
  "split_group": "held_in",
  "model": "deepseek-v4.1-flash",
  "prompt_version": "skill_v1",
  "segments": [
    {
      "trial_index": 1,
      "exp_id": "exp_1",
      "parent_exp_id": "exp_0",
      "action_type": "Composition",
      "hypothesis": "...",
      "messages": [
        {"role": "system", "content": "...", "loss_mask": 0},
        {"role": "user", "content": "...", "loss_mask": 0},
        {"role": "assistant", "reasoning": "...", "content": "", "tool_calls": [...], "loss_mask": 1},
        {"role": "tool", "tool_call_id": "call_...", "content": "{...}", "loss_mask": 0}
      ],
      "failure_tag": null,
      "delta_gain": 0.0085
    }
  ],
  "best_exp_id": "exp_1",
  "final_reward": 0.82
}
```
