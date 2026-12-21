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
│   ├── verifiers/               # [待实现] 接入 NextGenPVForecast 的真实 L1 / L2 校验器
│   │   ├── l1_m6_contract.py    # 1-2s CPU：M6 契约 forward/backward/shape/NaN/参数量上限
│   │   └── l2_proxy_runner.py   # 分钟级：调用 execute_training 短 Epoch 代理 + 4 榜打分
│   ├── diagnose/                # [待实现] 从 ts-diagnose 抽离的纯 Python 机理计算核
│   │   └── pv_diagnose.py       # 逐站预测 vs 真值 → 紧凑机理 JSON (<500 Token)
│   ├── runtime/                 # [待实现] 单 Agent + State Folding 主循环与轨迹记录
│   │   ├── prompts.py           # ~400 Token 极薄 System Prompt + Lineage Table 渲染
│   │   ├── runner.py            # Single-Agent 循环 + Trial 级折叠 + loss_mask
│   │   └── trace_logger.py      # 分段 trace.jsonl 落盘（兼容 veRL & harness_optimization）
│   └── cli.py                   # [待实现] 终端入口 (solarevo run / chat)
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

### 3.1 `solarevo/verifiers/l1_m6_contract.py`（L1 秒级校验器）
- **签名**：匹配 `L1VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]`，直接注入 `ToolContext(l1_verifier=...)`。
- **校验逻辑**（严格对齐 `NextGenPVForecast/docs/HPO_MODEL_CONTRACT.md`）：
  1. 动态导入 `node.changed_files` 中对应的 `forecast_backbones/exp_*/transformer_models.py`，找到模块内第一个本地定义的 `torch.nn.Module` 子类 `ModelClass`。
  2. 读取对应 YAML 配置，实例化 `model = ModelClass(config)`，校验 `.prediction_length == 192` 与 `.context_length == 672`（或配置声明值）。
  3. 校验总参数量不超过上限（如 `max_params_m = 30.0`，防止堆参数/堆 100 个 Expert 作弊；超限返回 `failure_tag: "L1_NAN_BUDGET"`）。
  4. 构造标准 dummy `batch_dict`（`B=2`）：
     - `general_ghi`: `[2, 672]`, `general_temp`: `[2, 672]`, `observe_power`: `[2, 672]`
     - `general_ghi_predict`: `[2, 192]`, `general_temp_predict`: `[2, 192]`, `tsfm_cov_predict`: `[2, 192]`
     - `cap_power_on`: `[2]`（正数标量），`labels = {"observe_power_future": [2, 192]}`
  5. 执行 `out = model(batch_dict, labels=labels)` 与 `out.loss.backward()`：
     - 校验 `out.logits.shape == (2, 192)` 且全部有限（`torch.isfinite`）；
     - 校验 `out.loss` 为有限标量，且所有可训练参数梯度无 NaN/Inf（否则返回 `L1_NAN_BUDGET`）。
  6. 在独立子进程（`subprocess` + `timeout=30s`）中运行，防止异常代码污染主进程显存或死循环。

### 3.2 `solarevo/verifiers/l2_proxy_runner.py`（L2 分钟级代理）
- **签名**：匹配 `L2VerifierFn = Callable[[Path, ExperimentNode], Tuple[bool, Dict[str, Any]]]`。
- **执行逻辑**：
  1. 调用冻结的 `NextGenPVForecast/pipelines/training.py::execute_training`（通过配置覆盖设置短 Epoch，如 `epochs=3~5`、固定种子、子采样场站窗口）。
  2. 读取输出的四大南网/ODS 权威指标：`ods_ultra_short`、`ods_short`、`nanwang_ultra_short`、`nanwang_short`。
  3. 计算相对基线 `exp_0` 的加权相对增益 `delta_gain`，返回 `{"metrics": {...}, "delta_gain": float}`。

### 3.3 `solarevo/diagnose/pv_diagnose.py`（纯 Python 光伏机理核）
- **输入**：验证集逐站预测结果与真值（parquet / DataFrame）。
- **输出**：`<500 Token` 紧凑结构化 JSON，写入 `ctx.diagnoses[exp_id]`，包含：
  - `metrics`：四榜当前得分；
  - `regime_breakdown`：晴天平稳段 vs 多云/辐照度骤降突变段（按 `general_ghi` 波动率分桶）MAE/RMSE 对比；
  - `horizon_decay`：超短期（1–16 步）vs 短期（17–192 步）误差衰减特征；
  - `spectral_and_stationarity`：主周期、ADF 非平稳检验 p 值、残差高滞后自相关（ACF）。

### 3.4 `solarevo/runtime/runner.py`（单 Agent + Trial 级 State Folding 主循环）
- **核心机制**（借鉴 FoldGRPO `arXiv:2510.11967`、ReSum-GRPO `arXiv:2509.13313`、AIDE `arXiv:2502.13138`）：
  1. **常驻干净上下文**：`~400 Token System Prompt` + 初始 `exp_0` 机理 JSON + `Lineage Table`（每轮 Trial 仅占 1 行：`exp_id | parent | action_type | hypothesis_brief | L1 | delta_gain | tag`）。
  2. **Trial 临时分支（Ephemeral Debug Sub-loop）**：单轮内模型输出 `<thought>...</thought>` + 单个 OpenAI `tool_call`；若 L1 报错，原地最多自修 `max_l1_retries` 次。
  3. **触发 State Folding**：当本轮拿到 L2 结果、触发 `rollback` 或 L1 耗尽时，将本轮交互打包为一个独立分段 `segment_k` 写入 `trace.jsonl`（每条消息带精确 `loss_mask: 1 | 0`），更新 1 行到 `Lineage Table`，**清空本轮几千字 Traceback** 后开启 `segment_(k+1)`！
  4. **LLM 客户端解耦**：通过标准 OpenAI-compatible SDK（`base_url` + `api_key` + `model`）调用，支持零改动切换家内 `DeepSeek V4.1` 与本地 `vLLM (Qwen3-8B)`。

### 3.5 `trace.jsonl` 落盘规范（同时兼容 `veRL` 与 `pulsar/harness_optimization`）
每行一条完整 Episode JSON：
```json
{
  "episode_id": "ep_20261221_001",
  "station_id": "station_01",
  "split_group": "held_in",
  "model": "deepseek-v4.1",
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
        {"role": "assistant", "content": "<thought>...</thought>", "tool_calls": [...], "loss_mask": 1},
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
