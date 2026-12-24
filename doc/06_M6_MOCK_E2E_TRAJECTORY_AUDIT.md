# M6 Mock E2E Auto-Research 试跑报告与轨迹质量审计（Round 1）

本文档记录在 **零额外背景提示** 条件下，使用弱模型（`gemini-flash-lite` 经本地 OpenAI 兼容伪 API 桥接）对 `NextGenPVForecast` 中的 `m6` 进行真实端到端 Auto-Research 试跑（Round 1）的完整轨迹与质量问题分析。

本次试跑目标不是评估模型思考上限，而是暴露 **“产轨流程能否稳定产出高质量 SFT/RL 训练轨迹”** 中的系统性缺陷。因为第 1 轮已暴露出多项直接导致产出 0-trial 废轨的 P0 级问题，按计划在第 1 轮结束后停止，未继续第 2 轮。

---

## 1. 实验设置与留档文件

- **目标模型**：`NextGenPVForecast/forecast_backbones/m6`（`TransformersAdaptedM6Model`，2.69M 参数）
- **Mock 数据集**：由 `experiments/m6_mock_audit_round1/generate_mock_pv_dataset.py` 生成至 `../NextGenPVForecast/dataset/mock_m6/{train,valid}`（2 电站 × 5 天 × 96 步 = 各 960 窗口，时间严格隔离，覆盖晴空/云团爬坡场景、`tsfm_cov_predict` 提示列与 `cap_power_on` 容量列）。
- **运行配置**：[`experiments/m6_mock_audit_round1/episode_mock_m6.yaml`](../experiments/m6_mock_audit_round1/episode_mock_m6.yaml)（基于 `configs/episode_smoke_weak.yaml`，`policy: dual_track`、`max_trials: 2`、`max_steps: 20`、`max_turns: 25`、`enable_sensitivity_probe: true`、`allow_hpo: true`）。
- **伪 API 与隔离性**：通过 [`experiments/m6_mock_audit_round1/pseudo_api_server.py`](../experiments/m6_mock_audit_round1/pseudo_api_server.py) 监听 `127.0.0.1:18765/v1/chat/completions`，由 `solarevo` 原生 `OpenAIChatClient` 发请求；每轮将原始 `messages` 与 `tools` 原封不动转发给无状态、禁用一切代码库工具的 `flash_lite` 代理，**零额外提示、零越权读盘**。
- **基线预热结果（`exp_0`）**：四榜全通（`ods_ultra_short=85.31`, `ods_short=81.59`, `nanwang_ultra_short=79.22`, `nanwang_short=63.28`），`pv_diagnose` 与 `sensitivity_probe` 正常完成（耗时 23s）。
- **留档产物**（位于 `experiments/m6_mock_audit_round1/`）：
  - `trace.jsonl`：SolarEvo 原生输出轨迹（1 条 episode，1 个 segment，26 条消息）
  - `pseudo_api_transcript.jsonl`：全部 12 轮原始 `/v1/chat/completions` 请求与响应
  - `sft_smoke.jsonl`：`solarevo export-sft --reasoning-mode think` 导出样本
  - `baseline_exp0.json`：`exp_0` 基线四榜分数、噪声与敏感性探针缓存

---

## 2. Round 1 逐轮轨迹复盘（12 轮全过程）

| 轮次 | 模型动作 | 工具返回 | 问题归类 |
| :--- | :--- | :--- | :--- |
| Turn 1 | `read_code("forecast_backbones/exp_0/config.yaml", 1, 100)` | `FILE_NOT_FOUND` (`FORMAT_ERR`) | 误把 `exp_0` 当成目录名 |
| Turn 2 | `read_code("forecast_backbones/exp_0/model.py", 1, 100)` | `FILE_NOT_FOUND` (`FORMAT_ERR`) | 继续盲猜 `exp_0/` |
| Turn 3 | `read_code("forecast_backbones/exp_0/transformer_models.py", 1, 100)` | `FILE_NOT_FOUND` (`FORMAT_ERR`) | 继续盲猜 `exp_0/` |
| Turn 4 | `read_code("forecast_backbones/exp_0.py", 1, 100)` | `FILE_NOT_FOUND` (`FORMAT_ERR`) | 继续盲猜 `exp_0` |
| Turn 5 | `read_code("forecast_backbones/exp_m6/transformer_models.py", 1, 60)` | `ok: true`（仅读到前 60 行中文文档与 import） | 仅靠工具 schema 示例字符串碰巧猜中 `exp_m6` |
| Turn 6 | `read_code("forecast_backbones/exp_m6/config.yaml", 1, 60)` | `FILE_NOT_FOUND` (`FORMAT_ERR`) | 盲猜配置文件名（实际为 `config/configs.yaml`） |
| Turn 7 | `read_code("forecast_backbones/exp_m6/model.py", 1, 60)` | `FILE_NOT_FOUND` (`FORMAT_ERR`) | 仍不知道目录里有哪些文件 |
| Turn 8 | 纯文本研究计划（无 tool call） | 环境注入 `NO_TOOL_CALL_NUDGE` | 未遵守“每轮必须发 1 个工具调用” |
| Turn 9 | `get_diagnosis(exp_id="exp_0", section="hourly")` | `ok: true` | 正常下钻诊断 |
| Turn 10 | `apply_patch("forecast_backbones/exp_m6/transformer_models.py", target_block="loss = F.mse_loss(preds, labels)", ...)` | `TARGET_NOT_FOUND` (`FORMAT_ERR`) | 未读核心前向/损失代码即凭空捏造 `target_block` |
| Turn 11 | 纯文本总结（无 tool call） | 环境注入 `NO_TOOL_CALL_NUDGE` | 再次中断工具调用循环 |
| Turn 12 | `rollback_or_finish(mode="finish", target_exp_id="exp_0", ...)` | `ok: true`，episode 正常退出（exit code 0） | **0-trial 提前逃逸交卷** |

**最终产出指标**：`trials_used=0`、`l1_checked=0`、`l1_passed=0`、`n_l2_runs=0`、`delta_gain=0.0`、`termination_reason="finish"`。

---

## 3. 轨迹质量核心问题汇总

### 问题 1（P0）：工作区目录与文件清单完全黑盒，且缺少列目录能力 —— 50% 轮次浪费在盲猜路径

- **代码位置**：
  - `solarevo/runtime/prompts.py`（`render_user_prompt`）
  - `solarevo/tools/schemas.py`（工具集仅 5 个，无 `list_files`）
  - `solarevo/tools/atomic_tools.py`（`read_code` 返回裸 `FILE_NOT_FOUND`）
- **问题机制**：
  1. Prompt 写的是 `Workspace is at exp_0.` 与 `Only files under forecast_backbones/exp_*/ are writable`，**从未告诉模型实际可写目录名是 `forecast_backbones/exp_m6/`，也未提供该目录下的文件树**（如入口模型文件、YAML 配置文件路径 `config/configs.yaml`、损失函数文件 `nw_pv_loss.py` 等）。
  2. 弱模型天然把 `exp_id`（`exp_0`）和目录名混淆，连续 4 轮在 `forecast_backbones/exp_0/...` 撞墙。
  3. 第 5 轮之所以碰巧读到 `exp_m6/transformer_models.py`，只是因为该路径恰好硬编码在 `read_code` 的工具描述示例里；**一旦切换到 `m4`、`m8` 或其他 backbone，模型将彻底无法定位文件**。
  4. `read_code` 报 `FILE_NOT_FOUND` 时不附带可用路径列表，导致模型后续又在 `exp_m6/config.yaml`、`exp_m6/model.py` 上白耗 2 轮。
- **对轨迹质量的伤害**：前 7 轮中有 6 轮是低级 `FILE_NOT_FOUND`，严重拉长无效上下文并消耗 `max_turns`。

### 问题 2（P0）：允许 0-trial 提前交卷逃逸（`NO_TOOL_CALL_NUDGE` 诱导 + `finish` 无门槛放行）

- **代码位置**：
  - `solarevo/runtime/prompts.py`（`NO_TOOL_CALL_NUDGE`）
  - `solarevo/tools/atomic_tools.py`（`rollback_or_finish`）
- **问题机制**：
  1. 当模型输出纯文本漏调工具时，`NO_TOOL_CALL_NUDGE` 回复：`"Your last message contained no valid tool call. Continue by calling exactly one tool, or call rollback_or_finish(mode='finish') to submit."` —— **即使 `used_trials == 0`，也在主动给弱模型递“直接交卷退出”的逃生门**。
  2. `rollback_or_finish(mode='finish')` 不校验是否至少执行过一次有效尝试（`used_trials >= 1` 或至少有一次 `apply_patch` / `l2`），直接接受 `finish(exp_0)` 并返回 `ok: true`，CLI 以退出码 `0` 宣告成功。
- **对轨迹质量的伤害**：弱模型/RL 策略一旦遇到报错或读码受阻，就会学会“立刻 `finish(exp_0)` 零风险拿 `delta_gain=0`”的 reward hacking / 摆烂行为，产出的轨迹完全不包含“改码 → L1 → L2 → 归因反思”主流程。

### 问题 3（P0）：`export-sft` 缺少轨迹与轮次级质量门控，直接将废轨和报错轮次写入 SFT 数据集

- **代码位置**：
  - `solarevo/runtime/sft_export.py`（`episode_to_sft_samples`、`_drop_format_error_turns`）
- **问题机制**：
  1. `export-sft` 仅丢弃了“没有 tool call / JSON 参数无法解析”的轮次（本轮 `dropped_turns: 2`），**未过滤**：
     - 0-trial / 0-L2 / 未产生正向增益（或无有效探索）的废 episode；
     - `tool` 返回 `ok: false`（`FILE_NOT_FOUND`、`TARGET_NOT_FOUND`、`FORMAT_ERR`）的助手轮次。
  2. 实测 `sft_smoke.jsonl` 写出了 1 条 22 消息样本，其中 **6 轮盲猜路径、1 轮幻觉 `apply_patch`、1 轮 0-trial 交卷全都是 `loss_mask=1`**。
- **对轨迹质量的伤害**：如果直接拿这类轨迹喂给 `Qwen3-8B` 做 SFT，会直接把“胡乱猜路径 + 不看代码硬改 + 报错就提前交卷”蒸馏进学生模型。

### 问题 4（P1）：代码定位粒度过粗 + `apply_patch` 报错无引导，导致弱模型不读代码即幻觉修改

- **代码位置**：
  - `solarevo/tools/atomic_tools.py`（`read_code`、`apply_patch`）
- **问题机制**：
  1. `transformer_models.py` 共 480 行，而 `read_code` 每次上限 120 行且没有符号大纲（类/函数/行号索引）或关键词定位能力；弱模型第 5 轮只读了前 60 行（全是注释与 import），第 10 轮就靠想象写出 `target_block="loss = F.mse_loss(preds, labels)"`。
  2. `apply_patch` 失败只返回一句 `"target_block not found verbatim in file."`，既不提示文件实际行数，也不引导其用 `read_code` 读取目标行区。

### 问题 5（P1）：`sensitivity_probe` 在短步数代理基线上全员 `unused` 时被静默丢弃，掩盖了“基线欠拟合”

- **代码位置**：
  - `solarevo/autoresearch/attribution.py`（第 90–94 行）
- **问题机制**：
  1. 本次 `max_steps=20` 的短代理训练下，`baseline_exp0.json` 中 `sensitivity_probe` 测得全部 6 个输入特征均为 `status: "unused"`（掉点仅 `-0.02 ~ +0.01`），且 `exp_0` 的 nRMSE（23.21%）远逊于输入提示 `tsfm_cov_predict`（12.36%）。
  2. `attribution.py` 中 `if idle and any(item["status"] == "used" for item in inputs):` 在所有特征都 `unused` 时直接静默跳过探针报告，未向日志或模型提示“基线训练步数不足 / 尚未收敛”，反而把误差全部归因为 `worse_than_hint up to 47% -> covariate_fusion`。
- **对轨迹质量的伤害**：若在正式 GPU 环境中误配过短的 `max_steps` 或过小的学习率，模型会被诊断信息误导去改架构，而不是识别出基线欠拟合/优化预算问题。

---

## 4. 建议修复优先级（聚焦轨迹质量）

1. **在首轮 Prompt 中显式提供工作区可写目录与紧凑文件地图**（如 `Mutable model dir: forecast_backbones/exp_m6/` 及关键文件列表与行数：`transformer_models.py (480 lines)`、`config/configs.yaml (71 lines)`、`nw_pv_loss.py`、`layers/...`），同时在 `read_code` 的 `FILE_NOT_FOUND` 错误里返回该目录可用文件清单（或补一个只读 `list_files`）。
2. **封堵 0-trial 提前交卷漏洞**：
   - `NO_TOOL_CALL_NUDGE` 在 `used_trials == 0`（或仍有剩余预算）时，**不要**主动提示 `or call rollback_or_finish(mode='finish')`；
   - `rollback_or_finish(mode='finish')` 在 `used_trials == 0` 时拒绝交卷并返回明确错误（要求至少完成 1 次真实 L2/HPO 实验或耗尽预算）。
3. **为 `export-sft` 增加轨迹质量与轮次过滤开关**：
   - 支持按 segment/episode 过滤（如默认拒绝 `n_l2_runs == 0`、`trials_used == 0` 或仅保留有效改善/有效探索轨迹）；
   - 对 `FORMAT_ERR`（`FILE_NOT_FOUND`、`TARGET_NOT_FOUND` 等）产生的失败工具调用轮次支持置 `loss_mask=0` 或过滤，避免污染 SFT 梯度。
4. **增强代码导航与 `apply_patch` 错误反馈**：
   - 在 `read_code` 或首轮文件地图中提供类/函数起止行号（例如 `__init__`、`forward`、loss 计算行段），降低弱模型读码成本；
   - `apply_patch` 报 `TARGET_NOT_FOUND` 时提示先用 `read_code` 读取精确代码片段。
5. **显式告警 `sensitivity_probe` 全员 `unused`**：当所有输入特征均 `unused` 时，在归因或日志中明确标注 `baseline_undertrained`，提醒检查代理训练步数/学习率设置。

---

## 附录：本地 macOS / Mac GPU 兼容性记录（非 Linux GPU 产轨阻塞项）

以下两项仅影响在 macOS 本地联调，不影响 Linux + NVIDIA GPU 生产产轨，留作备忘：
- `solarevo/verifiers/l2_proxy_runner.py::_run_process_group()` 使用了 macOS CPython 不存在的 `os.waitid`，在 macOS 上直接报 `AttributeError`（本次仅用内存垫片绕过，未改源码）。
- `NextGenPVForecast/pipelines/transformer_trainer.py` 中 `device_name('auto')` 与 `use_cpu = device == 'cpu' or not torch.cuda.is_available()` 忽略了 Apple Silicon MPS（实测本机 M6 MPS 跑 M6 前向+反向比 CPU 快 6.1 倍：`37.4 ms/step` vs `227.2 ms/step`）。
