# L2/L3 保真度标定与 L3 终审滤网：设计

状态：已批准并实现（2026-12-24）；尚未在真实 GPU 与数据上验证。本文只写任务书之外的决定与差异；未提及处按任务书执行。
标 **[偏离]** 的条目与任务书原文不同，请重点审阅。

## 1. 目的

- `calibrate-l2`：在大规模产轨 / GRPO 前，为**一个**模型选出排名与 L3 一致的最短 L2 预算。
- `verify-l3`：产轨后对每个 Episode 的最优版本补跑 L3，供 `export-sft` 剔除“L2 涨、L3 不涨”的轨迹。

不做：在线自动标定、多模型混评、改动 5 个原子工具与 `SolarEvoEnv`、自动生成 DPO 数据。

## 2. 实现方式

| 方案 | 取舍 |
| :--- | :--- |
| **A. 两个离线模块，共用一个“沙箱内跑一次”函数（采用）** | 直接组合 `WorkspaceManager` + `verify_frozen` + `run_l2_proxy` + `compute_gain`；口径一致，易注入 mock |
| B. 复用 `run_episode` / `L2Evaluator` | 自带 lineage、快照与多种子确认逻辑，离线任务用不上，还要伪造 `ExperimentNode` |
| C. 直接调用上游 `pipelines` 全量训练 | 选模规则与 L2 不同（可选最佳 checkpoint），且缺少冻结校验 |

共用函数每次：建沙箱 → 注入候选 → `verify_frozen` → 训练评分 → `verify_frozen` → 回收。GPU 分配复用 `episode._GpuPool`。

## 3. 已确认的四项决定

1. **多场站**：`verify-l3` 增加 `--manifest <batch.yaml>`，先按 `episode_id`、再按 `station_id` 找到数据目录。同一 `station_id` 对应多组不同目录且无法用 `episode_id` 区分时报错。不给 manifest 时必须同时给 `--train-dir`、`--valid-dir`、`--station-id`，其他场站的记录跳过并计数。
2. **`base_model` 写入 trace**：`episode.py` 的 `metadata` 增加一个字段。旧 trace 没有该字段时，由 `artifacts/exp_<base_model>` 是否存在推断。不匹配的记录默认跳过并计数，`--strict-base-model` 时报错。
3. **L3 噪声与多种子**：
   - 每个场站的 `exp_0` L3 基线默认跑 3 个种子（`--l3-noise-seeds`），用现有 `estimate_noise` 得到 L3 噪声，结果由 `BaselineCache` 缓存。
   - **[偏离]** 判定阈值为 `delta = max(noise_delta, L3 噪声)`，不是固定的 0.002。
   - 候选默认跑 1 个种子。`--l3-confirm-seeds N`（默认 1，即关闭）时，仅对 `|l3_gain - delta| <= L3 噪声`，或某榜增益距护栏阈值不超过 L3 噪声的临界样本补足到 N 个种子，与同种子 `exp_0` 比均值。基线种子数取 `max(--l3-noise-seeds, N)`。
4. **L3 口径**：固定用最终 checkpoint 评分，不启用早停。`--l3-epochs` / `--l3-max-steps` 必填其一，不默认 45。
   - 选法：`calibrate-l2` 允许 `candidates` 为空，此时只在各档位训练 `exp_0` 并报告四榜原始分，可用来找到分数走平的 epoch。每档都是独立训练，因为 OneCycle 会随总长缩放。

## 4. `calibrate-l2`

- **调度覆盖 [偏离]**：`l2_budgets` / `l3_budget` 的 `overrides`（以及 `--l3-overrides`）只接受 `train.warmup_steps`、`train.warmup_ratio`、`train.pct_start`。其他键（如 `train.lr`）报错，因为它们会压过候选自己的 YAML，抹掉调参结果。
  - m6 使用 OneCycle（`lradj: TST`）：应调 `pct_start`；上游会拒绝 OneCycle 搭配非零 warmup。
- **候选**：
  - `code_dir` 目录名必须是 `exp_<base_model>`；含符号链接或越界路径即拒绝；整体替换沙箱中的同名目录。
  - `config_overrides` 使用模型自身 YAML 的键名（如 m6 的 `optimization.learning_rate`），深合并进沙箱内的 YAML；键不存在则报错，防止拼写错误成为无效候选。
- **断点续跑 [偏离]**：`runs.jsonl` 的键在 `(base_model, candidate_id, budget_name, seed)` 之外增加 `fingerprint`（候选代码、冻结代码、数据标识、预算设置）。改了档位或候选就会重跑。失败项重跑时会再试。
- **指标细节**：L2 打平的可比对计为不一致；Top-K 并列按候选顺序取；`exp_0` 以增益 0 参与排名。
- **选档 [偏离]**：共同成功的候选（含 `exp_0`）少于 `min_candidates`（默认 6）或可比对少于 `min_comparable_pairs`（默认 10）时，`recommended_budget: null` 并说明原因。
- `exp_0` 在某档失败时，该档不计算指标；在 L3 失败则整个命令报错。
- 标定配置设置了 `frozen_dirs` 时（如 m4），`suggested_episode_snippet` 附带警告：`solarevo run` 目前没有该字段。本次不扩展 `EpisodeConfig`。

## 5. `verify-l3`

- **L2 增益**取 trace 中 `exp_id == best_exp_id` 的最后一个有 `delta_gain` 的 segment。
- **L2 显著性 [偏离]**：阈值取 `max(noise_delta, 记录中的 significance_delta)`，与产轨时的口径一致。
- **判定**（“L2 显著”指超过上述阈值，自上而下匹配）：

| 条件 | verdict |
| :--- | :--- |
| `exp_0` 最优，或 L2 不显著 | `neutral`（不跑 L3） |
| L3 训练或完整性校验失败 | `failed` |
| `l3_gain > delta` 且未触发护栏 | `confirmed` |
| 其余 | `proxy_overfit` |

- **缺少 artifact**（未开 `keep_mutable`）：不写 verdict，在摘要中列为 `missing_artifact`，退出码 1。它不代表模型失败。
- **输出**：每行含 `episode_id`、`base_model`、`verdict`、L2/L3 增益、`delta`、各种子得分、护栏详情与 `fingerprint`。续跑按 `(episode_id, fingerprint)` 跳过，`failed` 会再试；同一 Episode 以最后一行为准。
- **已知限制**：trace 无法证明 artifact 就是 `best_exp_id` 的代码（产轨时恢复快照失败只有一条日志警告）。L2 与 L3 用同一验证集，`confirmed` 不等于在未见数据上有效。

## 6. `export-sft`

`--l3-verdicts` 与 `--allowed-verdicts`（默认 `confirmed`）按 `episode_id` 过滤；没有 verdict 的 Episode 不导出，并记录数量。只给 `--allowed-verdicts` 时报错。不传二者时不按 verdict 过滤。

质量门控（默认开启，`--no-drop-idle` 关闭）：没有任何 L2/HPO 运行的 Episode，以及还有 trial 却只提交 `exp_0` 的弃权 segment 不导出。被以 `FORMAT_ERR` 拒绝的工具调用轮次始终保留为上下文，但 `loss_mask=0`，数量记在 `metadata.masked_turns`。

## 7. 测试与验收

任务书第 5 节全部用例，另加：多场站经 manifest 取到各自数据、旧 trace 推断 `base_model`、预算中的 `train.lr` 被拒、改档位后不复用旧结果、样本不足不推荐、临界样本才补种子、缺 artifact 不记为 `failed`。

测试用 mock 替换 `run_l2_proxy`，因此**不能**证明真实 GPU 训练或阈值合理；这两点需要在有 GPU 和真实数据的机器上验证。
