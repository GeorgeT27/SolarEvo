# Stage 1 真实端到端干跑验收清单与配置模板规范

本文档定义 `SolarEvo` Stage 1 收官前的 **两步真实端到端（E2E）验收流程** 与 **`configs/` 标准 YAML 模板**，确保先用低成本弱模型把真实工程管道彻底跑通，再无缝切换 **`DeepSeek-V4.1-flash`** 评估科研能力与策略缺口。

---

## 1. 两步验证策略

| 阶段 | 使用模型 | 核心目标 | 预算与时长设定 |
| :--- | :--- | :--- | :--- |
| **Step A：弱模型全链路通车** | 便宜/快速弱模型（或本地小 vLLM） | **只验管道 100% 跑通、不求涨点**：排查真实数据路径、YAML 校验、API 字段、`l2_overrides`、显存回收、诊断回填、State Folding、`trace.jsonl` 与 `export-sft` | `max_trials: 2`，`max_steps: 20`（注意 `warmup_steps < max_steps`），`significance_delta: 0.002`，`noise_seeds: 1` |
| **Step B：老师模型科研试跑** | **`DeepSeek-V4.1-flash`** | 评估真实科研探索质量、双轨切换、4 榜增益、思考链深度、以及离线 PaSa 论文库覆盖缺口 | `max_trials: 5`，`epochs: 3.0`，`noise_seeds: 3`，`reasoning_field: reasoning_content`，可选挂载 `--paper-kb` |

---

## 2. 标准配置模板（放在 `configs/` 目录，字段严格对齐 `solarevo/episode.py::EpisodeConfig`）

> 注意：`EpisodeConfig.from_mapping` 会严格拒绝未知字段，且严禁在 YAML 中写入明文 `api_key`（只填环境变量名 `api_key_env`）。

### 2.1 `configs/episode_smoke_weak.yaml`（Step A 弱模型快速通车）
```yaml
# Step A: 弱模型快速端到端通车配置（请按本机实际数据路径与弱模型服务替换占位项）
target_repo: ../NextGenPVForecast
base_model: m6
train_dir: /path/to/pv_data/train
valid_dir: /path/to/pv_data/valid
station_id: smoke_station_01
split_group: held_in

# 弱模型 OpenAI 兼容接口（可按实际模型改 reasoning_field: none | reasoning | reasoning_content）
model: weak-model-name
base_url: http://localhost:8000/v1
api_key_env: OPENAI_API_KEY
reasoning_field: none
request_params:
  temperature: 0.2
  max_tokens: 2048

# 极短预算：快速走完多轮折叠、L1/L2 与回滚/交卷
max_trials: 2
max_l1_retries: 2
max_turns: 25
policy: dual_track
enable_sensitivity_probe: true
noise_seeds: 1
significance_delta: 0.002

# 极短 L2 代理（注意：若模板内 warmup_steps >= max_steps 会被上游拒绝，需在 l2_overrides 覆盖）
max_steps: 20
seed: 42
device: auto
l2_timeout_s: 300.0
l2_overrides:
  train:
    warmup_steps: 0

confirm_seeds: 1                # 干跑只用单种子；正式产轨用 3
allow_hpo: true                 # 是否提供 verify_and_run(mode='l2_hpo')
hpo_n_trials: 2                 # 单次搜索的训练次数（正式默认 5）
# hpo_trial_cost: 1             # 单次搜索消耗的 Trial 数
# hpo_timeout_s: 1800.0         # 单次搜索总时长上限；单次训练仍受 l2_timeout_s 限制

runs_root: runs/smoke_weak
keep_mutable: true
```

### 2.2 `configs/episode_m6_deepseek.yaml`（Step B `DeepSeek-V4.1-flash` 正式试跑）
```yaml
# Step B: 家内 DeepSeek-V4.1-flash 正式产轨配置
target_repo: ../NextGenPVForecast
base_model: m6
train_dir: /path/to/pv_data/train
valid_dir: /path/to/pv_data/valid
station_id: station_01
split_group: held_in

model: deepseek-v4.1-flash
base_url: https://your-deepseek-endpoint/v1
api_key_env: DEEPSEEK_API_KEY
reasoning_field: reasoning_content
request_params:
  temperature: 0.7
  max_tokens: 4096

max_trials: 5
max_l1_retries: 3
max_turns: 60
policy: dual_track
# paper_kb: ./pv_paper_kb        # 离线 PaSa 论文库就绪后取消注释启用
paper_outcomes: write
enable_sensitivity_probe: true
noise_seeds: 3

epochs: 3.0
seed: 42
device: auto
l2_timeout_s: 600.0

confirm_seeds: 3                # 单种子刷新最优时，自动补跑 seed+1、seed+2，以均值为准；与 noise_seeds 保持一致
allow_hpo: true                 # 是否提供 verify_and_run(mode='l2_hpo')；每个版本限一次
hpo_n_trials: 5                 # 单次搜索的训练次数（安装 optuna 用 TPE，否则均匀取点）
hpo_trial_cost: 1               # 单次搜索消耗的 Trial 数
hpo_timeout_s: 3000.0           # 单次搜索总时长上限（不含胜者的多种子确认）

runs_root: runs/deepseek_pilot
keep_mutable: true
```

### 2.3 `configs/batch_example.yaml`（多站并发批跑清单示例）
```yaml
defaults:
  target_repo: ../NextGenPVForecast
  base_model: m6
  split_group: held_in
  model: deepseek-v4.1-flash
  base_url: https://your-deepseek-endpoint/v1
  api_key_env: DEEPSEEK_API_KEY
  reasoning_field: reasoning_content
  max_trials: 5
  epochs: 3.0
  noise_seeds: 3
  confirm_seeds: 3
  allow_hpo: true
  policy: dual_track
  paper_outcomes: write
  runs_root: runs/batch_held_in
  keep_mutable: true

episodes:
  - episode_id: ep_station_01
    station_id: station_01
    train_dir: /path/to/pv_data/station_01/train
    valid_dir: /path/to/pv_data/station_01/valid
  - episode_id: ep_station_02
    station_id: station_02
    train_dir: /path/to/pv_data/station_02/train
    valid_dir: /path/to/pv_data/station_02/valid
```

---

## 3. 8 项硬性端到端验收清单（逐项 PASS / FAIL）

Step A 弱模型干跑完成后，必须逐项核验以下 8 条并输出结构化体检报告：

1. **环境自检通过**：
   - 执行 `solarevo check-env --config configs/episode_smoke_weak.yaml`，所有检查项（目标仓库、基线 L1、PyTorch/CUDA、LLM 端点连通性）均为 `PASS` 且退出码为 `0`。
2. **源仓库零污染（防越权）**：
   - 运行前后在 `../NextGenPVForecast` 执行 `git status --short`，输出完全一致、零未跟踪文件、冻结代码零修改。
3. **基线预热与二次缓存命中**：
   - 首次运行完成 `exp_0` 预热并在 `<runs_root>/baseline_cache` 落盘；
   - 使用相同数据与配置再触发一次（或检查日志），验证命中 `BaselineCache` 秒级跳过基线重复训练。
4. **工具、L1/L2、诊断与可选探针闭环**：
   - 至少完整走通一轮 `apply_patch` → `verify_and_run(mode='l1')` → `verify_and_run(mode='l2')`（或 L1 失败原地自修/折叠）；
   - 验证 `pv_diagnose` 产出 Layer 1 `summary` 及 Layer 2 下钻切片；若开启 `enable_sensitivity_probe: true`，验证 `exp_0` 成功产出特征掉点 $\Delta_{\text{drop}}$。
5. **State Folding 与 `trace.jsonl` 完整性**：
   - 逐行 `json.loads` 全部成功；
   - 检查分段 `segments` 正确折叠（报错堆栈未泄漏到下一段）；
   - 每条消息 `loss_mask` 准确（`assistant=1`，`system/user/tool=0`），无冗余 `null` 键；
   - 全文检索环境变量中的 API Key，确认**零明文泄漏**进 stdout/stderr/trace。
6. **产物留存与临时工作区清理**：
   - `keep_mutable: true` 下 `<runs_root>/<episode_id>/artifacts/` 保留最优模型补丁代码；临时工作区已安全清理，无残留僵尸训练子进程或显存泄漏。
7. **Experience Stripping 与 `export-sft` 验证**：
   - 执行 `solarevo export-sft <runs_root>/trace.jsonl <runs_root>/sft_smoke.jsonl --reasoning-mode think`；
   - 若挂载了 `--paper-kb`（哪怕 1–2 张示例卡片），验证导出样本中 `<external_hints>` 已被彻底剥离且每条样本 `len(messages) == len(loss_mask)`。
8. **耗时与资源基线标定（为 Step B `DeepSeek-V4.1-flash` 调参提供实测数据）**：
   - 实测记录：单次 L1 耗时（秒）、单次 L2 耗时（秒）、推理探针耗时（秒）、GPU 显存峰值（GB）、单 Episode 总耗时与 Token 用量，并给出 Step B 正式跑 `DeepSeek-V4.1-flash` 推荐的 `epochs` / `max_steps` / `l2_timeout_s` 设定。
