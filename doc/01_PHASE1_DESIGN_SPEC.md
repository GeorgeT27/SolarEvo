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
│   ├── verifiers/               # [已完成] 通用 L1 / L2 校验器与并发隔离基础设施
│   │   ├── workspace.py         # 并发工作区隔离 (WorkspaceManager 冻结代码独立拷贝) + exp_0 基线缓存 (BaselineCache)
│   │   ├── l1_contract.py       # 1-2s CPU 子进程：通用模型契约校验 (可插拔 ContractSpec / forward/backward/inference/NaN/预算)
│   │   └── l2_proxy_runner.py   # 分钟级子进程：调用冻结 execute_training 短 Epoch 代理 + 4 榜打分与增益计算
│   ├── diagnose/                # [已完成] 纯 Python 两层渐进式光伏机理计算核
│   │   ├── _windows.py          # 读取预测表 / 可选气象表，对齐、按容量归一化、抽样
│   │   └── pv_diagnose.py       # predictions.parquet + 可选训练动态 → Layer 1 总览 (~500–650 Token) + Layer 2 按需下钻
│   ├── runtime/                 # [已完成] 环境状态机 + OpenAI 驱动 + 轨迹记录与导出
│   │   ├── env.py               # SolarEvoEnv：纯 Python 状态机（工具、折叠、预算、终止、loss_mask）
│   │   ├── messages.py          # 思考链 / tool_calls 归一化（DeepSeek、vLLM、Qwen）
│   │   ├── prompts.py           # ~400 Token 极薄 System Prompt + Lineage Table 渲染
│   │   ├── llm_client.py        # 薄 /v1/chat/completions 客户端
│   │   ├── runner.py            # OpenAIRunner：用客户端驱动 SolarEvoEnv
│   │   ├── trace_logger.py      # 分段 trace.jsonl 落盘
│   │   └── sft_export.py        # trace.jsonl → Qwen apply_chat_template 样本
│   ├── autoresearch/            # [已完成] 误差归因、区域账本、双轨策略（见 03 文档）
│   ├── paper_rag/               # [已完成] 离线文献卡片（见 03 文档）
│   ├── episode.py               # [已完成] EpisodeConfig + run_episode / run_batch 编排（外部依赖经 Components 注入）
│   ├── check_env.py             # [已完成] 新机器自检
│   └── cli.py                   # [已完成] 统一终端入口 (solarevo run / batch / check-env / export-sft)
├── pyproject.toml               # [已完成] 极简打包配置，注册 solarevo CLI 入口
└── tests/
    ├── test_atomic_tools.py     # [已完成] 5 原子工具
    ├── test_runtime_messages.py # [已完成] 归一化
    ├── test_runtime_env.py      # [已完成] 纯 Python 状态机
    ├── test_runtime_runner_and_export.py  # [已完成] OpenAI 驱动、落盘与 SFT 导出
    ├── test_cli.py              # [已完成] CLI 端到端（假 LLM / L1 / L2，离线）
    ├── test_pv_diagnose.py      # [已完成] 诊断核、section 下钻、首轮 prompt、L2 回调
    ├── test_verifiers_*.py      # [已完成] 工作区 / 基线缓存、L1、L2
    └── test_verifiers_integration.py      # [已完成] 真实 M6 端到端（SOLAREVO_SMOKE=1 启用）
```

---

## 2. 已完成模块：`solarevo/tools/`（请勿破坏现有契约）

5 个受控原子工具已实现并全部通过单元测试：
1. `get_diagnosis(exp_id, section="summary")`：读取 `ToolContext.diagnoses[exp_id]` 的两层渐进式机理 JSON（默认返回 Layer 1 `summary` 体检总表；可选按需下钻 `section ∈ {"summary", "hourly", "stations", "worst_cases", "compare"}`，100% 向后兼容旧单参数调用与扁平字典）。
2. `read_code(path, start_line, end_line)`：读白名单（`forecast_backbones/`, `interfaces/`, `docs/`），单次 $\le 120$ 行。
3. `apply_patch(file_path, mode, action_type, hypothesis, replacement, target_block=None)`：写白名单（仅当前模型目录 `forecast_backbones/exp_<model>/`；该目录与文件清单写入每段 user prompt，路径出错时工具也会返回），强绑 `action_type ∈ {Follow-up, Composition}` 与 `hypothesis`（$\ge 10$ 字符），自动打快照与记录 `parent_exp_id`。
4. `verify_and_run(mode, exp_id=None, hpo_space=None)`：`l1` 先跑 `ast.parse` 再调可注入的 `ctx.l1_verifier`；`l2` 强制要求 L1 先通过并消耗 1 次 Trial 预算，自动按 `ctx.significance_delta` 判定 `NO_SIGNIFICANT_GAIN`；`l2_hpo` 对已有 L2 分数的当前版本做一次有界调参并生成新节点（见 [03 第 7 节](03_AUTORESEARCH_POLICY_SPEC.md)）；报错自动截断尾 30 行。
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

  7. **实现约定**：
     - `timeout_s` 从开始导入模型时计时（torch 自身的加载另有 120s 余量）；单步耗时上限按 CPU 时间计，避免并发采样时误伤。
     - 环境故障（缺 torch、batch factory 损坏）抛 `L1SetupError`，不作为模型失败返回。
     - 梯度为 `None` 的参数允许存在，数量记入 `params_without_grad`；全部缺失或为零才失败。
     - M6 用默认预设即可。M8 需补充 `timestamp_win`、`tsfm_predict` 两列，并设 `config_overrides={"response.enabled": False}`（只覆盖 Axial 分支）。M4 依赖目标仓库中不存在的 `pipelines.forecasting`，目前无法校验。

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
  5. **实现约定**：
     - 评分规则：固定 seed 训练一次，用冻结的 `evaluate_bundle` 对**最终 checkpoint** 评分，基线与实验一致。训练用 `mode=train`，因为 `train_validate` 会拒绝无法给四榜全部评分的验证集。
     - 评分相关列（容量、目标、时间、场站）由 `L2ProxyConfig.data_columns` 固定，不读取可被改写的 YAML，否则调大 `capacity_col` 即可抬高所有分数。
     - 基线有分而实验缺失的榜会触发护栏；四榜均不可比时返回失败，绝不返回 `delta_gain=None`。触发护栏时，`verify_and_run` 会把 `regression_guard_triggered` / `regressed_boards` / `lost_metrics` 一并返回给模型。
     - 改动不在 `exp_<base_model>/` 内（不会被训练），或工作区代码与目标实验快照不一致时，训练前即拒绝。
     - 模型代码与评分在同一进程内，蓄意在内存中篡改评分器的代码无法检测。

### 3.3 `solarevo/verifiers/workspace.py`（并发工作区隔离 & 基线 `exp_0` 缓存）
为支撑 Phase 2 多站批跑与 Phase 4 `veRL` 并发 `G=8` GRPO 采样，环境层必须提供以下两项基础设施：
- **`WorkspaceManager`（独立拷贝沙盒）**：
  - 接收外部只读源仓库路径（如 `--target-repo ../nextgenpvforecast`）、运行根目录与基线模型名（如 `m6`）。
  - 为每个 Episode 创建独立隔离目录 `<runs_root>/<episode_id>/workspace/`：
    - 冻结目录（`pipelines/`、`interfaces/`、`docs/`、`eval_shell/`、`train_shell/`）为**真实拷贝**（合计约 5 MB）。**不能用 symlink**：上游用 `Path(__file__).resolve()` 定位根目录，symlink 会指回源仓库，静默训练未打补丁的代码与 YAML；`ToolContext` 也会拒绝读取解析到工作区之外的路径。只有大体积外部数据 / 权重才使用 symlink。
    - 可变目录 `forecast_backbones/exp_<model>/` 由源仓库的 `forecast_backbones/<model>/` 拷贝生成（源仓库没有 `exp_*` 目录）。
    - `forecast_backbones/<model>` 是指向 `exp_<model>` 的工作区内相对链接：上游按模型名（`m4`/`m6`/`m7`/`m8`）分派，因此 L2 仍以 `m6` 为模型名，加载到的是打过补丁的代码。
  - `verify_frozen(workspace)` 比对创建时记录在内存中的摘要，发现冻结代码被改动即报错；L2 在训练前后各检查一次，防止模型代码篡改评分器。
  - 支持上下文管理器与安全清理（只删除自己创建的目录，链接只移除不跟随；可选保留 `exp_<model>` 产物）。
- **`BaselineCache`（`exp_0` 基线预热与磁盘缓存）**：
  - 按确定性指纹（至少包含 `station_id`/数据切分指纹、L2 代理配置摘要、基线模型代码哈希）在本地磁盘做原子 JSON 缓存（写临时文件再 `os.replace`，防并发写冲突）。
  - 缓存 `exp_0` 的 4 榜基线分数 `metrics` 与初始诊断 JSON，新 Episode 启动时直接注入 `ToolContext`，避免重复训练基线。

*(注：3.1–3.3 锁定了外部契约、安全隔离边界、失败归因与并发不变量；内部辅助类划分、配置数据类组织方式与日志细节由实现者按工程最佳实践自主设计。)*

### 3.4 `solarevo/diagnose/pv_diagnose.py`（纯 Python 两层渐进式光伏机理核）
- **定位**：纯文本 Agent（面向无视觉编码器的 `Qwen 7B/8B/27B`）的“眼睛”，直接从 L2 评估落盘的 `predictions.parquet`（标准 5 列：`station`、`timestamp_win`、`cap`、`observe_power_future`、`observe_power_predict`）+ 可选的训练结构化状态（如 `trainer_state.json`）与可选气象特征列实时计算（纯 NumPy/Pandas，单次 `<1s`，不依赖图像/视觉、不强绑 `statsmodels`、不从非结构化训练文本 log 中正则抓取）。
- **双模与通用长度适配**：
  - **独立模式（默认）**：仅凭 `predictions.parquet` 5 列即可独立完成全部计算（利用归一化真值爬坡率 $|\Delta P_{\text{true}}|/\text{cap}$ 切分晴天平稳段 vs 多云突变段）；
  - **气象增强模式（可选）**：若输入表附带或按 `(station, timestamp_win)` 关联了 `general_ghi_predict` / `tsfm_cov_predict`，优先用辐照度波动率切分工况，并可选输出相对提示基线的胜率；
  - **通用步长适配**：预测长度按实际数组长度动态切分（192 步 / 15 分钟作为默认预设，不写死 192）。
- **两层渐进式诊断结构（Summary + On-Demand Drill-down）**：
  - 一次计算产出一份完整诊断包写入 `ctx.diagnoses[exp_id]`，由 `get_diagnosis(exp_id, section="summary")` 按需切片返回（严禁输出值为 `null` 的冗余键）：
  - **Layer 1：体检总表（`section="summary"`，默认返回，目标 `~500–650 Token`）**：
    1. `meta`：`exp_id`、`n_stations`、`n_windows`、`pred_len`、`regime_source`（`"ghi"` 或 `"power_ramp"`）；
    2. `scores`：4 榜百分制准确率（`ods_ultra_short / ods_short / nanwang_ultra_short / nanwang_short`）及相对基线 `exp_0` 的升降（若提供）；
    3. `regime_breakdown`：晴天平稳段 vs 多云突变段对比（`nrmse_pct`、`bias_pct`、`ratio`、`ramp_to_clear_ratio`）+ **MSE 误差分解（偏差项 Bias² / 振幅方差项 / 相位相关性项）** + **爬坡滞后步数（`ramp_lag_steps`）与方向命中率（`ramp_dir_acc`）**；
    4. `diurnal_profile`：日内 4 关键物理时段（夜间 `20:00–06:00`、日出爬坡 `06:00–09:00`、正午尖峰 `10:00–14:00`、日落下降 `15:00–19:00`）误差与偏差；
    5. `horizon_decay`：超短期（默认 1–16 步）、D+1 短期（17–96 步）、D+2 短期（97–192 步）误差衰减与比值；
    6. `tail_and_physics`：误差分位数（`P50 / P90 / P99`）、`top_5pct_mse_share`（重尾集中度）、物理越界率（`negative_pred_ratio`、`over_cap_ratio`、`high_power_peak_bias_pct`）；
    7. `residual_dynamics`：残差关键滞后自相关（`acf_lag1 / lag4 / lag16 / lag96`）、FFT 主周期步数、轻量平稳性指标；
    8. `training_dynamics`（可选，当传入结构化训练状态如 `trainer_state.json` 时填充）：`train_loss_final`、`eval_loss_best`、`best_epoch_or_step`、`overfit_gap`（区分过拟合与欠拟合）。
  - **Layer 2：按需下钻复查（每次 `~300–500 Token`）**：
    - `section="hourly"`：24 小时逐小时 `nrmse_pct` 与 `bias_pct` 紧凑数组；
    - `section="stations"`：分场站误差分布摘要 + 最差/最好 Top-K 场站剖面；
    - `section="worst_cases"`：Top-3 最差突变窗口的结构化数值切片（场站、起报时间、容量、真值 vs 预测关键拐点变化，让纯文本模型“看见”错例）；
    - `section="compare"`：当前 `exp_k` 与 `parent_exp_id` / `exp_0` 在核心切片上的逐项 Diff 表（如多云段降幅 vs 晴天段变化）。
- **工具层向后兼容与 L2 闭环**：
  - `solarevo/tools/schemas.py` 与 `atomic_tools.py` 中的 `get_diagnosis` 新增可选参数 `section`（默认 `"summary"`）；若 `ctx.diagnoses[exp_id]` 为旧版扁平字典，调用 `section="summary"` 必须无缝兼容返回原字典，确保现有 `tests/test_atomic_tools.py`、`tests/test_runtime_*.py` 100% 继续通过。
  - 提供可插拔回调构建器（如 `make_l2_diagnosis_callback(ctx, ...)`），可直接挂入 `l2_proxy_runner.py` 的 `on_l2_complete` 回调，实现 L2 评估完成后自动计算并回填 `ctx.diagnoses[exp_id]` 的闭环。

- **实现约定**：
  - **时间口径**：`timestamp_win` 是起报时刻，数组第 `i` 个元素对应 `起报时刻 + (i+1) × 15 分钟`；epoch 或带时区的时间统一转为 `Asia/Shanghai`。容量取每站中位数，与冻结评分器一致。
  - **单位与符号**：误差 = 预测 − 真值，单位为容量百分比；偏差为正表示高估，`ramp_lag_steps` 为正表示预测滞后。相关性太低、无法识别滞后时省略该键。
  - **只统计白天**：工况、步长衰减、误差分位数只用目标时刻在 06:00–20:00 的点，避免夜间零值稀释误差；夜间误差见 `diurnal_profile` 与 `hourly`。`ratio` 是该工况占白天点数的比例。
  - **工况切分**：相邻步变化 ≥ 容量的 8%（每 15 分钟，随步长缩放）记为突变，前后各扩 2 步。辐照度缺测超过 10% 或过于平滑（突变点不足 1%）时自动退回真值爬坡率。
  - **抽样**：超过 `max_windows=4000` 个窗口时按固定种子抽样并在 `meta.sampled_windows` 注明；同一份数据总是抽到相同窗口，实验间可直接对比。
  - **紧凑格式**：`diurnal_profile` 每行为 `[nrmse_pct, bias_pct]`；`compare` 是一张表，每行为 `[当前值, 与父实验之差, 与 exp_0 之差]`，某一方缺失时填 `"n/a"`。
  - **父实验**：直接父节点常是没跑过 L2 的中间补丁，回调会沿谱系找最近的有诊断的祖先。
  - **接入**：先建 `ToolContext`，再设 `ctx.l2_verifier = make_l2_verifier(..., on_l2_complete=make_l2_diagnosis_callback(ctx))`。`exp_0` 的诊断由 `build_diagnosis` 生成后存入 `BaselineCache`，指纹的 `extra_code_dirs` 应包含 `solarevo/diagnose`，否则改了诊断代码仍会命中旧缓存。
  - **训练动态**：回调自动读取 `run_dir` 下最后一个 checkpoint 的 `trainer_state.json`。冻结流水线默认每 50 步记一次 loss，且 L2 代理关闭了 eval，因此默认只有 `train_loss_final`，训练不足 50 步时整块省略；可用 `L2ProxyConfig.overrides={"train": {"logging_steps": ...}}` 调密。
  - **依赖**：诊断核需要 numpy / pandas（读 parquet 需 pyarrow）；工具层与运行时不导入它，无这些依赖也能运行。

### 3.5 `solarevo/runtime/`（[已完成] 单 Agent + Trial 级 State Folding）
- **核心机制**（借鉴 FoldGRPO `arXiv:2510.11967`、ReSum-GRPO `arXiv:2509.13313`、AIDE `arXiv:2502.13138`）：
  1. **常驻干净上下文**：`~400 Token System Prompt` + 初始 `exp_0` 机理 JSON + `Lineage Table`（每轮 Trial 仅占 1 行：`exp_id | parent | action_type | hypothesis_brief | L1 | delta_gain | tag`）。
  2. **Trial 临时分支（Ephemeral Debug Sub-loop）**：单轮内模型输出思考链 + 单个 OpenAI `tool_call`。若 L1 报错，原地最多自修 `max_l1_retries` 次（即第 `max_l1_retries + 1` 次 L1 失败时折叠）。只计失败次数，**修复补丁不会重置该计数**（由 `SolarEvoEnv` 维护，与工具内按实验节点计的 `l1_retries_used` 相互独立）。
  3. **触发 State Folding**：当本轮拿到 L2 结果、触发 `rollback` 或 L1 耗尽时，将本轮交互打包为一个独立分段 `segment_k` 写入 `trace.jsonl`（每条消息带精确 `loss_mask: 1 | 0`），更新 1 行到 `Lineage Table`，**清空本轮几千字 Traceback** 后开启 `segment_(k+1)`！L1 耗尽时工作区自动还原到本 Trial 内最近一个通过 L1 的版本（没有则回到起点），并在下一分段的提示中用一行说明还原位置与最后的错误。
     **Trial 预算**：每次 L2 消耗 1 次；L1 耗尽、或出现过 L1 失败后未跑 L2 就 `rollback` 的 Trial 同样消耗 1 次，防止只写坏代码的轨迹绕过 `max_trials`。
  4. **跨模型协议与 veRL GRPO 三项硬性解耦原则**（DeepSeek 老师 → Qwen 7B/8B/27B 学生）：
     - **思考链归一化**：同时兼容 DeepSeek `message.reasoning_content` 与 Qwen `<think>/<thought>` 正文标签，落盘统一存为模型无关的独立 `"reasoning"` 字段（不输出冗余 `null` 键）。
     - **模型无关结构化落盘 + SFT 导出适配**：`trace.jsonl` 不硬编码任何单一模型的 Chat Template 特殊 token；通过轻量 `sft_export.py` 调用目标学生模型自身的 `tokenizer.apply_chat_template(messages, tools=OPENAI_TOOL_SCHEMAS)` 渲染。
     - **纯 Python 环境状态机与 OpenAI HTTP 客户端解耦**：对外推理统一走无状态 OpenAI `/v1/chat/completions`（不采用 `/v1/responses`）；环境状态机（`ToolContext` + `ToolRegistry` + State Folding）不依赖 HTTP SDK，供 Phase 4 `veRL` 直接嵌入 Multi-turn Rollout Loop，全程保留精确 `token_ids` 与 `loss_mask`，杜绝重分词漂移（Retokenization Drift）。
  5. **LLM 客户端解耦**：通过标准 OpenAI-compatible SDK（`base_url` + `api_key` + `model`）调用，支持零改动切换家内 `DeepSeek V4.1` 与本地 `vLLM (Qwen3-8B)`。DeepSeek 在带 `tools` 的请求中要求回传历史 `reasoning_content`（否则 HTTP 400），新版 vLLM 字段名为 `reasoning`，由 `OpenAIChatClient(reasoning_field=...)` 配置。
  6. **两层解耦**：`SolarEvoEnv` 不依赖 HTTP / OpenAI SDK，接口为 `reset() -> messages` 与 `step(action, response_token_ids=None) -> (observations, folded_segment, done, info)`；`OpenAIRunner` 只负责调用 LLM。

**veRL 接入约定（避免重分词漂移）**：
- 同一分段内只对 `observations` 分词并追加到已采样的 token 序列之后，**不要**对 assistant 消息重新渲染。
- `folded_segment` 非空时结束当前序列；若未 `done`，以 `info["next_messages"]` 作为新序列的 prompt。
- 采样得到的 id 经 `response_token_ids` 传入后原样保存在 `folded_segment.response_token_ids`（每条 assistant 消息一项），不写入 `trace.jsonl`。
- `observations` 通常是 `role=tool`；模型未调用工具时是一条 `role=user` 的提示，连续 3 次则终止。

### 3.6 `trace.jsonl` 落盘规范（同时兼容 `veRL` 与 `pulsar/harness_optimization`）
每行一条完整 Episode JSON：
```json
{
  "trace_schema_version": "solarevo-trace/1",
  "tools_schema_version": "sha256:...",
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
      "fold_reason": "l2_result",
      "delta_gain": 0.0085
    }
  ],
  "best_exp_id": "exp_1",
  "termination_reason": "finish"
}
```

- 有实验的分段另有 `trial_kind`、`seed_scores`、`seed_mean`、`seed_std`、`confirmed_multi_seed`、`hpo_trials_used`、`hpo_best_params`；Episode 顶层另有 `delta_arch`、`delta_hpo`、`n_l2_runs`、`n_hpo_runs`、`hpo_trials_total`（口径见 [03 第 7.5 节](03_AUTORESEARCH_POLICY_SPEC.md)）。
- 值为空的键一律省略（如成功 Trial 没有 `failure_tag`；未改动代码的收尾分段没有 `exp_id`）。
- `tool_calls[].function.arguments` 保持 OpenAI 标准的 JSON 字符串；导出 SFT 时才转为对象。
- `final_reward` 由 Phase 4 奖励函数计算，运行时暂不写入。

**SFT 导出**：`python -m solarevo.runtime.sft_export runs/trace.jsonl runs/sft.jsonl`，每个分段一条样本：`messages`、`tools`、与 `messages` 对齐的 `loss_mask`、`metadata`。没有有效工具调用的轮次会被剔除（计入 `metadata.dropped_turns`），否则 Qwen3 模板会丢弃此前轮次的 `<think>`。读取时请逐行 `json.loads`；`datasets.load_dataset("json")` 会给 `arguments` 补 `null` 键。

### 3.7 `solarevo/cli.py`（统一终端入口与 `pyproject.toml`）
极薄的装配与调度入口，零业务逻辑侵入，同时支持 `python -m solarevo.cli ...` 与 `pip install -e .` 后直接调用 `solarevo ...`（在根目录补极简 `pyproject.toml` 注册 `solarevo = "solarevo.cli:main"`）。

提供 **5 个子命令**（第 5 个 `check-paper-kb` 与新增参数见 03 文档）：
1. **`solarevo run`（单 Episode 端到端运行）**：
   - 支持 `--config <episode.yaml>` + 常用 CLI 参数覆盖（`--target-repo`、`--base-model`、`--train-dir`、`--valid-dir`、`--station-id`、`--split-group`、`--model`、`--base-url`、`--api-key-env`、`--reasoning-field`、`--max-trials`、`--epochs`/`--max-steps`、`--runs-root`、`--trace-out`、`--cache-dir`、`--keep-mutable`、`--cuda-visible-devices`）。
   - 完整生命周期装配：`WorkspaceManager` 建隔离工作区 → 查 `BaselineCache`（未命中则自动预热 `exp_0` L2 + `pv_diagnose` 并写缓存）→ 注入 `l1_contract`、`l2_proxy_runner`（挂 `on_l2_complete` 自动诊断回调）与 `ToolContext` → 启动 `SolarEvoEnv` + `OpenAIChatClient` + `OpenAIRunner` + `TraceLogger` → 打印紧凑 Episode 摘要并确保异常时也能记录轨迹与安全清理工作区。
2. **`solarevo batch`（多站 / 多种子并发产轨）**：
   - 读取任务清单 YAML/JSON，支持 `--workers N` 与 `--gpus 0,1,...` 自动轮询分配 `CUDA_VISIBLE_DEVICES`；
   - 多 Episode 共享 `BaselineCache`，并发安全追加写入同一 `trace.jsonl`（使用文件锁/主进程汇聚避免 JSONL 交错损坏）；末尾打印汇总统计（完成数、失败数、L1 通过率、平均 `delta_gain`）。
3. **`solarevo check-env`（新机器 / 南网现场 3 秒自检 Dry-run）**：
   - 不跑重训练：校验 `--target-repo` 完整度与基线模型目录、在隔离沙盒内跑一次 `l1_contract` 校验、检测 PyTorch/CUDA 可用性，并可选探测 LLM `/v1/chat/completions` 连通性（支持 `--skip-llm` 离线检查），输出清晰 PASS/FAIL 清单与非零退出码。
4. **`solarevo export-sft`（SFT 导出快捷入口）**：
   - 薄封装 `solarevo.runtime.sft_export`，统一命令行体验。

**安全与工程护栏**：
- API Key 仅从环境变量读取（支持 `--api-key-env`，默认 `OPENAI_API_KEY`），**严禁**明文写入日志、`trace.jsonl` 或落盘配置；
- CLI 层与各底层模块保持松耦合，便于单测使用 fake client / fake verifier 进行端到端编排测试（无需真实 GPU 或外网 LLM）。

**实现约定**：
- `cli.py` 只解析参数和打印；配置字段见 `solarevo/episode.py::EpisodeConfig`（YAML 键与之同名，未知键报错，`api_key` 键拒绝）。优先级：命令行 > episode > manifest 的 `defaults`。命令行给 `--epochs` 时会清掉文件里的 `max_steps`，否则后者会静默生效。
- 任务清单为列表，或 `{defaults: {...}, episodes: [...]}`；启动前校验全部条目。
- 退出码：0 成功，1 有 Episode / 检查失败，2 用法或配置错误，128+n 被信号中止。stdout 每行一个 JSON，进度与错误走 stderr。
- 命令执行期间密钥从 `os.environ` 移除：L1/L2 子进程运行模型写的代码并继承环境，其报错会进轨迹。`TraceLogger` 和终端输出另做一次脱敏（8 字符以下的占位密钥不处理）。
- `batch` 使用线程（训练在子进程中），GPU 分给当前最空闲的一张，同样空闲时轮转；`TraceLogger.write` 用 `flock`，同机多进程也可共用一个文件。
- 基线训练失败发生在 Episode 开始之前，此时没有轨迹可写，只报错并清理工作区。
- `--keep-mutable` 保留的是最佳实验的代码（清理前先恢复其快照）。
