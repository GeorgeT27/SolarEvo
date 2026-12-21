# Auto-Research 策略层、双轨探索与离线文献卡片设计规范

> **状态：已实现。** 与初稿不同之处（经讨论确认）：增益按边际值计算、死区由多种子实测、归因改用“可消除误差上限”、文献库改为人工准备的卡片（不做 Crawler 与引文图）、剥离时丢弃引用了外挂的样本。

本文档定义 `SolarEvo` 上层 **Auto-Research 策略体系**、**零重训数字化靶点定位**、**双轨切换机制**以及 **离线文献卡片（供 `DeepSeek-V4.1-flash` 产出黄金轨迹，经 Experience Stripping 蒸馏微调 `Qwen 7B / 8B / 27B`）**。

> 核心原则：**硬环境提供确定性数字化状态，软策略交给 Prompt/SGPO 与 GRPO 演化**。严禁将探索/巩固切换写死成僵硬的 Python `if-else` 动作状态机；同时保证 `solarevo/tools/` 既有 5 原子工具契约与 Phase 1 全部单测 100% 向后兼容。

---

## 1. 方法论溯源与核心角色分工

### 1.1 顶会依据与融合蓝图
- **AgentX-Model**（快手，`arXiv:2606.26859` / `2609.30001`）：冻结上游数据与评测契约，**不锁死模型内部拓扑**，允许对特征、路由、骨干、连接拓扑与损失做自由代码补丁；以结构化提案 $P_t = (\text{Research Question}, \text{Initial Implementation}, \text{Modification Plan}, \text{Evaluation Design})$、四动作（`Reproduce / Follow-up / Composition / Diagnose`）与仓库级校验兜底驱动迭代。
- **EvoPrompting / AlphaEvolve / FunSearch**（NeurIPS 2023 / Nature 2024 / DeepMind 2025）：源码空间精确局部 Diff（`replace_block`）替代整文件重写 + 多级级联评估（L1→L2）。
- **MLE-STAR**（NeurIPS 2025）：定位单一高杠杆代码块集中深挖，避免同时改多处导致归因混乱与改崩。
- **ReEvo / ADAS**（NeurIPS 2024 / ICLR 2025）：维护历史架构档案，通过“高分 vs 低分”对比提炼极短反思指导下一轮修改。
- **AutoML-Agent / LLMatic**（ICML 2025 / GECCO 2024）：检索增强规划 + 质量多样性思维，防止探索过早同质化。
- **PaSa**（字节跳动 Seed，`arXiv:2501.10120`）：只沿用其 **Selector** 思路。现场模型不能联网，论文由人事先准备成卡片，因此没有 Crawler。
- **AgentEvolver**（`arXiv:2511.10395`）：**Experience Stripping（经验剥离）**——家内 `DeepSeek-V4.1-flash` 采集黄金轨迹时开启离线 PaSa 论文摘要与领域 Skill 外挂，导出给 `Qwen 7B / 8B / 27B` 做 SFT/DPO 时一键剥离外挂，强迫小模型将顶会验证有效的“物理病灶 → 架构改写”策略内化进权重，在南网断网单卡现场高速运行。

---

## 2. 模块结构

```text
solarevo/
├── autoresearch/
│   ├── regions.py            # 病灶 Symptom、病灶→区域先验、未标注补丁的区域归类
│   ├── attribution.py        # 诊断 summary → 按“可消除误差上限”排序的病灶
│   ├── roi_ledger.py         # Trial 汇总、边际增益账本、structural_conflict、噪声阈值 Noise
│   ├── noise.py              # 多种子基线 → 噪声
│   ├── reflection.py         # 同一父版本下最好 vs 最差实验的一行对比
│   ├── policy_prompts.py     # 双轨策略 system prompt（整体替换原 prompt，约 480 Token）
│   └── research_context.py   # 汇总以上内容，作为 SolarEvoEnv 的 context_provider
├── diagnose/
│   ├── sensitivity_probe.py  # 可选：推理期输入敏感度探针
│   └── _probe_worker.py      # 探针子进程
├── paper_rag/
│   ├── cards.py              # 卡片格式与读取（换格式只改这里）
│   ├── selector.py           # 按病灶挑卡片
│   └── hints.py              # 触发次数、去重、长度上限
└── runtime/external_hints.py # 外挂提示块：标记、剥离、引用检测
```

依赖方向：`env.py` 只认识一个可选回调 `context_provider(ctx, segments) -> PromptContext`，不依赖策略与文献模块；veRL 可照常使用。回调出错只丢失笔记，不中断 Episode。

---

## 3. 模型可改边界：双轨自由度（不锁死拓扑，兼容 HPO）

1. **硬契约（只锁外层）**：
   - 统一外部 I/O：`ModelClass(config)` + `forward(batch_dict, labels=None) -> ModelOutput(loss, logits)`，由 `l1_contract.py` 强制体检；
   - 超参注册约定：模型内部新增的任何超参统一从 `config` 字典带默认值读取（`cfg.get(...)`），确保改完结构/模块后可无缝复用冻结的 `NextGenPVForecast` TPE HPO。
2. **软组织（不锁内部）**：
   - **轨道 1（局部模块巩固 / Exploit）**：对应 `action_type="Follow-up"`，每次只改单个子模块、Loss 或局部超参，改动面小、归因净、L1 通过率高；
   - **轨道 2（宏观拓扑探索 / Explore）**：对应 `action_type="Composition"`，允许改写顶层 `forward` 连接拓扑（如每层交错 MoE 门控、双塔并行、多尺度融合、或跨分支有效模块合并）。

---

## 4. 数字化靶点（不消耗 Trial）

### 4.1 误差归因（`attribution.py`）
不使用 `ramp_to_clear_ratio > 2` 一类的固定阈值：多云总比晴天难，**理论最优预测的比值反而最高**（模拟中为 4.9，整体偏高 10% 的预测只有 1.9）。每个病灶改为计算“只修好它，白天 nRMSE 最多降多少”，低于 2% 不报：

| 病灶 | 可消除的误差 | 先验区域 |
| :--- | :--- | :--- |
| `mean_bias` | 两种工况的偏差平方 | `loss_head` / `norm_embed` |
| `steady_sky_level`、`ramp_amplitude` | `rescale_share_pct`：最优缩放能消掉的部分 | `covariate_fusion` / `norm_embed`；`loss_head` / `macro_topology` |
| `ramp_late`（超前也算） | `shift_share_pct`：平移回去能消掉的部分，滞后 ≥ 2 步才报 | `covariate_fusion` |
| `peak_bias` | 出力最高 10% 时段的偏差平方 | `loss_head` |
| `day_two_decay` | 第 2 天比第 1 天多出的 MSE | `covariate_fusion` / `backbone_block` |
| `daily_residual` | `acf_lag96` 的平方 | `backbone_block` / `norm_embed` |
| `worse_than_hint` | 比输入的 TSFM 预测更差的部分 | `covariate_fusion` |
| `overfitting` | 验证 loss 回升的比例（L2 代理关闭了训练中评估，目前不会出现） | `regularization_capacity` |
| `unused_input` | 大小未知，来自探针 | `covariate_fusion` |

`rescale_share_pct` 与 `shift_share_pct` 是 `pv_diagnose` summary 的新字段。上限互相重叠，不能相加。归因始终针对**当前工作区版本**。病灶→区域是文献先验，未经本项目数据验证。

### 4.2 敏感度探针（可选，`--enable-sensitivity-probe`）
默认在**同一场站、同一起报时刻**的不同日期之间打乱某个输入，再看误差上升多少。置零或任意打乱主要测到昼夜规律：对一个只用昼夜信息的模型，两者分别报出 29.5 与 18.6 个百分点的假依赖，正确值是 0。模型从未读取的列单独标为 `not_read`。`unused` 只表示“在其他输入已给定时没有用到”，不等于最佳靶点；若没有任何输入显示被使用，说明短训练还没学到东西，不报 `unused_input`。探针在计算基线时运行（checkpoint 随工作区删除），结果随基线缓存。

### 4.3 噪声与账本（`noise.py`、`roi_ledger.py`）
- **死区**：基线用 `noise_seeds`（默认 3）个种子各训练一次，死区取 √2 × 种子标准差，下限 0.002。它同时用于最佳版本选择、饱和与冲突判定。`--significance-delta` 可直接指定并省去额外训练。
- **边际增益**：`delta_gain` 相对 `exp_0`，会一直继承前面的收益；账本使用相对**最近一个有分数的祖先**的差值。
- **计数单位是 Trial**：一轮内的多次补丁和 L1 修复只算一次；改了多个区域则各计一次。未测试就回滚的不计。
- **`saturated`**：最近两次有效尝试都在死区内，或曾有显著收益而最近一次在死区内。**`failed`**：从未得分，或全部显著变差。
- **`structural_conflict`**：相对父版本，晴/云切片一升一降且都超过噪声；或某榜显著提升而另一榜下降超过 1%。
- **区域标注**：`apply_patch(target_region=...)` 可选；未传时看补丁所在的函数与类、改动行、假设和动作类型。M6 几乎全部代码在一个文件里，文件名没有区分度。

---

## 5. 双轨切换准则与增强上下文渲染

### 5.1 软策略准则（写入极薄 `policy_prompts.py`，~400–500 Token，Phase 4 剥离后仍保留给 Qwen）
1. **结构化提案与 2 选 1 排序**：在思考链中按 AgentX-Model 规范先对照诊断与 ROI 账本提出 **2 个候选方向**（含 Research Question、Modification Plan、预期改善切片），简短权衡后选 Top-1 执行。
2. **继续轨道 1（局部巩固 Exploit）**：刚拿到显著正增益（$\Delta_{\text{gain}} > \delta$）、目标切片改善且无明显副作用、当前区域未 `saturated`。
3. **切入轨道 2（宏观拓扑探索 Explore）**：当 `remaining_trials >= 2` 且出现以下任一信号：
   - 当前区域标为 `saturated`（局部榨干）；
   - `structural_conflict=True`（跷跷板锁死，单一均质结构触顶 → 考虑 MoE / 双塔等拓扑改写）；
   - 前期分支跌点回滚后，切往正交的 `unexplored` 区域。
4. **残局预算保护（Freeze Explore）**：当 `remaining_trials == 1` 时，禁止高风险宏观拓扑大改，仅对全局最高分节点做低风险局部巩固或直接 `rollback_or_finish(mode="finish")` 锁定最优解。

### 5.2 上下文渲染
- `Lineage Table` 增加 `region` 与 `slice_effect`（nRMSE 变化，单位为容量的百分点，负值为改善）；
- 对比反思只比较**建立在同一版本上**的实验，否则差异不能归因于改动；
- 最后一轮只陈述 “This is the last trial.”，如何应对写在 system prompt 中；
- `--policy base` 恢复原 prompt 与原表格，用作对照。

---

## 6. 离线文献卡片与 Experience Stripping

### 6.1 卡片（`solarevo/paper_rag/`）
论文由人事先准备，程序只读取和挑选，不联网、不建库、不调用 LLM。一个目录，每篇论文一个 `<id>.md`：

```markdown
---
title: "TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables"
arxiv: "2402.19072"                  # 可选
symptoms: [ramp_late, unused_input]  # 可选，取 4.1 表中的名字，另有 regime_conflict
regions: [covariate_fusion]          # 可选
---
## Mechanism
为什么有效（1–3 句）
## How
具体怎么改：模块、公式、初始化
## Caveats
什么情况下无效
```

- 建议每张 150–250 Token；超过 250 会在行尾截断。
- 有 `symptoms` 的卡片只按标签匹配；没有标签的按关键词（中英文）匹配，至少命中两个词。没有合适的卡片就不显示。
- `solarevo check-paper-kb <dir>` 检查格式，并列出还没有卡片覆盖的病灶。

**格式仍可调整**：只有 `cards.py::load_cards` 依赖文件格式。

### 6.2 触发
开局一次；之后在 `structural_conflict`、区域 `saturated`、失败或显著跌分时，按当前版本剩余的病灶再选。每个 Episode 最多 3 次，每次最多 2 张，不重复。上下文每轮重置，所以卡片会保留在 prompt 中直到被替换。

### 6.3 注入与剥离
- 卡片（以及以后的 Skill）放在 prompt 的 `<external_hints>` 块中，每段轨迹记录 `external_hints_meta`。
- `solarevo export-sft` 默认剥离该块，结果与从未注入时的 prompt 逐字相同；标记损坏则报错，不会悄悄漏掉。
- **引用检测**：推理、假设或代码里若提到论文标题、arXiv 编号或“论文 / the hints”等，该样本默认不导出并计数。否则学生模型会学到引用看不见的来源。假设会经谱系表进入后续 prompt，因此后续片段也会检查。`--hint-leaks keep` 保留并标记。单独出现方法名不算引用。
- 其余样本的 `reasoning`、工具调用和 `loss_mask` 原样保留。
