# Auto-Research 策略层、双轨探索与离线文献卡片设计规范

> **状态**：Section 1–6 已实现（含 v2 离线 PaSa 检索与 `paper_outcomes.jsonl` 战绩账本）；**Section 7（按需轻量 HPO + 两阶段多种子验真 + 奖励遥测字段）已实现，口径见 7.5**。与初稿相比的关键校准：增益按边际值计算、死区由多种子实测、归因采用“可消除误差上限”、离线 PaSa 采用“有网造库 + 断网本地 2 跳引文图”解耦架构、剥离时丢弃引用外挂的样本。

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

## 6. 离线 PaSa 文献矿机（`solarevo/paper_rag/`）与 Experience Stripping

> **设计升级（v2 · 离线 PaSa 架构）**：改编自字节跳动 Seed **PaSa**（`arXiv:2501.10120`，Crawler + Selector），彻底解决“不能联网”前提下 300–500 篇论文的高连通召回与可执行落地问题；同时 100% 向后兼容既有的静态 `.md` 卡片目录模式。

### 6.1 两阶段解耦：有网一次性造库 → 断网零依赖运行
- **阶段 A（有网机一次性造库，打包 `pv_paper_kb/` 目录，约 60–100 MB）**：
  - 统一标准 Schema（不写旧仓库专有适配器），将 30–50 篇精选种子论文（覆盖时序主干/多尺度、NWP 外生协变量、非平稳归一化、MoE/工况路由、频域滤波、光伏爬坡与相位/非对称损失）通过 **1–2 跳引文滚雪球** 扩展为 **300–500 篇高连通核心论文**，优先解析 arXiv LaTeX / ar5iv HTML 保证公式与章节结构不乱码；
  - **金字塔分层存储（统一 Schema）**：每篇论文统一存元数据、分章节正文（`abstract / method / experiments`）、正/反向引文边（`cites` / `cited_by`），并原生支持可选字段 **`code_snippets`**（为重点论文附带精简核心 PyTorch `nn.Module` 片段，不存整仓冗余数据/权重）。
  - 自包含目录产物：
    - `papers.sqlite`：论文主表 + SQLite FTS5 BM25 索引 + `citation_edges`（正/反向引文图）+ 可选预提炼摘要表；
    - `embeddings.npy` + `embedding_ids.json`（可选）：本地轻量 Embedding 模型（如 `bge-small-en-v1.5`）预编码的稠密向量矩阵（~1 MB，纯 NumPy 点积 `<1ms`，无需 Milvus/Chroma 等外部服务；缺失或未装模型时自动无缝降级为纯 BM25）；
    - `paper_outcomes.jsonl`（运行期累积）：记录每篇论文在真实 L2 上带来的 `delta_gain` 与已验真的干净补丁片段（`Paper-to-Gain` 实测战绩账本，实现知识库自增长）。

### 6.2 断网运行期核心引擎（核心召回 + Crawler + Selector，先期核心实现重点）
1. **跨词鸿沟翻译（`Symptom → Academic Query` + 失败排重）**：
   - 将 `pv_diagnose` 暴露的物理病灶（`Symptom`）映射为标准学术查询词簇（规则底表零开销，且预留可选 LLM 结合当前代码/历史失败 `Lineage Table` 动态改写 2–3 条差异化 query 的钩子）；
   - 显式传入已展示/已失败的 `exclude_paper_ids`，逼迫多轮探索切向正交新方法。
2. **Offline Crawler（2 跳本地探索）**：
   - **Hop 1（混合初筛）**：基于 **SQLite FTS5 BM25 + 可选本地 `.npy` 稠密向量（RRF 融合）** 召回 Top-15 候选；
   - **Hop 2（引文图 + 语义近邻双扩展 `Expand`）**：沿本地 `cites` / `cited_by` 顺藤摸瓜挖掘演进/改进论文（例如由 `PatchTST` 顺 `cited_by` 捞出 `TimeXer`），对引文稀疏节点自动用向量余弦近邻兜底补全，彻底解决离线小库引文断链；
   - 结合 `paper_outcomes.jsonl` 历史实测战绩给予适度先验加权/降权。
3. **Offline Selector（精读筛选 + 生成可执行 `MethodDigest`）**：
   - 从候选池筛选出最契合当前病灶且未尝试过的 Top-K（默认 `K=2`）论文，仅读取其 `method` 章节（及可选 `code_snippets`），提炼为极简 **`MethodDigest`**（每篇 `~200–250 Token`：核心机理、张量维度与模块逻辑、如何接入外层契约及暴露超参给 HPO、防 L1 踩坑提醒）；
   - 支持**双模 Selector**：① 纯离线抽取式兜底（零 LLM 调用，单测与纯本地环境即可完整运行）；② 可选接入家内 `DeepSeek-V4.1-flash` 精读提炼器，产轨质量更高。
4. **无缝接入 `ResearchContext` 与兼容旧卡片模式**：
   - `PaSaHints` 实现与现有 `PaperHints` 相同的 `reset()` + `request(trigger, symptoms, ...)` 接口，自动识别 `--paper-kb <dir>` 是静态 `.md` 卡片目录还是离线 PaSa 目录（含 `papers.sqlite`），零侵入接入 `episode.py`、`cli.py` 与 `ExternalHints`；
   - 预留有网机专用一次性滚雪球采集脚本 `solarevo/paper_rag/harvest.py` 接口（支持从 `seed_papers.yaml` 拉 OpenAlex / arXiv，或从本地预下载 Markdown/JSON 文件夹直接入库）。

### 6.3 触发、注入与 Experience Stripping
- **触发时机**：开局基于 `exp_0` 触发一次；之后在 `structural_conflict`、区域 `saturated`、失败或显著跌分时，按当前版本剩余病灶 + 排重列表再检索（每 Episode 最多 3 次，每次最多 2 篇，不重复，0 Trial 预算消耗）。
- **注入与剥离**：
  - 论文 `MethodDigest`（以及 Phase 3 SGPO Skill）统一放在 prompt 的 `<external_hints>` 隔离块中，每段轨迹独立记录 `external_hints_meta`（含命中论文 ID、来源跳数与检索分数）；
  - `solarevo export-sft` 默认剥离 `<external_hints>` 块并启用引用泄漏检测（`--hint-leaks`），确保 `Qwen 7B / 8B / 27B` 吃进的是 `DeepSeek-V4.1-flash` 内化后的高质量 `reasoning`、工具调用与对齐的 `loss_mask`，迁至南网单卡断网环境零外挂高速运转。
  - **实测战绩回写**：Episode 结束或每次 L2 结算后，可选将对应论文的 `delta_gain` 与胜出补丁摘要原子追加写入 `paper_outcomes.jsonl`，反哺后续 Selector 排序与 Phase 3 SGPO。

---

## 7. 按需轻量 HPO、两阶段多种子验真与防“偷懒调参”遥测（已实现 · Stage 1 增量）

### 7.1 设计动机与边界原则
1. **为什么不能每轮跑 HPO，也不能全局锁死 1 次**：
   - `NextGenPVForecast` 冻结管线自带 TPE HPO，但每轮都跑全量 HPO 会令单 Episode 耗时膨胀数倍；
   - 反过来，如果硬性规定“整条 Episode 全局最多调用 1 次 HPO”或“禁止对基线 `exp_0` 调参”，一旦智能体前期调优后回溯并发现了真正有效的强架构分支，就会丧失对其调参释放潜力的机会。
2. **核心解法：节点级防刷（Per-Node Unlock）+ 窄空间轻量 TPE + 多种子分级验真 + 软硬协同奖励**。

### 7.2 两阶段多种子验真（1-Seed 快筛 → 3-Seed 确认）
常规改模探索不跑全量 HPO，但必须用多种子拦截“单种子撞大运”：
- **阶段 1（1-Seed 快筛）**：每次 L2 默认只跑 1 个固定种子（如 `seed=42`），以最低算力淘汰无效或跌点改动；
- **阶段 2（自动 3-Seed 确认）**：仅当候选实验在单种子快筛中同时满足：
  1. 相对当前最优（或基线）取得显著正增益（$\Delta_{\text{gain}} > \delta$）；
  2. 未触发单榜防退化护栏；
  `l2_proxy_runner` 自动追加运行 2 个固定确认种子（例如 `seed=43, 44`，与基线 `noise_seeds=3` 同口径），输出 `seed_scores`、`seed_mean`、`seed_std` 与 `confirmed_multi_seed=True`；
- **权威判定**：节点最终得分与 `best_exp_id` 晋升以 3 种子均值为准。若确认后均值跌回显著性死区 $\delta$ 内或触发退化护栏，则不更新全局最优，并在 `Lineage Table` 中显式标注 `unconfirmed_noise`。

### 7.3 按需轻量 HPO 动作与节点级解锁（不膨胀工具集）
- **工具复用（保持 5 原子工具数不变）**：扩展 `verify_and_run` 的 `mode` 支持可选的 `l2_hpo`（或受控配置字段 `hpo_space`），复用既有沙盒隔离、白名单与完整性校验，零破坏现有工具契约；
- **有界窄搜索空间**：单次 `l2_hpo` 严控算力边界——最多只允许搜索 `<= 3` 个超参（从当前模型 `config` 字典或新模块暴露的默认值中选择，如学习率、权重衰减、MoE 门控温度/损失系数），采样预算 `n_trials = 4~6`（通过 YAML 配置标定），直接调用冻结的 `NextGenPVForecast` TPE HPO，并将胜出超参写回当前节点的配置快照；
- **节点级解锁（Per-Node Anti-Spam，替代全局 1 次死锁）**：
  - `Target ROI Ledger` 按实验节点 `exp_k` 维护 `hpo_done` 标记；
  - 同一架构节点做过一次轻量 HPO 后自动标记 `hpo_done`，防止模型在同一节点上反复空刷调参；
  - 一旦通过 `apply_patch` 创建新架构节点（或回溯到其他尚未调优的强分支），新节点自动解锁按需 HPO；
- **软策略引导（写入 `policy_prompts.py`）**：
  - 优先对“已通过机理/结构改写并取得显著正增益”的强分支按需使用 `l2_hpo` 进一步释放潜力；
  - 在尚未进行机理改写前，仅当诊断明确指向训练/优化超参瓶颈（如过拟合间隙大、明显欠收敛）时才审慎调参；禁止连续多轮仅做调参而回避机理探索。

### 7.4 防“偷懒调参”奖励遥测（Stage 1 预埋字段，Phase 4 直接消费）
为了防止 Phase 4 GRPO 中小模型走捷径（因调参低风险、易出正收益而沦为“无脑调参机”），Stage 1 运行期须在 `trace.jsonl` 与 Episode 汇总中如实记录以下确定性遥测字段（完整复合奖励公式见 [02_PHASE2_TO_4_ROADMAP.md](02_PHASE2_TO_4_ROADMAP.md#L41-L65)）：
- `trial_kind`：`arch`（机理/结构补丁）或 `hpo`（纯轻量超参搜索）；
- `delta_arch`：全轨迹中机理/结构改写节点贡献的有效最佳净增益（以多种子确认值为准）；
- `delta_hpo`：全轨迹中轻量 HPO 在最佳机理节点之上贡献的额外净增益；
- `n_l2_runs`、`n_hpo_runs`、`hpo_trials_total`：L2 与 HPO 的真实调用次数与试验总数（用于计算凸递增成本）；
- `seed_scores`、`seed_mean`、`seed_std`、`confirmed_multi_seed`：两阶段多种子验真原始记录。

### 7.5 实现口径（与代码一致）
代码位置：`verifiers/l2_proxy_runner.py::L2Evaluator`（唯一评分入口与多种子确认）、`verifiers/hpo_space.py`（搜索空间校验、YAML 局部改写）、`verifiers/l2_hpo_runner.py`（采样与搜索）、`tools/telemetry.py`（Episode 汇总）。

**多种子确认**
- 门槛是“当前最优的 `delta_gain` + δ”；还没有有效最优时即为 δ。确认后的均值仍须超过同一门槛且不触发护栏，才算 `confirmed_multi_seed: true`。
- 开启确认（`confirm_seeds > 1`）后，只有已确认的节点才能成为 `best_exp_id`。未触发确认的单种子节点也记 `false`，以 `seed_scores` 的条数区分。`confirm_seeds: 1` 时不输出该字段，行为与之前相同。
- 确认时，若基线用同样的种子跑过（`noise_seeds`），就与基线的同种子均值比较，否则与单种子基线比较。因此 `noise_seeds` 应不小于 `confirm_seeds`；直接指定 `significance_delta` 时基线只跑一个种子。
- `seed_scores` / `seed_mean` / `seed_std` 的单位都是相对基线的 `delta_gain`；`l2_metrics` 是 4 榜均值，诊断的其余部分来自第一个种子的预测。
- 谱系标签：`UNCONFIRMED_NOISE`（补种子后不成立）、`BOARD_REGRESSION`（有增益但某榜退化）。确认种子训练失败按未确认处理。模型仍可主动提交任意节点。

**`l2_hpo`**
- 每次试验把候选值写进 `exp_<base>/config/configs.yaml`，再走与 `mode='l2'` 相同的 `L2Evaluator`。这里没有直接调用上游 `run_search`，因为它优化 ODS 两榜并按检查点选优，与 L2 的口径不同。
- 可搜索 `train.lr / weight_decay / grad_clip / pct_start`，以及 `model.<name>`（须是模型代码里出现过的名字）。训练长度、种子、数据与评测字段都不可搜索。涉及 `model.*` 时，每个候选先过 L1。
- 节点须先有 L2 分数（`exp_0` 除外），否则无法区分结构增益与调参增益。所有拒绝都发生在扣预算之前。
- 搜索结果总是新节点，没有提升时也一样；全部试验失败时，新节点的代码与父节点相同。
- `hpo_timeout_s` 限制整次搜索，不含胜者的确认训练；后者各自受 `l2_timeout_s` 限制。
- 安装 `optuna`（`pip install -e .[hpo]`）时用 TPE，否则用确定性的均匀取点；组合数很少的离散空间直接遍历。

**奖励遥测**
- `delta_arch` 与 `delta_hpo` 沿“`exp_0` → 最佳有效节点”的路径，按 `trial_kind` 累加各节点相对最近有分祖先的边际增益，两者之和等于该节点的 `delta_gain`。这样，建立在已调参版本上的结构改动不会冒领调参收益。没有有效增益时两者均为 0。
- 最佳有效节点取自整条轨迹，不一定是模型提交的 `best_exp_id`。
- `n_l2_runs` / `n_hpo_runs` 是调用次数（含失败，不含被拒绝的调用）；确认训练不另计，可由 `seed_scores` 得出。`hpo_trials_total` 是实际尝试的候选数。
- HPO 节点不计入区域账本，也不计入论文战绩。
