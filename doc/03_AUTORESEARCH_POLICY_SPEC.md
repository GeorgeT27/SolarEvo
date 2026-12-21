# Auto-Research 策略层、双轨探索与离线 PaSa 文献检索设计规范

本文档定义 `SolarEvo` 上层 **Auto-Research 策略体系**、**零重训数字化靶点定位**、**双轨切换机制**以及 **离线化 PaSa 文献矿机（供 `DeepSeek-V4.1-flash` 产出黄金轨迹，经 Experience Stripping 蒸馏微调 `Qwen 7B / 8B / 27B`）**。

> 核心原则：**硬环境提供确定性数字化状态，软策略交给 Prompt/SGPO 与 GRPO 演化**。严禁将探索/巩固切换写死成僵硬的 Python `if-else` 动作状态机；同时保证 `solarevo/tools/` 既有 5 原子工具契约与 Phase 1 全部单测 100% 向后兼容。

---

## 1. 方法论溯源与核心角色分工

### 1.1 顶会依据与融合蓝图
- **AgentX-Model**（快手，`arXiv:2606.26859` / `2609.30001`）：冻结上游数据与评测契约，**不锁死模型内部拓扑**，允许对特征、路由、骨干、连接拓扑与损失做自由代码补丁；以结构化提案 $P_t = (\text{Research Question}, \text{Initial Implementation}, \text{Modification Plan}, \text{Evaluation Design})$、四动作（`Reproduce / Follow-up / Composition / Diagnose`）与仓库级校验兜底驱动迭代。
- **EvoPrompting / AlphaEvolve / FunSearch**（NeurIPS 2023 / Nature 2024 / DeepMind 2025）：源码空间精确局部 Diff（`replace_block`）替代整文件重写 + 多级级联评估（L1→L2）。
- **MLE-STAR**（NeurIPS 2025）：定位单一高杠杆代码块集中深挖，避免同时改多处导致归因混乱与改崩。
- **ReEvo / ADAS**（NeurIPS 2024 / ICLR 2025）：维护历史架构档案，通过“高分 vs 低分”对比提炼极短反思指导下一轮修改。
- **AutoML-Agent / LLMatic**（ICML 2025 / GECCO 2024）：检索增强规划 + 质量多样性思维，防止探索过早同质化。
- **PaSa**（字节跳动 Seed，`arXiv:2501.10120`）：**Crawler（主动检索 + 引文扩展）+ Selector（精读筛选）** 文献挖掘机制，改造为**纯离线本地论文库**版本。
- **AgentEvolver**（`arXiv:2511.10395`）：**Experience Stripping（经验剥离）**——家内 `DeepSeek-V4.1-flash` 采集黄金轨迹时开启离线 PaSa 论文摘要与领域 Skill 外挂，导出给 `Qwen 7B / 8B / 27B` 做 SFT/DPO 时一键剥离外挂，强迫小模型将顶会验证有效的“物理病灶 → 架构改写”策略内化进权重，在南网断网单卡现场高速运行。

---

## 2. 推荐模块化目录结构

```text
SolarEvo/
├── solarevo/
│   ├── autoresearch/                # [新增] Auto-Research 数字化靶点、ROI 账本、反思与策略模板
│   │   ├── __init__.py
│   │   ├── regions.py               # 标准化修改区域枚举与文件/假设自动归类
│   │   ├── attribution.py           # 物理误差份额归因 (pv_diagnose → 数字化症状信号与推荐靶点)
│   │   ├── roi_ledger.py            # Target ROI Ledger (边际收益账本、防榨干 saturated 判定、跷跷板冲突检测)
│   │   ├── reflection.py            # ReEvo/ADAS 风格高分 vs 低分极简对比反思生成器
│   │   └── policy_prompts.py        # 极薄核心策略 Prompt + 双轨切换准则 + 2-选-1 提案思维引导
│   ├── diagnose/
│   │   ├── pv_diagnose.py           # [已有] 两层渐进式光伏机理核
│   │   └── sensitivity_probe.py     # [新增] 可选：零重训推理期特征/分支敏感度探针 (~5s 前向推理)
│   ├── paper_rag/                   # [新增] 离线本地 PaSa 文献矿机（零外网依赖）
│   │   ├── __init__.py
│   │   ├── schema.py                # PaperRecord / MethodDigest / PaperHint 数据结构
│   │   ├── corpus_builder.py        # 预下载论文 (PDF/Markdown/JSON + 引文关系) → 本地 SQLite/JSON 知识库
│   │   ├── index.py                 # 轻量纯 Python BM25 全文检索 + 本地引文邻接图 Expand
│   │   ├── offline_pasa.py          # 离线 Crawler (多跳检索+引文扩展) + Selector (精读筛选与 Method Digest 提炼)
│   │   └── hints_bridge.py          # 将诊断症状映射为检索查询；支持开局触发 + 冲突/回滚动态触发
│   ├── runtime/                     # [轻量扩展] 兼容透传数字化状态、external_hints 与 Experience Stripping
│   │   ├── prompts.py               # 渲染增强 Lineage Table (含 region & slice_effect) + ROI Ledger + external_hints
│   │   ├── env.py                   # 维护 ROI Ledger / 冲突检测 / 可选 paper_hints 动态触发 / trace 元数据记录
│   │   └── sft_export.py            # 新增 strip_external_hints / strip_skill 开关实现 Experience Stripping
│   └── tools/                       # [向后兼容微调] ExperimentNode 可选 target_region / slice_effect 字段
└── tests/
    ├── test_autoresearch.py         # [新增] 归因、ROI 账本饱和/冲突、对比反思、双轨提示渲染单测
    ├── test_sensitivity_probe.py    # [新增] 推理期置零/打乱探针单测 (合成轻量 PyTorch 模型)
    └── test_paper_rag.py            # [新增] 离线建库、BM25 + 引文图多跳、离线 PaSa Crawler/Selector、Experience Stripping 单测
```

---

## 3. 模型可改边界：双轨自由度（不锁死拓扑，兼容 HPO）

1. **硬契约（只锁外层）**：
   - 统一外部 I/O：`ModelClass(config)` + `forward(batch_dict, labels=None) -> ModelOutput(loss, logits)`，由 `l1_contract.py` 强制体检；
   - 超参注册约定：模型内部新增的任何超参统一从 `config` 字典带默认值读取（`cfg.get(...)`），确保改完结构/模块后可无缝复用冻结的 `NextGenPVForecast` TPE HPO。
2. **软组织（不锁内部）**：
   - **轨道 1（局部模块巩固 / Exploit）**：对应 `action_type="Follow-up"`，每次只改单个子模块、Loss 或局部超参，改动面小、归因净、L1 通过率高；
   - **轨道 2（宏观拓扑探索 / Explore）**：对应 `action_type="Composition"`，允许改写顶层 `forward` 连接拓扑（如每层交错 MoE 门控、双塔并行、多尺度融合、或跨分支有效模块合并）。

---

## 4. 零重训成本的数字化靶点定位与防榨干机制（0 Trial 预算消耗）

针对 $K=5$ 轮有限预算，用以下 **3 组秒级数字化信号** 替代昂贵的重训式外循环消融：

### 4.1 物理误差份额归因（`<1s`，`solarevo/autoresearch/attribution.py`）
直接读取 `pv_diagnose.py` 的 Layer 1 `summary`（与可选 `compare`），输出确定性、结构化的**靶点优先级提示**（纯规则数字化信号，不强制动作）：
- `training_dynamics.overfit_gap` 显著 → 指向 `regularization_capacity`（正则/容量/早停）；
- `ramp_lag_steps >= 2` 或 `d2_to_ultra_ratio` 偏高 → 指向 `covariate_fusion`（未来 NWP 协变量交叉注意力/门控）；
- `ramp_to_clear_ratio > 2.0` → 指向 `macro_topology`（异质工况分治，如晴/多云双专家 MoE 或双塔路由）；
- `high_power_peak_bias_pct` 绝对值偏高或 `top_5pct_mse_share` 高 → 指向 `loss_head`（非对称削峰 Loss / Huber 重尾 Loss / 物理越界软约束）；
- `acf_lag96` 高或残差周期残留明显 → 指向 `backbone_block` / `norm_embed`（日周期编码、非平稳归一化 RevIN/Dish-TS）。

### 4.2 零训练推理期敏感度探针（可选，`~5s`，`solarevo/diagnose/sensitivity_probe.py`）
- **机制**：复用已训练 checkpoint，在验证集子集（如最多 $N$ 个窗口，可配）上分别对关键输入通道/特征组（如 `general_ghi_predict`、`general_temp_predict`、`tsfm_cov_predict`、`observe_power`）执行 **置零（zeroing）或批次内打乱（permutation）** 前向推理，计算 4 榜或归一化 NRMSE 掉点幅度 $\Delta_{\text{drop}}$。
- **价值**：若置零 `general_ghi_predict` 后几乎不掉点（$\Delta_{\text{drop}} \approx 0$），直接量化证实“未来辐照度协变量未被模型有效利用”，将其推为最高性价比靶点；完全可选、默认超时/样本数受控，不阻塞无 checkpoint 的离线单测。

### 4.3 模块边际收益账本（`Target ROI Ledger`，`~60 Token` 随 `Lineage Table` 常驻）
在 `solarevo/autoresearch/roi_ledger.py` 中按标准化修改区域（`norm_embed`、`backbone_block`、`covariate_fusion`、`loss_head`、`macro_topology`、`regularization_capacity`）自动汇总谱系：
- 每区域记录：`attempts`、`best_gain`、`last_gain`、`status ∈ {unexplored, active, saturated, failed}`；
- **已榨干判据（`saturated`）**：同一区域最近 1–2 次有效尝试的边际增益均落入显著性死区（`last_gain < significance_delta`），自动标为 `saturated`；
- **跷跷板锁死检测（`structural_conflict`）**：当 `compare` 诊断显示核心切片此消彼长（例如 `cloudy_ramp` 改善超过阈值但 `clear_stable` 同步恶化，或触发 L2 单榜防退化护栏）时，显式产出 `structural_conflict=True` 与冲突切片摘要；
- **修改区域标注**：`apply_patch` 可选接受 `target_region`（不破坏原有必填字段）；若模型未传，由 `regions.py` 根据 `file_path`、`action_type`、`hypothesis` 关键词做确定性兜底归类。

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

### 5.2 增强 `Lineage Table` 与高分/低分极简反思
- `Lineage Table` 保留紧凑单行格式，增加 `region` 与极短 `slice_effect`（如 `ramp:-1.4%, clear:+0.1%`）；
- 当已存在成功与失败（或高分与低分）实验时，`reflection.py` 生成 $\le 2$ 行的确定性对比摘要（高分节点改动区域/收益 vs 失败节点原因/教训），配合 `Target ROI Ledger`（~60 Token）常驻每轮折叠后的 user prompt。

---

## 6. 离线 PaSa 文献矿机（`solarevo/paper_rag/`）与 Experience Stripping

### 6.1 离线建库与双组件流水线（适配断网环境）
- **`corpus_builder.py`**：支持导入提前下载好的本地论文目录（Markdown / 纯文本 / JSON 元数据 / 可选 PDF 解析），切分 `title / abstract / method / experiments / references` 并写入本地 SQLite（或 JSONL+索引文件），同时构建**本地引文邻接图（citation graph）**。
- **`index.py`**：纯 Python 实现轻量 **BM25 全文/分节检索** + 引文图一跳/多跳邻居扩展 `expand_citations(paper_ids)`（零外部向量库服务依赖，毫秒级响应，南网离线环境零障碍）。
- **`offline_pasa.py`（离线 Crawler + Selector）**：
  - **Crawler**：接收由当前物理病灶生成的检索意图（如 `"photovoltaic ramp lag future NWP covariate cross attention"`），在本地索引上执行多轮 `Search(query)` + `Expand(paper_id)` 收集候选论文集合（支持纯算法模式与 LLM-assisted 改写查询模式）；
  - **Selector**：过滤掉与当前病灶无关的论文，对 Top-K（默认 `K=2`）高相关论文的方法核心提炼为极简 **`MethodDigest`**（每篇 `~150–250 Token`：论文名、核心机理、适用病灶、可借鉴模块/公式要点、建议切入区域），绝不把整篇 10 页论文塞进 Agent 上下文。

### 6.2 触发时机与 Experience Stripping 闭环
- **触发时机（`hints_bridge.py`，零 Trial 预算消耗）**：
  1. **Episode 开局**：基于 `exp_0` 初始诊断症状触发一次，生成本 Episode 的候选 `paper_hints`；
  2. **动态二次触发（可选）**：当某轮触发 `structural_conflict`、区域 `saturated`、或跌点 `rollback` 准备切入新正交方向时，按**最新残留病灶**再触发一次检索更新 `paper_hints`（受最大触发次数限制防开销膨胀）。
- **注入与隔离**：
  - `paper_hints`（以及 Phase 3 的 SGPO Skill 卡片）通过独立的 `external_hints` 通道注入到 `prompts.py` 的明确隔离区块（带结构化标记），并在 `trace.jsonl` 的 Episode/Segment 元数据中独立记录 `external_hints_meta`（用于溯源与 SGPO 分析），**绝不修改 5 个原子工具集**。
- **Experience Stripping（`sft_export.py`）**：
  - `solarevo/runtime/sft_export.py` 新增 `--strip-external-hints`（默认开启，可配置关闭）选项：导出给 `Qwen 7B / 8B / 27B` 做 SFT/DPO 时，自动从每段 `user` prompt 中剥离 `external_hints`（含离线 PaSa 论文摘要与外挂长 Skill），保留干净的 `诊断 + Lineage Table + Target ROI Ledger` 与 `DeepSeek-V4.1-flash` 内化后的高质量 `<thought>` + 代码补丁！
  - 这样南网单卡现场部署 `Qwen 7B/8B` 时可零外挂、零检索延迟高速运行；若未来部署 27B 且算力宽裕，亦可通过 CLI 参数 `--paper-kb <path>` 随时开启离线 PaSa 增强。
