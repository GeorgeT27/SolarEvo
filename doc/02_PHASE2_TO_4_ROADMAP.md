# Phase 2–4 演进路线图与算法规范（Benchmark · SGPO · GRPO）

本文档定义 Phase 1 跑通后的后续三阶段设计，确保 Phase 1 代码与数据结构天然兼容后续评测、外层自进化与内层小模型强化学习。

---

## 1. Phase 2：PV-AutoRes-Bench 物理 OOD 隔离基准

参考 `ABC` (`arXiv:2507.02825`)、`RewardHackingAgents` (`arXiv:2603.11337`)、`ForecastBench` (`arXiv:2409.19839`) 与 `Who&When` (`arXiv:2505.00212`)：

- **三层场站物理隔离**（依托 `eval_unified.py` 一 parquet 一站）：
  1. `held_in`（~60% 电站）：Phase 1 产轨、Phase 3 SGPO 诊断、Phase 4 训练。
  2. `dev`（~20% 电站）：Phase 3 SGPO 候选版本门控准入、Phase 4 GRPO 早停验收。
  3. `ood_test`（~20% 未见电站 + 极端多云突变季）：全程物理密封，仅用于最终验收。
- **核心指标**：`Code Pass@1`（L1 一次通过率）、`VIR`（4 榜综合提升超显著性死区 $\delta$ 占比）、`Trial Efficiency (AUC @ K=5)`、多随机种子稳定性、推理 Token 成本与耗时。

---

## 2. Phase 3：外层非参数自进化（SGPO）

参考快手 `AgentX` (`arXiv:2606.26859`)、`TextGrad` (`arXiv:2406.07496`) 与 `AgentEvolver` (`arXiv:2511.10395`)：

- **复用现有引擎**：直接将 `SolarEvo` 产出的 `trace.jsonl` 喂给组内 `pulsar/harness_optimization`（原生支持外部 JSONL `TraceSource`、held-in 诊断、两阶段候选生成、`CandidateGate` 与 `held-out` 配对评估）+ 承接前期已申请的 SGPO 技术秘密。
- **三项关键增量**：
  1. **Anti-Bloat 长度门控**：演化后的 Skill/光伏经验库硬上限 $\le 1500$ Token，超限必须合并剪枝。
  2. **光伏“机理 → MoE/模块”经验卡片**：沉淀验证有效的改模范式，拉升 DeepSeek 产轨胜率。
  3. **Experience Stripping（经验剥离）**：采集时给 DeepSeek 挂完整演化 Skill，导出给 Phase 4 训练 `Qwen3-8B` 时**剥离外挂长 Skill**，仅留 `~400 Token` 极薄 Prompt，强迫小模型内化策略。

---

## 3. Phase 4：小模型后训练（Qwen3-8B + veRL）

锁定单一轻量标杆模型 **`Qwen3-8B`**，采用两阶段混合配方：

### 3.1 Stage 1：离线冷启动（LoRA SFT + Offline DPO）
- **数据配比**：
  - 主菜：`SolarEvo` 新采的剥离经验黄金轨迹（带 `<thought>` 推理链 + 失败→回溯→修正多轮链）；
  - 配菜：清洗后的旧时序诊断数据（必须启用 `loss_policy` 屏蔽报错前错误轮次、剥离冗余 `null` 键、剔除死链图像块）+ 30%–50% 公共 PyTorch 编程/推理数据防灾难性遗忘。
- **目标**：先将 `Qwen3-8B` 的 M6 契约 `Code Pass@1` 拉升至 70%+，打通在线 RL 前提。

### 3.2 Stage 2：限预算在线强化（Fold/ReSum-GRPO + DAPO）
- **训练框架**：`veRL`（开启 Async Rollout + 独立 `SolarEvo` 沙盒 Worker 池）。
- **核心机制**：
  - 并发采样 $G=8$ 条轨迹（限 $K=5$ 轮 Trial，温度 `T=1.0`，KL 系数 $\beta \in [0.01, 0.04]$）；
  - **DAPO**：Dynamic Sampling 跳过全 0/零方差组，非对称裁剪 $\varepsilon_{\text{low}}=0.20, \varepsilon_{\text{high}}=0.28$；
  - **ReSum-GRPO 分段优势广播**：将整条轨迹组内相对优势 $\hat{A}_i$ 广播至各折叠 Trial 分段，观测 token 严格 `loss_mask=0`；
  - **复合可验证奖励（含防“偷懒调参”的机理—调参解耦与凸成本项）**：
    $$R(\tau) = \mathbb{I}_{\text{exec}}(\tau) \cdot \big(w_1 R_{\text{gain}}(\tau) + w_2 R_{\text{align}}(\tau) - w_3 R_{\text{cost}}(\tau)\big) - \lambda_{\text{fail}}\big(1 - \mathbb{I}_{\text{exec}}(\tau)\big)$$
    1. **机理—调参解耦增益 $R_{\text{gain}}(\tau)$**：以两阶段多种子（3-Seed）确认后的 4 榜加权相对增益区分“机理/架构改写净增益 $\Delta_{\text{arch}}$”与“按需轻量 HPO 额外增益 $\Delta_{\text{hpo}}$”，通过分段折扣系数 $\gamma(\Delta_{\text{arch}})$ 鼓励“先靠机理提上限、再靠 HPO 榨精度”，抑制不改架构只靠调参刷分：
       $$R_{\text{gain}}(\tau) = \operatorname{clip}\!\left(\frac{\Delta_{\text{arch}}}{\delta}, -1, R_{\max}\right) + \gamma(\Delta_{\text{arch}}) \cdot \operatorname{clip}\!\left(\frac{\Delta_{\text{hpo}}}{\delta}, 0, R_{\text{hpo\_cap}}\right)$$
       其中：
       $$\gamma(\Delta_{\text{arch}}) = \begin{cases} \gamma_{\text{high}} \approx 0.65, & \Delta_{\text{arch}} > \delta \quad \text{（机理已获显著提升，HPO 作为有效精修给予较高折扣回报）} \\ \gamma_{\text{low}} \approx 0.20, & \Delta_{\text{arch}} \le \delta \quad \text{（无机理突破而纯靠调参，大幅压低边际回报）} \end{cases}$$
    2. **凸递增重复 HPO 成本 $R_{\text{cost}}(\tau)$**：对重复调用 HPO 施加指数递增惩罚（$\rho \approx 1.5 > 1$），既不写死全局只能调 1 次（保留回溯后为强新分支调优的自由度），又让无脑刷调参在期望收益上严格劣于机理创新：
       $$R_{\text{cost}}(\tau) = c_{\text{L2}} \cdot N_{\text{L2}} + c_{\text{hpo}} \cdot \sum_{j=1}^{N_{\text{HPO}}} \rho^{j-1} + c_{\text{param}} \cdot \max\!\left(0, \frac{N_{\text{param}}}{N_{\text{base}}} - 1\right)$$
       其中 $N_{\text{L2}}, N_{\text{HPO}}$ 分别为轨迹中常规 L2 与轻量 HPO 的调用次数，所有计算输入字段（$\Delta_{\text{arch}}, \Delta_{\text{hpo}}, N_{\text{L2}}, N_{\text{HPO}}$, 多种子得分）在 Stage 1 即随 `trace.jsonl` 自动记录。
- **验收标准**：在冻结 OOD 光伏电站上，验证单卡轻量部署的 `Qwen3-8B + SolarEvo` 在 $K=5$ 轮内效率逼近家内 `DeepSeek V4.1`、推理成本降 10×+、高速运转零卡顿。
