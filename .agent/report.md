# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 003（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r003-tree-runner`
- Commit: `bc325db096721a17f7c8b938c4442309dcca2bfa`

## Changed Files

- `solarevo/tree/config.py`：`TreeSearchConfig`，支持平铺与嵌套两种写法。
- `solarevo/tree/schema.py`：`solarevo-tree/1` 的 `TreeNode` / `TreeRecord`，不输出 `null`。
- `solarevo/tree/runner.py`：`run_tree`，含 `rollout_tree` 与 `inference_funnel`、全树 L2 配额、GPU 排队、择优、清理与论文结算。
- `solarevo/tree/__init__.py`：导出公共接口。
- `solarevo/cli.py`：新增 `run-tree`，以及 `--[no-]include-code-outline`、`--[no-]compact-tool-history`。
- `tests/test_tree_runner.py`：新建 37 个离线测试。

`solarevo/episode.py` 未改动，其内部函数直接导入复用。

## Acceptance Output

1. 系统 `python3`（无 numpy），原样执行：

```text
$ python3 -m unittest discover -s tests -v
ERROR: test_paper_kb   (ModuleNotFoundError: No module named 'numpy')
ERROR: test_pasa_hints (ModuleNotFoundError: No module named 'numpy')
Ran 572 tests in 149.967s
FAILED (errors=2, skipped=89)
```

这 2 个错误与前两轮的基线相同，与本轮改动无关。

2. 临时虚拟环境（numpy、pandas、pyarrow、optuna、torch CPU），最终代码按模块分进程执行全部 24 个测试文件：

```text
total: Ran 615 tests, 全部 OK (skipped=31)
```

**最终代码没有在虚拟环境里跑过单进程的完整 discover。** 定稿前跑过一次（613 个测试），有 1 个 ERROR：`test_sensitivity_probe...test_timeout_kills_the_whole_group`。当时两套测试同时占用 2 个 CPU。该用例对计时敏感，此前也只在高负载下失败，在上面的最终执行中通过。请评审时在空闲机器上复跑一次 discover。

另在临时副本中做了 20 个变异，其中 5 个最初未被发现；补强测试并去掉一行冗余代码后，这 5 个均能发现。

全部测试都使用假的 LLM / L1 / L2，**没有在真实 GPU、真实模型或真实数据上运行过**。

## Risks / Blockers

无阻塞。规范未写明、由我决定的行为：

- **配额**：一次 L2（含其多种子确认）计 1，一次 HPO 搜索也计 1，两者之和不超过 `max_total_l2_runs`。配额用尽后不再展开下一层。
- **GPU**：`_GpuPool` 只选卡、不排队，因此另加信号量，保证每卡同时只有一个训练；`gpus` 为空时全树串行训练。
- **单 trial 分支**：`episode.max_trials` 与 `episode.hpo_trial_cost` 在树搜索中不生效。`max_turns` 按单个分支计。
- **PaSaHints 状态按路径隔离**：展开节点时复制其父路径的已展示论文与次数，因此 beam 之间互不影响。这里读取了 `ResearchContext._source` 私有属性，因为 `autoresearch/` 本轮禁止修改；以后可改为公开的复制方法。
- **漏斗中未入选的候选**：`fold_reason` 记为新值 `not_selected`。待执行的 L2 调用不写入 segment；若该候选尚无任何已执行动作，则没有 `segment` 字段。同一轮里 L1 与 L2 一起调用时，会在 L2 前拆成两轮，所以漏斗轨迹不是原样的模型输出。
- **漏斗择优**没有使用“避免重复历史失败假设”这一条（doc 07）：目前只做代码去重与 `target_region` / `action_type` 多样性。
- **论文结算**只在 `rollout_tree` 正常结束且最优节点不是 root 时进行，只计 root 到最优节点的路径。
- **无代码改动的节点**不参与择优；HPO 节点例外，因为它可能只调了训练参数。只调训练参数的最优 HPO 节点，其 `artifacts` 只有代码，不含这些参数。
- **`expand_on_no_gain=True`** 时，无增益层从得分最高的可信节点继续，`best_node_id` 仍为 `root`。
- **全部分支失败**时 `run_tree` 抛 `RuntimeError`（CLI 退出码 1），轨迹仍会写出。
- TreeRecord 多一个可选字段 `compact_tool_history`（仅为 `true` 时输出），表示模型看到的是压缩视图。

给 Round 004 的提醒：兄弟节点的 `exp_id` 会重复（各自从父节点计数），须用 `node_id` 区分；因配额耗尽而未训练的节点带 `failure_tag=BUDGET_EXHAUSTED`，不应当作负样本。

`doc/07` 第 8 节的回填不在本轮允许路径内，未改。
