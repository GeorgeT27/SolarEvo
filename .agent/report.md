# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 004（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r004-tree-dpo-advantage`
- Commit: `a650ba1fb12b1dca1bae35c78a279f6fcf4bcce4`

## Changed Files

- `solarevo/tree/advantage.py`：新建 `compute_tree_advantages`、`default_leaf_reward`、`NodeAdvantage`、`AdvantageBatch`、`RewardWeights`。
- `solarevo/tree/dpo_export.py`：新建 `pair_score`、`tree_to_dpo_pairs`、`convert_tree_file`。
- `solarevo/tree/__init__.py`：导出上述接口。
- `solarevo/tree/runner.py`：删除 `_with_own_state`，改用 `ResearchContext.clone()`。
- `solarevo/autoresearch/research_context.py`：新增公开方法 `clone()`。
- `solarevo/runtime/sft_export.py`：识别 `solarevo-tree/1`；新增 `--all-winning-branches`；schema 版本检查抽成 `current_tools` 供 DPO 复用。
- `solarevo/cli.py`：新增 `export-dpo`；`export-sft` 与它共用路径检查。
- `tests/test_tree_runner.py`：只改了 `kept.resolve()` 一处断言。
- `tests/test_tree_advantage_and_dpo.py`：新建 35 个离线测试，含真实 `run_tree` 轨迹到三个导出端的贯通测试。
- `doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md`：更新顶部状态，回填第 8 节。

## Acceptance Output

1. 临时虚拟环境（numpy、pandas、pyarrow、optuna、torch CPU），完整单进程 discover：

```text
$ python -m unittest discover -s tests -v
Ran 650 tests in 135.406s
OK (skipped=31)
```

2. 系统 `python3`（无 numpy），原样执行：

```text
$ python3 -m unittest discover -s tests -v
ERROR: test_paper_kb   (ModuleNotFoundError: No module named 'numpy')
ERROR: test_pasa_hints (ModuleNotFoundError: No module named 'numpy')
Ran 607 tests in 120.606s
FAILED (errors=2, skipped=89)
```

这 2 个错误与前三轮的基线相同，与本轮改动无关。

以上两次执行之后，只改过 `tests/test_tree_advantage_and_dpo.py` 中一处测试数据和一处换行；该文件已在两个环境中单独重跑，35 个测试均通过，没有再重跑完整 discover。

另在临时副本中做了 26 个变异，最终全部能被新测试发现。全部测试均为离线，**没有用真实模型产生的树轨迹验证过**。

## Risks / Blockers

无阻塞。请重点评审：

- **奖励常数是我定的**：doc 02 只给出 γ 与 ρ 的参考值，其余（`gain_cap=5`、`hpo_cap=2`、`c_L2=0.05`、`c_hpo=0.1`、`λ_fail=2`）没有依据可循，未经训练验证。`λ_fail` 不取 1，否则崩溃会优于“跑通但跌分”。
- **奖励缺两项**：`R_align` 与参数量成本不计，因为树轨迹没有相应字段。
- **奖励函数签名**按 spec 为 `(node, path_nodes, tree)`，doc 4.3 写的是 `(node, tree)`；第 4.3 节不在允许修改范围内，未改。
- **`local_signal="marginal_gain"`**：L1 失败等没有增益的节点不参与组内比较，局部优势为 0；它们仍受全局优势惩罚。
- **DPO 样本没有 `loss_mask`**：`chosen` / `rejected` 含工具返回消息，以及被拒绝（`FORMAT_ERR`）的调用。训练端须屏蔽 `role == "tool"` 的 token；是否要在 JSONL 中附带 mask，请 Gemini 决定。
- **`l1_passed == False` 的范围**：从未做过 L1 检查就回滚的补丁也是 `False`，按 doc 4.2 的定义计 -1.0，会成为负例。
- **提示不一致的兄弟组**：优势计算按 spec 抛 `ValueError`；DPO 导出则跳过该组并告警，以免一棵坏树中断整个文件。除哈希外还比对提示原文。
- **引用论文提示的节点**在配对前剔除，由次优节点顶替，而不是丢弃整对；祖先节点的提示也会检查。
- **`--l3-verdicts` 与树轨迹**：`verify-l3` 不处理树轨迹，因此同时使用时树会因没有裁决而全部被排除。
- 文档第 8 节中，Round 004 的 `[偏离]` 条目注明为“随本轮提交评审”，尚未视为已批准。
