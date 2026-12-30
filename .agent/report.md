# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 006（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r006-tree-e2e-fixes`
- Commit: `05c20097d68750e18775b9b0e783362eeaf6a896`（最后一个代码 commit）

## Changed Files

- **P0-1 优势反转**：`solarevo/tree/schema.py`、`solarevo/tree/runner.py`、`solarevo/tree/advantage.py`。新增 `is_retest`、`parent_backup`、`child_weight`，默认 `floored_blend`；重测节点不计入父节点均值，旧轨迹也能识别。
- **P0-2 重复 L2**：`solarevo/tools/atomic_tools.py` 返回 `ALREADY_SCORED`，不扣预算；`runner.py::_would_train` 同步返回 `False`。
- **P0-3 树分支提示**：`solarevo/tree/runner.py`。`max_trials` 按剩余层数设置；去掉 “This is the last trial...”；`notes` 末尾加一行分支约束。
- **P1-1 `hpo_space` 示例**：`solarevo/tools/schemas.py`、`solarevo/runtime/sft_export.py`。schema 总长 3798 字符，结构哈希不变，新版本哈希为 `sha256:af3f959d1899904a`，旧哈希已列入兼容表。
- **P1-2 大纲排序**：`solarevo/tools/code_outline.py`。用真实 M8 目录核对，顺序为 `transformer_models.py`、`axial_response.py`、`features.py`、`station_report.py`。
- **P2-1 文档**：`doc/07_TREE_SEARCH_AND_CONTEXT_COMPRESSION_SPEC.md` 第 8 节。
- **新增测试**：`tests/test_tree_advantage_and_dpo.py`、`tests/test_tree_runner.py`、`tests/test_code_outline.py`、`tests/test_atomic_tools.py`。先写测试并确认失败，再写实现。

### 放行的 5 个既有用例

| 用例 | 调整 |
|---|---|
| `test_the_winner_becomes_a_confirmed_experiment` | 先断言 `ALREADY_SCORED`，再直接调用 L2 验证器，确认同一份文件得分相同 |
| `test_refusals_cost_nothing` | 改用一个新版本耗尽预算 |
| `test_verifiers_can_be_replaced_or_removed` | 先打补丁、过 L1，再对新版本 `exp_3` 跑 L2 |
| `test_a_diagnosis_callback_of_the_child_fills_only_the_child` | 同上 |
| `test_l1_then_l2_scores_the_patched_code` | 用一个未评分的旧版本检查“工作区已变”的拒绝和回滚后的 L2，并核对分数 |

此外，`test_values_and_advantages_match_a_calculation_by_hand` 改为显式传 `parent_backup="child_mean"`，因为它手算的是原算法；数值断言未变。

## Acceptance Output

系统 `python3` 缺少 numpy、torch 等依赖，因此在已装依赖的虚拟环境（Python 3.12）中运行，完整单进程：

```text
$ python -m unittest discover -s tests -v
Ran 667 tests in 150.116s
OK (skipped=4)
```

跳过的 4 个是真实模型冒烟测试，需设置 `SOLAREVO_SMOKE=1`，本轮没有运行。

## Risks / Blockers

- **没有重跑真实 E2E**：六项修复只经过离线测试。新提示能否让弱模型在第 1 层做结构改动，需要真实 LLM 验证。
- **与 spec 字面的一处差异**：分支约束中的 `l2_hpo` 只在父版本还能调参时出现（HPO 已开启、未调过参）。对已调参的父版本推荐它，会得到 `HPO_ALREADY_DONE`。
- **`ALREADY_SCORED` 推荐 `l2_hpo` 的条件按 spec 原文实现**，没有检查另外两种情况：剩余次数少于 `hpo_trial_cost`，或目标不是当前版本。这时模型仍可能遇到一次不扣预算的拒绝。
- **单链行为改变**：已评分版本（含 HPO 产生的版本）不能再用普通 L2 复核。
- **优势数值不可与旧结果直接比较**：默认算法已变，需要复现旧数值时传 `parent_backup="child_mean"`；含重测节点的树即使这样也会不同。
- **自定义 `leaf_reward_fn`**：默认模式下也会对有子节点的节点调用，此前只对叶节点调用。
