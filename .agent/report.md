# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 007（与 `.agent/spec.md` 一致）

## Status

NEEDS_DECISION

## Branch & Commit SHA

- Branch: `agent/r007-layer1-stub-adversarial-tests`
- Commit: 无代码提交。分支上最后一个非回执 commit 是 spec 的 `30956fb`。

## Changed Files

- `.agent/report.md`（仅本回执）。Stub Agent 套件和两处修复都没有提交。

## 停手原因

触发 Stop Condition 第 2、3 条：Goal 第一节第 4 项的两处修复会使 6 个既有用例失败，而它们都在本轮禁止修改的文件里。

| 测试 | 冲突的修复 | 原因 |
|---|---|---|
| `test_atomic_tools.py::test_a_scored_version_is_not_trained_again` | `l2` 前置 `STALE_WORKSPACE` | 工作区是 `exp_1` 时对 `exp_0` 跑 L2，断言成功 |
| `test_cli.py::test_patched_model_code_cannot_read_the_key` | 同上 | L1 失败后不回滚，直接对 `exp_0` 跑 L2，再 `finish` |
| `test_model_mistakes.py::test_changed_files_are_canonical` | 拒绝空补丁 | 用两种路径写法写入相同内容 |
| `test_multi_seed_hpo.py::test_refusals_cost_nothing` | 同上 | 连续两次写入相同模型来耗尽预算 |
| `test_tree_runner.py::test_failed_l1_is_kept_as_a_node_without_l2` | 同上 | 共用常量 `BAD` 把同一个坏补丁提交两次，断言 `exp_2` |
| `test_tree_advantage_and_dpo.py::test_from_run_tree` | 同上 | 同样使用 `BAD` |

前两个用例依赖的正是 spec 要修的缺陷：拿 `exp_1` 的代码给 `exp_0` 记分。其余四个只是用了重复内容，测试意图与空补丁无关。

## Acceptance Output

没有对本分支运行 `Acceptance Cmd`，因为没有代码改动。以下是在仓库外临时副本中的探测，使用已装依赖的虚拟环境（Python 3.12），把整套测试分两半并行运行，不是单进程 discover。

1. 只加两处修复，不改测试：

```text
Ran 182 tests in 113.916s   FAILED (failures=1, skipped=6)
Ran 485 tests in 44.808s    FAILED (failures=5, skipped=1)
```

2. 再按下面方案 A 调整测试：

```text
Ran 182 tests in 108.790s   OK (skipped=6)
Ran 485 tests in 44.185s    OK (skipped=1)
```

探测代码没有带入本分支。探测只覆盖 `atomic_tools.py` 中的两处拒绝，没有改 `_would_train`。

## 需要决定的问题

**是否允许调整这 6 个用例？**

- **方案 A（建议）：放行 5 个文件中的最小调整**，两处修复按 spec 原文实现。已验证全部通过，断言不变：
  - `tests/test_atomic_tools.py`：对 `exp_0` 跑 L2 前先恢复 `exp_0`。
  - `tests/test_cli.py`：剧本中在 `score_baseline()` 前加 `rollback("exp_0")`，并导入 `rollback`。
  - `tests/test_model_mistakes.py`：两次补丁使用不同内容。
  - `tests/test_multi_seed_hpo.py`：第二个版本改用 `{42: 0.01}`。
  - `tests/test_tree_runner.py`：`BAD` 的第二个坏补丁加一行注释；`test_tree_advantage_and_dpo.py` 随之通过，无需修改。
- **方案 B：本轮不修这两处**，只交付 Stub Agent 套件，用测试锁定当前行为，修复留到下一轮。
  - 代价：脏工作区记分的缺陷继续存在。

## Risks / Blockers

- **其余部分尚未开工**：Stub Agent 框架、不变式验收器和六大攻击面与本冲突无关，但按“立即停手”的规定没有先做。
- **选方案 A 时**，请在下一轮 spec 的 `Allowed Paths` 中加入上述 5 个测试文件，并注明只允许这些调整。
- **检查顺序建议**：`l2` 依次检查 L1 是否通过、预算、`ALREADY_SCORED`、`STALE_WORKSPACE`。探测用的就是这个顺序。对已评分的旧版本会返回 `ALREADY_SCORED`，不会先引导模型回滚，再拒绝一次。
