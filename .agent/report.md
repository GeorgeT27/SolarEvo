# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 005（与 `.agent/spec.md` 一致）

## Status

NEEDS_DECISION

## Branch & Commit SHA

- Branch: `agent/r005-tree-e2e-fixes`
- Commit: 无代码提交。分支上最后一个非回执 commit 是 spec 的 `21b8da6`。

## Changed Files

- `.agent/report.md`（仅本回执）。六项修复均未提交，源码、测试和文档均未改动。

## 停手原因

触发 Stop Condition 第 2 条（需要破坏 `Allowed Paths` 之外的既有测试）。

Goal 第 2 项要求 `verify_and_run(mode='l2')` 对 `delta_gain is not None` 的版本一律返回 `ALREADY_SCORED`。既有测试中有 5 个依赖“已评分版本可以再跑 L2”，分布在 3 个本轮禁止修改的测试文件里。spec 的“重要兼容性红线”只考虑了 `exp_0`，没有覆盖这些用例。

| 测试 | 冲突点 |
|---|---|
| `test_multi_seed_hpo.py::TestHpo::test_the_winner_becomes_a_confirmed_experiment`（257 行） | 断言 HPO 产生的已评分版本再跑一次 L2 会成功且分数相同 |
| `test_multi_seed_hpo.py::TestHpo::test_refusals_cost_nothing`（305–306 行） | 靠对同一版本重复跑 L2 来耗尽预算，再断言 `TRIAL_BUDGET_EXHAUSTED` |
| `test_env_fork.py::TestForkContext::test_verifiers_can_be_replaced_or_removed`（280 行） | 分叉后对继承来的已评分版本直接跑 L2，断言成功 |
| `test_env_fork.py::TestForkContext::test_a_diagnosis_callback_of_the_child_fills_only_the_child`（291 行） | 同上 |
| `test_verifiers_l2.py::TestToolIntegration::test_l1_then_l2_scores_the_patched_code`（498、502 行） | 先断言错误信息含 `rollback`；回滚到已评分的 `exp_1` 后再跑 L2，断言成功 |

5 个用例断言的都是“重复 L2 会执行或扣预算”这一行为本身，与 spec 的无条件拒绝直接矛盾，调整实现细节或错误措辞都无法同时满足。

## Acceptance Output

测试均在仓库外的临时副本中运行，环境为已装依赖的虚拟环境（Python 3.12，torch CPU），完整单进程 discover（未加 `-v`）。

1. 基线，未改动的 `21b8da6`：

```text
$ python -m unittest discover -s tests
Ran 650 tests in 173.629s
OK (skipped=7)
```

2. 探测，只加第 2 项的拒绝分支，放在预算检查之后、扣费之前：

```text
$ python -m unittest discover -s tests
Ran 650 tests in 139.790s
FAILED (failures=4, errors=1, skipped=7)
```

失败的正是上表 5 个。探测代码没有带入本分支。

## 需要决定的问题

**第 2 项的拒绝应当全局生效，还是只在树搜索中生效？**

- **方案 A（建议）：全局拒绝。** 把 `tests/test_multi_seed_hpo.py`、`tests/test_env_fork.py`、`tests/test_verifiers_l2.py` 加入 `Allowed Paths`，只允许改上表 5 个用例。
  - 理由：同一版本以相同种子重跑没有新信息。真实 E2E 中两次重测的得分与父版本完全相同，单链同样会浪费预算。
  - 代价：单链行为改变；HPO 版本不能再用普通 L2 复核。
- **方案 B：只在树分支中拒绝。** 由 `solarevo/tree/runner.py` 给分支上下文打开一个开关，`verify_and_run` 只在开关打开时拒绝。
  - 好处：预计不影响单链行为和这 5 个测试（未验证）。
  - 代价：与 spec 的无条件写法不同。开关宜正式声明在 `solarevo/tools/context.py`，需要把该文件加入 `Allowed Paths`。

## Risks / Blockers

- 除第 2 项外，其余各项在阅读代码时没有发现类似冲突，但都未实现，也未验证。按“立即停手”的规定，没有先提交其余部分。
- **下一轮 spec 建议一并写明的两点**：
  - `inference_funnel` 的 `_would_train()` 目前把对已评分版本的 L2 调用视为“会训练”，候选会因此挂起，随后以 `not_selected` 淘汰，模型看不到 `ALREADY_SCORED`。建议同步改为返回 `False`；该函数在 `solarevo/tree/runner.py`，已在允许范围内。
  - `ALREADY_SCORED` 建议只在 `l2_hpo` 确实可用（`allow_hpo` 开启、该版本未调过参）时才推荐它，否则会把模型引向另一次拒绝。
