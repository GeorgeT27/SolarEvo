# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 002（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r002-env-fork`
- Commit: `413295ffad930116d98f064671cd97a0810526c0`

## Changed Files

- `solarevo/verifiers/workspace.py`：新增 `fork_workspace`；分叉前执行 `verify_frozen`，复制后再与父清单比对一次，防止复制期间冻结区被改。含越界链接的快照直接拒绝。
- `solarevo/tools/context.py`：新增 `ToolContext.fork_to`；用哨兵默认值区分“未传”与“传 `None`”。
- `solarevo/runtime/env.py`：新增 `SolarEvoEnv.fork`、`new_segments`、`current_prompt_context`；`reset` 的状态初始化抽成 `_start`。
- `solarevo/runtime/messages.py`、`solarevo/runtime/__init__.py`：新增并导出 `prompt_sha256`，格式锁定为 `sha256:` 加完整 64 位十六进制。
- `tests/test_env_fork.py`：新建 38 个离线测试。

## Acceptance Output

1. 临时虚拟环境（numpy、pandas、pyarrow、optuna、torch CPU），完整 discover：

```text
$ python -m unittest discover -s tests -v
Ran 578 tests in 132.254s
OK (skipped=31)
```

2. 系统 `python3`（无 numpy），原样执行：

```text
$ python3 -m unittest discover -s tests -v
ERROR: test_paper_kb   (ModuleNotFoundError: No module named 'numpy')
ERROR: test_pasa_hints (ModuleNotFoundError: No module named 'numpy')
Ran 535 tests in 115.051s
FAILED (errors=2, skipped=89)
```

这 2 个错误与 Round 001 的基线相同，与本轮改动无关。另在临时副本中对关键不变量做了 10 个变异，新测试全部能发现。

## Risks / Blockers

无阻塞。以下几点会影响 Round 003：

- **`OpenAIRunner.run()` 不能直接驱动子环境**：它会先调 `env.reset()`，而 `fork` 返回的环境已开启首段，再 `reset` 会抛 `RuntimeError`。`runner.py` 本轮禁止修改，Round 003 需自行循环 `env.messages` / `step`，或放开 `runner.py`。
- **首段之后仍会共享 provider 状态**：`l2_result` 折叠后会立即开启下一段并调用 `context_provider`，`max_trials=1` 时也一样。为避免竞态，继承同一 provider 的父子环境共用一把锁；但 `PaSaHints` 的已展示论文与次数仍会相互影响，且受执行顺序左右。分支要走多段时，应各自传入独立的 `context_provider`。
- **从非当前版本分叉时**，默认复用的 `prompt_context` 描述的是父环境的当前版本，调用方应另传 `prompt_context`。
- **继承的 `l2_verifier` / `hpo_tuner`** 若带 `on_l2_complete`，诊断会写回父上下文；须为子上下文重新绑定，可在 `fork_to` 之后赋值 `child.l2_verifier`。

规范未写明、由我决定的行为：

- 子环境的 `episode_record()` 只含 `new_segments`；根环境的输出不变。
- `metadata` 与父环境合并，同名键以传入值为准。
- 从父环境的当前版本分叉时，保留“工作区已恢复”的提示；从其他版本分叉时不保留。
- 目标版本的快照丢失时 `fork_to` 抛 `ValueError`；其他版本的快照丢失只会使该版本无法回滚。
