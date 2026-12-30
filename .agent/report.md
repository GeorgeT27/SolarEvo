# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 007（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r007-layer1-stub-adversarial-tests`
- Commit: `f6796db84e52e57c99cf38602e59df9712eb3de5`

## 对 spec 范围的一处偏离（已获人工批准）

两处必修修复与 6 个既有用例冲突（见上一版回执 `4398ea0`）。用户在对话中直接批准了方案 A：“build the stub agent with both fixes and the test edits”。因此本轮额外改了 5 个原本禁止修改的测试文件，共 7 行新增、5 行删除：

| 文件 | 调整 |
|---|---|
| `tests/test_atomic_tools.py` | 对 `exp_0` 跑 L2 前先恢复其快照 |
| `tests/test_cli.py` | 脚本中先 `rollback("exp_0")` 再给基线记分 |
| `tests/test_model_mistakes.py` | 两种路径写法各写入不同内容 |
| `tests/test_multi_seed_hpo.py` | 第二次写入改用不同模型 |
| `tests/test_tree_runner.py` | `BAD` 的第二个坏补丁内容不同 |

断言没有放宽。`tests/test_verifiers_l2.py` 无需改动。

## Changed Files

- 新增 `tests/stub_agent.py`：Scripted / Reactive / Fuzz 三种 Agent、`WireAuditor`、`Sandbox`（全局不变量检查）、失败序列最小化。
- 新增 `tests/test_adversarial_{paths,protocol,state,isolation,tree,fuzz}.py`：共 69 个用例。
- 修复：`solarevo/tools/atomic_tools.py`、`solarevo/tools/context.py`、`solarevo/runtime/env.py`、`solarevo/runtime/messages.py`、`solarevo/tree/runner.py`。
- 上表 5 个既有测试文件。

攻击面与文件：A → `paths`；B、D → `protocol`；C → `state`；E → `isolation`；F → `tree`；随机组合 → `fuzz`。除 M6 对照用例外，全部使用 `custom_net/net_entry.py`，不依赖 M6 命名。

## Acceptance Output

`python3 -m unittest discover -s tests -v`，单进程，使用装有依赖的虚拟环境（Python 3.12）：

```text
Ran 736 tests in 163.881s

OK (skipped=4)
```

单独运行新增用例：

```text
Ran 69 tests in 20.838s

OK
```

耗时略高于 spec 建议的 15–20 秒，其中约 11 秒是真实子进程测试。

其他核对：

- 对 14 处修复逻辑逐一做变异（在仓库外副本中撤销），全部被新测试抓到。
- fuzzer 默认 25 个种子、每个 40 步。另跑过 354 个种子，无违规；那次用的是调整动作权重之前的版本。`SOLAREVO_FUZZ_SEEDS=500` 可加大搜索。
- 没有调用真实 LLM、GPU 或 NextGenPVForecast 数据。

## 两处必修修复

1. **L2 前置 `STALE_WORKSPACE`**：在扣费前拒绝，附回滚指引。顺序排在 `ALREADY_SCORED` 之后，避免模型白跑一次回滚。`_would_train` 已对齐，funnel 模式下模型会立即收到这条拒绝，不再被静默挂起。
2. **`NO_OP_PATCH`**：文件存在且内容不变时拒绝，不写盘、不产生新 `exp_id`。新建空文件、手工改回旧代码仍算有效补丁。

## 额外发现与修复

都在 Allowed Paths 内，没有改公共 API，均有复现测试。

| 发现 | 影响 | 修复 |
|---|---|---|
| 快照会跟随模型代码留下的符号链接 | 外部文件被复制进快照，回滚后可用 `read_code` 读到，绕过路径隔离 | 快照与恢复跳过链接和特殊文件 |
| 断链、管道使快照失败 | 补丁已写盘、`exp_id` 已推进，却没有快照 | 同上 |
| 对命名管道打补丁 | `apply_patch` 永久阻塞，整局挂死 | 非普通文件返回 `WRITE_FORBIDDEN` |
| 模型代码在 L1/L2 中写入自己的目录 | L2 先扣 trial 再报工作区过期；残留文件混入下一版本而 diff 看不到 | 每次 L1/L2 校验后恢复该版本的文件 |
| 模型代码去掉目录权限，或把模型目录换成链接 | 回滚中途失败 | 删除前恢复权限；只删链接本身 |
| 自引用链接 | `RuntimeError` 使整局崩溃（Python 3.12） | 返回路径错误 |
| 嵌套过深或非 UTF-8 的源码 | `MemoryError` / `UnicodeDecodeError` 使整局崩溃 | 归为 `AST_SYNTAX_ERROR` |
| 工具错误含宿主绝对路径 | 泄漏给模型并进入 trace | 改写为相对工作区的路径 |
| `content` 为分段列表、`tool_calls` 非列表、函数名非字符串、id 含孤立代理字符 | 整局崩溃 | 归一化 |
| 同一轮内 tool_call id 重复 | 历史中一个 id 有两个回答，可能被服务端拒绝 | 重复者改用备用 id |

## 需要决策的发现（未修改）

### 安全

1. **模型代码可以读到父进程的 API key。** CLI 会从 `os.environ` 摘掉密钥，但 `/proc/<父进程>/environ` 仍保留启动时的环境。已在本机用最小脚本验证，子进程能读到已摘掉的变量。trace 会遮蔽原文，但发给 LLM 的消息不会，编码后也能绕过遮蔽。
   备选：(a) 用文件或标准输入传密钥；(b) 训练子进程换用户或放入容器；(c) 主进程设为不可 dump。涉及 `cli.py`，建议优先处理。
2. **模型代码可以改写快照。** `.solarevo_snapshots` 在工作区内且可写。已复现：L1 期间改写 `exp_0` 快照，回滚后的“基线”就是被改过的代码。
   备选：把 `snapshots_root` 移到工作区外（同一用户仍可写），或记录快照摘要并在恢复时校验。
3. 以上两点的根源相同：L1/L2 子进程没有操作系统级隔离，可读写当前用户的任何文件。

### 稳定性

4. **`l1_contract.py::names_in_code` 遇到嵌套过深的辅助文件会抛 `MemoryError`。** 已直接调用复现。触发条件：先留下这样的文件，再只改 YAML 并通过 L1。文件不在 Allowed Paths；捕获时补上 `RecursionError, MemoryError` 即可。

### 策略（已用测试锁定现状）

5. **只给未修改的 `exp_0` 跑 L2 就能 `finish`**，花 1 个 trial，没有任何改动。备选：禁止、不计入完成条件，或仅在 reward 中惩罚。
6. **重复错误没有熔断**，只靠 `max_steps` 结束；通过 L1 后放弃的补丁也不花 trial。备选：连续 N 次相同错误时提示或终止。
7. **`read_code` 只限行数，不限字符数**，25,000 字符的单行会完整进入上下文。备选：按字符截断并注明。
8. **相同代码换一个版本号会重新训练**（回滚后再写同样内容）。备选：按代码摘要复用分数。

## Risks & Open Questions

- 校验后恢复文件意味着，模型若依赖 L1 或 L2 期间写入自己目录的缓存，下次运行时会丢失。
- 快照不再保留符号链接。`WorkspaceManager` 创建工作区时已把内部链接换成实际文件，正常流程不受影响；绕过它直接使用 `ToolContext` 且模型目录含链接时，回滚后链接会消失。
- 真实 L1 用例需要 torch，缺失时自动跳过。
