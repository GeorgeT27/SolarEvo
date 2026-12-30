# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round 008（与 `.agent/spec.md` 一致）

## Status

DONE

## Branch & Commit SHA

- Branch: `agent/r008-sandbox-security-hardening`
- Commit: `f596cf7d465aef6367dd140c5094892c95e46256`

## Changed Files

全部在 Allowed Paths 内。

- 源码：`solarevo/cli.py`、`solarevo/episode.py`、`solarevo/runtime/env.py`、`solarevo/tools/{context,atomic_tools}.py`、`solarevo/tree/runner.py`、`solarevo/verifiers/{l1_contract,workspace}.py`
- 测试：`tests/stub_agent.py`、`tests/test_adversarial_isolation.py`、`tests/test_cli.py`、`tests/test_env_fork.py`、`tests/test_verifiers_l1.py`

## Acceptance Output

`python -m unittest discover -s tests -v`，单进程，使用装有依赖的虚拟环境（Python 3.12，Linux，非 root）：

```text
Ran 750 tests in 175.806s

OK (skipped=4)
```

比 Round 007 的 736 个多 14 个，另改写 1 个。这 15 个用例单独运行约 6 秒，全部通过。三项修复的主要用例在修复前均已确认失败。在仓库外副本中撤销 12 处修复逻辑，全部被测试抓到。

## 1. API key：阻断 `/proc/<ppid>/environ`

- `_api_keys()` 期间用 `prctl(PR_SET_DUMPABLE, 0)` 关闭本进程，退出时恢复原值（异常退出也恢复）。环境变量用法不变，没有新增参数。
- 实测：保护前，真实子进程能读到密钥；保护期间，`environ`、`mem`、`maps`、`fd` 都是 `PermissionError`，从其他线程启动的子进程也一样；退出后恢复原状。
- `prctl` 失败时命令直接报错退出，不在无保护状态下运行。非 Linux 系统跳过。
- 副作用：命令运行期间，主进程不产生 core dump，同用户的调试器也无法附加。

## 2. 快照：完整性校验与移出工作区

- 每个快照在内存中记录相对路径与 SHA-256，也记录目录、链接和特殊文件。
- 核对时机：恢复前、`fork_to` 写入任何内容前，以及每次 L1、L2、HPO 结束后（核对全部版本）。因此伪造会在当次校验中发现，那次分数不会被采用。
- 不一致时抛 `SnapshotIntegrityError`，工作区保持不动。单局以 `runner_error` 结束并清理干净；树搜索中只有该分支失败。
- 已覆盖的伪造方式：改内容、改内容但保持大小与时间、加文件、删文件、换成链接、放管道、去掉读权限。
- 整个快照目录被删时维持原行为：明确报告快照缺失，不会静默恢复。
- `run_episode` 与 `run_tree` 的快照改放在 `<episode>/snapshots`，由 `WorkspaceManager.cleanup` 一并删除。直接构造 `ToolContext(workspace)` 时默认位置不变，仍受完整性校验保护。
- 没有设只读权限：模型代码与主进程是同一用户，可以自行改回，只会让清理变复杂。
- 工具错误中的快照目录路径同样会隐去。

`test_env_fork.py::test_links_in_a_snapshot_are_not_copied` 改为 `test_a_link_in_a_snapshot_is_a_forgery`：原断言是忽略快照中多出的链接并继续 fork，本轮 spec 要求视为篡改并拒绝。原意图（链接不得进入子工作区）仍有断言。

## 3. `names_in_code` 的 `MemoryError`

- 已补 `RecursionError, MemoryError`。按 Round 007 的触发路径（深度嵌套的辅助文件，再只改 YAML 跑真实 L1）复现并通过。
- `code_outline.py` 与 `atomic_tools.py` 已有捕获，无需改动。

## 4. `processes_in`

没有 `/proc` 时返回 `[]`，Linux 行为不变。未在 macOS 上实测。

## 剩余风险与待决策

1. **祖先进程仍可能泄漏密钥（建议优先处理）。** 本轮只能保护 SolarEvo 自身。已实测：用 `KEY=... bash -c "python ..."` 启动时，模型代码读父进程被拒，但能从祖父进程 bash 的 `environ` 读到密钥。先 `export` 再运行包装脚本，或经 `uv run` 等启动器时，中间进程同样会带着密钥启动。
   - 临时做法：在交互式 shell 中 `export` 后直接运行 `solarevo`；包装脚本最后一行用 `exec`。
   - 备选：(a) 增加 `--api-key-file` 或标准输入传参，但同用户可读的文件仍能被模型代码读取；(b) 启动时检测祖先进程并告警；(c) 让 L1/L2 子进程换用户或进容器，这是唯一彻底的办法。
2. **root 或带 `CAP_SYS_PTRACE` 的子进程不受 `PR_SET_DUMPABLE` 限制。** 容器内以 root 运行时，本修复可能无效。本机为普通用户，未测 root。
3. **`solarevo/autoresearch/regions.py:108` 有同类未捕获的 `MemoryError`**，已直接调用 `_enclosing_names` 复现。它会解析快照中的模型代码，可能中断整局。文件在 Forbidden Paths，未修改；捕获处补上 `RecursionError, MemoryError` 即可。
4. `solarevo/paper_rag/digest.py:138` 的捕获范围相同，但解析的是论文代码片段。同在 Forbidden Paths，未复现，也未修改。

Round 007 的 4 项策略问题未改动，原有锁定测试继续通过。
