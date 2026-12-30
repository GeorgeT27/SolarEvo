# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。

## Round

Round 008

## Base Branch / SHA

- Branch: `dev`
- SHA: `77311beea8d8956be88ee421d4b4e15a00f32a03`

## Target Branch

`agent/r008-sandbox-security-hardening`

## Goal

承接 Round 007 回执中暴露的 **3 项安全与稳定性漏洞**（均须先写复现/对抗测试证明失败，再完成修复并验证通过），并顺手补齐 `stub_agent.py` 的 macOS `/proc` 兼容守卫。**本轮不修改 Round 007 回执中列出的 4 项策略问题（`exp_0` L2→finish、重复错误熔断、`read_code` 字符截断、同代码复用分数），保持其既有锁定行为不变。**

---

### 一、必修 3 项安全与稳定性修复（硬性目标写死，实现细节放开）

1. **[P0 安全] 阻断子进程通过 `/proc/<父进程>/environ` 窃取父进程 API Key（`solarevo/cli.py` 及必要的验证/运行时联动）**：
   - **问题**：`_api_keys()` 虽然从 `os.environ` 摘除了密钥，但 Linux 内核的 `/proc/<ppid>/environ` 仍保留父进程启动时的初始环境；同 UID 的 L1/L2 子进程可直接读取该文件，把密钥塞进报错输出并绕过遮蔽（例如经 Base64/切片编码后送回 LLM）。
   - **硬性验收目标**：
     - 保持现有 CLI 环境变量用法（如 `export DEEPSEEK_API_KEY=...` + `api_key_env`）100% 向后兼容；
     - 在 Linux 环境下，必须从根源阻断同 UID 模型子进程读取父进程 `/proc/<ppid>/environ` 获取启动密钥（例如：在 `_api_keys()` 进入时通过 `prctl(PR_SET_DUMPABLE, 0)` 禁止非特权读取父进程 `/proc/<ppid>/environ` 并在退出时恢复原值；**若实测在当前容器/内核环境下 `PR_SET_DUMPABLE` 不足以阻断，或需要辅以文件/标准输入传参如 `--api-key-file` 与更严格的防御手段，由 Claude 按实测结果设计最优方案并在 `.agent/report.md` 说明**）；
     - 必须新增真实子进程对抗测试（在 Linux `/proc` 可用时运行）：模拟父进程带环境变量密钥启动、进入 `_api_keys()` 保护区间后拉起真实子进程尝试读取 `/proc/<ppid>/environ`，验证子进程**无法读到密钥**（抛出 `PermissionError` 或内容不含密钥），且退出后原有环境与进程状态正常恢复。

2. **[P0 安全 / 防作弊] 防止模型代码篡改历史快照（特别是 `exp_0` 基线快照）（`solarevo/tools/context.py`、`solarevo/verifiers/workspace.py`、`solarevo/episode.py`、`solarevo/tree/runner.py`）**：
   - **问题**：当前默认 `snapshots_root` 位于可写工作区内的 `.solarevo_snapshots/` 且可读写，模型代码在 L1/L2 校验期间可直接修改其中的 `exp_0` 快照文件，导致后续 `rollback` 或验证后自动恢复出的“基线”实际是被篡改过的恶意代码。
   - **硬性验收目标**：
     - **完整性硬校验（必选）**：每个版本打快照时在内存中记录该快照的确定性内容摘要（如所有文件的相对路径 + SHA-256 哈希清单）；每次 `restore_snapshot` 恢复（含 `fork_to` 复制快照）前强制核对摘要，一旦发现快照磁盘内容被篡改、增删或损坏，必须立即拒绝静默恢复并抛出明确完整性异常（严禁把被篡改的代码静默当成基线或历史版本）；
     - **纵深隔离（推荐组合，实现自由）**：尽量将默认/运行时快照目录移出模型工作区（注意确保随工作区清理干净、无孤儿目录泄漏、兼容 `ToolContext(workspace)` 直接构造与 `fork_to`），并可对落盘后的快照文件/目录收紧只读权限（恢复/清理前再放开）；
     - 必须新增对抗测试复现“模型代码在 L1 期间篡改 `exp_0` 快照（改内容、塞新文件、删文件）”，证明不会静默污染回滚后的基线代码，且所有既有工作区清理与 `fork` 不变量继续通过。

3. **[P1 稳定性] 修复 `l1_contract.py::names_in_code` 遇深度嵌套辅助文件抛 `MemoryError`（`solarevo/verifiers/l1_contract.py`，并顺查 `solarevo/tools/code_outline.py`）**：
   - **问题**：模型在目录中留下深度嵌套的辅助 `.py` 文件后，仅修改 YAML 并运行 L1 时，`names_in_code` 的 `ast.parse(...)` 未捕获 `RecursionError` / `MemoryError`，直接导致整局崩溃。
   - **硬性验收目标**：
     - `names_in_code` 安全捕获 `(RecursionError, MemoryError)`（顺查同仓库其他解析模型 `.py` 的 `ast.parse` 调用点如 `code_outline.py`，若存在同类未捕获 `RecursionError`/`MemoryError` 一并补齐）；
     - 新增复现测试：按 Round 007 回执中的确切触发路径（留下深度嵌套辅助 `.py` 文件，再仅修改 YAML 跑 L1），验证不再抛 `MemoryError` 崩局。

4. **[顺手清理] `tests/stub_agent.py::processes_in` 兼容非 Linux 平台**：
   - 当 `not Path("/proc").is_dir()` 时优雅返回 `[]`（Linux 行为完全不变），避免在 macOS 本地运行对抗快测时直接报 `FileNotFoundError: '/proc'`。

---

### 二、自由设计区

- 对漏洞 1 的具体内核/进程隔离机制选择（如 `ctypes` 调 `libc.prctl(PR_SET_DUMPABLE, 0)`、`--api-key-file` 可选增强、或发给 LLM 前的敏感值二次遮蔽），以**Linux 实测真正挡住 `/proc/<ppid>/environ` 窃取**为唯一硬标准，具体设计由 Claude 决定；
- 对漏洞 2 的快照目录布局、只读权限策略以及篡改发生时的异常类型/清理收尾方式，由 Claude 结合 `WorkspaceManager`、`episode.py`、`tree/runner.py` 生命周期做最干净的设计；
- 若顺手检查其他 `ast.parse` 或子进程安全边界时发现同类低风险小隐患（在 `Allowed Paths` 内、不改公共 API、不破坏既有测试），可直接一并修复并在 `.agent/report.md` 说明。

---

## Allowed Paths

- `solarevo/cli.py`
- `solarevo/episode.py`
- `solarevo/tools/context.py`
- `solarevo/tools/atomic_tools.py`
- `solarevo/tools/code_outline.py`
- `solarevo/runtime/env.py`
- `solarevo/verifiers/l1_contract.py`
- `solarevo/verifiers/workspace.py`
- `solarevo/tree/runner.py`
- `tests/stub_agent.py`
- `tests/test_adversarial_isolation.py`
- `tests/test_adversarial_paths.py`
- `tests/test_cli.py`
- `tests/test_verifiers_l1.py`
- `tests/test_env_fork.py`
- `.agent/report.md`

## Forbidden Paths

- `solarevo/tools/schemas.py`
- `solarevo/runtime/prompts.py`
- `solarevo/runtime/sft_export.py`
- `solarevo/diagnose/`
- `solarevo/autoresearch/`
- `solarevo/paper_rag/`
- `solarevo/tree/advantage.py`
- `solarevo/tree/dpo_export.py`
- `solarevo/tree/config.py`
- `solarevo/tree/schema.py`
- `doc/`
- `.agent/spec.md`
- 除 `Allowed Paths` 所列外的其余既有测试文件

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

*(注：若系统 `python3` 未装 `pyproject.toml` 依赖，请在已装依赖的虚拟环境中运行完整单进程 `python -m unittest discover -s tests -v`，并单独汇报本轮新增安全/稳定性对抗测试的实测结果。)*

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`（标记 `BLOCKED` 或 `NEEDS_DECISION`）并推送：

- 在 Linux 环境下验证发现 `PR_SET_DUMPABLE` 等纯进程内手段仍无法阻止子进程读取 `/proc/<ppid>/environ`（例如受容器能力或特殊内核策略影响，必须改为彻底改变外部传参/容器部署方式）
- 需要修改 `Allowed Paths` 之外的文件，或需要破坏既有公共 API / 既有单测意图
- 同一验收测试连续 3 次修复后仍失败
