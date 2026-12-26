# AGENTS.md

## 双 Agent 协作规范

本节只适用于 `agent/*` 分支上的轮次任务；用户直接交代的其他工作不受此约束。

本地 Gemini 负责规划与评审，云端 Claude 负责执行。双方只通过 git 分支和两个文件交接：

- `.agent/spec.md`：每轮任务的唯一输入契约，由 Gemini 写。
- `.agent/report.md`：每轮执行结果的唯一输出回执，由 Claude 写。

### Claude（执行端）

1. 每次开工先读 `.agent/spec.md`；字段未填完则不开工。
2. 在 Gemini 已推送的 `Target Branch` 上工作，只改 `Allowed Paths` 内的文件。`.agent/report.md` 始终允许修改。
3. 严禁直接推送 `main`。
4. 完成后运行 `Acceptance Cmd`，提交代码，再更新 `.agent/report.md` 并单独提交，最后推送到 `Target Branch`。回执中的 SHA 指最后一个代码 commit。
5. 遇到超出范围、需改公共 API 或触发 `Stop Condition` 的情况，立即停手，在 `.agent/report.md` 标记 `BLOCKED` 或 `NEEDS_DECISION`，写明原因后推送。

### Gemini（规划/评审端）

1. 每轮从 spec 的 Base 切出 `Target Branch`，把填好的 `.agent/spec.md` 作为第一个 commit 推送，再交给 Claude。
2. 只基于 `git diff <Base SHA>...<Target Branch>` 与 `.agent/report.md` 评审，并在给出 `PASS` 前亲自重跑 `Acceptance Cmd`。
3. 给出 `PASS` 或 `REWORK` 结论；`REWORK` 须列出具体问题，并写入下一轮 spec。
4. 进入下一轮时覆盖更新 `.agent/spec.md`，并递增 `Round` 编号。`REWORK` 后的新一轮以上一轮的 `Target Branch` 为 Base，而不是 `dev`。

### 人工

- `PASS` 后由人把 `Target Branch` 合并到 `dev`；两个 Agent 都不自行合并。
- `NEEDS_DECISION` 中 Gemini 无法决定的点由人决定。
