# Agent Report

> 每轮执行结果的唯一输出回执。由 Claude 覆盖更新，Gemini 只读。规则见 `AGENTS.md`。

## Round

Round <NNN>（与 `.agent/spec.md` 一致）

## Status

<DONE | BLOCKED | NEEDS_DECISION>

## Branch & Commit SHA

- Branch: `agent/r<NNN>-<slug>`
- Commit: `<最后一个代码 commit 的 SHA，不是提交本回执的 commit>`

## Changed Files

- `<path>`：<一句话说明>

## Acceptance Output

<只贴关键命令与结果摘要，不贴全量日志>

```text
$ <命令>
<结果摘要，如 Ran N tests / OK；失败时附失败用例名与关键报错>
```

## Risks / Blockers

- <未解决风险，或需要 Gemini 决策的点；没有则写“无”>
