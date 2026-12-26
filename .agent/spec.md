# Agent Spec

> 每轮任务的唯一输入契约。由 Gemini 覆盖更新，Claude 只读。规则见 `AGENTS.md`。
> 当前为空模板：`<...>` 未填完时，Claude 不得开工。

## Round

Round <NNN>

## Base Branch / SHA

- Branch: `dev`
- SHA: `<本轮代码基线的 commit SHA>`

## Target Branch

`agent/r<NNN>-<slug>`

## Goal

<一句话说明本轮目标>

## Allowed Paths

- `<允许修改的文件/目录>`

## Forbidden Paths

- `<禁止修改的文件/目录>`

## Acceptance Cmd

```bash
python3 -m unittest discover -s tests -v
```

## Stop Condition

出现以下任一情况立即停手，写入 `.agent/report.md`：

- 遇到阻塞（缺依赖、缺数据、缺权限，或 spec 有歧义）
- 需要修改公共接口，或 `Allowed Paths` 之外的文件
- 同一验收测试连续 <3> 次修复后仍失败
