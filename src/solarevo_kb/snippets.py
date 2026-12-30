"""Extract without importing source, then audit or test the fixed local examples."""

from __future__ import annotations

import argparse
import ast
import builtins
from dataclasses import replace
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import symtable
from tempfile import TemporaryDirectory
from textwrap import dedent
import tokenize
from typing import Any, Iterable

from solarevo.paper_rag import CodeSnippet, Paper, load_papers

from .example_snippets import issued_profile_features, patchify_history, split_history

EXAMPLES = {
    "issued_profile_residual": issued_profile_features,
    "patchtst": patchify_history,
    "dlinear": split_history,
}
_DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _git(root: Path, *args: str) -> bytes:
    # Disable replacement refs and all transports, including partial-clone fetches.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
    try:
        return subprocess.run(
            ["git", "-C", str(root), "--literal-pathspecs", *args],
            env=env,
            capture_output=True,
            check=True,
            timeout=20,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"本地 Git 对象读取失败：{exc.stderr.decode(errors='replace').strip()}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("读取本地 Git 对象超时") from exc


def _read_source(root: Path, relative: str, commit: str | None) -> bytes:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
        raise ValueError("path 需要 root 下的相对 .py 文件路径")
    root = root.resolve(strict=True)
    if commit is None:
        target = (root / path).resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError("源码必须位于指定 root 内")
        return target.read_bytes()
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise ValueError("commit 必须是完整的小写 Git 提交 ID，不能使用分支名或短 ID")
    if _git(root, "rev-parse", "--show-prefix").strip():
        raise ValueError("请将 root 指向 Git 仓库根目录")
    if _git(root, "cat-file", "-t", commit).strip() != b"commit":
        raise ValueError("请求的对象并非 Git commit")
    tree = _git(root, "ls-tree", "-z", commit, "--", path.as_posix())
    if not tree.startswith((b"100644 blob ", b"100755 blob ")):
        raise ValueError(f"提交中缺少普通文件 {relative}")
    return _git(root, "cat-file", "blob", f"{commit}:{path.as_posix()}")


def _extract(raw: bytes, symbol: str) -> tuple[str, int, int]:
    """Extract one unambiguous definition, including decorators, by qualified name."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        text = raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
        node = ast.parse(text)
        for name in symbol.split("."):
            found = [n for n in node.body if isinstance(n, _DEFINITIONS) and n.name == name]
            if len(found) != 1:
                raise ValueError(f"无法唯一定位 {symbol} 中的 {name}")
            node = found[0]
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        end = node.end_lineno
        # AST offsets count UTF-8 bytes. Keep a trailing line only through the selected node.
        lines = text.split("\n")[start - 1 : end]
        lines[-1] = lines[-1].encode()[: node.end_col_offset].decode()
        code = dedent("\n".join(lines)).strip()
        if ast.dump(ast.parse(code).body[0]) != ast.dump(node):
            raise ValueError(f"取消缩进会改变 {symbol} 的语义，请提取外层定义")
        return code, start, end
    except (SyntaxError, LookupError) as exc:
        raise ValueError(f"解析 {symbol} 失败：{exc}") from exc


def _global_refs(scope: symtable.SymbolTable) -> set[str]:
    names = {s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced()}
    for child in scope.get_children():
        names.update(_global_refs(child))
    return names


def inspect_code(snippet: CodeSnippet) -> dict[str, Any]:
    """Report syntax and likely dependencies. No imports from or calls into the supplied code."""
    code = snippet.code
    record = {"snippet_name": snippet.name, "sha256": _sha(code), "lines": len(code.splitlines())}
    try:
        tree = ast.parse(code)
        scope = symtable.symtable(code, "<snippet>", "exec")
        compile(tree, "<snippet>", "exec", dont_inherit=True)  # compile only, never execute
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {**record, "syntax": "fail", "error": str(exc)}
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add("." * node.level + (node.module or ""))
    declared = {s.get_name() for s in scope.get_symbols() if s.is_assigned() or s.is_imported()}
    external = _global_refs(scope) - declared - set(vars(builtins))
    return {
        **record,
        "syntax": "pass",
        "definitions": [n.name for n in tree.body if isinstance(n, _DEFINITIONS)],
        "imports": sorted(imports),
        "external_names": sorted(external),
    }


def audit(papers: Iterable[Paper]) -> dict[str, Any]:
    items = []
    for paper in papers:
        names = set()
        for snippet in paper.code_snippets:
            item = dict(paper_id=paper.paper_id, **inspect_code(snippet))
            if snippet.name in names:
                item["error"] = "同一条记录中片段重名"
            names.add(snippet.name)
            items.append(item)
    return {"count": len(items), "errors": sum("error" in i for i in items), "items": items}


def _new_snippet(entry: dict, parent: Path) -> tuple[CodeSnippet, dict]:
    required = {"paper_id", "root", "path", "symbol", "source_url", "license"}
    optional = {"commit", "attribution", "name", "sha256"}
    if missing := required - entry.keys():
        raise ValueError(f"清单缺少 {sorted(missing)}")
    if unknown := entry.keys() - required - optional:
        raise ValueError(f"未知字段 {sorted(unknown)}")
    for key, value in entry.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 必须为非空字符串")
    raw = _read_source(parent / entry["root"], entry["path"], entry.get("commit"))
    code, start, end = _extract(raw, entry["symbol"])
    snippet = CodeSnippet(entry.get("name", entry["symbol"]), code)
    checks = inspect_code(snippet)
    if "error" in checks:
        raise ValueError(checks["error"])
    if "sha256" in entry and entry["sha256"] != checks["sha256"]:
        raise ValueError(f"代码片段 {snippet.name} 的 sha256 与清单不符")
    metadata = {key: value for key, value in entry.items() if key not in ("root", "sha256", "name")}
    metadata.update(
        snippet_name=snippet.name,
        lines=[start, end],
        file_sha256=_sha(raw),
        sha256=checks["sha256"],
        static_check=checks,
        status="pending_review",
    )
    return snippet, metadata


def extract(manifest: Path, papers: Iterable[Paper], out: Path) -> dict[str, Any]:
    """Produce a new corpus and provenance records for the selected symbols."""
    config = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or set(config) != {"snippets"}:
        raise ValueError("清单应是包含 snippets 数组的 JSON 对象")
    entries = config["snippets"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("snippets 数组不能为空")
    if out.exists() or out.is_symlink():
        raise ValueError(f"输出目录已存在，请指定新的目录 {out}")
    records = {p.paper_id: p for p in papers}
    seen, sources = set(), []
    added = 0
    for i, entry in enumerate(entries, 1):
        try:
            if not isinstance(entry, dict):
                raise ValueError("需提供 JSON 对象")
            paper_id = entry.get("paper_id")
            if not isinstance(paper_id, str) or paper_id not in records:
                raise ValueError(f"找不到 paper_id={paper_id!r}")
            paper = records[paper_id]
            snippet, metadata = _new_snippet(entry, manifest.parent)
            pair = (paper_id, snippet.name)
            if pair in seen:
                raise ValueError(f"重复提取 {pair}")
            seen.add(pair)
            prior = [old for old in paper.code_snippets if old.name == snippet.name]
            if prior and prior != [snippet]:
                raise ValueError(f"片段 {pair} 与已有内容冲突")
            if not prior:
                records[paper_id] = replace(paper, code_snippets=(*paper.code_snippets, snippet))
                added += 1
            sources.append(metadata)
        except (ValueError, OSError) as exc:
            raise ValueError(f"清单第 {i} 项无效：{exc}") from exc

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / "extract"
        for target, rows in (
            (tmp / "papers" / "records.jsonl", (p.to_mapping() for p in records.values())),
            (tmp / "metadata" / "snippets.jsonl", sources),
        ):
            target.parent.mkdir(parents=True)
            with target.open("w", encoding="utf8") as stream:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
        if load_papers([tmp / "papers"]) != list(records.values()):
            raise ValueError("导出后的语料无法完整回读")
        tmp.rename(out)
    return {"out": str(out), "papers": len(records), "snippets": len(sources), "added": added}


def _exercise(torch: Any, fn: Any) -> None:
    """Test only the three trusted local functions. Never execute corpus text."""
    if fn is split_history:
        x = torch.arange(2 * 672, dtype=torch.float32).reshape(2, 672).requires_grad_()
        trend, residual = fn(x)
        if trend.shape != x.shape or residual.shape != x.shape:
            raise ValueError("拆分后形状不符")
        torch.testing.assert_close(trend + residual, x)
        torch.testing.assert_close(fn(torch.ones_like(x))[1], torch.zeros_like(x))
        loss = trend.square().mean() + residual.square().mean()
        invalid = (x, 4)
    elif fn is patchify_history:
        x = torch.arange(2 * 2 * 672, dtype=torch.float32).reshape(2, 2, 672).requires_grad_()
        blocks = fn(x)
        if blocks.shape != (2, 2, 56, 12):
            raise ValueError("分片输出形状不符")
        torch.testing.assert_close(blocks.flatten(-2), x)
        loss = blocks.square().mean()
        invalid = (x, 13)
    elif fn is issued_profile_features:
        x = torch.arange(2 * 192, dtype=torch.float32).reshape(2, 192).requires_grad_()
        features = fn(x)
        if features.shape != (2, 192, 3) or not torch.isfinite(fn(torch.ones(2, 1))).all():
            raise ValueError("特征张量形状或单步预测处理不符")
        torch.testing.assert_close(features[:, :, 0], x)
        torch.testing.assert_close(features[:, 0, 1], x.mean(-1))
        torch.testing.assert_close(features[:, 0, 2], x.std(-1, unbiased=False))
        loss = features.square().mean()
        invalid = (x.unsqueeze(-1),)
    else:
        raise ValueError("仅支持固定的三个本地示例")
    loss.backward()
    if x.grad is None or not torch.isfinite(x.grad).all() or not x.grad.abs().sum().item():
        raise ValueError("梯度缺失或无效")
    try:
        fn(*invalid)
    except ValueError:
        return
    raise ValueError("示例未拒绝非法输入")


def validate_examples(papers: Iterable[Paper]) -> dict[str, Any]:
    """Require exact source matches before running trusted local equivalents."""
    papers = list(papers)
    results = {}
    for paper_id, fn in EXAMPLES.items():
        expected = inspect.getsource(fn).strip()
        found = [
            s.code for p in papers if p.paper_id == paper_id for s in p.code_snippets if s.name == fn.__name__
        ]
        if found != [expected]:
            raise ValueError(f"{paper_id}/{fn.__name__} 缺失、重复或内容与受信任示例不一致")
        results[paper_id] = {"name": fn.__name__, "sha256": _sha(expected)}
    try:
        import torch
    except ImportError as exc:
        raise ValueError("动态示例验证需要 PyTorch。静态检查请使用 audit-code。") from exc
    for paper_id, fn in EXAMPLES.items():
        try:
            with torch.device("cpu"), torch.enable_grad():
                _exercise(torch, fn)
        except (AssertionError, RuntimeError, ValueError) as exc:
            raise ValueError(f"{paper_id}/{fn.__name__} 未通过示例检查：{exc}") from exc
        results[paper_id]["checks"] = dict.fromkeys(
            ("syntax", "forward_cpu", "gradient_cpu", "invalid_input"), "pass"
        )
    return {"torch_cpu_test": str(torch.__version__), "examples": results}


def _run_extract(args: argparse.Namespace) -> None:
    result = extract(args.manifest, load_papers(args.papers), args.out)
    print(json.dumps(result, ensure_ascii=False))


def _run_report(args: argparse.Namespace) -> int:
    report = args.check(load_papers(args.papers))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf8") as stream:
            print(text, file=stream)
    print(text)
    return int(bool(report.get("errors")))


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("extract-code", help="离线提取本地或 Git 固定提交中的定义")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--papers", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="新目录，不会覆盖旧文件")
    parser.set_defaults(handler=_run_extract)
    for name, check, description in [
        ("audit-code", audit, "静态检查语料中的 Python 片段"),
        ("test-examples", validate_examples, "核对并运行内置的三个 PyTorch 示例"),
    ]:
        command = subparsers.add_parser(name, help=description)
        command.add_argument("--papers", type=Path, nargs="+", required=True)
        command.add_argument("--report", type=Path, help="保存为新的 JSON 文件")
        command.set_defaults(handler=_run_report, check=check)
