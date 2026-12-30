"""Offline evidence and review records for paper_rag. Never execute corpus code."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from solarevo.paper_rag import DigestWriter, Paper, load_papers
from solarevo.paper_rag.hints import estimate_tokens

from . import snippets
from .files import by_id, dump_rows, fresh_directory, require

_TESTS = ("syntax", "forward_cpu", "gradient_cpu", "invalid_input")
_AUTO = "automated_checks_only"
_SCOPE = "仅记录本地自动检查，未核实外部文献内容，未进行人工评审。"


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _evidence(value: object) -> bool:
    return _text(value) and not re.fullmatch(
        r"(?:待补(?:充)?|待核实|待确认|待复核|待填写|待设计|TODO|TBD|N/A|未知|[-—]+)[.。…]*",
        value.strip(),
        re.IGNORECASE,
    )


def require_curated_digests(papers: list[Paper]) -> None:
    """Reject placeholders and the enrichment template, including partially edited drafts."""
    for paper in papers:
        message = f"{paper.paper_id} 的摘要为空或含草稿，请对照原文改写机制、试验和检查"
        require(_evidence(paper.digest), message)
        for line in paper.digest.splitlines():
            part = re.match(r"^\s*(?:机制|试验|检查)\s*[｜|]\s*(.*)$", line)
            if part:
                body = part[1]
                draft = re.match(
                    r"原文摘录[（(]待复核[）)]|待复核|待设计|待核实|待补|TODO\b|TBD\b", body, re.I
                )
                require(_evidence(body) and not draft, message)


def _url(value: object, field: str) -> None:
    require(_text(value), f"{field} 缺少 URL")
    try:
        parsed = urlsplit(value)
        valid = (
            parsed.scheme == "https"
            and parsed.hostname
            and parsed.username is None
            and parsed.port != 0
            and "\\" not in value
            and not any(c.isspace() or not c.isprintable() for c in value)
        )
    except ValueError:
        valid = False
    require(valid, f"{field} 应为不含凭据的 HTTPS URL")


def _match_ids(ids: set[str], rows: dict, file: str) -> None:
    require(
        ids == rows.keys(),
        f"{file} ID 不匹配，缺少 {sorted(ids - rows.keys())}，多出 {sorted(rows.keys() - ids)}",
    )


def _sha(code: str) -> str:
    return hashlib.sha256(code.encode("utf8")).hexdigest()


def _entries(source: dict) -> list[dict]:
    pid = source["paper_id"]
    require("snippet" not in source or "snippets" not in source, f"{pid} 重复声明 snippet 和 snippets")
    records = source.get("snippets", [] if source.get("snippet") is None else [source["snippet"]])
    require(
        isinstance(records, list) and all(isinstance(r, dict) for r in records), f"{pid} snippet 记录格式错误"
    )
    return records


def _merge_extracted(sources: dict[str, dict], path: Path) -> None:
    """Attach metadata/snippets.jsonl by paper and symbol, without overwriting conflicting evidence."""
    seen = set()
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        require(isinstance(item, dict), f"{path}:{i} 应为代码来源对象")
        pid, name = item.get("paper_id"), item.get("snippet_name")
        require(
            _text(pid) and pid in sources and _text(name), f"{path}:{i} 缺少或未知 paper_id 或 snippet_name"
        )
        require((pid, name) not in seen, f"{path}:{i} 重复的 {pid}/{name}")
        seen.add((pid, name))
        source = sources[pid]
        records = _entries(source)
        for old in records:
            if old.get("snippet_name") == name:
                for key in old.keys() & item.keys():
                    require(old[key] == item[key], f"{pid}/{name} 的 {key} 存在冲突")
                old.update(item)
                break
        else:
            records.append(item)
        source.pop("snippet", None)
        source.pop("snippets", None)
        if len(records) == 1:
            source["snippet"] = records[0]
        else:
            source["snippets"] = records
    require(seen, f"{path} 没有代码片段")


def _check_snippets(paper: Paper, source: dict) -> None:
    pid = paper.paper_id
    records = _entries(source)
    require(len(records) == len(paper.code_snippets), f"{pid} 代码片段数量不符")
    hashes = {s.name: _sha(s.code) for s in paper.code_snippets}
    require(len(hashes) == len(records), f"{pid} 代码片段重名")
    for item in records:
        name = item.get("snippet_name")
        require(_text(name) and name in hashes, f"{pid} 无效或重复的 snippet_name {name}")
        require(item.get("sha256") == hashes.pop(name), f"{pid}/{name} sha256 不符")
        if "paper_id" in item:
            require(item["paper_id"] == pid, f"{pid}/{name} paper_id 不符")
        fn = snippets.EXAMPLES.get(pid)
        original = (
            fn is not None and fn.__name__ == name and _sha(inspect.getsource(fn).strip()) == item["sha256"]
        )
        external = item.get("external_code", not original)
        require(type(external) is bool, f"{pid}/{name} external_code 应为布尔值")
        license_name = item.get("license", "")
        require(isinstance(license_name, str), f"{pid}/{name} license 应为文本")
        license_name = license_name.strip().upper()
        if not external or item.get("kind") == "original_example" or license_name == "LOCAL-ORIGINAL":
            require(original and not external, f"{pid}/{name} 不属于本项目内置原创示例")
        if external or "source_url" in item:
            ref = item.get("source_url")
            if isinstance(ref, str) and ref.startswith("local:"):
                path = PurePosixPath(ref.removeprefix("local:"))
                require(
                    path.parts and not path.is_absolute() and ".." not in path.parts and "\\" not in ref,
                    f"{pid}/{name} source_url 需要相对路径",
                )
            else:
                _url(ref, f"{pid}/{name} source_url")
            require(
                license_name not in {"", "UNREVIEWED", "UNKNOWN", "NOASSERTION"},
                f"{pid}/{name} 缺少明确的 license",
            )
        for key, size in (("commit", 40), ("file_sha256", 64)):
            if key in item:
                require(
                    isinstance(item[key], str) and re.fullmatch(rf"[a-f0-9]{{{size}}}", item[key]),
                    f"{pid}/{name} {key} 格式不正确",
                )


def _sources(papers: list[Paper], path: Path, snippet_sources: Path | None = None) -> dict[str, dict]:
    ids = {p.paper_id for p in papers}
    require(ids and len(ids) == len(papers), "论文列表为空或存在重复 ID")
    sources = by_id(path)
    _match_ids(ids, sources, path.name)
    if snippet_sources is not None:
        _merge_extracted(sources, snippet_sources)
    for p in papers:
        pid = p.paper_id
        row = sources[pid]
        require(Paper.from_mapping(p.to_mapping()) == p, f"{pid} 不符合标准 Paper 格式")
        require(row.get("kind", "paper") == "paper", f"{pid} kind 不是 paper")
        for key, expected in (("title", p.title), ("year", p.year), ("cites", list(p.cites))):
            require(
                key in row and row[key] == expected and type(row[key]) is type(expected),
                f"{pid} {key} 与 Paper 不一致",
            )
        require(_evidence(row.get("evidence")), f"{pid} 缺少 evidence 或仅有占位符")
        _url(row.get("source_url"), f"{pid} source_url")
        url = urlsplit(row["source_url"])
        if p.arxiv_id and url.hostname in ("arxiv.org", "www.arxiv.org"):
            identifier = re.escape(p.arxiv_id)
            if not re.search(r"v\d+$", p.arxiv_id):
                identifier += r"(?:v\d+)?"
            require(
                re.fullmatch(rf"/(?:abs|pdf|html)/{identifier}(?:\.pdf)?/?", url.path),
                f"{pid} source_url 与 arxiv_id 不符",
            )
        missing = set(p.cites) - ids
        require(not missing, f"{pid} cites 引用了库外 ID {sorted(missing)}")
        if p.cites or "citation_source" in row or "citation_evidence" in row:
            _url(row.get("citation_source"), f"{pid} citation_source")
            require(_evidence(row.get("citation_evidence")), f"{pid} 缺少 citation_evidence 或仅有占位符")
        _check_snippets(p, row)
    return sources


def _trusted_example(paper: Paper) -> dict:
    """Match a reported test to the trusted local function, including the exact source."""
    pid = paper.paper_id
    fn = snippets.EXAMPLES.get(pid)
    require(fn is not None, f"{pid} 无对应的受信任示例")
    code = inspect.getsource(fn).strip()
    require(
        any(s.name == fn.__name__ and s.code == code for s in paper.code_snippets),
        f"{pid} 受信任示例名或内容不符",
    )
    return {"name": fn.__name__, "sha256": _sha(code), "checks": dict.fromkeys(_TESTS, "pass")}


def _review(p: Paper, version: str | None) -> dict:
    digest = DigestWriter().write(p, []).text
    full = DigestWriter(max_tokens=10**9).write(p, []).text
    checks = {
        "schema": "pass",
        "digest_complete": "pass" if digest == full else "truncated",
        "local_citations": "pass",
        "PV_model_L1": "not_run",
        "PV_training": "not_run",
    }
    names = [s.name for s in p.code_snippets]
    name = names[0] if len(names) == 1 else None
    if version is not None:
        require(_text(version), f"{p.paper_id} 无效的 torch_cpu_test")
        trusted = _trusted_example(p)
        name = trusted["name"]
        checks.update(trusted["checks"])
    elif names:
        checks.update(dict.fromkeys(_TESTS, "not_run"))
    row = {
        "paper_id": p.paper_id,
        "content_hash": p.content_hash(),
        "estimated_tokens": estimate_tokens(digest),
        "status": _AUTO,
        "review_scope": _SCOPE,
        "snippet_name": name,
        "checks": checks,
        "torch_cpu_test": version,
    }
    if len(names) > 1:
        row["snippet_names"] = names
    return row


def _review_hash(paper: Paper, source: dict) -> str:
    """Bind one decision to the exact normalized Paper and the merged source record."""
    return _sha(json.dumps([paper.to_mapping(), source], ensure_ascii=False, sort_keys=True, allow_nan=False))


def _check_approval(paper: Paper, source: dict, review: dict, required: bool) -> None:
    pid = paper.paper_id
    if "human_review" not in review:
        require(not required, f"{pid} 缺少人工复核，请用 review --prepare-approvals 生成待审记录")
        return
    decision = review["human_review"]
    require(isinstance(decision, dict), f"{pid} human_review 应为对象")
    require(decision.get("sha256") == _review_hash(paper, source), f"{pid} 语料或来源已变更，请重新复核")
    if decision.get("status") == "pending" and not required:
        return
    require(decision.get("status") == "approved", f"{pid} 人工复核尚未通过")
    for key in ("reviewer", "notes"):
        require(_evidence(decision.get(key)), f"{pid} 人工复核缺少 {key}")
    try:
        reviewed_at = date.fromisoformat(decision.get("reviewed_at"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{pid} reviewed_at 应为 YYYY-MM-DD") from exc
    require(reviewed_at.isoformat() == decision["reviewed_at"], f"{pid} reviewed_at 应为 YYYY-MM-DD")
    require(reviewed_at <= date.today(), f"{pid} reviewed_at 不能是未来日期")


def validate_metadata(papers: list[Paper], directory: Path, *, require_approval: bool = False) -> dict:
    """Verify consistency of stored rows offline, without rerunning historical tests."""
    sources = _sources(papers, directory / "sources.jsonl")
    reviews = by_id(directory / "reviews.jsonl")
    _match_ids(set(sources), reviews, "reviews.jsonl")
    tested = 0
    for paper in papers:
        pid = paper.paper_id
        actual = reviews[pid]
        expected = _review(paper, actual.get("torch_cpu_test"))
        if actual.get("status") == "pilot_checked":
            # Legacy pilot records carry their own scope. Never write this status.
            require(_text(actual.get("review_scope")), f"{pid} 缺少 review_scope")
            expected["status"] = actual["status"]
            expected["review_scope"] = actual["review_scope"]
        for key, value in expected.items():
            require(
                key in actual and actual[key] == value and type(actual[key]) is type(value),
                f"{pid} reviews.jsonl 的 {key} 不符",
            )
        require(actual.get("snippet_names") == expected.get("snippet_names"), f"{pid} snippet_names 不符")
        _check_approval(paper, sources[pid], actual, require_approval)
        tested += actual["torch_cpu_test"] is not None
    return {
        "papers": len(papers),
        "sources": len(sources),
        "reviews": len(reviews),
        "snippets": sum(len(p.code_snippets) for p in papers),
        "tested_snippets": tested,
    }


def generate_reviews(
    papers: list[Paper],
    sources: Path,
    out: Path,
    examples: dict | None = None,
    *,
    snippet_sources: Path | None = None,
    prepare_approvals: bool = False,
) -> dict:
    """Generate automatic checks, linking only matching validate_examples() results."""
    records = _sources(papers, sources, snippet_sources)
    results = {}
    version = None
    if examples is not None:
        require(isinstance(examples, dict), "示例测试结果格式错误")
        version, results = examples.get("torch_cpu_test"), examples.get("examples")
        require(_text(version) and isinstance(results, dict) and results, "缺少 PyTorch 版本或示例测试记录")
        require(results.keys() <= records.keys(), "示例测试包含当前语料以外的论文")
    rows = []
    for p in papers:
        tested = p.paper_id in results
        if tested:
            require(results[p.paper_id] == _trusted_example(p), f"{p.paper_id} 示例测试记录不符")
        row = _review(p, version if tested else None)
        if prepare_approvals:
            row["human_review"] = {
                "sha256": _review_hash(p, records[p.paper_id]),
                "status": "pending",
                "reviewer": "",
                "reviewed_at": "",
                "notes": "",
            }
        rows.append(row)
    with fresh_directory(out) as stage:
        dump_rows(stage / "sources.jsonl", records.values())
        dump_rows(stage / "reviews.jsonl", rows)
        report = validate_metadata(papers, stage)
    return report


def _run(args: argparse.Namespace) -> int:
    papers = load_papers(args.papers)
    if hasattr(args, "metadata"):
        report = validate_metadata(papers, args.metadata, require_approval=args.require_approval)
    else:
        examples = snippets.validate_examples(papers) if args.test_examples else None
        report = generate_reviews(
            papers,
            args.sources,
            args.out,
            examples,
            snippet_sources=args.snippets,
            prepare_approvals=args.prepare_approvals,
        )
    print(json.dumps(report, ensure_ascii=False))
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    review = subparsers.add_parser("review", help="根据来源清单生成自动检查记录")
    review.add_argument("--sources", type=Path, required=True)
    review.add_argument("--snippets", type=Path, help="可选的 extract-code 输出 metadata/snippets.jsonl")
    review.add_argument("--out", type=Path, required=True, help="新的元数据目录")
    review.add_argument("--test-examples", action="store_true", help="用 PyTorch 验证三个内置示例")
    review.add_argument("--prepare-approvals", action="store_true", help="逐篇生成绑定语料和来源的待审记录")
    check = subparsers.add_parser("check-metadata", help="离线核对来源与检查记录")
    check.add_argument("--metadata", type=Path, required=True)
    check.add_argument("--require-approval", action="store_true", help="逐篇检查正式版所需的人工复核记录")
    for command in (review, check):
        command.add_argument("--papers", type=Path, nargs="+", required=True)
        command.set_defaults(handler=_run)
