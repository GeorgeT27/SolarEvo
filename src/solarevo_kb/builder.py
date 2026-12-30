"""Build a new index with the exact schema and reader used by SolarEvo."""

from __future__ import annotations

import json
import shutil
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import PaSaHints, build_kb, load_hint_source, load_papers

from . import vectors, verification
from .files import dump, fresh_directory, require
from .provenance import require_curated_digests


@contextmanager
def reader(kb: Path):
    require((kb / "papers.sqlite").is_file(), f"缺少 {kb}/papers.sqlite")
    counts = verification.check_bundle(kb)
    with closing(load_hint_source(kb, outcomes="off")) as source:
        require(isinstance(source, PaSaHints) and source.ledger is None, "未能以只读方式打开 PaSa 库")
        if counts is not None:
            require(all(counts.get(k) == v for k, v in source.kb.stats().items()), "实际加载数量与清单不符")
        yield source


def check_database(paper_dir: Path, kb: Path, cases: Path | None = None, *, strict=False) -> dict:
    require(not strict or cases is not None, "--strict 必须同时提供 --cases")
    papers = load_papers([paper_dir])
    require(papers, "语料为空")
    if strict:
        require_curated_digests(papers)
    if any((kb / file).exists() for file in (*vectors.FILES, vectors.MANIFEST)):
        vectors.validate_vectors(papers, kb)
    with reader(kb) as source:
        if cases is not None:
            return verification.verify(source, paper_dir, cases, strict=strict)
        sizes = verification.check_records(source, {p.paper_id: p for p in papers}, strict=strict)
        return {"stats": source.kb.stats(), "estimated_digest_tokens": sizes, "outcomes": source.outcome_mode}


def build_database(paper_dir: Path, kb: Path, vector_dir: Path | None = None) -> dict:
    with fresh_directory(kb) as stage:
        if vector_dir:
            vectors.validate_vectors(load_papers([paper_dir]), vector_dir)
            for name in (*vectors.FILES, vectors.MANIFEST):
                shutil.copyfile(vector_dir / name, stage / name)
        # SolarEvo reads the two pairs already in stage. Re-encoding would change their hashes.
        report = build_kb([paper_dir], stage)
        check_database(paper_dir, stage)
    return {"out": kb.name, **asdict(report)}


def require_hits(report):
    metrics = report["default"]
    require(metrics["cases"] == metrics["hit_at_2"], "有症状的前两名均未命中预设候选")


def _check(args):
    if args.report:
        require(not args.report.exists() and not args.report.is_symlink(), "请指定新报告路径")
    report = check_database(args.papers, args.kb, args.cases, strict=args.strict)
    if args.report:
        dump(args.report, report)
    print(json.dumps(report["stats"], ensure_ascii=False))
    if args.cases:
        require_hits(report)


def _query(args):
    with reader(args.kb) as source:
        hint = source.request("start", [Symptom(s) for s in args.symptom])
        if hint:
            print(", ".join(item["id"] for item in hint.meta["items"]))
            print(hint.text)
        else:
            print("没有候选")


def register(subparsers):
    build = subparsers.add_parser("build", help="从单个文件或语料目录构建新库")
    build.add_argument("papers", type=Path)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--vectors", type=Path)
    build.set_defaults(handler=lambda a: print(json.dumps(build_database(a.papers, a.out, a.vectors))))
    checks = subparsers.add_parser("check", help="交叉检查源记录、数据库及可选的检索用例")
    checks.add_argument("--papers", type=Path, required=True)
    checks.add_argument("--kb", type=Path, required=True)
    checks.add_argument("--cases", type=Path)
    checks.add_argument("--strict", action="store_true", help="额外执行首版摘要、图及多轮检索约束")
    checks.add_argument("--report", type=Path)
    checks.set_defaults(handler=_check)
    query = subparsers.add_parser("query", help="只读执行一次症状查询")
    query.add_argument("--kb", type=Path, required=True)
    query.add_argument("--symptom", nargs="+", choices=[s.value for s in Symptom], required=True)
    query.set_defaults(handler=_query)
