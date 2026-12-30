"""离线验收和查询示例。在 SolarEvo 仓库根目录用 PYTHONPATH=. python /path/to/verify.py。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import PaSaHints, build_kb, load_hint_source, load_papers
from solarevo.paper_rag.dense import PAPER_VECTORS, SYMPTOM_VECTORS
from solarevo.paper_rag.hints import estimate_tokens
from solarevo.paper_rag.queries import rule_queries
from solarevo.paper_rag.textnorm import fts_text

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_bundle(kb):
    """Detect a broken package before SolarEvo can silently fall back to text search."""
    kb = Path(kb).resolve()
    manifest = kb.parent / "manifest.json"
    if kb.name != "kb" or not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf8"))
    if data.get("name") != "SolarEvo-KB":
        return None
    listed = [row for row in data["files"] if row["path"].startswith("kb/")]
    expected = {row["path"][3:]: row["sha256"] for row in listed}
    names = {path.name for path in kb.iterdir() if path.name != "paper_outcomes.jsonl"}
    require(
        len(listed) == len(expected) and "papers.sqlite" in names and names == expected.keys(),
        "发布包 kb/ 文件集合不符，可能丢失向量文件",
    )
    for name, fingerprint in expected.items():
        path = kb / name
        require(path.is_file() and not path.is_symlink(), f"无效的发布文件 {name}")
        with path.open("rb") as file:
            require(
                hashlib.file_digest(file, "sha256").hexdigest() == fingerprint, f"发布库文件校验失败 {name}"
            )
    return data["counts"]


def request(source, symptoms, trigger="start"):
    hint = source.request(trigger, symptoms)
    return [item["id"] for item in hint.meta["items"]] if hint else []


def check_index(kb, papers):
    """Physical integrity alone cannot detect stale search text or duplicate FTS rows."""
    uri = (kb.directory / "papers.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite 完整性检查失败")
        stored = {r[0]: r[1:] for r in db.execute("SELECT paper_id, title, year, content_hash FROM papers")}
        require(
            stored == {k: (p.title, p.year, p.content_hash()) for k, p in papers.items()}, "主表或指纹不一致"
        )
        edges = set(db.execute("SELECT src,dst FROM citation_edges"))
        require(edges == {(k, d) for k, p in papers.items() for d in p.cites}, "引文边与源记录不一致")
        digests = dict(db.execute("SELECT paper_id,text FROM digests"))
        require(digests == {k: p.digest for k, p in papers.items() if p.digest}, "预写摘要与源记录不一致")
        seen = set()
        for key, *columns in db.execute("SELECT paper_id,title,abstract,method,extra,tags FROM papers_fts"):
            require(key in papers and key not in seen, f"{key} 多余或重复的全文索引")
            seen.add(key)
            p = papers[key]
            extra = "\n".join([p.experiments_text, *(snippet.name for snippet in p.code_snippets)])
            tags = " ".join(tag.value for tag in (*p.symptoms, *p.regions))
            expected = [fts_text(value) for value in [p.title, p.abstract, p.method_text, extra, tags]]
            require(columns == expected, f"{key} 全文索引内容过期")
        require(seen == set(papers), "缺失全文索引")


def check_records(source, papers, *, strict=False):
    kb = source.kb
    require(set(kb.ids()) == set(papers), "索引与语料的 ID 不一致，请在新目录重建。")
    check_index(kb, papers)
    sizes = []
    for key, paper in papers.items():
        require(kb.get(key) == paper, f"{key} 的索引记录与源文件不同")
        require(set(kb.cites(key)) == set(paper.cites), f"{key} 存在缺失引用")
        require(all(key in kb.cited_by(dst) for dst in paper.cites), f"{key} 的反向引用有误")
        digest = source.digests.write(paper, paper.symptoms)
        if strict:
            rows = paper.digest.splitlines()
            require(
                len(rows) == 3
                and all(s.startswith(p) for s, p in zip(rows, ("机制｜", "试验｜", "检查｜"), strict=True)),
                f"{key} 的摘要不符合首版三行约定",
            )
        if paper.digest:
            require(
                digest.source == "stored" and digest.text.endswith(paper.digest), f"{key} 摘要有截断或未入库"
            )
        sizes.append(estimate_tokens(digest.text))
    if strict:
        require(kb.stats()["dangling_edges"] == 0, "有指向库外的引用")
        require(kb.stats()["digests"] == len(papers), "缺少摘要")
    return {"min": min(sizes), "max": max(sizes)}


def exercise(source, strict=False):
    source.reset()
    require(source.outcome_mode == "off" and source.ledger is None, "需要关闭结果读写")
    require(source.request("start", []) is None, "无症状时不应注入")
    sequence = []
    for trigger, first, second in [
        ("start", Symptom.RAMP_LATE, Symptom.RAMP_AMPLITUDE),
        ("setback", Symptom.OVERFITTING, Symptom.PEAK_BIAS),
        ("saturated", Symptom.DAILY_RESIDUAL, Symptom.REGIME_CONFLICT),
        ("structural_conflict", Symptom.MEAN_BIAS, Symptom.UNUSED_INPUT),
    ]:
        sequence.append(request(source, [first, second], trigger))
    first_three = [key for row in sequence[:3] for key in row]
    require(
        len(set(first_three)) == len(first_three) and all(len(s) <= 2 for s in sequence), "轮次去重检查失败"
    )
    require(sum(bool(s) for s in sequence) <= 3, "超过成功检索轮次上限")
    if strict:
        require(len(first_three) == 6 and not sequence[-1], "首版多轮回归检查失败")
    return sequence


def top_two(source):
    result = {}
    for symptom in Symptom:
        source.reset()
        result[symptom.value] = request(source, [symptom])
    return result


def untagged(papers, kb):
    # 去除所有分类标签，保留原文概括、预写摘要、真实引文和项目查询规则。
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "papers.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for paper in papers.values():
                row = dict(paper.to_mapping(), symptoms=[], regions=[])
                print(json.dumps(row, ensure_ascii=False), file=stream)
        directory = Path(temp) / "untagged"
        # Freeze the vector pairs across both arms. Only BM25 tags are ablated.
        vectors = tuple(kb.directory / f for f in PAPER_VECTORS) if kb.dense is not None else None
        queries = tuple(kb.directory / f for f in SYMPTOM_VECTORS) if kb.symptom_vectors is not None else None
        build_kb([path], directory, embeddings=vectors, symptom_embeddings=queries)
        source = load_hint_source(directory, outcomes="off")
        try:
            return top_two(source)
        finally:
            source.close()


def evaluate(rankings, cases):
    rankings = {k: rankings[k] for k in cases}
    metrics = {
        "cases": len(cases),
        "hit_at_1": 0,
        "hit_at_2": 0,
        "accepted_slots": 0,
        "total_slots": 2 * len(cases),
        "top2": rankings,
    }
    for s, ids in rankings.items():
        allowed = set(cases[s]["accept"])
        metrics["hit_at_1"] += int(bool(ids) and ids[0] in allowed)
        metrics["hit_at_2"] += int(bool(allowed.intersection(ids)))
        metrics["accepted_slots"] += len(allowed.intersection(ids))
    return metrics


def graph_usage(source):
    kb = source.kb
    isolated = [i for i in kb.ids() if not kb.cites(i) and not kb.cited_by(i)]
    expanded, selected = {}, {}
    for symptom in Symptom:
        source.reset()
        rows = source.crawler.crawl(rule_queries(symptom), [], symptom)
        expanded[symptom.value] = sum(row.hop == 2 for row in rows)
        hints = source.request("start", [symptom])
        selected[symptom.value] = (
            [item["id"] for item in hints.meta["items"] if item["hop"] == 2] if hints else []
        )
    print(
        f"没有库内引文连接的论文 {len(isolated)} 篇，进入前两位的二跳结果共 {sum(map(len, selected.values()))} 项"
    )
    return {"isolated": isolated, "hop2_count": expanded, "hop2_in_top2": selected}


def verify(source, paper_dir, cases_path, strict=False):
    papers = {p.paper_id: p for p in load_papers([paper_dir])}
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    allowed = {s.value for s in Symptom}
    require(isinstance(cases, dict) and 0 < len(cases) and set(cases) <= allowed, "用例为空或存在未知症状")
    if strict:
        require(set(cases) == allowed, "首版用例须覆盖全部诊断")
    for s, case in cases.items():
        require(
            isinstance(case, dict)
            and isinstance(case.get("accept"), list)
            and case["accept"]
            and set(case["accept"]).issubset(papers),
            f"{s} 的候选名单引用了库外文件",
        )
    size_range = check_records(source, papers, strict=strict)
    normal = evaluate(top_two(source), cases)
    no_tags = evaluate(untagged(papers, source.kb), cases)
    rounds = exercise(source, strict=strict)
    for s in cases:
        print(f"{s:18} {', '.join(normal['top2'][s]):43} 去标签后 {', '.join(no_tags['top2'][s]) or '无'}")
    for label, result in (("默认", normal), ("去标签", no_tags)):
        print(
            f"{label}  Top-1 命中 {result['hit_at_1']}/{len(cases)}  Top-2 至少一项 {result['hit_at_2']}/{len(cases)}"
            f"  符合预设的结果数 {result['accepted_slots']}/{result['total_slots']}"
        )
    print("由既有候选集筛选的回归检查，仅测试已给定症状下的召回，不代表独立评测或实站预测收益。")
    return {
        "stats": source.kb.stats(),
        "estimated_digest_tokens": size_range,
        "outcomes": source.outcome_mode,
        "default": normal,
        "without_tags": no_tags,
        "graph": graph_usage(source),
        "four_requests": rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", type=Path, default=ROOT / "kb", help="含 papers.sqlite 的目录")
    parser.add_argument(
        "--symptom", choices=[s.value for s in Symptom], nargs="+", help="只查看一次实际检索，不运行验收"
    )
    parser.add_argument("--report", type=Path, help="保存验收结果 JSON，不写入知识库")
    parser.add_argument("--papers", type=Path, default=ROOT / "data" / "papers")
    parser.add_argument("--cases", type=Path, default=ROOT / "evaluation" / "cases.json")
    args = parser.parse_args()
    if args.report and args.symptom:
        parser.error("--report 需要运行全套验收，不能与 --symptom 同用")
    counts = check_bundle(args.kb)
    source = load_hint_source(args.kb, outcomes="off")
    require(isinstance(source, PaSaHints), "请传入已建库的 kb/ 目录")
    try:
        if counts is not None:
            require(all(counts[key] == n for key, n in source.kb.stats().items()), "实际加载数量与清单不符")
        if args.symptom:
            hint = source.request("start", [Symptom(s) for s in args.symptom])
            if hint:
                print(", ".join(item["id"] for item in hint.meta["items"]))
                print(hint.text)
            else:
                print("没有候选")
            return
        report = verify(source, args.papers, args.cases)
        if (
            counts is not None
            and args.kb.resolve() == ROOT / "kb"
            and args.cases.resolve() == ROOT / "evaluation" / "cases.json"
        ):
            saved = json.loads((ROOT / "reports" / "verification.json").read_text(encoding="utf8"))
            require(saved == report, "复测排名或统计与随包结果不符")
        if args.report:
            require(not args.report.exists(), "请为报告指定新路径")
            args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        require(
            report["default"]["hit_at_2"] == report["default"]["cases"],
            "存在未命中预设候选的症状，请查看报告",
        )
    finally:
        source.close()


if __name__ == "__main__":
    main()
