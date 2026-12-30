"""Rebuild the tuning pilot from frozen evidence, optionally replaying PDF extraction first."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solarevo_kb import ingest, verification  # noqa: E402
from solarevo_kb.builder import build_database, check_database, reader  # noqa: E402
from solarevo_kb.files import by_id, dump, dump_rows, fresh_directory, load, require, sha256  # noqa: E402
from solarevo_kb.provenance import generate_reviews, require_curated_digests, validate_metadata  # noqa: E402
from solarevo_kb.release import package, verify_package  # noqa: E402
from solarevo.paper_rag import Paper, build_kb, load_papers  # noqa: E402

DISCOVERY = ROOT / "reports/arxiv-20261228"
REPORTS = ROOT / "reports/tuning12"
DATA = ROOT / "data/tuning12"
EVAL = ROOT / "evaluation"
VERSION = "v0.2.0-tuning12-rc1"
NAME = "SolarEvo-KB-" + VERSION


def select():
    manifest = by_id(DISCOVERY / "new.jsonl")
    impact = by_id(REPORTS / "impact.jsonl")
    lock = load(DATA / "pdf-lock.json")
    notes = load(DATA / "curation.json")
    require(len(manifest) == 83 and manifest.keys() == impact.keys(), "候选与快照不符")
    require(len({w["openalex"] for w in impact.values()}) == 83, "OpenAlex 记录重复")
    require(len(notes) == 12 and notes.keys() == lock.keys(), "选取记录和 PDF 清单不符")
    chosen = {}
    for pid, row in manifest.items():
        item = impact[pid]
        aid = row["arxiv_id"]
        require(aid == item["arxiv_id"] and row["title"] == item["title"], f"{pid} 来源变化")
        pool = [v["cited_by_count"] for v in impact.values() if v["domain"] == item["domain"]]
        rank = 1 + sum(count > item["cited_by_count"] for count in pool)
        require(item["domain_n"] == len(pool) and rank == item["rank"], f"{pid} 排位不符")
        if aid in notes:
            require(
                item["openalex"] and item["is_retracted"] is False and rank * 3 <= len(pool),
                f"{pid} 筛选不通过",
            )
            chosen[aid] = dict(row, sha256=lock[aid])
    require(chosen.keys() == notes.keys(), "存在库外论文")
    return [chosen[aid] for aid in notes]


def extract(work, selected, pdf_dir, online):
    # Avoid sending any local files or user-supplied URLs to the network.
    rows = []
    for row in selected:
        if pdf_dir:
            file = pdf_dir.resolve() / (row["arxiv_id"] + ".pdf")
            rows.append(dict(row, path=str(file)))
        else:
            rows.append(row)
    local = work / "raw-input.jsonl"
    dump_rows(local, rows)
    ingest.collect(local, work / "cache", arxiv_pdf=online, online=online)
    ingest.parse(work / "cache", work / "parsed.jsonl")
    subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/kb.py",
            "enrich",
            "parsed.jsonl",
            "--out",
            "drafts.jsonl",
            "--report",
            "enrichment.json",
            "--config",
            ROOT / "configs/enrich.json",
        ],
        cwd=work,
        check=True,
    )
    drafts = by_id(work / "drafts.jsonl")
    require(set(drafts) == {x["paper_id"] for x in selected}, "草稿 ID 不符")
    audit = {}
    for item in selected:
        pid = item["paper_id"]
        d = drafts[pid]
        require(all(d[key] == item[key] for key in ("arxiv_id", "title", "year")), f"{pid} 元数据不符")
        audit[pid] = {
            "sha256": item["sha256"],
            "method_chars": len(d["method_text"]),
            "experiments_chars": len(d["experiments_text"]),
            "draft_symptoms": d["symptoms"],
            "final_text": "editorial_summary_from_pinned_pdf",
        }
    dump(work / "extraction.json", audit)


def curate(work, selected):
    notes = load(DATA / "curation.json")
    metrics = by_id(REPORTS / "impact.jsonl")
    discovery = load(DISCOVERY / "report.json")["papers"]
    papers, sources = [], []
    for item in selected:
        aid, pid = item["arxiv_id"], item["paper_id"]
        note = notes[aid]
        impact = metrics[pid]
        pdf_url = "https://arxiv.org/pdf/" + aid
        data = {k: item[k] for k in ("paper_id", "arxiv_id", "title", "year")}
        data.update(
            {
                k: note[k]
                for k in ("abstract", "method_text", "experiments_text", "digest", "symptoms", "regions")
            }
        )
        p = Paper.from_mapping(dict(data, cites=note.get("cites", [])))
        papers.append(p)
        record = {
            "paper_id": pid,
            "kind": "paper",
            "title": p.title,
            "year": p.year,
            "year_basis": "arXiv 首次提交",
            "authors": discovery[pid]["authors"],
            "domain": impact["domain"],
            "topic": note["topic"],
            "revision": aid,
            "source_url": item["source_url"],
            "pdf_url": pdf_url,
            "pdf_sha256": item["sha256"],
            "venue": note["venue"],
            "venue_url": note.get("venue_url", impact["doi"]),
            "evidence": note["evidence"],
            "cites": list(p.cites),
            "impact": {
                k: impact[k]
                for k in (
                    "openalex",
                    "doi",
                    "year",
                    "retrieved_at",
                    "updated_date",
                    "cited_by_count",
                    "percentile",
                    "fwci",
                    "rank",
                    "domain_n",
                    "is_retracted",
                )
            },
            "scope": "机器核对版本及原文后编写的概括。试验为迁移建议，未做人工签核或实站验证。",
        }
        if p.cites:
            record.update(
                citation_source=pdf_url + "#page=" + str(note["citation_page"]),
                citation_evidence=note["citation_evidence"],
            )
        sources.append(record)
    require_curated_digests(papers)
    dump_rows(work / "papers/papers.jsonl", (p.to_mapping() for p in papers))
    dump_rows(work / "sources.jsonl", sources)
    generate_reviews(papers, work / "sources.jsonl", work / "metadata", prepare_approvals=True)
    return papers


def inspect_kb(work, tests):
    kb = work / "kb"
    build_database(work / "papers", kb)
    report = check_database(work / "papers", kb, work / "cases.json")
    dump(work / "verification.json", report)
    topics = []
    with reader(kb) as hints:
        probes = {k: v for k, v in verification.top_two(hints).items() if k in tests["unjudged"]}
        for case in tests["topics"]:
            results = [pid for pid, _ in hints.kb.search(case["terms"], limit=2)]
            topics.append(dict(case, top2=results, hit=bool(set(results) & set(case["accept"]))))
    dump(work / "queries.json", {"unjudged": probes, "fts_topics": topics})
    return {
        "topics_hit_at_2": sum(c["hit"] for c in topics),
        "topics": len(topics),
        "unjudged_with_results": sum(bool(ids) for ids in probes.values()),
        "symptoms": {
            k: {f: report[k][f] for f in ("cases", "hit_at_1", "hit_at_2")}
            for k in ("default", "without_tags")
        },
    }


def combined_check(work, tests):
    """Run a separate full-symptom regression retaining all original answers."""
    path = work / "combined"
    merged = load_papers([ROOT / "data/seed10", work / "papers"])
    cases = load(EVAL / "seed10.json")
    for k, answers in tests["symptoms"].items():
        cases[k]["accept"].extend(answers)
    dump_rows(path / "papers.jsonl", (p.to_mapping() for p in merged))
    dump(path / "cases.json", cases)
    build_database(path / "papers.jsonl", path / "kb")
    report = check_database(path / "papers.jsonl", path / "kb", path / "cases.json", strict=True)
    dump(path / "verification.json", report)
    original = verification.evaluate(report["default"]["top2"], load(EVAL / "seed10.json"))
    dump(path / "original_answers.json", original)
    return report["default"]["hit_at_2"]


def run(args, work):
    selected = select()
    dump_rows(work / "selected.jsonl", selected)
    if args.pdf_dir or args.online:
        extract(work, selected, args.pdf_dir, args.online)
    papers = curate(work, selected)
    tests = load(EVAL / "tuning12.json")
    original = load(EVAL / "seed10.json")
    require(
        set(tests["symptoms"]).isdisjoint(tests["unjudged"])
        and set(tests["symptoms"]) | set(tests["unjudged"]) == set(original),
        "验收集划分不完整",
    )
    dump(work / "cases.json", {k: dict(original[k], accept=a) for k, a in tests["symptoms"].items()})
    summary = inspect_kb(work, tests)
    summary["combined_hit_at_2_of_11"] = combined_check(work, tests)
    if args.inspect_only:
        dump(work / "summary.json", summary)
        return
    info = package(
        work / "papers", work / "cases.json", work / "metadata", VERSION, work / "release", smoke=True
    )
    root = work / "release" / NAME
    require(verify_package(root, root.parent / (NAME + ".zip")) == info, "ZIP 复核失败")
    require(
        load(root / "reports/verification.json") == load(work / "verification.json"), "打包后检索报告变化"
    )
    meta = validate_metadata(papers, root / "data/metadata")
    decisions = by_id(root / "data/metadata/reviews.jsonl")
    require(all(x["human_review"]["status"] == "pending" for x in decisions.values()), "自动流程不能代为审批")
    temporary = work / "roundtrip"
    build_database(root / "data/papers", temporary)
    second = build_kb([root / "data/papers"], temporary)
    require(
        second.unchanged == len(papers) and not (second.added or second.updated or second.removed),
        "重复建库不幂等",
    )
    require(
        check_database(root / "data/papers", temporary, work / "cases.json")
        == load(work / "verification.json"),
        "回读排名不符",
    )
    summary.update(
        package=info,
        metadata=meta,
        pending=len(decisions),
        roundtrip_unchanged=second.unchanged,
        pdf_replay=bool(args.pdf_dir or args.online),
        database_sha256=sha256(root / "kb/papers.sqlite"),
        training="not_run",
    )
    dump(work / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    raw = cli.add_mutually_exclusive_group()
    raw.add_argument("--pdf-dir", type=Path, help="本地已核对的 <arxiv_id>.pdf 目录")
    raw.add_argument("--online", action="store_true", help="按固定版本及指纹下载原文")
    cli.add_argument("--inspect-only", action="store_true", help="只检查检索和对照，不生成候选包")
    args = cli.parse_args()
    with fresh_directory(args.out) as stage:
        run(args, stage)
    print(f"完成，见 {args.out / 'summary.json'}")
