"""从冻结语料离线重建两套历史库，在新目录重新测试、打包和比对。"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solarevo_kb import ingest, snippets, vectors  # noqa: E402
from solarevo_kb.builder import build_database, check_database  # noqa: E402
from solarevo_kb.enrich import select_papers  # noqa: E402
from solarevo_kb.environment import runtime  # noqa: E402
from solarevo_kb.files import dump, dump_rows, fresh_directory, load, require, sha256  # noqa: E402
from solarevo_kb.provenance import generate_reviews, validate_metadata  # noqa: E402
from solarevo_kb.release import package, verify_package, verify_zip  # noqa: E402
from solarevo.paper_rag import build_kb, load_papers  # noqa: E402

DATA = ROOT / "data"
ARCHIVE = ROOT / "releases"
CONFIG = ROOT / "configs"
EVAL = ROOT / "evaluation"
REPORTS = ROOT / "reports"
BASELINE = load(CONFIG / "baseline.json")


def run(script, *args, cwd):
    subprocess.run([sys.executable, ROOT / "scripts" / script, *args], cwd=cwd, check=True)


def snapshots():
    # A source checkout has no prebuilt releases. Check any supplied historical bundle in full.
    small = ARCHIVE / "SolarEvo-KB-v0.1.0"
    large = ARCHIVE / "SolarEvo-offline-rag"
    archives = any(p.exists() for root in (small, large) for p in (root, ARCHIVE / (root.name + ".zip")))
    files = {k: v for k, v in BASELINE.items() if archives or not k.startswith("releases/")}
    for file, expected in files.items():
        require(sha256(ROOT / file) == expected, f"冻结基线有变更 {file}")
    if not archives:
        return len(files)
    verify_package(small, ARCHIVE / (small.name + ".zip"))
    verify_zip(large, ARCHIVE / (large.name + ".zip"))
    return len(files)


def compare_db(directory, old):
    new_hash = sha256(directory / "kb/papers.sqlite")
    original_hash = BASELINE[f"releases/{old}/kb/papers.sqlite"]
    return {"sha256": new_hash, "same_bytes": new_hash == original_hash}


def rebuild_catalog(work):
    ingest.collect(CONFIG / "catalog.jsonl", work / "cache")
    ingest.parse(work / "cache", work / "normalized.jsonl")
    run(
        "kb.py",
        "enrich",
        "normalized.jsonl",
        "--config",
        CONFIG / "enrich.json",
        "--out",
        "catalog30/papers/records.jsonl",
        "--report",
        "enrichment.json",
        cwd=work,
    )
    catalog = work / "catalog30"
    papers = load_papers([catalog / "papers"])
    require(len(papers) == 30 and papers == load_papers([DATA / "papers"]), "候选语料解析或标签发生变化")
    run("catalog_sources.py", "--out", catalog / "metadata", cwd=work)
    for filename in ("sources.jsonl", "reviews.jsonl"):
        require(
            sha256(catalog / "metadata" / filename) == sha256(DATA / "catalog30-metadata" / filename),
            f"30 篇来源迁移结果不一致 {filename}",
        )
    validate_metadata(papers, catalog / "metadata")
    if (ARCHIVE / "SolarEvo-offline-rag").exists():
        check_database(catalog / "papers", ARCHIVE / "SolarEvo-offline-rag/kb")
    shutil.copyfile(EVAL / "catalog30.json", catalog / "cases.json")
    build = build_database(catalog / "papers", catalog / "kb")
    dump(catalog / "build.json", build)
    report = check_database(catalog / "papers", catalog / "kb", catalog / "cases.json", strict=True)
    require(report == load(REPORTS / "catalog30.json"), "30 篇检索回归与历史不一致")
    dump(catalog / "verification.json", report)
    run("render_catalog.py", catalog, "--out", catalog / "preview.html", cwd=work)
    require(
        sha256(catalog / "preview.html") == BASELINE["releases/SolarEvo-offline-rag/preview.html"],
        "历史预览与重建不一致",
    )
    return papers, {
        **report["stats"],
        "metadata_matches": True,
        "logical_contents_match": True,
        "retrieval_matches": True,
        "preview_matches": True,
        "database": compare_db(catalog, "SolarEvo-offline-rag"),
    }


def seed(work, pool, cfg):
    ids = cfg["paper_ids"]
    snippets.extract(CONFIG / "snippets.example.json", select_papers(pool, ids), work / "extracted")
    papers = []
    for paper in load_papers([work / "extracted/papers"]):
        note = cfg["snippet_descriptions"].get(paper.paper_id, "")
        digest = paper.digest.replace("\n检查｜", note + "\n检查｜")
        papers.append(replace(paper, digest=digest))
    dest = work / "seed10.jsonl"
    dump_rows(dest, (p.to_mapping() for p in papers))
    require(sha256(dest) == sha256(DATA / "seed10/seed10.jsonl"), "筛选和代码提取结果偏离历史语料")
    cases = load(EVAL / "catalog30.json")
    for case in cases.values():
        case["accept"] = [key for key in case["accept"] if key in ids]
    require(cases == load(EVAL / "seed10.json"), "筛选后的检索用例不一致")
    dump(work / "cases.json", cases)
    validate_metadata(papers, DATA / "metadata")
    if (ARCHIVE / "SolarEvo-KB-v0.1.0").exists():
        check_database(dest, ARCHIVE / "SolarEvo-KB-v0.1.0/kb")
    return papers


def reproduce(work, args):
    env = runtime()
    cfg = load(CONFIG / "seed10.json")
    summary = {
        "runtime": env,
        "upstream_matches": env["solarevo_commit"] == cfg["solarevo_commit"]
        and env["upstream_dirty"] is False,
        "frozen_files_checked": snapshots(),
    }
    if args.require_upstream:
        require(summary["upstream_matches"], "需要干净的基线上游版本 " + cfg["solarevo_commit"])
    pool, summary["catalog30"] = rebuild_catalog(work)
    papers = seed(work, pool, cfg)
    examples = None if args.skip_torch else snippets.validate_examples(papers)
    if examples:
        dump(work / "example_tests.json", examples)
    # The historical human records remain frozen. This run generates only its own automatic checks.
    summary["new_reviews"] = generate_reviews(
        papers,
        DATA / "metadata/sources.jsonl",
        work / "metadata",
        examples,
        snippet_sources=work / "extracted/metadata/snippets.jsonl",
    )
    version = cfg["release_id"]
    rebuilt = version + "-rebuilt"
    summary["new_package"] = package(
        work / "seed10.jsonl",
        work / "cases.json",
        work / "metadata",
        rebuilt,
        work / "release",
        strict=True,
        smoke=not args.skip_smoke,
    )
    name = "SolarEvo-KB-" + version
    root = work / "release" / ("SolarEvo-KB-" + rebuilt)
    for file in ("build.json", "verification.json"):
        require(load(root / "reports" / file) == load(REPORTS / version / file), f"与历史报告不符 {file}")
    if not args.skip_smoke:
        new = load(root / "reports/integration.json")
        old = load(REPORTS / version / "integration.json")
        for item in (new, old):
            item.pop("sqlite_version", None)
        require(new == old, "模拟实验与历史报告不符")
    # Rebuild solely from the new package and prove that re-indexing is idempotent.
    db = work / "roundtrip"
    build_database(root / "data/papers", db)
    second = build_kb([root / "data/papers"], db)
    require(
        second.unchanged == len(papers) and not (second.added or second.updated or second.removed),
        "重复建库未通过幂等检查",
    )
    require(
        check_database(root / "data/papers", db, root / "evaluation/cases.json", strict=True)
        == load(REPORTS / version / "verification.json"),
        "从发布包重建的结果不符",
    )
    summary["seed10"] = {
        "corpus_sha256": sha256(work / "seed10.jsonl"),
        "corpus_matches": True,
        "database": compare_db(root, name),
        "retrieval_matches": True,
        "roundtrip_unchanged": second.unchanged,
        "torch_cpu": examples["torch_cpu_test"] if examples else "skipped",
        "mock_episode": "skipped" if args.skip_smoke else "pass",
    }
    if args.with_vectors:
        meta = vectors.generate(papers, work / "vectors")
        build_database(work / "seed10.jsonl", work / "hybrid", work / "vectors")
        hybrid = check_database(work / "seed10.jsonl", work / "hybrid", work / "cases.json")
        dump(work / "hybrid.json", hybrid)
        summary["hybrid"] = {
            "encoder": meta["encoder"],
            "dimension": meta["dimension"],
            **hybrid["stats"],
            "hit_at_1": hybrid["default"]["hit_at_1"],
            "cases": hybrid["default"]["cases"],
        }
    dump(work / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/reproduction", help="请使用尚不存在的目录")
    parser.add_argument("--skip-torch", action="store_true", help="跳过 PyTorch CPU 复验，报告记为未运行")
    parser.add_argument("--skip-smoke", action="store_true", help="跳过依赖 SolarEvo 测试夹具的模拟 episode")
    parser.add_argument("--with-vectors", action="store_true", help="额外创建独立的 TF-IDF 混合检索实验库")
    parser.add_argument("--require-upstream", action="store_true", help="要求上游提交与基线一致且源码无改动")
    args = parser.parse_args()
    try:
        with fresh_directory(args.out) as work:
            result = reproduce(work, args)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    for key in ("catalog30", "seed10"):
        if not result[key]["database"]["same_bytes"]:
            print(f"{key} 清单和检索一致，SQLite 字节不同，请检查构建环境。")
    print(f"复现通过。报告位于 {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
