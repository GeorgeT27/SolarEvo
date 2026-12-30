"""Exercise the real SolarEvo prompt, trace and SFT exporter with local test doubles."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory


def require(ok, message):
    if not ok:
        raise ValueError(message)


def kb_report(kb: Path) -> dict:
    uri = (kb / "papers.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite 完整性检查失败")
        version = db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        require(version == ("1",), f"不支持的数据库版本 {version}")
        counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("papers", "papers_fts", "digests", "citation_edges")
        }
        require(counts["papers"] == counts["papers_fts"] > 0, "主表为空或索引数量不一致")
        tags = Counter(
            symptom
            for (row,) in db.execute("SELECT data FROM papers ORDER BY rowid")
            for symptom in json.loads(row)["symptoms"]
        )
    return {
        "integrity_check": "ok",
        "sqlite_version": sqlite3.sqlite_version,
        "schema_version": int(version[0]),
        "counts": counts,
        "tag_counts": dict(tags),
    }


def check_result(record: dict, samples: list, symptom: str) -> dict:
    segment = record["segments"][0]
    meta = segment.get("external_hints_meta", {})
    require(meta.get("source") == "pasa" and meta.get("trigger") == "start", "轨迹缺少初始 PaSa 提示")
    require(meta.get("symptoms") == [symptom], f"预期症状 {symptom}，实际为 {meta.get('symptoms')}")
    items = meta["items"]
    require(len(items) == 2 and len({i["id"] for i in items}) == 2, f"{symptom} 需要两个不同候选")
    prompt = segment["messages"][1]["content"]
    require("<external_hints>" in prompt and "</external_hints>" in prompt, "原始提示缺少完整外挂区块")
    exported = json.dumps(samples, ensure_ascii=False)
    require(len(samples) == 2, f"应导出两条 SFT 样本，实际为 {len(samples)}")
    require("external_hints" not in exported and "机制｜" not in exported, "SFT 泄漏了提示块")
    for item in items:
        require("# " + item["title"] in prompt, "轨迹标注的论文未出现在原始提示")
        require(item["title"] not in exported, "SFT 泄漏了论文标题")
    return {
        "symptoms": meta["symptoms"],
        "ids": [i["id"] for i in items],
        "stripped_sft_samples": len(samples),
    }


def smoke_episode(kb: Path) -> dict:
    source = Path(os.environ.get("SOLAREVO_ROOT", Path(__file__).resolve().parents[3] / "SolarEvo"))
    source = source.expanduser().resolve()
    require(
        (source / "tests/test_pasa_hints.py").is_file(),
        "找不到 SolarEvo 测试夹具，请设置 SOLAREVO_ROOT 指向包含 tests/ 的源码仓库",
    )
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source), str(source / "tests")]
    from solarevo.paper_rag.dense import PAPER_VECTORS, SYMPTOM_VECTORS
    from solarevo.paper_rag.outcomes import OUTCOMES_FILE
    from test_pasa_hints import TestCommandLine, TestExperienceStripping

    # Use a private workspace even if a future fixture accidentally enables feedback.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("papers.sqlite", *PAPER_VECTORS, *SYMPTOM_VECTORS):
            if (kb / name).is_file():
                shutil.copyfile(kb / name, work / name)
        report = kb_report(work)
        cli = TestCommandLine()
        try:
            cli.setUp()
            code, _, err = cli.run_cli(
                "--enable-sensitivity-probe", "--paper-kb", str(work), "--paper-outcomes", "off"
            )
            require(code == 0, f"模拟运行失败 {err}")
            sft = cli.root / "sft.jsonl"
            code, _, err = cli.cli("export-sft", str(cli.trace), str(sft))
            require(code == 0, f"模拟导出失败 {err}")
            samples = [json.loads(line) for line in sft.read_text(encoding="utf8").splitlines()]
            report["mock_cli"] = check_result(cli.records()[0], samples, "unused_input")
        finally:
            cli.doCleanups()

        episode = TestExperienceStripping()
        try:
            episode.setUp()
            episode.kb_dir = work
            trace = episode.record()
            record = json.loads(trace.read_text(encoding="utf8"))
            ramp = check_result(record, episode.export(trace), "ramp_late")
            items = record["segments"][0]["external_hints_meta"]["items"]
            arxiv_id = next((item["arxiv"] for item in items if item.get("arxiv")), None)
            citation = f"See arXiv {arxiv_id}." if arxiv_id else f"As in {items[0]['title']}."
            cited = episode.export(episode.record(citation))
            require(
                len(cited) == 1 and citation not in json.dumps(cited, ensure_ascii=False),
                "带已展示论文显式引用的样本未按预期过滤",
            )
            report["mock_ramp"] = {**ramp, "explicit_citation_removed": True}
        finally:
            episode.doCleanups()

        require(not (work / OUTCOMES_FILE).exists(), "关闭反馈后仍创建了实验记录")
        report["training"] = "not_run"
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", type=Path, required=True, help="包含 papers.sqlite 的目录")
    parser.add_argument("--out", type=Path, required=True, help="新的 JSON 报告路径")
    args = parser.parse_args()
    try:
        require((args.kb / "papers.sqlite").is_file(), f"未找到 {args.kb / 'papers.sqlite'}")
        report = smoke_episode(args.kb)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        with args.out.open("x", encoding="utf8") as stream:
            stream.write(text)
        print(text, end="")
    except (ImportError, OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
