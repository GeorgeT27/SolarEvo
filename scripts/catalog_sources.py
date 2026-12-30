"""离线迁移 30 篇候选论文的手工来源笔记。保留原摘记与行号，不推断新的引用。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import urldefrag

if TYPE_CHECKING:
    from solarevo.paper_rag import Paper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarevo_kb import ROOT
from solarevo_kb.files import dump_rows, require
from solarevo_kb.provenance import generate_reviews

LINK = re.compile(r"\[([^\]]+)\]\((https://[^)]+)\)")
CODE = re.compile(r"`([a-z0-9_]+)`")


def read_notes(path: Path) -> dict[str, dict]:
    """Read the three historical layouts, not arbitrary Markdown."""
    rows = {}
    active = None
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        location = f"data/references/{path.name}#L{number}"
        if not line:
            continue
        if path.stem == "methods":
            if line.startswith("- `"):
                match = CODE.match(line, 2)
                require(match, f"{location} 缺少方法 ID")
                active = match[1]
            elif line.startswith("- ["):
                # A separate bibliography at the end of methods.md.
                active = line[3:].split("，", 1)[0]
                require(active in rows, f"{location} 无法匹配引用方 {active}")
            else:
                continue
        elif line.startswith("## "):
            left, sep, right = line[3:].partition(" · ")
            require(sep, f"{location} 无法识别章节标题")
            active = left if path.stem == "solar" else right.strip("`")
            require(active not in rows, f"{location} 重复章节 {active}")
            continue
        elif active is None:
            continue

        link = LINK.search(line)
        if active not in rows or line.startswith("- `"):
            require(active not in rows and link, f"{location} 来源重复或缺少链接")
            label, url = link.groups()
            tail = line[link.end() :].strip()
            if path.stem == "solar":
                # The MDPI link labels contain authors, venue and year, not the paper title.
                year = re.search(r"，(\d{4})，", label)
                title = None
            else:
                year = re.match(r"（(\d{4})）", tail)
                title = label
                if year:
                    tail = tail[year.end() :].strip()
            require(year, f"{location} 缺少年份")
            rows[active] = {
                "title_in_notes": title,
                "year": int(year[1]),
                "source_url": url,
                "source_note": location,
                "evidence": tail,
                "evidence_note": location,
            }
            continue

        row = rows[active]
        if not row["evidence"]:
            # The body of forecasting.md is one paragraph. Autoformer's reference is inline.
            require(link and path.stem == "forecasting", f"{location} 未找到正文依据")
            body, marker, citation = line.partition("会议版参考文献")
            row.update(evidence=body.strip(), evidence_note=location)
            if not marker:
                continue
            line = marker + citation
            link = None
        elif path.stem == "solar" and "参考文献" not in line:
            # The other paragraphs describe proposed SolarEvo experiments.
            continue

        require("citation_evidence" not in row and CODE.search(line), f"{location} 引用证据重复或不完整")
        if link:
            citation_url = link[2]
        else:
            # The conference article link points to the method, not the bibliography page.
            article = LINK.search(row["evidence"])
            citation_url = urldefrag(article[2]).url if article else row["source_url"]
        row.update(
            citation_source=citation_url, citation_evidence=line.removeprefix("- "), citation_note=location
        )
    return rows


def sources_for(papers: list[Paper], notes: Path) -> list[dict]:
    rows = read_notes(notes)
    require(rows.keys() == {p.paper_id for p in papers}, f"{notes.name} 与语料 ID 不匹配")
    result = []
    for p in papers:
        row = rows[p.paper_id]
        title = row.pop("title_in_notes")
        require(title in (None, p.title) and p.year == row["year"], f"{p.paper_id} 标题或年份不符")
        cited = CODE.findall(row.get("citation_evidence", ""))
        require(cited == list(p.cites), f"{p.paper_id} 引用与笔记不符 {cited} / {list(p.cites)}")
        result.append({"paper_id": p.paper_id, "kind": "paper", "title": p.title, **row, "cites": cited})
    return result


def migrate(data: Path, out: Path) -> dict:
    from solarevo.paper_rag import load_papers

    papers = []
    rows = []
    for source in sorted((data / "papers").glob("*.jsonl")):
        batch = load_papers([source])
        rows.extend(sources_for(batch, data / "references" / f"{source.stem}.md"))
        papers.extend(batch)
    edges = sum(len(p.cites) for p in papers)
    require(len(papers) == 30 and edges == 55, "此迁移仅适用于 30 篇、55 条引用的历史语料")
    with TemporaryDirectory() as tmp:
        source_file = Path(tmp) / "sources.jsonl"
        dump_rows(source_file, rows)
        report = generate_reviews(papers, source_file, out)
    return {**report, "edges": edges}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新的元数据目录")
    args = parser.parse_args()
    try:
        print(json.dumps(migrate(ROOT / "data", args.out), ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
