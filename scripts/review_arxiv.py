"""Compare an arXiv discovery snapshot to a local catalog, without changing either."""

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarevo_kb.enrich import _arxiv, _normalize
from solarevo_kb.files import by_id, dump_rows, fresh_directory, load, require
from solarevo.paper_rag import load_papers

LABEL = {"time_series": "时序", "photovoltaic": "光伏", "deep_learning_tuning": "深度学习调参"}
REASONS = {"withdrawal_notice": "撤回提示", "missing_text": "缺少正文或标题", "outside_domains": "未命中领域"}


def review(run: Path, catalog: Path, out: Path):
    report = load(run / "report.json")
    require(report["source"] == "arXiv", "需要 arXiv 检索报告")
    records = report["papers"]
    rows = by_id(run / "manifest.jsonl")
    require(
        rows.keys() == {key for key, row in records.items() if row["status"] == "candidate"},
        "报告与候选清单不一致",
    )
    papers = load_papers([catalog])
    ids = {_arxiv(p.arxiv_id): p.paper_id for p in papers if p.arxiv_id}
    titles = {_normalize(p.title): p.paper_id for p in papers}
    new, sections, totals = [], [], []
    for domain, count in report["fetched"].items():
        name = LABEL.get(domain, domain)
        items = [(k, r) for k, r in records.items() if next(iter(r["retrieved_by"])) == domain]
        existing = added = 0
        sections += [
            f"## {name}",
            "",
            "| 原排名 | 年份 | 论文与 arXiv 链接 | 匹配方向 | 对照结果 |",
            "|---:|---:|---|---|---|",
        ]
        for key, info in items:
            url = info["source_url"]
            title = re.sub(r"([\\|\[\]<>])", r"\\\1", info["title"])
            domains = "、".join(LABEL.get(k, k) for k in info["domains"]) or "—"
            reason = REASONS.get(info["status"])
            if key in rows:
                row = rows[key]
                require(
                    all(row[k] == info[k] for k in ("arxiv_id", "source_url", "title")), f"{key} 记录不一致"
                )
                prior = ids.get(_arxiv(row["arxiv_id"])) or titles.get(_normalize(row["title"]))
                if prior:
                    reason = f"已有 `{prior}`"
                    existing += 1
                else:
                    reason = "新增候选"
                    new.append(row)
                    added += 1
            rank = info["retrieved_by"][domain]
            sections.append(f"| {rank} | {info['year'] or '—'} | [{title}]({url}) | {domains} | {reason} |")
        sections.append("")
        totals.append(f"| {name} | {count} | {len(items)} | {existing + added} | {existing} | {added} |")
    head = [
        f"# arXiv 文献初筛 · {report['retrieved_at'][:10]}",
        "",
        f"共返回 {sum(report['fetched'].values())} 条，按 arXiv 编号去重后 {len(records)} 篇，"
        f"通过初筛 {len(rows)} 篇。与本地 {len(papers)} 篇语料对照后，新增候选 **{len(new)} 篇**。",
        "",
        "[仅新增的采集清单](new.jsonl) · [全部通过初筛的记录](manifest.jsonl) · [检索式、作者与命中依据](report.json)",
        "",
        "| 首次检索方向 | 返回 | 去重 | 初筛通过 | 库中已有 | 新增候选 |",
        "|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "按首次返回该论文的检索方向分组，同一论文只列一次。原排名是该次 arXiv 相关性排序，"
        "匹配方向可以有多项。库中已有指忽略版本的 arXiv 编号或规范化标题匹配。",
        "",
        "仅检索标题和摘要等元数据。尚未独立核验同行评议、引用次数、实验条件或方法可迁移性。",
        "",
        "Thank you to arXiv for use of its open access interoperability.",
        "",
    ]
    with fresh_directory(out) as stage:
        for file in ("report.json", "manifest.jsonl"):
            shutil.copyfile(run / file, stage / file)
        dump_rows(stage / "new.jsonl", new)
        (stage / "README.md").write_text("\n".join(head + sections), encoding="utf8")
    print(f"新增候选 {len(new)} 篇，见 {out / 'README.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="discover --online --provider arxiv 的结果目录")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.run, args.catalog, args.out)
