"""Apply the same domain constraints to local papers, OpenAlex and arXiv searches."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import yaml
from solarevo.paper_rag import load_papers

from . import ROOT, arxiv
from .files import dump, dump_rows, fresh_directory, require


def normalize(text: str) -> str:
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def read_domains(path: Path, names=None) -> dict:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"领域配置 YAML 格式错误 {exc}") from exc
    require(isinstance(config, dict) and set(config) == {"domains"}, "配置顶层只接受 domains")
    rules = config["domains"]
    require(isinstance(rules, dict) and rules, "domains 需要至少一个领域")
    for name, groups in rules.items():
        require(
            isinstance(name, str) and name.strip() and isinstance(groups, list) and groups,
            "每个领域需要名称和至少一组检索词",
        )
        for group in groups:
            require(
                isinstance(group, list)
                and group
                and all(isinstance(t, str) and normalize(t) and '"' not in t for t in group),
                f"{name} 每组检索词应为非空短语列表",
            )
    unknown = set(names or ()) - rules.keys()
    require(not unknown, f"未知领域 {sorted(unknown)}，可选 {list(rules)}")
    return {k: rules[k] for k in names or rules}


def query(groups: list) -> str:
    return " AND ".join("(" + " OR ".join(f'"{term}"' for term in group) + ")" for group in groups)


def match_domains(title: str, abstract: str, rules: dict) -> dict:
    """Every group must match. Do not join a phrase across the title/abstract boundary."""
    fields = {"title": normalize(title), "abstract": normalize(abstract)}
    matches = {}
    for name, groups in rules.items():
        evidence = []
        for group in groups:
            for term in group:
                word = normalize(term)
                pattern = re.escape(word)
                if word.isascii():
                    pattern = rf"(?<![a-z0-9]){pattern}(?![a-z0-9])"
                field = next((key for key, value in fields.items() if re.search(pattern, value)), None)
                if field:
                    evidence.append({"term": term, "field": field})
                    break
            else:
                break
        else:
            matches[name] = evidence
    return matches


def openalex(groups: list, limit: int):
    params = {
        "search.title_and_abstract": query(groups),
        "filter": "type:article|review,has_doi:true",
        "sort": "cited_by_count:desc",
        "per_page": limit,
        "select": "id,title,doi,publication_year,cited_by_count,is_retracted,abstract_inverted_index",
    }
    request = Request("https://api.openalex.org/works?" + urlencode(params))
    if key := os.environ.get("OPENALEX_API_KEY"):
        request.add_unredirected_header("Authorization", "Bearer " + key)
    try:
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
    except HTTPError as exc:
        if exc.code == 429:
            wait = exc.headers.get("Retry-After") if exc.headers else None
            detail = f"（Retry-After {wait}）" if wait else ""
            raise ValueError(
                f"OpenAlex 限流 HTTP 429{detail}，请稍后重试或检查 OPENALEX_API_KEY 及配额"
            ) from exc
        raise ValueError(f"OpenAlex 请求失败 HTTP {exc.code}") from exc
    require(isinstance(data, dict) and isinstance(data.get("results"), list), "OpenAlex 响应缺少 results")
    for work in data["results"]:
        if work.get("is_retracted") or work.get("is_pulled") or not work.get("doi"):
            continue
        index = work.get("abstract_inverted_index") or {}
        tokens = sorted((pos, word) for word, positions in index.items() for pos in positions)
        yield (
            {
                "paper_id": "openalex_" + work["id"].rsplit("/", 1)[-1],
                "title": work.get("title") or "",
                "year": work.get("publication_year"),
                "abstract": " ".join(word for _, word in tokens),
                "source_url": work["doi"],
            },
            work.get("cited_by_count", 0),
        )


def _candidates(args, rules, queries):
    if args.local:
        for paper in load_papers(args.local):
            yield paper.to_mapping(), {}, None, None
    elif args.provider == "arxiv":
        for domain, results in arxiv.search(queries, args.per_domain):
            for rank, (row, details) in enumerate(results, 1):
                yield row, details, domain, rank
    else:
        for domain, groups in rules.items():
            for rank, (row, citations) in enumerate(openalex(groups, args.per_domain), 1):
                yield row, {"cited_by_count": citations}, domain, rank


def _run(args):
    rules = read_domains(args.config, args.domains)
    require(args.online or not args.provider, "--provider 只能与 --online 同用")
    if args.online:
        require(1 <= args.per_domain <= 100, "--per-domain 应在 1 到 100 之间")
    source = "local" if args.local else ("arXiv" if args.provider == "arxiv" else "OpenAlex")
    make_query = arxiv.query if args.provider == "arxiv" else query
    queries = {name: make_query(groups) for name, groups in rules.items()}
    with fresh_directory(args.out) as stage:
        rows, audit, seen = [], {}, {}
        counts = dict.fromkeys(rules, 0)
        fetched = dict.fromkeys(rules, 0)
        for row, details, domain, rank in _candidates(args, rules, queries):
            pid = row["paper_id"]
            # DOI for OpenAlex, version-independent paper ID for arXiv.
            key = row["source_url"].casefold() if source == "OpenAlex" else pid
            if domain:
                fetched[domain] += 1
            if key in seen or pid in audit:
                if domain:
                    audit[seen.get(key, pid)]["retrieved_by"].setdefault(domain, rank)
                continue
            seen[key] = pid
            hits = match_domains(row["title"], row["abstract"], rules)
            if details.get("withdrawal_notice"):
                status = "withdrawal_notice"
            elif not row["title"].strip() or not (row["abstract"].strip() or row.get("method_text")):
                status = "missing_text"
            elif not hits:
                status = "outside_domains"
            else:
                status = "candidate"
                for name in hits:
                    counts[name] += 1
                rows.append(row)
            audit[pid] = {
                "title": row["title"],
                "year": row.get("year"),
                "status": status,
                "domains": hits,
                "cited_by_count": None,
                "source_url": row.get("source_url"),
                **details,
            }
            if domain:
                audit[pid]["retrieved_by"] = {domain: rank}
        if source == "OpenAlex":
            rows.sort(key=lambda r: -(audit[r["paper_id"]]["cited_by_count"] or 0))
        report = {
            "source": source,
            "examined": len(audit),
            "selected": len(rows),
            "counts": counts,
            "queries": queries,
            "papers": audit,
        }
        if args.online:
            report.update(
                per_domain=args.per_domain,
                fetched=fetched,
                retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
        dump(stage / "report.json", report)
        dump_rows(stage / "manifest.jsonl", rows)
    print(f"领域筛选保留 {len(rows)}/{len(audit)} 篇，交叉命中分开统计 {counts}")
    if not rows:
        print("没有可采集的候选论文，请查看 report.json 中的缺失项和领域匹配情况")
    return 0


def register(subparsers):
    cmd = subparsers.add_parser("discover", help="按领域检索文献，输出候选清单和命中依据")
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", nargs="+", type=Path, help="离线筛选本地 SolarEvo 语料文件或目录")
    source.add_argument("--online", action="store_true", help="按领域在线检索元数据")
    cmd.add_argument("--provider", choices=["openalex", "arxiv"], help="在线检索源，默认 openalex")
    cmd.add_argument("--config", type=Path, default=ROOT / "configs/discovery.yaml")
    cmd.add_argument("--domains", nargs="+", help="限定领域名称，默认选取配置中任一领域")
    cmd.add_argument("--per-domain", type=int, default=25, help="每个领域请求的在线结果数，默认 25")
    cmd.add_argument("--out", required=True, type=Path, help="新的候选清单目录")
    cmd.set_defaults(handler=_run)
