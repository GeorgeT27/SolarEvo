"""Select papers, reconcile exact duplicates, infer missing tags and draft reviewable digests."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from solarevo.autoresearch.regions import SYMPTOM_REGIONS, Symptom
from solarevo.paper_rag import Paper, load_papers
from solarevo.paper_rag.digest import render
from solarevo.paper_rag.hints import estimate_tokens
from solarevo.paper_rag.queries import SYMPTOM_QUERIES


def _ordered(papers: Sequence[Paper], ids: Sequence[str]) -> list[Paper]:
    by_id = {p.paper_id: p for p in papers}
    if len(by_id) != len(papers):
        raise ValueError("duplicate paper_id in candidates")
    if isinstance(ids, str) or not ids or len(set(ids)) != len(ids):
        raise ValueError("requested ids must be a nonempty list without duplicates")
    missing = sorted(set(ids) - by_id.keys())
    if missing:
        raise ValueError(f"missing paper ids: {missing}")
    return [by_id[key] for key in ids]


def select_papers(papers: Sequence[Paper], ids: Sequence[str]) -> list[Paper]:
    """Strict, ordered selection with only references to other selected papers."""
    chosen = _ordered(papers, ids)
    keep = set(ids)
    return [replace(p, cites=tuple(dst for dst in p.cites if dst in keep)) for p in chosen]


def _read(paths: list[Path]) -> Iterable[tuple[str, Paper]]:
    # SolarEvo's load_papers rejects duplicate IDs before we can compare their content.
    for path in paths:
        if path.suffix == ".md":
            yield str(path), load_papers([path])[0]
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if line.strip():
                    where = f"{path}:{line_no}"
                    try:
                        yield where, Paper.from_mapping(json.loads(line))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"{where}: {exc}") from exc


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    return re.sub(r"[\W_]+", " ", value.casefold()).strip()


def _arxiv(value: str) -> str:
    value = re.sub(r"^arxiv:\s*", "", value.casefold())
    return re.sub(r"v\d+$", "", value)


def _deduplicate(
    records: Iterable[tuple[str, Paper]],
) -> tuple[list[Paper], list[dict], dict[str, str], dict[str, str]]:
    """Collapse equivalent records. Never silently discard differing text, metadata or code."""
    seen = {}
    papers = []
    aliases = {}
    duplicates = []
    origins = {}
    for where, p in records:
        title = _normalize(p.title)
        arxiv = _arxiv(p.arxiv_id)
        keys = [("id", p.paper_id), ("title", title), ("arxiv", arxiv)]
        matches = [seen[key] for key in keys if key in seen]
        if matches:
            first = matches[0]
            # Ignore only the identifier and presentation differences of a normalized title.
            aligned = replace(p, paper_id=first.paper_id, title=first.title)
            if any(x != first for x in matches) or _normalize(first.title) != title or aligned != first:
                raise ValueError(
                    f"conflicting records: {origins[first.paper_id]} ({first.paper_id})"
                    f" and {where} ({p.paper_id}); review IDs, titles and arXiv versions"
                )
            duplicates.append({"source": where, "id": p.paper_id, "kept": first.paper_id})
            aliases[p.paper_id] = first.paper_id
        else:
            first = p
            papers.append(p)
            origins[p.paper_id] = where
        for key in keys:
            if key[1]:
                seen[key] = first
    return papers, duplicates, origins, aliases


def _settings(path: Path | None) -> dict:
    conf = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    defaults = {"max_tags": 2, "min_score": 2, "extra_terms": {}}
    if not isinstance(conf, dict) or set(conf) - defaults.keys():
        raise ValueError(f"expected a JSON object with keys among {list(defaults)}")
    cfg = defaults | conf
    for key in ("max_tags", "min_score"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(cfg["extra_terms"], dict) or set(cfg["extra_terms"]) - {s.value for s in Symptom}:
        raise ValueError("extra_terms must map SolarEvo symptom names to lists of search terms")
    for key, words in cfg["extra_terms"].items():
        if not isinstance(words, list) or not all(isinstance(w, str) and _normalize(w) for w in words):
            raise ValueError(f"{key}: expected a list of nonempty search terms")
    return cfg


def _rules(extra: dict) -> dict:
    rules = {}
    for symptom, clusters in SYMPTOM_QUERIES.items():
        words = [w for cluster in clusters for w in cluster] + extra.get(symptom.value, [])
        normalized = dict.fromkeys(_normalize(w) for w in words)
        # Match complete Latin words, but permit Chinese terms inside unsegmented phrases.
        rules[symptom] = {
            term: re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")
            if term.isascii()
            else re.compile(re.escape(term))
            for term in normalized
            if term
        }
    return rules


def _rank(paper: Paper, rules: dict) -> list[dict]:
    fields = [
        (k, _normalize(getattr(paper, k)), w) for k, w in (("title", 3), ("method_text", 2), ("abstract", 2))
    ]
    ranking = []
    for symptom, patterns in rules.items():
        matches = []
        for term, pattern in patterns.items():
            for key, text, weight in fields:
                if pattern.search(text):
                    matches.append({"term": term, "field": key, "weight": weight})
                    break
        if matches:
            ranking.append(
                {"symptom": symptom.value, "score": sum(m["weight"] for m in matches), "matches": matches}
            )
    return sorted(ranking, key=lambda r: (-r["score"], r["symptom"]))


def _draft(p: Paper, rules: dict) -> str:
    """Extract one sentence. Mark the experiment and its verification as pending."""
    text = p.method_text or p.abstract
    parts = re.split(r"(?<=[。！？])|(?<=[.!?])\s+|\n+", text)
    patterns = [pat for tag in p.symptoms for pat in rules.get(tag, {}).values()]

    def score(sentence: str) -> int:
        normalized = _normalize(sentence)
        return sum(bool(pattern.search(normalized)) for pattern in patterns)

    line = max((s.strip() for s in parts if s.strip()), key=score)
    # Keep all three lines visible when rendered with the title and target regions.
    for length in range(min(len(line), 250), 0, -16):
        excerpt = line if len(line) == length else line[:length].rstrip() + "…"
        body = (
            f"机制｜原文摘录（待复核） {excerpt}\n"
            "试验｜待设计。明确预测时效、可用输入与对照组。\n"
            "检查｜待核实适用条件、未来信息泄漏及独立验证结果。"
        )
        if render(p, body, 250).endswith(body):
            return body
    raise ValueError(f"{p.paper_id}: title and target regions leave too little room for a digest")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage) / path.name
        with temp.open("w", encoding="utf-8") as stream:
            stream.write(text)
        temp.replace(path)


def _run(args: argparse.Namespace) -> int:
    if args.min_year is not None and args.max_year is not None and args.min_year > args.max_year:
        raise ValueError("min-year cannot exceed max-year")
    cfg = _settings(args.config)
    rules = _rules(cfg["extra_terms"])
    files = []
    for path in args.sources:
        candidates = sorted(path.iterdir()) if path.is_dir() else [path]
        valid = [
            f
            for f in candidates
            if f.is_file() and f.suffix in (".jsonl", ".md") and f.stem.lower() != "readme"
        ]
        if not valid:
            raise ValueError(f"{path}: no JSONL or Markdown input")
        files.extend(valid)
    inputs = {f.resolve() for f in files}
    if args.config:
        inputs.add(args.config.resolve())
    outputs = {args.out.resolve(), args.report.resolve()}
    if inputs & outputs or len(outputs) != 2 or any(p.is_dir() for p in outputs):
        raise ValueError("inputs, output and report must have separate paths")
    if args.out.suffix != ".jsonl":
        raise ValueError("--out must end in .jsonl")
    candidates, duplicates, origins, aliases = _deduplicate(_read(files))
    ids = [aliases.get(key, key) for key in args.ids or ()]
    selected = _ordered(candidates, ids) if ids else candidates
    skipped = {p.paper_id: "id" for p in candidates if ids and p.paper_id not in ids}
    kept = []
    audit = {}
    for p in selected:
        key = p.paper_id
        if (args.min_year is not None and (p.year is None or p.year < args.min_year)) or (
            args.max_year is not None and (p.year is None or p.year > args.max_year)
        ):
            skipped[key] = "year"
            continue
        ranking = _rank(p, rules)
        tags = tuple(Symptom(r["symptom"]) for r in ranking if r["score"] >= cfg["min_score"])
        infer = not p.symptoms or args.replace_tags
        symptoms = tags[: cfg["max_tags"]] if infer else p.symptoms
        if args.symptoms and not set(args.symptoms).intersection(s.value for s in symptoms):
            skipped[key] = "symptoms"
            continue
        infer_regions = not p.regions or args.replace_tags
        regions = tuple(dict.fromkeys(r for s in symptoms for r in SYMPTOM_REGIONS[s]))
        refs = tuple(dict.fromkeys(aliases.get(ref, ref) for ref in p.cites))
        paper = replace(
            p,
            symptoms=symptoms,
            regions=regions if infer_regions else p.regions,
            cites=tuple(ref for ref in refs if ref != key),
        )
        draft = not paper.digest or args.replace_digest
        if draft:
            paper = replace(paper, digest=_draft(paper, rules))
        shown = render(paper, paper.digest, 250)
        audit[key] = {
            "source": origins[key],
            "input_hash": p.content_hash(),
            "evidence": ranking,
            "symptoms": [s.value for s in paper.symptoms],
            "regions": [r.value for r in paper.regions],
            "symptoms_source": "rules" if infer else "input",
            "regions_source": "prior" if infer_regions else "input",
            "digest_source": "draft" if draft else "input",
            "rendered_tokens_estimate": estimate_tokens(shown),
            "digest_clipped": not shown.endswith(paper.digest),
        }
        kept.append(paper)
    if not kept:
        raise ValueError("no papers matched the selection")
    keep_ids = {p.paper_id for p in kept}
    for p in kept:
        audit[p.paper_id]["out_of_subset_cites"] = [dst for dst in p.cites if dst not in keep_ids]
    if args.prune_cites:
        kept = select_papers(kept, [p.paper_id for p in kept])
    for p in kept:
        audit[p.paper_id]["output_hash"] = p.content_hash()
    report = {
        "input_records": len(candidates) + len(duplicates),
        "selected": len(kept),
        "duplicates": duplicates,
        "excluded": skipped,
        "prune_cites": args.prune_cites,
        "rules": cfg,
        "papers": audit,
    }
    _write(args.out, "".join(json.dumps(p.to_mapping(), ensure_ascii=False) + "\n" for p in kept))
    _write(args.report, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(kept)} selected, {len(duplicates)} duplicates, {len(skipped)} filtered")
    return 0


def register(subparsers) -> None:
    parser = subparsers.add_parser("enrich", help="去重、筛选、按规则补标签并抽取待审摘要")
    parser.add_argument("sources", nargs="+", type=Path, help="JSONL、Markdown 或含二者的目录")
    parser.add_argument("--out", required=True, type=Path, help="输出语料 .jsonl")
    parser.add_argument("--report", required=True, type=Path, help="输出审计报告 JSON")
    parser.add_argument("--config", type=Path, help="分类规则 JSON")
    parser.add_argument("--ids", nargs="+", help="按顺序保留指定 ID")
    parser.add_argument("--min-year", type=int, help="最早年份，含该年")
    parser.add_argument("--max-year", type=int, help="最晚年份，含该年")
    parser.add_argument("--symptoms", nargs="+", choices=[s.value for s in Symptom], help="命中任一症状")
    parser.add_argument("--prune-cites", action="store_true", help="仅保留选中集合内的引用")
    parser.add_argument("--replace-tags", action="store_true", help="按规则重新推断症状和区域")
    parser.add_argument("--replace-digest", action="store_true", help="用待审摘录替换已有摘要")
    parser.set_defaults(handler=_run)
