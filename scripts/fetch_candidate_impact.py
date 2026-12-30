"""Snapshot OpenAlex singleton records for candidate DOIs. Never pool citation counts across versions."""

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

COLUMNS = "id,doi,display_name,publication_year,type,authorships,primary_location,cited_by_count,citation_normalized_percentile,fwci,is_retracted,referenced_works,updated_date"


def lookup(doi):
    if not re.fullmatch(r"10\.\d{4,9}/[a-zA-Z0-9_.()/+-]+", doi):
        raise ValueError(f"Invalid DOI {doi}")
    url = "https://api.openalex.org/works/https://doi.org/" + quote(doi, safe="/") + "?select=" + COLUMNS
    try:
        with urlopen(
            Request(url, headers={"User-Agent": "SolarEvo-KB/0.2 (paper verification)"}), timeout=35
        ) as r:
            work = json.load(r)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        work = None
    return {
        "queried": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "work": work,
    }


def summarize(rows, data, folder):
    """One row per candidate. Prefer a published DOI only after checking work identity."""
    results = []
    for row in rows:
        aid = row["arxiv_id"]
        base = re.sub(r"v[0-9]+$", "", aid).replace("/", "_")
        hits = []
        for kind in ("publication", "preprint"):
            file = folder / f"{base}-{kind}.json"
            if file.exists():
                record = json.loads(file.read_text())
                if record["work"]:
                    hits.append(record)
        if len({h["work"]["id"] for h in hits}) > 1:
            raise ValueError(f"{aid} has multiple work IDs. Reconcile versions before ranking.")
        hit = hits[0]["work"] if hits else {}
        results.append(
            {
                "paper_id": row["paper_id"],
                "arxiv_id": aid,
                "title": row["title"],
                "domain": next(iter(data[row["paper_id"]]["retrieved_by"])),
                "openalex": hit.get("id"),
                "matched_title": hit.get("display_name"),
                "authors": [a["author"]["display_name"] for a in hit.get("authorships", [])],
                "doi": hit.get("doi"),
                "year": hit.get("publication_year"),
                "cited_by_count": hit.get("cited_by_count"),
                "percentile": (hit.get("citation_normalized_percentile") or {}).get("value"),
                "fwci": hit.get("fwci"),
                "is_retracted": hit.get("is_retracted"),
                "retrieved_at": hits[0]["retrieved_at"] if hits else None,
                "updated_date": hit.get("updated_date"),
                "matched_dois": [x["queried"].split("?")[0].split("doi.org/")[-1] for x in hits],
            }
        )
    for item in results:
        counts = [
            r["cited_by_count"]
            for r in results
            if r["domain"] == item["domain"] and r["cited_by_count"] is not None
        ]
        item["domain_n"] = len(counts)
        value = item["cited_by_count"]
        item["rank"] = None if value is None else 1 + sum(c > value for c in counts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--published", type=Path, help="Optional JSON object mapping versioned arXiv ID to published DOI"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--online", action="store_true", help="Query missing OpenAlex records")
    parser.add_argument("--snapshot", type=Path, help="New JSONL file of reconciled records")
    args = parser.parse_args()
    if not (args.online or args.snapshot):
        parser.error("Provide --online or --snapshot")
    data = json.loads(args.report.read_text())["papers"]
    published = json.loads(args.published.read_text()) if args.published else {}
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()]
    for kind in ("publication", "preprint") if args.online else ():
        for row in rows:
            aid = row["arxiv_id"]
            base = re.sub(r"v[0-9]+$", "", aid)
            doi = published.get(aid) or data[row["paper_id"]].get("doi")
            if kind == "preprint":
                doi = "10.48550/arXiv." + base
            if not doi:
                continue
            file = args.out / (base.replace("/", "_") + "-" + kind + ".json")
            if file.exists():
                old = json.loads(file.read_text())
                if quote(doi, safe="/") + "?" not in old["queried"]:
                    raise ValueError(f"DOI changed for {aid}, use a new output directory")
                continue
            time.sleep(0.6)
            result = lookup(doi)
            with file.open("x") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            hit = result["work"] or {}
            print(aid, kind, hit.get("cited_by_count"), hit.get("display_name", "unmatched")[:48], flush=True)
    if args.snapshot:
        for row in rows:
            base = re.sub(r"v[0-9]+$", "", row["arxiv_id"]).replace("/", "_")
            if not (args.out / f"{base}-preprint.json").is_file():
                raise ValueError(f"Incomplete cache for {base}")
        records = summarize(rows, data, args.out)
        with args.snapshot.open("x", encoding="utf8") as f:
            for record in records:
                print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
