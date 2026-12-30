"""Manifest-driven collection with content-addressed caching and offline parsing."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import tempfile
from collections.abc import Iterable
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import __version__
from .parser import parse_document

_ALLOWED = {"txt", "md", "html", "pdf", "json", "jsonl"}
_MAX_BYTES = 32 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_ARXIV = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[a-zA-Z.-]+/[0-9]{7})(?:v[1-9][0-9]*)?")


def arxiv_paper_id(identifier: str) -> str:
    """Keep the work ID stable while preserving the revision in arxiv_id and URLs."""
    return "arxiv_" + re.sub(r"v\d+$", "", identifier).replace("/", "_")


def _jsonl(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise TypeError("应为 JSON 对象")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path.name} 第 {n} 行，{exc}") from exc
            items.append(item)
    if not items:
        raise ValueError(f"{path.name} 为空")
    return items


def _save(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _write(path: Path, items: Iterable[dict]):
    _save(path, "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in items).encode())


def _digest(data: bytes) -> str:
    if not data or len(data) > _MAX_BYTES:
        raise ValueError("来源为空或超过单文件 32 MiB 上限")
    return hashlib.sha256(data).hexdigest()


def _read_file(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"找不到本地文件 {path}")
    with path.open("rb") as stream:
        return stream.read(_MAX_BYTES + 1)


def _url(url: str, *, resolve: bool = False):
    if not isinstance(url, str):
        raise TypeError("URL 须为文本")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 443}
    ):
        raise ValueError("仅支持不含凭据的公开 HTTPS 来源")
    if resolve:
        for res in socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM):
            address = ipaddress.ip_address(res[4][0])
            if not address.is_global or address.is_multicast:
                raise ValueError("请使用公网来源，私有资料用本地 path 导入")


class _PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _url(newurl, resolve=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(url: str) -> tuple[bytes, str]:
    _url(url, resolve=True)
    request = Request(url, headers={"User-Agent": f"SolarEvo-KB/{__version__} (literature ingestion)"})
    with build_opener(_PublicRedirect()).open(request, timeout=30) as response:
        return response.read(_MAX_BYTES + 1), response.headers.get_content_type()


def _kind(label: str, declared: str, mime: str, data: bytes) -> str:
    extension = Path(urlsplit(label).path).suffix[1:].lower()
    hinted = {
        "text/html": "html",
        "application/json": "json",
        "application/pdf": "pdf",
        "text/plain": "txt",
    }.get(mime)
    kind = (
        declared
        or ("pdf" if data.startswith(b"%PDF-") else "")
        or (extension if extension in _ALLOWED else hinted or extension)
    )
    if kind not in _ALLOWED:
        raise ValueError(f"无法确定输入格式 {kind!r}，请指定 format")
    if kind == "pdf" and not data.startswith(b"%PDF-"):
        raise ValueError("响应不是有效的 PDF 文件头")
    return kind


def _cached(cache: Path, sha: str) -> bytes:
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        raise ValueError("缓存中的 sha256 格式有误")
    data = _read_file(cache / "objects" / sha)
    if _digest(data) != sha:
        raise ValueError(f"缓存对象 {sha} 的 sha256 校验失败")
    return data


def _collect_one(
    entry: dict, base: Path, cache: Path, prior: dict, online: bool, refresh: bool, arxiv_pdf: bool
) -> dict:
    fields = entry.copy()
    path = fields.pop("path", None)
    url = fields.pop("url", None)
    provenance = fields.pop("source_url", None)
    expected = fields.pop("sha256", None)
    declared = fields.pop("format", "")
    if expected is not None and (not isinstance(expected, str) or not _SHA256.fullmatch(expected)):
        raise ValueError("sha256 须为 64 位十六进制")
    if path is not None and url is not None:
        raise ValueError("一条输入只能提供 path 或 url")
    if provenance is not None:
        _url(provenance)
    if arxiv_pdf:
        if path is not None or url is not None or declared not in ("", "pdf"):
            raise ValueError("--arxiv-pdf 不能与 path、url 或非 pdf 格式混用")
        if fields.keys() & {"method", "method_text", "experiments", "experiments_text"}:
            raise ValueError("--arxiv-pdf 请使用候选清单，避免覆盖 PDF 中的方法和实验")
    arxiv = fields.get("arxiv_id")
    valid_arxiv = isinstance(arxiv, str) and _ARXIV.fullmatch(arxiv)
    if valid_arxiv and path is None and url is None and "id" not in fields:
        fields.setdefault("paper_id", arxiv_paper_id(arxiv))
    mime = ""
    if path is not None:
        if not isinstance(path, str) or not path:
            raise ValueError("path 须为非空字符串")
        data = _read_file(base / path)
        label = path
    elif not arxiv_pdf and url is None and any(fields.get(k) for k in ("abstract", "method_text", "method")):
        data = json.dumps(fields, ensure_ascii=False, sort_keys=True).encode()
        label, declared, fields = "inline.json", "json", {}
    else:
        if url is None:
            if not valid_arxiv:
                raise ValueError("需要本地 path、HTTPS url、有效的 arxiv_id 或标准论文记录")
            url = f"https://arxiv.org/pdf/{arxiv}"
            declared = declared or "pdf"
        _url(url)
        label = url
        if not refresh and url in prior and (expected is None or prior[url]["sha256"] == expected.lower()):
            data = _cached(cache, prior[url]["sha256"])
            declared = declared or prior[url]["format"]
        else:
            if not online:
                raise ValueError("离线模式且无匹配的缓存，请提供本地 path 或显式启用 --online")
            data, mime = _download(url)
    sha = _digest(data)
    if expected and sha != expected.lower():
        raise ValueError(f"sha256 校验失败，实际为 {sha}")
    kind = _kind(label, declared, mime, data)
    dest = cache / "objects" / sha
    if not dest.is_file() or _read_file(dest) != data:
        _save(dest, data)
    return {
        "path": path,
        "url": url,
        "source_url": provenance or url,
        "sha256": sha,
        "format": kind,
        "fields": fields,
    }


def collect(
    manifest: Path, cache: Path, *, online: bool = False, refresh: bool = False, arxiv_pdf: bool = False
) -> list[dict]:
    """Commit index only after collecting every item. Never access a network by default."""
    if refresh and not online:
        raise ValueError("--refresh 需要显式启用 --online")
    index = cache / "index.jsonl"
    if manifest.resolve() in {index.resolve(), (cache / "parsed.jsonl").resolve()}:
        raise ValueError("请将来源清单放在缓存外")
    prior = {r["url"]: r for r in _jsonl(index) if r.get("url")} if index.is_file() else {}
    seen = {}
    for n, entry in enumerate(_jsonl(manifest), 1):
        try:
            item = _collect_one(entry, manifest.parent, cache, prior, online, refresh, arxiv_pdf)
            if item["url"]:
                prior[item["url"]] = item
            previous = seen.setdefault(item["sha256"], item)
            if previous != item:
                raise ValueError("相同内容对应不同来源或元数据，请先合并清单")
        except (TypeError, OSError, ValueError, KeyError, HTTPException) as exc:
            raise ValueError(f"{manifest.name} 第 {n} 条，{exc}") from exc
    _write(index, seen.values())
    return list(seen.values())


def parse(cache: Path, out: Path) -> list[dict]:
    """Validate all records and hashes before publishing the normalized JSONL."""
    if out.suffix != ".jsonl" or out.resolve().is_relative_to(cache.resolve()):
        raise ValueError("--out 应为缓存目录之外的 .jsonl 文件")
    papers = {}
    provenance = []
    for n, item in enumerate(_jsonl(cache / "index.jsonl"), 1):
        try:
            data = _cached(cache, item["sha256"])
            for paper in parse_document(data, item["format"], item["fields"]):
                if paper.paper_id in papers:
                    raise ValueError(f"重复的 paper_id {paper.paper_id}")
                papers[paper.paper_id] = paper.to_mapping()
                source = {
                    "paper_id": paper.paper_id,
                    "content_hash": paper.content_hash(),
                    **{k: item.get(k) for k in ("path", "url", "source_url", "sha256", "format")},
                }
                if item["format"] in ("pdf", "html") and not paper.method_text:
                    source["warning"] = "missing_method_text"
                provenance.append(source)
        except (TypeError, KeyError, OSError, ValueError) as exc:
            raise ValueError(f"index.jsonl 第 {n} 条，{exc}") from exc
    _write(cache / "parsed.jsonl", provenance)
    _write(out, papers.values())
    return list(papers.values())


def _collect_cmd(args):
    result = collect(
        args.manifest, args.cache, online=args.online, refresh=args.refresh, arxiv_pdf=args.arxiv_pdf
    )
    print(f"已缓存 {len(result)} 份来源，索引 {args.cache / 'index.jsonl'}")


def _parse_cmd(args):
    result = parse(args.cache, args.out)
    print(f"已解析 {len(result)} 篇待审核记录，输出 {args.out}")
    parsed = args.cache / "parsed.jsonl"
    missing = sum(row.get("warning") == "missing_method_text" for row in _jsonl(parsed))
    if missing:
        print(f"有 {missing} 篇 PDF/HTML 未解析出方法正文，请复核 {parsed}")


def register(subparsers):
    cmd = subparsers.add_parser("collect", help="按 JSONL 清单采集原始材料，默认离线")
    cmd.add_argument("--manifest", type=Path, required=True)
    cmd.add_argument("--cache", type=Path, required=True)
    cmd.add_argument("--online", action="store_true", help="允许按清单下载公开 HTTPS 材料")
    cmd.add_argument("--arxiv-pdf", action="store_true", help="按候选清单的 arxiv_id 采集 PDF，保留已有摘要")
    cmd.add_argument("--refresh", action="store_true", help="显式刷新远端来源，须同时传入 --online")
    cmd.set_defaults(handler=_collect_cmd)
    cmd = subparsers.add_parser("parse", help="验证原始材料并解析为 SolarEvo 标准论文 JSONL")
    cmd.add_argument("--cache", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.set_defaults(handler=_parse_cmd)
