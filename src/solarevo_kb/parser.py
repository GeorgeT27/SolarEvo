"""Local document readers. Keep unreviewed material in staging until curated."""

from __future__ import annotations

import io
import json
import re
from html.parser import HTMLParser
from typing import Any

from solarevo.paper_rag import Paper
from solarevo.paper_rag.schema import parse_markdown


class _Article(HTMLParser):
    """Read text and headings only. No subresources, scripts or embedded code."""

    ignored = frozenset({"script", "style", "noscript", "nav", "footer", "svg", "iframe", "aside"})
    breaks = frozenset({"p", "br", "div", "li", "section", "article", "blockquote"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip: list[str] = []
        self.title = ""
        self.citation_title = ""
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.ignored:
            self.skip.append(tag)
        if self.skip:
            return
        if tag == "title":
            self.in_title = True
        elif tag == "meta":
            values = dict(attrs)
            if (values.get("name") or "").lower() == "citation_title":
                self.citation_title = values.get("content") or ""
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n" + "#" * int(tag[1]) + " ")
        elif tag in self.breaks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skip:
            if self.skip[-1] == tag:
                self.skip.pop()
            return
        if tag == "title":
            self.in_title = False
        elif tag in self.breaks or tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        text = re.sub(r"\s+", " ", data)
        if self.in_title:
            self.title += text
        else:
            self.parts.append(text)


_SECTION = re.compile(
    r"^(?:[0-9]+(?:\.[0-9]+)*[.、)]?\s*|[IVX]+[.]\s+)?"
    r"(?P<label>abstract|summary|摘要|methods?|methodology|approach|proposed method|研究方法|方法|模型|"
    r"(?:experimental )?results?(?: and discussion)?|experiments?|evaluation|实验(?:结果|设计)?|结果|"
    r"references|bibliography|参考文献|introduction|引言|related works?|相关工作|future work|未来工作|"
    r"conclusions?|结论|discussion|致谢|acknowledg(?:e)?ments?)"
    r"\s*(?:[:：.。–—-]\s*(?P<rest>.*))?$",
    re.IGNORECASE,
)
_SECTIONS = {
    "abstract": ("abstract", "summary", "摘要"),
    "method_text": ("method", "approach", "proposed", "研究方法", "方法", "模型"),
    "experiments_text": ("experiment", "result", "evaluation", "实验", "结果"),
}
# Require a section number or a subheading marker. A paper title or a body
# sentence containing "model" alone is not enough to switch sections.
_NUMBER = r"(?:[0-9]{1,2}(?:\.[0-9]+)*[.、)]?|[IVX]+\.)\s+"
_NAMED_METHOD = re.compile(
    rf"(?:#{{2,6}}\s+(?:{_NUMBER})?|{_NUMBER})"
    r"(?:[\w+/-]+\s+){0,7}(?:models?|architectures?|frameworks?|methods?|methodology|approach)",
    re.IGNORECASE,
)


def _sections(text: str, fallback_title: str = "") -> dict:
    chunks = {key: [] for key in _SECTIONS}
    prologue = []
    active = None
    title = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        clean = re.sub(r"^#{1,6}\s+", "", line).strip("* ")
        match = _SECTION.fullmatch(clean) if len(clean) < 256 else None
        if not match and re.match(r"^(abstract|摘要)\s*[:：]", clean, re.IGNORECASE):
            match = _SECTION.fullmatch(clean)
        if match:
            label = match["label"].lower()
            if label in {"references", "bibliography", "参考文献", "致谢"}:
                break
            active = next((k for k, names in _SECTIONS.items() if label.startswith(names)), "")
            if active and match["rest"]:
                chunks[active].append(match["rest"])
        elif line.startswith("# ") and not title:
            title = re.sub(r"^(?:title|标题)\s*[:：]\s*", "", clean, flags=re.IGNORECASE)
        elif len(clean) < 120 and _NAMED_METHOD.fullmatch(line.strip("* ")):
            active = "method_text"
        elif active:
            chunks[active].append(clean)
        elif active is None:
            prologue.append(clean)
    if not any(chunks.values()) and prologue:
        chunks["method_text"] = prologue
    return {
        "title": title or fallback_title.strip(),
        **{k: "\n".join(lines) for k, lines in chunks.items() if lines},
    }


def _pdf_text(data: bytes) -> tuple[str, str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("PDF 解析需要可选依赖 pypdf>=5,<7") from exc
    try:
        pdf = PdfReader(io.BytesIO(data))
        if pdf.is_encrypted:
            raise ValueError("不支持加密 PDF")
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        title = str((pdf.metadata or {}).get("/Title") or "")
    except Exception as exc:
        raise ValueError(f"无法读取 PDF，{exc}") from exc
    if not text.strip():
        raise ValueError("PDF 无文字层，请先进行 OCR 并审核")
    return text, title


def parse_document(data: bytes, kind: str, fields: dict[str, Any]) -> list[Paper]:
    """A structured file may contain several records. Overrides apply to a single record only."""
    if kind == "pdf":
        records = [_sections(*_pdf_text(data))]
    else:
        text = data.decode("utf-8-sig").replace("\r\n", "\n")
        if kind == "html":
            html = _Article()
            html.feed(text)
            html.close()
            records = [_sections("".join(html.parts), html.citation_title or html.title)]
        elif kind == "md" and text.startswith("---\n"):
            paper = parse_markdown(text, default_id=fields.get("paper_id", ""))
            records = [paper.to_mapping()]
        elif kind in {"txt", "md"}:
            records = [_sections(text)]
        elif kind == "jsonl":
            records = []
            for line_no, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except ValueError as exc:
                        raise ValueError(f"JSONL 第 {line_no} 行，{exc}") from exc
        elif kind == "json":
            raw = json.loads(text)
            records = raw if isinstance(raw, list) else [raw]
        else:
            raise ValueError(f"不支持的格式 {kind}")
    if not records:
        raise ValueError("没有可用记录")
    if len(records) > 1 and fields:
        raise ValueError("多篇文件不能设置单篇覆盖字段")
    papers = []
    for n, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise TypeError(f"第 {n} 条记录须为 JSON 对象")
        source_id = record.get("paper_id", record.get("id"))
        if source_id and fields.get("paper_id", source_id) != source_id:
            raise ValueError("源文件与清单中的 paper_id 不一致")
        try:
            papers.append(Paper.from_mapping({**record, **fields}))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {n} 条记录，{exc}") from exc
    return papers
