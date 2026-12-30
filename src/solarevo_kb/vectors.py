"""Build matching paper and symptom matrices for SolarEvo, with no remote model resolution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import Paper, load_papers
from solarevo.paper_rag.dense import PAPER_VECTORS, SYMPTOM_VECTORS
from solarevo.paper_rag.queries import SYMPTOM_QUERIES
from solarevo.paper_rag.textnorm import stem, tokens

from .files import dump, load, require, sha256

MANIFEST = "vector_manifest.json"
FILES = (*PAPER_VECTORS, *SYMPTOM_VECTORS)
FIELDS = ("title", "abstract", "method_text", "experiments_text")


def _fingerprint(items) -> str:
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _inputs(papers: list[Paper]) -> tuple[dict[str, str], dict[str, str], dict]:
    require(all(isinstance(p.paper_id, str) and p.paper_id.strip() for p in papers), "paper_id 不可为空")
    ordered = sorted(papers, key=lambda p: p.paper_id)
    docs = {p.paper_id: "\n".join(getattr(p, key) for key in FIELDS) for p in ordered}
    require(docs and len(docs) == len(ordered), "需要非空语料，paper_id 不可重复")
    queries = {s.value: "\n".join(w for group in SYMPTOM_QUERIES[s] for w in group) for s in Symptom}
    meta = {
        "format_version": 1,
        "fields": list(FIELDS),
        "paper_count": len(docs),
        "symptom_count": len(queries),
        "corpus_sha256": _fingerprint([p.to_mapping() for p in ordered]),
        "paper_text_sha256": _fingerprint(docs),
        "query_sha256": _fingerprint(queries),
    }
    return docs, queries, meta


def _tfidf(texts: list[str], n: int) -> tuple[np.ndarray, dict]:
    """Fit document frequencies on papers only. Query-only terms keep short queries representable."""
    counts = [Counter(map(stem, tokens(text))) for text in texts]
    frequency = Counter(word for doc in counts[:n] for word in doc)
    vocab = sorted({word for row in counts for word in row})
    columns = {word: i for i, word in enumerate(vocab)}
    matrix = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, row in enumerate(counts):
        for word, occurrences in row.items():
            idf = 1 + math.log((n + 1) / (frequency[word] + 1))
            matrix[i, columns[word]] = (1 + math.log(occurrences)) * idf
    return matrix, {
        "encoder": "tfidf",
        "model_sha256": None,
        "vocabulary_sha256": _fingerprint(vocab),
        "weighting": "log-tf-smoothed-idf-v1",
    }


def _transformer(texts: list[str], directory: Path) -> tuple[np.ndarray, dict]:
    require(
        directory.is_dir() and (directory / "config.json").is_file(),
        f"模型目录缺少 config.json，需提前准备 Hugging Face 本地快照 {directory}",
    )
    require(any(directory.glob("*.safetensors")), "仅支持本地 safetensors 权重")
    try:
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ValueError("本地语义编码需要安装 semantic 可选依赖") from exc
    # A local directory and local_files_only on both loaders avoid a remote fallback.
    local = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(str(directory), **local)
    model = AutoModel.from_pretrained(str(directory), use_safetensors=True, **local).cpu().eval()
    limit = min(512, tokenizer.model_max_length, getattr(model.config, "max_position_embeddings", 512))
    batches = []
    with torch.inference_mode():
        for i in range(0, len(texts), 8):
            batch = tokenizer(
                texts[i : i + 8], padding=True, truncation=True, max_length=limit, return_tensors="pt"
            )
            output = model(**batch)
            hidden = getattr(output, "last_hidden_state", None)
            require(hidden is not None and hidden.ndim == 3, "需要返回 last_hidden_state 的编码器")
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
            batches.append(vectors.numpy())
    # A model snapshot is a local directory, not a model name or a moving remote revision.
    hashes = {p.name: sha256(p) for p in directory.iterdir() if p.is_file()}
    return np.concatenate(batches), {
        "encoder": "transformers-mean",
        "model_sha256": _fingerprint(hashes),
        "model_type": model.config.model_type,
        "pooling": "attention-mask-mean",
        "max_tokens": limit,
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
    }


def validate_vectors(papers: list[Paper], directory: Path) -> dict:
    """Check provenance, byte-level integrity, ID ordering, dimensions and numerical properties."""
    directory = Path(directory)
    docs, queries, expected = _inputs(papers)
    manifest = load(directory / MANIFEST)
    require(isinstance(manifest, dict), "无效向量清单")
    for key, value in expected.items():
        require(manifest.get(key) == value, f"语料或查询与向量版本不匹配 {key}")
    require(manifest.get("encoder") in ("tfidf", "transformers-mean"), "未知向量编码器")
    fingerprint = "vocabulary_sha256" if manifest["encoder"] == "tfidf" else "model_sha256"
    value = manifest.get(fingerprint)
    require(
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        f"无效编码器指纹 {fingerprint}",
    )
    dim = manifest.get("dimension")
    require(type(dim) is int and dim > 0, "无效向量维度")
    files = manifest.get("files")
    require(isinstance(files, dict) and set(files) == set(FILES), "向量清单缺少文件或包含额外文件")
    for filename in FILES:
        require(sha256(directory / filename) == files[filename], f"向量文件校验失败 {filename}")
    for (matrix, ids), expected_ids in [(PAPER_VECTORS, list(docs)), (SYMPTOM_VECTORS, list(queries))]:
        require(load(directory / ids) == expected_ids, f"行 ID 或顺序错误 {ids}")
        values = np.load(directory / matrix, allow_pickle=False, mmap_mode="r")
        require(
            isinstance(values, np.ndarray)
            and values.dtype == np.float32
            and values.shape == (len(expected_ids), dim),
            f"向量矩阵类型或维度错误 {matrix}",
        )
        require(
            np.isfinite(values).all() and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5),
            f"向量存在非有限值、零行或未归一化 {matrix}",
        )
    return manifest


def generate(papers: list[Paper], directory: Path, model_dir: Path | None = None) -> dict:
    """Write four runtime files and their manifest into a new or empty directory."""
    directory = Path(directory)
    require(
        not directory.is_symlink()
        and (not directory.exists() or (directory.is_dir() and not any(directory.iterdir()))),
        f"请使用新的或空的向量目录 {directory}",
    )
    docs, queries, meta = _inputs(papers)
    texts = [*docs.values(), *queries.values()]
    n = len(docs)
    matrix, info = _tfidf(texts, n) if model_dir is None else _transformer(texts, Path(model_dir))
    require(matrix.ndim == 2 and matrix.shape[0] == len(texts), "编码器返回的向量行数错误")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    for key, norm in zip([*docs, *queries], norms[:, 0], strict=True):
        require(np.isfinite(norm) and norm > 0, f"{key} 缺少可编码词项或向量无效")
    matrix /= norms
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".vectors-") as tmp:
        stage = Path(tmp) / "vectors"
        stage.mkdir()
        for (vectors, ids), values, keys in (
            (PAPER_VECTORS, matrix[:n], list(docs)),
            (SYMPTOM_VECTORS, matrix[n:], list(queries)),
        ):
            np.save(stage / vectors, values, allow_pickle=False)
            dump(stage / ids, keys)
        manifest = {
            **meta,
            **info,
            "dimension": matrix.shape[1],
            "numpy_version": np.__version__,
            "files": {name: sha256(stage / name) for name in FILES},
        }
        dump(stage / MANIFEST, manifest)
        validate_vectors(papers, stage)
        stage.replace(directory)
    return manifest


def _embed(args: argparse.Namespace) -> int:
    manifest = generate(load_papers(args.sources), args.out, args.model_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _check(args: argparse.Namespace) -> int:
    print(json.dumps(validate_vectors(load_papers(args.sources), args.vectors), ensure_ascii=False, indent=2))
    return 0


def register(subparsers) -> None:
    embed = subparsers.add_parser("embed", help="为论文和症状生成离线 TF-IDF 或本地模型向量")
    embed.add_argument("sources", type=Path, nargs="+")
    embed.add_argument("--out", type=Path, required=True, help="新建或空的向量目录")
    embed.add_argument("--model-dir", type=Path, help="可选的本地 safetensors 编码器目录")
    embed.set_defaults(handler=_embed)
    check = subparsers.add_parser("check-vectors", help="对照语料检查矩阵、ID、向量清单和校验值")
    check.add_argument("sources", type=Path, nargs="+")
    check.add_argument("--vectors", type=Path, required=True)
    check.set_defaults(handler=_check)
