"""Create a portable release with a closed list of files and reproducible ZIP metadata."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from solarevo.paper_rag import load_papers

from . import snippets, verification
from . import smoke as smoke_module
from .builder import build_database, check_database, require_hits
from .environment import runtime
from .files import dump, dump_rows, fresh_directory, load, require, sha256
from .provenance import require_curated_digests, validate_metadata


def check_portable_inputs(root: Path) -> None:
    """Reject likely local paths, credentials and accidentally embedded trace fields."""
    private = re.compile(
        r"/(?:Users|home|private/tmp)/|[A-Za-z]:\\+Users\\+|"
        r'"(?:api_key(?:_env)?|access_token|password|reasoning_content|external_hints_meta)"\s*:|'
        r"[?&](?:X-Goog-Signature|X-Amz-Signature|access_token|api_key)=",
        flags=re.IGNORECASE,
    )
    for name, path in file_map(root).items():
        if path.suffix in {".jsonl", ".json"}:
            with path.open(encoding="utf8") as stream:
                for number, line in enumerate(stream, 1):
                    require(not private.search(line), f"{name} 第 {number} 行包含本机路径、凭据或轨迹字段")


def file_map(root: Path) -> dict[str, Path]:
    paths = {}
    require(root.is_dir() and not root.is_symlink(), "请提供真实的发布目录")
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"发布包不能有符号链接 {path.name}")
        if path.is_file():
            require(
                path.name not in ("paper_outcomes.jsonl", ".env")
                and not path.name.endswith(("-shm", "-wal", "-journal")),
                f"不应发布运行期文件 {path.name}",
            )
            paths[path.relative_to(root).as_posix()] = path
    return paths


def verify_zip(root: Path, archive: Path):
    """Compare every member without extracting or executing any content."""
    files = {f"{root.name}/{name}": path for name, path in file_map(root).items()}
    with ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(files), "ZIP 成员与目录不一致")
        for name, path in files.items():
            info = z.getinfo(name)
            require((info.external_attr >> 16) & 0o170000 in (0, 0o100000), f"ZIP 成员类型错误 {name}")
            require(info.file_size == path.stat().st_size, f"ZIP 文件大小不匹配 {name}")
            with z.open(info) as incoming, path.open("rb") as local:
                while chunk := local.read(1 << 20):
                    require(chunk == incoming.read(len(chunk)), f"ZIP 内容不一致 {name}")
                require(not incoming.read(1), f"ZIP 尾部多余内容 {name}")


def verify_package(root: Path, archive: Path | None = None) -> dict:
    files = file_map(root)
    require("manifest.json" in files, "发布目录缺少 manifest.json")
    manifest = load(files.pop("manifest.json"))
    require(isinstance(manifest, dict) and isinstance(manifest.get("files"), list), "无效的发布清单")
    entries = manifest["files"]
    require(all(isinstance(e, dict) and isinstance(e.get("path"), str) for e in entries), "无效的清单记录")
    require(sorted(e["path"] for e in entries) == sorted(files), "清单条目重复、缺少文件或有额外文件")
    for item in entries:
        name = item["path"]
        path = files[name]
        require(
            item.get("bytes") == path.stat().st_size and item.get("sha256") == sha256(path),
            f"发布文件大小或哈希不匹配 {name}",
        )
    require(
        {
            "kb/papers.sqlite",
            "evaluation/cases.json",
            "reports/verification.json",
            "verify.py",
            "data/metadata/sources.jsonl",
            "data/metadata/reviews.jsonl",
            "reports/build.json",
        }
        <= files.keys(),
        "缺少必要的发布文件",
    )
    sources = [p for k, p in files.items() if k.startswith("data/papers/") and k.endswith(".jsonl")]
    require(len(sources) == 1 and sha256(sources[0]) == manifest.get("source_sha256"), "源文件指纹不匹配")
    papers = load_papers(sources)
    require(manifest.get("paper_ids") == [p.paper_id for p in papers], "论文 ID 清单不匹配")
    require(manifest.get("counts", {}).get("papers") == len(papers), "论文数量不符")
    require(manifest.get("name") == "SolarEvo-KB" and manifest.get("release_id"), "发布名称或版本缺失")
    report = load(files["reports/verification.json"])
    expected = {
        **report["stats"],
        "symptoms": report["default"]["cases"],
        "snippets": sum(len(p.code_snippets) for p in papers),
    }
    require(manifest.get("counts") == expected, "清单数量与验收报告不符")
    if archive is not None:
        verify_zip(root, archive)
    return {
        "release_id": manifest["release_id"],
        "files": len(files),
        "papers": len(papers),
        "zip_sha256": sha256(archive) if archive else None,
    }


def _archive(root: Path, output: Path):
    with ZipFile(output, "x") as z:
        for name, path in file_map(root).items():
            item = ZipInfo(f"{root.name}/{name}", (1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            item.compress_type = ZIP_DEFLATED
            with path.open("rb") as src, z.open(item, "w") as dst:
                shutil.copyfileobj(src, dst)


def _readme(root, version, stats):
    (root / "README.txt").write_text(
        f"SolarEvo-KB {version}\n\n"
        f"收录 {stats['papers']} 篇，库内引用 {stats['edges']} 条，含代码的论文 {stats['code_papers']} 篇。\n"
        "使用 manifest.json 所列 SolarEvo 版本和相应依赖，在 SolarEvo 根目录执行\n"
        "  PYTHONPATH=. python /path/to/verify.py\n"
        "  PYTHONPATH=. python /path/to/verify.py --symptom ramp_late\n"
        "将 kb/ 目录交给 SolarEvo 的 --paper-kb 参数，验证时关闭实验反馈。\n"
        "data/papers 是重建输入，data/metadata 保存来源与审查范围。代码仅供阅读。\n"
        "检索回归通过不能证明预测精度改善。发布或复用前请核对原文与授权。\n",
        encoding="utf8",
    )


def package(
    paper_dir: Path,
    cases: Path,
    metadata: Path,
    version: str,
    out: Path,
    *,
    vector_dir: Path | None = None,
    smoke=False,
    strict=False,
) -> dict:
    require(
        re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?", version),
        "版本格式应类似 v0.1.0 或 v0.1.0-rc1",
    )
    name = f"SolarEvo-KB-{version}"
    papers = load_papers([paper_dir])
    require(papers, "语料为空")
    require_curated_digests(papers)
    audit = snippets.audit(papers)
    require(not audit["errors"], "代码静态检查失败，请先运行 audit-code")
    with fresh_directory(out) as stage:
        root = stage / name
        corpus = root / "data/papers/papers.jsonl"
        dump_rows(corpus, (p.to_mapping() for p in papers))
        meta = root / "data/metadata"
        meta.mkdir()
        for file in ("sources.jsonl", "reviews.jsonl"):
            shutil.copyfile(metadata / file, meta / file)
        # Prereleases support offline regression before a maintainer has approved the corpus.
        validate_metadata(papers, meta, require_approval="-" not in version)
        evaluation = root / "evaluation/cases.json"
        dump(evaluation, load(cases))
        kb = root / "kb"
        build = build_database(corpus, kb, vector_dir)
        report = check_database(corpus, kb, evaluation, strict=strict)
        stats = report["stats"]
        require(
            stats["dangling_edges"] == 0 and stats["digests"] == len(papers),
            "发布要求引文闭合且每篇有预写摘要",
        )
        require_hits(report)
        dump(root / "reports/build.json", build)
        dump(root / "reports/verification.json", report)
        dump(root / "reports/code.json", audit)
        if smoke:
            subprocess.run(
                [
                    sys.executable,
                    smoke_module.__file__,
                    "--kb",
                    kb,
                    "--out",
                    root / "reports/integration.json",
                ],
                check=True,
            )
        shutil.copyfile(verification.__file__, root / "verify.py")
        _readme(root, version, stats)
        check_portable_inputs(root)
        env = runtime()
        vector_info = load(kb / "vector_manifest.json") if vector_dir else {}
        manifest = {
            "release_id": version,
            "name": "SolarEvo-KB",
            "solarevo_commit": env["solarevo_commit"],
            "schema_version": env["schema_version"],
            "source_sha256": sha256(corpus),
            "counts": {**stats, "symptoms": report["default"]["cases"], "snippets": audit["count"]},
            "paper_ids": [p.paper_id for p in papers],
            "paper_outcomes": "off",
            "runtime": env,
            "embedding_model": vector_info.get("encoder"),
            "embedding_revision": vector_info.get("model_sha256") or vector_info.get("vocabulary_sha256"),
            "verification_report": "reports/verification.json",
            "files": [
                {"path": key, "bytes": path.stat().st_size, "sha256": sha256(path)}
                for key, path in file_map(root).items()
            ],
        }
        dump(root / "manifest.json", manifest)
        archive = stage / f"{name}.zip"
        _archive(root, archive)
        return verify_package(root, archive)


def _run(a):
    print(
        json.dumps(
            package(
                a.papers,
                a.cases,
                a.metadata,
                a.version,
                a.out,
                vector_dir=a.vectors,
                smoke=a.smoke,
                strict=a.strict,
            ),
            ensure_ascii=False,
        )
    )


def register(subparsers):
    cmd = subparsers.add_parser("package", help="校验并在新目录生成含清单的发布目录及 ZIP")
    for arg in ("papers", "cases", "metadata", "out"):
        cmd.add_argument("--" + arg, type=Path, required=True)
    cmd.add_argument("--version", required=True, help="正式版 vX.Y.Z 需逐篇人工复核，预发布可用 vX.Y.Z-rc1")
    cmd.add_argument("--vectors", type=Path)
    cmd.add_argument("--smoke", action="store_true", help="附加 SolarEvo 模拟 episode，需上游测试夹具")
    cmd.add_argument("--strict", action="store_true", help="执行首版专用回归要求")
    cmd.set_defaults(handler=_run)
    verify = subparsers.add_parser("verify-package", help="核对发布目录清单及可选的 ZIP 副本")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--zip", type=Path)
    verify.set_defaults(handler=lambda a: print(json.dumps(verify_package(a.directory, a.zip))))
