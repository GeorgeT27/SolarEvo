"""Read the local PaperKB full-text index without injecting advice into an episode."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solarevo_kb.builder import reader  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", type=Path, required=True, help="直接包含 papers.sqlite 的目录")
    parser.add_argument("terms", nargs="+", help="任一词组命中，含空格的短语请加引号")
    args = parser.parse_args()
    with reader(args.kb) as hints:
        hits = hints.kb.search(args.terms, limit=2)
        if not hits:
            print("未命中，请缩短词组或换同义词。")
        for pid, _ in hits:
            paper = hints.kb.get(pid)
            print(f"{pid}  {paper.title}")
            if paper.arxiv_id:
                print(f"https://arxiv.org/abs/{paper.arxiv_id}")
            print(paper.digest or paper.abstract, end="\n\n")


if __name__ == "__main__":
    main()
