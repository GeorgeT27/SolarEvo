import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from solarevo.autoresearch.regions import Symptom
from solarevo.paper_rag import Paper, build_kb
from solarevo.paper_rag.dense import PAPER_VECTORS, SYMPTOM_VECTORS, DenseIndex
from solarevo.tools.protocol import Region

from solarevo_kb.files import dump, dump_rows, load, sha256
from solarevo_kb.vectors import MANIFEST, generate, register, validate_vectors


class Vectors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "vectors"
        self.papers = [
            Paper("b", "Early stopping", abstract="Regularization mitigates overfitting."),
            Paper("a", "光伏预测", method_text="利用交叉注意力融合外生变量，减少时间滞后。"),
        ]

    def test_reproducible_and_compatible(self):
        self.out.mkdir()
        info = generate(self.papers, self.out)
        self.assertEqual(info["encoder"], "tfidf")
        self.assertEqual(info, validate_vectors(self.papers, self.out))
        self.assertEqual(info, generate(self.papers[::-1], self.root / "other"))
        papers = DenseIndex.load(self.out, PAPER_VECTORS)
        queries = DenseIndex.load(self.out, SYMPTOM_VECTORS)
        self.assertEqual(papers.ids, ["a", "b"])
        self.assertEqual(queries.ids, [s.value for s in Symptom])
        self.assertEqual(papers.dim, queries.dim)
        self.assertEqual(papers.search(queries.vector("ramp_late"), 1)[0][0], "a")
        self.assertEqual(papers.search(queries.vector("overfitting"), 1)[0][0], "b")

    def test_labels_and_digest_do_not_leak_into_vectors(self):
        info = generate(self.papers, self.out)
        labelled = replace(
            self.papers[0],
            symptoms=(Symptom.MEAN_BIAS,),
            regions=(Region.LOSS_HEAD,),
            digest="晴空 偏差 校准 峰值",
            cites=("a",),
        )
        new = generate([labelled, self.papers[1]], self.root / "labelled")
        self.assertEqual(info["files"], new["files"])
        self.assertEqual(info["paper_text_sha256"], new["paper_text_sha256"])
        self.assertNotEqual(info["corpus_sha256"], new["corpus_sha256"])
        with self.assertRaisesRegex(ValueError, "corpus_sha256"):
            validate_vectors([labelled, self.papers[1]], self.out)

    def test_unsafe_or_empty_inputs_do_not_publish(self):
        for papers in [
            [],
            self.papers * 2,
            [Paper("", "invalid", abstract="ID")],
            [Paper("x", "!", abstract="…")],
        ]:
            with self.subTest(papers=papers), self.assertRaises(ValueError):
                generate(papers, self.out)
            self.assertFalse(self.out.exists())
        for message, model in [("config.json", self.root / "missing"), ("safetensors", self.root)]:
            dump(self.root / "config.json", {})
            with self.assertRaisesRegex(ValueError, message):
                generate(self.papers, self.out, model)
            self.assertFalse(self.out.exists())
        self.out.mkdir()
        (self.out / "existing").touch()
        with self.assertRaises(ValueError):
            generate(self.papers, self.out)
        self.assertTrue((self.out / "existing").is_file())

    def test_checksum_and_order(self):
        manifest = generate(self.papers, self.out)
        file = PAPER_VECTORS[1]
        dump(self.out / file, ["b", "a"])
        with self.assertRaisesRegex(ValueError, "校验失败"):
            validate_vectors(self.papers, self.out)
        manifest["files"][file] = sha256(self.out / file)
        dump(self.out / MANIFEST, manifest)
        with self.assertRaisesRegex(ValueError, "顺序错误"):
            validate_vectors(self.papers, self.out)

    def test_matrix_properties_even_with_an_updated_checksum(self):
        manifest = generate(self.papers, self.out)
        file = SYMPTOM_VECTORS[0]
        good = np.load(self.out / file, allow_pickle=False)
        for bad in [
            good[:-1],
            good.astype("float64"),
            good * 2,
            np.zeros_like(good),
            np.full_like(good, np.nan),
        ]:
            np.save(self.out / file, bad, allow_pickle=False)
            manifest["files"][file] = sha256(self.out / file)
            dump(self.out / MANIFEST, manifest)
            with self.assertRaisesRegex(ValueError, "向量"):
                validate_vectors(self.papers, self.out)

    def test_cli(self):
        source = self.root / "papers.jsonl"
        dump_rows(source, (p.to_mapping() for p in self.papers))
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        for cmd, flag in [("embed", "--out"), ("check-vectors", "--vectors")]:
            args = parser.parse_args([cmd, str(source), flag, str(self.out)])
            with redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(args.handler(args), 0)
            self.assertEqual(json.loads(buf.getvalue()), load(self.out / MANIFEST))
        report = build_kb([source], self.out)
        self.assertEqual(report.paper_vectors, len(self.papers))
        self.assertEqual(report.symptom_vectors, len(Symptom))
        self.assertEqual(validate_vectors(self.papers, self.out), load(self.out / MANIFEST))

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "requires [semantic]")
    def test_local_model(self):
        # This tiny, randomly initialized model tests file loading and pooling only.
        from transformers import BertConfig, BertModel, BertTokenizer

        folder = self.root / "encoder"
        folder.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "early", "stopping", "bias"]
        words = folder / "vocab.txt"
        words.write_text("\n".join(vocab) + "\n", encoding="utf8")
        BertTokenizer(vocab_file=str(words)).save_pretrained(folder)
        cfg = BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            max_position_embeddings=64,
        )
        BertModel(cfg).save_pretrained(folder, safe_serialization=True)
        info = generate(self.papers, self.out, folder)
        self.assertEqual(info["encoder"], "transformers-mean")
        self.assertEqual(info["dimension"], 16)
        self.assertEqual(info["max_tokens"], 64)
        self.assertEqual(len(info["model_sha256"]), 64)
        self.assertEqual(info, validate_vectors(self.papers, self.out))


if __name__ == "__main__":
    unittest.main()
