import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from anlamatlasi.search_benchmark import (
    BM25Index,
    Document,
    QueryCase,
    format_markdown,
    hybrid_rrf,
    load_corpus,
    load_queries,
    run_benchmark,
    tokenize,
)


def _unit_vec(index: int, dim: int = 2048) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[index] = 1.0
    return v


class SearchBenchmarkTests(unittest.TestCase):
    def test_tokenize_turkish_and_error_codes(self):
        toks = tokenize("İstanbul ERR-502 VPN_408 çalışmıyor!")
        self.assertIn("istanbul", toks)
        self.assertIn("err-502", toks)
        self.assertIn("502", toks)
        self.assertIn("vpn_408", toks)
        self.assertIn("çalışmıyor", toks)

    def test_bm25_ranks_exact_error_code_first(self):
        docs = [
            Document("d1", "Genel ağ bağlantısı bilgisi."),
            Document("d2", "ERR-502 ağ geçidi zaman aşımı çözümü."),
            Document("d3", "Yazıcı kuyruğu temizleme rehberi."),
        ]
        bm25 = BM25Index(docs)
        ranked = bm25.rank("ERR-502 hatası alıyorum", k=3)
        self.assertEqual(ranked[0]["doc_id"], "d2")

    def test_hybrid_rrf_combines_bm25_and_vector(self):
        bm25 = [{"doc_id": "d1", "score": 5.0}, {"doc_id": "d2", "score": 2.0}, {"doc_id": "d4", "score": 0.0}]
        vec = [{"row_id": "d2", "similarity": 0.95}, {"row_id": "d3", "similarity": 0.80}]
        fused = hybrid_rrf(bm25, vec, k=3)
        self.assertEqual(fused[0]["doc_id"], "d2")
        self.assertNotIn("d4", [r["doc_id"] for r in fused])
        self.assertEqual(len(fused), 3)

    def test_run_benchmark_overall_and_slices(self):
        docs = [
            Document("d1", "ERR-502 ters vekil zaman aşımı"),
            Document("d2", "Bilgisayar çalışmıyor güç kaynağı arızası"),
            Document("d3", "Yapay zeka anlamsal arama sistemi"),
        ]
        queries = [
            QueryCase("q1", "ERR-502 hatası", ("d1",), ("hata_kodu",)),
            QueryCase("q2", "bilgisayar çalışmıyor", ("d2",), ("olumsuzluk",)),
            QueryCase("q3", "yapay zka arama", ("d3",), ("yazim_yanlisi",)),
        ]
        doc_vecs = np.stack([_unit_vec(0), _unit_vec(1), _unit_vec(2)])
        q_vecs = np.stack([_unit_vec(0), _unit_vec(1), _unit_vec(2)])
        report = run_benchmark(docs, queries, doc_vectors=doc_vecs, query_vectors=q_vecs, k=1)
        self.assertEqual(set(report["methods"].keys()), {"BM25", "Bilge", "Hibrit (RRF)"})
        self.assertEqual(report["methods"]["Bilge"]["hit@1"], 1.0)
        self.assertEqual(report["methods"]["Hibrit (RRF)"]["hit@1"], 1.0)
        self.assertIn("hata_kodu", report["methods"]["BM25"]["slices"])
        self.assertIn("olumsuzluk", report["methods"]["BM25"]["slices"])
        self.assertIn("yazim_yanlisi", report["methods"]["BM25"]["slices"])
        md = format_markdown(report)
        self.assertIn("Alt Kırılımlar", md)
        self.assertIn("Hata kodu", md)

    def test_load_bundled_examples_and_jsonl_scaling(self):
        docs = load_corpus(Path("examples/turkce-kategoriler.csv"))
        queries, extra = load_queries(Path("examples/search_benchmark_queries.json"))
        self.assertEqual(len(docs), 24)
        self.assertGreaterEqual(len(queries), 10)
        self.assertGreaterEqual(len(extra), 5)

        with TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "corpus.jsonl"
            queries_path = Path(tmp) / "queries.jsonl"
            corpus_path.write_text(
                "\n".join(json.dumps({"doc_id": f"t-{i}", "text": f"Destek kaydı {i}"}) for i in range(5)),
                encoding="utf-8",
            )
            queries_path.write_text(
                json.dumps({"query_id": "q-1", "query": "Destek kaydı 3", "relevant_ids": ["t-3"], "slices": ["genel"]}),
                encoding="utf-8",
            )
            loaded_docs = load_corpus(corpus_path)
            loaded_q, _ = load_queries(queries_path)
            self.assertEqual(len(loaded_docs), 5)
            self.assertEqual(len(loaded_q), 1)


if __name__ == "__main__":
    unittest.main()
