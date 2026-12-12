import unittest
from pathlib import Path

from anlamatlasi.embedding import Settings, clear_cached_engine, get_cached_engine
from anlamatlasi.perf_benchmark import build_scaled_corpus, format_report, percentile


class PerfBenchmarkTests(unittest.TestCase):
    def tearDown(self):
        clear_cached_engine()

    def test_percentile_calculation(self):
        vals = [10.0, 20.0, 30.0, 40.0, 100.0]
        self.assertAlmostEqual(percentile(vals, 50), 30.0)
        self.assertAlmostEqual(percentile(vals, 95), 88.0)
        with self.assertRaises(ValueError):
            percentile([], 95)

    def test_build_scaled_corpus_1000_and_10000(self):
        ids_1k, texts_1k = build_scaled_corpus(1000, seed_texts=["Örnek metin A", "Örnek metin B"])
        self.assertEqual(len(ids_1k), 1000)
        self.assertEqual(len(set(ids_1k)), 1000)
        self.assertEqual(len(texts_1k), 1000)
        ids_10k, _ = build_scaled_corpus(10000, seed_texts=["Örnek metin A"])
        self.assertEqual(len(ids_10k), 10000)

    def test_cached_engine_reuses_same_settings_and_replaces_on_change(self):
        s1 = Settings(Path("models/Bilge-embedding-1B"), device="cpu")
        s2 = Settings(Path("models/Bilge-embedding-1B"), device="auto")
        e1 = get_cached_engine(s1)
        self.assertIs(e1, get_cached_engine(s1))
        e2 = get_cached_engine(s2)
        self.assertIsNot(e1, e2)
        clear_cached_engine()

    def test_format_report_markdown_contains_metrics(self):
        sample = [
            {
                "records": 1000,
                "device": "cuda",
                "model_identity": "abc123def4567890" * 4,
                "index_build_s": 1.2,
                "index_matrix_mb": 7.8,
                "load_per_query": {
                    "runs": 5,
                    "cold_start_s": 1.80,
                    "p50_ms": 1750.0,
                    "p95_ms": 1900.0,
                    "peak_rss_gib": 1.50,
                    "peak_vram_gib": 2.45,
                },
                "in_memory_cache": {
                    "runs": 20,
                    "cold_start_s": 1.75,
                    "p50_ms": 22.0,
                    "p95_ms": 28.0,
                    "peak_rss_gib": 1.55,
                    "peak_vram_gib": 2.48,
                    "resident_vram_gib": 2.38,
                },
            }
        ]
        hw = {"platform": "Windows-Test", "cpu": "TestCPU", "logical_cpu": 8, "ram_total": 32 * 2**30, "gpu_status": "CUDA available", "gpus": []}
        md = format_report(sample, hw=hw)
        self.assertIn("P95 Gecikme (ms)", md)
        self.assertIn("1,000", md)
        self.assertIn("hızlanma", md)


if __name__ == "__main__":
    unittest.main()
