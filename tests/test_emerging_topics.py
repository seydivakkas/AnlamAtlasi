import datetime as dt
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest

from anlamatlasi.clustering import ClusterConfig
from anlamatlasi.emerging_topics import (
    EmergingTopicsError,
    compare_periods,
    date_bounds,
    detect_date_columns,
    parse_date_value,
    split_periods,
)


def _unit_cluster_vectors(topic_indices: list[int], seed: int = 42) -> np.ndarray:
    """Deterministic L2-normalized 2048D vectors grouped tightly around orthogonal basis axes."""
    rng = np.random.default_rng(seed)
    out = np.zeros((len(topic_indices), 2048), dtype=np.float32)
    for row_idx, topic in enumerate(topic_indices):
        vec = rng.normal(0.0, 0.002, size=2048).astype(np.float32)
        vec[topic * 10] += 1.0
        vec /= np.linalg.norm(vec)
        out[row_idx] = vec
    return out


class EmergingTopicsTests(unittest.TestCase):
    def test_doubled_volume_with_identical_shares_triggers_no_growth_alert(self):
        """Acceptance criterion: 2x volume with unchanged topic proportions must NOT alert."""
        templates = {
            0: "Kredi kartımdan aynı sipariş için iki kez çekim yapıldı iade istiyorum",
            1: "Kargo takip numarası sistemde güncellenmiyor paketim nerede kaldı",
            2: "Uygulamaya giriş yaparken şifre sıfırlama doğrulama kodu gelmiyor",
        }
        counts_a = {0: 50, 1: 30, 2: 20}   # Total A = 100 (50%, 30%, 20%)
        counts_b = {0: 100, 1: 60, 2: 40}  # Total B = 200 (50%, 30%, 20%) — exact 2x volume

        records_a = []
        records_b = []
        topics_order = []

        idx = 0
        for topic_id, count in counts_a.items():
            for j in range(count):
                rec = {
                    "row_id": f"a:{idx}",
                    "text": f"{templates[topic_id]} #{j}",
                    "metadata": {"tarih": "2026-11-25"},
                }
                records_a.append(rec)
                topics_order.append(topic_id)
                idx += 1

        for topic_id, count in counts_b.items():
            for j in range(count):
                rec = {
                    "row_id": f"b:{idx}",
                    "text": f"{templates[topic_id]} #{j}",
                    "metadata": {"tarih": "2026-12-03"},
                }
                records_b.append(rec)
                topics_order.append(topic_id)
                idx += 1

        union_records = records_a + records_b
        vectors = _unit_cluster_vectors(topics_order, seed=7)

        report = compare_periods(
            records_a=records_a,
            records_b=records_b,
            union_records=union_records,
            union_vectors=vectors,
            cluster_config=ClusterConfig(method="kmeans", k=3, seed=42),
            threshold_pp=3.0,
            min_count_b=2,
        )

        self.assertEqual(report.total_a, 100)
        self.assertEqual(report.total_b, 200)
        self.assertEqual(len(report.topics), 3)
        for row in report.topics:
            self.assertAlmostEqual(row.share_a_pct, row.share_b_pct, places=5)
            self.assertAlmostEqual(row.delta_pp, 0.0, places=5)
            self.assertFalse(row.is_emerging)
            self.assertEqual(row.status, "stable")
            self.assertEqual(len(row.representative_texts), 3)
        self.assertFalse(report.has_growth_alert)
        self.assertEqual(report.emerging_topics, ())

    def test_true_share_increase_triggers_emerging_alert_and_drawer_samples(self):
        templates = {
            0: "Kartımdan mükerrer çekim yapıldı fazla tahsilat iadesi talep ediyorum",
            1: "Teslimat adresimi güncellemek istiyorum kurye şubede bekliyor",
            2: "Fatura PDF belgesi e-posta adresime henüz ulaşmadı",
        }
        # Period A: 20 records -> Topic 0 has 2 (10%), Topic 1 has 10 (50%), Topic 2 has 8 (40%)
        # Period B: 20 records -> Topic 0 has 12 (60%, +50 pp!), Topic 1 has 4 (20%), Topic 2 has 4 (20%)
        plan_a = [0] * 2 + [1] * 10 + [2] * 8
        plan_b = [0] * 12 + [1] * 4 + [2] * 4

        records_a = [
            {"row_id": f"A{i}", "text": f"{templates[t]} A{i}", "metadata": {"tarih": "2026-11-26"}}
            for i, t in enumerate(plan_a)
        ]
        records_b = [
            {"row_id": f"B{i}", "text": f"{templates[t]} B{i}", "metadata": {"tarih": "2026-12-04"}}
            for i, t in enumerate(plan_b)
        ]
        union_records = records_a + records_b
        vectors = _unit_cluster_vectors(plan_a + plan_b, seed=19)

        report = compare_periods(
            records_a=records_a,
            records_b=records_b,
            union_records=union_records,
            union_vectors=vectors,
            cluster_config=ClusterConfig(method="kmeans", k=3, seed=42),
            threshold_pp=5.0,
            min_count_b=3,
        )

        self.assertTrue(report.has_growth_alert)
        self.assertEqual(len(report.emerging_topics), 1)
        top = report.topics[0]
        self.assertTrue(top.is_emerging)
        self.assertAlmostEqual(top.delta_pp, 50.0, places=4)
        self.assertEqual(top.count_a, 2)
        self.assertEqual(top.count_b, 12)
        self.assertEqual(len(top.representative_texts), 3)
        self.assertEqual(len(top.samples_a), 2)
        self.assertGreaterEqual(len(top.samples_b), 3)
        self.assertTrue(any(w in top.title for w in ("kartımdan", "iadesi", "çekim")))

    def test_detect_date_columns_and_split_periods(self):
        records = [
            {"row_id": "r1", "text": "Birinci talep", "metadata": {"tarih": "2026-11-24", "kategori": "Ödeme"}},
            {"row_id": "r2", "text": "İkinci talep", "metadata": {"tarih": "25.11.2026", "kategori": "Ödeme"}},
            {"row_id": "r3", "text": "Üçüncü talep", "metadata": {"tarih": "2026-12-02T14:30:00", "kategori": "Kargo"}},
            {"row_id": "r4", "text": "Dördüncü talep", "metadata": {"tarih": "2026-12-05", "kategori": "Kargo"}},
        ]
        self.assertEqual(parse_date_value("25.11.2026"), dt.date(2026, 11, 25))
        cols = detect_date_columns(records)
        self.assertEqual(cols, ["tarih"])
        self.assertEqual(date_bounds(records, "tarih"), (dt.date(2026, 11, 24), dt.date(2026, 12, 5)))

        rec_a, rec_b, union, overlap = split_periods(
            records,
            "tarih",
            (dt.date(2026, 11, 24), dt.date(2026, 11, 30)),
            (dt.date(2026, 12, 1), dt.date(2026, 12, 7)),
        )
        self.assertFalse(overlap)
        self.assertEqual([r["row_id"] for r in rec_a], ["r1", "r2"])
        self.assertEqual([r["row_id"] for r in rec_b], ["r3", "r4"])
        self.assertEqual(len(union), 4)

        with self.assertRaises(EmergingTopicsError):
            split_periods(
                records,
                "tarih",
                (dt.date(2026, 10, 1), dt.date(2026, 10, 5)),
                (dt.date(2026, 12, 1), dt.date(2026, 12, 7)),
            )

    def test_ui_handoff_to_kb_gap_analysis(self):
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from anlamatlasi.emerging_topics_ui import render_emerging_topics\n"
            "render_emerging_topics(st.session_state.get('dataset_records', []))"
        ).run(timeout=20)
        self.assertFalse(app.exception)
        app.button(key="emerging:load-sample").click().run(timeout=20)
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.session_state["dataset_records"]), 30)
