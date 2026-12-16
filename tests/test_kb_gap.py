import json
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest

from anlamatlasi.clustering import ClusterConfig
from anlamatlasi.kb_gap import (
    DECISION_ACTIONS,
    EditorialDecision,
    KBGapError,
    analyze_kb_gaps,
    export_decisions_csv,
    export_decisions_json,
)


def _make_2048_vec(axis: int, mix_axis: int | None = None, mix_weight: float = 0.0) -> np.ndarray:
    v = np.zeros(2048, dtype=np.float32)
    v[axis] = 1.0
    if mix_axis is not None:
        v[mix_axis] += mix_weight
    v /= np.linalg.norm(v)
    return v


class KBGapTests(unittest.TestCase):
    def test_prioritizes_frequent_low_similarity_topics_over_covered_topics(self):
        # Articles cover axis 0 (Şifre) and axis 10 (Kargo), but NOT axis 20 (Çift çekim)
        articles = [
            {
                "row_id": "art:1",
                "text": "Şifre sıfırlama bağlantısı ve SMS doğrulama kodu adımları.",
                "metadata": {"baslik": "Şifre ve SMS Doğrulama Rehberi", "makale_id": "KB-01"},
            },
            {
                "row_id": "art:2",
                "text": "Kargo takip numarası sorgulama ve teslimat adresi değişikliği.",
                "metadata": {"baslik": "Kargo ve Teslimat Süreçleri", "makale_id": "KB-02"},
            },
        ]
        art_vecs = np.stack([_make_2048_vec(0), _make_2048_vec(10)], axis=0)

        tickets = []
        t_vecs = []
        # 6 tickets on axis 0 (well covered, similarity ~ 1.0)
        for i in range(6):
            tickets.append({"row_id": f"t_pw_{i}", "text": f"Şifre sıfırlama SMS kodu gelmiyor {i}", "metadata": {}})
            t_vecs.append(_make_2048_vec(0, mix_axis=1, mix_weight=0.02 * (i + 1)))
        # 8 tickets on axis 20 (frequent & poorly covered! slight 0.25 overlap with axis 0 => sim ~ 0.24 < 0.65)
        for i in range(8):
            tickets.append({"row_id": f"t_dup_{i}", "text": f"Kartımdan iki kez çekim yapıldı iade {i}", "metadata": {}})
            t_vecs.append(_make_2048_vec(20, mix_axis=0, mix_weight=0.25))
        # 2 tickets on axis 30 (rare & poorly covered => lower priority than the 8-ticket gap)
        for i in range(2):
            tickets.append({"row_id": f"t_rare_{i}", "text": f"Karanlık tema renk kontrastı hatası {i}", "metadata": {}})
            t_vecs.append(_make_2048_vec(30, mix_axis=10, mix_weight=0.20))

        report = analyze_kb_gaps(
            tickets=tickets,
            articles=articles,
            ticket_vectors=np.stack(t_vecs, axis=0),
            article_vectors=art_vecs,
            threshold=0.65,
            cluster_config=ClusterConfig(method="kmeans", k=3, seed=42),
        )

        self.assertEqual(report.total_tickets, 16)
        self.assertEqual(report.total_articles, 2)
        self.assertEqual(report.total_weak_tickets, 10)  # 8 + 2 poorly covered
        self.assertEqual(len(report.topics), 3)

        # #1 prioritized topic MUST be the 8-ticket poorly covered "çekim/iade" cluster
        first = report.topics[0]
        self.assertEqual(first.ticket_count, 8)
        self.assertEqual(first.weak_count, 8)
        self.assertAlmostEqual(first.weak_ratio_pct, 100.0)
        self.assertLess(first.mean_best_similarity, 0.35)
        self.assertGreater(first.priority_score, report.topics[1].priority_score)

        # Last topic MUST be the well-covered password cluster (0 weak tickets, priority 0)
        last = report.topics[-1]
        self.assertEqual(last.weak_count, 0)
        self.assertAlmostEqual(last.priority_score, 0.0)
        self.assertEqual(last.nearest_article_title, "Şifre ve SMS Doğrulama Rehberi")

    def test_fixed_topic_handoff_preserves_seed_topic_identity(self):
        articles = [
            {"row_id": "kb1", "text": "Fatura indirme adımları", "metadata": {"baslik": "E-Arşiv Fatura"}},
        ]
        tickets = [
            {"row_id": "b1", "text": "Kartımdan çift çekim yapıldı", "metadata": {}},
            {"row_id": "b2", "text": "Aynı sipariş iki kere tahsil edildi", "metadata": {}},
        ]
        t_vecs = np.stack([_make_2048_vec(5, 0, 0.15), _make_2048_vec(5, 0, 0.10)], axis=0)
        a_vecs = np.stack([_make_2048_vec(0)], axis=0)

        report = analyze_kb_gaps(
            tickets=tickets,
            articles=articles,
            ticket_vectors=t_vecs,
            article_vectors=a_vecs,
            threshold=0.65,
            fixed_topic={"topic_id": 2, "title": "Konu 2 · kartımdan, aynı, çekim, iki", "keywords": ("kartımdan", "çekim")},
        )
        self.assertEqual(len(report.topics), 1)
        self.assertEqual(report.topics[0].topic_id, 2)
        self.assertEqual(report.topics[0].title, "Konu 2 · kartımdan, aynı, çekim, iki")
        self.assertEqual(report.topics[0].weak_count, 2)

    def test_editorial_decisions_validation_and_export(self):
        self.assertEqual(DECISION_ACTIONS, ("Yeni makale gerekli", "Mevcut makaleyi güncelle"))
        decisions = {
            "topic:2": EditorialDecision(
                target_key="topic:2",
                target_type="Konu",
                title="Konu 2 · kartımdan, çift, çekim",
                action="Yeni makale gerekli",
                nearest_article_title="Ödeme Yöntemleri Genel Bilgi",
                nearest_similarity=0.38,
                ticket_count=12,
                note="3D Secure sonrası mükerrer provizyon iade süresi için yeni makale yazılmalı.",
                updated_at="2026-12-13T02:25:00",
            )
        }
        csv_raw = export_decisions_csv(decisions).decode("utf-8-sig")
        self.assertIn("Yeni makale gerekli", csv_raw)
        self.assertIn("mükerrer provizyon", csv_raw)

        json_data = json.loads(export_decisions_json(decisions).decode("utf-8"))
        self.assertEqual(len(json_data["decisions"]), 1)
        self.assertEqual(json_data["decisions"][0]["action"], "Yeni makale gerekli")

        with self.assertRaises(KBGapError):
            EditorialDecision(
                target_key="x",
                target_type="Konu",
                title="T",
                action="Geçersiz aksiyon",
                nearest_article_title="M",
                nearest_similarity=0.5,
                ticket_count=1,
                note="",
                updated_at="2026-12-13",
            )

    def test_ui_renders_seed_topic_and_loads_sample_kb(self):
        app = AppTest.from_string(
            "import streamlit as st\n"
            "st.session_state['kb_gap:seed_topic'] = {\n"
            "  'topic_id': 1, 'title': 'Konu 2 · kartımdan, çekim', 'keywords': ('kartımdan', 'çekim'),\n"
            "  'count_a': 2, 'count_b': 3, 'share_b_pct': 60.0, 'delta_pp': 48.9,\n"
            "  'period_b': ('2026-12-01', '2026-12-07'), 'record_ids': ('r1', 'r2', 'r3'),\n"
            "  'records': [\n"
            "    {'row_id': 'r1', 'text': 'Kartımdan iki kez çekildi', 'metadata': {}},\n"
            "    {'row_id': 'r2', 'text': 'Mükerrer çekim iadesi', 'metadata': {}},\n"
            "    {'row_id': 'r3', 'text': 'Çift tahsilat görünüyor', 'metadata': {}},\n"
            "  ]\n"
            "}\n"
            "from anlamatlasi.kb_gap_ui import render_kb_gap\n"
            "render_kb_gap([])"
        ).run(timeout=20)
        self.assertFalse(app.exception)
        app.button(key="kbgap:load-sample-kb").click().run(timeout=20)
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.session_state["kb_gap:articles"]), 5)
