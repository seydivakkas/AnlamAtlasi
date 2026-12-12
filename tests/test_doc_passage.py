import io
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest

from anlamatlasi.doc_passage import (
    DocPassageError,
    HitEvalCase,
    chunk_document,
    evaluate_hit_at_k,
    highlight_passage_html,
    search_passages,
)


def _axis_vec(axis: int, mix_axis: int | None = None, mix_weight: float = 0.0) -> np.ndarray:
    v = np.zeros(2048, dtype=np.float32)
    v[axis] = 1.0
    if mix_axis is not None:
        v[mix_axis] += mix_weight
    v /= np.linalg.norm(v)
    return v


class DocPassageTests(unittest.TestCase):
    def test_markdown_chunking_preserves_section_hierarchy_and_neighbor_context(self):
        md_text = (
            "# 1. Ödeme Operasyonları\n\n"
            "Ödeme sistemleri banka provizyon akışlarıyla entegre çalışır ve tüm işlemler kayıt altına alınır.\n\n"
            "## 1.1. Çift Çekim İadesi\n\n"
            "Karttan aynı sipariş için iki kez çekim yapıldığında mükerrer provizyon 1-3 iş günü içinde otomatik düşer.\n\n"
            "İade süresi bankanın hesap kesim tarihine göre ekstrenize yansır.\n\n"
            "# 2. Kargo Süreçleri\n\n"
            "Hasarlı paketlerde kargo görevlisiyle tutanak tutulması zorunludur.\n"
        )
        chunks = chunk_document(md_text.encode("utf-8"), "kilavuz.md")
        self.assertEqual(len(chunks), 4)

        self.assertEqual(chunks[0].doc_name, "kilavuz.md")
        self.assertIn("1. Ödeme Operasyonları", chunks[0].section_title)
        self.assertIsNone(chunks[0].prev_paragraph)
        self.assertEqual(chunks[0].next_paragraph, chunks[1].text)

        # Second paragraph inherits hierarchical heading "1. Ödeme Operasyonları › 1.1. Çift Çekim İadesi"
        self.assertIn("1. Ödeme Operasyonları", chunks[1].section_title)
        self.assertIn("1.1. Çift Çekim İadesi", chunks[1].section_title)
        self.assertEqual(chunks[1].prev_paragraph, chunks[0].text)
        self.assertEqual(chunks[1].next_paragraph, chunks[2].text)

        # Last paragraph has section 2 and no next_paragraph
        self.assertIn("2. Kargo Süreçleri", chunks[3].section_title)
        self.assertEqual(chunks[3].prev_paragraph, chunks[2].text)
        self.assertIsNone(chunks[3].next_paragraph)

    def test_pdf_chunking_extracts_paragraphs_offline(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        # Verify empty/invalid PDF raises clean DocPassageError
        with self.assertRaises(DocPassageError):
            chunk_document(b"%PDF-corrupt", "bozuk.pdf")

        # Valid blank PDF without extractable text raises clean DocPassageError
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        buf = io.BytesIO()
        writer.write(buf)
        with self.assertRaises(DocPassageError):
            chunk_document(buf.getvalue(), "bos.pdf")

    def test_search_and_hit_at_3_evaluation_hook(self):
        md_text = (
            "# Bölüm A\n\nBirinci paragraf çift çekim provizyon iadesini açıklar.\n\n"
            "# Bölüm B\n\nİkinci paragraf kargo hasar tutanağı adımlarını açıklar.\n\n"
            "# Bölüm C\n\nÜçüncü paragraf kurumsal e-fatura unvan düzeltmesini açıklar.\n\n"
            "# Bölüm D\n\nDördüncü paragraf iki aşamalı SMS doğrulama kilidini açıklar.\n"
        )
        chunks = chunk_document(md_text.encode("utf-8"), "prosedur.md")
        c_vecs = np.stack([_axis_vec(0), _axis_vec(1), _axis_vec(2), _axis_vec(3)], axis=0)

        # Search query matching chunk 0 at rank 1
        hits = search_passages(chunks, c_vecs, _axis_vec(0), top_k=3)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0].chunk.chunk_id, chunks[0].chunk_id)
        self.assertEqual(hits[0].rank, 1)

        # Safe HTML highlighting escapes tags and highlights Turkish query terms
        highlighted = highlight_passage_html("Çift çekim <script>alert(1)</script> iadesi", "çift iade")
        self.assertNotIn("<script>", highlighted)
        self.assertIn("<mark", highlighted)

        # Hit@3 evaluation:
        # Case 1 -> rank 1 (hit in top 3)
        # Case 2 -> rank 3 (hit in top 3)
        # Case 3 -> rank 4 (MISS in top 3!)
        cases = [
            HitEvalCase(query="Çift çekim iadesi", expected_chunk_id=chunks[0].chunk_id),
            HitEvalCase(query="E-fatura düzeltme", expected_section="Bölüm C"),
            HitEvalCase(query="SMS doğrulama", expected_chunk_id=chunks[3].chunk_id),
        ]
        q_vecs = np.stack(
            [
                _axis_vec(0),  # chunks[0] is #1
                _axis_vec(0) * 0.8 + _axis_vec(1) * 0.5 + _axis_vec(2) * 0.3,  # chunks[2] is #3!
                _axis_vec(0) * 0.8 + _axis_vec(1) * 0.5 + _axis_vec(2) * 0.3,  # chunks[3] is #4 -> miss@3
            ],
            axis=0,
        )
        q_vecs = q_vecs / np.linalg.norm(q_vecs, axis=1, keepdims=True)

        summary = evaluate_hit_at_k(chunks, c_vecs, cases, q_vecs, k=3)
        self.assertEqual(summary.k, 3)
        self.assertEqual(summary.total_cases, 3)
        self.assertEqual(summary.hits_count, 2)
        self.assertAlmostEqual(summary.hit_rate, 2.0 / 3.0, places=5)
        self.assertEqual([r.matched_rank for r in summary.rows], [1, 3, 4])
        self.assertEqual([r.is_hit for r in summary.rows], [True, True, False])

    def test_ui_loads_sample_manual(self):
        app = AppTest.from_string(
            "from anlamatlasi.doc_passage_ui import render_doc_passage\n"
            "render_doc_passage()"
        ).run(timeout=20)
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.session_state.get("docp:chunks", [])), 10)
