import unittest
import numpy as np
from streamlit.testing.v1 import AppTest

from anlamatlasi.search_behavior import (
    SearchBehaviorError,
    evaluate_search_behavior,
    strip_turkish_diacritics,
)


def _vec(axis: int, mix_axis: int | None = None, mix_weight: float = 0.0) -> np.ndarray:
    v = np.zeros(2048, dtype=np.float32)
    v[axis] = 1.0
    if mix_axis is not None:
        v[mix_axis] += mix_weight
    v /= np.linalg.norm(v)
    return v


class SearchBehaviorTests(unittest.TestCase):
    def test_strip_turkish_diacritics(self):
        self.assertEqual(
            strip_turkish_diacritics("Kartımdan iki kez çekildi, şifre ve ğüöçİI"),
            "Kartimdan iki kez cekildi, sifre ve guocII",
        )

    def test_invariance_and_directional_outcomes(self):
        documents = [
            {
                "row_id": "sol:double",
                "text": "Kredi kartından mükerrer veya çift çekim yapıldığında fazla provizyon iade edilir.",
                "metadata": {"baslik": "Çift Çekim ve Mükerrer Tahsilat İadesi"},
            },
            {
                "row_id": "sol:declined",
                "text": "Karttan hiç çekim yapılamadıysa ve ödeme reddedildiyse banka limitini kontrol edin.",
                "metadata": {"baslik": "Ödeme Reddedildi / Çekim Yapılamadı"},
            },
            {
                "row_id": "sol:shipping",
                "text": "Kargo takip numarası ile paket teslimat durumunu sorgulayın.",
                "metadata": {"baslik": "Kargo Takip Rehberi"},
            },
        ]
        doc_vectors = np.stack([_vec(0), _vec(1), _vec(2)], axis=0)

        # Base query targets sol:double (axis 0 -> rank 1, score 1.0)
        base_query = "Kartımdan iki kez çekildi"
        base_vec = _vec(0)

        # Invariance 1: typo keeps axis 0 at rank 1 -> PASS
        inv_good = ("kartimdan iki kere cekildi", _vec(0, mix_axis=2, mix_weight=0.10))
        # Invariance 2: severe corruption shifts to axis 2 (target drops to rank 3) -> FAIL
        inv_bad = ("krgo tkp paket", _vec(2, mix_axis=1, mix_weight=0.20))

        # Directional 1: negation shifts top-1 to sol:declined (axis 1) and drops target score -> PASS
        dir_good = ("Kartımdan hiç çekilmedi", _vec(1, mix_axis=0, mix_weight=0.15))
        # Directional 2: model ignores negation, keeps sol:double #1 with nearly identical score -> FAIL
        dir_bad = ("Kartımdan iki kez çekilmedi aslında", _vec(0, mix_axis=1, mix_weight=0.01))

        report = evaluate_search_behavior(
            documents=documents,
            doc_vectors=doc_vectors,
            base_query=base_query,
            base_vector=base_vec,
            target_doc_id="sol:double",
            invariance_queries=[inv_good[0], inv_bad[0]],
            invariance_vectors=np.stack([inv_good[1], inv_bad[1]], axis=0),
            directional_queries=[dir_good[0], dir_bad[0]],
            directional_vectors=np.stack([dir_good[1], dir_bad[1]], axis=0),
            max_invariance_rank_drop=0,
            min_directional_score_drop=0.08,
        )

        self.assertEqual(report.base_target_rank, 1)
        self.assertAlmostEqual(report.base_target_score, 1.0, places=4)
        self.assertEqual(len(report.invariance_rows), 2)
        self.assertEqual(len(report.directional_rows), 2)

        # Invariance checks
        r_inv_ok, r_inv_fail = report.invariance_rows
        self.assertEqual(r_inv_ok.verdict, "PASS")
        self.assertEqual(r_inv_ok.new_target_rank, 1)
        self.assertEqual(r_inv_ok.rank_delta, 0)

        self.assertEqual(r_inv_fail.verdict, "FAIL")
        self.assertGreater(r_inv_fail.new_target_rank, 1)
        self.assertGreater(r_inv_fail.rank_delta, 0)

        # Directional checks
        r_dir_ok, r_dir_fail = report.directional_rows
        self.assertEqual(r_dir_ok.verdict, "PASS")
        self.assertTrue(r_dir_ok.top1_changed)
        self.assertEqual(r_dir_ok.new_top1_id, "sol:declined")
        self.assertLess(r_dir_ok.score_delta, -0.5)

        self.assertEqual(r_dir_fail.verdict, "FAIL")
        self.assertFalse(r_dir_fail.top1_changed)
        self.assertEqual(r_dir_fail.new_target_rank, 1)

    def test_invalid_target_raises_domain_error(self):
        docs = [{"row_id": "d1", "text": "Çözüm metni", "metadata": {}}]
        with self.assertRaises(SearchBehaviorError):
            evaluate_search_behavior(
                documents=docs,
                doc_vectors=np.stack([_vec(0)], axis=0),
                base_query="Sorgu",
                base_vector=_vec(0),
                target_doc_id="unknown_id",
                invariance_queries=[],
                invariance_vectors=None,
                directional_queries=[],
                directional_vectors=None,
            )

    def test_ui_renders_presets_and_ascii_helper(self):
        app = AppTest.from_string(
            "from anlamatlasi.search_behavior_ui import render_search_behavior\n"
            "render_search_behavior([])"
        ).run(timeout=20)
        self.assertFalse(app.exception)
        app.button(key="sbehav:add-ascii").click().run(timeout=20)
        self.assertFalse(app.exception)
        self.assertIn("kartimdan", app.text_area(key="sbehav:inv-input").value.lower())
