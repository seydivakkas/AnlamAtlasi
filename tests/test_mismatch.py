import json
import unittest
from types import SimpleNamespace

import numpy as np

from anlamatlasi.mismatch import (
    DECISIONS,
    compare_neighborhoods,
    export_decisions_csv,
    export_decisions_json,
    normalize_decision,
)


def _norm(row: list[float], dim: int = 2048) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for i, val in enumerate(row):
        v[i] = val
    return v / np.linalg.norm(v)


class MismatchTests(unittest.TestCase):
    def test_compare_neighborhoods_detects_projection_vs_embedding_divergence(self):
        row_ids = ["r0", "r1", "r2", "r3"]
        records = [
            {"row_id": "r0", "text": "Gizli müşteri kaydı sıfır", "metadata": {}},
            {"row_id": "r1", "text": "Haritada yakın ama 2048B uzak", "metadata": {}},
            {"row_id": "r2", "text": "2048B uzayda en yakın kayıt", "metadata": {}},
            {"row_id": "r3", "text": "Diğer kayıt", "metadata": {}},
        ]
        # In 3D projection: r1 is closest to r0, r2 is far
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [5.0, 5.0, 5.0],
                [2.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        # In 2048-D space: r2 is closest to r0, r1 is orthogonal
        vectors = np.stack(
            [
                _norm([1.0, 0.0, 0.0]),
                _norm([0.0, 1.0, 0.0]),
                _norm([0.99, 0.14, 0.0]),
                _norm([0.5, 0.5, 0.5]),
            ]
        )
        proj = SimpleNamespace(row_ids=tuple(row_ids), coordinates=coords)
        comp = compare_neighborhoods(records, proj, vectors, "r0", k=2)
        self.assertEqual(comp["projection_neighbors"][0]["row_id"], "r1")
        self.assertEqual(comp["embedding_neighbors"][0]["row_id"], "r2")
        self.assertIn("r1", comp["only_in_projection"])
        self.assertIn("r2", comp["only_in_embedding"])
        self.assertAlmostEqual(comp["overlap_rate"], 0.5)

    def test_decision_validation(self):
        d = normalize_decision("r0", "r1", DECISIONS[1], "  Farklı hata türü  ")
        self.assertEqual(d["karar"], "Farklı sorun")
        self.assertEqual(d["gerekce"], "Farklı hata türü")
        with self.assertRaises(ValueError):
            normalize_decision("r0", "r1", "Geçersiz karar", "")

    def test_privacy_export_omits_record_text_by_default(self):
        records = [
            {"row_id": "r0", "text": "COK_GIZLI_TCKN_12345", "metadata": {}},
            {"row_id": "r1", "text": "COK_GIZLI_MUSTERI_ADRESI", "metadata": {}},
        ]
        decisions = [normalize_decision("r0", "r1", "Etiket hatalı", "=HYPERLINK(test)")]

        raw_json = export_decisions_json(decisions, records=records, include_text=False).decode("utf-8")
        raw_csv = export_decisions_csv(decisions, records=records, include_text=False).decode("utf-8-sig")

        self.assertNotIn("COK_GIZLI_TCKN_12345", raw_json)
        self.assertNotIn("COK_GIZLI_MUSTERI_ADRESI", raw_json)
        self.assertNotIn("COK_GIZLI_TCKN_12345", raw_csv)
        self.assertNotIn("COK_GIZLI_MUSTERI_ADRESI", raw_csv)

        parsed = json.loads(raw_json)
        self.assertFalse(parsed["include_text"])
        self.assertEqual(set(parsed["decisions"][0].keys()), {"kayit_id", "hedef_id", "karar", "gerekce"})
        self.assertIn("'=HYPERLINK(test)", raw_csv)

        with_text_json = export_decisions_json(decisions, records=records, include_text=True).decode("utf-8")
        self.assertIn("COK_GIZLI_TCKN_12345", with_text_json)


if __name__ == "__main__":
    unittest.main()
